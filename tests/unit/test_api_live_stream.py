"""Flujo en vivo de un run (src/api/live_stream.py y la ruta /api/runs/{id}/stream)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from src.api import live_stream as ls  # noqa: E402
from tests.unit.test_api_cases import STAMP, make_client  # noqa: E402, F401

NOW = 1_800_000_000.0


def _ev(kind: str, **fields) -> dict:
    return {"v": 1, "type": kind, "time": NOW, **fields}


def _write(path: Path, events: list[dict], mode: str = "w") -> None:
    with path.open(mode, encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)


def _parse(messages: list[str]) -> list[tuple[str | None, str, dict | None]]:
    """(id, event, data) of each message; comments and the retry line give ("", "comment"...)."""
    out = []
    for msg in messages:
        fields = dict(line.split(": ", 1) for line in msg.strip().split("\n") if ": " in line
                      and not line.startswith(":"))
        if msg.startswith(":"):
            out.append((None, "comment", None))
        elif msg.startswith("retry:"):
            out.append((None, "retry", None))
        else:
            out.append((fields.get("id"), fields["event"], json.loads(fields["data"])))
    return out


async def _never() -> bool:
    return False


def _collect(events_path, log_path, cursor=None, limit=50, **kw) -> list[str]:
    async def run():
        out = []
        async for msg in ls.stream(events_path, log_path, cursor, _never, poll_s=0, **kw):
            out.append(msg)
            if len(out) >= limit:
                break
        return out
    return asyncio.run(run())


@pytest.fixture
def files(tmp_path):
    return tmp_path / "events.jsonl", tmp_path / "train.log"


# ── pieces ─────────────────────────────────────────────────────────────────────────────────────

def test_cursor_round_trip_and_rejects_anything_else():
    c = ls.Cursor(120, 4096, 31)
    assert ls.Cursor.parse(str(c)) == c
    for bad in (None, "", "1.2", "a.b.c", "1.2.3.4", "-1.2.3", "1" * 16 + ".0.1", "\u00b2.0.1", "\u0661.0.1"):
        assert ls.Cursor.parse(bad) is None


def test_read_lines_keeps_a_half_written_line_for_later(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"one\ntwo\nthr")
    lines, offset, restarted = ls.read_lines(p, 0)
    assert (lines, offset, restarted) == ([b"one", b"two"], 8, False)
    p.write_bytes(b"one\ntwo\nthree\n")
    assert ls.read_lines(p, offset)[:2] == ([b"three"], 14)


def test_read_lines_starts_over_when_the_file_was_replaced(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"new\n")
    assert ls.read_lines(p, 100) == ([b"new"], 4, True)


def test_read_lines_skips_a_line_longer_than_one_read(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"x" * 10 + b"\nok\n")
    lines, offset, _ = ls.read_lines(p, 0, limit=8)
    assert (lines, offset) == ([], 8)
    assert ls.read_lines(p, offset, limit=8)[0] == [b"xx", b"ok"]


def test_read_lines_of_a_missing_file(tmp_path):
    assert ls.read_lines(tmp_path / "missing", 5) == ([], 5, False)
    assert ls.read_lines(None, 0) == ([], 0, False)


def test_tail_start_begins_at_a_whole_line_and_numbers_it(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"".join(f"line {k}\n".encode() for k in range(1, 101)))
    start, line = ls.tail_start(p, keep=40)
    rest = p.read_bytes()[start:].decode().splitlines()
    assert rest[0] == f"line {line}" and rest[-1] == "line 100"
    assert ls.tail_start(p, keep=10_000) == (0, 1)
    assert ls.tail_start(tmp_path / "missing") == (0, 1)


def test_slim_event_keeps_the_loop_and_drops_payloads():
    batch = _ev("batch", epoch=1, batch=50, n_batches=200, metrics={"batch_loss": 0.7})
    assert ls.slim_event(batch) is batch
    start = ls.slim_event(_ev("run_start", model="vit", epochs=3, config={"big": 1},
                              classes=["a"] * 50, env={"devices": ["RTX 3060 Ti"], "torch": "2"}))
    assert start == {"v": 1, "type": "run_start", "time": NOW, "model": "vit", "epochs": 3,
                     "devices": ["RTX 3060 Ti"]}
    assert ls.slim_event(_ev("layers", epoch=2, layers=[1] * 1000)) == \
        {"v": 1, "type": "layers", "time": NOW, "epoch": 2}


def test_log_entries_number_and_flag_anomalies():
    entries = ls.log_entries([b"Epoch 1\r", b"gradiente EXPLODE en blocks.3", "\xff".encode("latin-1")], 7)
    assert [e["n"] for e in entries] == [7, 8, 9]
    assert entries[0]["text"] == "Epoch 1" and [e["anomaly"] for e in entries] == [False, True, False]
    assert entries[2]["text"] == "\ufffd"


# ── stream ─────────────────────────────────────────────────────────────────────────────────────

def test_a_finished_run_sends_everything_then_ends(files):
    events, log = files
    _write(events, [_ev("run_start", model="vit"), _ev("epoch_end", epoch=1, best=0.5),
                    _ev("run_end", status="completed")])
    log.write_text("a\nb\n", encoding="utf-8")
    msgs = _parse(_collect(events, log))
    assert [m[1] for m in msgs] == ["retry", "update", "end"]
    _, _, data = msgs[1]
    assert [e["type"] for e in data["events"]] == ["run_start", "epoch_end", "run_end"]
    assert data["log"] == [{"n": 1, "text": "a", "anomaly": False}, {"n": 2, "text": "b", "anomaly": False}]
    assert msgs[2][2] == {"status": "completed"}


def test_the_id_resumes_without_repeating(files):
    events, log = files
    _write(events, [_ev("run_start"), _ev("epoch_start", epoch=1)])
    log.write_text("a\n", encoding="utf-8")
    first = _parse(_collect(events, log, limit=2))
    cursor = ls.Cursor.parse(first[1][0])
    _write(events, [_ev("epoch_end", epoch=1), _ev("run_end", status="early_stopped")], mode="a")
    with log.open("a", encoding="utf-8") as f:
        f.write("b\n")
    again = _parse(_collect(events, log, cursor))
    assert [e["type"] for e in again[1][2]["events"]] == ["epoch_end", "run_end"]
    assert again[1][2]["log"] == [{"n": 2, "text": "b", "anomaly": False}]
    assert again[2][2] == {"status": "early_stopped"}


def test_a_live_run_waits_and_pings(files):
    events, log = files
    _write(events, [_ev("run_start")])
    msgs = _parse(_collect(events, log, limit=4, ping_s=0, clock=lambda: events.stat().st_mtime))
    assert [m[1] for m in msgs] == ["retry", "update", "comment", "comment"]


def test_a_run_that_stopped_writing_ends_as_stalled(files):
    events, log = files
    _write(events, [_ev("run_start")])
    msgs = _parse(_collect(events, log, clock=lambda: events.stat().st_mtime + 10_000))
    assert msgs[-1][1:] == ("end", {"status": "stalled"})


def test_a_backlog_goes_in_steps_in_order(files, monkeypatch):
    events, log = files
    monkeypatch.setattr(ls, "CHUNK_BYTES", 200)
    _write(events, [_ev("batch", epoch=1, batch=k) for k in range(30)] + [_ev("run_end", status="completed")])
    msgs = _parse(_collect(events, log, limit=200))
    updates = [m[2] for m in msgs if m[1] == "update"]
    assert len(updates) > 1
    got = [e.get("batch") for u in updates for e in u["events"] if e["type"] == "batch"]
    assert got == list(range(30)) and msgs[-1][1] == "end"


def test_the_stream_stops_when_the_client_leaves(files):
    events, log = files
    _write(events, [_ev("run_start")])

    async def gone() -> bool:
        return True

    async def run():
        return [m async for m in ls.stream(events, log, None, gone, poll_s=0,
                                           clock=lambda: events.stat().st_mtime)]
    assert [m[1] for m in _parse(asyncio.run(run()))] == ["retry", "update"]


def test_a_run_without_events_streams_its_log(files):
    _, log = files
    log.write_text("only a log\n", encoding="utf-8")
    msgs = _parse(_collect(None, log, clock=lambda: log.stat().st_mtime + 10_000))
    assert msgs[1][2] == {"events": [], "log": [{"n": 1, "text": "only a log", "anomaly": False}]}
    assert msgs[-1][1:] == ("end", {"status": "unknown"})


def test_a_log_only_run_ends_with_the_run_pages_state(files):
    """103 of the repo's runs have no events: a finished one must not read as stalled."""
    _, log = files
    log.write_text("Entrenamiento completado\n", encoding="utf-8")
    msgs = _parse(_collect(None, log, known_status="completed", clock=lambda: log.stat().st_mtime + 10_000))
    assert msgs[-1][1:] == ("end", {"status": "completed"})


def test_a_known_state_that_is_not_final_still_gives_stalled(files):
    events, log = files
    _write(events, [_ev("run_start")])
    msgs = _parse(_collect(events, log, known_status="running", clock=lambda: events.stat().st_mtime + 10_000))
    assert msgs[-1][1:] == ("end", {"status": "stalled"})


def test_a_replaced_events_file_tells_the_client_to_start_over(files):
    events, log = files
    _write(events, [_ev("run_start"), _ev("epoch_start", epoch=1)])
    cursor = ls.Cursor(events.stat().st_size + 500, 0, 1)
    msgs = _parse(_collect(events, log, cursor, limit=2, clock=lambda: events.stat().st_mtime))
    assert msgs[1][2]["reset"] is True
    assert [e["type"] for e in msgs[1][2]["events"]] == ["run_start", "epoch_start"]


# ── route ──────────────────────────────────────────────────────────────────────────────────────

def test_route_streams_a_finished_run(make_client):  # noqa: F811
    r = make_client().get(f"/api/runs/{STAMP}/stream")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-store"
    msgs = _parse([m + "\n\n" for m in r.text.split("\n\n") if m.strip()])
    assert [m[1] for m in msgs] == ["retry", "update", "end"]
    types = [e["type"] for e in msgs[1][2]["events"]]
    assert types[0] == "run_start" and types[-1] == "run_end"
    assert "config" not in msgs[1][2]["events"][0]
    assert msgs[1][2]["log"][0]["text"] == "Iniciando entrenamiento"


def test_route_resumes_from_last_event_id(make_client):  # noqa: F811
    client = make_client()
    first = [m for m in client.get(f"/api/runs/{STAMP}/stream").text.split("\n\n") if m.startswith("id:")]
    last_id = first[-1].split("\n")[0].removeprefix("id: ")
    again = client.get(f"/api/runs/{STAMP}/stream", headers={"Last-Event-ID": last_id}).text
    assert "event: update" not in again and "event: end" in again


def test_route_rejects_a_cursor_with_unicode_digits(make_client):  # noqa: F811
    r = make_client().get(f"/api/runs/{STAMP}/stream", params={"cursor": "\u00b2.0.1"})
    assert r.status_code == 200 and "event: end" in r.text


def test_route_unknown_run_is_404(make_client):  # noqa: F811
    assert make_client().get("/api/runs/01012020_000000/stream").status_code == 404


def test_resuming_after_the_end_ends_at_once(files):
    events, log = files
    _write(events, [_ev("run_start"), _ev("run_end", status="failed")])
    cursor = ls.Cursor(events.stat().st_size, 0, 1)
    msgs = _parse(_collect(events, log, cursor, clock=lambda: events.stat().st_mtime))
    assert [m[1] for m in msgs] == ["retry", "end"] and msgs[-1][2] == {"status": "failed"}


def test_an_old_run_sends_its_batch_table_as_events(files, tmp_path):
    events, log = files
    log.write_text("hola\n", encoding="utf-8")
    table = tmp_path / "batch_metrics.csv"
    table.write_text("epoch,batch,n_batches,running_loss,batch_loss,lr,batch_f1\n"
                     "1,10,20,1.5,1.25,0.001,nan\n1,20,20,1.0,0.75,0.001,0.5\n2,1", encoding="utf-8")
    late = {"known_status": "completed", "clock": lambda: log.stat().st_mtime + 10_000}
    sent = _parse(_collect(None, log, batch_csv=table, **late))
    batches = [e for _, kind, d in sent if kind == "update" for e in d["events"]]
    assert [(e["type"], e["epoch"], e["batch"], e["n_batches"]) for e in batches] == \
        [("batch", 1, 10, 20), ("batch", 1, 20, 20)]                    # the cut line is left out
    assert batches[0]["metrics"] == {"running_loss": 1.5, "batch_loss": 1.25, "lr": 0.001}
    # A reconnection does not send them again, and a run with events uses its events.
    again = _parse(_collect(None, log, cursor=ls.Cursor(0, 5, 2), batch_csv=table, **late))
    assert [kind for _, kind, _ in again if kind == "update"] == []
    _write(events, [_ev("run_start", epochs=1), _ev("run_end", status="completed")])
    kinds = [e["type"] for _, kind, d in _parse(_collect(events, log, batch_csv=table, **late))
             if kind == "update" for e in d["events"]]
    assert kinds == ["run_start", "run_end"]
    assert ls.batch_events(tmp_path / "missing.csv") == []
