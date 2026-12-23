"""Finished runs take less space and nothing that reads them notices (``src/log_storage.py``)."""
import gzip
import json
import os
import time

import numpy as np
import pytest
from typer.testing import CliRunner

from scripts import anonymize_logs
from src import log_storage as ls
from src.analysis.io import find_run_dir
from src.api import live_stream
from src.api.run_health import _alert_command
from src.api.service import RunStore
from src.remote import sync
from src.reporting.data import load_run, resolve_run
from src.run_manifest import read_run_start
from src.web.events_reader import EventsFollower, discover_event_files, has_run_end
from src.web.run_registry import discover_runs
from src.web.run_status import run_state
from src.web.size_limit import too_large_note

STAMP = "01122026_100000"
OLD = time.time() - 3 * ls.MIN_AGE_S


def _events(n=40, end=True):
    rows = [{"v": 1, "type": "run_start", "time": 1.0, "run_id": STAMP, "epochs": n}]
    rows += [{"v": 1, "type": "epoch_end", "time": 2.0 + k, "epoch": k, "epochs": n,
              "train": {"loss": 1 / (k + 1)}, "val": {"loss": 0.5}} for k in range(n)]
    if end:
        rows.append({"v": 1, "type": "run_end", "time": 99.0, "status": "completed"})
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def _run(root, stamp=STAMP, model="vit_tiny", raw=None, mtime=OLD):
    folder = root / "logs" / "local" / "single" / model
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{stamp}.log").write_text("Configuración: model=vit_tiny | precision=amp\n")
    path = folder / f"events_{stamp}.jsonl"
    path.write_bytes(_events() if raw is None else raw)
    os.utime(path, (mtime, mtime))
    return path


def _npz(root, stamp, value, name="monitor_set.npz", mtime=OLD):
    folder = root / "logs" / "local" / "single" / "vit_tiny" / f"inspect_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / name, thumbs=np.full((8, 8), value))
    os.utime(folder / name, (mtime, mtime))
    return folder / name


@pytest.fixture(autouse=True)
def _no_cache():
    ls._unpacked.cache_clear()
    ls._packed_tail.cache_clear()


# ── packing the events ────────────────────────────────────────────────────────

def test_events_are_packed_byte_for_byte_and_keep_their_date(tmp_path):
    path = _run(tmp_path)
    raw = path.read_bytes()
    report = ls.compact(tmp_path / "logs")
    packed = path.with_name(path.name + ".gz")
    assert not path.exists()
    assert gzip.decompress(packed.read_bytes()) == raw
    assert packed.stat().st_mtime == pytest.approx(OLD, abs=1)
    assert report.packed == 1
    assert report.freed == len(raw) - packed.stat().st_size
    assert ls.content_size(packed) == len(raw)
    assert ls.compact(tmp_path / "logs").freed == 0         # nothing left to do


@pytest.mark.parametrize("raw, mtime", [(None, time.time()), (_events(end=False), OLD)],
                         ids=["escrito hace poco", "sin run_end"])
def test_a_run_that_may_go_on_is_left_alone(tmp_path, raw, mtime):
    path = _run(tmp_path, raw=raw, mtime=mtime)
    assert ls.compact(tmp_path / "logs").packed == 0
    assert path.exists()


def test_dry_run_touches_nothing_and_foresees_the_saving(tmp_path):
    path = _run(tmp_path)
    first, second = _npz(tmp_path, STAMP, 1), _npz(tmp_path, "02122026_100000", 1)
    foreseen = ls.compact(tmp_path / "logs", dry_run=True)
    assert path.exists()
    assert not os.path.samefile(first, second)
    assert ls.compact(tmp_path / "logs") == foreseen


def test_the_original_stays_if_the_packed_copy_is_wrong(tmp_path, monkeypatch):
    path = _run(tmp_path)
    real = gzip.compress
    monkeypatch.setattr(ls.gzip, "compress", lambda raw, *a, **k: real(raw[:-5], *a, **k))
    report = ls.compact(tmp_path / "logs")
    assert path.read_bytes() == _events()
    assert report.packed == 0
    assert "does not match" in report.skipped[0]
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name, f"train_{STAMP}.log"]


def test_an_interrupted_pass_is_finished_and_a_different_copy_is_not_touched(tmp_path):
    path = _run(tmp_path)
    packed = path.with_name(path.name + ".gz")
    packed.write_bytes(gzip.compress(_events()))
    assert ls.event_files(tmp_path / "logs") == [packed]        # one run, not two
    ls.compact(tmp_path / "logs")
    assert not path.exists()

    path = _run(tmp_path)
    packed.write_bytes(gzip.compress(b"other\n"))
    assert "other content" in ls.compact(tmp_path / "logs").skipped[0]
    assert path.exists()
    assert packed.exists()


def test_a_file_written_while_it_is_packed_is_kept(tmp_path, monkeypatch):
    path = _run(tmp_path)
    real = ls.write_packed

    def write_and_append(*args):
        real(*args)
        with path.open("ab") as f:
            f.write(b"{}\n")
    monkeypatch.setattr(ls, "write_packed", write_and_append)
    assert "changed" in ls.compact(tmp_path / "logs").skipped[0]
    assert path.read_bytes() == _events() + b"{}\n"
    assert ls.stored(path) == path


# ── repeated files ────────────────────────────────────────────────────────────

def test_identical_inspection_files_share_one_copy(tmp_path):
    a, b = _npz(tmp_path, STAMP, 1), _npz(tmp_path, "02122026_100000", 1)
    other = _npz(tmp_path, "03122026_100000", 2)
    recent = _npz(tmp_path, "04122026_100000", 1, mtime=time.time())
    contents = [p.read_bytes() for p in (a, b, other, recent)]
    size = b.stat().st_size
    report = ls.compact(tmp_path / "logs")
    assert (report.linked, report.freed) == (1, size)
    assert os.path.samefile(a, b)
    assert [p.read_bytes() for p in (a, b, other, recent)] == contents
    assert recent.stat().st_nlink == other.stat().st_nlink == 1
    a.unlink()                                                  # deleting one run keeps the other
    assert b.read_bytes() == contents[1]


def test_a_disk_without_hard_links_keeps_both_copies(tmp_path, monkeypatch):
    a, b = _npz(tmp_path, STAMP, 1), _npz(tmp_path, "02122026_100000", 1)

    def refuse(*_a, **_k):
        raise OSError("not supported")
    monkeypatch.setattr(ls.os, "link", refuse)
    report = ls.compact(tmp_path / "logs")
    assert report.freed == 0
    assert len(report.skipped) == 1
    assert not os.path.samefile(a, b)


def test_a_late_older_copy_joins_in_one_pass_and_a_bad_file_does_not_stop_the_rest(tmp_path, monkeypatch):
    stamps = [f"0{k}122026_100000" for k in range(1, 6)]
    files = [_npz(tmp_path, s, 1) for s in stamps]
    ls.compact(tmp_path / "logs")
    late = _npz(tmp_path, "06122026_100000", 1, mtime=OLD - 1000)
    bad = _npz(tmp_path, "07122026_100000", 1, mtime=OLD - 2000)
    real = ls._digest

    def digest(path, n=-1):
        if path == bad:
            raise PermissionError("denied")
        return real(path, n)
    monkeypatch.setattr(ls, "_digest", digest)
    report = ls.compact(tmp_path / "logs")
    assert report.linked == 1
    assert report.freed == late.stat().st_size
    assert {f.stat().st_ino for f in files} == {late.stat().st_ino}
    assert "denied" in report.skipped[0]


def test_leftovers_of_a_killed_pass_are_removed_and_other_files_are_not(tmp_path):
    folder = _run(tmp_path).parent
    names = (f".events_{STAMP}.jsonl.gz.123.tmp", f".events_{STAMP}.jsonl.gz.124.tmp", ".notes.tmp")
    for name, when in zip(names, (OLD, time.time(), OLD)):
        (folder / name).write_bytes(b"x")
        os.utime(folder / name, (when, when))
    ls.compact(tmp_path / "logs")
    assert [(folder / n).exists() for n in names] == [False, True, True]


# ── the readers ───────────────────────────────────────────────────────────────

def _drain(path, log=None):
    cursor, events = live_stream.Cursor(), []
    while True:
        tick = live_stream._read_tick(path, log, cursor)
        events, cursor = events + tick.events, tick.cursor
        if not tick.more:
            return events, cursor, tick.run_end


def test_every_reader_gives_the_same_from_both_forms(tmp_path, monkeypatch):
    monkeypatch.setattr(live_stream, "CHUNK_BYTES", 700)        # the console reads it in many pieces
    path = _run(tmp_path)

    def read(events):
        follower = EventsFollower(events)
        n = follower.poll()
        run = load_run(events)
        drained = _drain(events)
        return (n, follower.offset, follower.state.epoch_ends, follower.state.run_end,
                has_run_end(events), read_run_start(events), run.epoch_ends, run.stamp, drained,
                live_stream.sent_run_end(events, drained[1].events), too_large_note(events, 10) is None)
    before = read(path)
    assert before[0] == 42
    ls.compact(tmp_path / "logs")
    packed = path.with_name(path.name + ".gz")
    assert read(packed) == before
    assert read(path) == before             # who found it before it was packed still reads it

    found = discover_runs(tmp_path)
    assert [r.events_path for r in found] == [packed]
    assert run_state(found[0]) == "completed"
    found[0].events_path = path
    assert run_state(found[0]) == "completed"
    assert [(e.path, e.finished) for e in discover_event_files(tmp_path)] == [(packed, True)]
    assert find_run_dir(STAMP, tmp_path / "logs") == path.parent
    for spec in (STAMP, packed, path.parent, path.parent / f"train_{STAMP}.log"):
        assert resolve_run(spec, tmp_path) == packed


def test_a_follower_does_not_repeat_events_when_the_run_is_packed(tmp_path):
    path = _run(tmp_path)
    follower = EventsFollower(path)
    assert follower.poll() == 42
    ls.compact(tmp_path / "logs")
    assert follower.poll() == 0
    assert len(follower.state.epoch_ends) == 40


@pytest.mark.parametrize("raw", [b"", b"no gzip, but long enough", gzip.compress(_events())[:-9]])
def test_a_damaged_packed_file_reads_as_unreadable(tmp_path, raw):
    path = _run(tmp_path)
    path.unlink()
    path.with_name(path.name + ".gz").write_bytes(raw)
    with pytest.raises(OSError):
        ls.open_events(path)
    assert EventsFollower(path).poll() == 0
    assert not has_run_end(path)
    assert (read_run_start(path) is None) == (len(raw) < 100)       # cut short, its start still reads


def test_the_api_reads_a_run_packed_after_it_was_listed(tmp_path):
    path = _run(tmp_path)
    store = RunStore(tmp_path, registry_ttl_s=3600)
    run, = store.runs()
    ls.compact(tmp_path / "logs")
    assert run.events_path == path                      # the list is from before
    assert store.state(run).run_end["status"] == "completed"
    assert store.summary(run).state == "completed"
    assert path.name + ".gz" in store._index_version(run)


def test_listing_the_runs_does_not_unpack_them_again(tmp_path, monkeypatch):
    _run(tmp_path)
    ls.compact(tmp_path / "logs")
    run, = discover_runs(tmp_path)
    assert run_state(run) == "completed"

    def refuse(*_a):
        raise AssertionError("unpacked again")
    monkeypatch.setattr(ls.gzip, "decompress", refuse)
    run, = discover_runs(tmp_path)
    assert run_state(run) == "completed"
    assert discover_event_files(tmp_path)[0].finished


def test_both_forms_are_anonymized(tmp_path):
    raw = _events().replace(b'"epochs": 40}', b'"epochs": 40, "config": {"data": {"root": "/home/ana/d"}}}', 1)
    path = _run(tmp_path, raw=raw)
    packed = path.with_name(path.name + ".gz")
    packed.write_bytes(gzip.compress(raw))
    anonymize_logs.main(["--logs", str(tmp_path / "logs"), "--home", "/home/ana"])
    assert b"/home/ana" not in path.read_bytes()
    assert gzip.decompress(packed.read_bytes()) == path.read_bytes()


def test_sync_does_not_bring_back_what_is_packed_here(tmp_path):
    path = _run(tmp_path)
    logs = tmp_path / "logs"
    name = path.relative_to(logs).as_posix()
    assert not sync.packed_here(logs, name)
    ls.compact(logs)
    assert sync.packed_here(logs, name)
    assert not sync.packed_here(logs, name.replace("events_", "run_"))
    assert sync.run_ids([name + ".gz"]) == [STAMP]


def test_the_alert_command_of_the_health_report_opens_the_packed_file():
    assert _alert_command("nan", "logs/events_x.jsonl").endswith("' logs/events_x.jsonl")
    assert _alert_command("nan", "logs/events_x.jsonl.gz").startswith("zcat logs/events_x.jsonl.gz | jq")


# ── how it is used ────────────────────────────────────────────────────────────

def test_the_command_reports_what_it_did(tmp_path):
    from src.cli import app
    path = _run(tmp_path)
    args = ["compact", "--logs", str(tmp_path / "logs")]
    dry = CliRunner().invoke(app, [*args, "--dry-run"])
    assert "Would free" in dry.output
    assert path.exists()
    assert "events compressed: 1" in CliRunner().invoke(app, args).output
    assert not path.exists()


def test_after_a_training_it_never_fails(tmp_path, monkeypatch):
    _run(tmp_path)
    assert "liberados" in ls.compact_quietly(tmp_path / "logs")
    assert ls.compact_quietly(tmp_path / "logs") is None
    for error in (ZeroDivisionError, KeyboardInterrupt):
        def fail(*_a, error=error):
            raise error
        monkeypatch.setattr(ls, "compact", fail)
        assert ls.compact_quietly(tmp_path / "logs") is None
