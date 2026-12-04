"""Tope de tamaño de lo que la web lee entero y sellos de tiempo duplicados (#336)."""
from __future__ import annotations

import json
import os

import pandas as pd

from src.web import size_limit
from src.web.events_reader import EventsFollower
from src.web.log_parser import load_epoch_frame, parse_log
from src.web.run_registry import RunInfo, discover_runs
from src.web.run_summary import fold_events, summarize
from src.web.runs_table import table_rows

STAMP = "01122026_100000"


def _event(type_, **fields):
    return json.dumps({"v": 1, "type": type_, "time": 1_800_000_000.0, **fields})


def _events_file(path, n=3):
    lines = [_event("run_start", epochs=n)]
    lines += [_event("epoch_end", epoch=i, epochs=n, train={"loss": 1.0}, val={"loss": 1.0})
              for i in range(1, n + 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ── Tope de tamaño ────────────────────────────────────────────────────────────

def test_size_limit_default_and_environment(monkeypatch):
    monkeypatch.delenv(size_limit.ENV_VAR, raising=False)
    assert size_limit.max_bytes() == 1 << 30
    monkeypatch.setenv(size_limit.ENV_VAR, "4096")
    assert size_limit.max_bytes() == 4096
    for bad in ("", "abc", "0", "-5"):
        monkeypatch.setenv(size_limit.ENV_VAR, bad)
        assert size_limit.max_bytes() == 1 << 30


def test_too_large_note(tmp_path):
    f = tmp_path / "x.log"
    f.write_bytes(b"a" * 100)
    assert size_limit.too_large_note(f, 100) is None
    assert "too large for the web" in size_limit.too_large_note(f, 99)
    assert size_limit.too_large_note(tmp_path / "missing", 1) is None


def test_fold_events_over_the_limit_reads_nothing(tmp_path):
    ev = tmp_path / f"events_{STAMP}.jsonl"
    _events_file(ev)
    full = fold_events(ev)
    assert len(full.epoch_ends) == 3 and full.too_large == ""
    small = fold_events(ev, max_bytes=10)
    assert small.epoch_ends == [] and small.n_events == 0 and "too large" in small.too_large


def test_follower_marks_the_run_and_does_not_advance(tmp_path):
    ev = tmp_path / f"events_{STAMP}.jsonl"
    _events_file(ev)
    f = EventsFollower(ev, max_bytes=10)
    assert f.poll() == 0 and f.offset == 0 and f.state.too_large


def test_parse_log_over_the_limit_returns_an_empty_marked_frame(tmp_path):
    log = tmp_path / f"train_{STAMP}.log"
    log.write_text("── Epoch 1/2\n" * 50, encoding="utf-8")
    df = parse_log(log, max_bytes=10)
    assert df.empty and "too large" in df.attrs["too_large"]
    assert "too_large" not in parse_log(log).attrs


def test_load_epoch_frame_uses_the_environment_limit(tmp_path, monkeypatch):
    log = tmp_path / f"train_{STAMP}.log"
    log.write_text("x" * 200, encoding="utf-8")
    monkeypatch.setenv(size_limit.ENV_VAR, "50")
    assert "too large" in load_epoch_frame(str(log), None).attrs["too_large"]


def _run(tmp_path, events=None):
    log = tmp_path / f"train_{STAMP}.log"
    log.write_text("x\n", encoding="utf-8")
    old = 1_800_000_000.0 - 7200
    os.utime(log, (old, old))
    run = RunInfo(timestamp=STAMP, log_path=log, trace_mode="simple", dataset="medmnist_breast",
                  model="vit_tiny_patch16_224")
    run.events_path = events
    return run


def test_summary_of_a_run_too_large_for_the_web(tmp_path):
    ev = tmp_path / f"events_{STAMP}.jsonl"
    _events_file(ev)
    run = _run(tmp_path, ev)
    s = summarize(run, None, fold_events(ev, max_bytes=10), now=1_800_000_000.0)
    assert s.state == "unknown" and s.verdict.headline == "Too large for the web"
    assert "too large" in s.verdict.problems[0] and s.epochs_done == 0
    # the same for a log over the limit with no events
    big = pd.DataFrame()
    big.attrs["too_large"] = "x.log is 2.0 GB, too large for the web."
    s = summarize(_run(tmp_path), big, None, now=1_800_000_000.0)
    assert s.verdict.headline == "Too large for the web"


# ── Sellos duplicados ────────────────────────────────────────────────────────

def _folder(root, model):
    folder = root / "logs" / "local" / "single" / model
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{STAMP}.log").write_text("x\n", encoding="utf-8")
    (folder / f"epoch_metrics_{STAMP}.csv").write_text("epoch\n1\n", encoding="utf-8")
    (folder / f"test_{STAMP}.csv").write_text("a\n1\n", encoding="utf-8")
    _events_file(folder / f"events_{STAMP}.jsonl")
    return folder


def test_same_stamp_in_two_folders_are_two_runs_with_their_own_artifacts(tmp_path):
    a, b = _folder(tmp_path, "vit_tiny_patch16_224"), _folder(tmp_path, "vit_small_patch16_224")
    runs = discover_runs(tmp_path)
    assert len(runs) == 2
    by_dir = {r.log_path.parent: r for r in runs}
    for folder in (a, b):
        r = by_dir[folder]
        assert r.events_path.parent == folder and r.epoch_csv_path.parent == folder
        assert [p.parent for p in r.test_csv_paths] == [folder]
    ids = [r.run_id for r in runs]
    assert len(set(ids)) == 2 and all(i.startswith(STAMP + "-") for i in ids)
    assert ids == [r.run_id for r in discover_runs(tmp_path)]            # stable between scans
    assert {r.timestamp for r in runs} == {STAMP}                         # file names keep it


def test_a_unique_stamp_keeps_its_plain_id_and_a_detached_artifact_still_attaches(tmp_path):
    folder = tmp_path / "logs" / "local" / "single" / "m"
    folder.mkdir(parents=True)
    (folder / f"train_{STAMP}.log").write_text("x\n", encoding="utf-8")
    other = tmp_path / "logs" / "local" / "single" / "elsewhere"
    other.mkdir()
    _events_file(other / f"events_{STAMP}.jsonl")
    (run,) = discover_runs(tmp_path)
    assert run.run_id == STAMP and run.dup_tag == ""
    assert run.events_path == other / f"events_{STAMP}.jsonl"


def test_a_detached_artifact_of_an_ambiguous_stamp_is_nobodys(tmp_path):
    _folder(tmp_path, "vit_tiny_patch16_224")
    _folder(tmp_path, "vit_small_patch16_224")
    stray = tmp_path / "logs" / "local" / "stray"
    stray.mkdir()
    (stray / f"batch_metrics_{STAMP}.csv").write_text("a\n1\n", encoding="utf-8")
    assert all(r.batch_csv_path is None for r in discover_runs(tmp_path))


def test_the_runs_table_warns_about_duplicated_stamps(tmp_path):
    _folder(tmp_path, "vit_tiny_patch16_224")
    _folder(tmp_path, "vit_small_patch16_224")
    runs = discover_runs(tmp_path)
    summaries = {r.run_id: summarize(r, None, fold_events(r.events_path)) for r in runs}
    rows = table_rows(runs, summaries)
    assert all("same timestamp" in row["Summary"] for row in rows)


def test_a_huge_log_does_not_hide_a_run_with_readable_events(tmp_path):
    ev = tmp_path / f"events_{STAMP}.jsonl"
    _events_file(ev)
    big = pd.DataFrame()
    big.attrs["too_large"] = "x.log is 2.0 GB, too large for the web."
    s = summarize(_run(tmp_path, ev), big, fold_events(ev), now=1_800_000_000.0)
    assert s.verdict.headline != "Too large for the web" and s.epochs_done == 3


def test_log_lines_skip_a_log_over_the_limit(tmp_path, monkeypatch):
    from src.web.ui.helpers import _read_log_tail, log_lines
    log = tmp_path / f"train_{STAMP}.log"
    log.write_text("a\nb\n" * 50, encoding="utf-8")
    assert len(log_lines(log)) == 100
    monkeypatch.setenv(size_limit.ENV_VAR, "20")
    assert log_lines(log) == [] and _read_log_tail(log) == ""


def _dup_in_envs(root):
    for env in ("local", "verode"):
        folder = root / "logs" / env / "single" / "vit_tiny_patch16_224"
        folder.mkdir(parents=True)
        (folder / f"train_{STAMP}.log").write_text("x\n", encoding="utf-8")


def test_duplicated_runs_of_the_same_model_in_two_envs_have_distinct_labels(tmp_path):
    _dup_in_envs(tmp_path)
    runs = discover_runs(tmp_path)
    assert len({r.label for r in runs}) == 2 and len({r.run_id for r in runs}) == 2
    assert all(r.label.endswith(f"[{r.dup_tag}]") for r in runs)
    assert len({r.seed_group_key for r in runs}) == 2


def test_a_tag_collision_lengthens_the_tag(tmp_path, monkeypatch):
    import src.web.run_registry as reg
    monkeypatch.setattr(reg, "_ID_TAG_LEN", 0)          # every 0-digit tag collides
    _dup_in_envs(tmp_path)
    runs = reg.discover_runs(tmp_path)
    assert len({r.run_id for r in runs}) == 2
