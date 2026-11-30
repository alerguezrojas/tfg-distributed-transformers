"""Seguimiento de runs en la web (AppTest) sobre un logs/ sintético con un run en curso, uno
terminado y otro fallido: cabecera de la página Run, tarjeta de "Running now" y botón Open."""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "src" / "web" / "app.py")
FIXTURE = ROOT / "tests" / "fixtures" / "events_17102026_120000.jsonl"
_RUNNING, _DONE, _FAILED = "17102026_120000", "16102026_090000", "15102026_080000"
_FOLDER = "logs/local/medmnist_chest/single/vit_tiny_patch16_224"


def _line(**kw) -> str:
    return json.dumps({"v": 1, "time": 1000.0, **kw}) + "\n"


def _finished(status: str, **end) -> str:
    return (_line(type="run_start", dataset="medmnist_chest", model="vit_tiny_patch16_224",
                  mode="single", epochs=2, select_metric="f1", task="multilabel", classes=["a"])
            + _line(type="epoch_start", epoch=1, epochs=2)
            + _line(type="epoch_end", epoch=1, epochs=2, train={"loss": 0.3, "f1": 0.3},
                    val={"loss": 0.2, "f1": 0.4, "auc": 0.7}, epoch_time_s=30.0, best=0.4,
                    is_best=True)
            + _line(type="run_end", status=status, epochs_run=1, best=0.4, total_time_s=31.0,
                    **end))


@pytest.fixture(scope="module")
def live_root(tmp_path_factory):
    import streamlit as st
    from src.web.ui import helpers

    root = tmp_path_factory.mktemp("liveroot")
    folder = root / _FOLDER
    folder.mkdir(parents=True)
    for ts in (_RUNNING, _DONE, _FAILED):
        (folder / f"train_{ts}.log").write_text("x\n", encoding="utf-8")
    shutil.copy(FIXTURE, folder / f"events_{_RUNNING}.jsonl")      # mtime = now → active
    (folder / f"events_{_DONE}.jsonl").write_text(_finished("completed"), encoding="utf-8")
    (folder / f"events_{_FAILED}.jsonl").write_text(
        _finished("failed", error="CUDA out of memory"), encoding="utf-8")
    old = time.time() - 3600       # the logs of the finished runs were written long ago
    for ts in (_DONE, _FAILED):
        os.utime(folder / f"train_{ts}.log", (old, old))
        os.utime(folder / f"events_{ts}.jsonl", (old, old))
    old_root = helpers.ROOT
    helpers.ROOT = root
    st.cache_data.clear()
    yield root
    helpers.ROOT = old_root
    st.cache_data.clear()


def _labels(root: Path) -> dict[str, str]:
    from src.web.run_registry import discover_runs
    return {r.timestamp: r.label for r in discover_runs(root)}


def _run_page(root: Path, ts: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["tab"] = "run"
    if ts:
        at.session_state["run_label"] = _labels(root)[ts]
    at.run()
    return at


def _metrics(at: AppTest) -> dict:
    return {m.label: m.value for m in at.metric}


def _status_line(at: AppTest) -> str:
    return next(m.value for m in at.markdown if m.value.startswith("<span class='pv-status'>"))


def test_run_page_defaults_to_the_newest_run_and_follows_it(live_root):
    at = _run_page(live_root)
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox(key="run_picker").value == _labels(live_root)[_RUNNING]
    line = _status_line(at)
    assert "Running" in line and "Epoch 2 of 5" in line
    m = _metrics(at)
    assert m["Best val AUC (epoch 2)"] == "0.780"
    assert "Expected end" in m or "Duration" in m
    bar = at.get("progress")
    assert bar and "2 of 5 epochs" in bar[0].proto.text


def test_finished_run_shows_status_and_no_progress_bar(live_root):
    at = _run_page(live_root, _DONE)
    assert not at.exception
    assert "Finished in" in _status_line(at)
    assert not at.get("progress") and not at.error


def test_failed_run_says_why(live_root):
    at = _run_page(live_root, _FAILED)
    assert not at.exception
    line = _status_line(at)
    assert "Failed" in line and "out of memory" in line


def test_stalled_when_file_is_old(live_root):
    folder = live_root / _FOLDER
    old = folder / "events_14102026_070000.jsonl"
    (folder / "train_14102026_070000.log").write_text("x\n", encoding="utf-8")
    shutil.copy(FIXTURE, old)
    past = time.time() - 3600
    os.utime(old, (past, past))
    os.utime(folder / "train_14102026_070000.log", (past, past))
    try:
        import streamlit as st
        st.cache_data.clear()                      # the run list is cached for a minute
        at = _run_page(live_root, "14102026_070000")
        assert not at.exception
        line = _status_line(at)
        assert "Stalled" in line and "No updates since" in line
    finally:
        old.unlink()
        (folder / "train_14102026_070000.log").unlink()
        st.cache_data.clear()


def test_runs_page_lists_the_run_in_progress_and_open_goes_to_it(live_root):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Running now" in m.value for m in at.markdown)
    assert not any(c.value == "No run in progress." for c in at.caption)
    card = " ".join(m.value for m in at.markdown)
    assert "Running" in card and "Epoch 2 of 5" in card
    assert any("2 of 5 epochs" in b.proto.text for b in at.get("progress"))
    at.button(key=f"open_{_RUNNING}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["run_label"] == _labels(live_root)[_RUNNING]
    assert any(s.key == "run_picker" for s in at.selectbox)         # on the Run page now


def test_no_runs_says_so(tmp_path):
    import streamlit as st
    from src.web.ui import helpers

    (tmp_path / "logs").mkdir()
    old = helpers.ROOT
    helpers.ROOT = tmp_path
    st.cache_data.clear()
    try:
        runs = AppTest.from_file(APP, default_timeout=60)
        runs.run()
        assert not runs.exception
        assert any("No runs found" in i.value for i in runs.info)
        page = _run_page(tmp_path)
        assert not page.exception
        assert any("No runs found" in i.value for i in page.info)
    finally:
        helpers.ROOT = old
        st.cache_data.clear()
