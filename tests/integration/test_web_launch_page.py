"""The Launch page (AppTest) with simulated hardware and a simulated runner: nothing is started."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.jobs import hardware, preflight, runner  # noqa: E402
from src.jobs.hardware import GpuInfo  # noqa: E402
from src.web import launch_form  # noqa: E402
from src.web.tabs import launch  # noqa: E402

SCRIPT = """
from src.web.tabs import launch
from src.web.ui.context import DashboardContext
launch.render(DashboardContext(runs=[], selected_run=None, run=None))
"""
FREE = GpuInfo(0, "NVIDIA GeForce RTX 3060 Ti", 8192, 10, 0)
BUSY = GpuInfo(0, "NVIDIA GeForce RTX 3060 Ti", 8192, 4765, 87, (123,))


@pytest.fixture
def env(monkeypatch, tmp_path):
    """No real GPU, no real jobs, no torch: everything the page reads is simulated."""
    state = SimpleNamespace(gpus=[], launched=[], stopped=[])
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: state.gpus)
    monkeypatch.setattr(runner, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(runner, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(preflight, "_check_dataset",
                        lambda spec: preflight.Check("dataset", True, "found"))
    monkeypatch.setattr(launch, "_dataset_info", lambda name: (3, 19))
    monkeypatch.setattr(launch, "_config_sizes", lambda path: launch_form.DatasetSize(118061, 59000, "the config's metadata"))

    def fake_launch(spec, jobs_dir=None):
        state.launched.append(spec)
        return SimpleNamespace(id="30112026_120000_abcd")
    monkeypatch.setattr(runner, "launch", fake_launch)
    monkeypatch.setattr(runner, "stop", lambda job_id, **kw: state.stopped.append(job_id))
    return state


def _run() -> AppTest:
    at = AppTest.from_string(SCRIPT, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def _texts(at) -> str:
    return " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)


def _launch_button(at):
    return next(b for b in at.button if b.key == "launch_button")


def test_without_gpu_it_estimates_but_cannot_launch(env):
    at = _run()
    assert any("No NVIDIA GPU detected" in m.value for m in at.markdown)
    assert any("Time per epoch" in m.value for m in at.markdown)            # estimate still shown
    assert _launch_button(at).disabled
    assert any("Command" in m.value for m in at.markdown)


def test_busy_gpu_is_shown_and_blocks_the_launch(env):
    env.gpus = [BUSY]
    at = _run()
    assert _launch_button(at).disabled                                      # no GPU selected
    at.multiselect(key="launch_gpus_single").set_value([0]).run()
    assert not at.exception
    assert "in use" in _texts(at) and _launch_button(at).disabled


def test_free_gpu_is_preselected_and_the_button_is_enabled(env):
    env.gpus = [FREE]
    at = _run()
    assert at.multiselect(key="launch_gpus_single").value == [0]
    assert not _launch_button(at).disabled
    assert "Pass" in _texts(at) and "Fail" not in _texts(at)
    assert any("CUDA_VISIBLE_DEVICES=0" in c.value for c in at.code)


def test_launch_goes_through_the_confirmation_and_starts_one_job(env):
    env.gpus = [FREE]
    at = _run()
    _launch_button(at).click().run()
    assert any(b.key == "launch_confirm" for b in at.button)                # the dialog is open
    assert any("separate process" in c.value for c in at.caption)
    assert env.launched == []                                               # nothing started yet


def test_confirming_starts_the_job_and_the_page_announces_it(env, monkeypatch):
    env.gpus = [FREE]
    values = launch_form.FormValues("single", "configs/train.yaml", None, (0,))
    spec = launch_form.build_spec(values)
    monkeypatch.setattr(launch.st, "session_state", {})
    monkeypatch.setattr(launch.st, "rerun", lambda *a, **k: None)
    launch._launch(spec, "cmd")                    # what the dialog's confirm button calls
    assert env.launched == [spec] and spec.validate() == []
    at = AppTest.from_string(SCRIPT, default_timeout=60)
    at.session_state["launch_last_job"] = "30112026_120000_abcd"
    at.run()
    assert not at.exception
    assert any("Job 30112026_120000_abcd started" in s.value for s in at.success)


def test_the_button_does_not_launch_when_validation_fails(env):
    env.gpus = [FREE]
    at = _run()
    at.selectbox(key="launch_precision_configs/train.yaml").set_value("fp32")
    at.text_input(key="launch_set_configs/train.yaml_training.lr").set_value("-1").run()
    assert not at.exception
    assert _launch_button(at).disabled and "Fail" in _texts(at)
    assert env.launched == []


def test_double_submit_is_ignored(env, monkeypatch):
    env.gpus = [FREE]
    at = AppTest.from_string(SCRIPT + "\nimport streamlit as st\n", default_timeout=60)
    at.run()
    spec = launch_form.build_spec(launch_form.FormValues("single", "configs/train.yaml", None, (0,)))
    fake_state = {}
    monkeypatch.setattr(launch.st, "session_state", fake_state)
    monkeypatch.setattr(launch.st, "rerun", lambda *a, **k: None)
    launch._launch(spec, "cmd")
    launch._launch(spec, "cmd")
    assert len(env.launched) == 1


def test_jobs_list_shows_a_running_job_and_stop_asks_first(env, tmp_path, monkeypatch):
    job = {"id": "30112026_120000_abcd", "command": ["python", "scripts/train_single_gpu.py"],
           "gpus": [0], "started": 1.0, "status": runner.RUNNING, "run_stamp": None}
    monkeypatch.setattr(runner, "list_jobs", lambda jobs_dir=None: [job])
    monkeypatch.setattr(runner, "attach_run", lambda job_id, **kw: None)
    monkeypatch.setattr(runner, "tail", lambda job_id, lines=50, jobs_dir=None: "epoch 1 done")
    at = _run()
    assert any("30112026_120000_abcd" in m.value for m in at.markdown)
    stop = next(b for b in at.button if b.key.endswith("_ask"))
    stop.click().run()
    assert env.stopped == []                                                # asks first
    next(b for b in at.button if b.key.endswith("_yes")).click().run()
    assert env.stopped == ["30112026_120000_abcd"]


def test_no_jobs_message(env):
    assert any("No jobs launched" in m.value for m in _run().markdown)
