"""Notas del speedup: entre máquinas distintas no se compara ni se da el % del ideal."""
from pathlib import Path

from src.views.compare_speedup import speedup_notes
from src.runs.run_registry import RunInfo


def _run(ts, env="verode", mode="single", model="swinv2_tiny_window8_256"):
    return RunInfo(timestamp=ts, log_path=Path(f"/nonexistent/train_{ts}.log"), trace_mode="simple",
                   env=env, dataset="panda", model=model, mode=mode, precision="amp")


def test_same_machine_ddp_reports_the_share_of_ideal():
    notes = speedup_notes(_run("b", mode="ddp"), _run("a"), 1.8)
    assert notes == ["90% of ideal 2x"]


def test_other_machine_is_flagged_and_gets_no_share_of_ideal():
    notes = speedup_notes(_run("b", env="kaggle", mode="ddp"), _run("a"), 0.62)
    assert notes == ["different machine (kaggle vs verode), not comparable"]
