"""``paravit health``: informe de salud de un run (src/api/run_health.py) con runs sintéticos."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
from typer.testing import CliRunner

pytest.importorskip("fastapi")

from src import cli  # noqa: E402
from src.api.service import RunStore  # noqa: E402
from src.api import run_health as rh  # noqa: E402

STAMP = "01122026_100000"
OLD = 1_700_000_000.0
FOLDER = ("logs", "local", "medmnist_breast", "single", "vit_tiny_patch16_224")
EPOCHS = 3


def _ev(type_, **fields):
    return {"v": 1, "type": type_, "time": OLD, **fields}


def _events(alerts=(), *, end="completed"):
    evs = [_ev("run_start", run_id=STAMP, dataset="medmnist_breast", task="binary", ordinal=False,
               classes=["malignant"], model="vit_tiny_patch16_224", mode="single", world_size=1,
               select_metric="auc", epochs=EPOCHS, config={"training": {"epochs": EPOCHS}})]
    for ep in range(1, EPOCHS + 1):
        evs.append(_ev("epoch_start", epoch=ep, epochs=EPOCHS))
        evs += [a for a in alerts if a["epoch"] == ep]
        evs.append(_ev("epoch_end", epoch=ep, epochs=EPOCHS, epoch_time_s=2.0, train={"loss": 1.0 / ep},
                       val={"loss": 1.1 / ep, "auc": 0.5 + 0.1 * ep}, best=0.5 + 0.1 * ep, is_best=True))
    if end:
        evs.append(_ev("run_end", status=end, total_time_s=6.0))
    return evs


def _alert(code, level, epoch):
    return _ev("alert", level=level, code=code, epoch=epoch, batch=None, group=None, value=1.5,
               threshold=1.0, message=f"{code} message")


def make_run(root, events=None, *, stamp=STAMP, with_events=True):
    folder = root.joinpath(*FOLDER)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{stamp}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    if with_events:
        lines = "\n".join(json.dumps(e) for e in (events or _events()))
        (folder / f"events_{stamp}.jsonl").write_text(lines + "\n", encoding="utf-8")
    return folder


def _report(root, spec=STAMP):
    store = RunStore(root, registry_ttl_s=0)
    return rh.build(store, rh.resolve(store, spec))


def test_clean_run_has_no_findings(tmp_path):
    make_run(tmp_path)
    r = _report(tmp_path)
    assert (r.status, r.state, r.findings, r.exit_code) == ("finished", "completed", [], 0)
    assert r.best["metric"] == "AUC" and r.best["epoch"] == EPOCHS and r.alerts_available
    assert r.epochs == {"done": EPOCHS, "planned": EPOCHS, "duration_s": 6.0}
    assert "Alerts:   none" in rh.render_text(r)


def test_alerts_are_grouped_with_count_first_epoch_and_proof(tmp_path):
    alerts = [_alert("grad_explosion", "warning", 2), _alert("grad_explosion", "warning", 3),
              _alert("overfitting", "warning", 3)]
    make_run(tmp_path, _events(alerts))
    r = _report(tmp_path)
    by = {f.code: f for f in r.findings}
    g = by["grad_explosion"]
    assert (g.count, g.first_epoch, g.serious, g.level) == (2, 2, True, "warning")
    assert g.evidence["value"] == pytest.approx(1.5) and g.evidence["threshold"] == pytest.approx(1.0)
    assert g.page == f"/runs/{STAMP}/inside" and "grad_explosion" in g.command
    assert by["overfitting"].page == f"/runs/{STAMP}/training"
    assert r.exit_code == 0                        # warnings never fail the command
    text = rh.render_text(r)
    assert "grad_explosion  x2, first at epoch 2" in text and "proof: value 1.5 vs threshold 1" in text


def test_critical_alert_sets_the_exit_code_and_goes_first(tmp_path):
    alerts = [_alert("overfitting", "warning", 1), _alert("nan_loss", "critical", 2)]
    make_run(tmp_path, _events(alerts, end="failed"))
    r = _report(tmp_path)
    assert r.critical and r.exit_code == rh.EXIT_CRITICAL
    assert r.findings[0].code == "nan_loss"
    assert r.to_dict()["critical"] is True


def test_run_without_events_says_alerts_are_not_available(tmp_path):
    make_run(tmp_path, with_events=False)
    r = _report(tmp_path)
    assert not r.alerts_available and r.findings == [] and r.notes
    assert "not available" in rh.render_text(r)
    assert rh.render_text(r).count("no events file") == 1


def test_status_of_a_failed_run(tmp_path):
    make_run(tmp_path, _events(end="failed"))
    assert _report(tmp_path).status == "failed"


def test_resolve_by_stamp_file_and_folder(tmp_path):
    folder = make_run(tmp_path)
    store = RunStore(tmp_path, registry_ttl_s=0)
    for spec in (STAMP, str(folder), str(folder / f"train_{STAMP}.log"), str(folder / f"events_{STAMP}.jsonl")):
        assert rh.resolve(store, spec).timestamp == STAMP
    with pytest.raises(rh.RunNotFound):
        rh.resolve(store, "02122026_000000")
    with pytest.raises(rh.RunNotFound):
        rh.resolve(store, str(tmp_path))


def test_ambiguous_stamp_lists_the_ids(tmp_path):
    make_run(tmp_path)
    other = tmp_path / "logs" / "kaggle" / "medmnist_breast" / "single" / "vit_tiny_patch16_224"
    other.mkdir(parents=True)
    (other / f"train_{STAMP}.log").write_text("x\n", encoding="utf-8")
    store = RunStore(tmp_path, registry_ttl_s=0)
    with pytest.raises(rh.RunNotFound, match="ambiguous"):
        rh.resolve(store, STAMP)


def test_json_schema_is_stable(tmp_path):
    make_run(tmp_path, _events([_alert("nan_loss", "critical", 1)]))
    d = _report(tmp_path).to_dict()
    assert list(d) == ["schema", "run", "status", "state", "verdict", "epochs", "best",
                       "alerts_available", "critical", "exit_code", "findings", "notes"]
    assert d["schema"] == rh.SCHEMA
    assert list(d["findings"][0]) == ["code", "level", "serious", "count", "first_epoch", "evidence", "where"]
    assert list(d["findings"][0]["where"]) == ["page", "command"]
    assert d["run"]["folder"] == "/".join(FOLDER) and d["run"]["events"].endswith(f"events_{STAMP}.jsonl")
    json.dumps(d)


def test_cli_exit_codes_and_json(tmp_path, monkeypatch):
    make_run(tmp_path, _events([_alert("nan_loss", "critical", 1)], end="failed"))
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    runner = CliRunner()
    res = runner.invoke(cli.app, ["health", STAMP, "--json"])
    assert res.exit_code == rh.EXIT_CRITICAL
    assert json.loads(res.stdout)["findings"][0]["code"] == "nan_loss"
    assert "nan_loss" in runner.invoke(cli.app, ["health", STAMP]).stdout
    assert runner.invoke(cli.app, ["health", "01012026_000000"]).exit_code == rh.EXIT_ERROR


def test_health_path_does_not_import_torch():
    code = "import sys, src.cli, src.api.run_health; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_failed_run_without_critical_alerts_exits_4(tmp_path):
    make_run(tmp_path, _events(end="failed"))
    r = _report(tmp_path)
    assert (r.status, r.critical, r.exit_code) == ("failed", False, rh.EXIT_FAILED)
    assert "Exit code: 4 (the run failed)" in rh.render_text(r)


def test_durations_are_rounded_as_the_web_does():
    # frontend/src/lib/utils.ts fmtDuration: 49 min for 2918 s, "1 h 02 min" for 3720 s
    assert [rh._duration(s) for s in (None, 0.4, 59.5, 90, 2918.01, 3720)] == [
        "duration unknown", "0 s", "60 s", "2 min", "49 min", "1 h 02 min"]
