"""Coste medido de registrar (src/analysis/inspection_cost.py y la ruta /api/launch/check)."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import pytest

from src.analysis import inspection_cost as ic
from src.analysis.inspection_cost import RunMeasure

ROOT = Path(__file__).resolve().parents[2]
VIT = "vit_tiny_patch16_224"


def _run(run_id, model=VIT, *, epoch_s=10.0, capture_s=None, deep=False, dataset="d", env="local",
         strategy="single", precision="fp32", batch_size=64, n_train=1000, img_size=224, sort_key=None):
    return RunMeasure(run_id, model, dataset, env, strategy, precision, deep, epoch_s, capture_s,
                      batch_size, n_train, img_size, sort_key or run_id)


def test_monitor_cost_is_the_capture_over_the_epoch_of_the_same_model():
    runs = [_run("01", capture_s=1.0), _run("02", capture_s=3.0, epoch_s=20.0),
            _run("03", model="resnet50", capture_s=9.0)]
    c = ic.monitor_cost(runs, VIT)
    assert (c.scope, c.n_runs, c.models) == ("model", 2, (VIT,))
    assert c.capture_s == pytest.approx(2.0) and c.epoch_s == pytest.approx(15.0)
    assert c.capture_pct == pytest.approx(statistics.median([10.0, 15.0]))


def test_monitor_cost_falls_back_to_the_family_and_then_to_other_models_and_says_so():
    family = ic.monitor_cost([_run("01", model="vit_base_patch16_224", capture_s=1.0)], VIT)
    assert family.scope == "family" and family.models == ("vit_base_patch16_224",)
    other = ic.monitor_cost([_run("01", model="resnet50", capture_s=1.0)], VIT)
    assert other.scope == "other"


def test_a_pretrained_tag_does_not_make_it_another_model():
    c = ic.monitor_cost([_run("01", model=VIT + ".augreg_in21k", capture_s=1.0)], VIT)
    assert c.scope == "model"


def test_no_comparable_run_gives_none():
    assert ic.monitor_cost([_run("01")], VIT) is None                     # nobody recorded captures
    assert ic.monitor_cost([_run("01", capture_s=1.0, epoch_s=None)], VIT) is None
    assert ic.monitor_cost([], VIT) is None
    assert ic.deep_cost([_run("01", deep=True)], VIT) is None             # deep with no baseline
    assert ic.deep_cost([_run("01")], VIT) is None                        # baseline with no deep


def test_deep_cost_is_the_ratio_against_the_same_configuration():
    runs = [_run("01", deep=True, epoch_s=30.0), _run("02", epoch_s=10.0),
            _run("03", deep=True, epoch_s=50.0, dataset="other"), _run("04", epoch_s=10.0, dataset="other"),
            _run("05", deep=True, epoch_s=99.0, env="verode")]            # no baseline in its configuration
    c = ic.deep_cost(runs, VIT)
    assert c.scope == "model" and c.n_runs == 4
    assert c.factor == pytest.approx(statistics.median([3.0, 5.0]))
    assert "05" not in c.run_ids


def test_deep_pairs_must_agree_on_the_monitor():
    runs = [_run("01", deep=True, epoch_s=30.0), _run("02", epoch_s=11.0, capture_s=1.0)]
    assert ic.deep_cost(runs, VIT) is None                 # the monitor's own cost would be in the ratio
    both = runs + [_run("03", deep=True, epoch_s=33.0, capture_s=1.0)]
    assert ic.deep_cost(both, VIT).factor == pytest.approx(3.0)       # 33 / 11, monitor on both sides


@pytest.mark.parametrize("other", [dict(batch_size=128), dict(n_train=500), dict(img_size=384)])
def test_deep_pairs_must_agree_on_batch_images_and_resolution(other):
    runs = [_run("01", deep=True, epoch_s=30.0), _run("02", epoch_s=10.0, **other)]
    assert ic.deep_cost(runs, VIT) is None                 # the key is not relaxed: no figure


def test_runs_without_a_model_are_ignored():
    assert ic.monitor_cost([_run("01", model="", capture_s=1.0)], "") is None
    assert ic.deep_cost([_run("01", model="", deep=True), _run("02", model="")], "") is None


def test_evidence_lists_the_newest_runs_by_date_not_by_text():
    # DDMMYYYY stamps: "25102026" sorts after "03122026" as text, but October is older than December
    runs = [_run("25102026_100000", capture_s=1.0, sort_key="20261025_100000"),
            _run("03122026_100000", capture_s=1.0, sort_key="20261203_100000")]
    assert ic.monitor_cost(runs, VIT).run_ids == ("03122026_100000", "25102026_100000")


def test_overhead_only_looks_up_what_is_on():
    runs = [_run("01", capture_s=1.0), _run("02", deep=True, epoch_s=30.0), _run("03")]
    assert ic.overhead(runs, VIT, monitor=False, deep=False) == (None, None)
    m, d = ic.overhead(runs, VIT, monitor=True, deep=False)
    assert m is not None and d is None
    m, d = ic.overhead(runs, VIT, monitor=False, deep=True)
    assert m is None and d.factor == pytest.approx(3.0)


def test_reference_matches_its_source_csv():
    path = ROOT / ic.REFERENCE_SOURCE
    if not path.exists():
        pytest.skip("no source CSV")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))

    def mean(option):
        return statistics.fmean(float(r["train_s_epoch2"]) for r in rows if r["option"] == option)

    assert 100 * (mean("monitor") / mean("simple") - 1) == pytest.approx(ic.REFERENCE_MONITOR_PCT, abs=0.5)
    assert mean("deep_grad") / mean("simple") == pytest.approx(ic.REFERENCE_DEEP_FACTOR, abs=0.05)


# ── API: /api/launch/check ──────────────────────────────────────────────────────────────────

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.api.service import RunStore  # noqa: E402


def _events(stamp, *, capture=None, epochs=3, end="completed"):
    base = {"v": 1, "time": 1_700_000_000.0}
    evs = [{**base, "type": "run_start", "run_id": stamp, "dataset": "medmnist_breast", "task": "binary",
            "ordinal": False, "classes": ["m"], "model": VIT, "mode": "single", "world_size": 1,
            "select_metric": "auc", "epochs": epochs, "config": {"training": {"epochs": epochs}}}]
    for ep in range(1, epochs + 1):
        evs.append({**base, "type": "epoch_start", "epoch": ep, "epochs": epochs})
        evs.append({**base, "type": "epoch_end", "epoch": ep, "epochs": epochs, "epoch_time_s": 10.0,
                    "train": {"loss": 1.0}, "val": {"loss": 1.0, "auc": 0.6}, "best": 0.6, "is_best": True})
        if capture is not None:
            evs.append({**base, "type": "inspection", "epoch": ep, "file": "x.npz", "seconds": capture})
    evs.append({**base, "type": "run_end", "status": end, "total_time_s": 30.0})
    return evs


def _write(root, stamp, events):
    folder = root / "logs" / "local" / "medmnist_breast" / "single" / VIT
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{stamp}.log").write_text("x\n", encoding="utf-8")
    (folder / f"events_{stamp}.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n",
                                                  encoding="utf-8")


def test_store_measures_finished_runs_only(tmp_path):
    _write(tmp_path, "01122026_100000", _events("01122026_100000", capture=2.0))
    _write(tmp_path, "02122026_100000", _events("02122026_100000", end=""))      # no run_end, fresh
    (tmp_path / "logs" / "local" / "medmnist_breast" / "single" / VIT /
     "events_02122026_100000.jsonl").touch()
    measures = RunStore(tmp_path, registry_ttl_s=0).measures()
    done = [m for m in measures if m.run_id == "01122026_100000"]
    assert len(done) == 1
    assert done[0].epoch_s == pytest.approx(10.0) and done[0].capture_s == pytest.approx(2.0)
    assert not done[0].deep


@pytest.fixture
def client(tmp_path):
    _write(tmp_path, "01122026_100000", _events("01122026_100000", capture=2.0))
    return TestClient(create_app(tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")


def _form(client, *, monitor=False, trace="simple"):
    configs = client.get("/api/launch/options").json()["configs"]
    body = {"strategy": "single", "config": configs[0]["path"],
            "logging": {"preset": "custom", "monitor": monitor, "trace": trace}}
    headers = {"X-Paravit-Action": "check"}
    return client.post("/api/launch/check", json=body, headers=headers)


def test_check_has_no_overhead_when_nothing_is_recorded(client):
    res = _form(client)
    assert res.status_code == 200, res.text
    assert res.json()["overhead"] is None


def test_check_reports_the_measured_capture_cost_with_its_reference(client):
    res = _form(client, monitor=True)
    assert res.status_code == 200, res.text
    o = res.json()["overhead"]
    assert o is not None and o["monitor_on"] and not o["deep_on"] and o["deep"] is None
    assert o["monitor"]["capture_s"] == pytest.approx(2.0)          # the only run: scope depends on the config's model
    assert o["monitor"]["capture_pct"] == pytest.approx(20.0)
    assert o["monitor"]["scope"] in ("model", "family", "other")
    assert o["reference_monitor_pct"] == pytest.approx(ic.REFERENCE_MONITOR_PCT)
    assert o["reference_source"] == ic.REFERENCE_SOURCE


def test_check_says_there_is_nothing_measured_for_deep(client):
    o = _form(client, trace="deep").json()["overhead"]
    assert o["deep_on"] and o["deep"] is None and o["reference_deep_factor"] == pytest.approx(3.0)
