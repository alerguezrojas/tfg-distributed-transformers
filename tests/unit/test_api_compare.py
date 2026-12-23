"""API de la página Compare (src/api/compare.py): runs de juguete de PANDA en una carpeta temporal.

Cada run tiene su ``run_start`` (semilla, estrategia), un CSV de épocas y, si hace falta, columnas de
energía. Se comprueba que los números coinciden con la lógica común de ``src/runs`` y ``src/views``
(``summary_frame``, ``metric_matrix``, ``compare_sentence``): no hay cálculos duplicados.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import compare  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.api.service import RunStore  # noqa: E402
from src.machine import DEFAULT_DATASET  # noqa: E402

DAY = "01122026"
MODEL = "vit_tiny_patch16_224"


def _make_run(root: Path, stamp: str, *, seed=42, mode="single", qwk=(0.4, 0.6, 0.7),
              epoch_time=10.0, energy=False, dataset="panda", perclass=None) -> str:
    folder = root / "logs" / "local" / dataset / mode / MODEL
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{stamp}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    start = {"v": 1, "type": "run_start", "time": 1_800_000_000.0, "run_id": stamp,
             "dataset": dataset, "task": "multiclass", "ordinal": True, "classes": ["a", "b"],
             "model": MODEL, "mode": mode, "world_size": 1, "select_metric": "qwk",
             "epochs": len(qwk), "config": {"training": {"epochs": len(qwk), "seed": seed}}}
    (folder / f"events_{stamp}.jsonl").write_text(json.dumps(start) + "\n", encoding="utf-8")
    cols = "epoch,train_loss,val_loss,val_f1,val_qwk,epoch_time_s"
    if energy:
        cols += ",energy_train_j,energy_eval_wh"
    rows = []
    for i, q in enumerate(qwk, start=1):
        row = f"{i},{1 / i},{1.1 / i},{q - 0.1},{q},{epoch_time}"
        rows.append(row + (",3600,0.5" if energy else ""))
    (folder / f"epoch_metrics_{stamp}.csv").write_text(cols + "\n" + "\n".join(rows) + "\n",
                                                       encoding="utf-8")
    if perclass:
        lines = ["epoch,class_name,class_idx,f1,precision,recall"]
        for ep in (1, 2):
            lines += [f"{ep},{name},{k},{f1 * ep / 2},0.5,0.5"
                      for k, (name, f1) in enumerate(perclass.items())]
        (folder / f"perclass_metrics_{stamp}.csv").write_text("\n".join(lines) + "\n",
                                                              encoding="utf-8")
    return f"{stamp}"


@pytest.fixture
def root(tmp_path):
    a = _make_run(tmp_path, f"{DAY}_100000", seed=42, qwk=(0.4, 0.6, 0.8), energy=True,
                  perclass={"ISUP 0": 0.9, "ISUP 1": 0.6, "ISUP 2": 0.0})
    b = _make_run(tmp_path, f"{DAY}_110000", seed=43, qwk=(0.5, 0.7, 0.7), energy=True,
                  perclass={"ISUP 0": 0.8, "ISUP 1": 0.5, "ISUP 2": 0.0})
    c = _make_run(tmp_path, f"{DAY}_120000", seed=42, mode="ddp", qwk=(0.4, 0.5, 0.6),
                  epoch_time=6.0)
    _make_run(tmp_path, f"{DAY}_130000", dataset="medmnist_breast")
    assert (a, b, c) == (f"{DAY}_100000", f"{DAY}_110000", f"{DAY}_120000")
    return tmp_path


@pytest.fixture
def client(root):
    return TestClient(create_app(root, dist=root / "no-dist"), base_url="http://127.0.0.1")


A, B, C, OTHER = (f"{DAY}_{t}" for t in ("100000", "110000", "120000", "130000"))


def test_selection_is_validated_against_the_registry(client):
    assert client.get("/api/compare", params={"runs": f"{A},{B}"}).status_code == 200
    assert client.get("/api/compare", params={"runs": ""}).status_code == 422
    assert client.get("/api/compare", params={"runs": "../etc/passwd"}).status_code == 422
    assert client.get("/api/compare", params={"runs": f"{A},01012026_000000"}).status_code == 404
    mixed = client.get("/api/compare", params={"runs": f"{A},{OTHER}"})
    assert mixed.status_code == 422 and "one dataset" in mixed.json()["detail"]
    many = ",".join(f"{DAY}_{i:06d}" for i in range(13))
    assert client.get("/api/compare", params={"runs": many}).status_code == 422


def test_repeated_ids_count_once(client):
    d = client.get("/api/compare", params={"runs": f"{A},{A},{B}"}).json()
    assert [r["id"] for r in d["runs"]] == [A, B]


def test_table_best_values_and_hidden_columns(client):
    d = client.get("/api/compare", params={"runs": f"{A},{B},{C}", "aggregate": "false"}).json()
    assert d["dataset"] == "panda" and d["metric_name"] == "QWK"
    cols = {c["key"]: c for c in d["table"]["columns"]}
    best_col = cols["Best val QWK"]
    assert best_col["result"] and best_col["best"] == [0]            # A reaches 0.8
    assert cols["Dataset"]["identical"] and cols["Dataset"]["result"] is False
    assert cols["Seeds"]["identical"] is False                          # 42, 43, 42
    assert cols["Energy (kWh)"]["empty"] is False
    assert cols["Test QWK"]["empty"] and cols["Test QWK"]["result"]    # nobody has a test result
    rows = {c["key"]: [r[i] for r in d["table"]["rows"]] for i, c in enumerate(d["table"]["columns"])}
    assert rows["Best val QWK"] == ["0.800", "0.700", "0.600"]
    assert rows["Train time"][0] == "30 s"
    assert rows["Energy (kWh)"][0] == "0.004" and rows["Energy (kWh)"][2] == "-"


def test_table_is_the_one_of_summary_frame(root):
    """The cells are those of ``summary_frame`` (only the status and the time are worded for the
    web v2)."""
    from src.views.compare_headline import series_entries
    from src.views.compare_summary import summary_frame
    from src.runs.log_parser import load_epoch_frame
    from src.runs.run_meta import QWK
    from src.runs.seed_agg import build_series

    store = RunStore(root)
    runs = compare.resolve_runs(store, f"{A},{B},{C}")
    view = compare.compare_view(store, runs, False)
    frames = {r.label: load_epoch_frame(str(r.log_path), str(r.epoch_csv_path)) for r in runs}
    series = build_series(runs, frames, aggregate=False)
    frame = summary_frame(series, QWK, series_entries(series, QWK, {}), QWK)
    for i, row in enumerate(view.table.rows):
        for key, cell in zip([c.key for c in view.table.columns], row):
            if key not in ("Status", "Train time"):
                assert cell == str(frame.iloc[i][key]), key


def test_seeds_are_averaged_by_default_and_can_be_split(client):
    d = client.get("/api/compare", params={"runs": f"{A},{B},{C}"}).json()
    assert d["can_aggregate"] and d["aggregated"]
    assert [s["run_ids"] for s in d["series"]] == [[A, B], [C]]
    assert d["series"][0]["n"] == 2 and d["series"][0]["seeds"] == [42, 43]
    row = d["table"]["rows"][0]
    keys = [c["key"] for c in d["table"]["columns"]]
    assert row[keys.index("Best val QWK")] == "0.750 ± 0.071"         # mean and sample std of 0.8, 0.7
    split = client.get("/api/compare", params={"runs": f"{A},{B},{C}", "aggregate": "false"}).json()
    assert split["can_aggregate"] and not split["aggregated"] and len(split["series"]) == 3
    # a selection without seed siblings cannot be averaged, whatever is asked
    solo = client.get("/api/compare", params={"runs": f"{A},{C}", "aggregate": "true"}).json()
    assert not solo["can_aggregate"] and not solo["aggregated"] and len(solo["series"]) == 2


def test_headline_names_the_best_and_has_a_template(client):
    d = client.get("/api/compare", params={"runs": f"{A},{C}"}).json()
    h = d["headline"]
    assert h["basis"] == "validation" and h["paired"] is None
    assert "leads on validation QWK by 0.200" in h["text"]
    assert "{s0}" in h["template"] and "{s1}" in h["template"]
    named = h["template"].replace("{s0}", "NAME0").replace("{s1}", "NAME1")
    assert "NAME0 leads" in named and "NAME1" in named
    assert "No paired test predictions" in h["text"]


def test_headline_template_filled_with_the_labels_is_the_text(root):
    store = RunStore(root)
    runs = compare.resolve_runs(store, f"{A},{C}")
    h = compare.compare_view(store, runs, False).headline
    assert h is not None
    # series 0 is A (single), series 1 is C (ddp): the page names them by what tells them apart
    assert h.text.replace("single", "x") == h.text
    filled = h.template.replace("{s0}", "A").replace("{s1}", "C")
    assert filled.startswith("A leads on validation QWK")


def test_metrics_at_best_epoch_and_best_per_row(client):
    d = client.get("/api/compare", params={"runs": f"{A},{C}"}).json()
    qwk = d["metrics"][0]
    assert qwk["name"] == "QWK" and qwk["values"] == pytest.approx([0.8, 0.6]) and qwk["best"] == 0
    f1 = next(m for m in d["metrics"] if m["name"] == "F1")
    assert f1["values"] == pytest.approx([0.7, 0.5])                  # F1 at the best QWK epoch


def test_curves_single_and_seed_band(client):
    d = client.get("/api/compare", params={"runs": f"{A},{B},{C}"}).json()
    sets = {s["key"]: s for s in d["curve_sets"]}
    assert list(sets)[0] == "val_qwk" and "val_loss" in sets and "epoch_time" in sets
    qwk = {c["series"]: c for c in sets["val_qwk"]["curves"]}
    band = qwk[0]                                                     # the two seeds
    assert band["epochs"] == [1, 2, 3] and band["n"] == [2, 2, 2]
    assert band["mean"] == pytest.approx([0.45, 0.65, 0.75])
    assert band["std"][0] == pytest.approx(0.0707107, abs=1e-6)
    single = qwk[1]                                                   # ddp run
    assert single["mean"] == pytest.approx([0.4, 0.5, 0.6]) and single["std"] is None
    assert sets["val_qwk"]["higher_is_better"] and sets["val_loss"]["higher_is_better"] is False
    assert "energy_train_wh" in sets and sets["energy_train_wh"]["curves"][0]["mean"][0] == pytest.approx(1.0)


def test_energy_per_run(client):
    d = client.get("/api/compare", params={"runs": f"{A},{B},{C}"}).json()
    assert [e["run_id"] for e in d["energy"]] == [A, B]               # C measured nothing
    assert d["energy"][0]["train_wh"] == pytest.approx(3.0)           # 3 epochs x 3600 J
    assert d["energy"][0]["eval_wh"] == pytest.approx(1.5)


def test_per_class_f1_heatmap(client):
    d = client.get("/api/compare", params={"runs": f"{A},{B},{C}"}).json()
    pc = d["perclass"]
    assert pc["run_ids"] == [A, B]                                    # C has no per-class CSV
    assert pc["classes"] == ["ISUP 0", "ISUP 1", "ISUP 2"]            # best detected first
    assert pc["f1"][0] == pytest.approx([0.9, 0.8]) and pc["never_detected"] == ["ISUP 2"]
    assert client.get("/api/compare", params={"runs": f"{A},{C}"}).json()["perclass"] is None


def test_speedup_against_the_single_gpu_run(client):
    d = client.get("/api/compare/speedup", params={"runs": f"{A},{C}"}).json()
    assert d["available"] and d["baseline_id"] == A and d["candidates"] == [A, C]
    by_id = {r["run_id"]: r for r in d["rows"]}
    assert by_id[A]["baseline"] and by_id[A]["speedup"] == pytest.approx(1.0)
    assert by_id[C]["speedup"] == pytest.approx(10 / 6)
    assert "83% of ideal 2x" in by_id[C]["notes"]                     # 1.667 / 2
    assert d["scaling"]["workers"] == [1, 2, 4, 8]
    assert d["scaling"]["theoretical_min"][1] == pytest.approx(10 / 2 / 60)
    assert d["scaling"]["points"] == [{"run_id": C, "workers": 2, "epoch_min": pytest.approx(6 / 60)}]


def test_speedup_with_another_baseline_and_bad_ones(client):
    d = client.get("/api/compare/speedup", params={"runs": f"{A},{C}", "baseline": C}).json()
    assert d["baseline_id"] == C and d["scaling"] is None             # the baseline is not single-GPU
    assert {r["run_id"]: r["speedup"] for r in d["rows"]}[A] == pytest.approx(0.6)
    bad = client.get("/api/compare/speedup", params={"runs": f"{A},{C}", "baseline": B})
    assert bad.status_code == 422


def test_speedup_needs_two_runs_with_timing(client):
    d = client.get("/api/compare/speedup", params={"runs": A}).json()
    assert d["available"] is False and "two selected runs" in d["reason"]


def test_paired_bootstrap_headline_when_both_have_test_predictions(root):
    """With ``test_preds`` and a test CSV for each run the ranking is on test and the sentence
    carries the bootstrap's verdict."""
    import numpy as np

    from src.analysis.io import save_predictions

    rng = np.random.default_rng(0)
    n, k = 200, 3
    targets = np.eye(k, dtype=np.uint8)[rng.integers(0, k, n)]

    def preds(accuracy: float):
        probs = np.full((n, k), 0.1, np.float32)
        right = rng.random(n) < accuracy
        pred = np.where(right, targets.argmax(1), (targets.argmax(1) + 1) % k)
        probs[np.arange(n), pred] = 0.8
        return probs

    folder = root / "logs" / "local" / "panda" / "single" / MODEL
    for stamp, acc in ((A, 0.9), (B, 0.5)):
        path = folder / f"test_preds_{stamp}.npz"
        save_predictions(path, probs=preds(acc), targets=targets, threshold=0.5,
                         classes=["a", "b", "c"], task="multiclass", ordinal=True)
        (folder / f"test_{stamp}.csv").write_text(
            "class_idx,class_name,f1,precision,recall\n0,a,0.5,0.5,0.5\n\n"
            f"# aggregate,loss=0.9,f1_t05=0.5,qwk={acc}\n", encoding="utf-8")
    store = RunStore(root)
    runs = compare.resolve_runs(store, f"{A},{B}")
    view = compare.compare_view(store, runs, False)
    h = view.headline
    assert h is not None and h.basis == "test" and h.paired is not None
    assert h.paired.metric == "test QWK" and h.paired.lo > 0          # 0.9 against 0.5 accuracy
    assert " beats " in h.text and "95% CI" in h.text


def _write_manifest(root: Path, stamp: str, config: dict, env: dict, mode="single",
                    source="training") -> None:
    folder = root / "logs" / "local" / "panda" / mode / MODEL
    manifest = {"v": 1, "type": "run_manifest", "source": source, "run_id": stamp,
                "dataset": "panda", "model": MODEL, "mode": mode, "config": config, "env": env}
    (folder / f"run_{stamp}.json").write_text(json.dumps(manifest), encoding="utf-8")


def _diff(root: Path, *ids: str):
    store = RunStore(root)
    return compare.compare_view(store, compare.resolve_runs(store, ",".join(ids)), False).diff


def test_diff_shows_only_what_changed(root):
    env = {"python": "3.12", "torch": "2.9", "git_commit": "aaa", "devices": ["Tesla T4"]}
    _write_manifest(root, A, {"data": {"image_size": 512, "root": "~/a"},
                              "training": {"lr": 0.0001, "batch_size": 16}},
                    {**env, "git_dirty": False})
    _write_manifest(root, B, {"data": {"image_size": 768, "root": "~/b"},
                              "training": {"lr": 0.0001, "batch_size": 8, "grad_accum_steps": 2}},
                    {**env, "git_commit": "bbb"})
    d = _diff(root, A, B)
    assert {s.key: s.values for s in d.config} == {
        "data.image_size": ["512", "768"], "training.batch_size": ["16", "8"],
        "training.grad_accum_steps": [None, "2"]}
    unset = next(s for s in d.config if s.key == "training.grad_accum_steps")
    assert unset.unset == [True, False]                                # run A did not use it
    assert [(s.key, s.values) for s in d.environment] == [("git_commit", ["aaa", "bbb"])]
    assert {s.key for s in d.config_same} >= {"training.lr", "strategy"}
    assert [s.key for s in d.paths] == ["data.root"]                   # apart from the main diff
    # git_dirty was recorded by one run only: neither a difference nor "the same"
    assert [(s.key, s.values) for s in d.environment_single] == [("git_dirty", ["false", None])]
    assert "git_dirty" not in [s.key for s in d.environment_same]


def test_a_manifest_rebuilt_from_the_log_invents_no_differences(root):
    """Its config is a part of the run's: what it lacks was not recorded, it is not "default"."""
    _write_manifest(root, A, {"data": {"image_size": 512}, "training": {"lr": 0.0001, "seed": 42}},
                    {"python": "3.12"})
    _write_manifest(root, B, {"data": {"image_size": 512}, "training": {}}, {}, source="log")
    d = _diff(root, A, B)
    assert d.config == [] and d.environment == []
    assert {s.key for s in d.config_single} >= {"training.lr", "training.seed"}
    assert all(not any(s.unset) for s in d.config_single)
    _write_manifest(root, B, {"data": {"image_size": 768}, "training": {}}, {}, source="log")
    assert [s.key for s in _diff(root, A, B).config] == ["data.image_size"]


def test_diff_of_runs_without_manifest_is_empty_not_invented(client):
    d = client.get("/api/compare", params={"runs": f"{A},{B}"}).json()["diff"]
    assert d["environment"] == [] and d["environment_same"] == [] and d["paths"] == []


def test_data_name_missing_from_a_complete_config_is_the_code_default(root):
    """A complete config without ``data.name`` used the default dataset: no false difference with a
    run (rebuilt from the log) that spells it out."""
    from src.data.registry import dataset_name_from_config
    default = dataset_name_from_config({})
    assert default == DEFAULT_DATASET                 # the light constant the API uses is the registry's
    _write_manifest(root, A, {"training": {"lr": 0.0001}}, {})
    _write_manifest(root, B, {"data": {"name": default}, "training": {}}, {}, source="log")
    assert "data.name" not in [s.key for s in _diff(root, A, B).config]
    _write_manifest(root, B, {"data": {"name": "medmnist_derma"}, "training": {}}, {}, source="log")
    d = _diff(root, A, B)
    assert {s.key: s.values for s in d.config}["data.name"] == [default, "medmnist_derma"]
