"""API de la página Predictor (src/api/predictor*.py): la API llama a ``performance_model`` y los
números son los de ``predict``; no hay cálculos duplicados.

Los perfiles de modelos fuera de la tabla se simulan con un ``run`` falso (el real lanza un proceso
con torch). Los runs son de juguete en una carpeta temporal, con manifiesto, para comprobar que el
error de cada uno es (predicho - medido) / medido.
"""
from __future__ import annotations

import dataclasses
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import predictor  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.api.predictor_runs import (  # noqa: E402
    IN_SAMPLE, OUT_OF_SAMPLE, RunEngine, error_groups, kind_of, typical_abs_error,
)
from src.api.profiles import PENDING, ProfileStore, table_spec  # noqa: E402
from src.performance_model import MODEL_TABLE, predict  # noqa: E402
from src.views.predictor_summary import Plan, prediction_line  # noqa: E402

DAY = "01122026"
MODEL = "vit_tiny_patch16_224"


def _fake_profiler(calls: list):
    """A ``ProfileStore`` runner: vit_small profiled at any size, unknown models fail."""
    def run(args):
        calls.append(args)
        if args[0] == "dataset":
            return [3, 6]
        name = args[1]
        if name == "not_a_model":
            return None
        base = dataclasses.asdict(MODEL_TABLE["vit_small_patch16_224"])
        scale = (int(args[4]) / 224) ** 2
        return {**base, "name": name, "gflops_fwd": round(base["gflops_fwd"] * scale, 3),
                "saved_gb_per_img": round(base["saved_gb_per_img"] * scale, 4),
                "act_gb_per_img": base["act_gb_per_img"] * scale, "calibrated": False}
    return run


def _make_run(root: Path, stamp: str, *, gpu="Tesla T4", mode="single", precision="fp32",
              epoch_time=100.0, n_train=5000, batch=32, model=MODEL, config_line=True) -> str:
    folder = root / "logs" / "local" / "panda" / mode / model
    folder.mkdir(parents=True, exist_ok=True)
    cfg = (f"2026-12-01 [INFO] Configuración: modelo={model} | batch={batch}/GPU (global={batch}) "
           f"| epochs=3 | precision={precision} | train={n_train} | val={n_train // 2} | dataset=panda\n"
           if config_line else "")
    (folder / f"train_{stamp}.log").write_text(cfg + "Iniciando entrenamiento\n", encoding="utf-8")
    manifest = {"v": 1, "type": "run_manifest", "dataset": "panda", "classes": list("abcdef"),
                "model": model, "mode": mode, "world_size": 1,
                "config": {"model": {"img_size": 224}, "training": {"batch_size": batch, "epochs": 3}},
                "env": {"devices": [gpu] if gpu else []}}
    (folder / f"run_{stamp}.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = "\n".join(f"{i},{1 / i},{1.1 / i},0.5,{epoch_time}" for i in (1, 2, 3, 4))
    (folder / f"epoch_metrics_{stamp}.csv").write_text(
        "epoch,train_loss,val_loss,val_f1,epoch_time_s\n" + rows + "\n", encoding="utf-8")
    return stamp


@pytest.fixture
def calls():
    return []


@pytest.fixture
def client(tmp_path, calls):
    _make_run(tmp_path, f"{DAY}_100000")
    app = create_app(tmp_path, dist=tmp_path / "no-dist")
    app.state.predictor = predictor.Predictor.for_store(
        app.state.store, ProfileStore(tmp_path / "cache" / "p.json", _fake_profiler(calls)))
    return TestClient(app, base_url="http://127.0.0.1")


def _wait(client) -> dict:
    """The pass over the runs, to the end (the page polls; the test waits on the engine)."""
    pred = client.app.state.predictor
    pred.engine.compute_pending()
    return client.get("/api/predictor/runs").json()


# ── Options and validation ─────────────────────────────────────────────────────────────────

def test_options_list_what_the_form_offers(client):
    opt = client.get("/api/predictor/options").json()
    assert {m["name"] for m in opt["models"]} == set(MODEL_TABLE)
    assert opt["defaults"]["gpu"] in {g["name"] for g in opt["gpus"]}
    assert "ddp" in opt["strategies"] and "amp" in opt["precisions"] and 512 in opt["img_sizes"]
    assert {g["throughput_fit"] for g in opt["gpus"]} <= {"measured", "transferred", "none"}
    assert opt["seen_models"] == []          # the only run uses a curated model


@pytest.mark.parametrize("query", [
    "gpu=Tesla%20T5", "strategy=zero3", "precision=fp8", "disk=tape", "img_size=225",
    "dataset=imagenet", "model=../../etc/passwd", "model=a%20b",
    "n_gpus=9", "n_gpus=0", "batch=0", "batch=99999", "epochs=0", "train=5", "rc=-1", "val=1",
])
def test_every_parameter_is_checked(client, query):
    for route in ("estimate", "quality", "scaling"):
        assert client.get(f"/api/predictor/{route}?{query}").status_code == 422


def test_an_unknown_model_is_refused_before_any_profiling(client, calls):
    r = client.get("/api/predictor/estimate?model=resnet18")
    assert r.status_code == 422 and "Unknown model" in r.json()["detail"]
    assert calls == []


def test_a_model_that_cannot_be_profiled_is_422_not_500(client):
    r = client.get("/api/predictor/estimate?model=not_a_model")
    assert r.status_code == 422 and "not_a_model" in r.json()["detail"]


# ── The answer ─────────────────────────────────────────────────────────────────────────────

def test_the_answer_is_what_predict_returns(client):
    body = client.get("/api/predictor/estimate", params={
        "model": "vit_base_patch16_224", "gpu": "Tesla T4", "strategy": "ddp", "n_gpus": 2,
        "batch": 96, "epochs": 15, "train": 5000}).json()
    p = predict("ddp", "vit_base_patch16_224", "Tesla T4", n_gpus=2, dataset_size=5000, batch=96,
                precision="fp32", epochs=15, model=MODEL_TABLE["vit_base_patch16_224"])
    a = body["answer"]
    assert a["epoch_s"] == pytest.approx(p.time_per_epoch_total_s)
    assert a["train_epoch_s"] == pytest.approx(p.time_per_epoch_train_s)
    assert a["total_s"] == pytest.approx(p.time_total_s)
    assert a["train_total_s"] == pytest.approx(p.time_total_train_s)
    assert a["vram_gb"] == pytest.approx(p.vram_per_gpu_gb) and a["fits"] is True
    assert a["energy_total_wh"] == pytest.approx(p.energy_total_wh)
    assert a["speedup"] == pytest.approx(1.91, abs=0.01)             # docs/performance_model.md, 4
    assert a["epoch_s"] > a["train_epoch_s"]                          # validation is on top
    # The sentence comes from the training-only numbers.
    plan = Plan(model="vit_base_patch16_224", gpu="Tesla T4", n_gpus=2, strategy="ddp",
                epoch_s=p.time_per_epoch_train_s, epochs=15, total_s=p.time_total_train_s,
                vram_gb=p.vram_per_gpu_gb, gpu_vram_gb=16.0, fits=True,
                energy_kwh=p.energy_total_wh / 1000)
    assert a["sentence"].startswith(prediction_line(plan).rstrip("."))
    assert [r["term"] for r in body["time_rows"]] == ["Compute", "Data I/O", "Grad sync", "Time per epoch"]
    assert body["memory_rows"][-1]["term"] == "Total" and body["energy_rows"][0]["term"] == "Power / GPU"


def test_a_single_run_is_one_gpu_whatever_is_asked(client):
    body = client.get("/api/predictor/estimate?strategy=single&n_gpus=4").json()
    assert body["params"]["n_gpus"] == 1 and body["answer"]["speedup"] == pytest.approx(1.0)


def test_another_resolution_is_profiled_once_and_remembered(client, calls):
    url = "/api/predictor/estimate?model=vit_small_patch16_224&img_size=512&precision=amp"
    first = client.get(url).json()
    again = client.get(url).json()["answer"]
    # The sentence may gain "Typical error" if the background check finishes in between.
    assert {k: v for k, v in again.items() if k != "sentence"} == {k: v for k, v in first["answer"].items() if k != "sentence"}
    assert [c for c in calls if c[0] == "model"] == [calls[0]]      # the second call used the cache
    assert first["profile"]["calibrated"] is False and first["profile"]["gflops_fwd"] > 4.6 * 4
    at_224 = client.get("/api/predictor/estimate?model=vit_small_patch16_224&precision=amp").json()
    assert first["answer"]["epoch_s"] > at_224["answer"]["epoch_s"]
    models = [c for c in calls if c[0] == "model"]
    assert at_224["profile"]["calibrated"] is True and len(models) == 1     # the table needs no profile


def test_the_api_process_never_imports_torch():
    code = ("import sys; from fastapi.testclient import TestClient; from pathlib import Path\n"
            "from src.api.app import create_app\n"
            "c = TestClient(create_app(Path('.'), dist=Path('nope')), base_url='http://127.0.0.1')\n"
            "assert c.get('/api/predictor/estimate').status_code == 200\n"
            "assert c.get('/api/predictor/scaling').status_code == 200\n"
            "assert c.get('/api/predictor/quality').status_code == 200\n"
            "print('torch' in sys.modules or 'timm' in sys.modules)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parents[2], timeout=120)
    assert done.stdout.strip() == "False", done.stderr[-400:]


# ── Quality, scaling and cost ──────────────────────────────────────────────────────────────

def test_the_f1_prior_only_applies_to_bigearthnet(client):
    big = client.get("/api/predictor/quality?dataset=bigearthnet_full&train=237871").json()
    assert big["prior_applies"] and big["expected_best_f1"] == pytest.approx(0.68, abs=0.01)
    other = client.get("/api/predictor/quality?dataset=panda&train=7433").json()
    assert not other["prior_applies"] and "BigEarthNet" in other["prior_note"]
    assert big["curve"][0]["epoch"] == 1 and big["band"] > 0


def test_scaling_matches_predict_for_each_gpu_count(client):
    body = client.get("/api/predictor/scaling").json()
    assert body["strategy_used"] == "ddp" and body["note"] == ""
    assert [p["n_gpus"] for p in body["points"]] == [1, 2, 4, 8]
    one = body["points"][0]
    assert one["speedup"] == pytest.approx(1.0)
    two = predict("ddp", "vit_base_patch16_224", "Tesla T4", n_gpus=2, dataset_size=5000, batch=96,
                  precision="fp32", epochs=15, model=MODEL_TABLE["vit_base_patch16_224"])
    assert body["points"][1]["train_epoch_s"] == pytest.approx(two.time_per_epoch_train_s)
    assert body["points"][3]["efficiency"] < body["points"][1]["efficiency"]
    assert body["gpu_hours"] == pytest.approx(two.time_total_s / 3600 * 2)
    costs = [c["cost_usd"] for c in body["cost"]]
    assert costs == sorted(costs) and all(c["usd_per_hour"] > 0 for c in body["cost"])


def test_scaling_of_a_split_strategy_says_it_shows_data_parallelism(client):
    body = client.get("/api/predictor/scaling?strategy=model_parallel").json()
    assert body["strategy_used"] == "ddp" and "DDP" in body["note"]


# ── Benchmark reports ──────────────────────────────────────────────────────────────────────

BENCH = """#meta,model_name,total_params_M,flops_mflops,hardware_name,total_vram_gb,free_vram_gb
#meta,vit_base_patch16_224,85.81,200.8,Tesla T4,15.0,14.5
batch_size,trace_mode,s_per_batch_train,imgs_per_s_train,s_per_batch_eval,imgs_per_s_eval,peak_vram_gb,oom,est_train_min_per_epoch,est_eval_min_per_epoch,est_total_min_per_epoch,est_total_h_30ep
16,off,0.4,40.0,0.1,100.0,3.0,no,90.0,20.0,110.0,55.0
32,off,0.45,71.0,0.15,210.0,5.0,no,58.0,9.7,68.0,34.0
64,off,,,,,,yes,,,,
"""


def test_benchmark_reports_are_listed_and_summarised(tmp_path, client):
    root = client.app.state.store.root
    folder = root / "logs" / "kaggle" / "benchmark"
    folder.mkdir(parents=True)
    (folder / "benchmark_04062026_173251.csv").write_text(BENCH, encoding="utf-8")
    items = client.get("/api/predictor/benchmarks").json()
    assert [(i["id"], i["env"], i["model"], i["gpu"]) for i in items] == [
        ("benchmark_04062026_173251", "kaggle", "vit_base_patch16_224", "Tesla T4")]
    view = client.get(f"/api/predictor/benchmarks/{items[0]['id']}?epochs=10").json()
    assert view["best_img_s"] == 71.0 and view["fastest_epoch_min"] == 68.0 and view["max_batch"] == 32
    assert [(r["batch"], r["oom"]) for r in view["rows"]] == [(16, False), (32, False), (64, True)]
    assert view["gpu_hours"] == pytest.approx(68.0 * 10 / 60) and view["cost"]
    assert view["sentence"].startswith("vit_base on T4, measured")


STUDY = """#study_lr,suggested_lr,min_loss_lr,diverged_lr
#study_lr,{suggested},2.637e-03,
#study_lr_curve_lrs,1.000e-07,1.000e-05,2.637e-03
#study_lr_curve_losses,0.7,0.5,0.3
#study_conv,fit_a,best_f1
#study_conv,0.4,0.49
#study_conv_steps,1,2
#study_conv_losses,0.72,0.52
#study_grad,noise_scale,suggested_batch_size
#study_grad,0.01,8
"""


def test_the_short_training_of_a_report_gives_what_it_measured(client):
    folder = client.app.state.store.root / "logs" / "kaggle" / "benchmark"
    folder.mkdir(parents=True)
    url = "/api/predictor/benchmarks/benchmark_04062026_173251"
    path = folder / "benchmark_04062026_173251.csv"
    path.write_text(BENCH, encoding="utf-8")
    assert client.get(url).json()["study"] is None
    path.write_text(STUDY.format(suggested="1.000e-05") + BENCH, encoding="utf-8")
    assert client.get(url).json()["study"] == {
        "pretrained": False, "suggested_lr": 1e-5, "min_loss_lr": 2.637e-3, "diverged_lr": None,
        "suggested_batch": None, "noise_images": None,      # an old report: its 8 was wrong
        "lr_curve": [{"x": 1e-7, "loss": 0.7}, {"x": 1e-5, "loss": 0.5}, {"x": 2.637e-3, "loss": 0.3}],
        "steps": [{"x": 1.0, "loss": 0.72}, {"x": 2.0, "loss": 0.52}]}
    # Measured, above the images measured, and not measured.
    for cells, given in (("30.8,32", (32, 1024)), ("inf,", (None, 1024)), (",", (None, None))):
        new = STUDY.format(suggested="1.000e-05").replace("suggested_batch_size\n", "suggested_batch_size,n_images\n")
        path.write_text("#study_weights,pretrained\n" + new.replace("0.01,8\n", f"{cells},1024\n") + BENCH,
                        encoding="utf-8")
        study = client.get(url).json()["study"]
        assert study["pretrained"] and (study["suggested_batch"], study["noise_images"]) == given
    # The start of the sweep is not a suggestion: the loss never fell.
    path.write_text(STUDY.format(suggested="1.000e-07") + BENCH, encoding="utf-8")
    assert client.get(url).json()["study"]["suggested_lr"] is None


def test_a_benchmark_id_is_never_a_path(client):
    for bad in ("..%2F..%2Fetc%2Fpasswd", "benchmark_x", "benchmark_01012026_000000"):
        assert client.get(f"/api/predictor/benchmarks/{bad}").status_code == 404


# ── Against real runs ──────────────────────────────────────────────────────────────────────

def test_a_run_is_set_against_its_own_setup(client):
    body = _wait(client)
    assert (body["done"], body["total"], body["running"]) == (1, 1, False)
    row = body["rows"][0]
    assert row["gpu"] == "Tesla T4" and row["n_gpus"] == 1 and row["batch_per_gpu"] == 32
    assert row["measured_s"] == pytest.approx(100.0)        # median without the first epoch
    p = predict("single", MODEL, "Tesla T4", n_gpus=1, dataset_size=5000, batch=32, precision="fp32",
                epochs=1, val_size=2500, model=MODEL_TABLE[MODEL])
    assert row["predicted_s"] == pytest.approx(p.time_per_epoch_total_s)
    assert row["error_pct"] == pytest.approx((row["predicted_s"] - 100.0) / 100.0 * 100.0)
    assert row["kind"] == "validation (out-of-sample)"


def test_what_a_run_does_not_record_is_not_guessed(client):
    root = client.app.state.store.root
    _make_run(root, f"{DAY}_110000", gpu=None, config_line=False)
    row = next(r for r in _wait(client)["rows"] if r["run_id"] == f"{DAY}_110000")
    assert row["predicted_s"] is None and row["error_pct"] is None
    assert "GPU name" in row["skipped"]


def test_the_first_epoch_and_linear_probes_are_left_out(client):
    root = client.app.state.store.root
    probe = _make_run(root, f"{DAY}_120000")
    log = next((root / "logs").rglob(f"train_{probe}.log"))
    log.write_text(log.read_text(encoding="utf-8").replace("| dataset=panda", "| freeze_backbone=true | dataset=panda"),
                   encoding="utf-8")
    ids = {r["run_id"] for r in _wait(client)["rows"]}
    assert probe not in ids and f"{DAY}_100000" in ids


def test_the_trust_sentence_counts_the_runs_on_that_gpu(client):
    _wait(client)
    trust = client.get("/api/predictor/estimate?gpu=Tesla%20T4&strategy=single").json()["trust"]
    assert trust["n_runs"] == 1 and trust["median_abs_pct"] is not None and not trust["running"]
    assert "1 real run" in trust["sentence"]
    other = client.get("/api/predictor/estimate?gpu=H100&strategy=single").json()["trust"]
    assert other["n_runs"] == 0 and "not checked" in other["sentence"]


def test_only_the_setup_that_pinned_the_mfu_is_in_sample():
    assert kind_of("single", "fp32", "vit_base_patch16_224", "Tesla T4") == IN_SAMPLE
    assert kind_of("single", "fp32", "vit_base_patch16_224.augreg", "Tesla T4") == IN_SAMPLE
    for other in (("ddp", "fp32", "vit_base_patch16_224", "Tesla T4"),
                  ("single", "amp", "vit_base_patch16_224", "Tesla T4"),
                  ("single", "fp32", "vit_small_patch16_224", "Tesla T4"),
                  ("single", "fp32", "vit_base_patch16_224", "Tesla V100")):
        assert kind_of(*other) == OUT_OF_SAMPLE


def test_errors_are_grouped_by_gpu_and_kind(client):
    from src.api.predictor_runs import RunPrediction

    def rec(error, gpu="Tesla T4", kind=OUT_OF_SAMPLE):
        return RunPrediction(run_id="x", gpu=gpu, gpu_known=True, n_gpus=1, batch_per_gpu=8,
                             img_size=224, n_train=1, predicted_s=1.0, measured_s=1.0,
                             error_pct=error, predicted_wh=None, measured_wh=None, kind=kind,
                             throughput="")
    groups = error_groups([rec(10.0), rec(-30.0), rec(50.0), rec(5.0, kind=IN_SAMPLE),
                           rec(None), rec(8.0, gpu="Tesla V100")])
    by = {(g.gpu, g.kind): g for g in groups}
    t4 = by[("Tesla T4", OUT_OF_SAMPLE)]
    assert (t4.n, t4.median_abs_pct, t4.within_pct) == (3, 30.0, pytest.approx(1 / 3))
    assert t4.mean_signed_pct == pytest.approx(10.0)
    assert by[("Tesla T4", IN_SAMPLE)].n == 1 and by[("Tesla V100", OUT_OF_SAMPLE)].n == 1
    assert typical_abs_error([]) is None and typical_abs_error([-4.0, 10.0]) == 7.0


# ── From a run to the form ─────────────────────────────────────────────────────────────────

def test_a_run_fills_in_the_form(client):
    setup = client.get(f"/api/runs/{DAY}_100000/prediction").json()
    assert setup["available"] is True
    p = setup["params"]
    assert (p["model"], p["gpu"], p["strategy"], p["n_gpus"], p["batch"], p["epochs"], p["train"]) == (
        MODEL, "Tesla T4", "single", 1, 32, 3, 5000)
    # The link round-trips: the form answers for the very setup of the run.
    query = {k: v for k, v in p.items() if v is not None}
    assert client.get("/api/predictor/estimate", params=query).status_code == 200


def test_a_data_parallel_run_asks_for_the_global_batch(client):
    root = client.app.state.store.root
    stamp = _make_run(root, f"{DAY}_130000", mode="ddp", batch=16)
    log = next((root / "logs").rglob(f"train_{stamp}.log"))
    log.write_text(log.read_text(encoding="utf-8").replace("global=16", "global=32"), encoding="utf-8")
    manifest = next((root / "logs").rglob(f"run_{stamp}.json"))
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["world_size"] = 2
    manifest.write_text(json.dumps(data), encoding="utf-8")
    p = client.get(f"/api/runs/{stamp}/prediction").json()["params"]
    assert (p["strategy"], p["n_gpus"], p["batch"]) == ("ddp", 2, 32)


def test_a_run_without_its_gpu_says_what_is_missing(client):
    root = client.app.state.store.root
    stamp = _make_run(root, f"{DAY}_140000", gpu=None, config_line=False)
    setup = client.get(f"/api/runs/{stamp}/prediction").json()
    assert setup["available"] is False and "GPU" in setup["reason"] and setup["params"] is None
    assert client.get("/api/runs/01012026_000000/prediction").status_code == 404


def test_a_run_on_a_dataset_in_memory_fills_in_the_ram_disk(client):
    root = client.app.state.store.root
    stamp = _make_run(root, f"{DAY}_190000")
    manifest = next((root / "logs").rglob(f"run_{stamp}.json"))
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["dataset"] = "medmnist_derma"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    p = client.get(f"/api/runs/{stamp}/prediction").json()["params"]
    assert p["disk"] == "ram"
    assert client.get("/api/predictor/estimate", params={k: v for k, v in p.items() if v is not None}).status_code == 200
    assert client.get(f"/api/runs/{stamp}/estimate").json()["bottleneck"] != "io"
    assert "ram" in client.get("/api/predictor/options").json()["disks"]


# ── The live console: the predictor's answer without the measurements ──────────────────────

def test_the_live_estimate_is_the_predictors_answer_for_the_runs_setup(client):
    est = client.get(f"/api/runs/{DAY}_100000/estimate").json()
    spec = client.app.state.predictor.profiles.model(MODEL, 3, 6, 224)
    p = predict("single", MODEL, "Tesla T4", n_gpus=1, dataset_size=5000, batch=32,
                precision="fp32", epochs=1, val_size=2500, model=spec)
    assert est["available"] is True and est["reason"] == ""
    assert (est["gpu"], est["n_gpus"], est["batch_per_gpu"], est["img_size"]) == ("Tesla T4", 1, 32, 224)
    assert est["epoch_s"] == pytest.approx(p.time_per_epoch_total_s)
    assert est["train_epoch_s"] == pytest.approx(p.time_per_epoch_train_s)
    assert est["eval_epoch_s"] == pytest.approx(p.time_per_epoch_eval_s)
    assert est["compute_samples_per_s"] == pytest.approx(p.train_ips_per_gpu)
    # One process, disk out of the way: the whole epoch over compute + sync.
    assert est["train_samples_per_s"] == pytest.approx(5000 / (p.t_compute_s + p.t_sync_s))
    assert est["vram_gb"] == pytest.approx(p.vram_per_gpu_gb)
    assert est["energy_epoch_wh"] == pytest.approx(p.energy_per_epoch_wh)
    assert est["bottleneck"] == p.bottleneck and est["kind"] == OUT_OF_SAMPLE
    # The same number the comparison against real runs uses for that run.
    run = client.app.state.store.get(f"{DAY}_100000")
    assert est["epoch_s"] == pytest.approx(client.app.state.predictor.engine.predict_run(run, []).predicted_s)


def test_the_live_rate_of_a_data_parallel_run_is_per_process_and_pays_the_sync(client):
    root = client.app.state.store.root
    stamp = _make_run(root, f"{DAY}_180000", mode="ddp", batch=16)
    log = next((root / "logs").rglob(f"train_{stamp}.log"))
    log.write_text(log.read_text(encoding="utf-8").replace("global=16", "global=32"), encoding="utf-8")
    manifest = next((root / "logs").rglob(f"run_{stamp}.json"))
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["world_size"] = 2
    manifest.write_text(json.dumps(data), encoding="utf-8")
    est = client.get(f"/api/runs/{stamp}/estimate").json()
    spec = client.app.state.predictor.profiles.model(MODEL, 3, 6, 224)
    p = predict("ddp", MODEL, "Tesla T4", n_gpus=2, dataset_size=5000, batch=32,
                precision="fp32", epochs=1, val_size=2500, model=spec)
    assert p.t_sync_s > 0
    assert est["train_samples_per_s"] == pytest.approx(2500 / (p.t_compute_s + p.t_sync_s))
    assert est["train_samples_per_s"] < est["compute_samples_per_s"]


def test_the_process_rate_keeps_the_strategys_overhead_and_drops_the_disk():
    from types import SimpleNamespace
    from src.runs.run_estimate import _process_rate
    # Disk-bound epoch (t_io 100 s > compute 10 s) with a x2 barrier factor: 2 * (100 + 5).
    p = SimpleNamespace(t_compute_s=10.0, t_io_s=100.0, t_sync_s=5.0, time_per_epoch_train_s=210.0)
    assert _process_rate(p, 3000, 2) == pytest.approx(1500 / 30.0)        # 2 * (10 + 5)
    # One process drives a split model: the whole epoch, bubble already in t_compute.
    q = SimpleNamespace(t_compute_s=40.0, t_io_s=1.0, t_sync_s=2.0, time_per_epoch_train_s=42.0)
    assert _process_rate(q, 4200, 1) == pytest.approx(100.0)
    assert _process_rate(SimpleNamespace(t_compute_s=0.0, t_io_s=0.0, t_sync_s=0.0,
                                         time_per_epoch_train_s=0.0), 10, 1) is None


def test_a_run_still_training_has_its_estimate(client):
    root = client.app.state.store.root
    stamp = _make_run(root, f"{DAY}_150000")
    next((root / "logs").rglob(f"epoch_metrics_{stamp}.csv")).unlink()   # no epoch finished yet
    est = client.get(f"/api/runs/{stamp}/estimate").json()
    assert est["available"] is True and est["epoch_s"] > 0 and est["vram_gb"] > 0


def test_the_live_estimate_says_what_the_run_did_not_record(client):
    root = client.app.state.store.root
    stamp = _make_run(root, f"{DAY}_160000", gpu=None, config_line=False)
    probe = _make_run(root, f"{DAY}_170000")
    log = next((root / "logs").rglob(f"train_{probe}.log"))
    log.write_text(log.read_text(encoding="utf-8").replace("| dataset=panda", "| dataset=panda | freeze_backbone=true"),
                   encoding="utf-8")
    est = client.get(f"/api/runs/{stamp}/estimate").json()
    assert est["available"] is False and "GPU" in est["reason"] and est["epoch_s"] is None
    est = client.get(f"/api/runs/{probe}/estimate").json()
    assert est["available"] is False and "linear probe" in est["reason"]
    assert client.get("/api/runs/01012026_000000/estimate").status_code == 404


@pytest.mark.parametrize("precision", ["amp", "fp32"])
def test_the_estimate_has_a_range_only_where_the_runs_back_one(client, precision):
    answer = client.get("/api/predictor/estimate", params={
        "model": MODEL, "gpu": "Tesla T4", "strategy": "single", "n_gpus": 1, "precision": precision,
        "img_size": 512, "train": 7433}).json()["answer"]
    around = answer["range"]
    if precision == "fp32":
        assert around is None
        return
    assert around["epoch_low_s"] == pytest.approx(0.92 * answer["epoch_s"])
    assert around["total_high_s"] == pytest.approx(1.39 * answer["total_s"])
    assert around["setups"] == 70


# ── Profiles ───────────────────────────────────────────────────────────────────────────────

def test_the_profile_cache_survives_a_new_process(tmp_path):
    seen = []
    path = tmp_path / "p.json"
    first = ProfileStore(path, _fake_profiler(seen))
    assert first.model("vit_small_patch16_224", 3, 6, 512).gflops_fwd > 4.6
    second = ProfileStore(path, _fake_profiler(seen))
    assert second.model("vit_small_patch16_224", 3, 6, 512) is not None
    assert second.dataset("panda") == (3, 6) and second.dataset("panda") == (3, 6)
    assert [c[0] for c in seen] == ["model", "dataset"]


def test_requests_at_the_same_time_profile_a_model_only_once(tmp_path):
    seen, together = [], threading.Barrier(4)
    profile = _fake_profiler(seen)

    def slow(args):
        time.sleep(0.2)                     # the others are waiting by now
        return profile(args)

    store = ProfileStore(tmp_path / "p.json", slow)

    def ask(_):
        together.wait(timeout=10)
        return store.model("vit_small_patch16_224", 3, 6, 512)

    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(ask, range(4)))
    assert len(seen) == 1 and answers[0] is not None and all(a == answers[0] for a in answers)


def test_a_lookup_without_computing_reports_pending(tmp_path):
    store = ProfileStore(tmp_path / "p.json", _fake_profiler([]))
    assert store.model("vit_small_patch16_224", 3, 6, 512, compute=False) is PENDING
    assert store.model("vit_small_patch16_224", 3, 6, 224, compute=False) is MODEL_TABLE["vit_small_patch16_224"]
    assert table_spec("vit_base_patch16_224.augreg2_in21k_ft_in1k", 3, 224) is MODEL_TABLE["vit_base_patch16_224"]
    assert table_spec("vit_base_patch16_224", 3, 512) is None and table_spec("resnet18", 3, 224) is None


def test_a_name_that_is_not_a_model_never_reaches_the_child_process(tmp_path):
    seen = []
    store = ProfileStore(tmp_path / "p.json", _fake_profiler(seen))
    assert store.model("x; rm -rf /", 3, 6, 512) is None and store.dataset("../x") is None
    assert seen == []


def test_the_engine_pass_reports_progress(client):
    pred = client.app.state.predictor
    assert isinstance(pred.engine, RunEngine)
    before = pred.engine.snapshot(start=False)
    assert (before.done, before.total, before.records) == (0, 1, [])
    pred.engine.compute_pending()
    after = pred.engine.snapshot(start=False)
    assert (after.done, after.total, len(after.records)) == (1, 1, 1)


def test_a_gpu_named_as_a_run_records_it_resolves_to_the_table_entry(client):
    r = client.get("/api/predictor/estimate?gpu=Tesla%20V100-PCIE-32GB&strategy=single&n_gpus=1&precision=amp")
    assert r.status_code == 200 and r.json()["params"]["gpu"] == "Tesla V100"
    assert client.get("/api/predictor/estimate?gpu=Nonexistent%20GPU").status_code == 422


# ── Expected and measured of one run ──────────────────────────────────────────────────────

def test_a_run_is_checked_against_its_prediction_and_its_benchmark(client):
    url = f"/api/runs/{DAY}_100000/check"
    body = client.get(url).json()
    assert body["available"] and body["benchmark_id"] is None and body["can_measure"]
    # Checked before the report exists: the table has to notice it when it arrives.
    assert next(r for r in _wait(client)["rows"] if r["run_id"] == f"{DAY}_100000")["benchmark_s"] is None
    epoch = body["rows"][0]
    assert epoch["key"] == "epoch" and epoch["measured"] == pytest.approx(100.0)
    assert epoch["benchmark"] is None and epoch["predicted"] > 0
    folder = client.app.state.store.root / "logs" / "kaggle" / "benchmark"
    folder.mkdir(parents=True)
    (folder / "benchmark_04062026_173251.csv").write_text(
        BENCH.replace("vit_base_patch16_224,85.81,200.8", f"{MODEL},5.53,34.3"), encoding="utf-8")
    body = client.get(url).json()
    assert body["benchmark_id"] == "benchmark_04062026_173251" and body["no_benchmark"] == ""
    epoch = body["rows"][0]
    assert epoch["benchmark"] == pytest.approx(5000 / 71 + 2500 / 210)
    assert epoch["benchmark_error_pct"] == pytest.approx(epoch["benchmark"] - 100.0)
    row = next(r for r in _wait(client)["rows"] if r["run_id"] == f"{DAY}_100000")
    assert row["benchmark_s"] == pytest.approx(epoch["benchmark"])


def test_the_check_of_an_unknown_run_is_404(client):
    assert client.get("/api/runs/01012020_000000/check").status_code == 404


def test_while_checking_it_does_not_claim_there_are_no_runs():
    from types import SimpleNamespace

    from src.api.predictor import trust
    from src.api.predictor_runs import Snapshot

    def said(running: bool) -> str:
        snap = Snapshot(records=[], total=5, done=0 if running else 5, running=running)
        return trust(SimpleNamespace(engine=SimpleNamespace(snapshot=lambda: snap)), "Tesla T4").sentence
    assert said(True) == "Still checking the runs (0 of 5)."
    assert "not checked" in said(False)


# ── Recommended settings ──────────────────────────────────────────────────────────────────

_ASK = "/api/predictor/recommend?model=vit_base_patch16_224&gpu=Tesla%20T4&train=7433&val=1593&disk=ram"


def test_the_recommendation_is_a_configuration_the_estimate_agrees_with(client):
    r = client.get(f"{_ASK}&n_gpus=2&hours=4").json()
    p = r["params"]
    assert (p["strategy"], p["n_gpus"], p["precision"]) == ("ddp", 2, "amp")
    assert p["batch"] == 2 * r["batch_per_gpu"]
    query = "&".join(f"{k}={v}" for k, v in p.items() if v is not None)
    answer = client.get(f"/api/predictor/estimate?{query}").json()["answer"]
    assert answer["epoch_s"] == pytest.approx(r["epoch_s"])
    assert answer["vram_gb"] == pytest.approx(r["vram_gb"]) and answer["fits"]
    assert p["epochs"] == r["epochs_fit"] == int(4 * 3600 // r["epoch_s"])
    assert answer["total_s"] <= 4 * 3600
    assert [o["batch"] for o in r["options"] if o["chosen"]] == [p["batch"]]


def test_the_safe_epochs_use_the_error_measured_on_that_gpu(client):
    assert client.get(f"{_ASK}&n_gpus=1&hours=4").json()["epochs_safe"] is None   # nothing checked yet
    _wait(client)
    r = client.get(f"{_ASK}&n_gpus=1&hours=4").json()
    error = r["trust"]["median_abs_pct"]
    assert error > 0
    assert r["epochs_safe"] == int(4 * 3600 * (1 - error / 100) // r["epoch_s"]) < r["epochs_fit"]


def test_without_a_time_the_epochs_of_the_form_stay(client):
    r = client.get(f"{_ASK}&n_gpus=1&epochs=7").json()
    assert r["params"]["epochs"] == 7 and r["epochs_fit"] is None and r["hours"] is None


def test_the_recommendation_checks_its_parameters(client):
    for bad in ("n_gpus=9", "gpu=Tesla%20T5", "hours=0", "hours=nan", "model=not_a_model"):
        assert client.get(f"/api/predictor/recommend?{bad}").status_code == 422, bad
