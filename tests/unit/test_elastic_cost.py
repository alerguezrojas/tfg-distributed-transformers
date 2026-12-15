"""Modelos elásticos y su coste: perfilado de backbones registrados, predicción del entrenamiento
conjunto, ``eval --ffn-width`` y el script ``elastic_cost_study.py`` (humo en CPU)."""
import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytest.importorskip("timm")

from src import model_profile
from src.model_profile import profile_model, resolve_model_spec
from src.models.elastic import FFN_WIDTHS
from src.models.vit import TimmClassifier
from src.performance_model import (MODEL_TABLE, JointTrainingPrediction, estimate_vram_gb,
                                   model_spec, predict, predict_joint_training)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_script_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


eval_script = _load("eval")
study = _load("elastic_cost_study")

SMALL = "matvit_small_patch16_224"


class TestProfile:
    def test_registered_names_are_profiled_not_misread_as_the_table_vit(self):
        full = profile_model(SMALL, num_classes=7)
        widths = [profile_model(f"{SMALL}.{t}", num_classes=7) for t in ("ffn12", "ffn25", "ffn50")]
        assert full.name == SMALL
        params = [p.params_m for p in widths] + [full.params_m]
        flops = [p.gflops_fwd for p in widths] + [full.gflops_fwd]
        assert params == sorted(params) and flops == sorted(flops)
        assert len(set(params)) == 4

    def test_full_width_matches_the_timm_vit(self):
        full = profile_model(SMALL, num_classes=7)
        vit = profile_model("vit_small_patch16_224", num_classes=7)
        assert full.params_m == pytest.approx(vit.params_m, rel=0.002)
        assert full.gflops_fwd == pytest.approx(vit.gflops_fwd, rel=0.002)

    def test_profile_does_not_depend_on_the_random_width(self):
        a = model_profile.saved_activation_gb.__wrapped__(SMALL, 3, 7, 64)
        b = model_profile.saved_activation_gb.__wrapped__(SMALL, 3, 7, 64)
        assert a == b

    def test_a_submodel_spec_keeps_its_own_name_and_is_not_the_table_entry(self):
        spec = resolve_model_spec(f"{SMALL}.ffn25", 3, 7, 224)
        assert spec.name == f"{SMALL}.ffn25" and not spec.calibrated
        assert spec.params_m < MODEL_TABLE["vit_small_patch16_224"].params_m
        assert model_spec(f"{SMALL}.ffn25") is None       # never by substring of the table ViT
        assert model_spec(SMALL) is None

    def test_pretrained_tag_is_still_dropped_for_timm_names(self):
        assert model_profile._base_name("vit_base_patch16_224.augreg_in1k") == "vit_base_patch16_224"
        assert model_profile._base_name(f"{SMALL}.ffn25") == f"{SMALL}.ffn25"

    def test_every_registered_submodel_name_is_kept_whole(self):
        from src.models.backbones import available_backbones
        for name in available_backbones():
            if name.startswith("matvit_"):
                assert model_profile._base_name(name) == name

    def test_histoencoder_can_be_profiled_by_name(self):
        spec = resolve_model_spec("histoencoder_prostate_s", 3, 6, 224)
        assert spec is not None and 24 < spec.params_m < 28 and spec.saved_gb_per_img > 0

    def test_unknown_name_still_fails(self):
        with pytest.raises(ValueError, match="unknown"):
            profile_model("no_such_model_xyz")
        assert resolve_model_spec("no_such_model_xyz") is None


class TestJointPrediction:
    GPU = "RTX 3060 Ti"
    KW = dict(strategy="single", dataset_size=20_000, batch=64, precision="amp", disk_type="nvme")

    def _specs(self):
        return [resolve_model_spec(n, 3, 7, 224) for n in
                (f"{SMALL}.ffn12", f"{SMALL}.ffn25", f"{SMALL}.ffn50", "vit_small_patch16_224")]

    def test_time_is_the_probability_weighted_mean_of_times(self):
        specs, probs = self._specs(), [0.1, 0.2, 0.3, 0.4]
        out = predict_joint_training(specs, probs, self.GPU, **self.KW)
        singles = [predict("single", s.name, self.GPU, model=s, **{k: v for k, v in self.KW.items()
                                                                  if k != "strategy"}) for s in specs]
        assert isinstance(out, JointTrainingPrediction)
        assert out.time_train_s == pytest.approx(sum(p * s.time_per_epoch_train_s
                                                      for p, s in zip(probs, singles)))
        assert out.energy_train_wh == pytest.approx(sum(p * s.energy_train_wh
                                                         for p, s in zip(probs, singles)))
        assert out.time_by_width_s == tuple(s.time_per_epoch_train_s for s in singles)

    def test_memory_is_that_of_the_largest_model(self):
        specs = self._specs()
        out = predict_joint_training(specs, [0.25] * 4, self.GPU, **self.KW)
        assert out.full_model == "vit_small_patch16_224"
        assert out.vram_per_gpu_gb == pytest.approx(estimate_vram_gb(specs[-1], 64, "amp"))
        assert out.vram_per_gpu_gb > estimate_vram_gb(specs[0], 64, "amp")

    def test_mean_of_times_is_slower_than_mean_of_throughputs(self):
        kw = {**self.KW, "disk_type": "ram"}
        specs = self._specs()
        out = predict_joint_training(specs, [0.25] * 4, self.GPU, **kw)
        ips = [kw["dataset_size"] / t for t in out.time_by_width_s]
        assert out.time_train_s >= kw["dataset_size"] / (sum(ips) / 4) - 1e-9

    def test_a_one_hot_distribution_is_that_single_model(self):
        specs = self._specs()
        out = predict_joint_training(specs, [0, 0, 1, 0], self.GPU, **self.KW)
        assert out.time_train_s == pytest.approx(out.time_by_width_s[2])

    def test_validates_inputs(self):
        specs = self._specs()
        with pytest.raises(ValueError, match="deben sumar 1"):
            predict_joint_training(specs, [0.5, 0.5, 0.5, 0.5], self.GPU, **self.KW)
        with pytest.raises(ValueError, match="cada ModelSpec"):
            predict_joint_training(specs, [1.0], self.GPU, **self.KW)
        assert predict_joint_training(specs, [0.25] * 4, "GPU rara", **self.KW) is None


# ── eval --ffn-width ─────────────────────────────────────────────────────────────

class _Spec:
    name = "stub"
    classes = ("a", "b", "c")
    num_classes = 3
    in_channels = 3

    def head_outputs(self, data_cfg=None):
        return 3

    def make_task(self, cfg=None):
        from src.training.tasks import MultiLabelTask
        return MultiLabelTask()

    def dataset(self, data_cfg, split):
        g = torch.Generator().manual_seed(0)
        return torch.utils.data.TensorDataset(torch.randn(6, 3, 32, 32, generator=g),
                                              (torch.rand(6, 3, generator=g) > 0.5).float())


def _checkpoint(tmp_path, name=SMALL):
    torch.manual_seed(1)
    m = TimmClassifier(name, num_classes=3, pretrained=False, img_size=32)
    path = tmp_path / "best.pt"
    torch.save({"model_state_dict": m.state_dict(), "epoch": 2, "metrics": {}, "model_name": name}, path)
    return path


class TestEvalFfnWidth:
    def test_resolve_widths(self):
        r = eval_script.resolve_ffn_widths
        assert r(None, "vit_small_patch16_224") == [None]
        assert r(["all"], SMALL) == list(FFN_WIDTHS)
        assert r(["0.5", "0.125", "0.5"], SMALL) == [0.125, 0.5]
        with pytest.raises(SystemExit, match="elástico"):
            r(["all"], "vit_small_patch16_224")
        with pytest.raises(SystemExit, match="no es válido"):
            r(["0.3"], SMALL)
        with pytest.raises(SystemExit, match="elástico"):
            r(["0.5"], f"{SMALL}.ffn50")

    def test_path_names(self):
        assert eval_script.width_tag(None) == "" and eval_script.width_tag(0.25) == "ffn25"
        assert eval_script.width_path("a/out.csv", 0.5) == Path("a/out_ffn50.csv")
        assert eval_script.width_path("a/out.csv", None) == Path("a/out.csv")

    def test_load_member_fixes_the_width_and_widths_give_different_outputs(self, tmp_path):
        path = _checkpoint(tmp_path)
        cfg = {"model": {"img_size": 32}}
        spec = _Spec()
        task = spec.make_task()
        loader = torch.utils.data.DataLoader(spec.dataset({}, "test"), batch_size=3)
        outs = {}
        for w in (0.125, 1.0):
            probs, labels, _, _ = eval_script.evaluate_members(
                [path], cfg, SMALL, spec, loader, torch.device("cpu"), task, width=w)
            outs[w] = probs
        model, _ = eval_script.load_member(path, cfg, SMALL, spec, torch.device("cpu"), 0.25)
        assert model.backbone.width == 0.25
        assert not torch.allclose(outs[0.125], outs[1.0])
        plain, _ = eval_script.evaluate_members([path], cfg, SMALL, spec, loader,
                                                torch.device("cpu"), task)[:2], None
        assert torch.allclose(plain[0], outs[1.0])         # sin --ffn-width: el ancho completo

    def test_main_writes_one_file_set_per_width_without_touching_the_plain_names(
            self, tmp_path, monkeypatch, capsys):
        path = _checkpoint(tmp_path)
        cfg = {"model": {"name": SMALL, "img_size": 32}, "data": {"num_workers": 0},
               "training": {"batch_size": 3}}
        monkeypatch.setattr(eval_script, "prepare_config", lambda args: cfg)
        monkeypatch.setattr(eval_script, "dataset_spec_from_config", lambda c: _Spec())
        out, preds = tmp_path / "res.csv", tmp_path / "p.npz"
        monkeypatch.setattr(sys, "argv", ["eval.py", "--checkpoint", str(path), "--ffn-width", "0.25",
                                          "--ffn-width", "1.0", "--output", str(out),
                                          "--save-predictions", str(preds)])
        eval_script.main()
        text = capsys.readouterr().out
        assert "Ancho FFN  : 0.25 (ffn25)" in text and "Ancho FFN  : 1 (ffn100)" in text
        assert sorted(p.name for p in tmp_path.iterdir() if p.suffix in (".csv", ".npz")) == [
            "p_ffn100.npz", "p_ffn25.npz", "res_ffn100.csv", "res_ffn25.csv"]
        p25, p100 = (np.load(tmp_path / f"p_ffn{t}.npz")["probs"] for t in ("25", "100"))
        assert not np.allclose(p25, p100)

    def test_a_non_elastic_model_is_rejected_clearly(self, tmp_path, monkeypatch):
        path = _checkpoint(tmp_path, "vit_tiny_patch16_224")
        cfg = {"model": {"name": "vit_tiny_patch16_224", "img_size": 32}, "data": {},
               "training": {}}
        monkeypatch.setattr(eval_script, "prepare_config", lambda args: cfg)
        monkeypatch.setattr(sys, "argv", ["eval.py", "--checkpoint", str(path), "--ffn-width", "all"])
        with pytest.raises(SystemExit, match="elástico"):
            eval_script.main()


# ── scripts/elastic_cost_study.py ────────────────────────────────────────────────

class TestCostStudy:
    def test_error_and_names(self):
        assert study.error_pct(110, 100) == pytest.approx(10.0)
        assert math.isnan(study.error_pct(1, float("nan"))) and math.isnan(study.error_pct(1, 0))
        assert study.model_name("small", 1.0) == "vit_small_patch16_224"
        assert study.model_name("small", 0.25) == f"{SMALL}.ffn25"
        assert study.gpu_slug("NVIDIA GeForce RTX 3060 Ti") == "3060ti"

    def test_predictor_hypothesis_for_the_elastic(self):
        p = study.Predictor("NVIDIA GeForce RTX 3060 Ti", "small", 32, "amp", 7, 224)
        assert p.calibrated and 0 < p.ips(0.125) and p.ips(0.125) > p.ips(1.0)
        uniform = {w: 0.25 for w in FFN_WIDTHS}
        # media de tiempos: entre el ancho más rápido y el más lento, y por debajo de la media de img/s
        joint = p.joint_ips(uniform)
        assert p.ips(1.0) < joint < p.ips(0.125)
        assert joint < sum(p.ips(w) for w in FFN_WIDTHS) / 4
        assert p.vram(1.0) > p.vram(0.125)
        assert study.mix_text({0.5: 0.25, 1.0: 0.75}) == "0.5:0.25|1:0.75"

    def test_cpu_smoke_writes_the_csv(self, tmp_path):
        out = tmp_path / "e.csv"
        rc = study.main(["--device", "cpu", "--models", "tiny", "--batches", "2", "--img-size", "32",
                         "--steps", "2", "--blocks", "1", "--warmup", "1", "--out", str(out)])
        assert rc == 0
        rows = list(csv.DictReader(out.open()))
        assert len(rows) == 9 and {r["kind"] for r in rows} == set(study.KINDS)
        assert {r["status"] for r in rows} == {"ok"} and all(float(r["ips"]) > 0 for r in rows)
        assert [r["gpu"] for r in rows] == ["cpu"] * 9
        sampled = rows[-1]
        assert sampled["kind"] == "elastic_sampled" and sampled["mix"]
        assert set(rows[0]) == set(study.FIELDS)

    def test_an_oom_is_recorded_and_the_study_goes_on(self, tmp_path, monkeypatch):
        calls = {"n": 0}
        real = study.measure

        def flaky(*a, **k):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
            return real(*a, **k)
        monkeypatch.setattr(study, "measure", flaky)
        out = tmp_path / "e.csv"
        study.main(["--device", "cpu", "--models", "tiny", "--batches", "2", "--img-size", "32",
                    "--steps", "1", "--blocks", "1", "--warmup", "0", "--kinds", "independent",
                    "--out", str(out)])
        rows = list(csv.DictReader(out.open()))
        assert [r["status"] for r in rows] == ["ok", "oom", "ok", "ok"] and rows[1]["note"]

    def test_another_error_is_not_swallowed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(study, "measure", lambda *a, **k: (_ for _ in ()).throw(ValueError("x")))
        with pytest.raises(ValueError):
            study.main(["--device", "cpu", "--models", "tiny", "--batches", "2", "--img-size", "32",
                        "--steps", "1", "--blocks", "1", "--kinds", "independent",
                        "--out", str(tmp_path / "e.csv")])

    def test_cuda_requested_without_gpu_fails_cleanly(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert study.main(["--device", "cuda", "--out", "/nonexistent/x.csv"]) == 1
