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
from src.performance_model import (INACTIVE_PARAM_BYTES, MODEL_TABLE, JointTrainingPrediction,
                                   estimate_vram_gb, gpu_spec, inactive_weights_step_s, model_spec,
                                   predict, predict_joint_training)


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

    def _singles(self, specs, **kw):
        """``predict`` of each width with the full network's parameter count (its gradient)."""
        from dataclasses import replace
        kw = {**self.KW, **kw}
        strategy = kw.pop("strategy")
        return [predict(strategy, s.name, self.GPU, model=replace(s, params_m=specs[-1].params_m), **kw)
                for s in specs]

    def test_time_is_the_probability_weighted_mean_of_times(self):
        specs, probs = self._specs(), [0.1, 0.2, 0.3, 0.4]
        out = predict_joint_training(specs, probs, self.GPU, **self.KW)
        singles = self._singles(specs)
        x = out.inactive_by_width_s
        assert isinstance(out, JointTrainingPrediction) and out.inactive_modelled and not out.notes
        expected = [max(s.t_compute_s + xi, s.t_io_s) + s.t_sync_s for s, xi in zip(singles, x)]
        assert out.time_by_width_s == pytest.approx(tuple(expected))
        assert out.time_train_s == pytest.approx(sum(p * e for p, e in zip(probs, expected)))
        assert out.energy_train_wh == pytest.approx(sum(
            p * s.power_total_w * e / 3600 for p, s, e in zip(probs, singles, expected)))

    def test_inactive_weights_add_per_step_and_vanish_at_full_width(self):
        specs = self._specs()
        out = predict_joint_training(specs, [0.25] * 4, self.GPU, **self.KW)
        steps = math.ceil(self.KW["dataset_size"] / self.KW["batch"])
        gpu = gpu_spec(self.GPU)
        assert out.inactive_by_width_s[-1] == 0.0
        assert out.inactive_by_width_s == pytest.approx(
            tuple(inactive_weights_step_s(specs[-1], s, gpu) * steps for s in specs))
        assert list(out.inactive_by_width_s) == sorted(out.inactive_by_width_s, reverse=True)

    def test_inactive_weights_hide_behind_slow_io(self):
        # Limited by the disk: the extra compute fits inside the I/O time, as in predict's max().
        specs = self._specs()
        kw = {**self.KW, "disk_type": "hdd", "nfs": True}
        out = predict_joint_training(specs, [1, 0, 0, 0], self.GPU, **kw)
        single = self._singles(specs, disk_type="hdd", nfs=True)[0]
        assert single.t_io_s > single.t_compute_s + out.inactive_by_width_s[0] > 0
        assert out.time_train_s == pytest.approx(single.time_per_epoch_train_s)

    def test_ddp_syncs_the_gradient_of_the_full_network(self):
        specs = self._specs()
        kw = {**self.KW, "strategy": "ddp", "n_gpus": 2}
        out = predict_joint_training(specs, [1, 0, 0, 0], self.GPU, **kw)
        small = predict("ddp", specs[0].name, self.GPU, model=specs[0], n_gpus=2,
                        **{k: v for k, v in self.KW.items() if k != "strategy"})
        full = self._singles(specs, strategy="ddp", n_gpus=2)[0]
        assert full.t_sync_s > small.t_sync_s
        assert out.inactive_modelled
        steps = math.ceil(self.KW["dataset_size"] / self.KW["batch"])        # global batch over 2 GPUs
        assert out.inactive_by_width_s[0] == pytest.approx(
            inactive_weights_step_s(specs[-1], specs[0], gpu_spec(self.GPU)) * steps)
        assert out.time_train_s == pytest.approx(
            max(full.t_compute_s + out.inactive_by_width_s[0], full.t_io_s) + full.t_sync_s)

    @pytest.mark.parametrize("change", [dict(precision="fp32"), dict(strategy="pipeline", n_gpus=2),
                                        dict(strategy="ddp", n_gpus=2, zero1=True)])
    def test_unmeasured_cases_leave_the_term_out_and_say_so(self, change):
        specs = self._specs()
        out = predict_joint_training(specs, [0.25] * 4, self.GPU, **{**self.KW, **change})
        assert not out.inactive_modelled and len(out.notes) == 1
        assert out.inactive_by_width_s == (0.0,) * 4
        singles = self._singles(specs, **change)
        assert out.time_by_width_s == tuple(s.time_per_epoch_train_s for s in singles)

    def test_gpu_without_bandwidth_is_not_charged(self, monkeypatch):
        from dataclasses import replace
        from src import performance_model as pm
        full, small = self._specs()[-1], self._specs()[0]
        no_bw = replace(gpu_spec(self.GPU), mem_bw_gbs=0.0)
        assert inactive_weights_step_s(full, small, no_bw) is None
        monkeypatch.setattr(pm, "gpu_spec", lambda name: no_bw)
        out = predict_joint_training(self._specs(), [0.25] * 4, self.GPU, **self.KW)
        assert out is not None and not out.inactive_modelled and out.notes
        assert out.inactive_by_width_s == (0.0,) * 4

    def test_inactive_term_is_linear_in_the_unused_parameters(self):
        full, small = self._specs()[-1], self._specs()[0]
        gpu = gpu_spec(self.GPU)
        inactive = (full.params_m - small.params_m) * 1e6
        assert inactive_weights_step_s(full, small, gpu) == pytest.approx(
            inactive * INACTIVE_PARAM_BYTES / (gpu.mem_bw_gbs * 1e9))
        assert inactive_weights_step_s(full, full, gpu) == 0.0
        assert inactive_weights_step_s(small, full, gpu) == 0.0        # never negative

    def test_inactive_term_matches_the_measured_vit_b(self):
        # costes_elasticos_3060ti.csv: ViT-B dff/8 elastic − standalone = 11.9 ms per step;
        # costes_elasticos_v100.csv (out of sample): 6.6 ms with batch 32 and 64.
        full = resolve_model_spec("vit_base_patch16_224", 3, 19, 224)
        small = resolve_model_spec("matvit_base_patch16_224.ffn12", 3, 19, 224)
        assert inactive_weights_step_s(full, small, gpu_spec(self.GPU)) * 1e3 == pytest.approx(11.9, rel=0.05)
        assert inactive_weights_step_s(full, small, gpu_spec("Tesla V100-PCIE-32GB")) * 1e3 == \
            pytest.approx(6.6, rel=0.15)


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

    def test_a_one_hot_distribution_is_that_width_inside_the_full_network(self):
        specs = self._specs()
        out = predict_joint_training(specs, [0, 0, 1, 0], self.GPU, **self.KW)
        assert out.time_train_s == pytest.approx(out.time_by_width_s[2])
        ram = {**self.KW, "rio_measured": 1e6}              # compute-bound: x is paid in full
        one = predict_joint_training(specs, [0, 0, 1, 0], self.GPU, **ram)
        alone = self._singles(specs, rio_measured=1e6)[2]
        assert alone.t_compute_s > alone.t_io_s
        assert one.time_train_s == pytest.approx(alone.time_per_epoch_train_s + one.inactive_by_width_s[2])
        full = predict_joint_training(specs, [0, 0, 0, 1], self.GPU, **ram)
        assert full.time_train_s == pytest.approx(self._singles(specs, rio_measured=1e6)[3].time_per_epoch_train_s)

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

FAST = ["--device", "cpu", "--models", "tiny", "--batches", "2", "--img-size", "32", "--steps", "4",
        "--blocks", "1", "--warmup", "1", "--min-warmup-s", "0", "--min-measure-s", "0",
        "--repeats", "1"]


def _rows(path):
    return list(csv.DictReader(Path(path).open()))


class TestCostStudy:
    def test_error_and_names(self):
        assert study.error_pct(110, 100) == pytest.approx(10.0)
        assert math.isnan(study.error_pct(1, float("nan"))) and math.isnan(study.error_pct(1, 0))
        assert study.model_name("small", 1.0) == "vit_small_patch16_224"
        assert study.model_name("small", 0.25) == f"{SMALL}.ffn25"
        assert study.gpu_slug("NVIDIA GeForce RTX 3060 Ti") == "3060ti"

    def test_predictor_hypothesis_for_the_elastic(self):
        p = study.Predictor("NVIDIA GeForce RTX 3060 Ti", "small", 32, "amp", 7, 224)
        assert p.calibrated() and 0 < p.ips(0.125) and p.ips(0.125) > p.ips(1.0)
        uniform = {w: 0.25 for w in FFN_WIDTHS}
        joint = p.joint_ips(uniform)       # media de tiempos: entre el ancho más rápido y el más lento
        assert p.ips(1.0) < joint < p.ips(0.125)
        assert joint < sum(p.ips(w) for w in FFN_WIDTHS) / 4
        assert p.vram(1.0) > p.vram(0.125)
        assert p.ips(0.125, elastic=True) < p.ips(0.125)      # pays for the weights it does not use
        assert p.ips(1.0, elastic=True) == pytest.approx(p.ips(1.0))
        assert study.mix_text({0.5: 0.25, 1.0: 0.75}) == "0.5:0.25|1:0.75"

    def test_elastic_vram_has_full_weights_and_the_activations_of_the_width(self):
        from dataclasses import replace
        p = study.Predictor("NVIDIA GeForce RTX 3060 Ti", "small", 32, "amp", 7, 224)
        full, narrow = p.specs[1.0], p.specs[0.125]
        assert narrow.saved_amp_gb_per_img is not None       # AMP uses the autocast count
        expected = estimate_vram_gb(replace(full, saved_gb_per_img=narrow.saved_gb_per_img,
                                            saved_amp_gb_per_img=narrow.saved_amp_gb_per_img), 32, "amp")
        assert p.vram(0.125, elastic=True) == pytest.approx(expected)
        assert p.vram(0.125) < p.vram(0.125, elastic=True) < p.vram(1.0)   # no el del completo entero
        assert p.vram(1.0, elastic=True) == pytest.approx(p.vram(1.0))

    def test_features_use_the_measured_model_params_and_the_active_ones_apart(self):
        p = study.Predictor("NVIDIA GeForce RTX 3060 Ti", "small", 32, "amp", 7, 224)
        params, active, flops, saved = p.features("elastic_fixed", 0.125)
        assert params == p.specs[1.0].params_m and active == p.specs[0.125].params_m < params
        assert flops == p.specs[0.125].gflops_fwd
        assert p.features("independent", 0.125)[0] == p.specs[0.125].params_m
        mean_active = p.features("elastic_sampled", None)[1]
        assert p.specs[0.125].params_m < mean_active < p.specs[1.0].params_m

    def test_calibration_flag_is_per_row_not_the_last_width(self, monkeypatch):
        p = study.Predictor("NVIDIA GeForce RTX 3060 Ti", "small", 32, "amp", 7, 224)
        p._calibrated[0.25] = False
        assert p.calibrated(0.125) and not p.calibrated(0.25) and not p.calibrated()

    def test_width_schedule_is_exact_shuffled_and_seeded(self):
        a = study.width_schedule(8, 0)
        assert sorted(a) == sorted(FFN_WIDTHS * 2) and a == study.width_schedule(8, 0)
        assert any(study.width_schedule(8, b) != a for b in range(1, 6))
        with pytest.raises(ValueError, match="múltiplo"):
            study.width_schedule(6, 0)

    def test_measure_runs_the_exact_mix_every_block(self):
        model = TimmClassifier("matvit_tiny_patch16_224", num_classes=3, pretrained=False, img_size=32)
        r = study.measure(model, 2, 32, "fp32", torch.device("cpu"), 3, steps=8, blocks=2,
                          warmup=1, scheduled=True)
        assert r["blocks"] == 2 and len(r["widths"]) == 16
        assert study.mix_of(r["widths"]) == {w: 0.25 for w in FFN_WIDTHS}

    def test_measure_respects_the_minimum_durations(self):
        model = TimmClassifier("vit_tiny_patch16_224", num_classes=3, pretrained=False, img_size=32)
        r = study.measure(model, 2, 32, "fp32", torch.device("cpu"), 3, steps=1, blocks=1,
                          warmup=1, min_warmup_s=0.3, min_measure_s=0.4)
        assert r["warmup_s"] >= 0.3 and r["measure_s"] >= 0.4 and r["blocks"] > 1

    def test_cpu_smoke_writes_the_csv_with_order_and_exact_mix(self, tmp_path):
        out = tmp_path / "e.csv"
        assert study.main([*FAST, "--out", str(out)]) == 0
        rows = _rows(out)
        assert len(rows) == 9 and {r["kind"] for r in rows} == set(study.KINDS)
        assert {r["status"] for r in rows} == {"ok"} and all(float(r["ips"]) > 0 for r in rows)
        assert [r["order"] for r in rows] == [str(i) for i in range(1, 10)]
        assert {r["rep"] for r in rows} == {"1"} and set(rows[0]) == set(study.FIELDS)
        sampled = rows[-1]
        assert sampled["kind"] == "elastic_sampled"
        assert sampled["mix"] == "0.125:0.25|0.25:0.25|0.5:0.25|1:0.25"
        assert sampled["pred_ips_mix"] == sampled["pred_ips"]       # reparto exacto = el uniforme
        fixed = [r for r in rows if r["kind"] == "elastic_fixed"]
        assert len({r["params_m"] for r in fixed}) == 1 and len({r["active_params_m"] for r in fixed}) == 4

    def test_odd_repeats_go_in_reverse_order(self, tmp_path):
        out = tmp_path / "e.csv"
        study.main([*FAST[:-2], "--repeats", "2", "--kinds", "independent", "--out", str(out)])
        rows = _rows(out)
        first = [r["model"] for r in rows if r["rep"] == "1"]
        second = [r["model"] for r in rows if r["rep"] == "2"]
        assert second == first[::-1] and [r["order"] for r in rows] == [str(i) for i in range(1, 9)]

    def test_a_second_run_appends_and_does_not_overwrite(self, tmp_path):
        out = tmp_path / "e.csv"
        study.main([*FAST, "--kinds", "independent", "--out", str(out)])
        study.main([*FAST, "--models", "small", "--kinds", "independent", "--out", str(out)])
        rows = _rows(out)
        assert [r["size"] for r in rows] == ["tiny"] * 4 + ["small"] * 4
        assert out.read_text().count("gpu,device") == 1          # una sola cabecera
        study.main([*FAST, "--kinds", "independent", "--overwrite", "--out", str(out)])
        assert len(_rows(out)) == 4

    def test_a_file_with_another_header_is_refused(self, tmp_path, capsys):
        out = tmp_path / "e.csv"
        out.write_text("a,b\n1,2\n")
        assert study.main([*FAST, "--out", str(out)]) == 1
        assert "otra cabecera" in capsys.readouterr().err and out.read_text() == "a,b\n1,2\n"

    def test_rows_are_on_disk_as_soon_as_they_finish(self, tmp_path, monkeypatch):
        out = tmp_path / "e.csv"
        real, seen = study.measure, {}

        def dies_on_third(*a, **k):
            if len(seen) == 2:
                seen["rows"] = len(_rows(out))
                raise KeyboardInterrupt
            seen[len(seen)] = 1
            return real(*a, **k)
        monkeypatch.setattr(study, "measure", dies_on_third)
        with pytest.raises(KeyboardInterrupt):
            study.main([*FAST, "--kinds", "independent", "--out", str(out)])
        assert seen["rows"] == 2 and len(_rows(out)) == 2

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
        study.main([*FAST, "--kinds", "independent", "--out", str(out)])
        rows = _rows(out)
        assert [r["status"] for r in rows] == ["ok", "oom", "ok", "ok"] and rows[1]["note"]

    def test_another_error_is_not_swallowed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(study, "measure", lambda *a, **k: (_ for _ in ()).throw(ValueError("x")))
        with pytest.raises(ValueError):
            study.main([*FAST, "--kinds", "independent", "--out", str(tmp_path / "e.csv")])

    def test_arguments_are_validated(self, capsys):
        with pytest.raises(SystemExit):
            study.parse_args(["--steps", "6"])              # elastic_sampled: múltiplo de 4
        assert "múltiplo" in capsys.readouterr().err
        study.parse_args(["--steps", "6", "--kinds", "independent"])
        with pytest.raises(SystemExit):
            study.parse_args(["--batches", "32", "0"])      # todos los lotes, no solo el primero
        with pytest.raises(SystemExit):
            study.parse_args(["--min-measure-s", "-1"])

    def test_cuda_requested_without_gpu_fails_cleanly(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert study.main(["--device", "cuda", "--out", "/nonexistent/x.csv"]) == 1


class TestSmallFixes:
    def test_only_timm_backbones_are_profiled(self):
        assert model_profile._registered("histoencoder_prostate_s")
        assert model_profile._registered(f"{SMALL}.ffn25")
        assert not model_profile._registered("ijepa_vith14_1k")      # transformers: ni config ni ViT-H
        assert not model_profile._registered("hf:facebook/dinov2-small")
        with pytest.raises(ValueError, match="unknown"):
            profile_model("ijepa_vith14_1k")

    def test_benchmark_measures_the_full_width_of_an_elastic_model(self):
        from src.benchmark.benchmarker import Benchmarker
        m = TimmClassifier("matvit_tiny_patch16_224", num_classes=3, pretrained=False, img_size=32)
        Benchmarker(m, torch.device("cpu"), num_classes=3)
        assert m.backbone.width == 1.0 and m.backbone._fixed_width == 1.0

    def test_paravit_eval_passes_ffn_width(self):
        from src.commands import build_eval_cmd
        cmd = build_eval_cmd("a.pt", "c.yaml", ffn_widths=["0.25", "all"])
        assert cmd[-4:] == ["--ffn-width", "0.25", "--ffn-width", "all"]
        assert "--ffn-width" not in build_eval_cmd("a.pt", "c.yaml")
