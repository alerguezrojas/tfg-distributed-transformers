"""Cabeza auxiliar de Gleason de PANDA: codificación, pérdida compuesta y que lo
auxiliar nunca llega a las probabilidades, las métricas ni los objetivos duros."""
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from src.data import panda
from src.data.registry import get_dataset_spec
from src.training.losses import AuxHeadsLoss, OUSMLoss, build_criterion
from src.training.tasks import MultiClassTask, get_task

AUX = (4, 4)


class TestEncodeGleason:
    @pytest.mark.parametrize("score, codes", [
        ("0+0", (0, 0)), ("negative", (0, 0)), ("3+3", (1, 1)), ("3+4", (1, 2)),
        ("4+3", (2, 1)), ("4+5", (2, 3)), ("5+3", (3, 1)), (" 5 + 5 ", (3, 3)),
    ])
    def test_codes(self, score, codes):
        assert panda.encode_gleason(score) == codes

    @pytest.mark.parametrize("bad", ["1+2", "3+", "x", "", "3+6", "nan"])
    def test_unknown_values_fail_loudly(self, bad):
        with pytest.raises(ValueError, match="gleason_score"):
            panda.encode_gleason(bad)


@pytest.fixture
def aux_panda_root(tmp_path):
    rows = [("a1", "radboud", 4, "4+3", "train"), ("b2", "karolinska", 0, "0+0", "train"),
            ("c3", "radboud", 0, "negative", "train"), ("d4", "radboud", 5, "5+4", "val")]
    meta = pd.DataFrame(rows, columns=["image_id", "data_provider", "isup_grade",
                                       "gleason_score", "split"])
    meta.drop(columns="split").to_csv(tmp_path / "train.csv", index=False)
    meta[["image_id", "split"]].to_csv(tmp_path / "splits.csv", index=False)
    mosaics = tmp_path / panda.DEFAULT_MOSAIC_DIR
    mosaics.mkdir()
    for i in meta["image_id"]:
        Image.fromarray(np.full((64, 64, 3), 128, np.uint8)).save(mosaics / f"{i}.jpg")
    return tmp_path


class TestDataset:
    def test_off_by_default_target_unchanged(self, aux_panda_root):
        spec = get_dataset_spec("panda")
        cfg = {"root": str(aux_panda_root), "image_size": 32}
        ds = spec.dataset(cfg, "train")
        assert ds.aux_targets is None and ds[0][1].shape == (6,)
        assert spec.aux_sizes(cfg) == () and spec.head_outputs(cfg) == 6

    def test_target_is_isup_then_the_two_patterns(self, aux_panda_root):
        spec = get_dataset_spec("panda")
        cfg = {"root": str(aux_panda_root), "image_size": 32, "aux_gleason": True}
        ds = spec.dataset(cfg, "train")
        assert spec.aux_sizes(cfg) == AUX and spec.head_outputs(cfg) == 14
        _, y = ds[0]                                   # a1: ISUP 4, "4+3"
        assert y.shape == (14,)
        assert y[:6].argmax().item() == 4
        assert y[6:10].argmax().item() == 2 and y[10:].argmax().item() == 1
        assert ds.targets.shape == (3, 6)              # the inspection tools still see ISUP
        assert ds[2][1][6:10].argmax().item() == 0     # "negative" -> no cancer

    def test_must_be_a_bool(self, aux_panda_root):
        with pytest.raises(ValueError, match="aux_gleason"):
            get_dataset_spec("panda").dataset(
                {"root": str(aux_panda_root), "aux_gleason": "yes"}, "train")


def _batch(n=5):
    torch.manual_seed(0)
    isup = torch.randint(0, 6, (n,))
    pri, sec = torch.randint(0, 4, (n,)), torch.randint(0, 4, (n,))
    targets = torch.cat([F.one_hot(isup, 6), F.one_hot(pri, 4), F.one_hot(sec, 4)], 1).float()
    return torch.randn(n, 14), targets, isup, pri, sec


class TestTaskAndLoss:
    def test_spec_task_only_has_aux_when_configured(self):
        spec = get_dataset_spec("panda")
        assert spec.make_task().aux_columns == 0
        cfg = {"data": {"aux_gleason": True}, "training": {"aux_weight": 0.3}}
        task = spec.make_task(cfg)
        assert task.aux_columns == 8 and task.aux_weight == 0.3 and task.ordinal
        assert spec.make_task({"data": {}, "training": {}}).aux_columns == 0

    def test_composite_loss(self):
        logits, targets, isup, pri, sec = _batch()
        loss = get_task("multiclass", True, AUX, 0.5, num_main=6).build_criterion()(logits, targets)
        expected = (F.cross_entropy(logits[:, :6], isup)
                    + 0.5 * (F.cross_entropy(logits[:, 6:10], pri)
                             + F.cross_entropy(logits[:, 10:], sec)))
        assert loss.item() == pytest.approx(expected.item(), abs=1e-6)

    def test_weight_zero_is_the_isup_loss_and_emd_is_kept(self):
        logits, targets, _, _, _ = _batch()
        for kind in ("ce", "ce_emd"):
            aux = get_task("multiclass", True, AUX, 0.0, num_main=6).build_criterion(kind)
            plain = get_task("multiclass", True).build_criterion(kind)
            assert aux(logits, targets).item() == pytest.approx(
                plain(logits[:, :6], targets[:, :6]).item(), abs=1e-6)

    def test_aux_head_receives_gradient(self):
        logits, targets, *_ = _batch()
        logits.requires_grad_(True)
        get_task("multiclass", True, AUX, 0.5, num_main=6).build_criterion()(logits, targets).backward()
        assert logits.grad[:, 6:].abs().sum() > 0

    def test_works_inside_ousm(self):
        logits, targets, *_ = _batch(6)
        crit = build_criterion({"ousm_k": 2}, task=get_task("multiclass", True, AUX, 0.5, num_main=6))
        assert isinstance(crit, OUSMLoss) and isinstance(crit.base, AuxHeadsLoss)
        assert crit(logits, targets).dim() == 0 and crit.base.reduction == "none"

    def test_negative_weight_rejected(self):
        with pytest.raises(ValueError, match="aux_weight"):
            MultiClassTask(aux_sizes=AUX, aux_weight=-1.0, num_main=6)

    def test_aux_heads_only_for_multiclass(self):
        with pytest.raises(ValueError, match="multiclass"):
            get_task("multilabel", aux_sizes=AUX)

    def test_predictions_and_metrics_only_see_isup(self):
        logits, targets, isup, _, _ = _batch(40)
        task = get_task("multiclass", True, AUX, num_main=6)
        probs = task.probabilities(logits)
        assert probs.shape == (40, 6)
        assert torch.allclose(probs, torch.softmax(logits[:, :6], 1))
        hard = task.hard_targets(targets)
        assert hard.shape == (40, 6) and hard.argmax(1).tolist() == isup.tolist()
        plain = get_task("multiclass", True)
        preds = task.predict(probs)
        assert task.metrics(preds, hard) == plain.metrics(preds, hard)
        assert "qwk" in task.metrics(preds, hard)

    def test_smoothing_touches_only_the_isup_part(self):
        _, targets, *_ = _batch()
        smoothed = get_task("multiclass", True, AUX, num_main=6).smooth_targets(targets, 0.1)
        assert torch.equal(smoothed[:, 6:], targets[:, 6:])
        assert smoothed[:, :6].sum(1).tolist() == pytest.approx([1.0] * 5)
        assert (smoothed[:, :6] > 0).all()

    def test_main_columns_are_idempotent(self):
        logits, targets, *_ = _batch()
        task = get_task("multiclass", True, AUX, num_main=6)
        assert task.main_targets(targets).shape == (5, 6)
        assert torch.equal(task.main_targets(task.main_targets(targets)),
                           task.main_targets(targets))
        assert torch.equal(task.main_logits(task.main_logits(logits)), logits[:, :6])
        hard = task.hard_targets(targets)
        assert torch.equal(task.hard_targets(hard), hard)       # what DDP / eval re-feed

    def test_aux_heads_need_num_main(self):
        with pytest.raises(ValueError, match="num_main"):
            MultiClassTask(aux_sizes=AUX)

    def test_spec_task_knows_its_main_columns(self):
        cfg = {"data": {"aux_gleason": True}, "training": {}}
        assert get_dataset_spec("panda").make_task(cfg).num_main == 6
