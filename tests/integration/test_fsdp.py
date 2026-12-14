"""FSDP2 (gloo, world_size=2, CPU): mismos pesos que DDP, checkpoint completo y reanudación.

Compara ``FSDPTrainer`` con ``DDPTrainer`` sobre el mismo ViT diminuto, la misma semilla, el
mismo optimizador LLRD y los mismos datos: tras unos pasos los pesos coinciden (el orden de las
sumas del reduce-scatter difiere del all-reduce, de ahí la tolerancia).
"""
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, TensorDataset

from src.models.vit import build_llrd_optimizer, build_model
from src.training.ddp_trainer import DDPTrainer
from src.training.fsdp_trainer import FSDPTrainer, require_fsdp2, shard_model

N_CLASSES = 5
STEPS = 4
GRAD_CLIP = 0.05          # pequeño: recorta casi siempre, así la norma global importa


def _data(rank):
    g = torch.Generator().manual_seed(rank)
    x = torch.randn(STEPS * 2, 3, 32, 32, generator=g)
    y = (torch.rand(STEPS * 2, N_CLASSES, generator=g) > 0.5).float()
    return DataLoader(TensorDataset(x, y), batch_size=2)


def _model(seed=0):
    torch.manual_seed(seed)
    return build_model("vit_tiny_patch16_224", num_classes=N_CLASSES, pretrained=False,
                       dropout=0.0, img_size=32)


def _trainer(kind, tmp, rank, reshard=True, seed_by_rank=False):
    # The launcher seeds with seed + rank, so every rank builds different initial weights
    model = _model(rank if seed_by_rank else 0)
    if kind == "fsdp":
        shard_model(model, reshard_after_forward=reshard)
    opt = build_llrd_optimizer(model, 0.01, 0.05, 0.75)          # después de fully_shard
    cls = FSDPTrainer if kind == "fsdp" else DDPTrainer
    return cls(model, opt, None, torch.device("cpu"), checkpoint_dir=f"{tmp}/{kind}", rank=rank,
               world_size=2, grad_clip=GRAD_CLIP)


def _group_lrs(tr):
    """nombre de parámetro -> (lr, weight_decay) según los grupos del optimizador."""
    by_id = {id(p): n.removeprefix("module.") for n, p in tr.model.named_parameters()}
    return {by_id[id(p)]: (g["lr"], g["weight_decay"])
            for g in tr.optimizer.param_groups for p in g["params"]}


def _full_state(tr):
    """Pesos completos (en el rank 0 con FSDP; los otros ranks reciben {})."""
    return {k: v.detach().clone() for k, v in tr._model_state_dict().items()}


def _worker(rank, port, tmp, scenario, kwargs):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        out = SCENARIOS[scenario](tmp, rank, **kwargs)
        if rank == 0:
            torch.save(out, f"{tmp}/{scenario}.pt")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _compare(tmp, rank, kind, reshard=True, seed_by_rank=False):
    tr = _trainer(kind, tmp, rank, reshard, seed_by_rank)
    groups = _group_lrs(tr)
    res = [tr.train_epoch(_data(rank)) for _ in range(2)]
    ev = tr.eval_epoch(_data(rank))                     # la evaluación va en todos los ranks
    return {"state": _full_state(tr), "groups": groups, "loss": [r["loss"] for r in res],
            "eval_loss": ev["loss"]}


def _checkpoint_resume(tmp, rank):
    first = _trainer("fsdp", tmp, rank)
    first.train_epoch(_data(rank))
    first.save_checkpoint(1, {"loss": 0.5})              # best.pt: todos los ranks, escribe el 0
    first.save_last_checkpoint(1, {"loss": 0.5})
    dist.barrier()
    first.train_epoch(_data(rank))                       # run sin interrumpir
    uninterrupted = _full_state(first)
    second = _trainer("fsdp", tmp, rank)
    second.load_checkpoint(f"{tmp}/fsdp")                # last.pt
    second.train_epoch(_data(rank))                      # run reanudado
    return {"uninterrupted": uninterrupted, "resumed": _full_state(second)}


def _step_returns_float(tmp, rank):
    tr = _trainer("fsdp", tmp, rank)
    images, labels = next(iter(_data(rank)))
    tr.optimizer.zero_grad()
    tr.criterion(tr.model(images), labels).backward()
    return {"norm_type": type(tr._optimizer_step()).__name__}


def _grad_scaler(tmp, rank):
    """El GradScaler de siempre ve el inf de UN solo rank en sus gradientes DTensor."""
    model = shard_model(_model())
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=1024.0)
    images, labels = next(iter(_data(rank)))
    scaler.scale(torch.nn.functional.binary_cross_entropy_with_logits(model(images), labels)
                 ).backward()
    if rank == 1:
        grad = next(p.grad for p in model.parameters()
                    if p.grad is not None and p.grad.to_local().numel() > 0)
        grad.to_local().view(-1)[0] = float("inf")
    before = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    return {"scale_before": before, "scale_after": scaler.get_scale()}


SCENARIOS = {"compare": _compare, "resume": _checkpoint_resume, "norm": _step_returns_float,
             "scaler": _grad_scaler}


def _run(tmp_path, scenario, **kwargs):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(port, str(tmp_path), scenario, kwargs), nprocs=2, join=True)
    return torch.load(tmp_path / f"{scenario}.pt", weights_only=True)


def _assert_same_state(a, b, atol=1e-4):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.allclose(a[k], b[k], atol=atol), k


@pytest.mark.parametrize("reshard", [True, False])
def test_fsdp_matches_ddp_with_the_same_llrd_groups(tmp_path, reshard):
    (tmp_path / "ddp").mkdir()
    ddp = _run(tmp_path / "ddp", "compare", kind="ddp")
    fsdp = _run(tmp_path, "compare", kind="fsdp", reshard=reshard)
    assert fsdp["groups"] == ddp["groups"]
    assert len({lr for lr, _ in fsdp["groups"].values()}) > 2        # LLRD: varios lr distintos
    assert all(torch.isfinite(torch.tensor(fsdp["loss"])))
    _assert_same_state(fsdp["state"], ddp["state"])
    assert fsdp["eval_loss"] == pytest.approx(ddp["eval_loss"], abs=1e-4)


def test_fsdp_starts_from_rank0_weights_when_every_rank_built_its_own(tmp_path):
    """DDP broadcasts rank 0's weights; fully_shard does not, so shard_model must."""
    (tmp_path / "ddp").mkdir()
    ddp = _run(tmp_path / "ddp", "compare", kind="ddp", seed_by_rank=True)
    fsdp = _run(tmp_path, "compare", kind="fsdp", seed_by_rank=True)
    _assert_same_state(fsdp["state"], ddp["state"])


def _buffers(tmp, rank):
    from torch import nn
    from src.training.fsdp_trainer import broadcast_from_rank0
    bn = nn.BatchNorm1d(3)
    bn.running_mean.fill_(float(rank + 1))
    broadcast_from_rank0(bn.buffers())
    means = [None] * dist.get_world_size()
    dist.all_gather_object(means, bn.running_mean.clone())   # rank 1's value reaches rank 0's output
    return {"means": means}


SCENARIOS["buffers"] = _buffers


def test_buffers_are_broadcast_from_rank0(tmp_path):
    means = _run(tmp_path, "buffers")["means"]
    assert len(means) == 2
    for mean in means:                                  # rank 1 started at 2: only the broadcast makes it 1
        assert torch.equal(mean, torch.ones(3))


def test_resume_reads_the_checkpoint_on_cpu(tmp_path):
    assert FSDPTrainer._checkpoint_map_location(None) == "cpu"
    assert DDPTrainer._checkpoint_map_location(type("T", (), {"device": "cuda:0"})()) == "cuda:0"


def test_checkpoints_are_full_state_dicts_and_resume_matches(tmp_path):
    out = _run(tmp_path, "resume")
    for name in ("best.pt", "last.pt"):
        ckpt = torch.load(tmp_path / "fsdp" / name, weights_only=True)
        plain = _model()                                   # un modelo normal, sin FSDP
        plain.load_state_dict(ckpt["model_state_dict"])    # estricto: claves y formas completas
        assert not any(hasattr(v, "to_local") for v in ckpt["model_state_dict"].values())
    assert "optimizer_state_dict" in ckpt
    _assert_same_state(out["resumed"], out["uninterrupted"], atol=1e-5)


def test_the_gradient_norm_is_read_as_a_float_on_every_rank(tmp_path):
    assert _run(tmp_path, "norm")["norm_type"] == "float"


def test_grad_scaler_skips_the_step_on_every_rank_when_only_one_has_inf(tmp_path):
    out = _run(tmp_path, "scaler")
    assert out["scale_after"] == out["scale_before"] / 2           # rank 0 también vio el inf


def test_require_fsdp2_reports_the_versions(monkeypatch):
    require_fsdp2()                                        # el torch de los tests lo tiene
    monkeypatch.setattr(torch, "__version__", "2.4.1+cu121")
    with pytest.raises(RuntimeError, match=r"torch >= 2\.6.*2\.4\.1"):
        require_fsdp2()
