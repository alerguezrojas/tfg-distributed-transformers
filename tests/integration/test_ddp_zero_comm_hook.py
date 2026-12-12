"""Opciones de DDP (gloo, world_size=2): ZeRO-1 y compresión del gradiente.

ZeRO-1 da los mismos pesos que DDP sin ZeRO, ``consolidate_state_dict`` deja guardar el estado
completo del optimizador y ``--resume`` continúa igual que el run sin interrumpir; ``fp16`` y
``powersgd`` entrenan con pérdida finita.
"""
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.ddp_options import DDPOptions, wrap_zero_optimizer
from src.training.ddp_trainer import DDPTrainer

N_CLASSES = 5
STEPS = 6


def _data(rank):
    g = torch.Generator().manual_seed(rank)
    x = torch.randn(STEPS * 4, 3, 4, 4, generator=g)
    y = (torch.rand(STEPS * 4, N_CLASSES, generator=g) > 0.5).float()
    return DataLoader(TensorDataset(x, y), batch_size=4)


def _model():
    torch.manual_seed(1)
    return nn.Sequential(nn.Flatten(), nn.Linear(48, 64), nn.GELU(), nn.Linear(64, N_CLASSES))


def _trainer(tmp, rank, opts):
    model = _model()
    # Dos grupos con lr distinto, como el LLRD: ZeRO tiene que respetarlos
    groups = [{"params": list(model[1].parameters()), "lr": 0.01},
              {"params": list(model[3].parameters()), "lr": 0.05, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=0.01, weight_decay=0.1)
    if opts.zero_optimizer:
        opt = wrap_zero_optimizer(opt)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    return DDPTrainer(model, opt, sched, torch.device("cpu"), checkpoint_dir=f"{tmp}/ck",
                      rank=rank, world_size=2, ddp_options=opts)


def _weights(tr):
    return torch.cat([p.detach().flatten() for p in tr.model.parameters()])


def _worker(rank, port, tmp, scenario, opts):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    # PowerSGD's decompress calls torch.cuda.synchronize unconditionally: it is a CUDA hook.
    # These workers run on CPU, where the call can be a no-op (only in this spawned process).
    torch.cuda.synchronize = lambda *a, **k: None
    try:
        out = SCENARIOS[scenario](tmp, rank, opts)
        torch.save(out, f"{tmp}/{scenario}_r{rank}.pt")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _train(tmp, rank, opts):
    tr = _trainer(tmp, rank, opts)
    losses = [tr.train_epoch(_data(rank))["loss"] for _ in range(2)]
    tr.scheduler.step()
    return {"w": _weights(tr), "losses": losses}


def _resume(tmp, rank, opts):
    first = _trainer(tmp, rank, opts)
    first.train_epoch(_data(rank))
    first.scheduler.step()
    first.save_last_checkpoint(1, {"loss": 0.0})        # todos los ranks: es colectivo
    dist.barrier()
    first.train_epoch(_data(rank))                       # run sin interrumpir
    second = _trainer(tmp, rank, opts)
    second.load_checkpoint(f"{tmp}/ck")
    second.train_epoch(_data(rank))                      # run reanudado
    return {"w": _weights(first), "w_resumed": _weights(second)}


SCENARIOS = {"train": _train, "resume": _resume}


def _run(tmp_path, scenario, opts):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(port, str(tmp_path), scenario, opts), nprocs=2, join=True)
    return [torch.load(tmp_path / f"{scenario}_r{r}.pt", weights_only=True) for r in range(2)]


def test_zero1_matches_plain_ddp(tmp_path):
    (tmp_path / "a").mkdir()
    plain = _run(tmp_path / "a", "train", DDPOptions())
    zero = _run(tmp_path, "train", DDPOptions(zero_optimizer=True))
    assert torch.allclose(zero[0]["w"], zero[1]["w"], atol=1e-6)
    assert torch.allclose(zero[0]["w"], plain[0]["w"], atol=1e-5)


def test_zero1_checkpoint_and_resume(tmp_path):
    r = _run(tmp_path, "resume", DDPOptions(zero_optimizer=True))
    ckpt = torch.load(tmp_path / "ck" / "last.pt", weights_only=True)
    # Estado completo (los dos grupos, con los pasos de Adam), no solo el trozo del rank 0
    assert len(ckpt["optimizer_state_dict"]["param_groups"]) == 2
    assert len(ckpt["optimizer_state_dict"]["state"]) == 4
    assert torch.allclose(r[0]["w_resumed"], r[0]["w"], atol=1e-5)


def test_fp16_hook_trains_with_finite_loss(tmp_path):
    r = _run(tmp_path, "train", DDPOptions(comm_hook="fp16"))
    assert all(torch.isfinite(torch.tensor(x["losses"])).all() for x in r)
    assert torch.allclose(r[0]["w"], r[1]["w"], atol=1e-6)


def test_powersgd_hook_trains_with_finite_loss(tmp_path):
    opts = DDPOptions(comm_hook="powersgd", powersgd_rank=1, powersgd_warmup_steps=2)
    r = _run(tmp_path, "train", opts)
    assert all(torch.isfinite(torch.tensor(x["losses"])).all() for x in r)
    assert torch.allclose(r[0]["w"], r[1]["w"], atol=1e-6)
