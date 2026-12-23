"""Opciones de DDP (gloo, world_size=2): ZeRO-1 y compresión del gradiente.

ZeRO-1 da los mismos pesos que DDP sin ZeRO, ``consolidate_state_dict`` deja guardar el estado
completo del optimizador y ``--resume`` continúa igual que el run sin interrumpir; ``fp16`` y
``powersgd`` entrenan con pérdida finita.
"""
import gc
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import pytest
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
    # PowerSGD's decompress calls torch.cuda.synchronize (guarded by torch.cuda.is_available() in
    # torch 2.15, but on a machine with CUDA the guard passes and a CPU device index fails). These
    # workers run on CPU, so the call becomes a no-op (only in this spawned process).
    torch.cuda.synchronize = lambda *a, **k: None
    try:
        out = SCENARIOS[scenario](tmp, rank, opts)
        torch.save(out, f"{tmp}/{scenario}_r{rank}.pt")
        dist.barrier()
    finally:
        _teardown()


def _teardown():
    """Libera DDP y ZeRO antes de cerrar el grupo de procesos.

    Los escenarios dejan ciclos de referencias (p. ej. el ``consolidate_state_dict`` envuelto en
    ``_saves``) que, sin recolectar, se destruyen al salir del intérprete, con el grupo ya cerrado:
    gloo aborta con "terminate called without an active exception" (SIGABRT intermitente en CI).
    """
    gc.collect()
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


def _saves(tmp, rank, opts):
    """best.pt y last.pt de la misma época comparten una consolidación; la época siguiente
    vuelve a consolidar (el estado ha cambiado)."""
    tr = _trainer(tmp, rank, opts)
    calls = []
    real = tr.optimizer.consolidate_state_dict
    tr.optimizer.consolidate_state_dict = lambda to=0: (calls.append(to), real(to=to))
    tr.train_epoch(_data(rank))
    tr.save_checkpoint(1, {"loss": 0.0})
    tr.save_last_checkpoint(1, {"loss": 0.0})
    after_first = len(calls)
    tr.train_epoch(_data(rank))
    tr.save_last_checkpoint(2, {"loss": 0.0})
    after_second = len(calls)
    # Un segundo fit vuelve a numerar desde 1: el número repetido no debe reutilizar el estado
    tr.train_epoch(_data(rank))
    tr.save_last_checkpoint(1, {"loss": 0.0})
    return {"after_first": after_first, "after_second": after_second, "after_refit": len(calls)}


def _ema(tmp, rank, opts):
    """Two epochs with EMA; the evaluated weights must be the same on every rank."""
    from src.training.decorators import BudgetDecorator, EMADecorator
    tr = BudgetDecorator(EMADecorator(_trainer(tmp, rank, opts), decay=0.9),
                         max_hours=1e-9 if rank == 0 else 100)     # only rank 0 is out of time
    for epoch in (1, 2):
        tr.train_epoch(_data(rank))
        trained = _weights(tr)
        tr.eval_epoch(_data(rank))
        tr.save_checkpoint(epoch, {})
        tr.save_last_checkpoint(epoch, {})
    return {"w": trained, "ema": _weights(tr), "stop": tr.stop_request().reason}


def _energy_deep(tmp, rank, opts):
    """As the builder stacks ``ddp --inspect batch-table``: rank 0 trains in its own loop and never
    calls the budget's ``train_epoch``; the other rank does."""
    import logging
    from src.training.decorators import BudgetDecorator, DeepTracingDecorator, TracingDecorator
    readings = iter([0.0, 2.0] if rank else [2.0])     # Wh; rank 1 also reads when training starts
    budget = BudgetDecorator(_trainer(tmp, rank, opts), max_energy_wh=5.0, energy=readings.__next__)
    ctrl = (DeepTracingDecorator(budget, logging.getLogger("q"), features={"batch-table"})
            if rank == 0 else TracingDecorator(budget))
    ctrl.fit(_data(rank), _data(rank), 3)
    return {"worst": budget._worst["energy"], "steps": int(budget.optimizer.state_dict()["state"][0]["step"])}


SCENARIOS = {"energy_deep": _energy_deep, "ema": _ema, "train": _train, "resume": _resume, "saves": _saves}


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


def test_zero1_consolidates_once_per_epoch(tmp_path):
    r = _run(tmp_path, "saves", DDPOptions(zero_optimizer=True))
    assert [x["after_first"] for x in r] == [1, 1]
    assert [x["after_second"] for x in r] == [2, 2]
    assert [x["after_refit"] for x in r] == [3, 3]
    best = torch.load(tmp_path / "ck" / "best.pt", weights_only=True)
    last = torch.load(tmp_path / "ck" / "last.pt", weights_only=True)
    # Estado completo en los dos; last.pt es el de la tercera época, no uno consolidado antes.
    # En CPU el trozo del rank 0 apunta al estado vivo y nunca sale viejo: el que lo delataría
    # es el del rank 1 (3 de los 4 parámetros con este modelo), así que no cambiar el reparto.
    assert len(best["optimizer_state_dict"]["state"]) == 4
    steps = [int(v["step"]) for v in last["optimizer_state_dict"]["state"].values()]
    assert steps == [3 * STEPS] * 4


def test_fp16_hook_trains_with_finite_loss(tmp_path):
    r = _run(tmp_path, "train", DDPOptions(comm_hook="fp16"))
    assert all(torch.isfinite(torch.tensor(x["losses"])).all() for x in r)
    assert torch.allclose(r[0]["w"], r[1]["w"], atol=1e-6)


def test_powersgd_hook_trains_with_finite_loss(tmp_path):
    opts = DDPOptions(comm_hook="powersgd", powersgd_rank=1, powersgd_warmup_steps=2)
    r = _run(tmp_path, "train", opts)
    assert all(torch.isfinite(torch.tensor(x["losses"])).all() for x in r)
    assert torch.allclose(r[0]["w"], r[1]["w"], atol=1e-6)


# ── Revisión del PR: dispositivo de ZeRO, PowerSGD con AMP, monitor de capas, variantes ───────────

def _inf_worker(rank, port, tmp):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    torch.cuda.synchronize = lambda *a, **k: None
    try:
        _inf_scenario(rank, tmp)
    finally:
        _teardown()


def _inf_scenario(rank, tmp):
    """PowerSGD con un inf en un solo rank; los objetos de DDP mueren al salir de aquí."""
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.distributed.algorithms.ddp_comm_hooks import powerSGD_hook
    from src.training.ddp_options import finite_guarded_powersgd_hook
    model = DDP(_model())
    state_holder = {"state_after_overflow": None, "state_after_next": None}
    state = powerSGD_hook.PowerSGDState(process_group=None, matrix_approximation_rank=1,
                                        start_powerSGD_iter=2)
    model.register_comm_hook(state, finite_guarded_powersgd_hook)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    loader = list(_data(rank))
    losses = []
    for step, (x, y) in enumerate(loader):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
        # step 4 (already compressing): an AMP-style overflow on rank 1 only
        poisoned = step == 4 and rank == 1
        (loss * float("inf") if poisoned else loss).backward()
        if step == 4:
            # the inf reached every rank (P/Q all-reduce) and the state was emptied
            state_holder["state_after_overflow"] = len(state.error_dict) + len(state.q_memory_dict)
            opt.zero_grad()           # the scaler would skip this step
            continue
        if step == 5:
            state_holder["state_after_next"] = len(state.error_dict) + len(state.q_memory_dict)
        opt.step()
        losses.append(loss.item())
    state_holder["w"] = torch.cat([p.detach().flatten() for p in model.parameters()])
    state_holder["losses"] = losses
    torch.save(state_holder, f"{tmp}/inf_r{rank}.pt")
    dist.barrier()


def test_powersgd_survives_an_overflow_on_one_rank(tmp_path):
    """Sin el guardián, el inf entra en el error feedback y todos los pasos siguientes son NaN."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_inf_worker, args=(port, str(tmp_path)), nprocs=2, join=True)
    r = [torch.load(tmp_path / f"inf_r{k}.pt", weights_only=True) for k in range(2)]
    for out in r:
        assert out["state_after_overflow"] == 0          # empty on BOTH ranks
        assert out["state_after_next"] > 0               # and it compresses again, without NaN
        assert torch.isfinite(out["w"]).all()
        assert torch.isfinite(torch.tensor(out["losses"])).all()
    assert torch.allclose(r[0]["w"], r[1]["w"], atol=1e-6)


def test_zero_optimizer_is_built_on_the_training_device(monkeypatch):
    """ZeroRedundancyOptimizer fija su dispositivo con los parámetros: el modelo ya debe estar en
    el dispositivo de entrenamiento al envolver (en GPU, en CPU consolidaría tensores CPU por NCCL)."""
    from src.training import ddp_options
    from src.training.builder import TrainingSessionBuilder

    placed = []
    original_to = nn.Module.to

    def spy_to(self, *args, **kwargs):
        placed.append(args[0] if args else kwargs.get("device"))
        return self        # no real move: the point is that it happens BEFORE the wrapping

    class Stop(Exception):
        pass

    def fake_wrap(optimizer):
        raise Stop

    monkeypatch.setattr(ddp_options, "wrap_zero_optimizer", fake_wrap)
    monkeypatch.setattr(nn.Module, "to", spy_to)
    cfg = {"data": {"root": "/x", "metadata": "/y"},
           "model": {"name": "vit_tiny_patch16_224", "pretrained": False, "img_size": 32},
           "training": {"epochs": 1, "batch_size": 2, "lr": 0.001},
           "distributed": {"zero_optimizer": True}}
    device = torch.device("cuda", 0)             # solo se compara: spy_to no mueve nada
    builder = TrainingSessionBuilder(cfg, device, distributed=True)
    with pytest.raises(Stop):
        builder.build()
    monkeypatch.setattr(nn.Module, "to", original_to)
    assert device in placed          # el modelo se coloca antes de envolver el optimizador


def test_layer_monitor_reads_the_adam_state_inside_zero():
    from types import SimpleNamespace
    from src.training.monitor import LayerStatsMonitor

    p_own, p_other = nn.Parameter(torch.ones(3)), nn.Parameter(torch.ones(3))
    for p in (p_own, p_other):
        p.grad = torch.full((3,), 0.5)
    inner = torch.optim.AdamW([{"params": [p_own, p_other], "lr": 0.1}], lr=0.1)
    inner.state[p_own] = {"step": torch.tensor(2.0), "exp_avg": torch.full((3,), 0.2),
                          "exp_avg_sq": torch.full((3,), 0.04)}
    inner.state[p_other] = None                      # after a load: this rank does not own it
    zero_like = SimpleNamespace(optim=inner, state={}, param_groups=inner.param_groups)
    mon = LayerStatsMonitor(SimpleNamespace(optimizer=zero_like, model=nn.Module()), sink=None)
    hp = inner.param_groups[0]
    own = mon._update(p_own, hp)
    assert own is not None
    assert not torch.allclose(own, 0.1 * p_own.grad)                       # rebuilt from Adam
    assert mon._update(p_other, hp) is None                                # no data, no estimate


def test_ddp_variant_is_read_from_the_config_line():
    from src.training.ddp_options import config_line_variant
    assert config_line_variant({}) == ""
    assert config_line_variant({"zero": "1", "comm_hook": "powersgd"}) == "zero=1, comm_hook=powersgd"


def test_the_estimate_does_not_predict_zero_or_compressed_ddp_runs():
    from src.web.run_estimate import estimate_run, inputs_from_run
    base = dict(model="vit_tiny_patch16_224", dataset="x", mode="ddp", precision="amp",
                manifest=None, fallback_sizes=(1000, 300), fallback_gpu=("Tesla T4", "test"),
                dataset_info=lambda _n: (3, 5))
    line = {"batch": "16/GPU (global=32)", "train": "1000", "val": "300"}
    plain = inputs_from_run(config_line=line, **base)
    zero = inputs_from_run(config_line={**line, "zero": "1"}, **base)
    assert plain.variant == ""
    assert zero.variant == "zero=1"
    assert estimate_run(plain, [10.0, 10.0]).predicted_s is not None
    skipped = estimate_run(zero, [10.0, 10.0])
    assert skipped.predicted_s is None
    assert skipped.skipped


def test_layer_monitor_update_ratio_uses_only_this_ranks_parameters_with_zero():
    """Un grupo entero de otro rank da ``None`` (no 0.0) y uno repartido, el cociente de los
    parámetros propios: si no, las alertas de update_ratio saltarían en grupos que sí se actualizan."""
    from types import SimpleNamespace
    from src.training.monitor import LayerStatsMonitor

    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.5)
    inner = torch.optim.AdamW(model.parameters(), lr=0.1)
    own = model.blocks[1].weight                       # the only parameter this rank owns
    inner.state[own] = {"step": torch.tensor(2.0), "exp_avg": torch.full((2, 2), 0.2),
                        "exp_avg_sq": torch.full((2, 2), 0.04)}
    zero_like = SimpleNamespace(optim=inner, state={}, param_groups=inner.param_groups)
    mon = LayerStatsMonitor(SimpleNamespace(optimizer=zero_like, model=model), sink=None)
    rows = {r["name"]: r for r in mon._stats()}
    assert rows["blocks.0"]["update_ratio"] is None                # entirely another rank's
    split = rows["blocks.1"]["update_ratio"]                       # half owned
    hp = inner.param_groups[0]
    expected = mon._update(own, hp).norm().item() / own.norm().item()
    assert split == pytest.approx(expected)


@pytest.mark.parametrize("zero", [False, True])
def test_ema_and_budget_agree_across_ranks(tmp_path, zero):
    """EMA: same average on both ranks, different from the trained weights, which are the ones of
    a run without EMA. Budget: rank 0's decision reaches the other rank."""
    opts = DDPOptions(zero_optimizer=zero)
    r = _run(tmp_path, "ema", opts)
    # No bit a bit: con la CPU cargada el último bit puede variar entre procesos (medido: 1,5e-8)
    assert torch.allclose(r[0]["ema"], r[1]["ema"], atol=1e-6)
    assert torch.allclose(r[0]["w"], r[1]["w"], atol=1e-6)
    assert not torch.allclose(r[0]["ema"], r[0]["w"])
    assert r[0]["stop"] == r[1]["stop"] == "time_budget"
    last = torch.load(tmp_path / "ck" / "last.pt", weights_only=True)
    flat = torch.cat([v.flatten() for v in last["train_model_state_dict"].values()])
    assert torch.allclose(flat, r[0]["w"])


def test_energy_budget_adds_the_ranks_even_with_the_deep_loop(tmp_path):
    """2 Wh per rank and epoch: 4 spent + 4 of another epoch > 5, so there is only one."""
    r = _run(tmp_path, "energy_deep", DDPOptions())
    assert [r[k]["worst"] for k in (0, 1)] == [4.0, 4.0]
    assert [r[k]["steps"] for k in (0, 1)] == [STEPS, STEPS]
