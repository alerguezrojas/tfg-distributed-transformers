"""MatViT con DDP (gloo, 2 ranks): ambos eligen el mismo ancho en cada paso (aunque arranquen con
pesos y lotes distintos), DDP no se queja de parámetros sin gradiente y los pesos acaban iguales."""
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from src.models.elastic import width_at
from src.models.vit import TimmClassifier

STEPS = 6


def _worker(rank, port, tmp):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        torch.manual_seed(100 + rank)          # el entrenamiento siembra seed + rank
        model = TimmClassifier("matvit_tiny_patch16_224", num_classes=3, pretrained=False,
                               img_size=32)
        ddp = DDP(model)                       # difunde los pesos del rank 0
        opt = torch.optim.SGD(ddp.parameters(), lr=0.05)
        widths = []
        for _ in range(STEPS):
            opt.zero_grad()
            ddp(torch.randn(2, 3, 32, 32)).sum().backward()   # lotes distintos por rank
            opt.step()
            widths.append(model.backbone.last_width)
        flat = torch.cat([p.detach().flatten() for p in model.parameters()])
        torch.save({"widths": widths, "w": flat}, f"{tmp}/r{rank}.pt")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_both_ranks_draw_the_same_width_every_step(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(port, str(tmp_path)), nprocs=2, join=True)
    r0 = torch.load(tmp_path / "r0.pt", weights_only=True)
    r1 = torch.load(tmp_path / "r1.pt", weights_only=True)
    assert r0["widths"] == r1["widths"] == [width_at(i) for i in range(STEPS)]
    assert len(set(r0["widths"])) > 1
    assert torch.allclose(r0["w"], r1["w"], atol=1e-6)
