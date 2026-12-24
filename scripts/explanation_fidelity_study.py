"""Do the explanation maps point at what the network uses? Grad-CAM, HiResCAM and occlusion.

For each trained checkpoint and ``--samples`` validation images it makes the three maps of the
predicted class and measures two things:

* Fidelity: what the probability falls when the 20 % of the image that the map marks is covered
  with its mean colour, against covering the same shape moved elsewhere (four places). The level
  to beat is ``centre``, a disc in the middle that looks at neither the image nor the network:
  where the subject is always centred (DermaMNIST) it wins well over half of the times.
* Sanity (Adebayo et al., 2018): rank correlation between the map and the one of the same network
  with the values of every weight shuffled. A map that hardly changes does not depend on what the
  network learnt.

    python scripts/explanation_fidelity_study.py checkpoints/.../best.pt [...]     # adds rows
    python scripts/explanation_fidelity_study.py --report                          # no GPU

The config is the one in the manifest of the run; the data, those of the machine profile
(``--machine``) or of ``--data-root``. Rows in ``docs/research/datos/fidelidad_mapas.csv``; results in
``docs/explicar.md``. Occlusion is made by covering, so its fidelity is partly circular; what it
shows is that a 7 x 7 sweep is enough to find what matters.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import re
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import predict  # noqa: E402
from eval import load_member  # noqa: E402
from src.explain import HOT_SHARE  # noqa: E402
from src.run_manifest import read_manifest  # noqa: E402
from src.training.monitor import cam_target, grad_cam  # noqa: E402

FINE = 14                       # parts per side of the shapes that are covered
SWEEP = 7                       # parts per side of the occlusion sweep
METHODS = ("gradcam", "hirescam", "occlusion", "centre")
FIELDS = ["dataset", "model", "run", "method", "samples", "fall", "fall_moved", "wins", "sanity"]
_DATA_ROOT = re.compile(r"^<data_root:([^>]+)>")
OUT = ROOT / "docs/research/datos/fidelidad_mapas.csv"


def covered(images: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """``images`` (B, C, H, W) with the parts of ``cells`` (B, g, g; True) at their mean colour."""
    mask = F.interpolate(cells[:, None].float(), size=images.shape[-2:], mode="nearest") > 0
    return torch.where(mask, images.mean(dim=(2, 3), keepdim=True), images)


def marked(maps: torch.Tensor) -> torch.Tensor:
    """The ``HOT_SHARE`` strongest parts of each map (B, h, w), as (B, FINE, FINE)."""
    fine = F.interpolate(maps[:, None], size=(FINE, FINE), mode="bilinear", align_corners=False)
    order = fine.flatten(1).argsort(dim=1, descending=True)[:, :round(HOT_SHARE * FINE * FINE)]
    flat = torch.zeros(len(maps), FINE * FINE, dtype=torch.bool, device=maps.device)
    return flat.scatter(1, order, True).view(-1, FINE, FINE)


def centre(like: torch.Tensor) -> torch.Tensor:
    """A map per row of ``like`` that is just the closeness to the middle."""
    at = torch.arange(FINE, device=like.device) - (FINE - 1) / 2
    return -(at[:, None] ** 2 + at[None] ** 2).expand(len(like), -1, -1)


def rank_correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Spearman, map by map (B, h, w). NaN for a flat map."""
    ranks = [m.flatten(1).argsort(1).argsort(1).float() for m in (a, b)]
    flat = (a.flatten(1).std(1) == 0) | (b.flatten(1).std(1) == 0)
    ranks = [r - r.mean(1, keepdim=True) for r in ranks]
    out = (ranks[0] * ranks[1]).sum(1) / (ranks[0].norm(dim=1) * ranks[1].norm(dim=1))
    return out.masked_fill(flat, float("nan"))


def shuffled(model: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """The same network with the values of each weight in another order."""
    out, g = copy.deepcopy(model), torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in out.parameters():
            p.copy_(p.flatten()[torch.randperm(p.numel(), generator=g).to(p.device)].view_as(p))
    return out


def hirescam(model, images: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
    """HiResCAM (Draelos and Carin, 2020): gradient times activation, without averaging the gradient."""
    module, kind, prefix = cam_target(model)
    seen: list[torch.Tensor] = []
    modules = module if isinstance(module, list) else [module]
    hooks = [m.register_forward_hook(lambda _m, _i, out: seen.append(out)) for m in modules]
    try:
        with torch.enable_grad():
            logits = model(images)
            act = [a for a in seen if kind == "tokens" or a.dim() == 4][-1]
            grad, = torch.autograd.grad(logits.gather(1, classes[:, None]).sum(), act)
    finally:
        for h in hooks:
            h.remove()
    maps = (act * grad).detach().float()
    if kind == "tokens":
        maps = maps[:, prefix:].sum(-1)
        side = math.isqrt(maps.shape[1])
        return maps.reshape(-1, side, side)
    channels_last = getattr(model.backbone, "output_fmt", "NCHW") == "NHWC"
    return maps.sum(-1 if channels_last else 1)


def study(checkpoint: Path, args) -> list[dict]:
    parts = checkpoint.parts[checkpoint.parts.index("checkpoints") + 1:]
    logs = Path(args.logs).joinpath(*parts[:-2])
    manifest = read_manifest(logs / f"run_{parts[-2]}.json")
    if not manifest:
        raise SystemExit(f"ERROR: no hay manifiesto de {checkpoint} en {logs}")
    config = manifest["config"]
    if args.data_root:              # the manifest hides the folder: <data_root:medmnist>/...
        config["data"] = {k: _DATA_ROOT.sub(lambda m: f"{args.data_root}/{m[1]}", v) if isinstance(v, str) else v
                          for k, v in config["data"].items()}
    if str(config["data"].get("splits", "")).startswith("<abs>"):
        del config["data"]["splits"]        # its folder is not in the manifest: the split of the dataset
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(config, f)
        f.flush()
        extra = ["--machine", args.machine] if args.machine else []
        cfg = predict.prepare_config(predict.parse_args(
            ["--checkpoint", str(checkpoint), "--config", f.name, *extra, "x.png"]), common=False)
    spec = predict.dataset_spec_from_config(cfg)
    task = spec.make_task(cfg)
    name = predict.resolve_model_name(None, cfg, [checkpoint])
    model = load_member(str(checkpoint), cfg, name, spec, "cuda")[0].eval()
    random = shuffled(model)
    data = spec.dataset(cfg["data"], "val")
    chosen = torch.randperm(len(data), generator=torch.Generator().manual_seed(0))[:args.samples].tolist()
    places = torch.Generator().manual_seed(1)
    rows: dict[str, list[torch.Tensor]] = {m: [] for m in METHODS}

    for i in range(0, len(chosen), args.batch):
        images = torch.stack([data[j][0] for j in chosen[i:i + args.batch]]).cuda()
        with torch.inference_mode():
            before, classes = task.probabilities(model(images)).max(1)
        classes = classes.clone()

        def prob(net, cells, images=images, classes=classes):
            with torch.inference_mode():
                return task.probabilities(net(covered(images, cells))).gather(1, classes[:, None])[:, 0]

        def sweep(net, images=images, prob=prob):
            parts = torch.eye(SWEEP ** 2, dtype=torch.bool, device="cuda").view(-1, 1, SWEEP, SWEEP)
            falls = [-prob(net, p.expand(len(images), -1, -1)) for p in parts]
            return torch.stack(falls, 1).view(-1, SWEEP, SWEEP)

        def maps(net, images=images, classes=classes, sweep=sweep):
            cam = torch.as_tensor(grad_cam(net, net, images, classes.cpu()).astype("float32")).cuda()
            return cam, hirescam(net, images, classes), sweep(net), centre(images)

        for method, found, other in zip(METHODS, maps(model), maps(random)):
            cells = marked(found)
            shifts = torch.randint(3, FINE - 2, (4, 2), generator=places).tolist()
            elsewhere = torch.stack([prob(model, cells.roll(s, (1, 2))) for s in shifts]).mean(0)
            rows[method].append(torch.stack([before - prob(model, cells), before - elsewhere,
                                             rank_correlation(found, other)]).cpu())
    out = []
    for method, found in rows.items():
        fall, moved, sanity = torch.cat(found, 1)
        out.append({"dataset": spec.name, "model": name, "run": parts[-2], "method": method,
                    "samples": len(fall), "fall": f"{fall.mean():.3f}", "fall_moved": f"{moved.mean():.3f}",
                    "wins": f"{(fall > moved).float().mean():.2f}", "sanity": f"{sanity.nanmean():.2f}"})
    return out


def report(rows: list[dict]) -> None:
    for r in rows:
        print(f"{r['dataset']:16}{r['model'][:30]:31}{r['method']:11}{r['fall']:>7} frente a {r['fall_moved']:>7}"
              f"  gana en {float(r['wins']):4.0%}  pesos barajados {r['sanity']:>5}  n={r['samples']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="*", type=Path)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--machine")
    ap.add_argument("--data-root", help="folder with one subfolder per dataset (medmnist, panda)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    rows = list(csv.DictReader(args.out.open())) if args.out.is_file() else []
    for checkpoint in [] if args.report else args.checkpoints:
        new = study(checkpoint, args)
        report(new)
        rows = [r for r in rows if (r["dataset"], r["run"]) != (new[0]["dataset"], new[0]["run"])] + new
        with args.out.open("w", newline="") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        torch.cuda.empty_cache()
    if args.report:
        report(rows)


if __name__ == "__main__":
    main()
