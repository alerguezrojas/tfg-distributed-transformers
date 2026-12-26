"""Inspect — what a finished run did not save, taken from the weights it kept.

A run without ``--monitor`` gets its followed images, its cloud, its errors and the blocks where each
answer is decided; one with it, only the blocks if they are missing. Always of one epoch, the one the
checkpoint is of. Before writing, the weights must give again what the run saved: the answers of the
monitor or the validation metrics (src/training/afterwards.py). Nothing is trained and no file
of the run is changed but the epoch that gains the blocks. If the pretrained weights it started from are
on this machine, how it was before training is read as well.

Usage:
    uv run python scripts/inspect_run.py 22122026_195256
    uv run python scripts/inspect_run.py 22122026_195256 --device cpu

Security: checkpoints are loaded with ``weights_only=True`` and only from ``checkpoints/``.
"""
import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from eval import build_eval_model, load_member, resolve_model_name  # noqa: E402
from src import precision  # noqa: E402
from src.analysis.io import list_epochs  # noqa: E402
from src.data.registry import dataset_spec_from_config  # noqa: E402
from src.explore.local import downloaded_models  # noqa: E402
from src.run_manifest import for_this_machine, read_manifest  # noqa: E402
from src.runs import weights  # noqa: E402
from src.runs.log_parser import load_epoch_frame  # noqa: E402
from src.runs.run_registry import RunInfo, discover_runs  # noqa: E402
from src.runs.run_status import RUNNING  # noqa: E402
from src.runs.run_summary import fold_events, summarize  # noqa: E402
from src.training import afterwards  # noqa: E402
from src.training.config_overrides import (add_machine_options, apply_set_overrides,  # noqa: E402
                                           resolve_machine, resolve_metadata)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Inspect a finished run with the weights it kept")
    parser.add_argument("run", help="Id of the run, as the web and `paravit runs` give it (DDMMYYYY_HHMMSS)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None,
                        help="Device (default: cuda if available, else cpu)")
    parser.add_argument("--batch-size", type=int, default=None, help="Images per batch (default: the run's, up to 64)")
    parser.add_argument("--root", type=Path, default=ROOT, help="Folder with logs/ and checkpoints/")
    add_machine_options(parser)
    return parser.parse_args(argv)


def run_config(run: RunInfo, args) -> tuple[dict, str]:
    """The config the run was trained with, with the folders of this machine, and its precision."""
    manifest = read_manifest(run.manifest_path) or {}
    cfg = manifest.get("config")
    if not isinstance(cfg, dict) or not isinstance(cfg.get("data"), dict) or not isinstance(cfg.get("model"), dict):
        raise afterwards.Refused("el run no guardó su configuración (no tiene manifiesto)")
    cfg = {**cfg, "data": for_this_machine(cfg["data"]), "model": dict(cfg["model"])}
    if manifest.get("model"):
        cfg["model"]["name"] = manifest["model"]
    resolve_machine(args, cfg)
    apply_set_overrides(cfg, args.set_)
    resolve_metadata(cfg)
    return cfg, run.precision or (cfg.get("training") or {}).get("precision") or "fp32"


def starting_model(run: RunInfo, cfg: dict, name: str, spec):
    """The network as it was before training: timm's pretrained weights, if they are here (nothing is
    downloaded). ``None`` when they are not, or if the run did not start from them."""
    import timm
    from timm.models import get_pretrained_cfg
    manifest = read_manifest(run.manifest_path) or {}
    if not weights.from_pretrained({**manifest, "config": cfg}) or not timm.is_model(name):
        return None
    known = get_pretrained_cfg(name)
    if known is None or f"{known.architecture}.{known.tag}" not in downloaded_models():
        return None
    with _from_this_machine():
        return build_eval_model(cfg, name, spec, pretrained=True)


@contextmanager
def _from_this_machine():
    """The Hub is not asked whether there is a newer version of what is already here."""
    from huggingface_hub import constants
    before = constants.HF_HUB_OFFLINE
    constants.HF_HUB_OFFLINE = True
    try:
        yield
    finally:
        constants.HF_HUB_OFFLINE = before


def added(epoch: int, blocks: bool, before: bool) -> str:
    if not blocks:
        return "Añadida la red antes de entrenar"
    return f"Añadidos los bloques de la época {epoch}" + (" y la red antes de entrenar" if before else "")


def _ready(model, device: torch.device, kind: str) -> afterwards.Loaded | None:
    return None if model is None else afterwards.Loaded(model.to(device), device, precision.autocast_dtype(kind))


def inspect(run: RunInfo, args) -> str:
    """Do it and say what was added. Raises ``Refused``."""
    table = load_epoch_frame(str(run.log_path), str(run.epoch_csv_path) if run.epoch_csv_path else None)
    if summarize(run, table, fold_events(run.events_path) if run.events_path else None).state == RUNNING:
        raise afterwards.Refused("el run no ha terminado")
    cfg, kind = run_config(run, args)
    checkpoint = weights.find(run, args.root, cfg)
    if checkpoint is None:
        raise afterwards.Refused("no hay pesos de este run en checkpoints/")
    spec = dataset_spec_from_config(cfg)
    task = spec.make_task(cfg)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Pesos: {checkpoint}   Dispositivo: {device}   Precisión: {kind if device.type == 'cuda' else 'fp32'}", flush=True)
    name = resolve_model_name(None, cfg, [checkpoint])
    model, ckpt = load_member(checkpoint, cfg, name, spec, device)
    epoch = weights.epoch_of(table, int(ckpt["epoch"]), ckpt.get("metrics") or {})
    if epoch is None:
        raise afterwards.Refused("no se puede saber de qué época del run son los pesos: sus métricas no son las de "
                                 "ninguna, o son las de varias")
    val = spec.dataset(cfg["data"], "val")
    if device.type == "cuda":
        precision.apply_backend_flags(kind)
    loaded, start = _ready(model, device, kind), _ready(starting_model(run, cfg, name, spec), device, kind)
    batch = args.batch_size or min(int((cfg.get("training") or {}).get("batch_size", 32)), 64)
    workers = min(int(cfg["data"].get("num_workers", 0)), 4)
    folder = (run.manifest_path or run.log_path).parent / f"inspect_{run.timestamp}"
    if list_epochs(folder):
        blocks, before = afterwards.add_blocks(folder, epoch, loaded, val, task, batch, workers, start)
        return added(epoch, blocks, before)
    afterwards.capture(folder, epoch, loaded, val, task, spec.classes, ckpt.get("metrics") or {}, batch, workers,
                       say=lambda text: print(text, flush=True), start=start)
    return f"Guardada la inspección de la época {epoch}"


def main(argv=None) -> None:
    args = parse_args(argv)
    args.root = args.root.resolve()
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("ERROR: --device cuda pedido, pero CUDA no está disponible")
    found = [r for r in discover_runs(args.root) if args.run in (r.run_id, r.timestamp)]
    if len(found) != 1:
        sys.exit(f"ERROR: {'no hay ningún run' if not found else 'hay varios runs'} con el id {args.run}")
    try:
        done = inspect(found[0], args)
    except afterwards.Refused as err:
        sys.exit(f"ERROR: {err}. No se ha guardado nada.")
    except FileNotFoundError as err:
        sys.exit(f"ERROR: en esta máquina no está {err.filename or err}, que hace falta para leer la validación")
    except KeyError as err:
        sys.exit(f"ERROR: falta data.{err.args[0]}: la da un perfil de la máquina (configs/machines/) o --set")
    print(done)


if __name__ == "__main__":
    main()
