"""Predict — classify loose images (or folders of them) with a trained checkpoint.

Runs outside the training loop: loads one checkpoint (or an ensemble: the members' probabilities
are averaged, as in ``eval.py``) and classifies the given image files. The dataset named in the
config (``data.name``) decides how a file is read and how it is transformed — the SAME evaluation
transform used at test time (``spec.transforms("test")``) — and the task decides how the output is
read: softmax datasets give the top class (ordinal ones also the expected grade, sum k·p_k),
sigmoid datasets the classes above the threshold stored in the checkpoint.

Datasets whose samples are not a single image file (BigEarthNet: a multiband patch) have no image
reader and fail with a clear error; their validation samples (``--sample``) work as any other.

Usage:
    # One image, with the model recorded in the checkpoint
    uv run python scripts/predict.py --checkpoint checkpoints/local/single/vit_small/RUN \\
        --config configs/train_panda.yaml mosaic.jpg

    # A folder (recursive, sorted) with an ensemble, saving every class probability
    uv run python scripts/predict.py --config configs/train_panda.yaml \\
        --checkpoint runA/best.pt --checkpoint runB/best.pt mosaics/ --out preds.csv

    # Which parts of the image hold up the answer (src/explain.py): explain.json and one picture each
    uv run python scripts/predict.py --config configs/train_panda.yaml \\
        --checkpoint runA/best.pt mosaic.jpg --explain maps/

    # Samples that the monitor of a run follows, read again from the validation split
    uv run python scripts/predict.py --config configs/train_panda.yaml --checkpoint runA/best.pt \\
        --monitor-set logs/.../inspect_RUN --sample 12 --explain maps/

Security: checkpoints are loaded with ``weights_only=True``. Input paths are local and read as
given; when a folder is walked, symbolic links to directories are not followed and links to files
are skipped if they point outside the folder. Every file must be a regular file with an image
extension; PIL (through the dataset's reader) opens it.
"""

import argparse
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from src.training.config_overrides import add_machine_options, prepare_config  # noqa: E402
from src.analysis.io import load_monitor_set  # noqa: E402
from src.data.cards import card_of  # noqa: E402
from src.data.image_io import convert_8bit  # noqa: E402
from src.data.registry import dataset_spec_from_config  # noqa: E402
from src.explain import full_colour, grid_that_fits, grids_for, occlusion  # noqa: E402
from src.training.checkpoints import resolve_checkpoint  # noqa: E402
from src.training.monitor import core_classifier, last_linear, same_thumbnail  # noqa: E402
from eval import (load_member, resolve_model_name,  # noqa: E402
                  stored_threshold_metrics)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
DEFAULT_THRESHOLD = 0.5
EXIF_ORIENTATION = 0x0112
_OTHER_SPLIT = "la validación de esta máquina no es la del entrenamiento"
MAP_SIDE = 1024                                    # largest side of the pictures of --explain
_HOLDS, _AGAINST = (214, 84, 26), (38, 98, 168)    # orange: held it up; blue: spoke against it


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Classify images with a trained checkpoint")
    parser.add_argument("inputs", nargs="*", metavar="INPUT",
                        help="Image files or folders (searched recursively, sorted)")
    parser.add_argument("--checkpoint", type=str, action="append", required=True,
                        help="Checkpoint .pt file or run folder (resolves to its best.pt). "
                             "Repeat it for an ensemble: the probabilities are averaged")
    parser.add_argument("--config", type=str, default="configs/train.yaml",
                        help="Config YAML (dataset, model options such as img_size)")
    parser.add_argument("--model", type=str, default=None,
                        help="Override the model (default: the one stored in the checkpoint)")
    parser.add_argument("--out", type=str, default=None,
                        help="CSV path with the probability of every class")
    parser.add_argument("--batch-size", type=int, default=16, help="Images per batch")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None,
                        help="Device (default: cuda if available, else cpu)")
    parser.add_argument("--explain", type=str, default=None, metavar="FOLDER",
                        help="Also cover each image part by part and save there what held up the "
                             "answer: explain.json and one picture per image")
    parser.add_argument("--explain-grid", type=int, default=None, metavar="N",
                        help="Parts per side of the map (default: 7, or the tiles of a mosaic)")
    parser.add_argument("--explain-seconds", type=float, default=None, metavar="S",
                        help="Take a coarser map, or none, if it would take longer per image")
    parser.add_argument("--monitor-set", type=str, default=None, metavar="DIR",
                        help="inspect_* folder of a run: classify its monitored samples instead of image files")
    parser.add_argument("--sample", type=int, action="append", default=None, metavar="N",
                        help="Position of a sample in --monitor-set (repeat it for several)")
    parser.add_argument("--vectors", type=str, default=None, metavar="FILE.npz",
                        help="Also save the vector each image gives to the last layer, with the epoch of the weights")
    add_machine_options(parser)
    args = parser.parse_args(argv)
    if bool(args.monitor_set) != bool(args.sample):
        parser.error("--monitor-set y --sample van juntos")
    if bool(args.inputs) == bool(args.sample):
        parser.error("hacen falta imágenes o muestras del monitor (--sample), y no las dos cosas")
    if args.explain and len(args.checkpoint) > 1:
        parser.error("--explain necesita un solo checkpoint, no un conjunto")
    if args.vectors and len(args.checkpoint) > 1:
        parser.error("--vectors necesita un solo checkpoint, no un conjunto")
    if args.explain_grid is not None and not 2 <= args.explain_grid <= 32:
        parser.error("--explain-grid debe estar entre 2 y 32")
    return args


# ── Inputs ──────────────────────────────────────────────────────────────────────

def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _walk_images(folder: Path) -> list[Path]:
    """Images under ``folder`` in a deterministic order. Directory links are not followed and
    file links that resolve outside ``folder`` are skipped."""
    root = folder.resolve()
    found = []
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if not is_image_file(path):
                continue
            if path.is_symlink() and not path.resolve().is_relative_to(root):
                continue
            found.append(path)
    return found


def collect_inputs(inputs) -> list[Path]:
    """Expand files and folders into the list of image files (order kept, no duplicates).
    Raises ``ValueError`` for a missing path, a file that is not an image or an empty folder."""
    files: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if path.is_dir():
            found = _walk_images(path)
            if not found:
                raise ValueError(f"{path}: la carpeta no contiene imágenes "
                                 f"({', '.join(IMAGE_EXTENSIONS)})")
            files += found
        elif path.is_file():
            if not is_image_file(path):
                raise ValueError(f"{path}: no es un fichero de imagen "
                                 f"({', '.join(IMAGE_EXTENSIONS)})")
            files.append(path)
        else:
            raise ValueError(f"{path}: no existe o no es un fichero regular")
    return list(dict.fromkeys(files))


def read_upright(path: Path, reader):
    """``reader(path)`` with the EXIF orientation applied, as every viewer shows the photo. Only
    here: the readers of the datasets stay as they are, so training does not change."""
    with Image.open(path) as im:
        if im.getexif().get(EXIF_ORIENTATION, 1) == 1:
            return reader(path)
        with tempfile.TemporaryDirectory() as folder:
            turned = Path(folder) / "upright.tif"          # lossless, keeps 16-bit and float images
            ImageOps.exif_transpose(im).save(turned)
            return reader(turned)


class ImageFiles(Dataset):
    """Image files read by the dataset's reader and transformed like its evaluation split."""

    def __init__(self, files, reader, transform):
        self.files, self.reader, self.transform = list(files), reader, transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.files[idx]
        try:
            return self.transform(read_upright(path, self.reader))
        except (OSError, ValueError, SyntaxError) as err:     # PIL: not an image / truncated file
            raise ValueError(f"{path}: no se puede leer como imagen ({err})") from err


class MonitoredSamples(Dataset):
    """Samples that the monitor of a run follows, read again from the validation split. The split may
    have changed since: a sample whose label or thumbnail is not the stored one raises ``ValueError``,
    because the answer would be about another image."""

    def __init__(self, folder: Path, positions, val, task):
        self.stored, self.positions, self.val, self.task = load_monitor_set(folder), list(positions), val, task
        out = [p for p in self.positions if not 0 <= p < len(self.stored.indices)]
        if out:
            raise ValueError(f"{folder}: no tiene la muestra {out[0]} (de 0 a {len(self.stored.indices) - 1})")

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, idx: int) -> torch.Tensor:
        pos = self.positions[idx]
        where = int(self.stored.indices[pos])
        if where >= len(self.val):
            raise ValueError(f"muestra {pos}: {_OTHER_SPLIT}")
        try:
            image, target = self.val[where]
        except OSError as err:
            raise ValueError(f"muestra {pos}: no se puede leer ({err})") from err
        label = self.task.hard_targets(target[None].float())[0].numpy()
        thumb = None if self.stored.thumbs is None else self.stored.thumbs[pos]
        if not np.array_equal(label, self.stored.targets[pos]) or (thumb is not None and not same_thumbnail(image, thumb)):
            raise ValueError(f"muestra {pos}: {_OTHER_SPLIT}")
        return image


# ── Inference ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def infer(model, loader, device, task) -> torch.Tensor:
    """Probabilities (N, C) of every image of the loader, in order."""
    model.eval()
    return torch.cat([task.probabilities(model(images.to(device))).cpu() for images in loader])


@contextmanager
def last_vectors(model):
    """What reaches the last linear layer while it is open, which is what the monitor saves as ``embeddings``."""
    found: list[torch.Tensor] = []
    head = last_linear(core_classifier(model))
    hook = head.register_forward_hook(lambda _m, inputs, _o: found.append(inputs[0].detach().float().cpu())) if head else None
    try:
        yield found
    finally:
        if hook is not None:
            hook.remove()


def predict_members(paths, cfg: dict, model_name: str, spec, loader, device, task):
    """Mean probabilities of one checkpoint or of an ensemble, and the members' checkpoint
    info. Members are loaded one at a time, so only one model lives in memory."""
    probs, infos = [], []
    for path in paths:
        model, ckpt = load_member(path, cfg, model_name, spec, device)
        with last_vectors(model) as vectors:
            probs.append(infer(model, loader, device, task))
        infos.append({"epoch": ckpt.get("epoch", "?"), "metrics": ckpt.get("metrics", {}), "vectors": vectors})
        del model, ckpt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return torch.stack(probs).mean(dim=0), infos


def decision_threshold(task, infos) -> tuple[float, bool]:
    """Threshold stored in the checkpoint(s) (sigmoid tasks) and whether it was found; softmax
    tasks have none and return the default."""
    if not task.searches_threshold:
        return DEFAULT_THRESHOLD, True
    stored = stored_threshold_metrics(infos).get("optimal_threshold")
    return (DEFAULT_THRESHOLD, False) if stored is None else (float(stored), True)


def build_table(files, probs, classes, task, threshold: float) -> pd.DataFrame:
    """One row per image: file, predicted, prob (the highest class probability), the expected
    grade for ordinal tasks, and one ``p_<class>`` column per class. Sigmoid tasks list every
    class above ``threshold`` in ``predicted`` (``-`` if none)."""
    p = probs.numpy() if torch.is_tensor(probs) else np.asarray(probs)
    hard = task.predict(torch.as_tensor(p), threshold).numpy().astype(bool)
    if task.sigmoid_outputs:
        predicted = [";".join(c for c, on in zip(classes, row) if on) or "-" for row in hard]
    else:
        predicted = [classes[i] for i in p.argmax(axis=1)]
    table = {"file": [str(f) for f in files], "predicted": predicted,
             "prob": p.max(axis=1).round(4)}
    if getattr(task, "ordinal", False):
        table["expected_grade"] = (p * np.arange(p.shape[1])).sum(axis=1).round(3)
    for i, name in enumerate(classes):
        table[f"p_{name}"] = p[:, i].round(5)
    return pd.DataFrame(table)


def save_vectors(path: Path, info: dict) -> None:
    """``vectors`` ``(N, D)``, and which weights they are of: ``epoch`` and the validation ``metrics`` (JSON)."""
    if not info["vectors"]:
        sys.exit("ERROR: este modelo no tiene una última capa lineal de la que leer los vectores")
    metrics = {k: float(v) for k, v in (info["metrics"] or {}).items() if isinstance(v, int | float)}
    np.savez(path, vectors=torch.cat(info["vectors"]).numpy(), epoch=info["epoch"], metrics=json.dumps(metrics))


def print_table(table: pd.DataFrame) -> None:
    cols = [c for c in ("file", "predicted", "prob", "expected_grade") if c in table]
    print(table[cols].to_string(index=False))


# ── Explanation (src/explain.py) ────────────────────────────────────────────────

def picture(path: Path, drops: np.ndarray, clear: bool) -> Image.Image:
    """The image with each part tinted by what covering it did to the class: orange if the class
    fell, blue if it rose; the strongest part has the most colour."""
    with Image.open(path) as im:
        im = convert_8bit(ImageOps.exif_transpose(im), "RGB")
        im.thumbnail((MAP_SIDE, MAP_SIDE))
        base = np.asarray(im, dtype=np.float32)
    h, w = base.shape[:2]
    g = drops.shape[0]
    cells = drops[np.arange(h) * g // h][:, np.arange(w) * g // w]
    alpha = 0.6 * np.abs(cells) / full_colour(float(np.abs(drops).max()), clear)
    tint = np.where(cells[..., None] >= 0, np.float32(_HOLDS), np.float32(_AGAINST))
    return Image.fromarray((base + (tint - base) * alpha[..., None]).round().astype(np.uint8))


def mosaic_tiles(spec, data_cfg: dict) -> int | None:
    """Tiles of each image if the dataset is made of mosaics (``mosaics_l1_16x256``: 16)."""
    name = data_cfg.get("mosaics") or card_of(spec.name).default_mosaics
    tiles, by, side = Path(str(name or "")).name.rpartition("_")[2].partition("x")
    return int(tiles) if by and tiles.isdigit() and side.isdigit() else None


def explain_one(path: Path | str, image, probabilities, task, classes, threshold: float, side: int,
                batch: int) -> tuple[dict, np.ndarray]:
    """The entry of ``explain.json`` and the map of one image, told on the screen: the map is of
    its most probable class (in binary tasks, of its absence if it is under the threshold). In
    multi-label tasks ``under`` says that not even that class passes it: the answer is none."""
    with torch.inference_mode():
        first = probabilities(image[None])[0]
    target = int(first.argmax())
    none = task.searches_threshold and float(first[target]) <= threshold
    negative = none and len(classes) == 1
    under = none and not negative
    e = occlusion(probabilities, image, target, negative=negative, grid=side, batch=batch)
    name = f"no {classes[target]}" if negative else classes[target]
    c = e.check
    print(f"{path}: sin el {c.covered:.0%} que más influye, {name} pasa de {c.before:.2f} a "
          f"{c.hot:.2f}; tapando lo mismo en otro sitio, {c.moved:.2f}."
          + ("" if c.clear else " Ninguna zona destaca.")
          + (f" Ninguna clase supera el umbral; {name} es la más probable." if under else ""))
    entry = {"file": str(path), "grid": side, "target": classes[target], "negative": negative, "under": under,
             "drops": {k: np.round(d.numpy(), 6).tolist() for k, d in zip(classes, e.drops)},
             "check": {"covered": round(c.covered, 3), "before": round(c.before, 4),
                       "hot": round(c.hot, 4), "moved": round(c.moved, 4), "clear": c.clear}}
    return entry, (-e.drops[target] if negative else e.drops[target]).numpy()


def explain_files(files, dataset, model, device, task, classes, threshold: float, folder: Path,
                  grids: tuple[int, ...], seconds: float | None, batch: int) -> list[dict]:
    """A map per image (:func:`explain_one`), written to ``folder``; the monitored samples, which are
    not a file, have no picture."""
    model.eval()
    # A local tool that writes where its user says; the web always gives it a temporary folder.
    folder.mkdir(parents=True, exist_ok=True)  # NOSONAR

    def probabilities(images):
        return task.probabilities(model(images.to(device)))

    found = []
    for i, path in enumerate(files):
        image = dataset[i].to(device)
        side = grids[0] if seconds is None else grid_that_fits(probabilities, image, seconds, grids)
        if side is None:
            found.append({"file": str(path), "grid": None})
            print(f"{path}: sin mapa, tardaría más de {seconds:g} s")
            continue
        entry, drops = explain_one(path, image, probabilities, task, classes, threshold, side, batch)
        found.append(entry)
        if isinstance(path, Path):
            picture(path, drops, entry["check"]["clear"]).save(folder / f"{i:03d}_{path.stem}.png")
    (folder / "explain.json").write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")  # NOSONAR
    return found


def explain(args, cfg: dict, spec, task, files, dataset, checkpoint, model_name: str, device,
            threshold: float) -> None:
    """``--explain``: the maps of every image."""
    model, _ = load_member(checkpoint, cfg, model_name, spec, device)
    grids = (args.explain_grid,) if args.explain_grid else grids_for(mosaic_tiles(spec, cfg["data"]))
    print()
    explain_files(files, dataset, model, device, task, spec.classes, threshold,
                  Path(args.explain), grids, args.explain_seconds, args.batch_size)
    print(f"\nMapas guardados en: {args.explain}")


def open_images(args, cfg: dict, spec, task) -> tuple[list, Dataset]:
    """What the images are called and the dataset that gives them: the files, or the samples of
    ``--monitor-set``. Raises ``ValueError`` or ``OSError``."""
    if args.sample:
        val = spec.dataset(cfg["data"], "val")
        return [f"muestra {p}" for p in args.sample], MonitoredSamples(Path(args.monitor_set), args.sample, val, task)
    files = collect_inputs(args.inputs)
    return files, ImageFiles(files, spec.image_reader(cfg["data"]), spec.transforms("test"))


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out) if args.out else None
    if out is not None and out.suffix.lower() != ".csv":
        sys.exit(f"ERROR: --out debe ser un fichero .csv, no '{out}'")
    try:
        collect_inputs(args.inputs)                 # a wrong path is told before anything is loaded
    except ValueError as err:
        sys.exit(f"ERROR: {err}")

    cfg = prepare_config(args, common=False)
    spec = dataset_spec_from_config(cfg)
    if spec.image_reader is None and not args.sample:
        sys.exit(f"ERROR: el dataset '{spec.name}' no se puede leer desde imágenes sueltas "
                 f"(sus muestras no son un único fichero de imagen); `predict` no está "
                 f"disponible para él.")
    task = spec.make_task(cfg)
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("ERROR: --device cuda pedido, pero CUDA no está disponible")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    try:
        files, dataset = open_images(args, cfg, spec, task)
    except FileNotFoundError as err:
        sys.exit(f"ERROR: en esta máquina no está {err.filename or err}, que hace falta para leer las muestras")
    except KeyError as err:
        sys.exit(f"ERROR: falta data.{err.args[0]}: la da un perfil de la máquina (configs/machines/) o --set")
    except (ValueError, OSError) as err:
        sys.exit(f"ERROR: {err}")
    paths = [resolve_checkpoint(c) for c in args.checkpoint]
    model_name = resolve_model_name(args.model, cfg, paths)
    print(f"Checkpoint : {', '.join(str(p) for p in paths)}"
          + (f" (conjunto de {len(paths)}, probabilidades promediadas)" if len(paths) > 1 else ""))
    print(f"Dataset    : {spec.name} ({task.name}, {spec.num_classes} clases)")
    print(f"Modelo     : {model_name}")
    print(f"Imágenes   : {len(files)}   Dispositivo: {device}\n")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    try:
        probs, infos = predict_members(paths, cfg, model_name, spec, loader, device, task)
    except ValueError as err:                       # unreadable image, or another sample
        sys.exit(f"ERROR: {err}")
    except RuntimeError as err:                     # weights that do not fit the model/config
        sys.exit(f"ERROR: el checkpoint no encaja con el modelo '{model_name}' y la config "
                 f"(¿otra resolución o pooling?): {str(err).splitlines()[0]}")

    threshold, found = decision_threshold(task, infos)
    if not found:
        print(f"[aviso] el checkpoint no guarda el umbral; se usa {DEFAULT_THRESHOLD}")
    table = build_table(files, probs, spec.classes, task, threshold)
    if task.searches_threshold:
        print(f"Umbral     : {threshold:.2f}\n")
    print_table(table)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        print(f"\nProbabilidades guardadas en: {out}")
    if args.vectors:
        save_vectors(Path(args.vectors), infos[0])
    if args.explain:
        explain(args, cfg, spec, task, files, dataset, paths[0], model_name, device, threshold)


if __name__ == "__main__":
    main()
