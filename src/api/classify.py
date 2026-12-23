"""Probar una imagen suelta con el checkpoint de un run: ``scripts/predict.py`` como proceso aparte.

La web no importa torch. Aquí se decide qué config y qué checkpoint usa el run (nunca una ruta que
llegue del cliente), se comprueba la imagen y se lanza la misma orden que en la terminal, siempre en
CPU para no competir con un entrenamiento, de una en una y con tiempo máximo. La imagen y la config
viven en una carpeta temporal 0700 que se borra al acabar."""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image

from src.i18n import tr
from src.run_manifest import read_manifest
from src.web.run_registry import RunInfo

ROOT = Path(__file__).resolve().parents[2]          # the code; the runs may live under another root
MAX_IMAGE_BYTES = 20_000_000
MAX_PIXELS = 50_000_000                             # checked before decoding (decompression bombs)
TIMEOUT_S = 180
#: Formats of PIL that are accepted, with the extension ``predict.py`` expects of each.
FORMATS = {"PNG": ".png", "JPEG": ".jpg", "TIFF": ".tif", "BMP": ".bmp"}
CONTENT_TYPES = ("image/png", "image/jpeg", "image/tiff", "image/bmp")
DEFAULT_DATASET = "bigearthnet"                    # src/data/registry.py
#: Datasets whose images are not medical; any other carries the "not for diagnosis" notice.
NOT_MEDICAL = (DEFAULT_DATASET,)
_WEIGHTS = ("best.pt", "last.pt")                   # src/training/checkpoints.py, which imports torch
_THRESHOLD = re.compile(r"^Umbral\s*:\s*([0-9.]+)", re.MULTILINE)
_BUSY = threading.Lock()


class Unavailable(ValueError):
    """This run cannot classify images; the message says why."""


class BadImage(ValueError):
    """What was sent is not an image that is accepted."""


class Busy(RuntimeError):
    """Another image is being classified."""


class Failed(RuntimeError):
    """``predict.py`` did not give an answer; the message is its own."""


class TimedOut(RuntimeError):
    pass


@dataclass(frozen=True)
class Setup:
    """What a run needs to classify an image."""
    config: dict
    folder: Path                    # of its checkpoints
    weights: str                    # the file that will be read
    dataset: str


def _checkpoint_folder(run: RunInfo, root: Path, cfg: dict, stamp: str) -> Path | None:
    """``<checkpoint.dir>/<dataset>/<mode>/<model>/<stamp>``, the part after ``checkpoint.dir``
    being the one of the logs under ``logs/<env>/`` (TrainingSessionBuilder)."""
    where = (run.manifest_path or run.log_path).parent
    try:
        inside = where.relative_to(root / "logs").parts[1:]
    except ValueError:
        return None
    declared = (cfg.get("checkpoint") or {}).get("dir")
    bases = [Path(os.path.expanduser(str(declared)))] if declared else []
    bases.append(Path("checkpoints") / where.relative_to(root / "logs").parts[0])
    for base in bases:
        folder = root.joinpath(base, *inside, stamp)          # an absolute base replaces root
        if folder.is_dir() and any((folder / name).is_file() for name in _WEIGHTS):
            return folder
    return None


def setup_of(run: RunInfo, root: Path, datasets: dict[str, dict] | None) -> Setup:
    """``datasets`` is the registry as ``ProfileStore.catalog`` gives it (reading it here would
    import torch). Raises :class:`Unavailable`."""
    manifest = read_manifest(run.manifest_path) or {}
    cfg = manifest.get("config")
    if not isinstance(cfg, dict) or not isinstance(cfg.get("data"), dict) or not isinstance(cfg.get("model"), dict):
        raise Unavailable(tr("This run did not record its config (it has no manifest).",
                             "Este run no guardó su configuración (no tiene manifiesto)."))
    if datasets is None:
        raise Unavailable(tr("The dataset registry could not be read.", "No se ha podido leer el registro de datasets."))
    name = str(cfg["data"].get("name") or DEFAULT_DATASET).lower()
    if name not in datasets:
        raise Unavailable(tr("The dataset of this run is not known by this version: {d}",
                             "Esta versión no conoce el dataset de este run: {d}", d=name))
    if not datasets[name]["loose_images"]:
        raise Unavailable(tr("The samples of {d} are not a single image file: loose images cannot be classified.",
                             "Las muestras de {d} no son un único fichero de imagen: no se pueden clasificar imágenes sueltas.",
                             d=name))
    folder = _checkpoint_folder(run, root, cfg, str(manifest.get("run_id") or run.timestamp))
    if folder is None:
        raise Unavailable(tr("The checkpoint of this run is not on this machine.",
                             "El checkpoint de este run no está en esta máquina."))
    weights = next(name for name in _WEIGHTS if (folder / name).is_file())
    return Setup(cfg, folder, weights, name)


def image_extension(data: bytes) -> str:
    """The extension of an accepted image. Only the header is read. Raises :class:`BadImage`."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                kind, (width, height) = im.format, im.size
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as err:
        raise BadImage(tr("The image has too many pixels.", "La imagen tiene demasiados píxeles.")) from err
    except (OSError, ValueError, SyntaxError) as err:
        raise BadImage(tr("The file is not an image that can be read.",
                          "El fichero no es una imagen que se pueda leer.")) from err
    if kind not in FORMATS:
        raise BadImage(tr("Only PNG, JPEG, TIFF and BMP images are accepted.",
                          "Solo se admiten imágenes PNG, JPEG, TIFF y BMP."))
    if width * height > MAX_PIXELS:
        raise BadImage(tr("The image has too many pixels ({w} x {h}).",
                          "La imagen tiene demasiados píxeles ({w} x {h}).", w=width, h=height))
    return FORMATS[kind]


def command(config: Path, checkpoint: Path, image: Path, out: Path) -> list[str]:
    return [sys.executable, str(ROOT / "scripts" / "predict.py"), "--config", str(config),
            "--checkpoint", str(checkpoint), "--device", "cpu", "--out", str(out), str(image)]


def read_answer(out: Path, stdout: str) -> dict:
    """The CSV of ``predict.py`` (one image) plus the threshold it prints for sigmoid tasks."""
    with open(out, newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    found = _THRESHOLD.search(stdout)
    grade = row.get("expected_grade")
    predicted = row["predicted"].split(";") if found else [row["predicted"]]
    return {
        "predicted": [p for p in predicted if p != "-"],
        "expected_grade": float(grade) if grade else None,
        "threshold": float(found[1]) if found else None,
        "threshold_stored": "[aviso] el checkpoint no guarda el umbral" not in stdout,
        "classes": [{"name": k[2:], "probability": float(v)} for k, v in row.items() if k.startswith("p_")],
    }


def classify(setup: Setup, data: bytes) -> dict:
    """Raises :class:`BadImage`, :class:`Busy`, :class:`Failed` or :class:`TimedOut`."""
    extension = image_extension(data)
    if not _BUSY.acquire(blocking=False):
        raise Busy
    try:
        folder = Path(tempfile.mkdtemp(prefix="paravit-classify-"))          # 0700
        try:
            image, config, out = folder / f"image{extension}", folder / "config.yaml", folder / "out.csv"
            image.write_bytes(data)
            config.write_text(yaml.safe_dump(setup.config, sort_keys=False), encoding="utf-8")
            try:
                done = subprocess.run(command(config, setup.folder, image, out), cwd=ROOT, timeout=TIMEOUT_S,
                                      capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            except subprocess.TimeoutExpired as err:
                raise TimedOut from err
            if done.returncode != 0 or not out.is_file():
                lines = [line.strip() for line in done.stderr.splitlines() if line.strip()]
                why = lines[-1] if lines else f"exit code {done.returncode}"
                raise Failed(why.replace(f"{folder}{os.sep}", "")[-500:])
            return read_answer(out, done.stdout)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    finally:
        _BUSY.release()
