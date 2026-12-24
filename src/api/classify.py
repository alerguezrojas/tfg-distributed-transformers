"""Probar una imagen suelta con el checkpoint de un run, o explicar una muestra de su monitor:
``scripts/predict.py`` como proceso aparte.

La web no importa torch. Aquí se decide qué config y qué checkpoint usa el run (nunca una ruta que
llegue del cliente), se comprueba la imagen y se lanza la misma orden que en la terminal, siempre en
CPU para no competir con un entrenamiento, de una en una y con tiempo máximo. La imagen y la config
viven en una carpeta temporal 0700 que se borra al acabar."""
from __future__ import annotations

import csv
import io
import json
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
from typing import Callable

import yaml
from PIL import Image, UnidentifiedImageError

from src.data.cards import card_of
from src.i18n import tr
from src.run_manifest import for_this_machine, read_manifest
from src.runs.run_registry import RunInfo

ROOT = Path(__file__).resolve().parents[2]          # the code; the runs may live under another root
MAX_IMAGE_BYTES = 20_000_000
MAX_PIXELS = 50_000_000                             # checked before decoding (decompression bombs)
TIMEOUT_S = 180
#: Time for the map of ``--explain``; with a slower model it is coarser or there is none.
EXPLAIN_S = 90
_EXPLAIN_BATCH = 4                                  # keeps the memory low with large images
#: Formats of PIL that are accepted, with the extension ``predict.py`` expects of each.
FORMATS = {"PNG": ".png", "JPEG": ".jpg", "TIFF": ".tif", "BMP": ".bmp"}
CONTENT_TYPES = ("image/png", "image/jpeg", "image/tiff", "image/bmp")
MEDMNIST_SIZE = 28                                  # DEFAULT_SIZE of src/data/medmnist.py (imports torch)
NICENESS = 10                                       # it gives way to whatever else is running
DEFAULT_DATASET = "bigearthnet"                    # src/data/registry.py
#: Datasets whose images are not medical; any other carries the "not for diagnosis" notice.
NOT_MEDICAL = (DEFAULT_DATASET,)
_WEIGHTS = ("best.pt", "last.pt")                   # src/training/checkpoints.py, which imports torch
_EPOCH_WEIGHTS = "checkpoint_epoch_*.pt"            # the same, with checkpoint.keep: all
_MOSAIC = re.compile(r"(\d+)x(\d+)$")                # mosaics_l1_16x256: 16 tiles of 256 px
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
    checkpoint: Path                # the file that will be read
    dataset: str
    task: str
    expects: str                    # which image the model was trained on, in words


def _weights(folder: Path) -> Path | None:
    """The file ``predict.py`` would take of a run's folder: ``best.pt``, ``last.pt`` or, with
    ``checkpoint.keep: all``, the newest ``checkpoint_epoch_NNN.pt``."""
    for name in _WEIGHTS:
        if (folder / name).is_file():
            return folder / name
    epochs = [f for f in folder.glob(_EPOCH_WEIGHTS) if f.is_file()]
    return max(epochs, key=lambda f: (f.stat().st_mtime, f.name)) if epochs else None


def _find_checkpoint(run: RunInfo, root: Path, cfg: dict) -> Path | None:
    """In ``<checkpoint.dir>/<dataset>/<mode>/<model>/<stamp>``, the part after ``checkpoint.dir``
    being the one of the logs under ``logs/<env>/`` (TrainingSessionBuilder). The manifest cannot
    lead outside ``checkpoints/``: the path is checked as written, without following links (a
    folder of ``checkpoints/`` may well be a link to another disk)."""
    where = (run.manifest_path or run.log_path).parent
    try:
        env, *inside = where.relative_to(root / "logs").parts
    except ValueError:
        return None
    allowed = os.path.normpath(root / "checkpoints") + os.sep
    declared = (cfg.get("checkpoint") or {}).get("dir")
    bases = [os.path.expanduser(str(declared))] if declared else []
    bases.append(os.path.join("checkpoints", env))
    for base in bases:
        folder = os.path.normpath(os.path.join(root, base, *inside, run.timestamp))
        if folder.startswith(allowed) and (found := _weights(Path(folder))):
            return found
    return None


def expected_input(name: str, data: dict, in_channels: int) -> str:
    """Which image the model of the run was trained on: from the card of the dataset and the
    run's ``data.*``. Empty when there is nothing certain to say."""
    card = card_of(name)
    if card.default_mosaics:
        folder = Path(str(data.get("mosaics") or card.default_mosaics)).name
        side = data.get("image_size") or card.input_size
        tiles = _MOSAIC.search(folder)
        if tiles:
            return tr("A mosaic of {n} tissue tiles of {t} px ({f}), resized to {s} px.",
                      "Un mosaico de {n} teselas de tejido de {t} px ({f}), a {s} px.",
                      n=tiles[1], t=tiles[2], f=folder, s=side)
        return tr("A mosaic of tissue tiles ({f}), resized to {s} px.",
                  "Un mosaico de teselas de tejido ({f}), a {s} px.", f=folder, s=side)
    if name.startswith("medmnist_"):
        side = data.get("size") or MEDMNIST_SIZE
        colour = tr("grayscale", "en grises") if in_channels == 1 else tr("colour", "en color")
        return tr("A {s} x {s} px {c} image, as in the dataset; any other is resized to that size.",
                  "Una imagen de {s} x {s} px {c}, como las del dataset; cualquier otra se redimensiona a ese tamaño.",
                  s=side, c=colour)
    return ""


def setup_of(run: RunInfo, root: Path, datasets: dict[str, dict] | None, *, loose: bool = True) -> Setup:
    """``datasets`` is the registry as ``ProfileStore.catalog`` gives it (reading it here would
    import torch). ``loose``: for image files, which not every dataset can read; its own samples it
    always can. Raises :class:`Unavailable`."""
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
    entry = datasets[name]
    if loose and not entry["loose_images"]:
        raise Unavailable(tr("The samples of {d} are not a single image file: loose images cannot be classified.",
                             "Las muestras de {d} no son un único fichero de imagen: no se pueden clasificar imágenes sueltas.",
                             d=name))
    checkpoint = _find_checkpoint(run, root, cfg)
    if checkpoint is None:
        raise Unavailable(tr("There is no checkpoint of this run under checkpoints/ on this machine.",
                             "No hay ningún checkpoint de este run en checkpoints/ en esta máquina."))
    if manifest.get("model"):           # older runs kept the config's model there, not that of --model
        cfg = {**cfg, "model": {**cfg["model"], "name": manifest["model"]}}
    if not loose:                       # the script reads the dataset, whose folders are not in the manifest
        cfg = {**cfg, "data": for_this_machine(cfg["data"])}
    return Setup(cfg, checkpoint, name, entry["task"],
                 expected_input(name, cfg["data"], int(entry["in_channels"])))


def image_extension(data: bytes) -> str:
    """The extension of an accepted image, which is decoded whole (a cut file is refused here, not
    by the script); its size is checked before. Raises :class:`BadImage`."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=tuple(FORMATS)) as im:
                # MPO: the multi-picture JPEG of many phones; the first picture is the photo.
                kind, (width, height) = "JPEG" if im.format == "MPO" else im.format, im.size
                if width * height <= MAX_PIXELS:
                    im.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as err:
        raise BadImage(tr("The image has too many pixels.", "La imagen tiene demasiados píxeles.")) from err
    except UnidentifiedImageError as err:
        raise BadImage(tr("The file is not a PNG, JPEG, TIFF or BMP image.",
                          "El fichero no es una imagen PNG, JPEG, TIFF o BMP.")) from err
    except (OSError, ValueError, SyntaxError) as err:
        raise BadImage(tr("The image cannot be read whole: the file is damaged or cut short.",
                          "La imagen no se puede leer entera: el fichero está dañado o incompleto.")) from err
    if width * height > MAX_PIXELS:
        raise BadImage(tr("The image has too many pixels ({w} x {h}).",
                          "La imagen tiene demasiados píxeles ({w} x {h}).", w=width, h=height))
    return FORMATS[kind]


def command(config: Path, checkpoint: Path, source: list[str], out: Path, maps: Path | None = None) -> list[str]:
    """``source``: what to classify, as arguments of ``predict.py`` (a file or a monitored sample)."""
    nice = shutil.which("nice")
    low = [nice, "-n", str(NICENESS)] if nice else []
    return [*low, sys.executable, str(ROOT / "scripts" / "predict.py"), "--config", str(config),
            "--checkpoint", str(checkpoint), "--device", "cpu", "--out", str(out),
            *(["--explain", str(maps), "--explain-seconds", str(EXPLAIN_S), "--batch-size", str(_EXPLAIN_BATCH)]
              if maps else []), *source]


def read_answer(out: Path, stdout: str, task: str = "") -> dict:
    """The CSV of ``predict.py`` (one image) plus the threshold it prints for sigmoid tasks. A binary
    task has one output: its negative is an answer too, with the rest of the probability."""
    with open(out, newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    found = _THRESHOLD.search(stdout)
    grade = row.get("expected_grade")
    predicted = row["predicted"].split(";") if found else [row["predicted"]]
    predicted = [p for p in predicted if p != "-"]
    classes = [{"name": k[2:], "probability": float(v)} for k, v in row.items() if k.startswith("p_")]
    if task == "binary":
        negative = tr("not {c}", "no {c}", c=classes[0]["name"])
        classes.append({"name": negative, "probability": round(1 - classes[0]["probability"], 5)})
        predicted = predicted or [negative]
    return {
        "predicted": predicted,
        "expected_grade": float(grade) if grade else None,
        "threshold": float(found[1]) if found else None,
        "threshold_stored": "[aviso] el checkpoint no guarda el umbral" not in stdout,
        "classes": classes,
    }


def read_explanation(file: Path) -> dict:
    """The ``explain.json`` of ``predict.py`` (one image), as the web shows it. In a binary task the
    map of the negative is that of the class with the sign changed."""
    found, = json.loads(file.read_text(encoding="utf-8"))
    if found["grid"] is None:
        return {"reason": tr("The map would take more than {s} s on the CPU with this model. paravit explain can make it "
                             "on the GPU.", "Con este modelo el mapa tardaría más de {s} s en la CPU. paravit explain "
                             "puede hacerlo en la GPU.", s=EXPLAIN_S)}
    maps = [{"name": k, "drops": v} for k, v in found["drops"].items()]
    target = found["target"]
    if len(maps) == 1:
        negative = tr("not {c}", "no {c}", c=target)
        maps.append({"name": negative, "drops": [[-v for v in row] for row in maps[0]["drops"]]})
        target = negative if found["negative"] else target
    return {"reason": "", "grid": found["grid"], "target": target, "under": found["under"], "maps": maps,
            **found["check"]}


def classify(setup: Setup, data: bytes, explain: bool = False) -> dict:
    """Raises :class:`BadImage`, :class:`Busy`, :class:`Failed` or :class:`TimedOut`."""
    extension = image_extension(data)

    def source(folder: Path) -> list[str]:
        image = folder / f"image{extension}"
        image.write_bytes(data)
        return [str(image)]

    return _predict(setup, source, explain)


def explain_sample(setup: Setup, monitor: Path, pos: int) -> dict:
    """The answer and the map of a sample of the monitor (``monitor``: the ``inspect_*`` folder of
    the run), which the script reads again from the validation split. Raises as :func:`classify`."""
    return _predict(setup, lambda _: ["--monitor-set", str(monitor), "--sample", str(pos)], True)


def _predict(setup: Setup, source: Callable[[Path], list[str]], explain: bool) -> dict:
    """Run the script in a temporary folder, which ``source`` may write to."""
    if not _BUSY.acquire(blocking=False):
        raise Busy
    try:
        folder = Path(tempfile.mkdtemp(prefix="paravit-classify-"))          # 0700
        try:
            config, out = folder / "config.yaml", folder / "out.csv"
            maps = folder / "maps" if explain else None
            config.write_text(yaml.safe_dump(setup.config, sort_keys=False), encoding="utf-8")
            try:
                done = subprocess.run(command(config, setup.checkpoint, source(folder), out, maps), cwd=ROOT, timeout=TIMEOUT_S,
                                      capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            except subprocess.TimeoutExpired as err:
                raise TimedOut from err
            if done.returncode != 0 or not out.is_file():
                lines = [line.strip() for line in done.stderr.splitlines() if line.strip()]
                why = lines[-1] if lines else f"exit code {done.returncode}"
                raise Failed(why.replace(f"{folder}{os.sep}", "")[-500:])
            answer = read_answer(out, done.stdout, setup.task)
            if maps:
                answer["explanation"] = read_explanation(maps / "explain.json")
            return answer
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    finally:
        _BUSY.release()
