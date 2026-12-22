"""La red en movimiento (docs/diseno_red3d.md): fotos de una imagen dentro de la red durante el
entrenamiento (``flow_<SSSSSS>.npz``) y sus matrices completas (``tensors_<SSSSSS>.npz``).

Mismas reglas que ``src/api/xray.py``: solo lee con NumPy (``allow_pickle=False``), el paso y la
muestra se buscan en un diccionario y nunca forman parte de una ruta, y cada fichero se comprueba
contra el tope de ``size_limit``. Los valores viajan como float16 en base64, tal como se guardaron:
la web dibuja y enseña los números del modelo, sin redondeos por medio.
"""
from __future__ import annotations

import base64
import zipfile
from pathlib import Path

import numpy as np

from src.api import cases, schemas
from src.api.xray import _files, _open, _png, _version
from src.i18n import tr
from src.web.dataset_view import inspect_dir_of
from src.web.run_registry import RunInfo
from src.web.size_limit import too_large_note

#: Percentile that is drawn at full brightness (the few values over it saturate).
TOP_PERCENTILE = 99.7

_KEYS = ("step", "epoch", "batch", "positions", "grid", "n_prefix", "has_cls", "heads", "dim",
         "params", "attn", "units", "write", "probs")
_MEMO = cases._ImageCache(600)          # summaries of the snapshots (small), by file version


def has_flow(run: RunInfo) -> bool:
    directory = inspect_dir_of(run)
    return directory is not None and bool(_files(directory, "flow"))


def _bad(path: Path) -> cases.BadEpoch:
    return cases.BadEpoch(tr("{f} is not readable", "{f} no se puede leer", f=path.name))


def _read(path: Path, keys: list[str] | tuple[str, ...]) -> dict[str, np.ndarray]:
    """The members ``keys`` of an ``.npz`` (only those are read from the disk)."""
    note = too_large_note(path)
    if note:
        raise cases.BadEpoch(note)
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in keys}
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise _bad(path) from exc


def _snapshot(path: Path) -> dict[str, np.ndarray]:
    z = _read(path, _KEYS)
    s, b = z["units"].shape[:2]
    if (z["attn"].ndim != 4 or z["attn"].shape[:2] != (s, b) or z["write"].shape != z["units"].shape[1:]
            or z["probs"].shape[0] != s or len(z["positions"]) != s
            or z["attn"].shape[3] != int(np.prod(z["grid"])) + int(z["n_prefix"])):
        raise cases.BadEpoch(tr("{f} does not follow the contract", "{f} no cumple el contrato",
                                f=path.name))
    return z


def _top(a: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    return np.percentile(a.astype(np.float32), TOP_PERCENTILE, axis=axes)


def _summary(path: Path) -> dict:
    """What the index needs from a snapshot, computed once per file."""
    def make() -> dict:
        z = _snapshot(path)
        p = int(z["n_prefix"])
        units = z["units"].astype(np.float32)
        return {"z": {k: z[k] for k in _KEYS if k not in ("attn", "units", "write")},
                "sizes": (z["units"].shape[1], z["units"].shape[2]),
                "attn": _top(z["attn"].mean(axis=2)[..., p:], (0, 2)),
                "units": _top(np.maximum(units, 0), (0, 2)),
                "contrib": _top(np.abs(units) * z["write"].astype(np.float32), (0, 2))}
    return _MEMO.get((str(path), _version(path)), make)


def _no_flow() -> str:
    return tr("This run did not record the network in motion. Train a ViT with `--xray` to get it.",
              "Este run no grabó la red en movimiento. Se obtiene entrenando un ViT con `--xray`.")


def index(run: RunInfo) -> schemas.FlowIndex:
    directory, monitor, *_ = _open(run)
    files = _files(directory, "flow") if directory is not None else {}
    if monitor is None or directory is None or not files:
        return schemas.FlowIndex(available=False, reason=_no_flow(), model=run.model)
    seen, notes = {}, []
    for step, path in files.items():
        try:
            seen[step] = _summary(path)
        except cases.BadEpoch as exc:                   # a damaged file does not hide the others
            notes.append(str(exc))
    if not seen:
        return schemas.FlowIndex(available=False, reason=notes[0], model=run.model)
    last = seen[max(seen)]
    z, (blocks, units) = last["z"], last["sizes"]
    seen = {k: v for k, v in seen.items() if v["sizes"] == last["sizes"]
            and np.array_equal(v["z"]["positions"], z["positions"])}
    samples = []
    for s, pos in enumerate(int(p) for p in z["positions"]):
        inside = 0 <= pos < len(monitor.targets)
        samples.append(schemas.XraySampleInfo(
            index=s, pos=pos,
            label=[int(c) for c in np.flatnonzero(monitor.targets[pos])] if inside else [],
            thumbnail=_png(monitor.thumbs[pos]) if inside and monitor.thumbs is not None else None))

    def scale(key: str) -> list[float]:
        return [float(f"{v:.3e}") for v in np.max([v[key] for v in seen.values()], axis=0)]

    return schemas.FlowIndex(
        available=True, model=run.model, classes=list(monitor.classes), task=monitor.task,
        shape=schemas.FlowShape(
            grid=[int(v) for v in z["grid"]], n_prefix=int(z["n_prefix"]), has_cls=bool(z["has_cls"]),
            dim=int(z["dim"]), heads=int(z["heads"]), units=units, blocks=blocks,
            params=int(z["params"])),
        samples=samples,
        snapshots=[schemas.FlowSnapshot(
            step=step, epoch=int(v["z"]["epoch"]), batch=int(v["z"]["batch"]),
            probs=[[round(float(p), 4) for p in row] for row in v["z"]["probs"]])
            for step, v in sorted(seen.items())],
        tensor_steps=sorted(_files(directory, "tensors")),
        attn_scale=scale("attn"), units_scale=scale("units"), contrib_scale=scale("contrib"),
        notes=notes)


def _blob(a: np.ndarray) -> schemas.FlowArray:
    a = np.ascontiguousarray(a, dtype="<f2")
    return schemas.FlowArray(shape=list(a.shape), data=base64.b64encode(a.tobytes()).decode("ascii"))


def _pick(run: RunInfo, prefix: str, step: int) -> Path:
    directory = inspect_dir_of(run)
    files = _files(directory, prefix) if directory is not None else {}
    if step not in files:
        raise cases.NotFound(tr("Step {s} was not recorded", "El paso {s} no se grabó", s=step))
    return files[step]


def _range(name: str, value: int, size: int) -> None:
    if not 0 <= value < size:
        raise cases.NotFound(tr("The {w} {v} is out of range (0-{n})",
                                "El valor {v} de {w} está fuera de rango (0-{n})",
                                w=name, v=value, n=size - 1))


def frame(run: RunInfo, step: int, s: int) -> schemas.FlowFrame:
    z = _snapshot(_pick(run, "flow", step))
    _range(tr("sample", "muestra"), s, len(z["positions"]))
    return schemas.FlowFrame(step=step, sample=s, attn=_blob(z["attn"][s]), units=_blob(z["units"][s]),
                             write=_blob(z["write"]))


def tensors(run: RunInfo, step: int, block: int) -> schemas.FlowTensors:
    path = _pick(run, "tensors", step)
    try:
        with np.load(path, allow_pickle=False) as z:
            names = z.files
    except (OSError, EOFError, ValueError, zipfile.BadZipFile) as exc:
        raise _bad(path) from exc
    prefix = f"b{block:02d}."
    mine = [n for n in names if n.startswith(prefix)]
    if not mine:
        _range(tr("block", "bloque"), block, sum(n.endswith(".ln1") for n in names))
        raise _bad(path)
    after = f"b{block + 1:02d}.x" if f"b{block + 1:02d}.x" in names else "out"
    z = _read(path, [*mine, after, "epoch"])
    arrays = {n.removeprefix(prefix): _blob(z[n]) for n in mine}
    arrays["out"] = _blob(z[after])
    return schemas.FlowTensors(step=step, epoch=int(z["epoch"]), block=block, arrays=arrays)
