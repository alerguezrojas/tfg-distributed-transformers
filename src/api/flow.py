"""La red en movimiento (docs/diseno_red3d.md): fotos de una imagen dentro de la red durante el
entrenamiento (``flow_<SSSSSS>.npz``) y sus matrices completas (``tensors_<SSSSSS>.npz``).

Mismas reglas que ``src/api/xray.py``: solo lee con NumPy (``allow_pickle=False``), el paso y la
muestra se buscan en un diccionario y nunca forman parte de una ruta, y cada fichero se comprueba
contra el tope de ``size_limit``. Los valores viajan en base64 tal como se guardaron (float16, o
float32 las normas de ``write``): la web dibuja y enseña los números del modelo, sin redondeos por medio.
"""
from __future__ import annotations

import base64
import zipfile
import zlib
from pathlib import Path

import numpy as np

from src.api import cases, xray_schemas
from src.api.xray import _files, _open, _png, _version
from src.i18n import tr
from src.explore.dataset_view import inspect_dir_of
from src.runs.run_registry import RunInfo
from src.runs.size_limit import too_large_note

#: Percentile that is drawn at full brightness (the few values over it saturate).
TOP_PERCENTILE = 99.7

_KEYS = ("step", "epoch", "batch", "positions", "grid", "n_prefix", "has_cls", "heads", "dim",
         "params", "attn", "units", "write", "probs")
_NDIM = {"attn": 4, "units": 3, "write": 2, "probs": 2, "positions": 1, "grid": 1}
#: What NumPy raises on a truncated, foreign or malformed ``.npz``.
_DAMAGED = (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, IndexError,
            zipfile.BadZipFile, zlib.error)
_MEMO = cases._ImageCache(600)          # summaries of the snapshots (small), by file version


def has_flow(run: RunInfo) -> bool:
    directory = inspect_dir_of(run)
    return directory is not None and bool(_files(directory, "flow"))


def _bad(path: Path) -> cases.BadEpoch:
    return cases.BadEpoch(tr("{f} is not readable", "{f} no se puede leer", f=path.name))


def _gone(path: Path) -> cases.NotFound:
    return cases.NotFound(tr("{f} is no longer there", "{f} ya no está", f=path.name))


def _read(path: Path, keys: list[str] | tuple[str, ...]) -> dict[str, np.ndarray]:
    """The members ``keys`` of an ``.npz`` (only those are read from the disk)."""
    note = too_large_note(path)
    if note:
        raise cases.BadEpoch(note)
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in keys}
    except FileNotFoundError as exc:              # the training thinned it out while we were reading
        raise _gone(path) from exc
    except _DAMAGED as exc:
        raise _bad(path) from exc


def _follows_contract(z: dict[str, np.ndarray]) -> bool:
    if any(a.dtype.kind not in "biuf" or a.ndim != _NDIM.get(k, 0) for k, a in z.items()):
        return False
    s, b, units = z["units"].shape
    return bool(min(s, b, units) > 0 and len(z["grid"]) == 2 and z["attn"].shape[:2] == (s, b)
                and z["attn"].shape[2] == int(z["heads"]) and z["write"].shape == (b, units)
                and len(z["probs"]) == len(z["positions"]) == s
                and z["attn"].shape[3] == int(np.prod(z["grid"])) + int(z["n_prefix"]))


def _snapshot(path: Path) -> dict[str, np.ndarray]:
    z = _read(path, _KEYS)
    if not _follows_contract(z):
        raise cases.BadEpoch(tr("{f} does not follow the contract", "{f} no cumple el contrato",
                                f=path.name))
    return z


def _top(a: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    """The scale of each block, from its finite values (0 if it has none)."""
    a = np.moveaxis(a.astype(np.float32), axes, range(len(axes)))
    a = a.reshape(-1, a.shape[-1])
    return np.array([np.percentile(v, TOP_PERCENTILE) if len(v) else 0.0
                     for v in (col[np.isfinite(col)] for col in a.T)])


def _number(v: float, digits: int | None = None) -> float | None:
    """JSON has no NaN: a network that diverged answers null."""
    v = float(v)
    return None if not np.isfinite(v) else v if digits is None else round(v, digits)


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


def index(run: RunInfo) -> xray_schemas.FlowIndex:
    directory, monitor, *_ = _open(run)
    files = _files(directory, "flow") if directory is not None else {}
    if monitor is None or directory is None or not files:
        return xray_schemas.FlowIndex(available=False, reason=_no_flow(), model=run.model)
    seen, notes = {}, []
    for step, path in files.items():
        try:
            seen[step] = _summary(path)
        except cases.NotFound:
            continue
        except cases.BadEpoch as exc:                   # a damaged file does not hide the others
            notes.append(str(exc))
    if not seen:
        return xray_schemas.FlowIndex(available=False, reason=notes[0] if notes else _no_flow(), model=run.model)
    last = seen[max(seen)]
    z, (blocks, units) = last["z"], last["sizes"]
    seen = {k: v for k, v in seen.items() if v["sizes"] == last["sizes"]
            and np.array_equal(v["z"]["positions"], z["positions"])}
    samples = []
    for s, pos in enumerate(int(p) for p in z["positions"]):
        inside = 0 <= pos < len(monitor.targets)
        samples.append(xray_schemas.XraySampleInfo(
            index=s, pos=pos,
            label=[int(c) for c in np.flatnonzero(monitor.targets[pos])] if inside else [],
            thumbnail=_png(monitor.thumbs[pos]) if inside and monitor.thumbs is not None else None))

    def scale(key: str) -> list[float]:
        return [float(f"{v:.3e}") for v in np.max([v[key] for v in seen.values()], axis=0)]

    return xray_schemas.FlowIndex(
        available=True, model=run.model, classes=list(monitor.classes), task=monitor.task,
        shape=xray_schemas.FlowShape(
            grid=[int(v) for v in z["grid"]], n_prefix=int(z["n_prefix"]), has_cls=bool(z["has_cls"]),
            dim=int(z["dim"]), heads=int(z["heads"]), units=units, blocks=blocks,
            params=int(z["params"])),
        samples=samples,
        snapshots=[xray_schemas.FlowSnapshot(
            step=step, epoch=int(v["z"]["epoch"]), batch=int(v["z"]["batch"]),
            probs=[[_number(p, 4) for p in row] for row in v["z"]["probs"]])
            for step, v in sorted(seen.items())],
        tensor_steps=sorted(_files(directory, "tensors")),
        attn_scale=scale("attn"), units_scale=scale("units"), contrib_scale=scale("contrib"),
        notes=notes)


def _blob(a: np.ndarray) -> xray_schemas.FlowArray:
    dtype = "f4" if a.dtype.itemsize > 2 else "f2"
    a = np.ascontiguousarray(a, dtype=f"<{dtype}")
    return xray_schemas.FlowArray(shape=list(a.shape), dtype=dtype,
                             data=base64.b64encode(a.tobytes()).decode("ascii"))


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


def frame(run: RunInfo, step: int, s: int) -> xray_schemas.FlowFrame:
    z = _snapshot(_pick(run, "flow", step))
    _range(tr("sample", "muestra"), s, len(z["positions"]))
    return xray_schemas.FlowFrame(step=step, sample=s, attn=_blob(z["attn"][s]), units=_blob(z["units"][s]),
                             write=_blob(z["write"]))


def neuron(run: RunInfo, s: int, block: int, unit: int) -> xray_schemas.FlowNeuron:
    """The activation of one neuron for one image at every recorded step."""
    directory = inspect_dir_of(run)
    files = _files(directory, "flow") if directory is not None else {}
    if not files:
        raise cases.NotFound(_no_flow())
    steps, values = [], []
    for step, path in sorted(files.items()):
        try:
            units = _read(path, ("units",))["units"]
        except (cases.BadEpoch, cases.NotFound):
            continue
        if units.ndim != 3 or units.dtype.kind != "f":
            continue
        for name, value, size in ((tr("sample", "muestra"), s, units.shape[0]),
                                  (tr("block", "bloque"), block, units.shape[1]),
                                  (tr("neuron", "neurona"), unit, units.shape[2])):
            _range(name, value, size)
        steps.append(step)
        values.append(_number(units[s, block, unit]))
    return xray_schemas.FlowNeuron(sample=s, block=block, neuron=unit, steps=steps, values=values)


def tensors(run: RunInfo, step: int, block: int, tokens: bool = False) -> xray_schemas.FlowTensors:
    """The matrices of one block; with ``tokens``, only the ones that come in and go out."""
    path = _pick(run, "tensors", step)
    try:
        with np.load(path, allow_pickle=False) as z:
            names = z.files
    except FileNotFoundError as exc:
        raise _gone(path) from exc
    except _DAMAGED as exc:
        raise _bad(path) from exc
    prefix = f"b{block:02d}."
    mine = [n for n in names if n.startswith(prefix)]
    if not mine:
        _range(tr("block", "bloque"), block, sum(n.endswith(".ln1") for n in names))
        raise _bad(path)
    if tokens:
        mine = [n for n in mine if n == f"{prefix}x"]
    after = f"b{block + 1:02d}.x" if f"b{block + 1:02d}.x" in names else "out"
    z = _read(path, [*mine, after, "epoch"])
    arrays = {n.removeprefix(prefix): _blob(z[n]) for n in mine}
    arrays["out"] = _blob(z[after])
    if z["epoch"].ndim or any(z[n].dtype.kind != "f" for n in (*mine, after)):
        raise _bad(path)
    return xray_schemas.FlowTensors(step=step, epoch=int(z["epoch"]), block=block, arrays=arrays)
