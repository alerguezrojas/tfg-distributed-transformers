"""Radiografía de un run (docs/diseno_radiografia.md, secciones 4 y 5): una muestra bloque a bloque
(``xray_<EEE>.npz``) y un paso módulo a módulo (``step_<EEE>.npz``).

Solo lee los ``.npz`` de ``inspect_<sello>/`` con NumPy (``allow_pickle=False``): el id del run, la
época y la muestra nunca forman parte de una ruta (los ficheros salen de un diccionario época ->
ruta) y cada fichero se comprueba contra el tope de ``size_limit``. La miniatura, la clase real y la
predicha de cada muestra salen de ``monitor_set.npz`` y ``epoch_<EEE>.npz`` por ``positions``. Sin
torch. Los resultados se guardan por versión del fichero (mtime y tamaño).
"""
from __future__ import annotations

import base64
import io
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.analysis._common import predict
from src.api import cases, xray_schemas
from src.api.service import _num
from src.i18n import tr
from src.explore.dataset_view import inspect_dir_of
from src.runs.run_registry import RunInfo
from src.runs.size_limit import too_large_note

SIG_MAPS = 3            # significant digits of the map values (a float16 has about three)
SIG_STATS = 4           # ... of the statistics and times of the step

_MEMO = cases._ImageCache(16)      # decoded files and results, keyed by the version of the files

_SAMPLE_KEYS = ("positions", "blocks", "grid", "token_norm", "token_change")
_ATTN_KEYS = ("attn_cls", "attn_prefix", "rollout", "query_index", "attn_rows", "heads")
_STEP_KEYS = ("modules", "kinds", "block", "act", "act_hist", "units_off", "grad_rms", "w_rms",
              "wgrad_rms", "fwd_ms", "block_fwd_ms", "block_bwd_ms", "step_ms", "timer", "epoch",
              "batch")


def _files(directory: Path, prefix: str) -> dict[int, Path]:
    """The ``<prefix>_NNN.npz`` of ``directory``: epoch -> path (a request value is only looked up
    here, never formatted into a file name)."""
    pattern = re.compile(rf"^{prefix}_(\d+)\.npz$")
    if not directory.is_dir():
        return {}
    return {int(m.group(1)): f for f in sorted(directory.iterdir()) if (m := pattern.match(f.name))}


def has_xray(run: RunInfo) -> bool:
    """The run has at least one radiograph file (the web shows the X-ray mode only then)."""
    directory = inspect_dir_of(run)
    return directory is not None and bool(_files(directory, "xray") or _files(directory, "step"))


def _version(*paths: Path) -> tuple:
    out = []
    for p in paths:
        try:
            st = p.stat()
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def _sig(values, digits: int) -> list:
    """``values`` (any shape) as nested lists rounded to ``digits`` significant digits, so that the
    JSON does not carry the noise digits of a float16 widened to float64. NaN and infinities
    become 0."""
    a = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    flat = [float(f"{v:.{digits - 1}e}") for v in a.ravel()]
    return np.array(flat, dtype=np.float64).reshape(a.shape).tolist()


def _sig_null(values, digits: int) -> list:
    """Like ``_sig`` but NaN stays ``None`` (JSON null): a map that is not comparable is not zero."""
    a = np.asarray(values, dtype=np.float64)
    flat = [None if not np.isfinite(v) else float(f"{v:.{digits - 1}e}") for v in a.ravel()]
    return np.array(flat, dtype=object).reshape(a.shape).tolist()


def _stat(v) -> float | None:
    x = _num(v)
    return None if x is None else float(f"{x:.{SIG_STATS - 1}e}")


def _load(path: Path, required: tuple[str, ...]) -> dict[str, np.ndarray]:
    """All the arrays of an ``.npz`` (cached), or ``BadEpoch`` when it cannot be read."""
    note = too_large_note(path)
    if note:
        raise cases.BadEpoch(note)
    key = ("file", str(path), _version(path))

    def make() -> dict[str, np.ndarray]:
        try:
            with np.load(path, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
        except (OSError, EOFError, ValueError, zipfile.BadZipFile) as exc:
            raise cases.BadEpoch(tr("{f} is not readable", "{f} no se puede leer", f=path.name)) from exc
        missing = [k for k in required if k not in data]
        if missing:
            raise cases.BadEpoch(tr("{f} lacks the keys {k}", "A {f} le faltan las claves {k}",
                                    f=path.name, k=", ".join(missing)))
        return data

    return _MEMO.get(key, make)


def _png(thumb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(thumb).astype(np.uint8)).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _no_xray() -> str:
    return tr("This run has no radiograph. Train it with `--xray` (it needs the prediction monitor).",
              "Este run no tiene radiografía. Se obtiene entrenando con `--xray` (necesita el monitor "
              "de predicciones).")


def _open(run: RunInfo):
    """``(directory, monitor, xray files, step files)``; ``reason`` as the 5th item when empty."""
    directory = inspect_dir_of(run)
    if directory is None:
        return None, None, {}, {}, cases._no_inspection()
    monitor = cases._monitor(directory)
    if monitor is None:
        return directory, None, {}, {}, tr("monitor_set.npz is missing or too large.",
                                           "Falta monitor_set.npz o es demasiado grande.")
    xs, ss = _files(directory, "xray"), _files(directory, "step")
    return directory, monitor, xs, ss, (None if xs or ss else _no_xray())


def _pick(files: dict[int, Path], epoch: int, what: str) -> Path:
    path = files.get(epoch)
    if path is None:
        have = sorted(files)
        raise cases.NotFound(
            tr("Epoch {e} has no {w} radiograph (epochs with one: {a})",
               "La época {e} no tiene radiografía de {w} (épocas con una: {a})",
               e=epoch, w=what, a=", ".join(map(str, have)) or "-"))
    return path


# ── Index ──────────────────────────────────────────────────────────────────────────────────

def index(run: RunInfo) -> xray_schemas.XrayIndex:
    directory, monitor, xs, ss, reason = _open(run)
    if reason or monitor is None or directory is None:
        return xray_schemas.XrayIndex(available=False, reason=reason)
    out = xray_schemas.XrayIndex(available=True, classes=list(monitor.classes), task=monitor.task,
                            sample_epochs=sorted(xs), step_epochs=sorted(ss))
    # A half-written or oversized file must not take the index down: that epoch is left out, with a note.
    for e in sorted(xs, reverse=True):
        try:
            key = ("index", str(directory), _version(xs[e], directory / "monitor_set.npz"))
            out = out.model_copy(update=_MEMO.get(
                key, lambda: _sample_header(_checked_sample(_load(xs[e], _SAMPLE_KEYS), xs[e].name), monitor)))
            break
        except cases.BadEpoch as exc:
            out.sample_epochs = [x for x in out.sample_epochs if x != e]
            out.notes.append(tr("Sample radiograph of epoch {e} skipped: {m}",
                                "Radiografía de la imagen de la época {e} omitida: {m}", e=e, m=str(exc)))
    for e in sorted(ss, reverse=True):
        try:
            out.timer = str(_load(ss[e], _STEP_KEYS)["timer"])
            break
        except cases.BadEpoch as exc:
            out.step_epochs = [x for x in out.step_epochs if x != e]
            out.notes.append(tr("Step radiograph of epoch {e} skipped: {m}",
                                "Radiografía del paso de la época {e} omitida: {m}", e=e, m=str(exc)))
    return out


def _checked_sample(z: dict[str, np.ndarray], name: str) -> dict[str, np.ndarray]:
    """``z`` if its arrays agree with each other (samples, blocks, grid), else ``BadEpoch``."""
    try:
        s, b, h, w = z["token_norm"].shape
        ok = (len(z["positions"]) == s and len(z["blocks"]) == b and list(z["grid"]) == [h, w]
              and z["token_change"].shape == (s, b, h, w))
        if ok and "attn_cls" in z:
            ok = z["attn_cls"].shape[:2] == (s, b) and z["attn_cls"].shape[3:] == (h, w)
        if ok and "attn_rows" in z:
            ok = z["attn_rows"].ndim == 6 and z["attn_rows"].shape[1] == b and "query_index" in z \
                and z["attn_rows"].shape[3] == len(z["query_index"])
    except (ValueError, TypeError, KeyError):
        ok = False
    if not ok:
        raise cases.BadEpoch(tr("{f} does not follow the contract", "{f} no cumple el contrato", f=name))
    return z


def _sample_header(z: dict[str, np.ndarray], monitor) -> dict:
    positions = [int(p) for p in z["positions"]]
    samples = []
    for s, pos in enumerate(positions):
        if not 0 <= pos < len(monitor.targets):
            continue
        thumb = None if monitor.thumbs is None else _png(monitor.thumbs[pos])
        samples.append(xray_schemas.XraySampleInfo(
            index=s, pos=pos, label=[int(c) for c in np.flatnonzero(monitor.targets[pos])],
            thumbnail=thumb))
    attn = "attn_cls" in z and "attn_rows" in z
    return {
        "samples": samples, "blocks": [str(b) for b in z["blocks"]],
        "grid": [int(v) for v in z["grid"]],
        "heads": int(z["heads"]) if "heads" in z else None,
        "has_attention": "attn_cls" in z,
        "attn_query": str(z["attn_query"]) if "attn_query" in z else None,
        "attention_rows": int(z["attn_rows"].shape[0]) if attn else 0,
        "query_index": [int(v) for v in z["query_index"]] if "query_index" in z else [],
        "key_grid": [int(z["attn_rows"].shape[-2]), int(z["attn_rows"].shape[-1])] if attn else [],
    }


# ── One sample ─────────────────────────────────────────────────────────────────────────────

def _predictions(directory: Path, monitor, epoch: int, pos: int) -> tuple[list[int], list[float]]:
    """Predicted classes and probabilities of the sample at ``epoch`` (empty if that epoch has no
    ``epoch_<EEE>.npz``: the radiograph does not depend on it)."""
    files = cases._epoch_files(directory)
    if epoch not in files:
        return [], []
    try:
        data = cases._epoch(directory, files, epoch)
    except cases.BadEpoch:
        return [], []
    if not 0 <= pos < len(data.probs):
        return [], []
    probs = np.asarray(data.probs[pos], dtype=np.float32)
    thr = data.threshold if data.threshold is not None else 0.5
    hard = predict(probs[None, :], monitor.task, thr)[0]
    return [int(c) for c in np.flatnonzero(hard)], _sig(probs, SIG_MAPS)


def sample(run: RunInfo, epoch: int, s: int) -> xray_schemas.XraySample:
    directory, monitor, xs, _, reason = _open(run)
    if reason or monitor is None or directory is None:
        raise cases.NotFound(reason or "")
    path = _pick(xs, epoch, tr("sample", "muestra"))
    z = _checked_sample(_load(path, _SAMPLE_KEYS), path.name)
    n = len(z["positions"])
    if not 0 <= s < n:
        raise cases.NotFound(tr("Sample {s} is not in the radiograph (0-{n})",
                                "La muestra {s} no está en la radiografía (0-{n})", s=s, n=n - 1))
    key = ("sample", str(path), s, _version(path, directory / "monitor_set.npz"))
    pos = int(z["positions"][s])
    body = _MEMO.get(key, lambda: _sample_body(z, s))
    pred, probs = _predictions(directory, monitor, epoch, pos)
    label = [int(c) for c in np.flatnonzero(monitor.targets[pos])] if 0 <= pos < len(monitor.targets) else []
    return xray_schemas.XraySample(epoch=epoch, sample=s, pos=pos, classes=list(monitor.classes),
                              label=label, pred=pred, probs=probs, **body)


def _sample_body(z: dict[str, np.ndarray], s: int) -> dict:
    body = {"blocks": [str(b) for b in z["blocks"]], "grid": [int(v) for v in z["grid"]],
            "token_norm": _sig(z["token_norm"][s], SIG_MAPS),
            "token_change": _sig_null(z["token_change"][s], SIG_MAPS)}
    if "attn_cls" in z:
        body["attn_cls"] = _sig(z["attn_cls"][s], SIG_MAPS)
        body["attn_query"] = str(z["attn_query"]) if "attn_query" in z else None
        if "attn_prefix" in z:
            body["attn_prefix"] = _sig(z["attn_prefix"][s], SIG_MAPS)
        if "rollout" in z:
            body["rollout"] = _sig(z["rollout"][s], SIG_MAPS)
    return body


# ── Where one query looks ──────────────────────────────────────────────────────────────────

def attention(run: RunInfo, epoch: int, s: int, block: int, head: int) -> xray_schemas.XrayAttention:
    directory, _, xs, _, reason = _open(run)
    if reason or directory is None:
        raise cases.NotFound(reason or "")
    path = _pick(xs, epoch, tr("sample", "muestra"))
    z = _checked_sample(_load(path, _SAMPLE_KEYS), path.name)
    if "attn_rows" not in z or "query_index" not in z:
        raise cases.NotFound(tr("This radiograph stores no attention rows (the model has no standard "
                                "attention or `attention_rows` is 0)",
                                "Esta radiografía no guarda filas de atención (el modelo no tiene "
                                "atención estándar o `attention_rows` es 0)"))
    rows = z["attn_rows"]
    r, b, h = rows.shape[:3]
    for name, value, size in ((tr("sample", "muestra"), s, r), (tr("block", "bloque"), block, b),
                              (tr("head", "cabeza"), head, h)):
        if not 0 <= value < size:
            raise cases.NotFound(tr("The {w} {v} is out of range (0-{n})",
                                    "El valor {v} de {w} está fuera de rango (0-{n})",
                                    w=name, v=value, n=size - 1))
    maps = _sig(rows[s, block, head], SIG_MAPS)
    return xray_schemas.XrayAttention(
        epoch=epoch, sample=s, block=block, head=head, grid=[int(v) for v in z["grid"]],
        keys=[int(rows.shape[-2]), int(rows.shape[-1])],
        query_index=[int(v) for v in z["query_index"]], maps=maps)


# ── One step ───────────────────────────────────────────────────────────────────────────────

def step(run: RunInfo, epoch: int) -> xray_schemas.XrayStep:
    directory, _, xs, ss, reason = _open(run)
    if reason or directory is None:
        raise cases.NotFound(reason or "")
    path = _pick(ss, epoch, tr("step", "paso"))
    z = _load(path, _STEP_KEYS)
    # The step file carries the block names (contract 4.2); older ones borrow them from the sample.
    if "blocks" in z:
        names = [str(b) for b in z["blocks"]]
    else:
        names = [str(b) for b in _load(xs[max(xs)], _SAMPLE_KEYS)["blocks"]] if xs else []
    key = ("step", str(path), tuple(names), _version(path))
    return _MEMO.get(key, lambda: _step_body(z, epoch, names))


def _step_body(z: dict[str, np.ndarray], epoch: int, names: list[str]) -> xray_schemas.XrayStep:
    try:
        return _step_checked(z, epoch, names)
    except (ValueError, TypeError, IndexError, KeyError) as exc:
        raise cases.BadEpoch(tr("The step radiograph does not follow the contract",
                                "La radiografía del paso no cumple el contrato")) from exc


def _step_checked(z: dict[str, np.ndarray], epoch: int, names: list[str]) -> xray_schemas.XrayStep:
    n = len(z["modules"])
    nb = len(z["block_fwd_ms"])
    per_module = ("kinds", "block", "act", "act_hist", "units_off", "grad_rms", "w_rms", "wgrad_rms", "fwd_ms")
    if any(z[k].shape[:1] != (n,) for k in per_module) or z["act"].shape != (n, 6) \
            or z["act_hist"].ndim != 2 or len(z["block_bwd_ms"]) != nb \
            or z["step_ms"].shape != () or z["batch"].shape != () \
            or (n and int(z["block"].max()) >= nb) or (n and int(z["block"].min()) < -1):
        raise ValueError("shapes")
    modules = []
    for i in range(n):
        a = z["act"][i]
        modules.append(xray_schemas.XrayModule(
            name=str(z["modules"][i]), kind=str(z["kinds"][i]), block=int(z["block"][i]),
            act=xray_schemas.XrayStat(mean=_stat(a[0]), std=_stat(a[1]), rms=_stat(a[2]), min=_stat(a[3]),
                                 max=_stat(a[4]), zero_frac=_stat(a[5])),
            hist=[int(v) for v in z["act_hist"][i]], units_off=_stat(z["units_off"][i]),
            grad_rms=_stat(z["grad_rms"][i]), w_rms=_stat(z["w_rms"][i]),
            wgrad_rms=_stat(z["wgrad_rms"][i]), fwd_ms=_stat(z["fwd_ms"][i])))
    blocks = [xray_schemas.XrayBlockTime(
        name=names[i] if i < len(names) else f"{i + 1}",
        fwd_ms=_stat(z["block_fwd_ms"][i]), bwd_ms=_stat(z["block_bwd_ms"][i]),
        leaf_fwd_ms=_stat(np.nansum(z["fwd_ms"][z["block"] == i])))
        for i in range(nb)]
    step_ms = float(z["step_ms"])
    # The forward of a block is measured around the whole block (its leaf modules add up to less: the
    # attention matmuls and the residual sums run between them), so a block counts once, by its own
    # time, and only the leaf modules outside the blocks add their forward.
    measured = float(np.nansum(z["block_fwd_ms"]) + np.nansum(z["fwd_ms"][z["block"] < 0])
                     + np.nansum(z["block_bwd_ms"]))
    overhead = float(z["overhead_ms"]) if "overhead_ms" in z and z["overhead_ms"].shape == () else None
    return xray_schemas.XrayStep(
        epoch=epoch, batch=int(z["batch"]), timer=str(z["timer"]), step_ms=_stat(step_ms),
        measured_ms=_stat(measured), overhead_ms=_stat(overhead),
        outside_ms=_stat(step_ms - measured - (overhead or 0.0)),
        bins=int(z["act_hist"].shape[1]), blocks=blocks, modules=modules)
