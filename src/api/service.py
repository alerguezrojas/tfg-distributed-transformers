"""Datos de la API: reutiliza la lógica de ``src/runs`` y ``src/views`` y la deja en el formato
de ``*_schemas.py``. Solo lee ``logs/``.

Un run se identifica por su sello de tiempo (``DDMMYYYY_HHMMSS``): es la clave con la que
``discover_runs`` ya los indexa y es seguro en una URL. El id nunca se usa para construir rutas:
se busca en el registro de runs ya descubierto (sin coincidencia, no existe).
"""
from __future__ import annotations

import json
import math
import re
import statistics
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.inspection_cost import RunMeasure
from src.api import run_schemas
from src.api.index_store import (
    IndexStore, dump_measure, dump_summary, load_measure, load_summary,
)
from src.data.cards import card_of
from src.log_storage import stored
from src.run_manifest import read_manifest
from src.run_notes import NotesFile
from src.views.architecture_view import as_layer_events, drawable_nodes, short
from src.views.compare_tables import METRIC_LABELS
from src.runs.eval_parser import parse_eval_csv
from src.runs.events_reader import FINAL_STATES, RunState
from src.runs.inspector_data import layer_matrix
from src.runs.log_parser import load_epoch_frame
from src.runs.run_details import command_of, run_settings
from src.runs.run_meta import (
    F1, MetricInfo, has_values, load_run_meta, long_name_text, metric_info, resolve_metric,
)
from src.runs.run_registry import RunInfo, discover_runs, timestamp_sort_key
from src.runs.run_select import gpu_count
from src.runs.size_limit import max_bytes
from src.runs.run_summary import RunSummary, fold_events, held_out_metric, snapshot, summarize
from src.i18n import LANGS, get_lang, tr, use_lang

_RUN_ID = re.compile(r"\d{8}_\d{6}(?:-[0-9a-f]{4})?")
_RECENT_S = 24 * 3600        # a run written to in the last day can still change state
_BUCKET_S = 30               # resolution of the "no writes for a while" check
_MAX_CACHED = 512
_MAX_STATES = 16             # events of a run in memory: several MB each, only of the runs being looked at
_MAX_COLUMNS = 300           # time resolution of a heatmap: longer series are thinned

# Labels of the run states (their colours are the frontend's).
_STATE_LABELS = {
    "running": ("Running", "En curso"), "completed": ("Finished", "Terminado"),
    "early_stopped": ("Early stopped", "Parada temprana"), "failed": ("Failed", "Fallido"),
    "interrupted": ("Interrupted", "Interrumpido"), "stalled": ("Stalled", "Sin actividad"),
    "waiting": ("Waiting", "En espera"), "unknown": ("Unknown", "Desconocido"),
}


def state_label(state: str) -> str:
    """The run state as the table says it, in the language of the request."""
    return tr(*_STATE_LABELS.get(state, _STATE_LABELS["unknown"]))


def duplicate_note() -> str:
    return tr("Another run in a different folder has the same timestamp; this one's id carries "
              "a tag from its folder.",
              "Otro run de una carpeta distinta tiene el mismo sello de tiempo; el id de este "
              "lleva una etiqueta de su carpeta.")


@dataclass(frozen=True)
class LayerMetric:
    key: str
    en_label: str
    source: str          # event type the values come from
    log: bool
    unit_range: bool
    en_how: str
    es_label: str = ""
    es_how: str = ""

    @property
    def label(self) -> str:
        return tr(self.en_label, self.es_label or self.en_label)

    @property
    def how_to_read(self) -> str:
        return tr(self.en_how, self.es_how or self.en_how)


LAYER_METRICS: tuple[LayerMetric, ...] = (
    LayerMetric("grad_norm", "Weight-gradient norm", "layers", True, False,
                "How hard each layer is being pushed. Very small values in the first layers "
                "mean the gradient vanishes on its way back; a bright band means it dominates.",
                "Norma del gradiente",
                "Con qué fuerza se empuja cada capa. Valores muy pequeños en las primeras capas "
                "indican que el gradiente se desvanece al propagarse hacia atrás; una banda "
                "clara indica que domina."),
    LayerMetric("weight_norm", "Weight norm", "layers", True, False,
                "Size of each layer's weights. It should drift slowly; a layer that grows or "
                "shrinks quickly is being rewritten by training.",
                "Norma de los pesos",
                "Tamaño de los pesos de cada capa. Debería variar despacio; una capa que crece o "
                "se encoge deprisa está siendo reescrita por el entrenamiento."),
    LayerMetric("update_ratio", "Update ratio", "layers", True, False,
                "Size of one step relative to the weights. Around 1e-3 is healthy: much lower "
                "and the layer barely learns, much higher and it is unstable.",
                "Ratio de actualización",
                "Tamaño de un paso respecto a los pesos. Alrededor de 1e-3 es sano: mucho menos "
                "y la capa apenas aprende, mucho más y es inestable."),
    LayerMetric("act_rms", "Activation RMS", "activations", True, False,
                "Typical size of each layer's output. It should stay in one range with depth; "
                "an explosion or a collapse to zero points to a scaling problem.",
                "RMS de las activaciones",
                "Tamaño típico de la salida de cada capa. Debería mantenerse en un mismo rango a "
                "lo largo de la profundidad; una explosión o un colapso a cero apunta a un "
                "problema de escala."),
    LayerMetric("grad_rms", "Activation-gradient RMS", "activations", True, False,
                "Size of the gradient reaching each layer's output. A drop of several decades "
                "from the last blocks to the first means vanishing gradients.",
                "RMS del gradiente",
                "Tamaño del gradiente que llega a la salida de cada capa. Una caída de varias "
                "décadas desde los últimos bloques hasta los primeros indica gradientes que se "
                "desvanecen."),
    LayerMetric("rel_update", "Residual update", "activations", True, False,
                "How much each block changes its input (||out - in|| / ||in||). Near zero means "
                "the block is almost an identity.",
                "Actualización residual",
                "Cuánto cambia cada bloque su entrada (||sal - ent|| / ||ent||). Cerca de cero, "
                "el bloque es casi una identidad."),
    LayerMetric("eff_rank_frac", "Effective rank fraction", "activations", False, True,
                "How many directions the block's tokens use, from 0 to 1. Values near 0 mean "
                "the tokens collapse onto almost one direction.",
                "Rango efectivo",
                "Cuántas direcciones usan los tokens del bloque, de 0 a 1. Valores cercanos a 0 "
                "indican que los tokens colapsan casi en una sola dirección."),
    LayerMetric("entropy", "Attention entropy", "activations", False, True,
                "How spread each block's attention is, averaged over heads (0 to 1). Near 0 the "
                "heads look at one token; near 1 the attention is still uniform.",
                "Entropía de la atención",
                "Cuán repartida está la atención de cada bloque, promediada sobre las cabezas "
                "(de 0 a 1). Cerca de 0, las cabezas miran a un solo token; cerca de 1, la "
                "atención sigue siendo uniforme."),
)


def _long_name(name: str, run: RunInfo) -> str:
    """Axis title of the metric the summary used: the run's own metric, or the F1 it fell back to
    when its epoch table lacks that metric's column (older runs)."""
    main = run.main_metric
    return long_name_text(main if name == main.name else F1)


def valid_run_id(run_id: str) -> bool:
    return _RUN_ID.fullmatch(run_id) is not None


def _version(path: Path | None) -> tuple[float, int]:
    """(mtime, size) of a file, to tell whether it changed since a result was cached."""
    try:
        st = stored(path).stat() if path is not None else None
    except OSError:
        st = None
    return (st.st_mtime, st.st_size) if st is not None else (0.0, 0)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def live_progress(state: RunState | None, running: bool) -> run_schemas.LiveProgress | None:
    """Epoch and batch in progress, for a run that is still training."""
    if not running or state is None:
        return None
    last: dict[str, Any] = state.batches[-1] if state.batches else {}
    same_epoch = last.get("epoch") == state.current_epoch
    return run_schemas.LiveProgress(
        epoch=state.current_epoch, epochs=state.planned_epochs,
        batch=_count(last.get("batch")) if same_epoch else None,
        n_batches=_count(last.get("n_batches")) if same_epoch else None)


def _started_at(run: RunInfo) -> str:
    key = run.sort_key                       # YYYYMMDD_HHMMSS
    try:
        return datetime.strptime(key, "%Y%m%d_%H%M%S").isoformat()
    except ValueError:
        return key


def _devices(run: RunInfo, run_start: Mapping | None) -> list[str]:
    """GPU names of the run (``env.devices``): the manifest's, else the ``run_start`` event's;
    empty when neither recorded them."""
    manifest = read_manifest(getattr(run, "manifest_path", None)) or {}
    for source in (manifest, run_start or {}):
        env = source.get("env")
        names = env.get("devices") if isinstance(env, Mapping) else None
        if isinstance(names, list) and names:
            return [str(n) for n in names]
    return []


def _code_version(run: RunInfo, run_start: Mapping | None) -> tuple[str | None, bool | None]:
    """``(git_commit, git_dirty)`` of the run: the first of the manifest and the ``run_start`` event
    that recorded a commit. Runs from before ``git_dirty`` give ``None`` for it."""
    manifest = read_manifest(getattr(run, "manifest_path", None)) or {}
    for source in (manifest, run_start or {}):
        env = source.get("env")
        commit = env.get("git_commit") if isinstance(env, Mapping) else None
        if commit:
            dirty = env.get("git_dirty")
            return str(commit), dirty if isinstance(dirty, bool) else None
    return None, None


# Names of the ``val`` dict of an ``epoch_end`` event that the epoch CSV spells differently, and
# the ones that are not a validation metric of their own.
_EVENT_ALIAS = {"accuracy": "acc", "precision": "prec", "recall": "rec"}
_EVENT_SKIP = {"loss", "optimal_threshold", "f1_at_optimal_threshold"}


def _event_metrics(run: RunInfo, epochs: list[int], state: RunState | None) -> list[run_schemas.MetricSeries]:
    """``val_metrics`` of a run that only has events: same keys (``val_<name>``), labels and order
    (the main metric first, as :func:`resolve_metric` would pick it) as the CSV version."""
    if state is None:
        return []
    by_epoch: dict[int, dict] = {}
    for ev in state.epoch_ends:
        val = ev.get("val")
        epoch = _num(ev.get("epoch"))
        if isinstance(val, Mapping) and epoch is not None:
            by_epoch[int(epoch)] = val
    keys: list[str] = []
    for val in by_epoch.values():
        for name in val:
            key = "val_" + _EVENT_ALIAS.get(name, name)
            if name not in _EVENT_SKIP and key not in keys:
                keys.append(key)
    main = run.main_metric.column if run.main_metric.column in keys else F1.column
    keys.sort(key=lambda k: k != main)
    raw = {"val_" + _EVENT_ALIAS.get(n, n): n for val in by_epoch.values() for n in val}
    return [run_schemas.MetricSeries(
        key=k, label=METRIC_LABELS.get(k, k[4:].replace("_", " ").capitalize()),
        higher_is_better=True,
        values=[_num(by_epoch[e].get(raw[k])) if e in by_epoch else None for e in epochs])
        for k in keys]


def _has_cloud(run: RunInfo) -> bool:
    from src.api.cloud import has_cloud    # lazy, like the three below
    return has_cloud(run)


def _has_depth(run: RunInfo) -> bool:
    from src.api.depth import has_depth
    return has_depth(run)


def _has_sheets(run: RunInfo) -> bool:
    from src.api.sheets import has_sheets
    return has_sheets(run)


def _has_flow(run: RunInfo) -> bool:
    from src.api.flow import has_flow      # lazy, like the x-ray below
    return has_flow(run)


def _has_xray(run: RunInfo) -> bool:
    from src.api.xray import has_xray      # lazy: xray imports cases, which imports this module
    return has_xray(run)


def _num(value: Any) -> float | None:
    """A finite float, else None (JSON has no NaN)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


class _Lru(OrderedDict):
    most = _MAX_CACHED

    def put(self, key, value):
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.most:
            self.popitem(last=False)
        return value


CURVE_POINTS = 40


def thin_curve(values: Sequence[float], most: int = CURVE_POINTS) -> list[float]:
    """``values`` with at most ``most`` points evenly taken, plus the best one: the first, the last
    and the best are always there, so that the drawing does not hide what the table says."""
    values = [v for v in values if math.isfinite(v)]
    n = len(values)
    if n <= most:
        keep = range(n)
    else:
        best = max(range(n), key=values.__getitem__)
        keep = sorted({round(i * (n - 1) / (most - 1)) for i in range(most)} | {best})
    return [round(values[i], 4) for i in keep]


class RunStore:
    """Runs of one project root, with the registry and the per-run results cached: in memory and,
    with an ``index``, also between starts (finished runs only)."""

    def __init__(self, root: Path, registry_ttl_s: float = 5.0, index: IndexStore | None = None) -> None:
        self.root = Path(root)
        self._index = index
        self.notes = NotesFile(self.root / "logs")
        self._ttl = registry_ttl_s
        self._runs: dict[str, RunInfo] = {}
        self._loaded_at = -math.inf
        self._summaries = _Lru()
        self._summaries.most = 4096         # small, and the list needs all of them, in each language
        self._reading = threading.RLock()   # one reader at a time: the warm-up and the page do not repeat a run
        self._states = _Lru()
        self._states.most = _MAX_STATES
        self._latest = _Lru()
        self._latest.most = 4096
        self._measures = _Lru()
        self._measures.most = 4096          # like the summaries: the Launch page needs all of them

    # ── registry ───────────────────────────────────────────────────────────────

    def runs(self) -> list[RunInfo]:
        now = time.monotonic()
        if now - self._loaded_at > self._ttl:
            self._runs = {r.run_id: r for r in discover_runs(self.root)}
            self._loaded_at = now
        return list(self._runs.values())

    def forget_list(self) -> None:
        """Runs were just added: the next question looks at the disk again."""
        self._loaded_at = -math.inf

    def get(self, run_id: str) -> RunInfo | None:
        """The run with that id, or None. The id is only looked up, never turned into a path."""
        if not valid_run_id(run_id):
            return None
        self.runs()
        return self._runs.get(run_id)

    # ── per-run data ───────────────────────────────────────────────────────────

    def state(self, run: RunInfo) -> RunState | None:
        """The run's events folded into a state (cached per file version)."""
        if run.events_path is None:
            return None
        path = stored(run.events_path)          # packed since the runs were listed
        try:
            st = path.stat()
        except OSError:
            return None
        # One state per file: a run in progress writes every few seconds, and each version is large.
        key, version = str(path), (st.st_mtime_ns, st.st_size)
        found = self._states.get(key)
        if found and found[0] == version:
            return found[1]
        with self._reading:
            found = self._states.get(key)
            if found and found[0] == version:
                return found[1]
            state = fold_events(path)
            if not state.too_large:          # its note is a sentence, in the language of the request
                self._states.put(key, (version, state))
        return state

    def latest(self, run: RunInfo) -> RunState | None:
        """The end of :meth:`state`: its last epoch, batch and sample, and every alert, without the
        rest. It is small, so that of every run stays in memory: the page of what is running asks for
        all the recent ones every few seconds."""
        key, version = str(run.events_path), _version(run.events_path)
        found = self._latest.get(key)
        if found and found[0] == version:
            return found[1]
        state = self.state(run)
        if state is None or state.too_large:
            return state
        end = RunState(
            run_start=state.run_start, epoch_ends=state.epoch_ends[-1:], batches=deque(list(state.batches)[-1:]),
            current_epoch=state.current_epoch, planned_epochs=state.planned_epochs,
            systems=deque(list(state.systems)[-1:]), alerts=state.alerts, run_end=state.run_end,
            last_event_time=state.last_event_time, mtime=state.mtime, n_events=state.n_events)
        self._latest.put(key, (version, end))
        return end

    def frame(self, run: RunInfo):
        """The run's epoch table (the CSV, else the parsed log), read again on every call."""
        return load_epoch_frame(str(run.log_path),
                                str(run.epoch_csv_path) if run.epoch_csv_path else None)

    def summary(self, run: RunInfo) -> RunSummary:
        now = time.time()
        paths = [run.events_path, run.log_path, run.epoch_csv_path, *run.test_csv_paths]
        # mtime and size: two appends inside one timestamp tick still change the key.
        versions = tuple(_version(p) for p in paths)
        recent = now - max(v[0] for v in versions) < _RECENT_S
        key = (run.run_id, get_lang(), *versions, int(now // _BUCKET_S) if recent else 0)
        found = self._summaries.get(key)
        if found is not None:                # it does not wait for the run that is being read
            return found
        with self._reading:
            found = self._summaries.get(key)
            if found is None:
                version = self._index_version(run)      # before reading: a later write does not match it
                found = self._indexed(f"summary:{get_lang()}", run, version, load_summary)
                if found is None:
                    found = self._summarize(run, version, now)
                self._summaries.put(key, found)
        return found

    def _summarize(self, run: RunInfo, version: str, now: float) -> RunSummary:
        """The summary in the language of the request. A finished run goes to the index in every
        language, since the files are read only once for all of them."""
        test = held_out_metric(run, parse_eval_csv)
        frame, state = self.frame(run), self.state(run)
        out = summarize(run, frame, state, test, now)
        if self._index is not None and out.state in FINAL_STATES and self._current(run):
            asked = get_lang()
            for lang in LANGS:
                with use_lang(lang):
                    s = out if lang == asked else summarize(run, frame, state, test, now)
                    self._index.put(f"summary:{lang}", self.run_key(run), version, dump_summary(s))
        return out

    # ── index ──────────────────────────────────────────────────────────────────

    def run_key(self, run: RunInfo) -> str:
        return run.log_path.relative_to(self.root).as_posix()

    def _index_version(self, run: RunInfo) -> str:
        """Name, date and size of every file the run's results come from, and the limit to read them."""
        paths = [run.log_path, run.events_path, run.epoch_csv_path, run.manifest_path, *run.test_csv_paths]
        out: list[Any] = [max_bytes()]
        for path in paths:
            path = stored(path) if path is not None else None
            try:
                st = path.stat() if path is not None else None
            except OSError:
                st = None
            out.append([path.name, st.st_mtime_ns, st.st_size] if path is not None and st is not None else None)
        return json.dumps(out)

    @staticmethod
    def _current(run: RunInfo) -> bool:
        """Whether the run's metadata, read when the runs were listed, is still what its files say.
        Asked after taking the version: old metadata must not be stored under a newer version."""
        return load_run_meta(run) == run.meta

    def _indexed(self, kind: str, run: RunInfo, version: str, load: Callable[[Any], Any]) -> Any:
        """What the index holds for ``run``, or None (no index, another version, or unreadable)."""
        if self._index is None:
            return None
        value = self._index.get(kind, self.run_key(run), version)
        if value is IndexStore.MISSING:
            return None
        try:
            return load(value)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None

    def warm(self) -> threading.Thread:
        """Read every run in the background, in each language: the first visit to the list then finds
        it done (hundreds of runs take several seconds the first time; with the index, an instant).
        A run that cannot be read is left for the request that asks for it, which reports the error."""
        def read() -> None:
            runs = self.runs()
            for run in runs:
                for lang in reversed(LANGS):
                    with use_lang(lang):
                        try:
                            self.summary(run)
                        except Exception:  # noqa: BLE001 - see the docstring
                            continue
                try:
                    self.measure(run)
                except Exception:  # noqa: BLE001 - see the docstring
                    continue
            if self._index is not None:
                self._index.keep_only(self.run_key(r) for r in runs)
        thread = threading.Thread(target=read, name="paravit-warm", daemon=True)
        thread.start()
        return thread

    # ── responses ──────────────────────────────────────────────────────────────

    def row(self, run: RunInfo, s: RunSummary | None = None) -> run_schemas.RunRow:
        s = s or self.summary(run)
        v = s.verdict
        note, level = (v.problems[0], v.levels[0] if v.levels else "info") if v.problems else ("", "")
        if not note and s.state == "failed":
            note, level = v.headline, "serious"
        if run.dup_tag and not note:
            note, level = duplicate_note(), "info"
        own = self.notes.get(self.run_key(run))
        return run_schemas.RunRow(
            id=run.run_id, title=f"{run.short_name()} ({run.started})",
            started_at=_started_at(run), dataset=run.dataset, env=run.env, mode=run.mode,
            model=run.model, precision=run.precision, state=s.state,
            state_label=state_label(s.state),
            tone=v.tone, verdict=v.headline, note=note, note_level=level,
            metric_name=s.metric_name,
            best_val=_num(s.best), test=_num(s.test), duration_s=_num(s.duration_s),
            energy_kwh=_num(s.energy_kwh), epochs_done=s.epochs_done,
            planned_epochs=s.planned_epochs, curve=thin_curve(s.curve),
            tags=list(own.tags), user_note=own.text)

    def rows(self) -> list[run_schemas.RunRow]:
        return [self.row(r) for r in self.runs()]

    def ranking_rows(self) -> list[run_schemas.RunRow]:
        """The rows to rank runs by (``best.py``): those of a dataset whose card fixes a main metric
        carry that metric in ``metric_name``, ``best_val`` and ``test`` instead of the one the run
        selected its best epoch with. A run that did not record it keeps its own figures: ``best.py``
        leaves it out, or falls back to them when no run of the dataset recorded the metric."""
        out = []
        for run in self.runs():
            row = self.row(run)
            key = card_of(run.dataset).primary_metric
            if key and row.state not in ("running", "waiting"):
                metric = metric_info(key)
                best, test = self._primary_score(run, metric, self.summary(run))
                if best is not None:        # else the row keeps its own metric (fallback if nobody recorded the main one)
                    row = row.model_copy(update={"metric_name": metric.name, "best_val": best, "test": test})
            out.append(row)
        return out

    def primary_score(self, run: RunInfo) -> tuple[MetricInfo, float | None, float | None]:
        """``(metric, best validation, test)`` of the dataset's main metric (its card), as the ranking
        takes them; the run's own metric and figures when the card fixes none or the run did not
        record it."""
        s = self.summary(run)
        key = card_of(run.dataset).primary_metric
        if key:
            metric = metric_info(key)
            best, test = self._primary_score(run, metric, s)
            if best is not None:
                return metric, best, test
        own = run.main_metric if run.main_metric.name == s.metric_name else F1
        return own, s.best, s.test

    def _primary_score(self, run: RunInfo, metric: MetricInfo, s: RunSummary) -> tuple[float | None, float | None]:
        """Best validation value of ``metric`` over the run's epochs, and the held-out test of the
        same epoch. The run's own figures when it selected with ``metric``; otherwise the best of the
        epoch table (or of the ``epoch_end`` events), and the test only when that epoch is the one the
        run evaluated (its selected one): a test of another epoch is never attached."""
        if s.metric_name == metric.name:
            return s.best, s.test
        frame = self.frame(run)
        epochs: dict[int, float] = {}
        if has_values(frame, metric.column) and "epoch" in frame.columns:
            for e, v in zip(frame["epoch"], frame[metric.column]):
                if _num(e) is not None and _num(v) is not None:
                    epochs[int(e)] = float(v)
        else:
            state = self.state(run)
            for ev in state.epoch_ends if state else ():
                val, e = ev.get("val"), _num(ev.get("epoch"))
                v = _num(val.get(metric.key)) if isinstance(val, Mapping) else None
                if e is not None and v is not None:
                    epochs[int(e)] = v
        if not epochs:
            return None, None
        top = max(epochs, key=lambda e: (epochs[e], -e))      # the first epoch of a tie
        test = held_out_metric(run, parse_eval_csv, metric.key) if top == s.best_epoch else None
        return epochs[top], test

    def measures(self) -> list[RunMeasure]:
        """What each finished run says about the cost of recording (``src/analysis/inspection_cost.py``).
        Runs still in progress are left out: their epochs are not all there."""
        return [m for run in self.runs() if (m := self.measure(run)) is not None]

    def measure(self, run: RunInfo) -> RunMeasure | None:
        """The run's :class:`RunMeasure` (cached per file version), None when it says nothing."""
        key = (run.run_id, *(_version(p) for p in (run.events_path, run.log_path, run.epoch_csv_path)))
        if key in self._measures:
            return self._measures[key]
        with self._reading:
            if key in self._measures:
                return self._measures[key]
            version = self._index_version(run)
            found = self._indexed("measure", run, version, load_measure)
            if found is not None:
                # The id is not only the run's: it gets a tag when another run has the same timestamp.
                found = replace(found, run_id=run.run_id)
            else:
                found = self._measure(run)
                if found is not None and self._index is not None and self._current(run):
                    self._index.put("measure", self.run_key(run), version, dump_measure(found))
            return self._measures.put(key, found)

    def _measure(self, run: RunInfo) -> RunMeasure | None:
        s = self.summary(run)
        if s.state not in ("completed", "early_stopped", "failed"):
            return None
        state = self.state(run)
        snap = snapshot(run, self.frame(run), state, s.state, time.time())
        meta = run.meta
        times = [e.epoch_time_s for e in snap.epochs if e.epoch_time_s]
        seconds = [float(ev["seconds"]) for ev in (state.inspections if state else ())
                   if _num(ev.get("seconds")) is not None]
        return RunMeasure(
            run_id=run.run_id, model=run.model, dataset=run.dataset, env=run.env, strategy=run.mode,
            precision=run.precision or "fp32", deep=run.trace_mode == "deep",
            epoch_s=statistics.median(times) if times else None,
            capture_s=statistics.fmean(seconds) if seconds else None,
            batch_size=meta.batch_size if meta else None, n_train=meta.n_train if meta else None,
            img_size=meta.img_size if meta else None, sort_key=timestamp_sort_key(run.timestamp))

    def epochs(self, run: RunInfo) -> list[int]:
        """Epoch numbers of the run's curves (the ones ``detail`` returns)."""
        s = self.summary(run)
        snap = snapshot(run, self.frame(run), self.state(run), s.state, time.time())
        return [e.epoch for e in snap.epochs]

    def detail(self, run: RunInfo) -> run_schemas.RunDetail:
        s = self.summary(run)
        state = self.state(run)
        snap = snapshot(run, self.frame(run), state, s.state, time.time())
        v = s.verdict
        commit, dirty = _code_version(run, state.run_start if state else None)
        return run_schemas.RunDetail(
            run=self.row(run, s),
            verdict=run_schemas.VerdictOut(
                headline=v.headline, tone=v.tone, problems=list(v.problems),
                problem_levels=list(v.levels),
                best_epoch=v.best_epoch, best_metric=_num(v.best_metric),
                loss_rise_from=v.loss_rise_from),
            metric_name=s.metric_name, metric_long_name=_long_name(s.metric_name, run),
            command=command_of(run),
            settings=[run_schemas.Setting(name=n, value=val)
                      for n, val in run_settings(run, state.run_start if state else None)],
            curves=[run_schemas.EpochCurvePoint(
                epoch=e.epoch, train_loss=_num(e.train_loss), val_loss=_num(e.val_loss),
                val_metric=_num(e.metric), epoch_time_s=_num(e.epoch_time_s))
                for e in snap.epochs],
            val_metrics=self._val_metrics(run, [e.epoch for e in snap.epochs], state),
            devices=_devices(run, state.run_start if state else None),
            git_commit=commit, git_dirty=dirty,
            gpus_used=gpu_count(run),
            has_layers=bool(state and (state.layers or state.activations)),
            has_xray=_has_xray(run), has_flow=_has_flow(run), has_cloud=_has_cloud(run), has_depth=_has_depth(run),
            has_sheets=_has_sheets(run),
            live=live_progress(state, s.state == "running"))

    def _val_metrics(self, run: RunInfo, epochs: list[int],
                     state: RunState | None = None) -> list[run_schemas.MetricSeries]:
        """Every ``val_*`` column of the epoch CSV but ``val_loss``, the main metric first, with
        one value per epoch of ``curves`` (looked up by epoch number). Without a CSV (runs traced
        with ``--trace deep``) the same series come from the ``epoch_end`` events."""
        if run.epoch_csv_path is None:
            return _event_metrics(run, epochs, state)
        frame = self.frame(run)
        if "epoch" not in frame.columns:
            return []
        keys = [c for c in frame.columns if c.startswith("val_") and c != "val_loss"]
        main = resolve_metric(run.main_metric, frame).column
        keys.sort(key=lambda c: c != main)                       # stable: the main one first
        rows = frame.set_index("epoch")
        out = []
        for key in keys:
            by_epoch = {int(e): _num(v) for e, v in rows[key].items() if _num(e) is not None}
            out.append(run_schemas.MetricSeries(
                key=key, label=METRIC_LABELS.get(key, key[4:].replace("_", " ").capitalize()),
                higher_is_better=True, values=[by_epoch.get(e) for e in epochs]))
        return out

    def layers(self, run: RunInfo) -> run_schemas.RunLayers:
        state = self.state(run)
        metrics = [] if state is None else [
            hm for m in LAYER_METRICS if (hm := _heatmap(m, state)) is not None]
        return run_schemas.RunLayers(run_id=run.run_id, metrics=metrics)


def _heatmap(m: LayerMetric, state: RunState) -> run_schemas.LayerHeatmap | None:
    """``m`` as a layer x time matrix, or None when the run has no values for it."""
    if m.source == "layers":
        events: list[dict] = list(state.layers)
    else:
        # Attention is measured per block, and the nodes of a Swin are its stages: no filter.
        nodes = ([n["id"] for n in drawable_nodes(state.architecture)]
                 if state.architecture and m.key != "entropy" else None)
        events = as_layer_events(state.activations, m.key, nodes)
    x, groups, z = layer_matrix(events, m.key, _batches_per_epoch(state), _MAX_COLUMNS)
    if not groups or not np.isfinite(z).any():
        return None
    return run_schemas.LayerHeatmap(
        key=m.key, label=m.label, source=m.source, log=m.log, unit_range=m.unit_range,
        how_to_read=m.how_to_read, x=[_num(v) or 0.0 for v in x], y=[short(g) for g in groups],
        z=[[_num(v) for v in row] for row in z])


def _batches_per_epoch(state: RunState) -> dict[int, int]:
    """Batches of each epoch, from the ``batch`` events (they carry ``n_batches``)."""
    out: dict[int, int] = {}
    for b in state.batches:
        ep, n = b.get("epoch"), b.get("n_batches")
        if isinstance(ep, int) and isinstance(n, int) and n > 0:
            out[ep] = n
    return out
