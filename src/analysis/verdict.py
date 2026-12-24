"""Run verdict: one sentence and one state that sum a run up (pure: no torch, no I/O).

The web opens each page with a conclusion instead of charts. The caller normalises whatever
it has (the events stream, an ``epoch_metrics_*.csv``) into a :class:`RunSnapshot`
(``src/runs/verdict_adapters.py`` does it for the web) and :func:`verdict` returns a
:class:`Verdict`. The text is English unless the request asks for Spanish (``src/i18n.py``: the API sets the
language). Contract: ``docs/inspeccion.md``.

Alert kinds (``src/training/alerts.py``) are split in two:

* **serious** (``SERIOUS_KINDS``): the run is going wrong. ``nan_loss`` (training diverged),
  ``loss_divergence`` (val loss far above its best), ``overfitting`` (val loss rising while
  train falls), ``attention_uniform`` and ``rank_collapse`` (blocks that stopped telling tokens
  apart) and ``grad_explosion`` (informative with gradient clipping). Overfitting and loss divergence are informative too when the
  selection metric reached its best strictly after the rise began (``_harmless``: the kept
  checkpoint is not affected). One in the last two epochs makes a running run
  ``RUNNING_PROBLEM``.
* **informative** (everything else): ``update_ratio_out_of_range`` (LLRD and LR decay make the
  low groups sit at ~1e-6, and norm layers go out of range routinely), ``dataloader_bound``,
  ``gpu_memory_high``, ``gpu_temp_high``, ``throughput_drop`` and ``units_off``. They are listed in
  ``problems`` but never change the state.
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

from src.i18n import tr

SERIOUS_KINDS = frozenset({"nan_loss", "loss_divergence", "overfitting", "attention_uniform",
                           "rank_collapse", "grad_explosion"})
#: Order in which serious problems are told (the first one is the headline of RUNNING_PROBLEM):
#: overfitting explains a diverging val loss, and gradient spikes are the least telling.
_PRIORITY = ("nan_loss", "attention_uniform", "rank_collapse", "overfitting", "loss_divergence",
             "grad_explosion")
#: Alerts about parts of the network, one per part: they are counted by parts, not by times.
_PART_KINDS = ("attention_uniform", "rank_collapse", "units_off")
_GRAD = "grad_explosion"
#: Alerts that come from the validation loss rising: harmless when the selection metric still improved.
_LOSS_KINDS = ("overfitting", "loss_divergence")
#: Key under which ``_with_rise_from`` stores the epoch the validation loss began to rise, read off
#: the loss curve, in a copy of an overfitting alert.
_RISE_KEY = "rise_from"
#: A validation loss within this fraction of its minimum counts as being at the minimum (noise).
#: The epoch-to-epoch noise of ``val_loss`` in the PANDA runs is 3-7 %: with 1 % the ViT-B of
#: 27/11 10:45 put the start at epoch 4 because of an isolated spike (1.016 against 0.979 at
#: epoch 3), when the real rise begins at 8; with 5 % it is 8, and the ViT-B of 29/11 stays at 6.
_RISE_TOLERANCE = 0.05
#: An alert that is this many epochs old (or less) counts as recent.
_RECENT_EPOCHS = 2
_ETA_WINDOW = 3
_MAX_ERROR_CHARS = 140

_OOM_TEXT = "out of memory"


class State(enum.Enum):
    STARTING = "starting"
    RUNNING_IMPROVING = "running_improving"
    RUNNING_PLATEAU = "running_plateau"
    RUNNING_PROBLEM = "running_problem"
    STALLED = "stalled"
    FINISHED = "finished"
    FAILED = "failed"
    NO_DATA = "no_data"


@dataclass(frozen=True)
class EpochPoint:
    """One finished epoch. Any value may be ``None`` (older runs did not log everything)."""

    epoch: int
    train_loss: float | None = None
    val_loss: float | None = None
    metric: float | None = None
    epoch_time_s: float | None = None


@dataclass
class RunSnapshot:
    """What the verdict needs about a run, independent of where it was read from."""

    epochs: list[EpochPoint] = field(default_factory=list)
    metric_name: str = "metric"
    higher_is_better: bool = True
    planned_epochs: int | None = None
    alerts: list[dict] = field(default_factory=list)      # ``alert`` events (docs/eventos.md)
    ended: bool = False                                    # a ``run_end`` exists
    end_status: str | None = None                          # completed | early_stopped | failed | interrupted
    error: str | None = None
    last_event_time: datetime | float | None = None        # datetime or epoch seconds
    started_at: datetime | float | None = None
    early_stopped: bool = False
    budget_stop: bool = False                              # stopped early by its time/energy budget
    test_metric: float | None = None
    total_time_s: float | None = None                      # ``run_end``; else the sum of epoch times
    grad_clip: float | None = None                         # training.grad_clip: spikes are clipped


@dataclass(frozen=True)
class Verdict:
    state: State
    tone: str                       # ok | info | warn | error
    headline: str
    problems: tuple[str, ...] = ()
    best_epoch: int | None = None
    best_metric: float | None = None
    eta: datetime | None = None
    #: "serious" or "info" for each of ``problems`` (same order); filled by :func:`verdict`.
    levels: tuple[str, ...] = ()
    #: Epoch from which the validation loss rises, as the first loss-related phrase of ``problems``
    #: tells it (overfitting "since", divergence "at"); None when none names an epoch. Lets the
    #: frontend shade the stretch without reading the text.
    loss_rise_from: int | None = None


# ── Formatting ────────────────────────────────────────────────────────────────

def _dt(value: datetime | float | None) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromtimestamp(float(value))


def _clock(t: datetime) -> str:
    return t.strftime("%H:%M")


def _minutes(seconds: float) -> str:
    """'45 s', '32 min', '1 h 05 min'."""
    if seconds < 60:
        return f"{round(seconds)} s"
    total = round(seconds / 60)
    if total < 60:
        return f"{total} min"
    return f"{total // 60} h {total % 60:02d} min"


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ── Metric series ─────────────────────────────────────────────────────────────

def _series(snap: RunSnapshot) -> tuple[list[tuple[int, float]], str, bool]:
    """(epoch, value) points of the main metric. A run that logged no metric at all falls
    back to its validation loss (lower is better)."""
    pts = [(e.epoch, float(e.metric)) for e in snap.epochs if _num(e.metric)]
    if pts or not snap.epochs:
        return pts, snap.metric_name, snap.higher_is_better
    loss = [(e.epoch, float(e.val_loss)) for e in snap.epochs if _num(e.val_loss)]
    return loss, "loss", False


def _best(pts: list[tuple[int, float]], higher: bool) -> tuple[int, float] | None:
    if not pts:
        return None
    pick = max if higher else min
    return pick(pts, key=lambda p: p[1])      # the first best epoch wins a tie


def _improving(pts: list[tuple[int, float]], higher: bool, k: int) -> bool:
    """Did the last ``k`` epochs beat everything before them? With no earlier epoch, the
    latest value must not be worse than the first."""
    sign = 1.0 if higher else -1.0
    vals = [sign * v for _, v in pts]
    before, recent = vals[:-k], vals[-k:]
    if not before:
        return vals[-1] >= vals[0]
    return max(recent) > max(before)


def _eta(snap: RunSnapshot, now: datetime) -> datetime | None:
    times = [float(e.epoch_time_s) for e in snap.epochs[-_ETA_WINDOW:] if _num(e.epoch_time_s)]
    if not times or not snap.planned_epochs:
        return None
    left = max(snap.planned_epochs - len(snap.epochs), 0)
    return now + timedelta(seconds=sum(times) / len(times) * left)


# ── Alerts ────────────────────────────────────────────────────────────────────

def _alert_epoch(alert: dict) -> int | None:
    e = alert.get("epoch")
    return int(e) if _num(e) else None


_BASE_TEXT = {
    "grad_explosion": ("Gradient explosion", "Explosión del gradiente"),
    "nan_loss": ("Loss became NaN", "La pérdida pasó a NaN"),
    "loss_divergence": ("Validation loss diverged", "La pérdida de validación divergió"),
    "update_ratio_out_of_range": ("Update/weight ratio out of range",
                                  "Ratio actualización/peso fuera de rango"),
    "attention_uniform": ("The attention became uniform", "La atención se volvió uniforme"),
    "rank_collapse": ("The tokens became nearly identical", "Los tokens se volvieron casi iguales"),
    "units_off": ("Almost all the neurons are silent", "Casi todas las neuronas están apagadas"),
}
#: Spanish phrases of the alert codes that have no English entry above (English falls back to the
#: code itself).
_ES_TEXT = {
    "dataloader_bound": "El DataLoader limita el entrenamiento",
    "gpu_memory_high": "Memoria de la GPU casi llena",
    "gpu_temp_high": "Temperatura de la GPU alta",
    "throughput_drop": "Caída del throughput",
}


def _base_text(code: str) -> str:
    plain = code.replace("_", " ").capitalize()
    if code in _BASE_TEXT:
        return tr(*_BASE_TEXT[code])
    return tr(plain, _ES_TEXT.get(code, plain))


def _epoch_ref(prep: str, n: int) -> str:
    """'at epoch 4' / 'en la época 4' (``prep``: ``at``, ``from`` or ``since``)."""
    es = {"at": "en", "from": "desde", "since": "desde"}[prep]
    return tr("{p} epoch {n}", "{w} la época {n}", p=prep, w=es, n=n)


def _val_name(name: str) -> str:
    """'val QWK' / 'QWK de validación' ('loss' is the validation loss itself)."""
    if name == "loss":
        return tr("val loss", "pérdida de validación")
    return tr("val {n}", "{n} de validación", n=name)


def _cap(text: str) -> str:
    """First letter in capitals ('val QWK' -> 'Val QWK', 'QWK de validación' stays)."""
    return text[:1].upper() + text[1:]


def _first(alerts: list[dict]) -> dict:
    return min(alerts, key=lambda a: _alert_epoch(a) if _alert_epoch(a) is not None else 10**9)


def _rise_start(alert: dict) -> int | None:
    """Epoch at which the validation loss began to rise, as told and shaded: the one read off the
    loss curve (``_with_rise_from``) or, without it, ``_threshold_start``."""
    if _num(alert.get(_RISE_KEY)):
        return int(alert[_RISE_KEY])
    return _threshold_start(alert)


def _threshold_start(alert: dict) -> int | None:
    """Where the overfitting alert puts the start of the rise: it fires after ``threshold``
    rising epochs, which can be well after the loss left its minimum. The serious/informative
    level (``_harmless``) keeps counting from here; the curve only moves the text and the shading."""
    epoch, n = _alert_epoch(alert), alert.get("threshold")
    if epoch is None:
        return None
    n = int(n) if _num(n) else 0
    return max(epoch - n + 1, 1) if n >= 1 else epoch


def _with_rise_from(snap: RunSnapshot) -> list[dict]:
    """The alerts of ``snap``, each overfitting one with the epoch after the validation-loss
    minimum as its rise start when that is earlier than what its threshold says. The alert only
    fires after ``threshold`` consecutive rises, so a loss that went up and down after its minimum
    (a noisy ViT) would start the rise too late: the rise begins after the last epoch whose loss
    is still within ``_RISE_TOLERANCE`` of the minimum (it never comes back down to it). Each alert
    looks only at the epochs after the previous overfitting alert, so a re-armed one does not
    inherit the start of the first rise."""
    loss = [(e.epoch, float(e.val_loss)) for e in snap.epochs if _num(e.val_loss)]
    fired = sorted(e for a in snap.alerts if str(a.get("code")) == "overfitting"
                   if (e := _alert_epoch(a)) is not None)
    out = []
    for a in snap.alerts:
        epoch = _alert_epoch(a)
        if str(a.get("code")) == "overfitting" and epoch is not None:
            prev = max((e for e in fired if e < epoch), default=0)
            before = [(ep, v) for ep, v in loss if prev < ep <= epoch]
            if before:
                floor = min(v for _, v in before)
                last_low = max(ep for ep, v in before if v <= floor * (1 + _RISE_TOLERANCE))
                if last_low + 1 < (_threshold_start(a) or 0):
                    a = {**a, _RISE_KEY: last_low + 1}
        out.append(a)
    return out


def _rise_floor(alert: dict, alerts: list[dict]) -> int | None:
    """Epoch from which the validation loss was already rising when ``alert`` fired: the start
    of the earliest overfitting rise, or the alert's own epoch for a divergence with none."""
    starts = [_threshold_start(a) for a in alerts if str(a.get("code")) == "overfitting"]
    starts = [x for x in starts if x is not None]
    own = _alert_epoch(alert)
    return min([*starts, *([own] if own is not None else [])], default=None)


def _harmless(alert: dict, alerts: list[dict], best_epoch: int | None) -> bool:
    """Overfitting (or the divergence it brings) while the selection metric reached its best
    strictly after the loss began to rise: the metric kept improving through the rise, so the
    kept checkpoint (chosen by that metric) is not affected. Seen in the PANDA runs, where QWK
    keeps improving 6-9 epochs past the val-loss minimum (docs/estudio_capas.md, result 5).
    A best at the very epoch the rise began improved nothing after it."""
    if str(alert.get("code")) not in _LOSS_KINDS or best_epoch is None:
        return False
    start = _threshold_start(alert) if str(alert.get("code")) == "overfitting" \
        else _rise_floor(alert, alerts)
    return start is not None and best_epoch > start


def _all_harmless(group: list[dict], alerts: list[dict], best_epoch: int | None) -> bool:
    """Every alert of the group (one code) came while the selection metric still improved. The
    monitor re-arms the overfitting alert as soon as the loss stops rising for one epoch, so a
    run can have a harmless alert and, later, a real one."""
    return bool(group) and all(_harmless(a, alerts, best_epoch) for a in group)


def _overfitting(group: list[dict], alerts: list[dict], best_epoch: int | None = None) -> str:
    """'Overfitting since epoch 11 (val loss up 3 epochs while train loss falls)', or, when the
    selection metric still improved during every rise, a milder phrase that says so."""
    if _all_harmless(group, alerts, best_epoch):
        start = _rise_start(_first(group))
        since = " " + _epoch_ref("since", start) if start is not None else ""
        return tr("Val loss rising{since} while the selection metric still improves (best at "
                  "epoch {best}); the kept checkpoint is not affected",
                  "La pérdida de validación sube{since} mientras la métrica de selección sigue "
                  "mejorando (mejor en la época {best}); el checkpoint guardado no se ve afectado",
                  since=since, best=best_epoch)
    first = _first([a for a in group if not _harmless(a, alerts, best_epoch)])
    n = first.get("threshold")
    n = int(n) if _num(n) else None
    start = _rise_start(first)
    since = " " + _epoch_ref("since", start) if start is not None else ""
    rising = tr("up {n} epochs", "sube {n} épocas", n=n) if n else tr("up several epochs",
                                                                       "sube varias épocas")
    return tr("Overfitting{since} (val loss {rising} while train loss falls)",
              "Sobreajuste{since} (la pérdida de validación {rising} mientras la de "
              "entrenamiento baja)", since=since, rising=rising)


def _describe(code: str, group: list[dict], grad_clip: float | None = None,
              best_epoch: int | None = None, alerts: list[dict] | None = None) -> str:
    alerts = group if alerts is None else alerts
    if code == "overfitting":
        return _overfitting(group, alerts, best_epoch)
    epochs = [e for e in map(_alert_epoch, group) if e is not None]
    if code == "loss_divergence" and _all_harmless(group, alerts, best_epoch):
        at = " " + _epoch_ref("at", min(epochs)) if epochs else ""
        return tr("Validation loss rose far above its best{at}, but the selection metric still "
                  "improved (best at epoch {best}); the kept checkpoint is not affected",
                  "La pérdida de validación subió muy por encima de su mínimo{at}, pero la "
                  "métrica de selección siguió mejorando (mejor en la época {best}); el "
                  "checkpoint guardado no se ve afectado", at=at, best=best_epoch)
    if code == _GRAD and grad_clip:
        where = " " + _epoch_ref("from", min(epochs)) if epochs else ""
        times = "" if len(group) == 1 else tr(", {n} times", ", {n} veces", n=len(group))
        return tr("Gradient spikes{where}{times} (clipped to {clip:g}, so harmless)",
                  "Picos de gradiente{where}{times} (recortados a {clip:g}, sin efecto)",
                  where=where, times=times, clip=grad_clip)
    base = _base_text(code)
    if code in _PART_KINDS:
        parts = len({a.get("group") for a in group})
        where = tr("in 1 part of the network", "en 1 parte de la red") if parts == 1 else \
            tr("in {n} parts of the network", "en {n} partes de la red", n=parts)
        return f"{base} {where}" + (f", {_epoch_ref('from', min(epochs))}" if epochs else "")
    n = len(group)
    times = tr("{n} times", "{n} veces", n=n)
    if not epochs:
        return base if n == 1 else f"{base} ({times})"
    first, last = min(epochs), max(epochs)
    if n == 1:
        return f"{base} {_epoch_ref('at', first)}"
    if first == last:
        return f"{base} {_epoch_ref('at', first)} ({times})"
    # A repeated alert is told by where it starts, never as if it were all at the first epoch.
    return (f"{base} " + tr("from epoch {a} to {b}", "de la época {a} a la {b}", a=first, b=last)
            + f" ({times})")


def _serious(code: str, grad_clip: float | None) -> bool:
    """Gradient spikes do no harm when the run clips the gradient norm."""
    return code in SERIOUS_KINDS and not (code == _GRAD and grad_clip)


def _serious_alert(alert: dict, grad_clip: float | None, best_epoch: int | None,
                   alerts: list[dict] | None = None) -> bool:
    return (_serious(str(alert.get("code")), grad_clip)
            and not _harmless(alert, alerts if alerts is not None else [alert], best_epoch))


def _rank(code: str, group: list[dict], grad_clip: float | None, best_epoch: int | None,
          alerts: list[dict] | None = None) -> tuple:
    alerts = group if alerts is None else alerts
    serious = _serious(code, grad_clip) and not (code in _LOSS_KINDS
                                                  and _all_harmless(group, alerts, best_epoch))
    return (not serious, _PRIORITY.index(code) if code in _PRIORITY else len(_PRIORITY), code)


def _grouped(alerts: list[dict], grad_clip: float | None,
             best_epoch: int | None) -> list[tuple[str, str]]:
    """``(phrase, level)`` per alert code, the most telling serious kinds first. The level is
    ``"serious"`` or ``"info"`` by the same rule that orders them (see ``_rank``)."""
    by_code: dict[str, list[dict]] = {}
    for a in alerts:
        by_code.setdefault(str(a.get("code", "alert")), []).append(a)
    order = sorted(by_code, key=lambda c: _rank(c, by_code[c], grad_clip, best_epoch, alerts))
    both = {"overfitting", "loss_divergence"} <= by_code.keys() and all(
        _all_harmless(by_code[c], alerts, best_epoch) for c in ("overfitting", "loss_divergence"))
    out = []
    for code in order:
        if both and code == "loss_divergence":
            continue                  # told with the overfitting that brought it
        text = _merged(by_code, alerts, best_epoch) if both and code == "overfitting" \
            else _describe(code, by_code[code], grad_clip, best_epoch, alerts)
        out.append((text, "info" if _rank(code, by_code[code], grad_clip, best_epoch, alerts)[0]
                    else "serious"))
    return out


def _merged(by_code: dict[str, list[dict]], alerts: list[dict], best_epoch: int | None) -> str:
    """One phrase for a harmless overfitting and the harmless divergence of the same rise."""
    start = _rise_start(_first(by_code["overfitting"]))
    div = min(e for e in map(_alert_epoch, by_code["loss_divergence"]) if e is not None)
    since = " " + _epoch_ref("from", start) if start is not None else ""
    return tr("Validation loss rose{since} and diverged at epoch {div}, while the selection "
              "metric kept improving (best at epoch {best}); the kept checkpoint is not affected",
              "La pérdida de validación subió{since} y divergió en la época {div}, mientras la "
              "métrica de selección seguía mejorando (mejor en la época {best}); el checkpoint "
              "guardado no se ve afectado", since=since, div=div, best=best_epoch)


def group_alerts(alerts: list[dict], grad_clip: float | None = None,
                 best_epoch: int | None = None) -> list[str]:
    """One short phrase per alert code (repeats grouped), the most telling serious kinds first.
    With ``grad_clip`` gradient spikes are informative (the update was clipped); with
    ``best_epoch`` (of the selection metric) overfitting and loss divergence are informative when
    that metric reached its best after the validation loss began to rise."""
    return [text for text, _ in _grouped(alerts, grad_clip, best_epoch)]


def loss_rise_from(snapshot: RunSnapshot) -> int | None:
    """Epoch named by the first problem about the validation loss (see ``Verdict.loss_rise_from``),
    in the order ``problems`` lists them."""
    pts, name, higher = _series(snapshot)
    best = _loss_free(name, _best(pts, higher))
    by_code: dict[str, list[dict]] = {}
    all_alerts = _with_rise_from(snapshot)
    for a in all_alerts:
        by_code.setdefault(str(a.get("code", "alert")), []).append(a)
    order = sorted(by_code, key=lambda c: _rank(c, by_code[c], snapshot.grad_clip, best,
                                                all_alerts))
    for code in order:
        if code not in _LOSS_KINDS:
            continue
        group = by_code[code]
        epochs = [e for e in map(_alert_epoch, group) if e is not None]
        if code == "overfitting":
            alerts = all_alerts
            pool = group if _all_harmless(group, alerts, best) else [
                a for a in group if not _harmless(a, alerts, best)]
            start = _rise_start(_first(pool))
        else:
            start = min(epochs) if epochs else None
        if start is not None:
            return start
    return None


def problem_levels(snapshot: RunSnapshot) -> list[str]:
    """Level (``"serious"`` or ``"info"``) of each phrase of ``verdict(snapshot).problems``, in
    the same order, so that the web can tell a real problem from a note."""
    pts, name, higher = _series(snapshot)
    best = _loss_free(name, _best(pts, higher))
    return [level for _, level in _grouped(snapshot.alerts, snapshot.grad_clip, best)]


def _recent_serious(alerts: list[dict], last_epoch: int, grad_clip: float | None = None,
                    best_epoch: int | None = None) -> bool:
    for a in alerts:
        if not _serious_alert(a, grad_clip, best_epoch, alerts):
            continue
        e = _alert_epoch(a)
        if e is None or e >= last_epoch - (_RECENT_EPOCHS - 1):
            return True
    return False


# ── Verdict per situation ─────────────────────────────────────────────────────

def _failed(snap: RunSnapshot, problems: tuple[str, ...], best: tuple[int, float] | None) -> Verdict:
    done = len(snap.epochs)
    after = tr("after {n} epoch{s}", "tras {n} {epochs}", n=done, s="" if done == 1 else "s",
               epochs="época" if done == 1 else "épocas")
    err = " ".join((snap.error or "").split())
    if snap.end_status == "interrupted":
        text = tr("Run interrupted {after}.", "Run interrumpido {after}.", after=after)
    elif _OOM_TEXT in err.lower():
        text = tr("Run failed {after}: the GPU ran out of memory (CUDA out of memory). "
                  "Try a smaller batch size.",
                  "Run fallido {after}: la GPU se quedó sin memoria (CUDA out of memory). "
                  "Probar con un batch más pequeño.", after=after)
    elif err:
        text = (tr("Run failed {after}: ", "Run fallido {after}: ", after=after)
                + err[:_MAX_ERROR_CHARS])
    else:
        text = tr("Run failed {after}.", "Run fallido {after}.", after=after)
    return Verdict(State.FAILED, "error", text, problems, *(best or (None, None)))


def stopped_early(snap: RunSnapshot) -> bool:
    """Did early stopping cut the run short? A run that did all its planned epochs is a
    completed run even when the patience ran out on the last one."""
    if not snap.epochs or not (snap.early_stopped or snap.end_status == "early_stopped"):
        return False
    return not (snap.planned_epochs and snap.epochs[-1].epoch >= snap.planned_epochs)


def _finished(snap: RunSnapshot, name: str, problems: tuple[str, ...],
              best: tuple[int, float] | None) -> Verdict:
    total = snap.total_time_s
    if not _num(total):
        total = sum(float(e.epoch_time_s) for e in snap.epochs if _num(e.epoch_time_s)) or None
    text = tr("Finished in {t}", "Terminado en {t}", t=_minutes(total)) if total \
        else tr("Finished", "Terminado")
    if stopped_early(snap):
        n = snap.epochs[-1].epoch
        text += (tr(" (stopped by its budget at epoch {n})",
                    " (parado por su presupuesto en la época {n})", n=n) if snap.budget_stop
                 else tr(" (early stopped at epoch {n})", " (parada temprana en la época {n})", n=n))
    text += "."
    if best:
        text += tr(" Best {vn} {v:.3f} at epoch {e}", " Mejor {vn} {v:.3f} en la época {e}",
                   vn=_val_name(name), v=best[1], e=best[0])
        if _num(snap.test_metric):
            text += f"; test {snap.test_metric:.3f}"
        text += "."
    return Verdict(State.FINISHED, "ok", text, problems, *(best or (None, None)))


def _stalled(last: datetime, now: datetime, problems: tuple[str, ...],
             best: tuple[int, float] | None) -> Verdict:
    ago = _minutes(max((now - last).total_seconds(), 0))
    text = tr("No updates since {c} ({ago} ago).", "Sin novedades desde las {c} (hace {ago}).",
              c=_clock(last), ago=ago)
    return Verdict(State.STALLED, "warn", text, problems, *(best or (None, None)))


def _running(snap: RunSnapshot, now: datetime, problems: tuple[str, ...], plateau_epochs: int
             ) -> Verdict:
    pts, name, higher = _series(snap)
    best = _best(pts, higher)
    last_epoch = snap.epochs[-1].epoch
    planned = tr(" of {n}", " de {n}", n=snap.planned_epochs) if snap.planned_epochs else ""
    head = tr("Epoch {e}{planned}.", "Época {e}{planned}.", e=last_epoch, planned=planned)
    best_kw = best or (None, None)
    if _recent_serious(snap.alerts, last_epoch, snap.grad_clip, _loss_free(name, best)):
        top = next((p for p in problems), tr("Training problem", "Problema en el entrenamiento"))
        return Verdict(State.RUNNING_PROBLEM, "warn", f"{head} {top}.", problems, *best_kw)
    if not pts:
        return Verdict(State.RUNNING_PLATEAU, "info", f"{head} " + tr("No metric logged yet.", "Aún no hay métrica registrada."),
                       problems, *best_kw)
    eta = _eta(snap, now)
    if _improving(pts, higher, plateau_epochs):
        text = (f"{head} {_cap(_val_name(name))} {pts[-1][1]:.3f}"
                f"{_trend(len(pts), plateau_epochs)}.")
        if eta:
            text += " " + tr("Expected to finish at {c}.", "Fin previsto a las {c}.", c=_clock(eta))
        return Verdict(State.RUNNING_IMPROVING, "ok", text, problems, *best_kw, eta)
    text = f"{head} " + tr("No improvement since epoch {e} ({vn} {v:.3f}).",
                           "Sin mejora desde la época {e} ({vn} {v:.3f}).",
                           e=best[0], vn=_val_name(name), v=best[1])
    return Verdict(State.RUNNING_PLATEAU, "info", text, problems, *best_kw, eta)


def _loss_free(name: str, best: tuple[int, float] | None) -> int | None:
    """Best epoch of the selection metric, unless that metric is the loss itself (then a
    rising loss can never come with a better metric)."""
    return best[0] if best and name != "loss" else None


def _trend(n_points: int, k: int) -> str:
    """', improving over the last k epochs', said only when there is something before them."""
    span = min(k, n_points - 1)
    if span < 1:
        return ""
    if span == 1:
        return tr(", improving", ", mejorando")
    return tr(", improving over the last {n} epochs", ", mejorando en las últimas {n} épocas", n=span)


def _last_seen(snap: RunSnapshot) -> datetime | None:
    return _dt(snap.last_event_time) or _dt(snap.started_at)


def verdict(snapshot: RunSnapshot, now: datetime | float, *, stalled_after_s: float = 180,
            plateau_epochs: int = 3) -> Verdict:
    """Sums the run up. Order: ended (failed / finished) > stalled > no epochs > running."""
    v = _verdict(snapshot, now, stalled_after_s, plateau_epochs)
    return replace(v, levels=tuple(problem_levels(snapshot)[:len(v.problems)]),
                   loss_rise_from=loss_rise_from(snapshot))


def _verdict(snapshot: RunSnapshot, now: datetime | float, stalled_after_s: float,
             plateau_epochs: int) -> Verdict:
    now_dt = _dt(now)
    pts, name, higher = _series(snapshot)
    best = _best(pts, higher)
    problems = tuple(group_alerts(_with_rise_from(snapshot), snapshot.grad_clip, _loss_free(name, best)))
    if snapshot.ended:
        if snapshot.error or snapshot.end_status in ("failed", "interrupted"):
            return _failed(snapshot, problems, best)
        return _finished(snapshot, name, problems, best)
    last = _last_seen(snapshot)
    if last is not None and (now_dt - last).total_seconds() > stalled_after_s:
        return _stalled(last, now_dt, problems, best)
    if not snapshot.epochs:
        started = _dt(snapshot.started_at)
        if started is None:
            return Verdict(State.NO_DATA, "info", tr("No data yet.", "Aún no hay datos."))
        return Verdict(State.STARTING, "info",
                       tr("Started at {c}, first epoch not finished yet.",
                          "Iniciado a las {c}; la primera época aún no ha terminado.",
                          c=_clock(started)), problems)
    return _running(snapshot, now_dt, problems, plateau_epochs)


# ── Comparing two runs ────────────────────────────────────────────────────────

def compare_verdict(name_a: str, name_b: str, diff: float, ci_low: float, ci_high: float,
                    metric: str = "test QWK") -> str:
    """'A beats B on test QWK by +0.021 (95% CI +0.004 to +0.038)' or 'no significant
    difference'. ``diff`` is A minus B; the interval is significant when it excludes 0.
    ``metric`` is the phrase as it reads in the current language."""
    ci = tr("(95% CI {lo:+.3f} to {hi:+.3f})", "(IC del 95 %: {lo:+.3f} a {hi:+.3f})",
            lo=ci_low, hi=ci_high)
    if ci_low > 0:
        return tr("{a} beats {b} on {m} by {d:+.3f} {ci}",
                  "{a} supera a {b} en {m} por {d:+.3f} {ci}",
                  a=name_a, b=name_b, m=metric, d=diff, ci=ci)
    if ci_high < 0:
        return tr("{b} beats {a} on {m} by {d:+.3f} {ci}",
                  "{b} supera a {a} en {m} por {d:+.3f} {ci}",
                  a=name_a, b=name_b, m=metric, d=-diff, ci=ci)
    return tr("No significant difference between {a} and {b} on {m} "
              "({d:+.3f}, 95% CI {lo:+.3f} to {hi:+.3f})",
              "Sin diferencia significativa entre {a} y {b} en {m} ({d:+.3f}; IC del 95 %: "
              "{lo:+.3f} a {hi:+.3f})", a=name_a, b=name_b, m=metric, d=diff, lo=ci_low, hi=ci_high)
