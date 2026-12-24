"""Diagnóstico de un entrenamiento: preguntas concretas, cada una con su respuesta y qué hacer (puro: sin torch ni I/O).

El veredicto (``verdict.py``) resume el run en una frase. Aquí se contestan por separado las preguntas que uno se hace al
mirarlo: si le faltó entrenar, si memoriza, si fue estable, qué clase falla, si trabaja toda la red, si espera por los
datos y si aguanta en test. Quien llama rellena :class:`Facts` con lo que haya; la pregunta sin datos sale como
``unknown`` y dice qué haría falta.

Los umbrales salen de los 195 runs de ``logs/`` con cuatro épocas o más (24/12/2026): lo que separa lo corriente de lo
que merece mirarse, en puntos de la métrica principal (de 0 a 1). Son una guía, no una prueba estadística.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from src.i18n import tr

BAD, WARN, OK, UNKNOWN = "bad", "warn", "ok", "unknown"
_ORDER = (BAD, WARN, OK, UNKNOWN)

STILL_RISING = 0.005      # gained in the last 3 epochs, the best being the last one (one run in six)
FELL = 0.01               # lost between the best epoch and the last one, with the losses apart (one in eight)
SHAKY = 0.012             # typical jump from one epoch to the next in the second half (one in seven)
TEST_GAP = 0.02           # validation minus test (one in six of those evaluated)
WEAK_CLASS = 0.6          # the worst class against the mean of all (one in seven of PANDA, two in three of DermaMNIST)
DATA_WAIT = 0.3           # share of the time waiting for data; the one of the monitor's alert
MIN_EPOCHS = 4
FEW = 20                  # images of a class below which its share says little

# A collapse, as the alerts of the training see it (src/training/alerts.py).
UNIFORM, FOCUSED, FLAT_RANK, MIN_RANK_DIM, LASTS = 0.99, 0.9, 2.0, 16, 5

_SILENT = ("attention_uniform", "rank_collapse", "units_off")


@dataclass(frozen=True)
class Classes:
    """How the best model does on each class of validation. ``confusion[true][predicted]``, only with one class per image."""

    names: Sequence[str]
    recall: Sequence[float | None]
    support: Sequence[int] = ()             # images of each class, if known
    confusion: Sequence[Sequence[int]] = ()


@dataclass(frozen=True)
class Facts:
    metric_name: str
    epochs: Sequence[int] = ()
    metric: Sequence[float | None] = ()
    train_loss: Sequence[float | None] = ()
    val_loss: Sequence[float | None] = ()
    running: bool = False
    test: float | None = None
    alerts: Sequence[dict] = field(default_factory=tuple)
    grad_clip: float | None = None
    has_monitor: bool = False
    looked: frozenset[str] = frozenset()    # what was measured inside the network: "attention", "rank"
    one_class: bool = False                 # a class that an image has or not
    classes: Classes | None = None
    data_wait: float | None = None


@dataclass(frozen=True)
class Answer:
    topic: str                  # epochs | memory | stable | classes | network | speed | test
    level: str                  # bad | warn | ok | unknown
    question: str
    text: str
    advice: str = ""


def _f(x: float) -> str:
    return f"{x:.3f}"


def _pct(x: float) -> str:
    return f"{100 * x:.0f} %"


def _points(f: Facts) -> list[tuple[int, float]]:
    return [(e, v) for e, v in zip(f.epochs, f.metric, strict=True) if v is not None and np.isfinite(v)]


def _codes(f: Facts, *codes: str) -> list[dict]:
    return [a for a in f.alerts if a.get("code") in codes]


def _head_entropy(attention: dict) -> float | None:
    heads = [h for h in attention.get("entropy") or [] if h is not None and np.isfinite(h)]
    return float(np.mean(heads)) if heads else None


def _rank(module: dict) -> float | None:
    r = module.get("eff_rank")
    return float(r) if r is not None and np.isfinite(r) and module.get("rank_dim", 0) >= MIN_RANK_DIM else None


def _by_block(pairs: Iterable[tuple[str, float | None]]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for block, value in pairs:
        if value is not None:
            out.setdefault(block, []).append(value)
    return out


def inside(activations: Iterable[dict]) -> tuple[frozenset[str], list[dict]]:
    """What the ``activations`` events measured, and the blocks that ended collapsed, as alerts. The
    training warns by itself, but only since 1.19.0: this says the same of the runs from before."""
    events = list(activations)
    entropy = _by_block((a.get("id"), _head_entropy(a)) for ev in events for a in ev.get("attention") or [])
    rank = _by_block((m.get("id"), _rank(m)) for ev in events for m in ev.get("modules") or [])
    lost = [{"code": "attention_uniform", "group": k} for k, v in entropy.items()
            if len(v) > LASTS and min(v) < FOCUSED and min(v[-LASTS:]) > UNIFORM]
    lost += [{"code": "rank_collapse", "group": k} for k, v in rank.items() if len(v) >= LASTS and max(v[-LASTS:]) < FLAT_RANK]
    return frozenset(n for n, seen in (("attention", entropy), ("rank", rank)) if seen), lost


def _too_short() -> str:
    return tr("Too few epochs to tell: at least {n} are needed.", "Con tan pocas épocas no se puede saber: hacen falta al menos {n}.", n=MIN_EPOCHS)


def _epochs(f: Facts) -> Answer:
    ask = tr("Did it need more training?", "¿Le faltó entrenar?")
    pts = _points(f)
    if f.running:
        return Answer("epochs", UNKNOWN, ask, tr("It is still training.", "Sigue entrenando."))
    if len(pts) < MIN_EPOCHS:
        return Answer("epochs", UNKNOWN, ask, _too_short())
    best_epoch, best = max(pts, key=lambda p: (p[1], -p[0]))
    last = pts[-1][0]
    gained = best - max(v for _, v in pts[:-3])
    if best_epoch == last and gained >= STILL_RISING:
        return Answer("epochs", WARN, ask,
                      tr("Probably: its best epoch is the last one, {e}, and in the last three {m} still rose by {g}.",
                         "Probablemente sí: su mejor época es la última, la {e}, y en las tres finales {m} subió todavía {g}.",
                         e=last, m=f.metric_name, g=_f(gained)),
                      tr("Repeat it with more epochs.", "Repetirlo con más épocas."))
    if best_epoch == last:
        text = tr("No: its best epoch is the last one, {e}, but the last three added {g} of {m}.",
                  "No: su mejor época es la última, la {e}, pero las tres finales añadieron {g} de {m}.",
                  e=last, m=f.metric_name,
                  g=tr("only {g}", "solo {g}", g=_f(gained)) if gained >= 0.0005 else tr("less than 0.001", "menos de 0.001"))
    else:
        text = tr("No: its best epoch was {b} and the ones after it, up to {e}, did not improve it.",
                  "No: su mejor época fue la {b} y las siguientes, hasta la {e}, no la mejoraron.", b=best_epoch, e=last)
    return Answer("epochs", OK, ask, text)


def _memory(f: Facts) -> Answer:
    ask = tr("Does it learn by heart?", "¿Se aprende las imágenes de memoria?")
    pts = _points(f)
    losses = [(e, t, v) for e, t, v in zip(f.epochs, f.train_loss, f.val_loss, strict=True) if t is not None and v is not None and np.isfinite([t, v]).all()]
    if len(pts) < MIN_EPOCHS or len(losses) < MIN_EPOCHS:
        return Answer("memory", UNKNOWN, ask, _too_short())
    best_epoch, best = max(pts, key=lambda p: (p[1], -p[0]))
    fell = best - pts[-1][1]
    low_epoch, _, low = min(losses, key=lambda x: x[2])
    _, train_end, val_end = losses[-1]
    train_low = next(t for e, t, _ in losses if e == low_epoch)
    apart = val_end > 1.1 * low and train_end < train_low          # the two losses went separate ways
    if apart and fell >= FELL and f.running:
        return Answer("memory", WARN, ask,
                      tr("For now, yes: since epoch {b} it keeps improving on the training images, but {m} on validation has fallen by {d}. "
                         "The weights kept are those of epoch {b}.",
                         "De momento sí: desde la época {b} sigue mejorando con las imágenes de entrenamiento, pero {m} en validación ha bajado {d}. "
                         "Los pesos guardados son los de la época {b}.", b=best_epoch, m=f.metric_name, d=_f(fell)),
                      tr("If it does not recover in a few epochs, it can be stopped.", "Si no se recupera en unas épocas, se puede parar."))
    if apart and fell >= FELL:
        return Answer("memory", WARN, ask,
                      tr("Yes, at the end: from epoch {b} on it kept improving on the training images, but {m} on validation fell by {d}. "
                         "The weights kept are those of epoch {b}, before that.",
                         "Sí, al final: desde la época {b} siguió mejorando con las imágenes de entrenamiento, pero {m} en validación bajó {d}. "
                         "Los pesos guardados son los de la época {b}, antes de eso.", b=best_epoch, m=f.metric_name, d=_f(fell)),
                      tr("Fewer epochs are enough. To go further: more images, or stronger augmentation, dropout or weight decay.",
                         "Bastan menos épocas. Para llegar más lejos: más imágenes, o más aumento de datos, dropout o weight decay."))
    if apart:
        return Answer("memory", OK, ask,
                      tr("It begins to: the validation loss rises since epoch {e}, so it is too sure when it is wrong, but {m} does not suffer.",
                         "Empieza: la pérdida de validación sube desde la época {e}, así que se equivoca con demasiada seguridad, pero {m} no lo nota.",
                         e=low_epoch, m=f.metric_name))
    return Answer("memory", OK, ask, tr("No sign of it: what it learns in training also works on validation.",
                                        "No hay señales: lo que aprende en entrenamiento le sirve también en validación."))


def _lost(losses: Sequence[float | None]) -> bool:
    """The loss had a value and in the last epoch it no longer does: it is not a number."""
    known = [v is not None and bool(np.isfinite(v)) for v in losses]
    return any(known) and not known[-1]


def _stable(f: Facts) -> Answer:
    ask = tr("Was the training stable?", "¿Fue estable el entrenamiento?")
    if _codes(f, "nan_loss") or _lost(f.train_loss) or _lost(f.val_loss):
        return Answer("stable", BAD, ask, tr("No: the loss stopped being a number, so from then on it learnt nothing.",
                                             "No: la pérdida dejó de ser un número, así que desde ahí no aprendió nada."),
                      tr("A lower learning rate, clip the gradient (training.grad_clip) or full precision.",
                         "Un learning rate más bajo, recortar el gradiente (training.grad_clip) o precisión completa."))
    if (spikes := _codes(f, "grad_explosion")) and not f.grad_clip:
        return Answer("stable", WARN, ask, tr("Not quite: the gradient shot up {n} times and nothing held it.",
                                              "No del todo: el gradiente se disparó {n} veces y nada lo frenaba.", n=len(spikes)),
                      tr("Clip the gradient: training.grad_clip: 1.0.", "Recortar el gradiente: training.grad_clip: 1.0."))
    values = [v for _, v in _points(f)]
    if len(values) < MIN_EPOCHS:
        return Answer("stable", UNKNOWN, ask, _too_short())
    jump = float(np.median(np.abs(np.diff(values[len(values) // 2:]))))
    if jump >= SHAKY:
        return Answer("stable", WARN, ask,
                      tr("It wavers: in the second half {m} changes by about {d} from one epoch to the next. A difference as small as that "
                         "between two runs says nothing.",
                         "Oscila: en la segunda mitad {m} cambia unos {d} de una época a la siguiente. Una diferencia así entre dos runs "
                         "no dice nada.", m=f.metric_name, d=_f(jump)),
                      tr("A lower learning rate, or EMA (training.ema_decay). To compare, several seeds.",
                         "Un learning rate más bajo, o EMA (training.ema_decay). Para comparar, varias semillas."))
    if jump < 0.001:
        return Answer("stable", OK, ask, tr("Yes: in the second half {m} hardly changes from one epoch to the next.",
                                            "Sí: en la segunda mitad {m} apenas cambia de una época a la siguiente.", m=f.metric_name))
    return Answer("stable", OK, ask, tr("Yes: in the second half {m} changes by about {d} from one epoch to the next.",
                                        "Sí: en la segunda mitad {m} cambia unos {d} de una época a la siguiente.", m=f.metric_name, d=_f(jump)))


def _worst(c: Classes, i: int, worst: float) -> str:
    """'The one it recognises least is ISUP 3: 41 % of its 201 images. It mostly takes them for ISUP 2 (60).'"""
    if not c.support:
        return tr("The one it recognises least is {c}: {p} of its images.", "La que menos reconoce es {c}: el {p} de sus imágenes.",
                  c=c.names[i], p=_pct(worst))
    said = tr("The one it recognises least is {c}: {p} of its {n} images.", "La que menos reconoce es {c}: el {p} de sus {n} imágenes.",
              c=c.names[i], p=_pct(worst), n=c.support[i])
    most, j = max(((k, j) for j, k in enumerate(c.confusion[i]) if j != i), default=(0, 0)) if c.confusion else (0, 0)
    if most:
        said += " " + tr("It mostly takes them for {c} ({n}).", "Sobre todo las toma por {c} ({n}).", c=c.names[j], n=most)
    return said


def _left_out(c: Classes) -> str:
    """The classes that are not judged, said apart: never recognised and without a count, or with few images."""
    said = ""
    never = 0 if c.support else sum(r == 0 for r in c.recall)
    if never:
        said += " " + (tr("Besides, one is never recognised, or has no images.", "Además, hay una que no reconoce nunca o que no tiene imágenes.") if never == 1 else
                       tr("Besides, {n} are never recognised, or have no images.", "Además, hay {n} que no reconoce nunca o que no tienen imágenes.", n=never))
    few = sum(0 < n < FEW for n in c.support)
    if few:
        said += " " + (tr("One class with fewer than {f} images is left out.", "No se cuenta una clase con menos de {f} imágenes.", f=FEW) if few == 1 else
                       tr("The {n} classes with fewer than {f} images are left out.", "No se cuentan las {n} clases con menos de {f} imágenes.", n=few, f=FEW))
    return said


def _classes(f: Facts) -> Answer:
    ask = tr("Does it fail at any class?", "¿Falla con alguna clase?")
    if f.one_class:
        return Answer("classes", UNKNOWN, ask, tr("It only tells one class: what it gets right and wrong is in Errors.",
                                                  "Solo distingue una clase: sus aciertos y fallos están en Errores."))
    c = f.classes
    # Without knowing how many images there are, a class never recognised may just have none.
    told = [] if c is None else [(r, i) for i, r in enumerate(c.recall) if r is not None and (c.support[i] >= FEW if c.support else r > 0)]
    if c is None or len(told) < 2:
        return Answer("classes", UNKNOWN, ask,
                      tr("The result of each class was not saved, or there are too few images of each.",
                         "No se guardó el resultado de cada clase, o hay muy pocas imágenes de cada una."),
                      "" if f.has_monitor else tr("Train with --monitor.", "Entrenar con --monitor."))
    (worst, i), mean = min(told), float(np.mean([r for r, _ in told]))
    said = _worst(c, i, worst) + _left_out(c)
    if worst >= WEAK_CLASS * mean:
        return Answer("classes", OK, ask, said + " " + tr("The mean is {p}: none is far below.", "La media es el {p}: ninguna queda muy por debajo.", p=_pct(mean)))
    said += " " + tr("The mean is {p}.", "La media es el {p}.", p=_pct(mean))
    if c.support and c.support[i] < 0.5 * float(np.mean(c.support)):
        advice = tr("It is one of those with the fewest images: more of that class would help most.",
                    "Es de las que menos imágenes tienen: lo que más ayudaría es tener más de esa clase.")
    else:
        advice = tr("Look at the ones it gets wrong: they may look like another class, or be badly labelled.",
                    "Conviene mirar las que falla: pueden parecerse a otra clase o estar mal etiquetadas.")
    return Answer("classes", WARN, ask, said, advice)


def _network(f: Facts) -> Answer:
    ask = tr("Does all of the network work?", "¿Trabaja toda la red?")
    silent = _codes(f, *_SILENT)
    if not f.looked and not silent:
        return Answer("network", UNKNOWN, ask, tr("It was not measured in this run.", "En este run no se midió."),
                      "" if f.has_monitor else tr("Train with --monitor.", "Entrenar con --monitor."))
    if silent:
        parts = len({a.get("group") for a in silent})
        return Answer("network", WARN, ask,
                      tr("Not all: {n} parts of it stopped telling one piece of the image from another, or went silent.",
                         "No toda: {n} partes dejaron de distinguir un trozo de la imagen de otro, o se apagaron.", n=parts) if parts > 1 else
                      tr("Not all: one part of it stopped telling one piece of the image from another, or went silent.",
                         "No toda: una parte dejó de distinguir un trozo de la imagen de otro, o se apagó."),
                      tr("A lower learning rate, a longer warm-up, or a smaller network.", "Un learning rate más bajo, más warmup o una red más pequeña."))
    if "attention" in f.looked:
        text = tr("Yes, as far as was measured: the attention of every block keeps telling some pieces of the image from others.",
                  "Sí, en lo que se midió: la atención de cada bloque sigue distinguiendo unos trozos de la imagen de otros.")
    else:
        text = tr("Yes, as far as was measured: every block keeps giving different values to different pieces of the image.",
                  "Sí, en lo que se midió: cada bloque sigue dando valores distintos a trozos distintos de la imagen.")
    return Answer("network", OK, ask, text)


def _speed(f: Facts) -> Answer:
    ask = tr("Does the GPU wait for the data?", "¿Espera la GPU por los datos?")
    if f.data_wait is None:
        return Answer("speed", UNKNOWN, ask, tr("It was not measured.", "No se midió."),
                      tr("Train with --monitor or --layers batch-monitor.", "Entrenar con --monitor o --layers batch-monitor."))
    if f.data_wait >= DATA_WAIT:
        return Answer("speed", WARN, ask, tr("Yes: {p} of the time goes in waiting for images.", "Sí: el {p} del tiempo se va en esperar imágenes.", p=_pct(f.data_wait)),
                      tr("More processes reading (data.num_workers), a faster disk or smaller images.",
                         "Más procesos leyendo (data.num_workers), un disco más rápido o imágenes más pequeñas."))
    if f.data_wait < 0.01:
        return Answer("speed", OK, ask, tr("No: the images always arrive on time.", "No: las imágenes llegan siempre a tiempo."))
    return Answer("speed", OK, ask, tr("No: only {p} of the time goes in waiting for images.", "No: solo el {p} del tiempo se va en esperar imágenes.", p=_pct(f.data_wait)))


def _test(f: Facts) -> Answer:
    ask = tr("Does it hold up with new images?", "¿Aguanta con imágenes nuevas?")
    values = [v for _, v in _points(f)]
    if f.running or f.test is None or not values:
        return Answer("test", UNKNOWN, ask,
                      tr("It was not evaluated on test. The figure of validation is a little optimistic: it was used to choose the epoch.",
                         "No se evaluó en test. La cifra de validación es algo optimista: con ella se eligió la época."),
                      "" if f.running else tr("Evaluate it: paravit eval.", "Evaluarlo: paravit eval."))
    best = max(values)
    figures = tr("{m} is {v} on validation and {t} on test.", "{m} es {v} en validación y {t} en test.", m=f.metric_name, v=_f(best), t=_f(f.test))
    if best - f.test >= TEST_GAP:
        return Answer("test", WARN, ask, tr("Somewhat worse.", "Algo peor.") + " " + figures,
                      tr("Trust the figure of test. If the two sets come from different places, that may be why.",
                         "La cifra que vale es la de test. Si los dos conjuntos vienen de sitios distintos, puede ser por eso."))
    return Answer("test", OK, ask, tr("Yes.", "Sí.") + " " + figures)


def diagnose(facts: Facts) -> list[Answer]:
    """The answers, the ones to look at first."""
    answers = [ask(facts) for ask in (_stable, _epochs, _memory, _classes, _network, _test, _speed)]
    return sorted(answers, key=lambda a: _ORDER.index(a.level))
