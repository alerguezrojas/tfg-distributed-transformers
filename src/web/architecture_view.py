"""Architecture view — the formal figure of the network, coloured by what each part is doing.

Pure helpers (no Streamlit, no torch) for the Inspector's "Architecture" sub-view. They read
the ``architecture`` event (the formal ``spec`` of the network and the chain of nodes with
parts; the figure itself is ``arch_figure.py``), the ``activations``
events (activation RMS, activation-gradient RMS, relative update and attention entropy of one
batch every N) and the ``layers`` events (weight-gradient norm and update ratio per node), all
written by the trainer (docs/inspeccion.md).
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from src.i18n import cat, pct, tr

#: Metrics a node can be coloured by: key → (label, source event, log scale).
NODE_METRICS: dict[str, tuple[str, str, bool]] = {
    "act_rms": ("Activation RMS", "activations", True),
    "grad_rms": ("Activation-gradient RMS", "activations", True),
    "rel_update": ("Residual update ‖out − in‖ / ‖in‖", "activations", True),
    "eff_rank_frac": ("Effective rank / min(tokens, channels), 0-1", "activations", False),
    "eff_rank": ("Effective rank of the output (tokens × channels)", "activations", True),
    "entropy": ("Attention entropy (mean of heads, 0-1)", "activations", False),
    "update_ratio": ("Weight update / weight", "layers", True),
    "grad_norm": ("Weight-gradient norm", "layers", True),
}
_NODE_LABEL_ES = {
    "Activation RMS": "RMS de las activaciones",
    "Activation-gradient RMS": "RMS del gradiente de las activaciones",
    "Residual update ‖out − in‖ / ‖in‖": "Actualización residual ‖sal − ent‖ / ‖ent‖",
    "Effective rank / min(tokens, channels), 0-1": "Rango efectivo / min(tokens, canales), 0-1",
    "Effective rank of the output (tokens × channels)": "Rango efectivo de la salida (tokens × canales)",
    "Attention entropy (mean of heads, 0-1)": "Entropía de la atención (media de las cabezas, 0-1)",
    "Weight update / weight": "Actualización de los pesos / pesos",
    "Weight-gradient norm": "Norma del gradiente de los pesos",
}


def node_label(key: str) -> str:
    """Label of a node metric in the language of the request."""
    return cat(NODE_METRICS[key][0], _NODE_LABEL_ES)


KIND_LABEL = {"embed": "Embedding", "block": "Block", "stage": "Stage", "norm": "Norm",
              "head": "Head", "token": "Token"}
_KIND_LABEL_ES = {"Block": "Bloque", "Stage": "Etapa", "Norm": "Normalización", "Head": "Cabeza"}
#: Metrics whose colour scale is fixed to [0, 1] (the others use the range of the sample).
UNIT_METRICS = ("entropy", "eff_rank_frac")

# Thresholds of the automatic reading (diagnose).
ENTROPY_COLLAPSE = 0.15       # mean normalised entropy below: heads look at ~one token
ENTROPY_UNIFORM = 0.97        # above in every block: attention not yet selective
VANISHING_RATIO = 100.0       # activation-gradient RMS first-vs-last block
SIMILAR_RATIO = 10.0          # up to this factor the gradient "has a similar size" in every block
RANK_COLLAPSE = 0.05          # effective-rank fraction below: the tokens span ~one direction
# Row for the parameters that no stage holds (``complete_spec``).
_OTHER, _OTHER_WHAT = "Other", "Parameters outside the stages above"
DEAD_UPDATE = 1e-3            # relative update below: the block barely changes its input


def _num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else math.nan


def _finite(v: Any) -> float:
    x = _num(v)
    return x if math.isfinite(x) else 0.0


def short(node_id: str) -> str:
    """``backbone.blocks.3`` → ``blocks.3`` (the backbone prefix carries no information)."""
    return node_id[len("backbone."):] if node_id.startswith("backbone.") else node_id


def _dicts(items: Any) -> list[dict[str, Any]]:
    """The dict items of a list field of an event (anything else is ignored: events written by
    another version, or damaged, must not break the page)."""
    return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []


def _with_id(items: Any) -> list[dict[str, Any]]:
    return [x for x in _dicts(items) if isinstance(x.get("id"), str) and x["id"]]


def drawable_nodes(arch: dict[str, Any]) -> list[dict[str, Any]]:
    """The nodes to draw, in order. Bare parameters (cls token, position embedding) are not
    boxes of their own: they are listed on the first embedding node (``tokens``)."""
    nodes = _with_id(arch.get("nodes") if isinstance(arch, dict) else None)
    tokens = [short(n["id"]) for n in nodes if n.get("kind") == "token"]
    out = [{**n, "parts": _with_id(n.get("parts"))} for n in nodes if n.get("kind") != "token"]
    for n in out:
        if n.get("kind") == "embed":
            n["tokens"] = tokens
            break
    return out


def fmt_params(n: Any) -> str:
    n = int(_num(n)) if math.isfinite(_num(n)) else 0
    if n >= 1e6:
        return f"{n / 1e6:.2f} M"
    if n >= 1e3:
        return f"{n / 1e3:.1f} k"
    return str(n)


def spec_of(arch: dict[str, Any] | None) -> dict[str, Any] | None:
    """The formal specification of an ``architecture`` event, or None when the run predates it
    (or building it failed): a dict with a family and a list of table rows."""
    spec = arch.get("spec") if isinstance(arch, dict) else None
    ok = isinstance(spec, dict) and isinstance(spec.get("family"), str) \
        and isinstance(spec.get("table"), list)
    return complete_spec(spec) if ok else None


def block_count(spec: dict[str, Any]) -> int:
    """Blocks of the stack whose parts colour the block detail (ViT: one attention and one MLP
    per block); 0 when the detail has no per-block values."""
    detail = spec.get("detail") if isinstance(spec, dict) else None
    cols = _dicts(detail.get("columns")) if isinstance(detail, dict) else []
    return max((len(o.get("ids") or []) for c in cols for o in _dicts(c.get("ops"))), default=0)


def complete_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """``spec`` with its parameter counts made to add up to the model total (a copy).

    Runs recorded before the token parameters were counted wrote 0 for them, and the final norm
    (a node of the spec) had no row of its own. The difference between ``spec["params"]`` and the
    rows is split: the final norm gets its row (its parameters are in the node), the rest goes to
    the ``Tokens`` row and node, or to an ``Other`` row when there is no such row. A spec that
    already adds up is returned unchanged."""
    rows = [dict(r) for r in _dicts(spec.get("table"))]
    total = spec.get("params")
    if not (isinstance(total, (int, float)) and rows):
        return spec
    rest = int(total) - sum(int(_finite(r.get("params"))) for r in rows)
    if rest <= 0:
        return spec
    nodes = [dict(n) for n in _dicts(spec.get("nodes"))]
    norm = next((n for n in nodes if n.get("kind") == "norm" and _finite(n.get("params")) > 0), None)
    if norm is not None and int(norm["params"]) <= rest:
        at = next((i for i, r in enumerate(rows) if r.get("stage") == "Head"), len(rows))
        lines = norm.get("lines") or []
        rows.insert(at, {"stage": "Final norm", "operator": lines[0] if lines else "norm",
                         "shape": None, "blocks": None, "params": int(norm["params"]),
                         "ids": norm.get("ids") or []})
        rest -= int(norm["params"])
    tokens = next((r for r in rows if r.get("stage") == "Tokens" and not r.get("params")), None)
    if rest > 0 and tokens is not None:
        tokens["params"] = rest
        for n in nodes:
            if n.get("key") == "tokens" and not n.get("params"):
                n["params"] = rest
    elif rest > 0:
        rows.append({"stage": _OTHER, "operator": _OTHER_WHAT,
                     "shape": None, "blocks": None, "params": rest})
    return {**spec, "table": rows, "nodes": nodes or spec.get("nodes")}


def stage_rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """The by-stage table under the figure: stage, operator, measured output shape, blocks,
    parameters (``Stage`` is the row label of the spec). The rows add up to the model total
    (see :func:`complete_spec`)."""
    def text(v: Any) -> Any:
        if v == _OTHER:
            return tr(_OTHER, "Resto")
        if v == _OTHER_WHAT:
            return tr(_OTHER_WHAT, "Parámetros fuera de las etapas de arriba")
        return short(v) if isinstance(v, str) else v

    return [{tr("Stage", "Etapa"): text(r.get("stage")), tr("Operator", "Operador"): text(r.get("operator")),
             tr("Output shape", "Forma de salida"): r.get("shape") or "-",
             tr("Blocks", "Bloques"): "" if r.get("blocks") is None else str(r["blocks"]),
             tr("Parameters", "Parámetros"): fmt_params(r.get("params"))}
            for r in _dicts(complete_spec(spec).get("table"))]


def generic_rows(arch: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The generic table of the ``nodes`` (runs without ``spec``): module, class, kind, output
    shape per image and parameters."""
    rows = []
    for n in drawable_nodes(arch if isinstance(arch, dict) else {}):
        shape = n.get("shape")
        kind = KIND_LABEL.get(n.get("kind"), n.get("kind"))
        rows.append({tr("Module", "Módulo"): short(n["id"]), tr("Class", "Clase"): n.get("cls"),
                     tr("Kind", "Tipo"): cat(kind, _KIND_LABEL_ES) if isinstance(kind, str) else kind,
                     tr("Output shape", "Forma de salida"): " × ".join(str(v) for v in shape)
                     if isinstance(shape, list) and shape else "-",
                     tr("Parameters", "Parámetros"): fmt_params(n.get("params"))})
    return rows


def samples(activations: Sequence[dict[str, Any]]) -> list[tuple[int, int]]:
    """``(epoch, batch)`` of each ``activations`` event, in order."""
    return [(int(_num(e.get("epoch"))) if math.isfinite(_num(e.get("epoch"))) else 0,
             int(_num(e.get("batch"))) if math.isfinite(_num(e.get("batch"))) else 0)
            for e in activations]


def nearest_layers(layers: Iterable[dict[str, Any]], epoch: int, batch: int
                   ) -> dict[str, Any] | None:
    """The latest ``layers`` event at or before ``(epoch, batch)`` (they are emitted every
    ``log_every`` batches; the activations of the next batch follow each of them)."""
    best = None
    for e in layers:
        key = (_num(e.get("epoch")), _num(e.get("batch")))
        if key <= (epoch, batch) and (best is None or key >= best[0]):
            best = (key, e)
    return best[1] if best else None


def values(metric: str, act: dict[str, Any] | None, layers_ev: dict[str, Any] | None
           ) -> dict[str, float]:
    """``id → value`` of ``metric`` for nodes and parts at one sample. ``entropy`` is the mean
    over heads; the weight statistics come from the ``layers`` event (nodes only)."""
    out: dict[str, float] = {}
    act = act if isinstance(act, dict) else {}
    layers_ev = layers_ev if isinstance(layers_ev, dict) else {}
    if metric == "entropy":
        for a in _with_id(act.get("attention")):
            raw = a.get("entropy")
            ent = [_num(v) for v in raw] if isinstance(raw, list) else []
            ent = [v for v in ent if math.isfinite(v)]
            if ent:
                out[a["id"]] = float(np.mean(ent))
    elif NODE_METRICS.get(metric, ("", ""))[1] == "layers":
        for g in _dicts(layers_ev.get("groups")):
            v = _num(g.get(metric))
            if isinstance(g.get("name"), str) and math.isfinite(v):
                out[g["name"]] = v
    else:
        for m in _with_id(act.get("modules")):
            v = _num(m.get(metric))
            if math.isfinite(v):
                out[m["id"]] = v
    return out


def color_range(vals: Iterable[float], log: bool) -> tuple[float, float]:
    """(lo, hi) of the colour scale on the (log10) values; a flat series gets a unit span."""
    v = np.array([x for x in vals if math.isfinite(x) and (x > 0 or not log)], float)
    if v.size == 0:
        return (0.0, 1.0)
    v = np.log10(v) if log else v
    lo, hi = float(v.min()), float(v.max())
    return (lo - 0.5, hi + 0.5) if hi - lo < 1e-9 else (lo, hi)


def scaled(value: float, log: bool, lo: float, hi: float) -> float | None:
    """Position of ``value`` in [0, 1] on the colour scale (None: no value)."""
    if not math.isfinite(value) or (log and value <= 0):
        return None
    v = math.log10(value) if log else value
    return min(max((v - lo) / (hi - lo), 0.0), 1.0)


def as_layer_events(activations: Iterable[dict[str, Any]], metric: str,
                    nodes_only: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """``activations`` events in the shape of ``layers`` events (``groups`` of
    ``{name, metric}``), so the group × time heatmap (``layer_matrix``) draws them too."""
    keep = set(nodes_only) if nodes_only is not None else None
    out = []
    for e in activations:
        groups = [{"name": n, metric: v} for n, v in values(metric, e, None).items()
                  if keep is None or n in keep]
        out.append({"epoch": e.get("epoch"), "batch": e.get("batch"), "groups": groups})
    return out


def entropy_matrix(act: dict[str, Any] | None) -> tuple[list[str], np.ndarray]:
    """Blocks × heads attention entropy at one sample (NaN-padded)."""
    act = act if isinstance(act, dict) else {}
    rows = [(a["id"], [_num(v) for v in a["entropy"]])
            for a in _with_id(act.get("attention")) if isinstance(a.get("entropy"), list)
            and a["entropy"]]
    if not rows:
        return [], np.empty((0, 0))
    width = max(len(r) for _, r in rows)
    z = np.full((len(rows), width), np.nan)
    for i, (_, r) in enumerate(rows):
        z[i, :len(r)] = r
    return [short(i) for i, _ in rows], z


def diagnose(arch: dict[str, Any] | None, act: dict[str, Any] | None,
             layers_ev: dict[str, Any] | None = None) -> list[tuple[str, str]]:
    """Plain-language reading of one sample: ``(level, message)`` with level ``ok``,
    ``info`` or ``warn``. Rules of thumb, not proofs (thresholds above)."""
    if not arch or not act:
        return []
    order = [n["id"] for n in drawable_nodes(arch) if n.get("kind") in ("block", "stage")]
    found: list[tuple[str, str]] = []
    grad = values("grad_rms", act, None)
    g = [grad[i] for i in order if grad.get(i, 0) > 0]
    if len(g) >= 2:
        ratio = g[-1] / g[0]
        if ratio > VANISHING_RATIO:
            found.append(("warn", tr(
                "The gradient reaching the first block is {r:.0f}× smaller than at the last one: "
                "early blocks learn slowly (vanishing gradient).",
                "El gradiente que llega al primer bloque es {r:.0f} veces menor que en el último: "
                "los primeros bloques aprenden despacio (gradiente que se desvanece).", r=ratio)))
        elif ratio < 1 / VANISHING_RATIO:
            found.append(("warn", tr(
                "The gradient grows {r:.0f}× from the last block to the first: check the learning "
                "rate and normalisation.",
                "El gradiente crece {r:.0f} veces del último bloque al primero: conviene revisar "
                "el learning rate y la normalización.", r=1 / ratio)))
        elif ratio > SIMILAR_RATIO:
            found.append(("info", tr(
                "The gradient reaching the first block is {r:.0f}× smaller than at the last one: "
                "within two orders of magnitude, so not a vanishing gradient, but early blocks get "
                "less.",
                "El gradiente que llega al primer bloque es {r:.0f} veces menor que en el último: "
                "dentro de dos órdenes de magnitud, así que no es un gradiente que se desvanece, "
                "pero los primeros bloques reciben menos.", r=ratio)))
        elif ratio < 1 / SIMILAR_RATIO:
            found.append(("info", tr(
                "The gradient grows {r:.0f}× from the last block to the first: within two orders "
                "of magnitude, so not an explosion, but early blocks get more.",
                "El gradiente crece {r:.0f} veces del último bloque al primero: dentro de dos "
                "órdenes de magnitud, así que no es una explosión, pero los primeros bloques "
                "reciben más.", r=1 / ratio)))
        else:
            found.append(("ok", tr(
                "The gradient reaches every block with a similar size (within 10×; last/first = "
                "{r:.2g}).",
                "El gradiente llega a todos los bloques con un tamaño parecido (dentro de un "
                "factor 10; último/primero = {r:.2g}).", r=ratio)))
    upd = values("rel_update", act, None)
    idle = [short(i) for i in order if i in upd and upd[i] < DEAD_UPDATE]
    if idle:
        found.append(("info", tr(
            "{n} block(s) barely change their input (‖Δx‖/‖x‖ < {d:g}): {names}{more}. Normal "
            "right after a zero-initialised residual branch; suspicious late in training.",
            "{n} bloque(s) apenas cambian su entrada (‖Δx‖/‖x‖ < {d:g}): {names}{more}. Es "
            "normal justo después de una rama residual inicializada a cero; sospechoso al final "
            "del entrenamiento.", n=len(idle), d=DEAD_UPDATE, names=", ".join(idle[:6]),
            more="…" if len(idle) > 6 else "")))
    ent = values("entropy", act, None)
    if ent:
        low = [short(i) for i, v in ent.items() if v < ENTROPY_COLLAPSE]
        if low:
            found.append(("warn", tr(
                "Attention collapse in {names}: the heads attend to almost a single token.",
                "Colapso de la atención en {names}: las cabezas miran a casi un solo token.",
                names=", ".join(low[:6]))))
        if all(v > ENTROPY_UNIFORM for v in ent.values()):
            found.append(("info", tr(
                "Attention is still almost uniform in every block (not yet selective).",
                "La atención sigue siendo casi uniforme en todos los bloques (aún no es "
                "selectiva).")))
        elif not low:
            lo_id = min(ent, key=ent.get)
            found.append(("ok", tr(
                "Attention is selective without collapsing (lowest mean entropy {v:.2f} in "
                "{name}, at this sample).",
                "La atención es selectiva sin colapsar (entropía media más baja {v:.2f} en "
                "{name}, en esta muestra).", v=ent[lo_id], name=short(lo_id))))
    rank = values("eff_rank_frac", act, None)
    rank = {i: rank[i] for i in order if i in rank}
    if rank:
        low = [short(i) for i, v in rank.items() if v < RANK_COLLAPSE]
        if low:
            found.append(("warn", tr(
                "Rank collapse in {names}: the output tokens span under {p} of the possible "
                "dimensions (effective rank, a rule of thumb).",
                "Colapso de rango en {names}: los tokens de salida ocupan menos del {p} de las "
                "dimensiones posibles (rango efectivo, una regla empírica).",
                names=", ".join(low[:6]), p=pct(f"{100 * RANK_COLLAPSE:.0f}"))))
        else:
            lo_id = min(rank, key=rank.get)
            found.append(("ok", tr(
                "No rank collapse: every block keeps its tokens diverse (lowest effective-rank "
                "fraction {v:.2f} in {name}, at this sample).",
                "Sin colapso de rango: todos los bloques mantienen sus tokens diversos (fracción "
                "de rango efectivo más baja {v:.2f} en {name}, en esta muestra).",
                v=rank[lo_id], name=short(lo_id))))
    ratios = values("update_ratio", None, layers_ev)
    off = [short(i) for i, v in ratios.items() if v > 0.1 or v < 1e-7]
    if off:
        found.append(("warn", tr(
            "Weight update ratio outside [1e-7, 0.1] in {names}.",
            "Ratio actualización/peso fuera de [1e-7, 0.1] en {names}.", names=", ".join(off[:6]))))
    return found
