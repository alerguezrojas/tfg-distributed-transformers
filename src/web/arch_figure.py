"""Formal architecture figure: ``arch_spec`` dict → SVG string.

Pure (no Streamlit, no torch). The drawing follows the figures of the original papers
(docs/inspeccion.md): ViT (Dosovitskiy et al. 2021, Fig. 1), Swin (Liu et al. 2021, Fig. 3),
ConvNeXt (Liu et al. 2022), ResNet (He et al. 2016, Table 1) and EfficientNet (Tan and Le 2019,
Table 1), each with the detail of its block. Every label and number comes from the spec, which is
read from the instantiated model (``src/models/arch_spec.py``); an unknown family is only a
table. Plain look: transparent background, thin strokes in the text colour, muted fills per
kind of operation, no shadows.

Live mode: ``render_svg(spec, values)`` takes ``{module id: value}`` (a metric of the
architecture monitor) and colours stages and blocks with a sequential scale; a stack "× L" gets a
strip of L cells, one per block.
"""
from __future__ import annotations

import math
import re
from xml.sax.saxutils import escape

from src.models.arch_format import fmt_shape
from src.web.architecture_view import color_range, fmt_params, scaled
from src.web.i18n import tr


def _attr(s: str) -> str:
    """Text for an attribute value in double quotes (``escape`` leaves quotes alone)."""
    return escape(s, {'"': "&quot;", "'": "&#39;"})


MAX_WIDTH = 1100
_FONT = "-apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FAMILY_LABEL = {"vit": "Vision Transformer", "swin": "Swin Transformer",
                "swinv2": "Swin Transformer V2", "convnext": "ConvNeXt", "resnet": "ResNet",
                "efficientnet": "EfficientNet", "other": "Unrecognised architecture"}

#: Muted fill per kind of operation (drawn at low opacity, so it works on light and dark).
KIND_COLOR = {
    "attn": "#8E6BB8", "mlp": "#D69A3C", "norm": "#6F8A9E", "conv": "#4C86C6",
    "embed": "#3F9C8F", "block": "#7E8794", "head": "#79A24F", "act": "#C26A6A",
    "se": "#A99A3B", "scale": "#7E8794", "input": "#7E8794",
}
KIND_NAME = {"attn": "Attention", "mlp": "MLP / feed-forward", "norm": "Normalisation",
             "conv": "Convolution", "embed": "Embedding / stem", "block": "Stack of blocks",
             "head": "Classification head", "act": "Activation", "se": "Squeeze-and-Excitation"}
_FLOW_KIND = {"input": "input", "embed": "embed", "tokens": "embed", "stack": "block",
              "stage": "block", "norm": "norm", "head": "head"}
_VIRIDIS = ["#440154", "#482878", "#3E4989", "#31688E", "#26828E", "#1F9E89", "#35B779",
            "#6ECE58", "#B5DE2B", "#FDE725"]
# Secuencial de un solo tono (azul claro a oscuro) de la web v2; "blue-dark" es la misma rampa
# invertida, para que en fondo oscuro "más" sea más luminoso.
_BLUE = ["#CCE3FD", "#9DC8F7", "#6AABF1", "#338CED", "#2370CD", "#1757AC", "#0E3D7E"]
PALETTES = {"viridis": _VIRIDIS, "blue": _BLUE, "blue-dark": _BLUE[::-1]}
_NO_DATA = "#8A9099"
_FILL_OPACITY = 0.20


def caption(arch: dict, spec: dict | None) -> str:
    """One line under the figure: model, family, trainable parameters and input size."""
    total = sum(int(n.get("params") or 0) for n in arch.get("nodes") or [])
    fam = FAMILY_LABEL.get(spec["family"], tr("model", "modelo")) if spec else tr("model", "modelo")
    text = (tr("{m}, {fam}, {n} trainable parameters", "{m}, {fam}, {n} parámetros entrenables",
               m=arch.get("model") or tr("Model", "Modelo"), fam=fam, n=fmt_params(total))
            + (tr(", input {s} px", ", entrada de {s} px", s=arch["img_size"])
               if arch.get("img_size") else ""))
    if spec:
        text += tr(". The figure follows the paper of the family and is read off the real model. "
                   "The colour is the metric at the chosen sample.",
                   ". La figura sigue el artículo de la familia y se lee del modelo real. El "
                   "color es la métrica en la muestra elegida.")
    return text


def ramp(t: float, stops: list[str]) -> str:
    """Colour at ``t`` in [0, 1] of a scale given by its ``stops`` (linear between them)."""
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    a, b = stops[i], stops[i + 1]
    f = t - i
    return "#" + "".join(f"{round(int(a[k:k + 2], 16) * (1 - f) + int(b[k:k + 2], 16) * f):02X}"
                         for k in (1, 3, 5))


def viridis(t: float) -> str:
    """Colour of the viridis scale at ``t`` in [0, 1] (linear between ten stops)."""
    return ramp(t, _VIRIDIS)


def _ink_on(fill: str) -> str:
    r, g, b = (int(fill[i:i + 2], 16) for i in (1, 3, 5))
    return "#111111" if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "#FFFFFF"


def _tw(text: str, size: float) -> float:
    """Estimated width of ``text`` in a sans font (no font metrics available here)."""
    return len(text) * size * 0.56


_GLUE = re.compile(r"\b(stride|window|heads|groups|shift|×) (?=[\d(])")


def _clean(text) -> str:
    """Text for the figure: no line break inside a notation (``stride 2``, ``384 → 192``)."""
    text = str(text).replace(" → ", "\u00a0→\u00a0")
    return _GLUE.sub("\\1\u00a0", text)


def _wrap(text: str, size: float, width: float) -> list[str]:
    words, lines, cur = _clean(text).split(" "), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if cur and _tw(trial, size) > width:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def _params(n) -> str:
    n = int(n or 0)
    if n >= 1e6:
        return f"{n / 1e6:.2f} M"
    if n >= 1e3:
        return f"{n / 1e3:.1f} k"
    return str(n)


def _tick(v: float, log: bool) -> str:
    if log:
        return f"1e{round(v)}" if abs(v - round(v)) < 1e-9 else f"{10 ** v:.2g}"
    return f"{v:.2g}"


class _Painter:
    """Colour of a stage or block from the metric values of the modules it groups."""

    def __init__(self, values, log, vmin, vmax, palette="viridis"):
        self.stops = PALETTES[palette]
        self.values = {k: float(v) for k, v in (values or {}).items()
                       if isinstance(v, (int, float)) and math.isfinite(v)}
        self.log = log
        self.active = bool(self.values)
        if vmin is not None and vmax is not None:
            self.lo, self.hi = float(vmin), float(vmax)
        else:
            self.lo, self.hi = color_range(self.values.values(), log)

    def color(self, t: float) -> str:
        return ramp(t, self.stops)

    def fill(self, ids, name: str | None = None) -> tuple[str, str, str] | None:
        """``(fill, ink, tooltip)`` for the mean value over ``ids`` (None: no value for any).
        The tooltip names the module (or ``name`` for a group) and gives the value."""
        vals = [self.values[i] for i in ids or [] if i in self.values]
        if self.log:
            vals = [v for v in vals if v > 0]
        if not vals:
            return None
        v = (10 ** (sum(math.log10(x) for x in vals) / len(vals))) if self.log \
            else sum(vals) / len(vals)
        t = scaled(v, self.log, self.lo, self.hi)
        if t is None:
            return None
        c = self.color(t)
        if len(vals) == 1 and ids and len(ids) == 1:
            tip = f"{ids[0]}: {v:.4g}"
        else:
            kind = "geometric mean" if self.log else "mean"
            tip = f"{name or kind} ({kind} of {len(vals)} modules): {v:.4g}"
        return c, _ink_on(c), tip


class _Svg:
    def __init__(self, width: int):
        self.width, self.out, self.kinds = width, [], set()
        self.live = False

    def add(self, s: str) -> None:
        self.out.append(s)

    def text(self, x, y, s, size=12, anchor="middle", weight=None, fill=None, opacity=None):
        attrs = f' font-size="{size}" text-anchor="{anchor}"'
        if weight:
            attrs += f' font-weight="{weight}"'
        attrs += f' fill="{fill}"' if fill else ' fill="currentColor"'
        if opacity:
            attrs += f' fill-opacity="{opacity}"'
        self.add(f'<text x="{x:.1f}" y="{y:.1f}"{attrs}>{escape(_clean(s))}</text>')

    def rect(self, x, y, w, h, kind, paint=None, dash=False, rx=2, fill=True, width=1.0):
        """A box. ``paint`` is ``(fill, ink)`` (live mode) or None (the colour of ``kind``)."""
        if paint is not None:
            fl = f'fill="{paint[0]}" stroke="currentColor" stroke-opacity="0.55"'
        elif fill and kind in KIND_COLOR and kind != "input":
            self.kinds.add(kind)
            fl = (f'fill="{KIND_COLOR[kind]}" fill-opacity="{_FILL_OPACITY}" '
                  'stroke="currentColor" stroke-opacity="0.75"')
        else:
            fl = 'fill="none" stroke="currentColor" stroke-opacity="0.75"'
        d = ' stroke-dasharray="4 3"' if dash else ""
        tip = f"<title>{escape(paint[2])}</title>" if paint is not None and len(paint) > 2 else ""
        end = f">{tip}</rect>" if tip else "/>"
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
                 f'{fl} stroke-width="{width}"{d}{end}')

    def zlabel(self, x, y, sup, size=12):
        """``z`` with a superscript (the input and output of a block, Fig. 3b of Swin)."""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="middle" '
                 f'fill="currentColor" font-style="italic">z<tspan dy="-{size * 0.4:.1f}" '
                 f'font-size="{size * 0.7:.1f}">{escape(sup)}</tspan></text>')

    def line(self, pts, arrow=False, dash=False, opacity=0.8):
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        m = ' marker-end="url(#av-arrow)"' if arrow else ""
        da = ' stroke-dasharray="4 3"' if dash else ""
        self.add(f'<polyline points="{d}" fill="none" stroke="currentColor" stroke-width="1" '
                 f'stroke-opacity="{opacity}"{m}{da}/>')

    def dot(self, x, y):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="currentColor" '
                 'fill-opacity="0.8"/>')

    def plus(self, cx, cy, r=10):
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="none" '
                 'stroke="currentColor" stroke-opacity="0.8"/>')
        self.add(f'<path d="M{cx - r * .55:.1f},{cy:.1f} h{r * 1.1:.1f} M{cx:.1f},{cy - r * .55:.1f} '
                 f'v{r * 1.1:.1f}" stroke="currentColor" stroke-width="1" fill="none"/>')


# ── Boxes ─────────────────────────────────────────────────────────────────────

def _content(lines, width, title_size=12.5, sub_size=10.5):
    """Wrapped ``(text, size, weight)`` rows for a title and its sub-lines."""
    rows = []
    for i, ln in enumerate(l for l in lines if l):
        size, weight = (title_size, "600") if i == 0 else (sub_size, None)
        rows += [(t, size, weight) for t in _wrap(ln, size, width)]
    return rows


def _rows_height(rows) -> float:
    return sum(s * 1.28 for _, s, _ in rows)


def _box(f, x, y, w, h, kind, lines, paint=None, stack=0, dash=False):
    """A labelled box; ``stack`` > 1 draws two offset outlines behind it (a repeated block)."""
    if stack and stack > 1:
        for k in (2, 1):
            f.add(f'<rect x="{x + 4 * k:.1f}" y="{y - 4 * k:.1f}" width="{w:.1f}" '
                  f'height="{h:.1f}" rx="2" fill="none" stroke="currentColor" '
                  'stroke-opacity="0.45"/>')
    f.rect(x, y, w, h, kind, paint, dash)
    rows = _content(lines, w - 10)
    y0 = y + (h - _rows_height(rows)) / 2
    ink = paint[1] if paint else None
    for t, size, weight in rows:
        y0 += size * 1.28
        f.text(x + w / 2, y0 - size * 0.28, t, size, weight=weight, fill=ink,
               opacity=None if weight or ink else 0.8)


def _strip(f, painter, ids, x, y, w, h, vertical=False):
    """A strip of cells, one per block (live mode). Vertical strips run bottom to top, like the
    data in the figure of a ViT; each cell has a tooltip with its module and value."""
    n = len(ids)
    if not painter.active or n < 1:
        return
    for i, mid in enumerate(ids):
        p = painter.fill([mid])
        cx, cy = (x, y + h * (n - 1 - i) / n) if vertical else (x + w * i / n, y)
        cw, ch = (w, h / n) if vertical else (w / n, h)
        fill = f'fill="{p[0]}"' if p else f'fill="{_NO_DATA}" fill-opacity="0.18"'
        tip = escape(p[2] if p else f"{mid}: no data")
        f.add(f'<rect class="av-cell" x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" '
              f'height="{ch:.1f}" {fill} stroke="currentColor" stroke-opacity="0.35" '
              f'stroke-width="0.5"><title>{tip}</title></rect>')


# ── Block detail ──────────────────────────────────────────────────────────────

_OP_W = 236


def _op_height(op) -> float:
    if op["op"] == "add":
        return 22
    rows = _content([op["label"], op.get("sub")], _OP_W - 12)
    return max(30, _rows_height(rows) + 12)


_GAP = 24
_COL_W, _BETWEEN, _HEAD_H = _OP_W + 64, 40, 58


def _op_rows_text(f, op, cx, top, bot, paint) -> None:
    """The label and sub-label of an operation box, centred in it."""
    rows = _content([op["label"], op.get("sub")], _OP_W - 12)
    y0 = top + ((bot - top) - _rows_height(rows)) / 2
    for t, size, weight in rows:
        y0 += size * 1.28
        f.text(cx, y0 - size * 0.28, t, size, weight=weight, fill=paint[1] if paint else None,
               opacity=None if weight or paint else 0.8)


def _draw_op(f, painter, op, cx, top, bot, k_block) -> None:
    if op["op"] == "add":
        f.plus(cx, (top + bot) / 2)
        return
    ids = op.get("ids") or []
    if len(ids) > 1:                              # one id per block: the chosen block
        ids = [ids[min(k_block, len(ids) - 1)]]
    paint = painter.fill(ids, op["label"]) if painter.active else None
    f.rect(cx - _OP_W / 2, top, _OP_W, bot - top, op["op"], paint)
    _op_rows_text(f, op, cx, top, bot, paint)


def _op_spans(ops, base) -> list[tuple[float, float]]:
    """Top and bottom of every operation, stacked upwards from ``base``."""
    spans, cur = [], base - _GAP
    for op in ops:
        h = _op_height(op)
        spans.append((cur - h, cur))
        cur -= h + _GAP
    return spans


def _draw_column(f, painter, col, cx, y, base, k_block, labels) -> None:
    """One block as a vertical stack with its residual connections (and z labels)."""
    ys = _op_spans(col["ops"], base)
    if col.get("title"):
        f.text(cx, y + 32, col["title"], 11, opacity=0.85)
    f.line([(cx, base), (cx, ys[0][1])], arrow=True)
    for k, op in enumerate(col["ops"]):
        top, bot = ys[k]
        _draw_op(f, painter, op, cx, top, bot, k_block)
        f.line([(cx, top), (cx, ys[k + 1][1] if k + 1 < len(ys) else top - _GAP)], arrow=True)
    right = cx + _OP_W / 2 + 22
    for src, dst in col["skips"]:
        y_src = base - _GAP / 2 if src < 0 else ys[src][0] - _GAP / 2
        f.dot(cx, y_src)
        ymid = sum(ys[dst]) / 2
        f.line([(cx, y_src), (right, y_src), (right, ymid), (cx + 10, ymid)], arrow=True)
    if labels:                                    # z^(l-1), z^l, z^(l+1): Fig. 3b of Swin
        f.zlabel(cx, base + 16, labels[0])
        f.zlabel(cx, ys[-1][0] - _GAP - 4, labels[1])


def _block_choice(cols, block) -> tuple[int, int]:
    """Blocks with per-block values in the detail and the (0-based) one that is shown."""
    n_blocks = max((len(o.get("ids") or []) for c in cols for o in c["ops"]), default=0)
    wanted = block if block is not None else n_blocks - 1
    return n_blocks, min(max(wanted, 0), max(n_blocks - 1, 0))


def _detail(f, painter, x, y, detail, block=None) -> tuple[float, float]:
    """The block(s) of ``detail`` as vertical stacks, drawn bottom to top as in the papers.
    Returns the (width, height) used."""
    cols = detail["columns"]
    heights = [sum(_op_height(o) for o in c["ops"]) + _GAP * (len(c["ops"]) + 1) for c in cols]
    base = y + _HEAD_H + max(heights)
    f.text(x, y + 12, detail["title"], 12.5, anchor="start", weight="600")
    n_blocks, k_block = _block_choice(cols, block)
    if painter.active and n_blocks > 1:
        f.text(x, y + 32, f"Values of block {k_block + 1} of {n_blocks}", 11, anchor="start",
               opacity=0.85)
    z_labels = [("l-1", "l"), ("l", "l+1")]
    for ci, col in enumerate(cols):
        cx = x + ci * (_COL_W + _BETWEEN) + _OP_W / 2 + 6
        labels = z_labels[min(ci, 1)] if len(cols) > 1 else None
        _draw_column(f, painter, col, cx, y, base, k_block, labels)
    width = len(cols) * _COL_W + (len(cols) - 1) * _BETWEEN
    note_y = base + (40 if len(cols) > 1 else 34)
    for ln in _wrap(detail["note"], 10.5, width) if detail.get("note") else []:
        f.text(x, note_y, ln, 10.5, anchor="start", opacity=0.8)
        note_y += 14
    return width, note_y - y


# ── Legend, title ─────────────────────────────────────────────────────────────

def _legend(f, painter, label, x, y):
    if painter.active:
        n = 40
        bw = 220
        f.text(x, y, label or "Metric", 11, anchor="start", weight="600")
        for i in range(n):
            f.add(f'<rect x="{x + bw * i / n:.1f}" y="{y + 8}" width="{bw / n + 0.6:.1f}" '
                  f'height="10" fill="{painter.color(i / (n - 1))}"/>')
        f.add(f'<rect x="{x}" y="{y + 8}" width="{bw}" height="10" fill="none" '
              'stroke="currentColor" stroke-opacity="0.5" stroke-width="0.5"/>')
        f.text(x, y + 32, _tick(painter.lo, painter.log), 10, anchor="start", opacity=0.8)
        f.text(x + bw, y + 32, _tick(painter.hi, painter.log), 10, anchor="end", opacity=0.8)
        f.add(f'<rect x="{x + bw + 18}" y="{y + 8}" width="14" height="10" fill="{_NO_DATA}" '
              'fill-opacity="0.18" stroke="currentColor" stroke-opacity="0.35" '
              'stroke-width="0.5"/>')
        f.text(x + bw + 38, y + 17, "no data", 10, anchor="start", opacity=0.8)
        return 40
    kinds = [k for k in KIND_NAME if k in f.kinds]
    cx = x
    for k in kinds:
        f.add(f'<rect x="{cx:.1f}" y="{y}" width="14" height="10" fill="{KIND_COLOR[k]}" '
              f'fill-opacity="{_FILL_OPACITY}" stroke="currentColor" stroke-opacity="0.75"/>')
        f.text(cx + 20, y + 9, KIND_NAME[k], 10.5, anchor="start", opacity=0.85)
        cx += 30 + _tw(KIND_NAME[k], 10.5) + 14
    return 24


def _header(f, spec):
    f.text(20, 28, spec.get("model") or "model", 15, anchor="start", weight="600")
    inp = spec.get("img_size")
    sub = [FAMILY_LABEL.get(spec["family"], spec["family"])]
    if inp:
        sub.append(f"input {spec.get('in_chans', 3)} × {inp} × {inp}")
    sub.append(f"{_params(spec.get('params'))} parameters")
    ref = spec.get("reference")
    if ref and ")" in ref:
        sub.append("after " + ref.split(")")[0] + ")")
    f.text(20, 46, ", ".join(sub), 11, anchor="start", opacity=0.75)
    return 66


# ── Layouts ───────────────────────────────────────────────────────────────────

def _paint(painter, nd):
    """Live colour of a flow node (None in a static figure)."""
    return painter.fill(nd["ids"], nd["title"]) if painter.active else None


_VIT_ORDER = ["head", "norm", "encoder", "tokens", "patches", "input"]
_VIT_HEIGHT = {"head": 54, "norm": 36, "encoder": 150, "tokens": 64, "patches": 54, "input": 78}


def _vit_positions(nodes, y) -> tuple[dict, float]:
    """Top and height of every box of the vertical flow, from the top of the figure down."""
    pos, cur = {}, y + 18
    for key in _VIT_ORDER:
        if key in nodes:
            pos[key] = (cur, _VIT_HEIGHT[key])
            cur += _VIT_HEIGHT[key] + 34
    return pos, cur - 34


def _vit_input(f, nodes, ex, cx, t) -> None:
    """The image as a grid of patches, with its size."""
    for r in range(3):
        for c in range(3):
            f.rect(cx - 33 + c * 22, t + 2 + r * 22, 22, 22, "input", rx=0)
    f.text(cx + 52, t + 22, "Image", 12.5, anchor="start", weight="600")
    f.text(cx + 52, t + 38, fmt_shape(nodes["input"]["shape"]), 10.5, anchor="start", opacity=0.8)
    if ex.get("n_patches"):
        f.text(cx + 52, t + 54, f"{ex['n_patches']} patches of {ex['patch']}×{ex['patch']}", 10.5,
               anchor="start", opacity=0.8)


def _vit_tokens_row(f, ex, cx, t) -> None:
    """[class] and patch tokens as cells, plus the position embedding."""
    n_p = ex.get("n_patches")
    labels = (["class"] if "class token" in ex.get("special_tokens", []) else []) + \
        ["1", "2", "…", str(n_p) if n_p else "N"]
    cw = 36
    x0 = cx - cw * len(labels) / 2
    for i, lb in enumerate(labels):
        f.rect(x0 + i * cw, t + 6, cw - 3, 22, "embed")
        f.text(x0 + i * cw + (cw - 3) / 2, t + 21, lb, 10, opacity=0.9)
    f.plus(cx, t + 46, 8)
    f.text(cx + 18, t + 50, ex.get("position") or "no position embedding", 10.5, anchor="start",
           opacity=0.85)


def _vit_encoder(f, painter, nd, cx, w, t, h) -> None:
    """The stacked "Transformer Encoder × L" box and, live, one cell per block beside it."""
    _box(f, cx - w / 2, t, w, h, "block", [f"{nd['title']} × {nd['repeat']}", *nd["lines"]],
         _paint(painter, nd), stack=nd["repeat"])
    f.text(cx + w / 2 + 14, t + h / 2 + 4, fmt_shape(nd["shape"]), 10.5, anchor="start",
           opacity=0.8)
    if painter.active and nd["cells"]:
        sx, sw = cx - w / 2 - 46, 26
        _strip(f, painter, nd["cells"], sx, t, sw, h, vertical=True)
        f.text(sx + sw / 2, t - 8, "per block", 10, opacity=0.8)
        f.text(sx - 5, t + h - 3, "1", 10, anchor="end", opacity=0.85)       # first block
        f.text(sx - 5, t + 9, str(len(nd["cells"])), 10, anchor="end", opacity=0.85)


def _vit_layout(f, spec, painter, y, block=None):
    nodes = {n["key"]: n for n in spec["nodes"]}
    ex = spec["extra"]
    cx, w = 250, 300
    pos, bottom = _vit_positions(nodes, y)
    order = [k for k in reversed(_VIT_ORDER) if k in pos]      # arrows from the bottom up
    for a, b in zip(order, order[1:]):
        f.line([(cx, pos[a][0]), (cx, pos[b][0] + pos[b][1])], arrow=True)
    top = pos[order[-1]][0]
    f.line([(cx, top), (cx, top - 16)], arrow=True)
    if ex.get("num_classes"):
        f.text(cx, top - 22, f"{ex['num_classes']} classes", 11, opacity=0.85)
    _vit_input(f, nodes, ex, cx, pos["input"][0])
    t, h = pos["patches"]
    nd = nodes["patches"]
    _box(f, cx - w / 2, t, w, h, "embed", [nd["title"], nd["lines"][0]], _paint(painter, nd))
    f.text(cx + w / 2 + 10, t + h / 2 + 4, fmt_shape(nd["shape"]), 10.5, anchor="start",
           opacity=0.8)
    _vit_tokens_row(f, ex, cx, pos["tokens"][0])
    _vit_encoder(f, painter, nodes["encoder"], cx, w, *pos["encoder"])
    for key, kind in (("norm", "norm"), ("head", "head")):
        if key in pos:
            nd = nodes[key]
            lines = [nd["title"], *(nd["lines"][:1] if key == "norm" else nd["lines"])]
            _box(f, cx - w / 2, pos[key][0], w, pos[key][1], kind, lines, _paint(painter, nd))
    dw, dh = _detail(f, painter, 560, y, spec["detail"], block)
    f.width = 560 + dw + 40                        # no empty margin on the right
    return max(bottom, y + dh) + 24


def _stage_caption(spec, nd):
    """Symbolic size under a Swin stage (H/4 × W/4 × C) as in Fig. 3 of the paper."""
    meta, ex = nd["meta"], spec["extra"]
    if spec["family"] in ("swin", "swinv2") and nd["shape"] and meta.get("res_div"):
        dim0 = ex.get("embed_dim") or 1
        c = nd["shape"]["c"]
        mult = str(c)
        if c % dim0 == 0:
            mult = "C" if c == dim0 else f"{c // dim0}C"
        d = meta["res_div"]
        return f"H/{d} × W/{d} × {mult}"
    return None


def _stage_boxes(spec) -> tuple[list[dict], list[list[str]]]:
    """Flow nodes of a stage figure and their text lines; the final norm joins the head box."""
    nodes = [nd for nd in spec["nodes"] if nd["kind"] != "norm"]
    norm = next((n for n in spec["nodes"] if n["kind"] == "norm"), None)
    prepared = []
    for nd in nodes:
        title = {"input": "Image", "head": "Classification head"}.get(nd["kind"], nd["title"])
        lines = [title, *([] if nd["kind"] == "input" else nd["lines"])]
        if nd["kind"] == "head" and norm is not None:
            lines.insert(1, norm["lines"][0] if norm["lines"] else norm["title"])
        prepared.append(lines)
    return nodes, prepared


def _stage_captions(f, spec, painter, nd, x, bw, y) -> None:
    """Size, shape, parameters and (live) the per-block strip under a stage box."""
    cap_y = y
    for text, size, opacity in ((_stage_caption(spec, nd), 10.5, 0.9),
                                (fmt_shape(nd["shape"]) if nd["shape"] else None, 10.5, 0.8),
                                (f"{_params(nd['params'])} params" if nd["params"] else None,
                                 10, 0.65)):
        if text:
            f.text(x + bw / 2, cap_y, text, size, opacity=opacity)
            cap_y += 14
    if painter.active and nd["cells"]:
        _strip(f, painter, nd["cells"], x, cap_y + 2, bw, 12)
        f.text(x + bw / 2, cap_y + 26, f"per block (1…{len(nd['cells'])})", 9.5, opacity=0.75)


def _stages_layout(f, spec, painter, y):
    nodes, prepared = _stage_boxes(spec)
    n, gap, x0 = len(nodes), 22, 20
    bw = min(150.0, (MAX_WIDTH - 40 - gap * (n - 1)) / n)
    hmax = max(54, max(_rows_height(_content(ln, bw - 10)) for ln in prepared) + 20)
    top = y + 20
    for i, (nd, lines) in enumerate(zip(nodes, prepared)):
        x = x0 + i * (bw + gap)
        paint = None if nd["kind"] == "input" else _paint(painter, nd)
        repeated = nd["kind"] == "stage" and (nd.get("repeat") or 0) > 1
        _box(f, x, top, bw, hmax, _FLOW_KIND.get(nd["kind"], "block"), lines, paint,
             stack=nd["repeat"] if repeated else 0)
        if i + 1 < n:
            f.line([(x + bw + (8 if repeated else 0), top + hmax / 2),
                    (x + bw + gap - 1, top + hmax / 2)], arrow=True)
        _stage_captions(f, spec, painter, nd, x, bw, top + hmax + 16)
    y = top + hmax + 16 + 4 * 14 + (34 if painter.active else 0) + 20
    detail = spec["detail"]
    n_cols = len(detail["columns"])
    if n_cols > 1:                                    # Swin: two blocks, centred
        width = n_cols * _COL_W + _BETWEEN * (n_cols - 1)
        _, dh = _detail(f, painter, (MAX_WIDTH - width) / 2, y, detail)
        return y + dh + 16
    dw, dh = _detail(f, painter, 20, y, detail)
    th = _stage_table(f, spec, 20 + dw + 70, y + 12, MAX_WIDTH - 20 - (20 + dw + 70))
    return y + max(dh, th) + 16


def _stage_table(f, spec, x, y, width) -> float:
    """The stages as a table, as Table 1 of the ResNet paper (stage, operator, output, params)."""
    cols = [("Stage", x, "start", 80), ("Operator", x + 84, "start", width - 84 - 150 - 70),
            ("Output", x + width - 70 - 6, "end", 150), ("Parameters", x + width, "end", 70)]
    op_w = cols[1][3]
    f.line([(x, y), (x + width, y)], opacity=0.9)
    for name, cx, anchor, _w in cols:
        f.text(cx, y + 18, name, 11.5, anchor=anchor, weight="600")
    f.line([(x, y + 28), (x + width, y + 28)], opacity=0.9)
    yy = y + 28
    for r in spec["table"]:
        parts = str(r["operator"]).split(" + ")      # break between operations, not inside one
        lines = [ln for i, part in enumerate(parts)
                 for ln in _wrap(part + (" +" if i + 1 < len(parts) else ""), 11, op_w)]
        h = max(26, 14 * len(lines) + 12)
        f.text(x, yy + 18, r["stage"], 11.5, anchor="start")
        for k, ln in enumerate(lines):
            f.text(x + 84, yy + 18 + 14 * k, ln, 11, anchor="start")
        f.text(x + width - 76, yy + 18, r["shape"], 11, anchor="end")
        f.text(x + width, yy + 18, _params(r["params"]), 11, anchor="end")
        yy += h
    f.line([(x, yy + 2), (x + width, yy + 2)], opacity=0.9)
    return yy + 2 - y


def _efficientnet_layout(f, spec, painter, y):
    cols = [("Stage", 20, "start"), ("Operator", 62, "start"), ("Resolution", 300, "middle"),
            ("Channels", 392, "middle"), ("Layers", 468, "middle")]
    right = 520 if not painter.active else 560
    f.line([(20, y + 4), (right, y + 4)], opacity=0.9)
    for name, x, anchor in cols:
        f.text(x, y + 22, name, 11.5, anchor=anchor, weight="600")
    f.line([(20, y + 32), (right, y + 32)], opacity=0.9)
    yy = y + 32
    for r in spec["table"]:
        yy += 26
        f.text(20, yy - 8, r["stage"], 11.5, anchor="start")
        f.text(62, yy - 8, r["operator"], 11.5, anchor="start")
        f.text(300, yy - 8, r.get("in_shape", "-").rsplit(" × ", 1)[0], 11.5)
        f.text(392, yy - 8, str(r.get("out_ch", "")), 11.5)
        f.text(468, yy - 8, str(r["blocks"] or ""), 11.5)
        if painter.active:
            p = painter.fill(r["ids"], r["operator"])
            f.rect(520, yy - 20, 28, 16, "block", p if p else None, fill=False)
            if not p:
                f.add(f'<rect x="520" y="{yy - 20}" width="28" height="16" fill="{_NO_DATA}" '
                      'fill-opacity="0.18"/>')
    f.line([(20, yy + 4), (right, yy + 4)], opacity=0.9)
    f.text(20, yy + 22, "Resolution is that of the stage input and channels those of its output, "
           "measured with a forward pass.", 10, anchor="start", opacity=0.7)
    bottom = yy + 30
    dx = 640
    dw, dh = _detail(f, painter, dx, y, spec["detail"])
    f.width = dx + dw + 40
    return max(bottom, y + dh) + 24


def _generic_layout(f, spec, y):
    cols = [("Module", 20, "start"), ("Class", 380, "start"), ("Output shape", 620, "start"),
            ("Parameters", 1060, "end")]
    f.line([(20, y + 4), (1060, y + 4)], opacity=0.9)
    for name, x, anchor in cols:
        f.text(x, y + 22, name, 11.5, anchor=anchor, weight="600")
    f.line([(20, y + 32), (1060, y + 32)], opacity=0.9)
    yy = y + 32
    for r in spec["table"]:
        yy += 24
        f.text(20, yy - 7, r["stage"], 11.5, anchor="start")
        f.text(380, yy - 7, r["operator"], 11.5, anchor="start")
        f.text(620, yy - 7, r["shape"], 11.5, anchor="start")
        f.text(1060, yy - 7, f"{r['params']:,}", 11.5, anchor="end")
    f.line([(20, yy + 4), (1060, yy + 4)], opacity=0.9)
    f.text(20, yy + 24, "Family without a formal diagram: only the top-level modules are listed.",
           10.5, anchor="start", opacity=0.7)
    return yy + 40


# ── Entry point ───────────────────────────────────────────────────────────────

_THEME_STYLE = {
    "light": "color:#1F2933",
    "dark": "color:#E5E7EB",
    "auto": None,
    "inherit": None,
}


def render_svg(spec: dict, values: dict | None = None, *, log: bool = False,
               vmin: float | None = None, vmax: float | None = None, label: str = "",
               theme: str = "auto", block: int | None = None, palette: str = "viridis") -> str:
    """The figure of ``spec`` as an SVG string.

    ``values`` is ``{module id: number}`` of one metric (live mode: stages and blocks are
    coloured on a ``palette`` scale, ``log`` for a log10 scale, ``vmin``/``vmax`` fix the range, and
    ``label`` titles the legend). ``theme``: ``light``/``dark`` fix the text colour, ``auto``
    follows the viewer's colour scheme (for files) and ``inherit`` takes the colour of the page.
    ``block`` (0-based; default the last) picks the block whose values colour the operations of
    the block detail (Norm, attention, MLP); the figure says which one it is. ``palette``
    (``viridis`` by default, ``blue`` or ``blue-dark``) is the scale of the colours.
    """
    painter = _Painter(values, log, vmin, vmax, palette)
    f = _Svg(MAX_WIDTH)
    f.live = painter.active
    y = _header(f, spec)
    fam = spec["family"]
    if fam == "vit":
        y = _vit_layout(f, spec, painter, y, block)
    elif fam in ("swin", "swinv2", "convnext", "resnet"):
        y = _stages_layout(f, spec, painter, y)
    elif fam == "efficientnet":
        y = _efficientnet_layout(f, spec, painter, y)
    else:
        y = _generic_layout(f, spec, y)
    legend_h = _legend(f, painter, label, 20, y + 6) if fam != "other" else 0
    height = int(y + legend_h + 24)
    style = _THEME_STYLE.get(theme)
    css = ""
    if theme == "auto":
        css = ("<style>.paravit-arch{color:#1F2933}@media (prefers-color-scheme:dark)"
               "{.paravit-arch{color:#E5E7EB}}</style>")
    font = "inherit" if theme == "inherit" else _FONT        # "inherit": the page's own typeface
    root_style = f"font-family:{font}" + (f";{style}" if style else "")
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" class="paravit-arch" role="img" '
            f'aria-label="{_attr(str(spec.get("model") or "architecture"))}" '
            f'viewBox="0 0 {f.width} {height}" width="{f.width}" height="{height}" '
            f'style="{root_style}">{css}'
            '<defs><marker id="av-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            'fill="currentColor" fill-opacity="0.85"/></marker></defs>')
    return head + "".join(f.out) + "</svg>"
