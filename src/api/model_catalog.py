"""Páginas de modelo de la web v2 (``/api/models``): el catálogo de redes y la ficha de cada una.

Solo lectura y sin torch. De dónde sale cada cosa: la frase, la idea y los artículos, de
``src/models/cards.py``; parámetros, GFLOPs, etapas y qué parte de la imagen llega a cada bloque, de
``src/models/sheets.json`` (medido en la red real por ``scripts/build_model_sheets.py``); el coste, del
predictor; y los resultados, de las mismas filas que la tabla de Runs. El nombre que manda el
cliente solo se busca entre las fichas.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from src.api import model_schemas as ms
from src.api.best import top_runs
from src.api.profiles import table_spec
from src.api.service import RunStore
from src.i18n import fmt_int, tr
from src.models.cards import CARDS, FAMILIES, ModelCard, card_for, sheets, split_tag, training_sets
from src.performance_model import (
    GPU_TABLE, THROUGHPUT_FITS, ModelSpec, estimate_vram_gb, fits_in_memory, max_batch, spec_from_profile,
    train_throughput,
)

PRECISION = "amp"
BATCH = 32
#: The campaign that measured the same setup on three GPUs.
SPEED_SETUP = (512, 16)
_ALIAS_GPUS = {"V100-PCIE"}          # another table name of a card that is already in the list
_REPO = "https://github.com/alerguezrojas/tfg-distributed-transformers/blob/develop/"


class UnknownModel(LookupError):
    """The name has no sheet (404)."""


# ── Words ──────────────────────────────────────────────────────────────────────

def stage_name(key: str) -> str:
    if key.startswith("stage"):
        return tr("Stage {n}", "Etapa {n}", n=key[5:])
    return {"stem": tr("Input", "Entrada"), "blocks": tr("Blocks", "Bloques"),
            "class": tr("Class attention", "Atención de clase"),
            "top": tr("Final projection", "Proyección final")}[key]


def mixing_text(mixer: dict | None) -> str:
    """How the blocks of a stage mix positions, read from their modules."""
    if mixer is None:
        return ""
    k, heads = mixer.get("size"), mixer.get("heads")
    kind = mixer["kind"]
    if kind == "global":
        return tr("Attention among all the positions, {h} heads", "Atención entre todas las posiciones, {h} cabezas", h=heads)
    if kind == "window":
        return tr("Attention inside {k}×{k} windows, {h} heads", "Atención dentro de ventanas de {k}×{k}, {h} cabezas", k=k, h=heads)
    if kind == "multiaxis":
        return tr("Convolution, attention in {k}×{k} windows and attention over a spread {k}×{k} grid",
                  "Convolución, atención en ventanas de {k}×{k} y atención en una rejilla repartida de {k}×{k}", k=k)
    if kind == "channels":
        return tr("Attention between channels, {h} heads, and {k}×{k} convolutions",
                  "Atención entre canales, {h} cabezas, y convoluciones de {k}×{k}", k=k, h=heads)
    if kind == "class":
        return tr("The class token gathers all the positions", "El token de clase reúne todas las posiciones")
    if kind == "conv":
        return tr("{k}×{k} convolution", "Convolución de {k}×{k}", k=k)
    return (tr("{k}×{k} convolution per channel, with squeeze-excite", "Convolución de {k}×{k} por canal, con squeeze-excite", k=k)
            if mixer.get("squeeze") else tr("{k}×{k} convolution per channel", "Convolución de {k}×{k} por canal", k=k))


def summary_text(card: ModelCard, sheet: dict) -> str:
    if not sheet["summary"]:
        return ""
    if card.family == "xcit":
        return tr("The attention between channels also brings every position a summary of the whole image, "
                  "which this figure leaves out.",
                  "La atención entre canales lleva además a cada posición un resumen de toda la imagen, "
                  "que esta figura no cuenta.")
    return tr("Squeeze-excite also scales the channels with an average of the whole image, which this figure "
              "leaves out.",
              "El squeeze-excite escala además los canales con una media de toda la imagen, que esta figura no "
              "cuenta.")


def weights_label(card: ModelCard, tag: str) -> str:
    masked, sets = training_sets(tag)
    if not sets:
        return tr(*card.weights_note) if card.weights_note else tag
    text = tr("{a}, then {b}", "{a} y después {b}", a=sets[0], b=sets[1]) if len(sets) > 1 else sets[0]
    return tr("{s}, filling in hidden parts of the image", "{s}, completando partes ocultas de la imagen", s=text) if masked else text


# ── One network ────────────────────────────────────────────────────────────────

def spec_of(card: ModelCard, sheet: dict) -> ModelSpec:
    """The predictor's card: the curated entry if there is one, else the measures of the sheet."""
    return table_spec(card.id, 3, sheet["img_size"]) or spec_from_profile(
        card.id, sheet["params"] / 1e6, sheet["gflops"], sheet["convolutional"], sheet["saved_gb"],
        sheet.get("saved_amp_gb"))


def full_view(sheet: dict) -> int | None:
    side = sheet["img_size"]
    return next((i for i, box in enumerate(sheet["seen"], 1) if box == [0, 0, side, side]), None)


def costs(card: ModelCard, sheet: dict) -> list[ms.ModelGpuCost]:
    """Speed and memory on the GPUs the throughput model was measured on."""
    spec = spec_of(card, sheet)
    seen = {m["gpu"]: m["img_s"] for m in sheet["measured"]
            if (m["img_size"], m["batch"]) == (sheet["img_size"], BATCH)}
    out = []
    for name in THROUGHPUT_FITS:
        if name in _ALIAS_GPUS:
            continue
        gpu = GPU_TABLE[name]
        ips, _, _ = train_throughput(spec, gpu, PRECISION, BATCH)
        out.append(ms.ModelGpuCost(
            gpu=name, vram_gb=gpu.vram_gb, img_s=ips, measured_img_s=seen.get(name),
            memory_gb=estimate_vram_gb(spec, BATCH, PRECISION),
            fits=fits_in_memory(spec, gpu, BATCH, PRECISION), max_batch=max_batch(spec, gpu, PRECISION)))
    return out


def speeds(card: ModelCard) -> list[ms.ModelComparison]:
    """Every measured network at ``SPEED_SETUP``, per GPU; only if this one was measured there."""
    by_gpu: dict[str, list[ms.ModelPoint]] = defaultdict(list)
    for other in CARDS:
        for m in sheets()[other.id]["measured"]:
            if (m["img_size"], m["batch"]) == SPEED_SETUP:
                by_gpu[m["gpu"]].append(ms.ModelPoint(id=other.id, value=m["img_s"]))
    return [ms.ModelComparison(key=gpu, points=sorted(points, key=lambda p: -p.value))
            for gpu, points in sorted(by_gpu.items()) if any(p.id == card.id for p in points)]


class ModelCatalog:
    """The networks with a sheet, with what the logs add to each."""

    def __init__(self, store: RunStore) -> None:
        self._store = store

    def _row(self, card: ModelCard, n_runs: int) -> dict:
        s = sheets()[card.id]
        return {
            "id": card.id, "family": card.family, "family_label": FAMILIES[card.family].label,
            "headline": tr(*card.headline), "year": card.papers[0].year, "img_size": s["img_size"],
            "params_m": s["params"] / 1e6, "gflops": s["gflops"], "saved_gb": s["saved_gb"],
            "stages": [ms.ModelStage(key=t["key"], name=stage_name(t["key"]), mixing=mixing_text(t["mixer"]),
                                     blocks=t["blocks"], grid=t["grid"], channels=t["channels"],
                                     params_m=t["params"] / 1e6, gflops=t["gflops"]) for t in s["stages"]],
            "full_view": full_view(s), "n_runs": n_runs}

    def index(self) -> ms.ModelCatalogView:
        names = [r.model for r in self._store.runs()]
        counts = Counter(c.id for c in map(card_for, names) if c is not None)
        return ms.ModelCatalogView(
            models=[ms.ModelRow(**self._row(c, counts[c.id])) for c in CARDS],
            families=[ms.ModelFamily(key=f.key, label=f.label, idea=tr(*f.idea)) for f in FAMILIES.values()],
            other_runs=sum(1 for n in names if n and card_for(n) is None),
            unnamed_runs=sum(1 for n in names if not n))

    def view(self, name: str) -> ms.ModelView:
        card = card_for(name)
        if card is None:
            raise UnknownModel(tr("Model not found", "Modelo no encontrado"))
        sheet = sheets()[card.id]
        tags = Counter(split_tag(r.model) for r in self._store.runs() if card_for(r.model) is card)
        return ms.ModelView(
            **self._row(card, sum(tags.values())), idea=tr(*FAMILIES[card.family].idea), seen=sheet["seen"], block=sheet.get("block"),
            summary=summary_text(card, sheet), weights_note=tr(*card.weights_note) if card.weights_note else "",
            weights=self._weights(card, sheet, tags), batch=BATCH, costs=costs(card, sheet),
            measured=[ms.ModelSpeed(**m) for m in sheet["measured"]], speeds=speeds(card),
            results=self._results(card), facts=self._facts(card, sheet),
            papers=[ms.ModelPaper(title=p.title, authors=p.authors, year=p.year, url=p.url) for p in card.papers],
            doc_url=f"{_REPO}docs/modelos/README.md" if card.in_docs else None)

    @staticmethod
    def _weights(card: ModelCard, sheet: dict, tags: Counter) -> list[ms.ModelWeights]:
        """The weights of timm: the default set first, then the others that some run used. A run
        without a tag used the default one."""
        default = sheet["default_tag"]
        if not default:
            return []
        used: Counter = Counter()
        for (_, tag), n in tags.items():
            used[tag or default] += n
        order = [default, *sorted((t for t in used if t != default), key=lambda t: (-used[t], t))]
        return [ms.ModelWeights(tag=t, label=weights_label(card, t), default=t == default, n_runs=used[t]) for t in order]

    def _results(self, card: ModelCard) -> list[ms.ModelResult]:
        """Its best run on every dataset, among the best runs of the other networks: the main metric
        of the dataset and the same runs that compete in the rest of the web."""
        rows = self._store.ranking_rows()
        out = []
        for dataset in sorted({r.dataset for r in rows if card_for(r.model) is card}):
            ranked = top_runs(rows, dataset, len(rows))
            if ranked is None:
                continue
            pool, runs = ranked
            best: dict[str, object] = {}
            for r in runs:                                  # best first: the first of each network stays
                other = card_for(r.model)
                if other is not None:
                    best.setdefault(other.id, r)
            mine = best.get(card.id)
            if mine is None:
                continue
            out.append(ms.ModelResult(
                key=dataset, metric_name=pool.metric, run_id=mine.id, title=mine.title, best_val=mine.best_val,
                test=mine.test, rank=list(best).index(card.id) + 1,
                n_runs=sum(1 for r in runs if card_for(r.model) is card),
                points=[ms.ModelPoint(id=k, value=r.best_val, run_id=r.id) for k, r in best.items()]))
        return sorted(out, key=lambda r: (-r.n_runs, r.key))

    @staticmethod
    def _facts(card: ModelCard, sheet: dict) -> list[ms.ModelFact]:
        side = sheet["img_size"]
        first = next(t for t in sheet["stages"] if t["blocks"])
        out = [("name", tr("Name in the configuration", "Nombre en la configuración"), card.id),
               ("input", tr("Input of these figures", "Entrada de estas cifras"),
                tr("{s} × {s} px, 3 channels", "{s} × {s} px, 3 canales", s=side))]
        if card.patch:
            out.append(("patch", tr("Patch", "Patch"), f"{card.patch} × {card.patch} px"))
        out += [("grid", tr("First grid", "Primera rejilla"),
                 tr("{g} × {g} = {n} positions", "{g} × {g} = {n} posiciones", g=first["grid"], n=fmt_int(first["grid"] ** 2))),
                ("features", tr("Features for the classifier", "Características para el clasificador"), fmt_int(sheet["features"])),
                ("license", tr("License of the weights", "Licencia de los pesos"),
                 _license(sheet["license"]) + (tr(" (non-commercial use only)", " (solo uso no comercial)") if card.non_commercial else ""))]
        if card.same_as:
            out.append(("variants", tr("Also available", "También disponible"), ", ".join(card.same_as)))
        return [ms.ModelFact(key=k, label=label, value=v) for k, label, v in out]


def _license(raw: str) -> str:
    return {"apache-2.0": "Apache-2.0", "mit": "MIT"}.get(raw, raw)
