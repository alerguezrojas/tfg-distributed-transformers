"""Datasets de imágenes de Hugging Face: buscarlos y mirarlos sin descargarlos ni tener cuenta.

Dos servicios públicos: el buscador (``huggingface.co/api/datasets``) y el visor de datasets
(``datasets-server.huggingface.co``: columnas, tamaño, recuentos y filas de muestra). Se les envía el texto
buscado o el nombre del dataset y nada más: ni token, ni cabeceras propias.

Las fotos pasan por aquí en vez de pedirlas el navegador: la CSP de la web solo admite su propio origen, los
enlaces del visor caducan y el original puede pesar varios MB. Solo se siguen enlaces de Hugging Face, y lo que
sale es un JPEG pequeño vuelto a codificar.
"""
from __future__ import annotations

import contextvars
import http.client
import io
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, TypeVar

from src.i18n import tr

HUB = "https://huggingface.co"
VIEWER = "https://datasets-server.huggingface.co"
TIMEOUT_S = 25
MAX_JSON = 8_000_000
MAX_PICTURE = 25_000_000
MAX_PIXELS = 40_000_000
FORMATS = ("JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF")   # not all that Pillow opens: EPS runs another program
THUMB_SIDE = 320
KEEP_S = 900                 # the links of the viewer last about an hour
FOUND, FOUND_REST = 24, 12   # datasets per search: of image classification, and others with images
CARD_PICTURES = 4
SAMPLES = 12
MAX_RANGE = 30               # a column of numbers with more values is a measure, unless its name says otherwise
MAX_NAMED_RANGE = 1000

#: ``owner/name``, or a bare name (the oldest datasets have no owner).
DATASET_ID = r"[A-Za-z0-9][\w.\-]{0,95}(?:/\w[\w.\-]{0,95})?"
_ID = re.compile(DATASET_ID, re.ASCII)
_ASKED = ("tags", "description", "downloads", "likes", "gated", "lastModified", "private", "disabled")
_CLASSIFICATION = "task_categories:image-classification"
_IMAGES = "modality:image"
_ADULT = "not-for-all-audiences"
_LABEL_NAMES = ("label", "labels", "class", "classes", "category", "target", "diagnosis", "dx", "cls", "grade", "y")
_UNITS = {"": 1, "K": 10**3, "M": 10**6, "B": 10**9, "T": 10**12}

T = TypeVar("T")


class HubError(RuntimeError):
    """Hugging Face cannot answer this; the message is for the user."""

    def __init__(self, message: str, status: int = 502) -> None:
        super().__init__(message)
        self.status = status


# ── The network ───────────────────────────────────────────────────────────────

def trusted(url: str) -> bool:
    """Only HTTPS addresses of Hugging Face (its storage lives in ``hf.co``)."""
    try:
        parts = urllib.parse.urlsplit(url)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return False
    return parts.scheme == "https" and port in (None, 443) and any(
        host == d or host.endswith("." + d) for d in ("huggingface.co", "hf.co"))


class _StayHome(urllib.request.HTTPRedirectHandler):
    """A redirect out of Hugging Face is not followed."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not trusted(newurl):
            raise urllib.error.URLError("redirected out of Hugging Face")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_StayHome)


def download(url: str, limit: int) -> bytes:
    """The bytes of an address of Hugging Face, up to ``limit``. Tests replace this function."""
    if not trusted(url):
        raise HubError(tr("That address is not of Hugging Face.", "Esa dirección no es de Hugging Face."))
    try:
        with _opener.open(url, timeout=TIMEOUT_S) as answer:
            data = answer.read(limit + 1)
    except urllib.error.HTTPError as err:
        if err.code == 429:
            raise HubError(tr("Hugging Face asks to slow down: try again in a few minutes.",
                              "Hugging Face pide ir más despacio: hay que esperar unos minutos."), 503) from err
        raise HubError(tr("Hugging Face answered with error {c}.", "Hugging Face respondió con el error {c}.", c=err.code),
                       404 if err.code in (401, 403, 404) else 502) from err
    except (OSError, http.client.HTTPException) as err:
        raise HubError(tr("Hugging Face cannot be reached: is there an internet connection?",
                          "No se puede conectar con Hugging Face: ¿hay conexión a internet?"), 503) from err
    if len(data) > limit:
        raise HubError(tr("The answer is too large.", "La respuesta es demasiado grande."))
    return data


def _json(base: str, path: str, **query: Any) -> Any:
    try:
        return json.loads(download(f"{base}{path}?{urllib.parse.urlencode(query, doseq=True)}", MAX_JSON))
    except ValueError as err:
        raise HubError(tr("Hugging Face sent something that cannot be read.",
                          "Hugging Face envió algo que no se puede leer.")) from err


class _Memory:
    """The last answers, for a while. Two requests for the same thing make one trip."""

    def __init__(self, size: int) -> None:
        self._size, self._lock = size, threading.Lock()
        self._kept: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self._doing: dict[Any, threading.Lock] = {}

    def _get(self, key: Any) -> tuple[bool, Any]:
        with self._lock:
            at, value = self._kept.get(key, (float("-inf"), None))
            return time.monotonic() - at < KEEP_S, value

    def of(self, key: Any, make: Callable[[], T]) -> T:
        found, value = self._get(key)
        if found:
            return value
        with self._lock:
            turn = self._doing.setdefault(key, threading.Lock())
        with turn:
            try:
                found, value = self._get(key)
                if not found:
                    value = make()
                    with self._lock:
                        self._kept[key] = (time.monotonic(), value)
                        self._kept.move_to_end(key)
                        while len(self._kept) > self._size:
                            self._kept.popitem(last=False)
            finally:
                with self._lock:
                    self._doing.pop(key, None)
        return value

    def clear(self) -> None:
        with self._lock:
            self._kept.clear()


_answers, _pictures = _Memory(500), _Memory(400)


def forget() -> None:
    _answers.clear()
    _pictures.clear()


def _together(pool: ThreadPoolExecutor, make: Callable[[Any], T], over: Any) -> list[T]:
    """``make`` of each one at the same time, in the language of the request (a thread does not inherit it)."""
    return [f.result() for f in [pool.submit(contextvars.copy_context().run, make, x) for x in over]]


# ── Search ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Found:
    """A dataset as the search describes it: what its author declared."""

    id: str
    description: str
    downloads: int
    likes: int
    license: str
    size: tuple[int | None, int | None]      # images, from and to; (None, None) if it does not say
    gated: bool
    classification: bool                     # its author files it under image classification
    updated: str


def check_id(dataset: str) -> str:
    if not _ID.fullmatch(dataset) or ".." in dataset:
        raise HubError(tr("That is not the name of a dataset.", "Eso no es el nombre de un dataset."), 422)
    return dataset


def _tag(tags: list[str], key: str) -> str:
    return next((t.split(":", 1)[1] for t in tags if t.startswith(key + ":")), "")


def size_range(tag: str) -> tuple[int | None, int | None]:
    """``10K<n<100K`` -> (10000, 100000); ``n<1K`` -> (None, 1000); ``n>1T`` -> (10**12, None)."""
    def number(text: str) -> int | None:
        m = re.fullmatch(r"(\d+)([KMBT]?)", text)
        return int(m[1]) * _UNITS[m[2]] if m else None

    if tag.startswith("n>"):
        return number(tag[2:]), None
    low, _, high = tag.partition("n<")
    return number(low.rstrip("<")), number(high)


def _describe(text: str) -> str:
    """The start of its card in one line, without the headings that only repeat its name."""
    lines = [" ".join(x.split()) for x in text.splitlines()]
    lines = [x for x in lines if x and not re.match(r"(dataset card for|more information needed|dataset (summary|description)|summary$|overview$)", x, re.I)]
    if len(lines) > 1 and len(lines[0]) < 80 and not lines[0].endswith((".", ":")):
        lines = lines[1:]                    # the title
    return " ".join(lines).partition("See the full description on the dataset page:")[0].strip()


def _found(d: dict[str, Any]) -> Found:
    tags = [t for t in d.get("tags") or [] if isinstance(t, str)]
    return Found(id=d["id"], description=_describe(d.get("description") or ""), downloads=int(d.get("downloads") or 0),
                 likes=int(d.get("likes") or 0), license=_tag(tags, "license"), size=size_range(_tag(tags, "size_categories")),
                 gated=bool(d.get("gated")), classification=_CLASSIFICATION in tags, updated=(d.get("lastModified") or "")[:10])


def _usable(d: Any) -> bool:
    return (isinstance(d, dict) and isinstance(d.get("id"), str) and bool(_ID.fullmatch(d["id"]))
            and not d.get("private") and not d.get("disabled") and _ADULT not in (d.get("tags") or []))


def _query(text: str, kind: str) -> list[Found]:
    got = _json(HUB, "/api/datasets", search=text, filter=kind, sort="downloads", direction=-1, limit=FOUND, full="true")
    return [_found(d) for d in got if _usable(d)] if isinstance(got, list) else []


def search(text: str) -> list[Found]:
    """First the ones filed under image classification, then any other with images; each by downloads."""
    text = " ".join(text.split())
    if not text:
        return []

    def ask() -> list[Found]:
        with ThreadPoolExecutor(2) as pool:
            first, rest = _together(pool, lambda kind: _query(text, kind), (_CLASSIFICATION, _IMAGES))
        seen = {d.id for d in first}
        found = [*first, *[d for d in rest if d.id not in seen][:FOUND_REST]]
        for d in found:                      # opening one does not ask again
            _answers.of(("about", d.id), lambda d=d: d)
        return found

    return _answers.of(("search", text.lower()), ask)


# ── One dataset ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Label:
    """A column that could be the answer to learn."""

    column: str
    multi: bool
    classes: tuple[str, ...]
    counts: tuple[int, ...] | None           # images of each class in the split looked at; None if not published
    declared: bool                           # the dataset itself says it is a class


@dataclass(frozen=True)
class Inside:
    """What the viewer knows of a dataset."""

    config: str
    split: str
    image: str                               # its column of images; '' if it has none
    labels: tuple[Label, ...]
    splits: tuple[tuple[str, int], ...]
    bytes: int
    width: tuple[int, int] | None            # narrowest and widest image
    configs: int
    columns: tuple[str, ...] = field(default=())
    partial: bool = False                    # the counts come from a part of the split
    several: bool = False                    # its images come several per row


def _names(feature: Any) -> tuple[bool, list[str]] | None:
    """``(several per image, names)`` if the column is a class label."""
    if isinstance(feature, list) and len(feature) == 1:
        inner = _names(feature[0])
        return (True, inner[1]) if inner else None
    if not isinstance(feature, dict):
        return None
    if feature.get("_type") == "ClassLabel" and isinstance(feature.get("names"), list):
        return False, [str(n) for n in feature["names"]]
    if feature.get("_type") in ("Sequence", "List", "LargeList"):
        inner = _names(feature.get("feature"))
        return (True, inner[1]) if inner else None
    return None


def _is_image(feature: Any) -> bool:
    return isinstance(feature, dict) and feature.get("_type") == "Image"


def _is_images(feature: Any) -> bool:
    if isinstance(feature, list):
        return len(feature) == 1 and _is_image(feature[0])
    return isinstance(feature, dict) and feature.get("_type") in ("Sequence", "List", "LargeList") and _is_image(feature.get("feature"))


def _numbers(column: str, stat: dict[str, Any]) -> tuple[tuple[str, ...], tuple[int, ...] | None] | None:
    """``(values, images of each)`` of a column of whole numbers that could be classes: few values from 0 up."""
    figures = stat.get("column_statistics") or {}
    low, high = figures.get("min"), figures.get("max")
    if stat.get("column_type") != "int" or not isinstance(low, int) or not isinstance(high, int):
        return None
    if low < 0 or not 1 <= high - low < (MAX_NAMED_RANGE if column.lower() in _LABEL_NAMES else MAX_RANGE):
        return None
    bars = (figures.get("histogram") or {}).get("hist") or []
    # One bar per number; with fewer, one of them holds several.
    return tuple(str(k) for k in range(low, high + 1)), tuple(bars) if len(bars) == high - low + 1 else None


def _rank(label: Label) -> tuple[bool, int]:
    name = label.column.lower()
    return not label.declared, _LABEL_NAMES.index(name) if name in _LABEL_NAMES else len(_LABEL_NAMES)


def _labels(features: dict[str, Any], stats: dict[str, dict[str, Any]]) -> tuple[Label, ...]:
    out = []
    for column, feature in features.items():
        known, stat = _names(feature), stats.get(column, {})
        counts = (stat.get("column_statistics") or {}).get("frequencies")
        counts = {str(k): int(v) for k, v in counts.items()} if isinstance(counts, dict) else None
        if known and len(known[1]) >= 2:
            multi, names = known
            out.append(Label(column, multi, tuple(names), tuple(counts.get(n, 0) for n in names) if counts and not multi else None, True))
        elif not known and not column.startswith("__") and counts and stat.get("column_type") == "string_label" and len(counts) >= 2:
            names = sorted(counts)
            out.append(Label(column, False, tuple(names), tuple(counts[n] for n in names), False))
        elif not known and not column.startswith("__") and (numbers := _numbers(column, stat)):
            out.append(Label(column, False, *numbers, False))
    return tuple(sorted(out, key=_rank))


def _stats(dataset: str, config: str, split: str) -> tuple[dict[str, dict[str, Any]], bool]:
    """The figures of each column, or nothing: the viewer does not have them for every dataset."""
    try:
        got = _json(VIEWER, "/statistics", dataset=dataset, config=config, split=split)
    except HubError as err:
        if err.status == 503:
            raise
        return {}, False
    return {s["column_name"]: s for s in got.get("statistics") or [] if "column_name" in s}, bool(got.get("partial"))


def _first_split(splits: dict[str, Any]) -> str:
    return "train" if "train" in splits else max(splits, key=lambda s: splits[s].get("num_examples") or 0, default="")


def inside(dataset: str) -> Inside:
    about(dataset)                           # nothing is shown of what is not open or is for adults only

    def ask() -> Inside:
        infos = _json(VIEWER, "/info", dataset=dataset).get("dataset_info") or {}
        if not infos:
            raise HubError(tr("The viewer of Hugging Face has nothing of this dataset.",
                              "El visor de Hugging Face no tiene nada de este dataset."), 404)

        def worth(name: str) -> tuple[bool, bool]:
            columns = (infos[name].get("features") or {}).values()
            return any(map(_is_image, columns)), any(map(_names, columns))

        config = max(infos, key=worth)       # the first of the best ones
        info = infos[config]
        features, splits = info.get("features") or {}, info.get("splits") or {}
        split = _first_split(splits)
        image = next((c for c, f in features.items() if _is_image(f)), "")
        stats, partial = _stats(dataset, config, split) if image and split else ({}, False)
        wide = (stats.get(image, {}).get("column_statistics") or {}) if image else {}
        return Inside(config=config, split=split, image=image, labels=_labels(features, stats),
                      splits=tuple((s, int(v.get("num_examples") or 0)) for s, v in splits.items()),
                      bytes=int(info.get("download_size") or 0),
                      width=(int(wide["min"]), int(wide["max"])) if wide.get("min") and wide.get("max") else None,
                      configs=len(infos), columns=tuple(features), partial=partial,
                      several=not image and any(map(_is_images, features.values())))

    return _answers.of(("inside", dataset), ask)


def about(dataset: str) -> Found:
    """What its author declares, for one dataset."""
    check_id(dataset)

    def ask() -> Found:
        got = _json(HUB, "/api/datasets/" + urllib.parse.quote(dataset), **{"expand[]": _ASKED})      # not its list of files
        if not _usable(got):
            raise HubError(tr("This dataset is not open.", "Este dataset no está abierto."), 404)
        return _found(got)

    return _answers.of(("about", dataset), ask)


# ── Its files ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Parquet:
    """One of the files Hugging Face prepares of every dataset it can open."""

    split: str
    url: str
    size: int


def files(dataset: str) -> tuple[tuple[Parquet, ...], bool]:
    """``(files of the part looked at, whether they hold only the first part of it)``."""
    config = inside(dataset).config

    def ask() -> tuple[tuple[Parquet, ...], bool]:
        got = _json(VIEWER, "/parquet", dataset=dataset, config=config)
        found = tuple(Parquet(str(f["split"]), f["url"], int(f["size"])) for f in got.get("parquet_files") or []
                      if f.get("config") == config and trusted(str(f.get("url"))))
        return found, bool(got.get("partial"))

    return _answers.of(("files", dataset), ask)


# ── Pictures ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Sample:
    url: str
    labels: dict[str, str]                   # what each label column says of it


def _value(value: Any, label: Label) -> str:
    if isinstance(value, list):
        return ", ".join(_value(v, label) for v in value)
    if isinstance(value, int) and label.declared:
        return label.classes[value] if 0 <= value < len(label.classes) else ""
    return "" if value is None else str(value)


def _samples(rows: Any, data: Inside) -> list[Sample]:
    out = []
    for r in rows or []:
        row = r.get("row") or {}
        src = (row.get(data.image) or {}).get("src") if isinstance(row.get(data.image), dict) else None
        if isinstance(src, str) and trusted(src):
            out.append(Sample(src, {x.column: _value(row.get(x.column), x) for x in data.labels}))
    return out


def _spread(items: list[T], n: int) -> list[T]:
    if len(items) <= n:
        return items
    return [items[round(k * (len(items) - 1) / (n - 1))] for k in range(n)]


def first_samples(dataset: str) -> list[Sample]:
    """Pictures of its first rows: the viewer has them ready, so they come fast."""
    data = inside(dataset)
    if not data.image or not data.split:
        return []
    return _answers.of(("first", dataset), lambda: _samples(_json(
        VIEWER, "/first-rows", dataset=dataset, config=data.config, split=data.split).get("rows"), data))


def spread_samples(dataset: str) -> tuple[list[Sample], bool]:
    """Pictures from all along the split: many datasets come sorted by class and the first rows are all
    of one. ``(the first rows, False)`` if the viewer cannot jump."""
    data = inside(dataset)
    total = dict(data.splits).get(data.split, 0)
    if not data.image or total <= 100:
        return _spread(first_samples(dataset), SAMPLES), True
    busy: list[HubError] = []

    def one(k: int) -> list[Sample]:
        at = round((k + 0.5) * total / SAMPLES)
        try:
            return _samples(_json(VIEWER, "/rows", dataset=dataset, config=data.config, split=data.split,
                                  offset=min(at, total - 1), length=1).get("rows"), data)
        except HubError as err:
            if err.status == 503:
                busy.append(err)
            return []

    def ask() -> tuple[list[Sample], bool]:
        with ThreadPoolExecutor(SAMPLES) as pool:
            got = [s for found in _together(pool, one, range(SAMPLES)) for s in found]
        if not got and busy:                 # the connection, not the dataset: another try may get them
            raise busy[0]
        return (got, True) if got else (_spread(first_samples(dataset), SAMPLES), False)

    return _answers.of(("spread", dataset), ask)


_decoding = threading.Semaphore(2)           # a large picture takes hundreds of MB while it is reduced


def _thumbnail(data: bytes) -> bytes:
    from PIL import Image, ImageOps
    try:
        with _decoding, Image.open(io.BytesIO(data), formats=FORMATS) as img:
            if img.width * img.height > MAX_PIXELS:
                raise ValueError("too many pixels")
            img.draft("RGB", (THUMB_SIDE * 2, THUMB_SIDE * 2))
            small = ImageOps.exif_transpose(img)
            if small.mode.startswith(("I", "F")):            # 16 bits: to its own range
                low, high = small.getextrema()
                small = small.convert("F").point(lambda v: v * (255 / ((high - low) or 1)) - low * (255 / ((high - low) or 1)))
            small = small.convert("RGB")
            small.thumbnail((THUMB_SIDE, THUMB_SIDE))
            out = io.BytesIO()
            small.save(out, "JPEG", quality=85)
    except Exception as err:                 # Pillow raises many kinds of error on a file it cannot read
        raise HubError(tr("That picture cannot be read.", "Esa imagen no se puede leer."), 404) from err
    return out.getvalue()


def picture(dataset: str, k: int, spread: bool = False) -> bytes:
    """A small JPEG of sample ``k`` of its card (or, with ``spread``, of its own page)."""
    samples = spread_samples(dataset)[0] if spread else _spread(first_samples(dataset), CARD_PICTURES)
    if not 0 <= k < len(samples):
        raise HubError(tr("There is no such picture.", "No hay tal imagen."), 404)
    return _pictures.of((dataset, spread, k), lambda: _thumbnail(download(samples[k].url, MAX_PICTURE)))
