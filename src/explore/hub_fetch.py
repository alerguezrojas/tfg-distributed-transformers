"""Traer un dataset de imágenes de Hugging Face para entrenar con él: ``paravit download hub AUTOR/NOMBRE[:COLUMNA]``.

Hugging Face prepara cada dataset en ficheros Parquet. Se bajan de uno en uno, se comprueba su suma, se pasan al
formato de ``src/data/hf_store.py`` y se borran: en el disco solo hace falta sitio para el mayor de ellos y el
resultado. Se trabaja en una carpeta aparte que solo toma su nombre al acabar.

Las particiones son las del autor. Las que falten se sacan de train (10 % cada una, repartiendo cada clase, siempre
las mismas) sin separar imágenes idénticas ni, si hay una columna que lo diga, las del mismo paciente o lesión. De las
del autor se cuenta cuántas imágenes de validación y test están también en train; si pasan del 10 %, no sirven para
medir: se quitan las repetidas y se rehacen las particiones.
"""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from src.data import hf_store
from src.explore import hub
from src.i18n import fmt_int, tr

SHARE = 0.10                          # of train, for each split its author does not publish
SEED = 42
TOO_MANY = 0.10                       # images of its validation or test that are also in train
MAX_CLASSES = 5000                    # of a column of text
MAX_PIXELS = 100_000_000
BYTES_PER_IMAGE = 60_000              # at most, on average, once reduced
GROWTH = 2                            # small images of other formats can take more once kept
SPARE = 1_000_000_000                 # bytes always left free on the disk
MIN_GROUPS, BIGGEST_GROUP = 10, 0.25  # with fewer groups, or one with more of the images, no split can be taken by groups
QUALITY = 92
WORKERS = 4
ATTEMPTS = 5
_BATCH = 64
_BLOCK = 1 << 20
CONFIGS = Path(__file__).resolve().parents[2] / "configs"
#: How authors call each split.
_SPLITS = {"train": ("train", "training"), "val": ("validation", "valid", "val", "dev", "eval"), "test": ("test", "testing")}
_GROUP = re.compile(r"(patient|subject|participant|person|case|lesion|slide|wsi|specimen)(_?(id|no|num|number))?", re.I)

Report = Callable[[int, int], None]


class CannotTrain(ValueError):
    """It cannot be brought to train with it; the message is for the user."""


# ── What would be brought ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class Plan:
    name: str
    id: str
    config: str
    image: str
    label: hub.Label
    group: str                                   # column that says which images go together; '' if none
    sources: dict[str, str]                      # split here -> split of its author
    images: dict[str, int]                       # images its author says each has
    files: tuple[hub.Parquet, ...]
    partial: bool
    license: str

    @property
    def target(self) -> str:
        """The one way of writing it, with its column."""
        return f"{self.id}:{self.label.column}"

    @property
    def bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def made(self) -> tuple[str, ...]:
        return tuple(s for s in ("val", "test") if s not in self.sources)

    @property
    def room(self) -> int:
        """Bytes of disk it needs while it works."""
        return max((f.size for f in self.files), default=0) + min(GROWTH * self.bytes, sum(self.images.values()) * BYTES_PER_IMAGE)


def split_sources(splits: Iterable[tuple[str, int]]) -> dict[str, str]:
    """Which split of its author serves as train, val and test. A dataset in one piece is all train."""
    sizes = dict(splits)
    out = {ours: found for ours, theirs in _SPLITS.items()
           if (found := next((s for t in theirs for s in sizes if s.lower() == t), None))}
    if "train" not in out and (rest := {s: n for s, n in sizes.items() if s not in out.values()}):
        out["train"] = max(rest, key=lambda s: rest[s])
    return out


def pick_label(labels: tuple[hub.Label, ...], column: str) -> hub.Label:
    if column:
        found = next((x for x in labels if x.column == column), None)
        if found is None:
            raise CannotTrain(tr("“{c}” is not one of its columns of classes", "«{c}» no es una de sus columnas de clases", c=column))
        return found
    if not labels:
        raise CannotTrain(tr("it has no column of classes", "no tiene ninguna columna de clases"))
    if sum(x.declared for x in labels) != 1:
        raise CannotTrain(tr("say which column is the class: {c}", "hay que decir qué columna es la clase: {c}",
                             c=", ".join(x.column for x in labels)))
    return labels[0]


def plan(target: str) -> Plan:
    """What ``owner/name`` or ``owner/name:column`` would bring. ``CannotTrain`` or ``hub.HubError`` if it cannot be."""
    dataset, _, column = target.partition(":")
    found = hub.about(dataset)
    if found.gated:
        raise CannotTrain(tr("its author asks for an account", "su autor pide una cuenta"))
    dataset = found.id                           # an old name leads to the one it has now
    data = hub.inside(dataset)
    if not data.image:
        raise CannotTrain(tr("it has no column of images", "no tiene ninguna columna de imágenes"))
    label = pick_label(data.labels, column)
    sources = split_sources(data.splits)
    if "train" not in sources:
        raise CannotTrain(tr("it has no images to train on", "no tiene imágenes de entrenamiento"))
    files, partial = hub.files(dataset)
    files = tuple(f for ours in sources for f in files if f.split == sources[ours])
    if not any(f.split == sources["train"] for f in files):
        raise CannotTrain(tr("Hugging Face has not prepared its files", "Hugging Face no ha preparado sus ficheros"))
    sizes = dict(data.splits)
    return Plan(name=hf_store.slug(dataset, "" if label is data.labels[0] else label.column), id=dataset, config=data.config,
                image=data.image, label=label, group=next((c for c in data.columns if _GROUP.fullmatch(c) and c != label.column), ""),
                sources=sources, images={ours: sizes[theirs] for ours, theirs in sources.items()}, files=files,
                partial=partial, license="" if found.license == "unknown" else found.license)


# ── The files ─────────────────────────────────────────────────────────────────

class _Still(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_: Any) -> None:
        return None


_still = urllib.request.build_opener(_Still)


def announced(url: str) -> tuple[str, str]:
    """``(sum, revision)`` the server announces for a file. Tests replace this function."""
    try:
        with _still.open(urllib.request.Request(url, method="HEAD"), timeout=hub.TIMEOUT_S) as answer:
            headers = answer.headers
    except urllib.error.HTTPError as err:        # the redirection to its storage, with what we want in it
        headers = err.headers
    tag = (headers.get("x-linked-etag") or headers.get("etag") or "").removeprefix("W/").strip('"')
    revision = headers.get("x-repo-commit") or ""
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", tag) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise OSError(tr("Hugging Face does not say the checksum of a file, so it could not be checked",
                         "Hugging Face no dice la suma de un fichero y no se podría comprobar"))
    return tag, revision


def open_from(url: str, start: int) -> tuple[Iterator[bytes], int]:
    """``(blocks, position they start at)`` of a file of Hugging Face. Tests replace this function."""
    if not hub.trusted(url):
        raise OSError("that address is not of Hugging Face")
    answer = hub._opener.open(urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {}), timeout=60)

    def blocks() -> Iterator[bytes]:
        with answer:
            while block := answer.read(_BLOCK):
                yield block

    return blocks(), start if answer.status == 206 else 0


def pinned(url: str, revision: str) -> str:
    """The same file at a fixed revision: what is checked and what is downloaded cannot differ."""
    fixed, n = re.subn(r"/resolve/[^/]+/", f"/resolve/{revision}/", url, count=1)
    if n != 1:
        raise OSError("unexpected address of a file")
    return fixed


def _matches(path: Path, tag: str) -> bool:
    """SHA-256 of the large files; small ones are announced by the hash git gives them."""
    digest = hashlib.sha256() if len(tag) == 64 else hashlib.sha1(b"blob %d\0" % path.stat().st_size, usedforsecurity=False)
    with open(path, "rb") as f:
        while block := f.read(_BLOCK):
            digest.update(block)
    return digest.hexdigest() == tag


def _receive(url: str, path: Path, have: int, size: int, seen: Callable[[int], None]) -> None:
    """Add to ``path`` what is missing from ``have`` on, or write it whole if the server starts again."""
    blocks, start = open_from(url, have)
    with open(path, "ab" if start else "wb") as out:
        done = start
        for block in blocks:
            out.write(block)
            done += len(block)
            if done > size:
                raise OSError(tr("a file is larger than announced", "un fichero es mayor de lo anunciado"))
            seen(done)


def bring(file: hub.Parquet, path: Path, seen: Callable[[int], None]) -> str:
    """Download ``file`` to ``path``, going on from where it was cut, and check it. Returns its revision."""
    tag, revision = announced(file.url)
    url = pinned(file.url, revision)
    path.unlink(missing_ok=True)
    for left in range(ATTEMPTS - 1, -1, -1):
        have = path.stat().st_size if path.exists() else 0
        if have >= file.size:
            break
        try:
            _receive(url, path, have, file.size, seen)
        except (OSError, http.client.HTTPException) as err:
            if left == 0:
                raise OSError(tr("the download was cut: {e}", "la descarga se cortó: {e}", e=str(err) or type(err).__name__)) from err
            time.sleep(2.0 * (ATTEMPTS - left))
    if not _matches(path, tag):
        raise OSError(tr("the checksum of a file is not the one announced: nothing has been kept",
                         "la suma de un fichero no es la anunciada: no se ha guardado nada"))
    return revision


# ── The images ────────────────────────────────────────────────────────────────

def pack(raw: bytes) -> bytes:
    """The image as it is kept: the same file if it is small and plain; if not, RGB with a short side of 256 px."""
    from PIL import Image, ImageOps

    from src.data.image_io import convert_8bit
    side = hf_store.STORED_SIDE
    with Image.open(io.BytesIO(raw), formats=hub.FORMATS) as img:
        if img.width * img.height > MAX_PIXELS:
            raise ValueError("too many pixels")
        turned = img.getexif().get(0x0112, 1) != 1
        if img.format in ("JPEG", "PNG") and img.mode in ("RGB", "L") and min(img.size) <= side and not turned:
            img.load()                                           # a file cut half way fails here, not while training
            return raw
        img.draft("RGB", (side * 2, side * 2))
        image = convert_8bit(ImageOps.exif_transpose(img), "RGB")
        exact = min(image.size) <= side and img.format not in ("JPEG", "WEBP")
    out = io.BytesIO()
    if exact:
        image.save(out, "PNG")
    else:
        hf_store.reduced(image).save(out, "JPEG", quality=QUALITY, subsampling=0)
    return out.getvalue()


def _try_pack(raw: bytes | None) -> tuple[bytes, bytes] | None:
    """``(the image as it is kept, hash of the original)``; ``None`` if it cannot be read."""
    if not raw:
        return None
    try:
        return pack(raw), hashlib.sha1(raw, usedforsecurity=False).digest()
    except Exception:                 # Pillow raises many kinds of error on a file it cannot read
        return None


class _Classes:
    """From what the column says to the position of the class."""

    def __init__(self, label: hub.Label) -> None:
        self.names = list(label.classes)
        self.declared, self.multi = label.declared, label.multi
        self._at = {n: k for k, n in enumerate(self.names)}

    def _one(self, value: Any) -> int | None:
        if self.declared and isinstance(value, int) and not isinstance(value, bool):
            return value if 0 <= value < len(self.names) else None
        if value is None or not str(value).strip():
            return None
        name = str(value)
        if not self.declared and re.fullmatch(r"-\d+(\.0*)?", name):       # -1 is how a test without labels is published
            return None
        if name not in self._at:
            if self.declared or len(self.names) >= MAX_CLASSES:
                return None
            self._at[name] = len(self.names)       # a class that the part looked at by the viewer did not have
            self.names.append(name)
        return self._at[name]

    def of(self, value: Any) -> tuple[int, ...] | None:
        """``None`` if the image has no label. An image of several can have none: that is a label."""
        if not self.multi:
            k = self._one(value)
            return None if k is None else (k,)
        if value is None:
            return None
        return tuple(sorted({k for v in value if (k := self._one(v)) is not None}))


@dataclass
class _Rows:
    """What is known of each image kept."""

    sizes: list[int]
    labels: list[tuple[int, ...]]
    split: list[str]
    digest: list[bytes]
    group: list[str]

    def add(self, size: int, label: tuple[int, ...], split: str, digest: bytes, group: Any) -> None:
        self.sizes.append(size)
        self.labels.append(label)
        self.split.append(split)
        self.digest.append(digest)
        self.group.append("" if group is None else str(group))


def convert(path: Path, file_split: str, p: Plan, classes: _Classes, rows: _Rows, skipped: dict[str, int], out, seen: Callable[[float], None]) -> None:
    """Add the images of one Parquet file to ``out`` and what it says of them to ``rows``."""
    import pyarrow.parquet as pq
    columns = [p.image, p.label.column, *([p.group] if p.group else [])]
    with pq.ParquetFile(path) as table, ThreadPoolExecutor(WORKERS) as pool:
        total, done = table.metadata.num_rows, 0
        for batch in table.iter_batches(batch_size=_BATCH, columns=columns):
            if shutil.disk_usage(path.parent).free < SPARE:
                raise OSError(tr("the disk is almost full", "el disco está casi lleno"))
            pictures = [x.get("bytes") if isinstance(x, dict) else None for x in batch.column(p.image).to_pylist()]
            labels = [classes.of(v) for v in batch.column(p.label.column).to_pylist()]
            groups = batch.column(p.group).to_pylist() if p.group else [None] * len(labels)
            packed = pool.map(_try_pack, [x if y is not None else None for x, y in zip(pictures, labels, strict=True)])
            for label, group, got in zip(labels, groups, packed, strict=True):
                if label is None or got is None:
                    skipped["unlabelled" if label is None else "unreadable"] += 1
                    continue
                out.write(got[0])
                rows.add(len(got[0]), label, file_split, got[1], group)
            done += len(labels)
            seen(done / max(total, 1))


# ── The splits ────────────────────────────────────────────────────────────────

def together(digests: list[bytes], groups: list[str]) -> list[int]:
    """The set each image belongs to: the ones with the same file or the same group are in the same one."""
    parent = list(range(len(digests)))

    def top(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    first: dict[Any, int] = {}
    for k, keys in enumerate(zip(digests, groups, strict=True)):
        for key in keys:
            if key:
                parent[top(k)] = top(first.setdefault(key, k))
    return [top(k) for k in range(len(digests))]


def groups_serve(groups: list[str]) -> bool:
    """Whether splits can be taken without parting a group: not if they are very few or one has much of the images."""
    counts = Counter(g for g in groups if g)
    return len(counts) >= MIN_GROUPS and max(counts.values()) <= BIGGEST_GROUP * len(groups)


def take(sets: list[int], labels: list[tuple[int, ...]], share: float, rng: np.random.Generator, spare: int = 2) -> set[int]:
    """Sets with about ``share`` of the images of each class, each set counted in the rarest class it has. A class with
    ``spare`` sets or more gives at least one, and never its last one."""
    size = Counter(sets)
    often = Counter(k for label in labels for k in label)
    kind: dict[int, int] = {}
    for s, label in zip(sets, labels, strict=True):
        rarest = min(label, key=lambda k: (often[k], k), default=-1)
        if s not in kind or (rarest >= 0 and (kind[s] < 0 or (often[rarest], rarest) < (often[kind[s]], kind[s]))):
            kind[s] = rarest
    by_kind: dict[int, list[int]] = defaultdict(list)
    for s, k in kind.items():
        by_kind[k].append(s)
    out: set[int] = set()
    for k in sorted(by_kind):
        members = sorted(by_kind[k])
        wanted, got = share * sum(size[s] for s in members), 0
        for i in rng.permutation(len(members))[: len(members) - 1]:
            if got + size[members[i]] / 2 > wanted:              # nearer without it
                if got:
                    break
                continue
            out.add(members[i])
            got += size[members[i]]
        if not got and len(members) >= spare:
            out.add(min(members, key=lambda s: size[s]))
    return out


def make_splits(rows: _Rows, made: tuple[str, ...]) -> None:
    """Take from train the splits that are missing."""
    rng = np.random.default_rng(SEED)
    for k, split in enumerate(made):
        here = [i for i, s in enumerate(rows.split) if s == "train"]
        sets = together([rows.digest[i] for i in here], [rows.group[i] for i in here])
        chosen = take(sets, [rows.labels[i] for i in here], SHARE / (1 - SHARE * k), rng, spare=len(made) - k + 1)
        for i, s in zip(here, sets, strict=True):
            if s in chosen:
                rows.split[i] = split


def set_aside(rows: _Rows) -> dict[str, list[int]]:
    """If the validation or the test of its author repeats train too much to measure anything, put every image back
    in train, once each. Returns what was repeated: ``{split: [images also in train, images]}``."""
    repeated = {s: [n, rows.split.count(s)] for s, n in also_in_train(rows, rows.digest).items()}
    if not any(n > TOO_MANY * total for n, total in repeated.values()):
        return {}
    seen: set[bytes] = set()
    for i, digest in enumerate(rows.digest):
        rows.split[i] = "" if digest in seen else "train"
        seen.add(digest)
    return repeated


def also_in_train(rows: _Rows, keys: list) -> dict[str, int]:
    """Images of val and test whose key (its file, its patient) is also in train."""
    train = {k for k, s in zip(keys, rows.split, strict=True) if s == "train" and k}
    out: dict[str, int] = {}
    for k, s in zip(keys, rows.split, strict=True):
        if s in ("val", "test") and k in train:
            out[s] = out.get(s, 0) + 1
    return out


# ── All together ──────────────────────────────────────────────────────────────

CONFIG = """\
# {id}, de Hugging Face ({n} clases). La escribió la descarga; se puede cambiar.
# Los datos están en data_roots.huggingface del perfil de máquina.

data:
  name: {name}
  image_size: 224
  crop: 0.7            # en entrenamiento, al menos el 70 % de la imagen, al azar; 1.0 = siempre entera
  hflip: false         # true: voltear la mitad en horizontal (solo si izquierda y derecha dan igual)
  num_workers: 4

model:
  name: "vit_tiny_patch16_224"
  pretrained: true
  dropout: 0.1

training:
  epochs: 15
  batch_size: 64
  lr: 0.0001
  lr_min: 0.000001
  weight_decay: 0.05
  warmup_epochs: 1
  llrd_decay: 0.75
  grad_clip: 1.0
  early_stopping_patience: 5
  log_batch_every: 10
  seed: 42
  select_by: f1
"""


def config_path(name: str) -> Path:
    return CONFIGS / f"{name}.local.yaml"


def write_config(name: str, dataset: str, n_classes: int) -> None:
    """The config to train with it; one that is already there is not touched."""
    path = config_path(name)
    if not path.exists():
        path.write_text(CONFIG.format(name=name, id=dataset, n=n_classes), encoding="utf-8")


def _readable(names: list[str]) -> tuple[str, ...]:
    """Names of one line and not endless, still different from each other."""
    short = [" ".join(n.split())[:80] or f"class {k}" for k, n in enumerate(names)]
    return tuple(n if short.count(n) == 1 else f"{n} ({k})" for k, n in enumerate(short))


def _labels_array(rows: _Rows, classes: _Classes) -> tuple[np.ndarray, tuple[str, ...]]:
    """The labels as they are kept, without the classes no image has."""
    used = sorted({k for label in rows.labels for k in label})
    if len(used) < 2 and not classes.multi:
        raise CannotTrain(tr("all its images are of the same class", "todas sus imágenes son de la misma clase"))
    if not used:
        raise CannotTrain(tr("none of its images has a class", "ninguna de sus imágenes tiene clase"))
    if not classes.declared:
        used.sort(key=lambda k: (int(classes.names[k]), "") if classes.names[k].isdecimal() else (MAX_CLASSES, classes.names[k]))
    at = {k: i for i, k in enumerate(used)}
    if classes.multi:
        array = np.zeros((len(rows.labels), len(used)), dtype=np.uint8)
        for i, label in enumerate(rows.labels):
            array[i, [at[k] for k in label]] = 1
    else:
        array = np.array([at[label[0]] for label in rows.labels], dtype=np.int16)
    return array, _readable([classes.names[k] for k in used])


def _absent(rows: _Rows, labels: np.ndarray, names: tuple[str, ...]) -> dict[str, list[str]]:
    """Classes without a single image in a split."""
    split, out = np.array(rows.split), {}
    for s in hf_store.SPLITS:
        here = labels[split == s]
        seen = set(np.flatnonzero(here.any(axis=0)) if here.ndim == 2 else np.unique(here))
        if missing := [n for k, n in enumerate(names) if k not in seen]:
            out[s] = missing
    return out


@contextmanager
def _alone(path: Path) -> Iterator[None]:
    """Only one download of a dataset at a time, whoever starts it."""
    try:
        import fcntl
    except ImportError:                          # Windows has no such locks
        yield
        return
    with open(path, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            mine = path.exists() and path.stat().st_ino == os.fstat(lock.fileno()).st_ino
        except BlockingIOError:
            mine = False
        if not mine:
            raise CannotTrain(tr("it is already being downloaded", "ya se está descargando"))
        try:
            yield
        finally:
            path.unlink(missing_ok=True)


def _build(p: Plan, folder: Path, report: Report) -> hf_store.Meta:
    classes, rows = _Classes(p.label), _Rows([], [], [], [], [])
    skipped: dict[str, int] = {"unlabelled": 0, "unreadable": 0}
    ours = {theirs: ours for ours, theirs in p.sources.items()}
    before, revisions, part = 0, set(), folder / "part.parquet"
    with open(folder / hf_store.IMAGES, "wb") as out:
        for f in p.files:                       # half of the way of each file is bringing it, half going through it
            revisions.add(bring(f, part, lambda n, b=before: report(b + n // 2, p.bytes)))
            convert(part, ours[f.split], p, classes, rows, skipped, out,
                    lambda share, b=before, size=f.size: report(b + size // 2 + int(share * size / 2), p.bytes))
            before += f.size
            part.unlink()
    if len(revisions) != 1:
        raise OSError(tr("the dataset changed while it was being downloaded: try again",
                         "el dataset cambió mientras se descargaba: hay que repetirlo"))
    if "train" not in rows.split:
        raise CannotTrain(tr("none of its training images has a class", "ninguna de sus imágenes de entrenamiento tiene clase"))
    remade = set_aside(rows)
    skipped["repeated"] = rows.split.count("")
    made = tuple(s for s in ("val", "test") if s not in rows.split)      # also the ones published without labels
    grouped = p.group if groups_serve(rows.group) else ""
    if not grouped:
        rows.group = [""] * len(rows.group)
    make_splits(rows, made)
    missing = [s for s in hf_store.SPLITS if s not in rows.split]
    if missing:
        raise CannotTrain(tr("it has too few images to take validation and test from them",
                             "tiene muy pocas imágenes para sacar de ellas validación y test"))
    labels, names = _labels_array(rows, classes)
    np.savez(folder / hf_store.INDEX, offsets=np.concatenate([[0], np.cumsum(rows.sizes, dtype=np.int64)]).astype(np.int64),
             labels=labels, split=np.array([hf_store.SPLITS.index(s) if s else hf_store.LEFT_OUT for s in rows.split], dtype=np.uint8))
    meta = hf_store.Meta(
        name=p.name, id=p.id, revision=revisions.pop(), config=p.config, column=p.label.column,
        task="multilabel" if p.label.multi else "multiclass", classes=names, license=p.license,
        splits={s: rows.split.count(s) for s in hf_store.SPLITS}, made=made, remade=remade, grouped_by=grouped,
        ungrouped="" if grouped else p.group, absent=_absent(rows, labels, names),
        copies=also_in_train(rows, rows.digest), shared=also_in_train(rows, rows.group),
        skipped={k: n for k, n in skipped.items() if n}, partial=p.partial, downloaded=date.today().isoformat())
    (folder / hf_store.META).write_text(json.dumps({"version": hf_store.VERSION, **asdict(meta)}, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    return meta


def fetch(p: Plan, root: Path, report: Report) -> Path:
    """Bring the dataset to ``root`` and write a config to train with it."""
    root.mkdir(parents=True, exist_ok=True)
    with _alone(root / f".{p.name}.lock"):
        here = hf_store.read_meta(p.name, root) or _bring_all(p, root, report)
    if (here.id, here.column) != (p.id, p.label.column):
        raise CannotTrain(tr("another dataset has that name here: {i}", "aquí hay otro dataset con ese nombre: {i}", i=here.id))
    write_config(p.name, here.id, len(here.classes))
    return root / p.name


def _bring_all(p: Plan, root: Path, report: Report) -> hf_store.Meta:
    final, work = root / p.name, root / f".{p.name}.part"
    if final.exists():
        raise CannotTrain(tr("{f} exists and is not a dataset of this version", "{f} existe y no es un dataset de esta versión", f=final))
    shutil.rmtree(work, ignore_errors=True)                # what a download cut by force left
    work.mkdir()
    try:
        meta = _build(p, work, report)
        work.rename(final)
        return meta
    finally:
        shutil.rmtree(work, ignore_errors=True)


def summary(meta: hf_store.Meta) -> str:
    return ", ".join(f"{s} {fmt_int(n)}" for s, n in meta.splits.items())
