"""Copias dentro de un dataset: imágenes repetidas, o casi, sobre todo entre train y val/test (puro, NumPy).

Si una imagen de test tiene una copia en train, acertarla es en parte memoria y la métrica sale mejor de lo
que es. Un umbral fijo de similitud no sirve: dos retinas o dos radiografías distintas ya se parecen mucho
por el encuadre. Se usa el criterio del cociente de Lowe (2004): una copia se parece a su pareja **mucho más
que a la décima imagen más parecida**.

La similitud es la correlación del detalle fino (gris menos su media local de 5 × 5), que no depende del
brillo ni del color. Cómo se eligieron los umbrales y cuánto se equivocan: ``docs/datasets/copias.md``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

NEIGHBOURS = 10          # contra qué vecino se compara el primero
MIN_DETAIL = 1.0         # desviación (niveles de gris) por debajo de la cual una imagen es lisa
_BLOCK = 512


@dataclass(frozen=True)
class Rule:
    """Cuándo la más parecida es una copia. ``max_ratio``: (1 − similitud) / (1 − la del décimo vecino)."""
    min_similarity: float
    max_ratio: float
    max_difference: float | None = None    # diferencia media por píxel (0-255); None: no se mira


#: Imágenes pequeñas con el mismo encuadre (MedMNIST).
FRAMED = Rule(min_similarity=0.8, max_ratio=0.3, max_difference=15.0)
#: Biopsias enteras recortadas al tejido: cortes contiguos de la misma muestra, con distinta tinción.
SLIDES = Rule(min_similarity=0.5, max_ratio=0.6)


def detail(images: np.ndarray) -> np.ndarray:
    """Detalle fino de cada imagen (N, H, W[, C]) como vector unidad; el de una imagen lisa es cero."""
    x = images.astype(np.float32)
    if x.ndim == 4:
        x = x.mean(axis=-1)
    pad = np.pad(x, ((0, 0), (2, 2), (2, 2)), mode="edge")
    local = sum(pad[:, i:i + x.shape[1], j:j + x.shape[2]] for i in range(5) for j in range(5)) / 25
    flat = (x - local).reshape(len(x), -1)
    flat -= flat.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(flat, axis=1, keepdims=True)
    plain = norm < MIN_DETAIL * np.sqrt(flat.shape[1])
    return np.where(plain, 0.0, flat / np.maximum(norm, 1e-12)).astype(np.float32)


def nearest(vectors: np.ndarray, k: int = NEIGHBOURS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """De cada vector: el índice del más parecido, su similitud y la del vecino ``k`` (sin contarse a sí mismo)."""
    n = len(vectors)
    k = min(k, n - 1)
    who, first, kth = np.zeros(n, dtype=np.int64), np.zeros(n, np.float32), np.zeros(n, np.float32)
    if k < 1:
        return who, first, kth
    for a in range(0, n, _BLOCK):
        s = vectors[a:a + _BLOCK] @ vectors.T
        rows = np.arange(len(s))
        s[rows, rows + a] = -np.inf
        who[a:a + _BLOCK] = s.argmax(axis=1)
        first[a:a + _BLOCK] = s[rows, who[a:a + _BLOCK]]
        kth[a:a + _BLOCK] = np.partition(s, n - k, axis=1)[:, n - k]
    return who, first, kth


def _groups(n: int, pairs: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        parent[find(i)] = find(j)
    found = defaultdict(list)
    for i in range(n):
        found[find(i)].append(i)
    return [g for g in found.values() if len(g) > 1]


def find_copies(images: np.ndarray, rule: Rule) -> list[list[int]]:
    """Grupos de índices de ``images`` que son la misma imagen o casi (los idénticos siempre lo son)."""
    first_of: dict[bytes, int] = {}
    pairs = []
    for i, image in enumerate(images):
        j = first_of.setdefault(image.tobytes(), i)
        if j != i:
            pairs.append((i, j))
    unique = np.fromiter(first_of.values(), dtype=np.int64)
    who, first, kth = nearest(detail(images[unique]))
    near = (first >= rule.min_similarity) & (1 - first <= rule.max_ratio * (1 - kth))
    for a in np.flatnonzero(near):
        i, j = int(unique[a]), int(unique[who[a]])
        if rule.max_difference is not None:
            gap = np.abs(images[i].astype(np.float32) - images[j].astype(np.float32)).mean()
            if gap > rule.max_difference:
                continue
        pairs.append((i, j))
    return _groups(len(images), pairs)


@dataclass(frozen=True)
class SplitCopies:
    n: int                       # imágenes de la partición
    copies: int                  # las que tienen alguna copia en el dataset
    in_train: tuple[int, ...]    # índices (del dataset entero) con una copia en train; vacío en train


@dataclass(frozen=True)
class CopiesReport:
    groups: int
    different_label: int         # grupos cuyas imágenes no tienen todas la misma etiqueta
    splits: dict[str, SplitCopies]


def summarise(groups: list[list[int]], split: np.ndarray, labels: np.ndarray) -> CopiesReport:
    """Qué significan los grupos para cada partición. ``labels``: (N,) o (N, C)."""
    labels = np.asarray(labels).reshape(len(split), -1)
    copies: dict[str, int] = defaultdict(int)
    leaked: dict[str, list[int]] = defaultdict(list)
    different = 0
    for g in groups:
        different += bool((labels[g] != labels[g[0]]).any())
        with_train = any(split[i] == "train" for i in g)
        for i in g:
            copies[str(split[i])] += 1
            if with_train and split[i] != "train":
                leaked[str(split[i])].append(i)
    names = [s for s in ("train", "val", "test") if (split == s).any()]
    return CopiesReport(len(groups), different, {
        s: SplitCopies(int((split == s).sum()), copies[s], tuple(sorted(leaked[s]))) for s in names})
