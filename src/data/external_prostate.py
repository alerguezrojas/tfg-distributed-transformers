"""Helpers for the external prostate sets (SICAPv2, Arvaniti TMA): scale, Gleason → ISUP, masks.

Both sets are used only to validate models trained on PANDA, so their images are put in the
format the model saw: tiles of 256 px at the physical scale of PANDA's level 1, mosaics of
36 tiles. Everything here is pure NumPy/PIL (no torch); see docs/datasets/sicapv2.md and
docs/datasets/arvaniti.md for where each constant comes from.
"""
from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

# ── Physical scale (µm per pixel) ─────────────────────────────────────────────
# PANDA level 0 is ~0.49 µm/px (Radboud) and ~0.45 µm/px (Karolinska) (XResolution tag of two
# real TIFFs, docs/research/panda.md); level 1 is 4x reduced → mean ~0.47 * 4.
PANDA_UM_PER_PX = 1.88
# NanoZoomer-XR (Arvaniti) and Ventana iScan Coreo (SICAPv2) at 40x: 0.23 µm/px (Arvaniti et al.
# 2018 for the first; for the second, paper not checked: manufacturer's spec, unverified).
NATIVE_40X_UM_PER_PX = 0.23
ARVANITI_UM_PER_PX = NATIVE_40X_UM_PER_PX
# SICAPv2 patches are "at 10X": 4x reduction of the 40x scan.
SICAP_UM_PER_PX = NATIVE_40X_UM_PER_PX * 4
SICAP_PATCH = 512          # px of a SICAPv2 patch
SICAP_COORD_STEP = 4       # xini/yini are in 40x pixels: 4 per 10x pixel (stride 1024 = 256 px)


def scale_factor(um_per_px: float, target: float = PANDA_UM_PER_PX) -> float:
    """Resize factor that takes an image of ``um_per_px`` to the scale ``target``."""
    if um_per_px <= 0 or target <= 0:
        raise ValueError("µm/px must be positive")
    return um_per_px / target


def rescale(img: np.ndarray, factor: float) -> np.ndarray:
    """(H, W, 3) uint8 resized by ``factor`` (anti-aliased)."""
    h, w = img.shape[:2]
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    return np.asarray(Image.fromarray(img).resize(size, Image.LANCZOS))


# ── Gleason → ISUP ────────────────────────────────────────────────────────────

def gleason_to_isup(primary: int, secondary: int) -> int:
    """ISUP grade group (0 = benign) from the primary and secondary Gleason patterns.

    (0, 0) is benign; sum ≤ 6 → 1; 3+4 → 2; 4+3 → 3; sum 8 (4+4, 3+5, 5+3) → 4; sum ≥ 9 → 5.
    """
    if primary == 0 and secondary == 0:
        return 0
    if not (1 <= primary <= 5 and 1 <= secondary <= 5):
        raise ValueError(f"Gleason patterns must be 1-5 (or 0+0), got {primary}+{secondary}")
    total = primary + secondary
    if total <= 6:
        return 1
    if total == 7:
        return 2 if primary == 3 else 3
    return 4 if total == 8 else 5


def gleason_label(primary: int, secondary: int) -> str:
    """PANDA-style ``gleason_score`` text: ``"3+4"``, or ``"negative"`` for benign."""
    return "negative" if primary == 0 and secondary == 0 else f"{primary}+{secondary}"


# ── Arvaniti masks ────────────────────────────────────────────────────────────
# Palette indices of the Arvaniti PNG masks (colours read from the file palette; the paper's
# Figure 1 gives blue = GP3, yellow = GP4, red = GP5): 0 green = benign, 1 blue = GP3,
# 2 yellow = GP4, 3 red = GP5, 4 white = outside the annotated tissue.
MASK_BENIGN, MASK_BACKGROUND = 0, 4
MASK_PATTERN = {1: 3, 2: 4, 3: 5}       # mask value → Gleason pattern
MIN_CANCER_FRACTION = 0.01   # a spot is cancer if ≥ 1 % of its tissue pixels are GP3-5 (our choice)
MIN_PATTERN_FRACTION = 0.05  # a pattern counts as secondary if ≥ 5 % of the cancer area. Our own choice,
                             # inspired by the ISUP 2014 5 % rule but NOT the biopsy rule (docs/datasets/arvaniti.md)


def mask_to_gleason(mask: np.ndarray) -> tuple[int, int] | None:
    """(primary, secondary) Gleason patterns of a spot mask, (0, 0) if benign, None if the
    mask has no tissue at all.

    Primary = pattern with the largest area (a tie goes to the higher pattern, the usual
    worst-case reading); secondary = the next one with ≥ ``MIN_PATTERN_FRACTION`` of the cancer
    area, else the primary again (3+3 when only GP3 is present). A tertiary pattern is ignored.
    The spot is benign if the cancer area is below ``MIN_CANCER_FRACTION`` of the tissue.
    """
    tissue = int((mask != MASK_BACKGROUND).sum())
    if tissue == 0:
        return None
    areas = {pat: int((mask == val).sum()) for val, pat in MASK_PATTERN.items()}
    cancer = sum(areas.values())
    if cancer < MIN_CANCER_FRACTION * tissue or cancer == 0:
        return 0, 0
    ranked = sorted(areas, key=lambda p: (areas[p], p), reverse=True)
    primary = ranked[0]
    second = ranked[1]
    secondary = second if areas[second] >= MIN_PATTERN_FRACTION * cancer else primary
    return primary, secondary


# ── SICAPv2 patches → slide canvas ────────────────────────────────────────────
_PATCH_RE = re.compile(r"^(?P<slide>.+?)_Block_Region_(\d+)_(\d+)_(\d+)_xini_(?P<x>\d+)_yini_(?P<y>\d+)$")


def parse_patch_name(stem: str) -> tuple[str, int, int]:
    """``'16B0001851_Block_Region_1_0_0_xini_6803_yini_59786'`` → (slide, x, y) in 40x pixels."""
    m = _PATCH_RE.match(stem)
    if m is None:
        raise ValueError(f"not a SICAPv2 patch name: {stem!r}")
    return m["slide"], int(m["x"]), int(m["y"])


def slide_canvas(patches: list[tuple[Path | np.ndarray, int, int]],
                 um_per_px: float = SICAP_UM_PER_PX, patch: int = SICAP_PATCH) -> np.ndarray:
    """Slide image at PANDA scale rebuilt from its patches: ``[(image or path, x, y)]`` with x, y
    the 40x coordinates of the patch's top-left corner. Missing positions (patches with < 20 %
    tissue were not published) stay white, as the glass does. Overlaps are overwritten in order."""
    f = scale_factor(um_per_px)
    side = max(1, round(patch * f))
    xs = [p[1] for p in patches]
    ys = [p[2] for p in patches]
    x0, y0 = min(xs), min(ys)
    w = round((max(xs) - x0) / SICAP_COORD_STEP * f) + side
    h = round((max(ys) - y0) / SICAP_COORD_STEP * f) + side
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    for src, x, y in patches:
        img = np.asarray(Image.open(src).convert("RGB")) if isinstance(src, (str, Path)) else src
        small = rescale(img, f)[:side, :side]
        cx = round((x - x0) / SICAP_COORD_STEP * f)
        cy = round((y - y0) / SICAP_COORD_STEP * f)
        canvas[cy:cy + small.shape[0], cx:cx + small.shape[1]] = small
    return canvas


# ── Minimal .xlsx reader (stdlib: no openpyxl dependency) ─────────────────────
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_xlsx_rows(path: str | Path) -> list[list[str | None]]:
    """Rows of the first sheet of an .xlsx as strings (None for an empty cell)."""
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(_NS + "si"):
                shared.append("".join(t.text or "" for t in si.iter(_NS + "t")))
        sheet = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
        rows = []
        for r in ET.fromstring(z.read(sheet)).iter(_NS + "row"):
            row: list[str | None] = []
            for c in r.findall(_NS + "c"):
                v = c.find(_NS + "v")
                if v is None:
                    t = c.find(_NS + "is")
                    row.append("".join(x.text or "" for x in t.iter(_NS + "t")) if t is not None else None)
                else:
                    row.append(shared[int(v.text)] if c.get("t") == "s" else v.text)
            rows.append(row)
        return rows


# ── Fill of the empty tiles of a small core (Arvaniti) ────────────────────────
MIN_TISSUE_TILE = 0.10      # a tile counts as "with tissue" above this share of non-glass pixels


def d4(tile: np.ndarray, k: int) -> np.ndarray:
    """The ``k``-th (0-7) element of the dihedral group D4 applied to an (H, W, C) tile:
    k % 4 quarter turns, flipped horizontally first if k >= 4. k = 0 is the identity."""
    out = np.rot90(tile, k % 4)
    return np.ascontiguousarray(out[:, ::-1] if k >= 4 else out)


def make_mosaic_repeat(img: np.ndarray, tile: int = 256, n_tiles: int = 16) -> np.ndarray:
    """Like :func:`src.data.wsi.make_mosaic`, but the empty slots are filled with copies of the
    image's own tissue tiles instead of white: tiles go first (darkest first) and then the
    tissue tiles transformed by D4 elements 1, 2, ... 7, 1, ... in a fixed order (no randomness).
    The scale is untouched; only the tissue share of the mosaic changes. An image with no tissue
    tile keeps the white fill."""
    from src.data.wsi import (assemble_mosaic, extract_tiles, grid_side, pad_to_multiple,
                              select_tiles, tissue_fraction, tissue_scores)
    grid_side(n_tiles)
    img = pad_to_multiple(img, tile)
    scores = tissue_scores(img, tile)
    idx = select_tiles(scores, n_tiles)
    tiles = extract_tiles(img, tile, idx[scores[idx] > 0])
    own = [t for t in tiles if tissue_fraction(t) >= MIN_TISSUE_TILE]
    out = list(tiles)
    k = 0
    while own and len(out) < n_tiles:
        k = k % 7 + 1
        for t in own:
            if len(out) < n_tiles:
                out.append(d4(t, k))
    stack = np.stack(out) if out else np.empty((0, tile, tile, img.shape[2]), img.dtype)
    return assemble_mosaic(stack, n_tiles)
