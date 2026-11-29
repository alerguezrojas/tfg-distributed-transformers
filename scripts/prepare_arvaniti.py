"""Prepare the Arvaniti / Zurich TMA set as an external validation set in the PANDA format.

Each TMA spot (a 3100 x 3100 px JPEG at 40x, 0.23 µm/px) is one "biopsy": it is rescaled to the
physical scale of PANDA's level 1 (~1.88 µm/px: factor ~0.122, ~379 px, i.e. about 1.5 tiles
per side), its 256 px tiles are selected as in PANDA (``make_mosaic``) and pasted in a 6x6
mosaic whose empty tiles are white, exactly what PANDA does with biopsies of fewer tiles.

The Gleason score of each spot comes from its pixel mask (``src.data.external_prostate.
mask_to_gleason``: primary = largest pattern, secondary = the next with >= 5 % of the cancer
area, benign if < 1 % of the tissue is cancer) and then goes to ISUP. The test spots (TMA 80)
have two pathologists: ``isup_grade`` is pathologist 1 and ``isup_grade_p2`` pathologist 2.

Usage:
    uv run python scripts/prepare_arvaniti.py --root /media/alejandro/SSD/datasets/arvaniti_tma
Writes ``mosaics_36x256/``, ``train.csv``, ``splits.csv`` (all "test") and
``splits_tma80.csv`` (only the two-pathologist cohort as "test").
``--fill repeat`` fills the empty slots with D4 copies of the core's tiles instead of white
(folder ``mosaics_<n>x<tile>_repeat``).
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.external_prostate import (  # noqa: E402
    ARVANITI_UM_PER_PX, gleason_label, gleason_to_isup, make_mosaic_repeat, mask_to_gleason,
    rescale, scale_factor)
from src.data.wsi import grid_side, make_mosaic, tissue_fraction  # noqa: E402

JPEG_QUALITY = 95
COHORT = {"ZT76": "val", "ZT80": "test"}     # paper: train 111/199/204, val 76, test 80


def cohort_of(core_id: str) -> str:
    return COHORT.get(core_id.split("_")[0], "train")


def label_of(path: Path) -> tuple[int, int] | None:
    """Gleason (primary, secondary) of a mask file; None if it is missing or has no tissue."""
    return mask_to_gleason(np.asarray(Image.open(path))) if path.exists() else None


def process_one(job: tuple) -> tuple[str, str, str, float]:
    core, src, out_dir, tile, n_tiles, fill = job
    dest = Path(out_dir) / f"{core}.jpg"
    if dest.exists():
        return core, "skipped", "", float("nan")
    try:
        img = np.asarray(Image.open(src).convert("RGB"))
        small = rescale(img, scale_factor(ARVANITI_UM_PER_PX))
        mosaic = (make_mosaic_repeat if fill == "repeat" else make_mosaic)(small, tile, n_tiles)
        tmp = dest.with_suffix(".tmp")
        Image.fromarray(mosaic).save(tmp, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
        tmp.replace(dest)
        return core, "done", "", tissue_fraction(mosaic)
    except Exception as exc:
        return core, "error", f"{type(exc).__name__}: {exc}", float("nan")


def build_labels(root: Path) -> pd.DataFrame:
    """One row per spot that has an image and a mask with tissue."""
    rows = []
    for jpg in sorted(root.glob("ZT*/*.jpg")):
        core = jpg.stem
        if cohort_of(core) == "test":
            g1 = label_of(root / "Gleason_masks_test_pathologist1" / f"mask1_{core}.png")
            g2 = label_of(root / "Gleason_masks_test_pathologist2" / f"mask2_{core}.png")
        else:
            g1, g2 = label_of(root / "Gleason_masks_train" / f"mask_{core}.png"), None
        if g1 is None:
            continue
        row = {"image_id": core, "data_provider": core.rsplit("_", 2)[0],
               "isup_grade": gleason_to_isup(*g1), "gleason_score": gleason_label(*g1),
               "cohort": cohort_of(core), "source": str(jpg)}
        if g2 is not None:
            row.update(isup_grade_p2=gleason_to_isup(*g2), gleason_score_p2=gleason_label(*g2))
        rows.append(row)
    df = pd.DataFrame(rows)
    for col in ("isup_grade_p2", "gleason_score_p2"):
        if col not in df:
            df[col] = pd.NA
    df["isup_grade_p2"] = df["isup_grade_p2"].astype("Int64")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Arvaniti TMA: PANDA-format mosaics and labels")
    parser.add_argument("--root", required=True, type=Path,
                        help="Folder with ZT*/ and Gleason_masks_*/")
    parser.add_argument("--out", type=Path, default=None, help="Default: <root>/mosaics_<n>x<tile>")
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--n-tiles", type=int, default=36, help="Perfect square (36 → 6x6)")
    parser.add_argument("--fill", choices=("blank", "repeat"), default="blank",
                        help="Empty slots of the mosaic: white (default, what PANDA does) or copies "
                             "of the core's own tissue tiles under D4 (to <root>/mosaics_<n>x<tile>_repeat)")
    parser.add_argument("--workers", type=int, default=4, help="Processes (max 6: RAM)")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N spots (test)")
    args = parser.parse_args()
    grid_side(args.n_tiles)
    root = args.root.expanduser()
    suffix = "_repeat" if args.fill == "repeat" else ""
    out = (args.out or root / f"mosaics_{args.n_tiles}x{args.tile}{suffix}").expanduser()
    out.mkdir(parents=True, exist_ok=True)

    labels = build_labels(root)
    if args.limit:
        labels = labels.head(args.limit)
    jobs = [(r.image_id, r.source, str(out), args.tile, args.n_tiles, args.fill) for r in labels.itertuples()]
    failed, tissue = [], []
    with ProcessPoolExecutor(max_workers=min(args.workers, 6)) as pool:
        for core, status, msg, frac in tqdm(pool.map(process_one, jobs, chunksize=4),
                                            total=len(jobs), desc="mosaics", unit="spot"):
            if status == "error":
                failed.append((core, msg))
            elif status == "done":
                tissue.append(frac)
    for core, msg in failed:
        print(f"ERROR {core}: {msg}")
    labels = labels[~labels["image_id"].isin({c for c, _ in failed})].drop(columns="source")
    labels = labels.sort_values("image_id", ignore_index=True)
    labels.to_csv(root / "train.csv", index=False)
    labels.assign(split="test")[["image_id", "split"]].to_csv(root / "splits.csv", index=False)
    only_tma80 = np.where(labels["cohort"] == "test", "test", "train")
    labels.assign(split=only_tma80)[["image_id", "split"]].to_csv(root / "splits_tma80.csv",
                                                                  index=False)
    mean = f", tissue {sum(tissue) / len(tissue):.0%}" if tissue else ""
    print(f"{len(labels)} spots ({len(failed)} errors){mean}; ISUP: "
          f"{labels['isup_grade'].value_counts().sort_index().to_dict()}")
    test = labels[labels["cohort"] == "test"]
    print(f"TMA 80 (test): {len(test)} spots; p1 {test['isup_grade'].value_counts().sort_index().to_dict()}"
          f"; p2 {test['isup_grade_p2'].astype(int).value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
