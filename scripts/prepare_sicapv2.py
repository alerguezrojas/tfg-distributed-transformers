"""Prepare SICAPv2 as an external validation set in the PANDA format.

SICAPv2 ships 18 783 patches of 512 px at 10x (~0.92 µm/px, 50 % overlap, > 20 % tissue) of 155
slides, plus the Gleason score (primary + secondary) of each slide. For every slide this script
pastes its patches back at their positions (``xini``/``yini`` in 40x pixels), rescales them to the
physical scale of PANDA's level 1 (~1.88 µm/px: factor ~0.49, a patch becomes ~251 px), keeps the
``--n-tiles`` darkest 256 px tiles (``src.data.wsi.make_mosaic``, the PANDA criterion) and saves
a 6x6 mosaic (1536 px) as JPEG. It also writes ``train.csv`` (``image_id``, ``data_provider``,
``isup_grade``, ``gleason_score`` + ``patient_id``, ``partition``) and ``splits.csv`` (all "test").

Usage:
    uv run python scripts/prepare_sicapv2.py --root /media/alejandro/SSD/datasets/sicapv2 --workers 4

SICAPv2 slides are annotated regions, not whole biopsies (docs/datasets/sicapv2.md).
"""
import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.external_prostate import (  # noqa: E402
    gleason_label, gleason_to_isup, parse_patch_name, read_xlsx_rows, slide_canvas)
from src.data.wsi import grid_side, make_mosaic, tissue_fraction  # noqa: E402

JPEG_QUALITY = 95


def slide_labels(base: Path) -> pd.DataFrame:
    """``wsi_labels.xlsx`` → slide_id, patient_id, Gleason primary/secondary, ISUP."""
    rows = read_xlsx_rows(base / "wsi_labels.xlsx")
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df["primary"] = df["Gleason_primary"].astype(int)
    df["secondary"] = df["Gleason_secondary"].astype(int)
    df["isup_grade"] = [gleason_to_isup(p, s) for p, s in zip(df["primary"], df["secondary"])]
    df["gleason_score"] = [gleason_label(p, s) for p, s in zip(df["primary"], df["secondary"])]
    return df


def official_partition(base: Path) -> dict[str, str]:
    """slide_id → 'train' | 'test' according to the official patient-based tables."""
    out: dict[str, str] = {}
    for name in ("Train", "Test"):
        for row in read_xlsx_rows(base / "partition" / "Test" / f"{name}.xlsx")[1:]:
            out[row[0].split("_Block_Region")[0]] = name.lower()
    return out


def process_one(job: tuple) -> tuple[str, str, str, float]:
    slide, patches, out_dir, tile, n_tiles = job
    dest = Path(out_dir) / f"{slide}.jpg"
    if dest.exists():
        return slide, "skipped", "", float("nan")
    try:
        mosaic = make_mosaic(slide_canvas(patches), tile, n_tiles)
        tmp = dest.with_suffix(".tmp")
        Image.fromarray(mosaic).save(tmp, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
        tmp.replace(dest)
        return slide, "done", "", tissue_fraction(mosaic)
    except Exception as exc:
        return slide, "error", f"{type(exc).__name__}: {exc}", float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="SICAPv2: PANDA-format mosaics, labels, splits")
    parser.add_argument("--root", required=True, type=Path,
                        help="Folder that contains SICAPv2/ (images, wsi_labels.xlsx)")
    parser.add_argument("--out", type=Path, default=None, help="Default: <root>/mosaics_<n>x<tile>")
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--n-tiles", type=int, default=36, help="Perfect square (36 → 6x6)")
    parser.add_argument("--workers", type=int, default=4, help="Processes (max 6: RAM)")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N slides (test)")
    args = parser.parse_args()
    grid_side(args.n_tiles)
    root = args.root.expanduser()
    base = root / "SICAPv2"
    out = (args.out or root / f"mosaics_{args.n_tiles}x{args.tile}").expanduser()
    out.mkdir(parents=True, exist_ok=True)

    labels = slide_labels(base)
    partition = official_partition(base)
    by_slide = defaultdict(list)
    for f in sorted((base / "images").glob("*.jpg")):
        slide, x, y = parse_patch_name(f.stem)
        by_slide[slide].append((str(f), x, y))
    labels = labels[labels["slide_id"].isin(by_slide)]
    if args.limit:
        labels = labels.head(args.limit)

    jobs = [(s, by_slide[s], str(out), args.tile, args.n_tiles) for s in labels["slide_id"]]
    failed, tissue = [], []
    with ProcessPoolExecutor(max_workers=min(args.workers, 6)) as pool:
        for slide, status, msg, frac in tqdm(pool.map(process_one, jobs), total=len(jobs),
                                             desc="mosaics", unit="slide"):
            if status == "error":
                failed.append((slide, msg))
            elif status == "done":
                tissue.append(frac)
    for slide, msg in failed:
        print(f"ERROR {slide}: {msg}")
    labels = labels[~labels["slide_id"].isin({s for s, _ in failed})]

    table = pd.DataFrame({
        "image_id": labels["slide_id"], "data_provider": "sicapv2",
        "isup_grade": labels["isup_grade"], "gleason_score": labels["gleason_score"],
        "patient_id": labels["patient_id"],
        "partition": labels["slide_id"].map(partition).fillna("unknown")})
    table = table.sort_values("image_id", ignore_index=True)
    table.to_csv(root / "train.csv", index=False)
    table.assign(split="test")[["image_id", "split"]].to_csv(root / "splits.csv", index=False)
    mean = f", tissue {sum(tissue) / len(tissue):.0%}" if tissue else ""
    print(f"{len(table)} slides ({len(failed)} errors){mean}; ISUP: "
          f"{table['isup_grade'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
