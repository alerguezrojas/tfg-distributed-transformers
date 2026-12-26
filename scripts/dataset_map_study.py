"""How much the map of a dataset gets right (docs/diseno_mapa.md), against the runs already trained and labels changed on purpose.

Reads the maps that ``scripts/map_dataset.py`` saved and the runs of ``logs/`` that kept their answers for the whole
validation. For each dataset:

* how often the runs fail the images of val, by how many of their neighbours are of their class;
* whether the classes that are mixed before training are the ones confused afterwards (rank correlation over the pairs);
* with 3 % of the labels of train changed at random, how many of the images pointed out are changed ones and how
  many of those it finds;
* how many images of test are farther from train than nearly all of val.

Usage:
    uv run python scripts/dataset_map_study.py medmnist_derma medmnist_path [--maps jobs/maps] [--logs-root .]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analysis import dataset_map as dm  # noqa: E402
from src.analysis.io import list_epochs, load_epoch  # noqa: E402
from src.explore import maps  # noqa: E402
from src.explore.dataset_view import inspect_dir_of  # noqa: E402
from src.runs.run_registry import discover_runs  # noqa: E402

CHANGED = 0.03
REPEATS = 20


def answers(root: Path, found: maps.SavedMap) -> list[np.ndarray]:
    """The class each run gave to the images of val in the map, at the last epoch that kept all of them."""
    val, out = found.of("val"), []
    truth = found.labels[val].argmax(axis=1)
    for run in discover_runs(root):
        folder = inspect_dir_of(run) if run.dataset == found.about.dataset else None
        for epoch in reversed(list_epochs(folder) if folder else []):
            data = load_epoch(folder, epoch)
            if data is None or data.val_probs is None:
                continue
            if len(data.val_probs) == found.about.totals["val"] and (np.asarray(data.val_targets)[found.index[val]].argmax(axis=1) == truth).all():
                out.append(np.asarray(data.val_probs)[found.index[val]].argmax(axis=1))
            break
    return out


def ranks(v: np.ndarray) -> np.ndarray:
    return np.array([(v < x).sum() + ((v == x).sum() - 1) / 2 for x in v])


def against_runs(found: maps.SavedMap, given: list[np.ndarray]) -> None:
    val = found.of("val")
    truth, c = found.labels[val].argmax(axis=1), found.labels.shape[1]
    fails = np.mean([g != truth for g in given], axis=0)
    share = found.share[val]
    print(f"  {len(given)} runs, fail {fails.mean():.1%} of the images looked at")
    for name, some in (("none", share < 0.05), ("some", (share > 0.05) & (share < 0.95)), ("all", share > 0.95)):
        print(f"    {name:4s} of its neighbours of its class: {some.sum():5d} images, fail {fails[some].mean() if some.any() else float('nan'):.1%}")
    before, after = np.zeros((c, c)), np.zeros((c, c))
    near = found.labels.argmax(axis=1)[found.near[val]]
    for k in range(near.shape[1]):
        np.add.at(before, (truth, near[:, k]), 1)
    for g in given:
        np.add.at(after, (truth, g), 1)
    rows = np.bincount(truth, minlength=c) >= dm.MIN_CLASS
    pairs = rows[:, None] & ~np.eye(c, dtype=bool)
    per = [(m / np.maximum(m.sum(axis=1, keepdims=True), 1))[pairs] for m in (before, after)]
    print(f"    mixed before and confused after, rank correlation over {pairs.sum()} pairs: "
          f"{np.corrcoef(ranks(per[0]), ranks(per[1]))[0, 1]:.2f}")


def changed_labels(found: maps.SavedMap, classes: np.ndarray) -> None:
    train, rng = found.of("train"), np.random.default_rng(0)
    c, near = int(classes.max()) + 1, found.near[train]
    got = {need: [] for need in (10, 9, 8, 7)}
    for _ in range(REPEATS):
        flip = rng.choice(train, int(CHANGED * len(train)), replace=False)
        now = classes.copy()
        now[flip] = (now[flip] + rng.integers(1, c, len(flip))) % c
        votes = np.stack([(now[near] == g).sum(axis=1) for g in range(c)], axis=1)
        guess = votes.argmax(axis=1)
        for need, out in got.items():
            told = (votes.max(axis=1) >= need) & (guess != now[train])
            hit = np.isin(train[told], flip).sum()
            out.append((told.sum(), hit / max(told.sum(), 1), hit / len(flip)))
    print(f"  labels of train changed: {int(CHANGED * len(train))} of {len(train)}")
    for need, out in got.items():
        n, right, finds = np.mean(out, axis=0)
        print(f"    {need} of 10 of one other class: points out {n:5.0f}, changed {right:.0%} of them, finds {finds:.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--maps", type=Path, default=ROOT / "jobs" / "maps")
    parser.add_argument("--logs-root", type=Path, default=ROOT)
    args = parser.parse_args()
    for name in args.datasets:
        found = maps.load(maps.path_of(name, args.maps))
        if found is None:
            print(f"{name}: no map")
            continue
        train, val, test = (found.of(s) for s in ("train", "val", "test"))
        print(f"\n{name} · {found.about.network} · {len(train)} / {len(val)} / {len(test)} images")
        if found.about.task != "multilabel":
            classes = found.labels.argmax(axis=1) if found.labels.shape[1] > 1 else 1 - found.labels[:, 0].astype(int)
            print(f"  copying the neighbours gets {(found.guess[val] == classes[val]).mean():.1%} of val "
                  f"(always the largest class: {np.bincount(classes[val]).max() / len(val):.1%})")
            given = answers(args.logs_root, found) if found.labels.shape[1] > 1 else []
            if given:
                against_runs(found, given)
            changed_labels(found, classes)
        out = dm.beyond(found.far, val, test)
        if out is not None:
            print(f"  test farther from train than 95 % of val: {out:.1%}   (AUC {(found.far[test][:, None] > found.far[val]).mean():.2f})")


if __name__ == "__main__":
    main()
