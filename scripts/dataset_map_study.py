"""How much the map of a dataset gets right (docs/diseno_mapa.md), against the runs already trained and labels changed on purpose.

Reads the maps that ``scripts/map_dataset.py`` saved and the runs of ``logs/`` that kept their answers for the whole
validation. For each dataset:

* how often the runs fail the images of val, by how many of their neighbours are of their class;
* whether the classes that are mixed before training are the ones confused afterwards (rank correlation over the pairs), and
  how often the other class that the page names for each one is the one it is most confused with, against naming the one
  most above chance and naming always the largest;
* with 3 % of the labels of train changed at random, how many of the images pointed out are changed ones and how
  many of those it finds;
* how many images of test are farther from train than nearly all of val, and how often that warns with two equal splits.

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
    """The class each run gave to the images of val in the map, at the last epoch that kept all of them. A run that was
    repeated and answers the same counts once."""
    val, out = found.of("val"), {}
    truth = found.labels[val].argmax(axis=1)
    for run in discover_runs(root):
        folder = inspect_dir_of(run) if run.dataset == found.about.dataset else None
        for epoch in reversed(list_epochs(folder) if folder else []):
            data = load_epoch(folder, epoch)
            if data is None or data.val_probs is None:
                continue
            if len(data.val_probs) == found.about.totals["val"] and (np.asarray(data.val_targets)[found.index[val]].argmax(axis=1) == truth).all():
                given = np.asarray(data.val_probs)[found.index[val]].argmax(axis=1)
                out[given.tobytes()] = given
            break
    return list(out.values())


def ranks(v: np.ndarray) -> np.ndarray:
    return np.array([(v < x).sum() + ((v == x).sum() - 1) / 2 for x in v])


def pairs_of(rows: np.ndarray, columns: np.ndarray, c: int) -> np.ndarray:
    """``(c, c)``: how many times each class of ``columns`` goes with each of ``rows``; 0 with itself."""
    m = np.zeros((c, c))
    np.add.at(m, (rows, columns), 1)
    np.fill_diagonal(m, 0)
    return m


def by_neighbours(found: maps.SavedMap, given: list[np.ndarray], truth: np.ndarray) -> None:
    fails = np.mean([g != truth for g in given], axis=0)
    share = found.share[found.of("val")]
    print(f"  {len(given)} different runs, fail {fails.mean():.1%} of the images looked at")
    for name, some in (("none", share < 0.05), ("some", (share > 0.05) & (share < 0.95)), ("all", share > 0.95)):
        failed = f"{fails[some].mean():.1%}" if some.any() else "-"
        print(f"    {name:4s} of its neighbours of its class: {some.sum():5d} images, fail {failed}")


def by_pairs(found: maps.SavedMap, given: list[np.ndarray], truth: np.ndarray) -> None:
    val, train, c = found.of("val"), found.of("train"), found.labels.shape[1]
    classes = found.labels.argmax(axis=1)
    near = classes[found.near[val]]
    n = np.maximum(np.bincount(truth, minlength=c), 1)[:, None]
    before = pairs_of(np.repeat(truth, near.shape[1]), near.ravel(), c) / (n * near.shape[1])
    after = sum(pairs_of(truth, g, c) for g in given) / n
    pairs = (np.bincount(truth, minlength=c) >= dm.MIN_CLASS)[:, None] & ~np.eye(c, dtype=bool)
    print(f"    mixed before and confused after, rank correlation over {pairs.sum()} pairs: "
          f"{np.corrcoef(ranks(before[pairs]), ranks(after[pairs]))[0, 1]:.2f}")
    usual = np.bincount(classes[train], minlength=c) / len(train)
    rows = [r for r in dm.by_class(found.near, classes, val) if after[r.group].any()]
    real = {r.group: int(after[r.group].argmax()) for r in rows}
    above = np.where(np.eye(c, dtype=bool), -np.inf, before - usual).argmax(axis=1)
    largest = np.where(np.eye(c, dtype=bool), -np.inf, usual[None]).argmax(axis=1)
    print(f"    the class it is most confused with, of {len(rows)}: the page names it in {sum(r.other == real[r.group] for r in rows)}, "
          f"the one most above chance in {sum(int(above[g]) == o for g, o in real.items())}, "
          f"the largest in {sum(int(largest[g]) == o for g, o in real.items())}")


def false_warnings(val: int, test: int, times: int = 20000) -> float:
    """How often :func:`src.analysis.dataset_map.differs` warns when the two splits are alike."""
    rng, warned = np.random.default_rng(0), 0
    for _ in range(times):
        far = rng.random(val + test)
        warned += dm.differs(dm.beyond(far, np.arange(val), np.arange(val, val + test)), val, test)
    return warned / times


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


def one_label(found: maps.SavedMap, logs_root: Path) -> None:
    """What can only be asked of a dataset whose images have one label each."""
    val, several = found.of("val"), found.labels.shape[1] > 1
    classes = found.labels.argmax(axis=1) if several else 1 - found.labels[:, 0].astype(int)
    print(f"  copying the neighbours gets {(found.guess[val] == classes[val]).mean():.1%} of val "
          f"(always the largest class: {np.bincount(classes[val]).max() / len(val):.1%})")
    given = answers(logs_root, found) if several else []
    if given:
        by_neighbours(found, given, classes[val])
        by_pairs(found, given, classes[val])
    changed_labels(found, classes)


def study(found: maps.SavedMap, logs_root: Path) -> None:
    train, val, test = (found.of(s) for s in ("train", "val", "test"))
    print(f"\n{found.about.dataset} · {found.about.network} · {len(train)} / {len(val)} / {len(test)} images")
    if found.about.task != "multilabel":
        one_label(found, logs_root)
    out = dm.beyond(found.far, val, test)
    if out is not None:
        print(f"  test farther from train than 95 % of val: {out:.1%}, warns: {dm.differs(out, len(val), len(test))}. "
              f"Two equal splits of this size would warn {1000 * false_warnings(len(val), len(test)):.0f} times in 1000")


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
        else:
            study(found, args.logs_root)


if __name__ == "__main__":
    main()
