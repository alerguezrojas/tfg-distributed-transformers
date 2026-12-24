"""Copias entre particiones: qué cuenta como copia y qué se dice de cada partición."""
import json

import numpy as np
import pytest

from src.analysis.copies import FRAMED, detail, find_copies, summarise
from src.explore import copies

RNG = np.random.default_rng(0)


def _pictures(n=40, side=28):
    """Texturas distintas, suavizadas para que tengan detalle y no solo ruido."""
    x = RNG.normal(size=(n, side + 2, side + 2))
    x = sum(x[:, i:i + side, j:j + side] for i in range(3) for j in range(3))
    return np.clip(128 + 20 * x, 0, 255).astype(np.uint8)


def test_different_pictures_are_not_copies():
    assert find_copies(_pictures(), FRAMED) == []


def test_identical_and_retouched_pictures_are():
    x = _pictures()
    x[5] = x[1]
    x[9] = np.clip(x[2].astype(int) + 6 + RNG.integers(-3, 4, x[2].shape), 0, 255)       # más clara y con ruido
    assert sorted(map(sorted, find_copies(x, FRAMED))) == [[1, 5], [2, 9]]


def test_a_shared_frame_does_not_make_a_copy():
    """Todas con el mismo borde marcado, como las retinas: se parecen mucho, pero ninguna destaca."""
    x = _pictures()
    x = (128 + (x.astype(float) - 128) * 0.15).astype(np.uint8)
    x[:, :4], x[:, -4:] = 0, 0
    d = detail(x)
    assert (d @ d.T)[~np.eye(len(x), dtype=bool)].min() > FRAMED.min_similarity
    assert find_copies(x, FRAMED) == []


def test_plain_pictures_are_not_compared():
    x = np.stack([np.full((28, 28), v, np.uint8) for v in range(100, 130)])
    x[:, 3, 3] += 5         # la misma mota en todas
    assert find_copies(x, FRAMED) == []


def test_only_what_is_also_in_train_leaks():
    split = np.array(["train", "train", "val", "test", "test", "test"])
    labels = np.array([0, 1, 0, 1, 1, 0])
    r = summarise([[0, 2, 3], [4, 5]], split, labels)
    assert (r.groups, r.different_label) == (2, 2)
    assert r.splits["train"].copies == 1 and r.splits["train"].in_train == ()
    assert r.splits["val"].in_train == (2,)
    assert (r.splits["test"].copies, r.splits["test"].in_train) == (3, (3,))


def test_medmnist_is_scanned_and_saved(tmp_path):
    x = _pictures(60)
    x[50] = x[3]
    np.savez(tmp_path / "breastmnist.npz", train_images=x[:40], val_images=x[40:48], test_images=x[48:],
             train_labels=np.zeros((40, 1)), val_labels=np.zeros((8, 1)), test_labels=np.ones((12, 1)))
    found = copies.scan("medmnist_breast", tmp_path)
    assert found["splits"]["test"] == {"n": 12, "copies": 1, "in_train": [2]}
    assert (found["groups"], found["different_label"]) == (1, 1)
    file = tmp_path / "copies.json"
    assert copies.report("medmnist_breast", file) is None
    copies.save("medmnist_breast", found, file)
    copies.save("medmnist_a", found, file)
    assert copies.report("medmnist_breast", file) == found
    assert list(json.loads(file.read_text())) == ["medmnist_a", "medmnist_breast"]


def test_a_dataset_without_reader_or_images_says_so(tmp_path):
    for name in ("bigearthnet", "medmnist_breast", "panda"):
        with pytest.raises(copies.NotSupported, match=name):
            copies.scan(name, tmp_path)
