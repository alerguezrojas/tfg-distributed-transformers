"""``scripts/map_dataset.py`` de principio a fin con un MedMNIST falso y una red sin pesos (nada se descarga)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import map_dataset as script  # noqa: E402
from src.explore import maps  # noqa: E402

NETWORK = "vit_small_patch16_224.augreg_in21k_ft_in1k"


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """Dark, grey and bright pictures, a class each: any network tells them apart."""
    rng, root = np.random.default_rng(0), tmp_path / "medmnist"
    root.mkdir()
    arrays = {}
    for split, n in (("train", 60), ("val", 30), ("test", 9)):
        y = np.arange(n) % 3
        arrays[f"{split}_images"] = (np.array([20, 120, 220])[y][:, None, None, None] + rng.integers(0, 20, (n, 28, 28, 3))).astype(np.uint8)
        arrays[f"{split}_labels"] = y[:, None]
    np.savez(root / "dermamnist.npz", **arrays)
    monkeypatch.setattr(script, "downloaded_models", lambda: {NETWORK})

    class Mean:
        def __init__(self, name, channels, device):
            assert (name, channels, device.type) == (NETWORK, 3, "cpu")

        def __call__(self, images: torch.Tensor) -> np.ndarray:
            return np.stack([images.mean(dim=(1, 2, 3)).numpy(), np.ones(len(images))], axis=1)

    monkeypatch.setattr(script, "Reader", Mean)
    return root


def _run(root, out, *more):
    script.main(["medmnist_derma", "--machine", "none", "--set", f"data.root={root}", "--set", "data.num_workers=0",
                 "--device", "cpu", "--out", str(out), *more])


def test_from_the_images_to_the_file(machine, tmp_path, capsys):
    _run(machine, tmp_path / "maps")
    said = capsys.readouterr().out
    assert "Imágenes 99/99" in said and "Guardado en" in said
    got = maps.load(maps.path_of("medmnist_derma", tmp_path / "maps"))
    assert got.about.network == NETWORK and got.about.totals == {"train": 60, "val": 30, "test": 9}
    assert got.about.stamp == maps.stamp_of(machine / "dermamnist.npz")
    assert [len(got.of(s)) for s in maps.SPLIT_ORDER] == [60, 30, 9] and got.index[got.of("val")].tolist() == list(range(30))
    assert (got.share == 1).all() and (got.guess == got.labels.argmax(axis=1)).all()
    assert (got.near < 60).all()                                # always of train
    assert got.thumbnail(0)[:2] == b"\xff\xd8"


def test_what_it_refuses(machine, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="ERROR: los pesos de resnet18 no están"):
        _run(machine, tmp_path, "--network", "resnet18")
    with pytest.raises(SystemExit, match="ERROR: .*dermamnist.npz"):
        _run(tmp_path / "nowhere", tmp_path)
    with pytest.raises(SystemExit, match="ERROR: unknown dataset"):
        script.main(["nope", "--machine", "none", "--set", "data.root=/x"])
    with pytest.raises(SystemExit, match="no dice dónde está"):
        script.main(["medmnist_derma", "--machine", "none"])
    monkeypatch.setattr(script.Reader, "__call__", lambda self, x: np.full((len(x), 2), np.nan))
    with pytest.raises(SystemExit, match="no son números"):
        _run(machine, tmp_path)


def test_a_sample_spread_over_the_split(machine, tmp_path, monkeypatch):
    monkeypatch.setitem(script.MOST, "train", 31)
    _run(machine, tmp_path)
    got = maps.load(maps.path_of("medmnist_derma", tmp_path))
    index = got.index[got.of("train")]
    assert len(index) == 31 and index[0] == 0 and index[-1] == 59 and got.about.totals["train"] == 60


def test_the_class_of_a_dataset_of_one_class():
    assert script.one_class(np.array([[1], [0]])).tolist() == [0, 1]
    assert script.one_class(np.array([[0, 1], [1, 0]])).tolist() == [1, 0]


def test_the_photo_has_the_colours_of_the_image():
    """What each dataset subtracts and divides by, a different amount in each channel, is undone."""
    from torchvision import transforms as T
    image = torch.rand(3, 8, 8)
    std, mean = script.colours(T.Compose([T.Resize(8), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]))
    given = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(image)
    assert torch.allclose(given * std + mean, image, atol=1e-6)
    std, mean = script.colours(None)
    assert torch.equal(image * std + mean, image)
