"""The measures of scripts/explanation_fidelity_study.py on maps with a known answer."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import explanation_fidelity_study as study  # noqa: E402


def test_the_marked_parts_are_the_strongest_and_are_covered_with_the_mean():
    maps = torch.zeros(2, 7, 7)
    maps[0, 0, 0], maps[1, 6, 6] = 1.0, 1.0
    cells = study.marked(maps)
    assert cells.shape == (2, study.FINE, study.FINE)
    assert cells.flatten(1).sum(1).tolist() == [39, 39]             # 20 % of 196
    assert cells[0, 0, 0]
    assert not cells[0, 13, 13]
    assert cells[1, 13, 13]
    images = torch.rand(2, 3, 28, 28)
    out = study.covered(images, cells)
    assert torch.allclose(out[0, :, 0, 0], images[0].mean(dim=(1, 2)))
    assert torch.equal(out[0, :, 27, 27], images[0, :, 27, 27])


def test_the_centre_is_the_same_disc_for_any_image():
    cells = study.marked(study.centre(torch.rand(2, 3, 28, 28)))
    assert torch.equal(cells[0], cells[1])
    assert cells[0, 6, 6]
    assert not cells[0, 0].any()


def test_rank_correlation():
    a = torch.arange(9.0).view(1, 3, 3)
    assert study.rank_correlation(a, a ** 3).item() == pytest.approx(1.0)
    assert study.rank_correlation(a, -a).item() == pytest.approx(-1.0)
    assert study.rank_correlation(a, torch.ones_like(a)).isnan().all()


def test_shuffled_keeps_the_values_and_the_original():
    net = torch.nn.Linear(16, 16)
    before = net.weight.clone()
    other = study.shuffled(net)
    assert torch.equal(net.weight, before)
    assert not torch.equal(other.weight, before)
    assert torch.equal(other.weight.flatten().sort().values, before.flatten().sort().values)
