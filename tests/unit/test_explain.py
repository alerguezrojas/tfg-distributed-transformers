"""Occlusion maps (src/explain.py): a network that looks at a known place gives a known map."""
import pytest
import torch

from src import explain as X


def corner(images: torch.Tensor) -> torch.Tensor:
    """Two classes: the first is as likely as the top left quarter of the image is bright."""
    p = images[:, :, :8, :8].mean(dim=(1, 2, 3))
    return torch.stack([p, 1 - p], dim=1)


def bright_corner(side=16):
    image = torch.zeros(3, side, side)
    image[:, :8, :8] = 1.0
    return image


def test_the_map_finds_the_part_the_network_looks_at():
    e = X.occlusion(corner, bright_corner(), 0, grid=4, batch=3)
    assert e.drops.shape == (2, 4, 4)
    assert (e.drops[0, :2, :2] > 0.15).all()                    # a quarter of the corner, now at the mean
    assert e.drops[0].flatten().sort(descending=True).values[4:].abs().max() < 1e-6
    assert torch.allclose(e.drops[1], -e.drops[0], atol=1e-6)   # every class comes out of the same sweep
    assert e.check.before == pytest.approx(1.0)
    assert e.check.covered == pytest.approx(3 / 16)
    assert e.check.hot < e.check.moved
    assert e.check.clear


def test_a_network_that_looks_nowhere_has_no_clear_map():
    flat = X.occlusion(lambda x: torch.full((len(x), 2), 0.5), torch.rand(3, 16, 16), 0, grid=4)
    assert flat.drops.abs().max() == 0
    assert not flat.check.clear
    spread = X.occlusion(lambda x: x.mean(dim=(1, 2, 3))[:, None].repeat(1, 2), torch.ones(3, 16, 16), 0)
    assert not spread.check.clear


@pytest.mark.parametrize("grid", range(3, 9))
def test_the_check_covers_four_different_places(grid):
    mask = torch.zeros(grid, grid, dtype=torch.bool)
    mask[0, 0] = True
    places = X.moved(mask)
    assert len({tuple(p.flatten().tolist()) for p in (mask, *places)}) == (5 if grid > 3 else len(places) + 1)
    assert (places.flatten(1).sum(1) == 1).all()


def test_a_clear_map_uses_all_the_colour_even_if_each_part_moves_little():
    """In a saturated answer a part alone moves tenths of a point."""
    assert X.full_colour(0.004, clear=True) == pytest.approx(0.004)
    assert X.full_colour(0.004, clear=False) == pytest.approx(X.FULL_COLOUR)
    assert X.full_colour(0.0, clear=True) == pytest.approx(X.FULL_COLOUR)
    assert X.full_colour(0.3, clear=False) == pytest.approx(0.3)


def test_the_absence_of_a_class_is_explained_with_the_sign_changed():
    """Binary task under its threshold: what is held up is the 'no'."""
    def one(images):
        return corner(images)[:, :1]
    image = 1 - bright_corner()                                 # dark corner: the class is absent
    e = X.occlusion(one, image, 0, negative=True, grid=4)
    assert e.check.before == pytest.approx(1.0)
    assert e.check.hot < e.check.moved
    assert (e.drops[0, :2, :2] < 0).all()                       # covering it makes the class more likely


def test_cover_uses_the_mean_and_only_the_cells_asked():
    image = torch.arange(3 * 10 * 10, dtype=torch.float32).view(3, 10, 10)
    cells = torch.zeros(1, 4, 4, dtype=torch.bool)
    cells[0, 0, 3] = True
    out = X.cover(image, cells)[0]
    changed = (out != image).any(dim=0)
    assert changed[:3, 8:].all()
    assert changed.sum() == changed[:3, 8:].numel()
    assert torch.allclose(out[:, 0, 9], image.mean(dim=(1, 2)))


def test_the_grid_follows_the_tiles_and_the_time():
    assert X.grids_for(None) == X.GRIDS
    assert X.grids_for(15) == X.GRIDS
    assert X.grids_for(1) == X.GRIDS
    assert X.grids_for(16) == (8, 4)
    assert X.grids_for(36) == (6,)
    image = torch.zeros(3, 16, 16)
    assert X.grid_that_fits(corner, image, 1e6) == 7
    assert X.grid_that_fits(corner, image, 0.0) is None
