"""Fichas de presentación (src/data/cards.py) frente al registro, y la parte pura que enseña la página
Dataset: la galería de BigEarthNet extraída de Streamlit, los perfiles de máquina y el ranking."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.cards import CARDS, card_of
from src.data.registry import available_datasets, get_dataset_spec
from src.web import dataset_local as local
from src.web.data_paths import dataset_location, dataset_root, root_key
from src.web.dataset_stats import class_gallery_index


def test_every_registered_dataset_has_a_card_and_the_reverse():
    assert set(available_datasets()) == set(CARDS)


@pytest.mark.parametrize("name", sorted(CARDS))
def test_a_card_does_not_contradict_its_spec(name):
    card, spec = CARDS[name], get_dataset_spec(name)
    assert card.name == spec.name
    assert (card.negative_class is not None) == (spec.task == "binary")
    assert card.external == (name in ("sicapv2", "arvaniti_tma"))
    assert all(n > 0 for _, n in card.sizes) and [s for s, _ in card.sizes] == sorted(
        (s for s, _ in card.sizes), key=("train", "val", "test").index)


def test_providers_of_the_card_are_the_ones_of_the_reader():
    from src.data import panda
    assert set(CARDS["panda"].providers) == set(panda.PROVIDERS)
    assert not CARDS["sicapv2"].providers


def test_medmnist_binary_positive_is_label_0_and_flags_match_the_subsets():
    from src.data import medmnist
    for name, subset in medmnist.SUBSETS.items():
        assert local.medmnist_flag(name) == subset.flag
        if subset.task == "binary":
            assert subset.positive_label == 0      # dataset_local counts label 0 as the positive class
            assert CARDS[name].negative_class == subset.labels[1]


def test_reference_sizes_are_those_the_split_constants_say():
    from src.web.dataset_stats import SPLIT_SIZES
    assert dict(CARDS["bigearthnet"].sizes) == {"train": SPLIT_SIZES["train"], "val": SPLIT_SIZES["val"],
                                                "test": SPLIT_SIZES["test"]}


def test_a_dataset_without_a_card_gets_an_empty_one():
    card = card_of("brand_new")
    assert card.sizes == () and card.license is None and card.total == 0


def test_class_gallery_gives_each_class_a_distinct_patch_and_counts_the_alias(tmp_path):
    long_name = "Land principally occupied by agriculture, with significant areas of natural vegetation"
    df = pd.DataFrame({
        "patch_id": ["p1", "p2", "p3", "p4", "p5"],
        "labels": [np.array(["Urban fabric", "Arable land"]), np.array(["Arable land", long_name]),
                   np.array(["Arable land"]), np.array(["Marine waters"]), np.array([long_name])],
        "split": ["train", "train", "train", "validation", "train"]})
    path = tmp_path / "metadata.parquet"
    df.to_parquet(path)
    avg, items = class_gallery_index(path)
    assert avg == pytest.approx(6 / 4)
    by_class = {c: (n, pct, pid, labs) for c, n, pct, pid, labs in items}
    assert set(by_class) == {"Urban fabric", "Arable land", "Land principally occupied by agriculture"}
    assert by_class["Urban fabric"][2] == "p1" and by_class["Arable land"][2] == "p2"      # p1 was taken
    assert by_class["Land principally occupied by agriculture"][:3:2] == (2, "p5")      # p2 went to Arable land
    assert by_class["Arable land"][0] == 3 and by_class["Arable land"][1] == pytest.approx(75.0)
    assert class_gallery_index(tmp_path / "missing.parquet") == (0.0, [])


# ── machine profiles ───────────────────────────────────────────────────────────

def _profile(folder, name, roots):
    folder.mkdir(exist_ok=True)
    body = f"env: {name}\ndata_roots:\n" + "".join(f"  {k}: {v}\n" for k, v in roots.items())
    (folder / f"{name}.yaml").write_text(body, encoding="utf-8")


def test_medmnist_subsets_find_the_family_entry_and_the_profile_is_named(tmp_path):
    data = tmp_path / "mm"
    data.mkdir()
    _profile(tmp_path / "machines", "pc", {"medmnist": data})
    env = {"PARAVIT_MACHINE": "pc"}
    assert root_key("medmnist_derma") == "medmnist" and root_key("panda") == "panda"
    assert dataset_location("medmnist_derma", env, tmp_path / "machines") == ("pc", data)
    assert dataset_root("medmnist_path", env, tmp_path / "machines") == data
    assert dataset_location("panda", env, tmp_path / "machines") is None
    _profile(tmp_path / "machines", "pc", {"medmnist": tmp_path / "gone"})
    assert dataset_location("medmnist_derma", env, tmp_path / "machines") is None      # a path that does not exist


def test_only_a_bare_file_name_is_ever_joined_to_a_mosaic_folder(tmp_path):
    folder = tmp_path / "m"
    folder.mkdir()
    assert local._mosaic(folder, "../../etc/passwd") == folder / "passwd.jpg"
    assert local._mosaic(folder, "abc") == folder / "abc.jpg"


def test_only_the_datasets_loaded_whole_into_memory_say_so():
    """MedMNIST reads its .npz into arrays (``MedMNISTDataset``); the rest read a file per image,
    so the predictor keeps their disk floor."""
    from src.data.cards import CARDS
    assert {n for n, c in CARDS.items() if c.in_memory} == {
        "medmnist_breast", "medmnist_derma", "medmnist_path", "medmnist_chest"}
