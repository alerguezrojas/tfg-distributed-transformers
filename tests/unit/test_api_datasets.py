"""Páginas de dataset de la web v2 (src/api/datasets.py y /api/datasets): fichas, distribución con su
procedencia, ejemplos y rechazos. Los ficheros de dataset son pequeños y falsos; el registro lo da un
``ProfileStore`` con un trabajador de mentira (nada importa torch)."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.api.datasets import DatasetCatalog  # noqa: E402
from src.api.profiles import ProfileStore  # noqa: E402
from src.data.bigearthnet_classes import CLASSES  # noqa: E402
from src.i18n import THIN  # noqa: E402

STAMP = "02122026_100000"
FAKE_REGISTRY = {
    "bigearthnet": {"classes": list(CLASSES), "task": "multilabel",
                    "in_channels": 3, "ordinal": False},
    "panda": {"classes": [f"ISUP {g}" for g in range(6)], "task": "multiclass", "in_channels": 3, "ordinal": True},
    "medmnist_breast": {"classes": ["malignant"], "task": "binary", "in_channels": 1, "ordinal": False},
    "medmnist_derma": {"classes": ["a", "b", "c"], "task": "multiclass", "in_channels": 3, "ordinal": False},
    "medmnist_chest": {"classes": ["atelectasis", "cardiomegaly"], "task": "multilabel", "in_channels": 1, "ordinal": False},
    "sicapv2": {"classes": [f"ISUP {g}" for g in range(6)], "task": "multiclass", "in_channels": 3, "ordinal": True},
}


def _profiles(tmp_path, registry=FAKE_REGISTRY):
    def run(args):
        assert args == ["catalog"]
        return registry
    return ProfileStore(tmp_path / "profiles.json", run=run)


def _machine(tmp_path, roots: dict):
    """A machines folder with one profile 't' whose data_roots are ``roots``."""
    folder = tmp_path / "machines"
    folder.mkdir(exist_ok=True)
    lines = ["env: t", "data_roots:"] + [f"  {k}: {v}" for k, v in roots.items()] if roots else ["env: t", "data_roots: {}"]
    (folder / "t.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def _client(tmp_path, roots=None, registry=FAKE_REGISTRY) -> TestClient:
    machines = _machine(tmp_path, roots or {})
    app = create_app(tmp_path, dist=tmp_path / "no-dist")
    app.state.datasets = DatasetCatalog(app.state.store, _profiles(tmp_path, registry),
                                        environ={"PARAVIT_MACHINE": "t"}, machines_dir=machines)
    return TestClient(app, base_url="http://127.0.0.1")


def _panda(tmp_path):
    root = tmp_path / "panda"
    (root / "mosaics_l1_16x256").mkdir(parents=True)
    rows = []
    for i, (grade, split, prov) in enumerate([(0, "train", "radboud"), (0, "train", "karolinska"),
                                              (0, "train", "radboud"), (1, "train", "radboud"),
                                              (2, "val", "karolinska"), (5, "test", "radboud")]):
        rows.append({"image_id": f"img{i}", "data_provider": prov, "isup_grade": grade,
                     "gleason_score": "3+4"})
        Image.new("RGB", (1024, 1024), (200, 100 + i, 50)).save(root / "mosaics_l1_16x256" / f"img{i}.jpg")
    pd.DataFrame(rows).to_csv(root / "train.csv", index=False)
    pd.DataFrame({"image_id": [r["image_id"] for r in rows],
                  "split": ["train", "train", "train", "train", "val", "test"]}).to_csv(root / "splits.csv", index=False)
    return root


def _medmnist(tmp_path):
    root = tmp_path / "medmnist"
    root.mkdir()
    rng = np.random.default_rng(0)

    def save(flag, shape, labels):
        arrays = {}
        for split, lab in labels.items():
            arrays[f"{split}_images"] = rng.integers(0, 255, (len(lab), *shape), dtype=np.uint8)
            arrays[f"{split}_labels"] = np.asarray(lab)
        np.savez_compressed(root / f"{flag}.npz", **arrays)

    # breast: label 0 = malignant (the positive class), 1 = normal or benign
    save("breastmnist", (28, 28), {"train": [[0], [1], [1], [1]], "val": [[0], [1]], "test": [[1], [1], [0]]})
    save("dermamnist", (28, 28, 3), {"train": [[0], [1], [1], [2], [2], [2]], "val": [[1]], "test": [[2]]})
    save("chestmnist", (28, 28), {"train": [[1, 0], [1, 1], [0, 0]], "val": [[1, 0]], "test": [[0, 1]]})
    return root


def _bigearthnet(tmp_path):
    """Four patches; one class is stored under its long CORINE name (the alias of the metadata)."""
    long_name = "Land principally occupied by agriculture, with significant areas of natural vegetation"
    root = tmp_path / "bigearthnet"
    meta = pd.DataFrame({
        "patch_id": ["S2_a_1_1", "S2_a_1_2", "S2_a_1_3", "S2_a_2_1"],
        "labels": [np.array(["Urban fabric", "Arable land"]), np.array(["Arable land", long_name]),
                   np.array(["Arable land", "Marine waters"]), np.array(["Marine waters"])],
        "split": ["train", "train", "validation", "test"]})
    root.mkdir()
    meta.to_parquet(root / "metadata.parquet")
    (root / "BigEarthNet-S2").mkdir()
    return root


def _run_with_monitor(tmp_path, dataset="medmnist_derma"):
    """A finished run of ``dataset`` whose monitor left the validation targets of 6 samples."""
    folder = tmp_path / "logs" / "local" / dataset / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True)
    (folder / f"train_{STAMP}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    events = [{"type": "run_start", "dataset": dataset, "task": "multiclass", "classes": ["a", "b", "c"],
               "n_train": 10, "n_val": 6},
              {"type": "run_end", "status": "completed", "total_time_s": 2.0}]
    (folder / f"events_{STAMP}.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    d = folder / f"inspect_{STAMP}"
    d.mkdir()
    np.savez(d / "monitor_set.npz", indices=np.arange(4), targets=np.eye(3, dtype=np.uint8)[[0, 1, 2, 0]],
             classes=np.array(["a", "b", "c"]), task=np.array("multiclass"))
    np.savez(d / "epoch_001.npz", probs=np.zeros((4, 3), np.float16), loss=np.zeros(4, np.float32),
             val_targets=np.eye(3, dtype=np.uint8)[[0, 0, 0, 1, 2, 2]])


# ── The index ──────────────────────────────────────────────────────────────────

def test_the_index_lists_every_registered_dataset_with_or_without_data(tmp_path):
    c = _client(tmp_path, {"panda": _panda(tmp_path)})
    rows = {r["name"]: r for r in c.get("/api/datasets").json()}
    assert sorted(rows) == sorted(FAKE_REGISTRY)
    assert rows["panda"]["present"] is True and rows["panda"]["n_runs"] == 0 and rows["panda"]["best"] is None
    assert rows["panda"]["sizes"] == {"train": 4, "val": 1, "test": 1} and rows["panda"]["size_source"] == "metadata"
    assert rows["panda"]["task"] == "multiclass" and rows["panda"]["ordinal"] and rows["panda"]["metric_name"] == "QWK"
    # not on this machine: the documented figures, said to be a reference
    assert rows["medmnist_breast"]["present"] is False
    assert rows["medmnist_breast"]["sizes"] == {"train": 546, "val": 78, "test": 156}
    assert rows["medmnist_breast"]["size_source"] == "reference" and rows["medmnist_breast"]["total"] == 780
    assert rows["sicapv2"]["sizes"] == {"train": None, "val": None, "test": 155} and rows["sicapv2"]["external"]
    assert rows["panda"]["headline"] == "6 prostate biopsies graded in 6 ISUP grades"


def test_the_headline_has_the_spanish_thin_space_and_words(tmp_path):
    c = _client(tmp_path)
    en = {r["name"]: r["headline"] for r in c.get("/api/datasets").json()}
    es = {r["name"]: r["headline"] for r in c.get("/api/datasets", headers={"X-Paravit-Lang": "es"}).json()}
    assert en["medmnist_derma"] == "10,015 dermatoscopic images of 3 types of skin lesion"
    assert es["medmnist_derma"] == f"10{THIN}015 imágenes dermatoscópicas de 3 tipos de lesión de piel"
    assert es["bigearthnet"].startswith(f"480{THIN}038 parches Sentinel-2")


def test_best_result_is_the_one_of_runs_best(tmp_path):
    _run_with_monitor(tmp_path)
    c = _client(tmp_path)
    best = {b["dataset"]: b for b in c.get("/api/runs/best").json()}
    row = next(r for r in c.get("/api/datasets").json() if r["name"] == "medmnist_derma")
    assert row["n_runs"] == 1
    if "medmnist_derma" in best:       # the toy run has no metric table: then neither side has a best
        assert row["best"]["run_id"] == best["medmnist_derma"]["run_id"]
        assert row["best"]["best_val"] == best["medmnist_derma"]["best_val"]
    else:
        assert row["best"] is None


# ── One dataset ────────────────────────────────────────────────────────────────

def test_panda_counts_are_the_ones_of_its_files(tmp_path):
    c = _client(tmp_path, {"panda": _panda(tmp_path)})
    v = c.get("/api/datasets/panda").json()
    d = v["distribution"]
    assert d["source"] == "metadata" and "train.csv" in d["source_text"] and not d["approximate"]
    assert d["classes"] == [f"ISUP {g}" for g in range(6)]
    train, val, test = d["splits"]
    assert (train["split"], train["n"], train["counts"]) == ("train", 4, [3, 1, 0, 0, 0, 0])
    assert (val["n"], val["counts"]) == (1, [0, 0, 1, 0, 0, 0]) and test["counts"][5] == 1
    assert train["providers"] == {"karolinska": 1, "radboud": 3}
    assert train["ratio"] is None and train["largest"] == "ISUP 0" and "no samples" in train["reading"]
    assert v["sizes"] == {"train": 4, "val": 1, "test": 1} and v["size_source"] == "metadata"
    assert v["data"]["present"] and v["data"]["profile"] == "t" and v["data"]["key"] == "panda"
    facts = {f["key"]: f["value"] for f in v["facts"]}
    assert facts["task"] == "Multiclass, ordered classes" and facts["providers"] == "Radboud, Karolinska"
    assert facts["machine"] == "Yes, in profile t" and "CC BY-NC-SA" in facts["license"]


def test_panda_reading_of_the_imbalance(tmp_path):
    root = _panda(tmp_path)
    # give every grade at least one train sample so the ratio exists
    meta = pd.read_csv(root / "train.csv")
    extra = pd.DataFrame({"image_id": [f"x{g}" for g in range(2, 6)], "data_provider": "radboud",
                          "isup_grade": [2, 3, 4, 5], "gleason_score": "4+4"})
    pd.concat([meta, extra]).to_csv(root / "train.csv", index=False)
    splits = pd.read_csv(root / "splits.csv")
    pd.concat([splits, pd.DataFrame({"image_id": extra["image_id"], "split": "train"})]).to_csv(root / "splits.csv", index=False)
    train = _client(tmp_path, {"panda": root}).get("/api/datasets/panda").json()["distribution"]["splits"][0]
    assert train["counts"] == [3, 1, 1, 1, 1, 1] and train["ratio"] == pytest.approx(3.0)
    assert train["reading"] == "The largest class, ISUP 0 (3), has 3.0 times the samples of the smallest, ISUP 1 (1)."
    es = _client(tmp_path, {"panda": root}).get("/api/datasets/panda", headers={"X-Paravit-Lang": "es"}).json()
    assert es["distribution"]["splits"][0]["reading"].startswith("La clase mayor, ISUP 0 (3), tiene 3.0 veces")


def test_medmnist_counts_binary_multiclass_and_multilabel(tmp_path):
    c = _client(tmp_path, {"medmnist": _medmnist(tmp_path)})
    breast = c.get("/api/datasets/medmnist_breast").json()["distribution"]
    assert breast["classes"] == ["malignant", "normal, benign"]
    assert [(s["split"], s["n"], s["counts"]) for s in breast["splits"]] == [
        ("train", 4, [1, 3]), ("val", 2, [1, 1]), ("test", 3, [1, 2])]
    derma = c.get("/api/datasets/medmnist_derma").json()["distribution"]
    assert derma["splits"][0]["counts"] == [1, 2, 3] and derma["splits"][0]["labels_per_sample"] is None
    chest = c.get("/api/datasets/medmnist_chest").json()["distribution"]
    assert chest["splits"][0]["counts"] == [2, 1] and chest["splits"][0]["labels_per_sample"] == pytest.approx(1.0)
    assert "several labels" in chest["splits"][0]["reading"]
    assert c.get("/api/datasets/medmnist_derma").json()["data"]["key"] == "medmnist"


def test_bigearthnet_counts_use_the_alias_and_the_mean_labels_per_patch(tmp_path):
    root = _bigearthnet(tmp_path)
    c = _client(tmp_path, {"bigearthnet": f"{{root: {root / 'BigEarthNet-S2'}, metadata_dir: {root}}}"})
    d = c.get("/api/datasets/bigearthnet").json()["distribution"]
    train, val, test = d["splits"]
    by_name = dict(zip(d["classes"], train["counts"]))
    assert (train["split"], train["n"]) == ("train", 2)
    assert {k: v for k, v in by_name.items() if v} == {"Urban fabric": 1, "Arable land": 2,
                                                       "Land principally occupied by agriculture": 1}
    assert train["labels_per_sample"] == pytest.approx(2.0)
    assert (val["split"], val["n"], test["split"], test["n"]) == ("val", 1, "test", 1)
    assert dict(zip(d["classes"], val["counts"]))["Marine waters"] == 1


def test_not_on_this_machine_says_what_is_needed_and_where(tmp_path):
    c = _client(tmp_path)
    v = c.get("/api/datasets/medmnist_breast").json()
    assert v["data"]["present"] is False and v["data"]["profile"] is None
    assert "data_roots.medmnist" in v["data"]["hint"] and "PARAVIT_MACHINE" in v["data"]["hint"]
    assert v["examples"]["available"] is False and v["examples"]["items"] == []
    assert v["distribution"]["source"] == "none" and v["distribution"]["splits"] == []
    assert v["sizes"] == {"train": 546, "val": 78, "test": 156} and v["size_source"] == "reference"
    es = c.get("/api/datasets/medmnist_breast", headers={"X-Paravit-Lang": "es"}).json()
    assert es["data"]["hint"].startswith("Los datos no están en esta máquina")
    assert {f["key"]: f["value"] for f in v["facts"]}["machine"] == "No"


def test_bigearthnet_without_data_uses_the_included_approximate_figures(tmp_path):
    v = _client(tmp_path).get("/api/datasets/bigearthnet").json()
    d = v["distribution"]
    assert d["source"] == "reference" and d["approximate"] is True and "Approximate" in d["source_text"]
    assert len(d["splits"]) == 1 and d["splits"][0]["split"] == "train" and d["splits"][0]["n"] is None
    assert "hint" in v["data"] and "metadata_dir" in v["data"]["hint"]


def test_without_data_the_monitor_of_a_run_gives_the_class_counts(tmp_path):
    _run_with_monitor(tmp_path)
    d = _client(tmp_path).get("/api/datasets/medmnist_derma").json()["distribution"]
    assert d["source"] == "run" and d["run_id"] == STAMP and STAMP in d["source_text"]
    assert d["classes"] == ["a", "b", "c"]
    only = d["splits"][0]
    assert (only["split"], only["n"], only["counts"]) == ("val", 6, [3, 1, 2])
    assert only["ratio"] == pytest.approx(3.0)


def test_the_machine_data_wins_over_the_monitor(tmp_path):
    _run_with_monitor(tmp_path)
    d = _client(tmp_path, {"medmnist": _medmnist(tmp_path)}).get("/api/datasets/medmnist_derma").json()["distribution"]
    assert d["source"] == "metadata" and d["splits"][0]["counts"] == [1, 2, 3]


def test_runs_block_has_the_best_runs_and_counts(tmp_path):
    _run_with_monitor(tmp_path)
    runs = _client(tmp_path).get("/api/datasets/medmnist_derma").json()["runs"]
    assert runs["n_runs"] == 1
    assert runs["n_scored"] == len(runs["best"])        # the toy run has no metric: nothing to rank
    none = _client(tmp_path).get("/api/datasets/panda").json()["runs"]
    assert none == {"metric_name": "QWK", "primary": True, "missing_metric": None, "n_runs": 0, "n_scored": 0, "n_without_metric": 0, "best": [],
                    "worth": [], "near": 0.02}


# ── Pictures ───────────────────────────────────────────────────────────────────

def _jpeg(res) -> Image.Image:
    assert res.status_code == 200 and res.headers["content-type"] == "image/jpeg"
    assert res.content[:2] == b"\xff\xd8"
    return Image.open(io.BytesIO(res.content))


def test_example_pictures_are_small_jpegs_with_a_cache_header(tmp_path):
    c = _client(tmp_path, {"panda": _panda(tmp_path), "medmnist": _medmnist(tmp_path)})
    ex = c.get("/api/datasets/panda").json()["examples"]
    # grades 3 and 4 have no sample; 2 and 5 are only in val and test: the first split that has them
    assert ex["available"] and [e["index"] for e in ex["items"]] == [0, 1, 2, 5]
    assert ex["items"][0]["note"] == "radboud, Gleason 3+4"
    res = c.get("/api/datasets/panda/classes/0/image")
    assert max(_jpeg(res).size) == 384 and res.headers["cache-control"] == "private, max-age=300"
    tiny = _jpeg(c.get("/api/datasets/medmnist_derma/classes/2/image"))
    assert tiny.size == (192, 192)                       # a 28 px image is enlarged
    assert c.get("/api/datasets/medmnist_breast").json()["examples"]["items"][1]["label"] == "normal, benign"
    _jpeg(c.get("/api/datasets/medmnist_breast/classes/1/image"))
    # other API answers stay uncached
    assert c.get("/api/datasets").headers["cache-control"] == "no-store"


def test_bigearthnet_example_has_every_label_of_its_patch(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    root = _bigearthnet(tmp_path)
    patch = root / "BigEarthNet-S2" / "S2_a" / "S2_a_1_1"
    patch.mkdir(parents=True)
    for band in ("B04", "B03", "B02"):
        with rasterio.open(patch / f"S2_a_1_1_{band}.tif", "w", driver="GTiff", height=8, width=8, count=1,
                           dtype="uint16") as dst:
            dst.write(np.full((1, 8, 8), 900, dtype="uint16"))
    c = _client(tmp_path, {"bigearthnet": f"{{root: {root / 'BigEarthNet-S2'}, metadata_dir: {root}}}"})
    items = c.get("/api/datasets/bigearthnet").json()["examples"]["items"]
    assert items[0]["label"] == "Urban fabric" and items[0]["labels"] == ["Urban fabric", "Arable land"]
    _jpeg(c.get("/api/datasets/bigearthnet/classes/0/image"))
    assert c.get("/api/datasets/bigearthnet/classes/1/image").status_code == 404     # that patch has no TIFF here


@pytest.mark.parametrize("path", [
    "/api/datasets/nope", "/api/datasets/nope/classes/0/image", "/api/datasets/..%2f..%2fetc/classes/0/image",
    "/api/datasets/panda%00/classes/0/image", "/api/datasets/PANDA/classes/0/image",
])
def test_unknown_names_are_404_and_never_reach_the_disk(tmp_path, path):
    c = _client(tmp_path, {"panda": _panda(tmp_path)})
    assert c.get(path).status_code == 404


@pytest.mark.parametrize("k, status", [(-1, 404), (6, 404), (999999999999, 404), ("abc", 422), ("1.5", 422), ("%2e%2e", 422)])
def test_bad_class_indexes_are_refused(tmp_path, k, status):
    c = _client(tmp_path, {"panda": _panda(tmp_path)})
    assert c.get(f"/api/datasets/panda/classes/{k}/image").status_code == status


def test_a_class_without_an_example_or_a_dataset_that_is_not_here_is_404(tmp_path):
    c = _client(tmp_path, {"panda": _panda(tmp_path)})
    assert c.get("/api/datasets/panda/classes/3/image").status_code == 404           # no grade 3 sample
    assert c.get("/api/datasets/medmnist_breast/classes/0/image").status_code == 404   # not on this machine
    assert c.get("/api/datasets/panda").json()["examples"]["hint"]


def test_only_get_is_allowed(tmp_path):
    c = _client(tmp_path)
    for method in ("post", "put", "delete"):
        assert getattr(c, method)("/api/datasets/panda").status_code == 405


def test_the_registry_being_unreadable_is_a_503(tmp_path):
    from src.api.profiles import _MISSING
    app = create_app(tmp_path, dist=tmp_path / "no-dist")
    app.state.datasets = DatasetCatalog(app.state.store, ProfileStore(tmp_path / "q.json", run=lambda a: _MISSING),
                                        environ={}, machines_dir=_machine(tmp_path, {}))
    c = TestClient(app, base_url="http://127.0.0.1")
    assert c.get("/api/datasets").status_code == 503
    assert c.get("/api/datasets/panda").status_code == 503


def test_the_real_worker_reports_every_registered_dataset(tmp_path):
    """The child process (with torch) answers for the whole registry; each dataset has a card."""
    from src.data.cards import CARDS
    store = ProfileStore(tmp_path / "real.json")
    found = store.catalog()
    assert found is not None
    assert set(found) == set(CARDS), "a registered dataset without a card in src/data/cards.py (or the reverse)"
    assert found["panda"]["ordinal"] is True and found["medmnist_chest"]["task"] == "multilabel"
    assert len(found["bigearthnet"]["classes"]) == 19
    assert json.loads((tmp_path / "real.json").read_text())      # kept for the next time


# ── Copies between splits ──────────────────────────────────────────────────────

def test_the_copies_are_the_ones_of_the_report(tmp_path, monkeypatch):
    from src.explore import copies

    file = tmp_path / "copies.json"
    found = {"groups": 3, "different_label": 1, "splits": {
        "train": {"n": 100, "copies": 4, "in_train": []}, "test": {"n": 40, "copies": 3, "in_train": ["a", "b"]}}}
    copies.save("panda", found, file)
    copies.save("medmnist_derma", {**found, "splits": {"test": {"n": 40, "copies": 2, "in_train": []}}}, file)
    saved = copies.report
    monkeypatch.setattr(copies, "report", lambda name: saved(name, file))
    client = _client(tmp_path)
    view = client.get("/api/datasets/panda").json()["copies"]
    assert view["reading"].startswith("At least 5.0% of test has a copy in train")
    assert view["splits"] == [{"split": "train", "n": 100, "copies": 4, "in_train": None},
                              {"split": "test", "n": 40, "copies": 3, "in_train": 2}]
    derma = client.get("/api/datasets/medmnist_derma").json()["copies"]["reading"]
    assert derma.startswith("No copy of a test or validation sample was found in train. By lesion there are many more")
    assert client.get("/api/datasets/sicapv2").json()["copies"] is None
    copies.save("medmnist_chest", {**found, "splits": {"test": {"n": 400, "copies": 7, "in_train": [3]}}}, file)
    assert client.get("/api/datasets/medmnist_chest").json()["copies"]["reading"].startswith(
        "Copies found in train: 1, less than 1%")
    copies.save("medmnist_chest", {**found, "splits": {"val": {"n": 78, "copies": 34, "in_train": list(range(30))},
                                                       "test": {"n": 156, "copies": 64, "in_train": list(range(58))}}}, file)
    es = client.get("/api/datasets/medmnist_chest", headers={"X-Paravit-Lang": "es"}).json()["copies"]["reading"]
    assert es.startswith("Al menos el 37 % de test y el 38 % de validación tiene una copia en train")

