"""Traer un dataset de Hugging Face y entrenar con él: particiones, etiquetas, sumas y lectura. Sin red."""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from src.data import hf_store
from src.data.cards import card_of
from src.data.registry import dataset_spec_from_config, get_dataset_spec
from src.explore import dataset_local, fetch, hub
from src.explore import hub_fetch as hf
from src.training.config_validator import ConfigError, validate_config

REVISION = "a" * 40
URL = "https://huggingface.co/datasets/ana/skin/resolve/refs%2Fconvert%2Fparquet/default/{s}/0000.parquet"


def picture(k: int, size=(40, 30), fmt="PNG", mode="RGB") -> bytes:
    rng = np.random.default_rng(k)
    out = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).convert(mode).save(out, fmt)
    return out.getvalue()


class Hub:
    """Hugging Face with one dataset; ``splits`` is ``{split: rows}`` and a row ``(image bytes, label, lesion)``."""

    def __init__(self, splits, classes=("melanoma", "nevus"), declared=True, multi=False, group="lesion_id"):
        self.files = {}
        for s, rows in splits.items():
            out = io.BytesIO()
            columns = {"image": [{"bytes": r[0], "path": None} for r in rows], "dx": [r[1] for r in rows]}
            if group:
                columns[group] = [r[2] for r in rows]
            pq.write_table(pa.table(columns), out, row_group_size=50)
            self.files[URL.format(s=s)] = out.getvalue()
        label = hub.Label("dx", multi, tuple(classes), None, declared)
        self.inside = hub.Inside("default", "train", "image", (label,), tuple((s, len(r)) for s, r in splits.items()), 0, None, 1,
                                 ("image", "dx", *([group] if group else [])))
        self.about = hub.Found("ana/skin", "", 0, 0, "mit", (None, None), False, True, "")
        self.partial, self.cuts, self.asked = False, [], []
        self.tags = {u: hashlib.sha256(b).hexdigest() for u, b in self.files.items()}

    def parquet(self, _):
        return tuple(hub.Parquet(u.split("/")[-2], u, len(b)) for u, b in self.files.items()), self.partial

    def open_from(self, url, start):
        self.asked.append((url, start))
        data = self.files[url.replace(f"/resolve/{REVISION}/", "/resolve/refs%2Fconvert%2Fparquet/")][start:]
        if self.cuts:
            cut = self.cuts.pop()

            def broken():
                yield data[:cut]
                raise ConnectionResetError("cut")
            return broken(), start
        return iter([data]), start


@pytest.fixture()
def serve(monkeypatch, tmp_path):
    def put(server: Hub) -> Hub:
        monkeypatch.setattr(hub, "about", lambda _: server.about)
        monkeypatch.setattr(hub, "inside", lambda _: server.inside)
        monkeypatch.setattr(hub, "files", server.parquet)
        monkeypatch.setattr(hf, "announced", lambda url: (server.tags[url], REVISION))
        monkeypatch.setattr(hf, "open_from", server.open_from)
        return server

    (tmp_path / "configs").mkdir()
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(hf, "CONFIGS", tmp_path / "configs")
    monkeypatch.setattr(hf.time, "sleep", lambda _: None)
    monkeypatch.setattr(hf_store, "root_folder", lambda: tmp_path / "data")
    return put


def rows(n: int, start: int = 0, **kw) -> list[tuple]:
    return [(picture(start + k, **kw), k % 2, f"L{start + k}") for k in range(n)]


def bring(target: str = "ana/skin", seen=None) -> hf_store.Meta:
    fetch.fetch("hub", target, seen or (lambda *_: None))
    meta = hf_store.read_meta(hf_store.names()[0])
    assert meta is not None
    return meta


# ── What would be brought ─────────────────────────────────────────────────────

@pytest.mark.parametrize(("splits", "expected"), [
    ([("train", 9), ("validation", 1), ("test", 1)], {"train": "train", "val": "validation", "test": "test"}),
    ([("Training", 9), ("dev", 1)], {"train": "Training", "val": "dev"}),
    ([("full", 9)], {"train": "full"}),
    ([("small", 1), ("everything", 9), ("test", 2)], {"train": "everything", "test": "test"}),
    ([("train", 9), ("valid", 1), ("eval", 1)], {"train": "train", "val": "valid"}),
    ([], {}),
])
def test_which_split_is_which(splits, expected):
    assert hf.split_sources(splits) == expected


def test_a_name_is_a_folder_and_a_module_of_the_logs():
    assert hf_store.slug("marmal88/Skin-Cancer.v2") == "hf_marmal88_skin_cancer_v2"
    assert hf_store.slug("a/b", "Cell Type") == "hf_a_b__cell_type"
    assert hf_store.is_hub(hf_store.slug("a" * 96 + "/" + "b" * 96, "c" * 90))
    assert not hf_store.is_hub("hf_../x") and not hf_store.is_hub("medmnist_derma")


def test_the_column_has_to_be_known(serve):
    server = serve(Hub({"train": rows(4)}, declared=False))
    with pytest.raises(fetch.Refused, match="which column is the class: dx"):
        fetch.hub_plan("ana/skin")
    assert fetch.hub_plan("ana/skin:dx").target == "ana/skin:dx"
    with pytest.raises(fetch.Refused, match="not one of its columns"):
        fetch.hub_plan("ana/skin:image")
    server.about = hub.Found("ana/skin", "", 0, 0, "mit", (None, None), True, True, "")
    with pytest.raises(fetch.Refused, match="account"):
        fetch.hub_plan("ana/skin:dx")


# ── Bringing it ───────────────────────────────────────────────────────────────

def test_the_splits_of_its_author_are_kept(serve, tmp_path):
    serve(Hub({"train": rows(20), "validation": rows(6, 100), "test": rows(4, 200)}))
    seen = []
    meta = bring(seen=lambda d, t: seen.append((d, t)))
    assert (meta.splits, meta.made, meta.copies, meta.shared, meta.skipped) == ({"train": 20, "val": 6, "test": 4}, (), {}, {}, {})
    assert (meta.id, meta.revision, meta.column, meta.license, meta.classes) == ("ana/skin", REVISION, "dx", "mit", ("melanoma", "nevus"))
    done = [d for d, _ in seen]
    assert done == sorted(done) and seen[-1][1] - done[-1] <= 1
    assert [f.name for f in (tmp_path / "data").iterdir()] == ["hf_ana_skin"]
    index = hf_store.read_index(tmp_path / "data" / "hf_ana_skin")
    assert hf_store.read_image(tmp_path / "data" / "hf_ana_skin", index, 23) == picture(103)


def test_missing_splits_come_from_train_without_parting_a_lesion(serve):
    # 60 lesions of 3 images each, and one image repeated under two lesions.
    data = [(picture(k), (k // 3) % 2, f"L{k // 3}") for k in range(180)]
    data.append((picture(0), 0, "L59"))
    serve(Hub({"train": data}))
    meta = bring()
    assert meta.made == ("val", "test") and meta.grouped_by == "lesion_id"
    assert meta.copies == {} and meta.shared == {}
    assert sum(meta.splits.values()) == 181 and all(15 <= meta.splits[s] <= 21 for s in ("val", "test"))
    folder = hf_store.root_folder() / meta.name
    index = hf_store.read_index(folder)
    for split in ("val", "test"):
        counts = hf_store.class_counts(index, split, 2)
        assert abs(int(counts[0]) - int(counts[1])) <= 6
    again = hf._Rows([1] * 181, [(x[1],) for x in data], ["train"] * 181, [hashlib.sha1(x[0]).digest() for x in data], [x[2] for x in data])
    hf.make_splits(again, ("val", "test"))
    assert [hf_store.SPLITS.index(s) for s in again.split] == index.split.tolist()        # always the same ones


def test_images_of_its_test_that_are_also_in_train_are_counted(serve):
    train = rows(20)
    test = [train[0], (picture(500), 1, "L3"), *rows(10, 900)]
    serve(Hub({"train": train, "validation": rows(4, 300), "test": test}))
    meta = bring()
    assert meta.copies == {"test": 1} and meta.shared == {"test": 2} and meta.remade == {}


def test_splits_that_repeat_train_are_made_again(serve):
    """As in a well known one of skin lesions: 84 % of its validation is in train, file by file."""
    train = rows(60)
    serve(Hub({"train": train, "validation": [*train[:8], *rows(2, 300)], "test": rows(10, 400)}))
    meta = bring()
    assert meta.remade == {"val": [8, 10]} and meta.made == ("val", "test")
    assert meta.skipped == {"repeated": 8} and sum(meta.splits.values()) == 72
    assert meta.copies == {} and meta.shared == {}
    folder = hf_store.root_folder() / meta.name
    index = hf_store.read_index(folder)
    used = [hf_store.read_image(folder, index, int(r)) for s in hf_store.SPLITS for r in index.rows(s)]
    assert len(used) == len(set(used)) == 72


def test_numbers_as_classes_keep_their_order(serve):
    data = [(picture(k), k % 11, f"L{k}") for k in range(110)]
    serve(Hub({"train": data}, classes=[str(k) for k in range(12)], declared=False))
    assert bring("ana/skin:dx").classes == tuple(str(k) for k in range(11))


def test_a_test_published_without_labels_is_not_a_class(serve):
    server = serve(Hub({"train": rows(60), "test": [(picture(500 + k), -1, "") for k in range(20)]}, classes=("0", "1"), declared=False))
    meta = bring("ana/skin:dx")
    assert server.about.id == meta.id
    assert meta.classes == ("0", "1")
    assert meta.skipped == {"unlabelled": 20}
    assert meta.made == ("val", "test")


def test_a_column_with_few_groups_does_not_stop_it(serve):
    data = [(picture(k), k % 2, "malignant" if k % 3 else "benign") for k in range(60)]
    serve(Hub({"train": data}, group="lesion"))
    meta = bring()
    assert (meta.grouped_by, meta.ungrouped, meta.shared) == ("", "lesion", {})
    assert meta.splits["val"] >= 4


def test_every_class_that_can_is_in_every_split():
    labels = [(k // 4,) for k in range(20)] + [(5,)] * 80
    rows_ = hf._Rows([1] * 100, labels, ["train"] * 100, [bytes([k]) for k in range(100)], [""] * 100)
    hf.make_splits(rows_, ("val", "test"))
    for split in hf_store.SPLITS:
        assert {label for label, s in zip(labels, rows_.split, strict=True) if s == split} == {(k,) for k in range(6)}


def test_a_rare_label_that_never_comes_alone_is_shared_out():
    labels = [(0, 1) if k < 10 else (0,) for k in range(1000)]
    rows_ = hf._Rows([1] * 1000, labels, ["train"] * 1000, [str(k).encode() for k in range(1000)], [""] * 1000)
    hf.make_splits(rows_, ("val", "test"))
    assert [sum(1 in label for label, s in zip(labels, rows_.split, strict=True) if s == split) for split in hf_store.SPLITS] == [8, 1, 1]


def test_classes_missing_from_a_split_are_told(serve):
    serve(Hub({"train": rows(20), "validation": [(picture(300 + k), 0, "") for k in range(5)], "test": rows(6, 400)}))
    assert bring().absent == {"val": ["nevus"]}


def test_one_download_of_a_dataset_at_a_time(serve, tmp_path):
    server = serve(Hub({"train": rows(20)}))
    said = []

    def again(*_):
        if not said:
            with pytest.raises(hf.CannotTrain, match="already being downloaded") as error:
                hf.fetch(hf.plan("ana/skin"), tmp_path / "data", lambda *_: None)
            said.append(error)

    bring(seen=again)
    assert said and len(server.asked) == 1
    assert [f.name for f in (tmp_path / "data").iterdir()] == ["hf_ana_skin"]


def test_what_a_killed_download_left_does_not_take_room(serve, tmp_path, monkeypatch):
    serve(Hub({"train": rows(20)}))
    left = tmp_path / "data" / ".hf_ana_skin.part"
    left.mkdir()
    (left / "images.bin").write_bytes(b"x" * 1000)
    needed = fetch.hub_plan("ana/skin").room + fetch.MARGIN
    monkeypatch.setattr(fetch.local, "free_bytes", lambda _: needed - 1000)
    assert fetch.check("hub", "ana/skin")
    monkeypatch.setattr(fetch.local, "free_bytes", lambda _: needed - 1001)
    with pytest.raises(fetch.Refused, match="GB free"):
        fetch.check("hub", "ana/skin")


def test_what_has_no_class_or_cannot_be_read_is_left_out(serve):
    train = [*rows(30), (picture(700), -1, "x"), (b"not an image", 0, "y"), (None, 1, "z")]
    serve(Hub({"train": train, "test": [(picture(800 + k), -1, "t") for k in range(5)]}))
    meta = bring()
    assert meta.skipped == {"unlabelled": 6, "unreadable": 2}
    assert meta.made == ("val", "test")                      # its test has no labels: it is useless to measure
    assert sum(meta.splits.values()) == 30


def test_classes_written_as_text(serve):
    names = ["b", "a", "late"]
    data = [(picture(k), names[k % 3], f"L{k}") for k in range(60)] + [(picture(99), "", "L99"), (picture(98), None, "L98")]
    serve(Hub({"train": data}, classes=("a", "b"), declared=False))
    meta = bring("ana/skin:dx")
    assert meta.classes == ("a", "b", "late") and meta.skipped == {"unlabelled": 2}
    index = hf_store.read_index(hf_store.root_folder() / meta.name)
    assert np.bincount(index.labels).tolist() == [20, 20, 20]


def test_a_declared_class_without_images_is_not_a_class(serve):
    serve(Hub({"train": [(picture(k), 2 * (k % 2), f"L{k}") for k in range(40)]}, classes=("a", "ghost", "b")))
    assert bring().classes == ("a", "b")


def test_several_classes_per_image(serve):
    data = [(picture(k), [[], [0], [0, 1]][k % 3], f"L{k}") for k in range(60)]
    serve(Hub({"train": data}, multi=True))
    meta = bring()
    assert meta.task == "multilabel"
    spec = get_dataset_spec(meta.name)
    counts, n = spec.class_counts({"root": str(hf_store.root_folder())}, "train")
    index = hf_store.read_index(hf_store.root_folder() / meta.name)
    assert index.labels.sum(axis=0).tolist() == [40, 20] and n == meta.splits["train"] and counts.sum() > 0


def test_one_class_is_not_enough(serve, tmp_path):
    serve(Hub({"train": [(picture(k), 0, f"L{k}") for k in range(30)]}))
    with pytest.raises(fetch.Refused, match="same class"):
        fetch.fetch("hub", "ana/skin", lambda *_: None)
    assert list((tmp_path / "data").iterdir()) == [] and list((tmp_path / "configs").iterdir()) == []


# ── The network ───────────────────────────────────────────────────────────────

def test_a_cut_download_goes_on_from_where_it_was(serve):
    server = serve(Hub({"train": rows(30)}))
    server.cuts = [100, 50]
    assert sum(bring().splits.values()) == 30
    assert [start for _, start in server.asked] == [0, 50, 150]
    assert all(f"/resolve/{REVISION}/" in url for url, _ in server.asked)


@pytest.mark.parametrize("tag", ["0" * 64, "0" * 40])
def test_nothing_is_kept_when_the_sum_is_another(serve, tmp_path, tag):
    server = serve(Hub({"train": rows(30)}))
    server.tags = dict.fromkeys(server.tags, tag)
    with pytest.raises(OSError, match="checksum"):
        fetch.fetch("hub", "ana/skin", lambda *_: None)
    assert list((tmp_path / "data").iterdir()) == []


def test_small_files_are_announced_by_their_git_hash(tmp_path):
    (tmp_path / "x").write_bytes(b"hello\n")
    assert hf._matches(tmp_path / "x", "ce013625030ba8dba906f756967f9e9ca394464a")


def test_only_hugging_face_is_opened():
    with pytest.raises(OSError):
        hf.open_from("https://example.com/x", 0)
    with pytest.raises(OSError):
        hf.pinned("https://huggingface.co/other", REVISION)


def test_no_room_no_download(serve, monkeypatch):
    serve(Hub({"train": rows(30)}))
    monkeypatch.setattr(fetch.local, "free_bytes", lambda _: 1000)
    with pytest.raises(fetch.Refused, match="GB free"):
        fetch.check("hub", "ana/skin")


# ── The image ─────────────────────────────────────────────────────────────────

def test_small_plain_images_are_kept_as_they_are():
    raw = picture(1, (60, 50), "JPEG")
    assert hf.pack(raw) == raw


@pytest.mark.parametrize(("raw", "size", "fmt"), [
    (picture(1, (1000, 500), "JPEG"), (512, 256), "JPEG"),
    (picture(1, (40, 30), "WEBP"), (40, 30), "JPEG"),
    (picture(1, (40, 30), "GIF"), (40, 30), "PNG"),
    (picture(1, (300, 900), "PNG", "RGBA"), (256, 768), "JPEG"),
])
def test_the_rest_become_rgb_of_256_px(raw, size, fmt):
    with Image.open(io.BytesIO(hf.pack(raw))) as img:
        assert (img.size, img.format, img.mode) == (size, fmt, "RGB")


def test_a_photograph_taken_sideways_is_turned():
    out, exif = io.BytesIO(), Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (60, 30)).save(out, "JPEG", exif=exif)
    with Image.open(io.BytesIO(hf.pack(out.getvalue()))) as img:
        assert img.size == (30, 60)


def test_a_file_cut_half_way_is_not_kept():
    assert hf._try_pack(picture(1, (200, 200), "JPEG")[:3000]) is None


# ── Training with it ──────────────────────────────────────────────────────────

@pytest.fixture()
def brought(serve):
    serve(Hub({"train": rows(40), "validation": rows(6, 100), "test": rows(4, 200)}))
    return bring()


def config(tmp_path) -> dict:
    cfg = yaml.safe_load((tmp_path / "configs" / "hf_ana_skin.local.yaml").read_text())
    cfg["data"]["root"] = str(tmp_path / "data")
    return cfg


def test_the_config_it_writes_is_valid_and_not_written_twice(brought, tmp_path):
    cfg = config(tmp_path)
    validate_config(cfg)
    path = tmp_path / "configs" / "hf_ana_skin.local.yaml"
    path.write_text("mine")
    bring()
    assert path.read_text() == "mine"


def test_the_reader_gives_what_the_network_expects(brought, tmp_path):
    cfg = config(tmp_path)
    spec = dataset_spec_from_config(cfg)
    train, val = spec.dataset(cfg["data"], "train"), spec.dataset(cfg["data"], "val")
    assert (len(train), len(val), spec.task, spec.num_classes) == (40, 6, "multiclass", 2)
    x, y = val[1]
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32 and y.tolist() == [0.0, 1.0]
    assert torch.equal(val[1][0], x)                                  # no chance in validation
    assert not torch.equal(train[0][0], train[0][0])                  # a random part of it in training
    whole = spec.dataset({**cfg["data"], "crop": 1.0}, "train")
    assert torch.equal(whole[0][0], whole[0][0])
    counts, n = spec.class_counts(cfg["data"], "train")
    assert (counts.tolist(), n) == ([20.0, 20.0], 40)


def test_a_loose_image_is_read_as_those_of_validation(brought, tmp_path):
    cfg = config(tmp_path)
    spec = dataset_spec_from_config(cfg)
    (tmp_path / "one.png").write_bytes(picture(101))
    alone = spec.transforms("test")(spec.image_reader(cfg["data"])(tmp_path / "one.png"))
    assert torch.equal(alone, spec.dataset(cfg["data"], "val")[1][0])


def test_the_reader_works_in_other_processes(brought, tmp_path):
    cfg = config(tmp_path)
    data = dataset_spec_from_config(cfg).dataset(cfg["data"], "val")
    first = data[0][0]
    loader = torch.utils.data.DataLoader(data, batch_size=3, num_workers=2)
    batches = [x for x, _ in loader]
    assert torch.equal(batches[0][0], first) and sum(len(b) for b in batches) == 6


@pytest.mark.parametrize(("key", "value"), [("crop", 0), ("crop", "0.7"), ("image_size", 4), ("hflip", 1)])
def test_a_wrong_option_is_said(brought, tmp_path, key, value):
    cfg = config(tmp_path)
    with pytest.raises(ValueError, match=f"data.{key}"):
        dataset_spec_from_config(cfg).dataset({**cfg["data"], key: value}, "train")


def test_one_that_is_not_here_says_how_to_bring_it():
    with pytest.raises(ConfigError, match="paravit download hub"):
        validate_config({"data": {"name": "hf_ana_other", "root": "/nowhere"}, "model": {"name": "vit_tiny_patch16_224"},
                         "training": {"epochs": 1, "batch_size": 1, "lr": 0.1}})


# ── The web ───────────────────────────────────────────────────────────────────

def test_its_card_and_its_counts(brought, tmp_path):
    card = card_of("hf_ana_skin")
    assert (card.total, card.license, card.url) == (50, "mit", "https://huggingface.co/datasets/ana/skin")
    layout = dataset_local.Layout(root=tmp_path / "data")
    assert dataset_local.split_sizes("hf_ana_skin", layout) == {"train": 40, "val": 6, "test": 4}
    counts = dataset_local.counts("hf_ana_skin", layout, card_classes := ("melanoma", "nevus"), "multiclass")
    assert counts.classes == card_classes and [s.counts for s in counts.splits] == [(20, 20), (3, 3), (2, 2)]
    examples = dataset_local.examples("hf_ana_skin", layout, card_classes, "multiclass", 2)
    assert [e.ref for e in examples] == [0, 1]
    assert dataset_local.render("hf_ana_skin", layout, examples[1])[:2] == b"\xff\xd8"


@pytest.fixture()
def client(serve, tmp_path, monkeypatch):
    from src.api.app import create_app
    monkeypatch.setattr("src.explore.data_paths.dataset_location",
                        lambda name, *_, **__: ("pc", tmp_path / "data") if name.startswith("hf_") else None)
    monkeypatch.setattr("src.api.datasets.dataset_location",
                        lambda name, *_, **__: ("pc", tmp_path / "data") if name.startswith("hf_") else None)
    (tmp_path / "logs").mkdir()
    return TestClient(create_app(root=tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")


def test_whether_it_can_be_brought(client, serve):
    serve(Hub({"train": rows(20)}))
    got = client.get("/api/explore/hub/training", params={"dataset": "ana/skin"}).json()
    assert (got["target"], got["name"], got["config"]) == ("ana/skin:dx", "hf_ana_skin", "configs/hf_ana_skin.local.yaml")
    assert (got["made"], got["grouped_by"], got["why_not"], got["download"]["state"]) == (["val", "test"], "lesion_id", "", "absent")
    assert got["download"]["total"] > 0
    bring()
    assert client.get("/api/explore/hub/training", params={"dataset": "ana/skin"}).json()["download"]["state"] == "here"


def test_why_it_cannot_be_brought(client, serve, monkeypatch):
    serve(Hub({"train": rows(20)}, declared=False))
    got = client.get("/api/explore/hub/training", params={"dataset": "ana/skin"}).json()
    assert got["name"] == "" and "which column" in got["why_not"]
    monkeypatch.setattr(hf_store, "root_folder", lambda: None)
    got = client.get("/api/explore/hub/training", params={"dataset": "ana/skin", "column": "dx"}).json()
    assert "data_roots.huggingface" in got["why_not"]


def test_its_page_says_what_to_know_of_it(client, serve):
    train = rows(20)
    serve(Hub({"train": train, "test": [train[0], (picture(500), 1, "L3"), *rows(9, 900)]}))
    bring()
    page = client.get("/api/datasets/hf_ana_skin").json()
    assert page["data"]["present"] and page["distribution"]["source"] == "metadata" and page["classes"] == ["melanoma", "nevus"]
    assert page["origin"]["id"] == "ana/skin" and page["origin"]["revision"] == REVISION
    notes = " ".join(page["origin"]["notes"])
    assert "does not publish validation: a tenth" in notes and "same “lesion_id”" in notes
    assert "the very same file: 1 of 11" in notes and "“lesion_id” is also in train: 2 of 11" in notes
    assert client.get("/api/datasets/hf_ana_skin/classes/0/image").status_code == 200
    spanish = client.get("/api/datasets/hf_ana_skin", headers={"X-Paravit-Lang": "es"}).json()
    assert "Su autor no publica validación" in spanish["origin"]["notes"][0]
