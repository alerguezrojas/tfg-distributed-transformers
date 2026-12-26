"""El mapa de un dataset antes de entrenar (docs/diseno_mapa.md): el cálculo (src/analysis/dataset_map.py), lo que se
guarda (src/explore/maps.py), el proceso (src/jobs/maps.py, scripts/map_dataset.py) y sus rutas."""
from __future__ import annotations

import base64
import io
import json
import sys
import time
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

pytest.importorskip("fastapi")

from src.analysis import dataset_map as dm  # noqa: E402
from src.api import dataset_map as api_map  # noqa: E402
from src.api.datasets import UnknownDataset  # noqa: E402
from src.cli import app as cli  # noqa: E402
from src.commands import build_map_cmd  # noqa: E402
from src.explore import maps  # noqa: E402
from src.jobs import hardware, maps as jobs, preflight, runner  # noqa: E402
from tests.unit.test_api_datasets import _client, _medmnist  # noqa: E402

GOOD = {"X-Paravit-Action": "map", "X-Paravit-Lang": "es"}
SMALL, TINY = "vit_small_patch16_224.augreg_in21k_ft_in1k", "vit_tiny_patch16_224.augreg_in21k_ft_in1k"


# ── The calculation ──────────────────────────────────────────────────────────────

def _vectors(n=700, d=8, seed=0):
    return dm.unit(np.random.default_rng(seed).normal(size=(n, d)))


def test_the_neighbours_are_the_nearest_of_train_and_never_itself():
    x = _vectors()                                              # more than one block
    train = np.arange(0, 700, 2)
    near, dist = dm.nearest(x, train)
    for i in (0, 1, 513, 698, 699):
        others = [t for t in train if t != i]
        order = sorted(others, key=lambda t: -float(x[t] @ x[i]))[:dm.K]
        assert near[i].tolist() == order
        assert np.allclose(dist[i], [1 - x[t] @ x[i] for t in order], atol=1e-6)
    with pytest.raises(ValueError, match="at least"):
        dm.nearest(x, train[:dm.MIN_TRAIN - 1])


def _blobs(per=40, held=60):
    """Three groups far apart, each a class; the images of train first and then those of val and test."""
    rng = np.random.default_rng(1)
    classes = np.concatenate([np.repeat([0, 1, 2], per), np.repeat([0, 1, 2], 2 * held // 3)])
    x = dm.unit(5 * np.eye(3)[classes] + rng.normal(scale=0.1, size=(len(classes), 3)))
    split = np.concatenate([np.zeros(3 * per, int), np.tile([1, 2], held)])
    return x, classes, split


def test_a_label_changed_by_hand_is_pointed_out():
    x, classes, split = _blobs()
    train = np.flatnonzero(split == 0)
    now = classes.copy()
    now[5], now[-1] = 2, 0                                      # one of train and one of test
    seen = dm.look(x, train, np.eye(3)[now], now)
    assert sorted(dm.doubtful(seen, now).tolist()) == [5, len(x) - 1]
    assert seen.guess[5] == 0 and seen.share[5] == 0 and seen.share[50] == 1
    # closest to its neighbours first
    odd = dm.doubtful(seen, now)
    assert seen.far[odd[0]] <= seen.far[odd[1]]


def test_a_draw_is_for_the_class_that_is_nearer():
    """Five neighbours of each class, and one of them always a little ahead."""
    angle = np.concatenate([[0.0], np.linspace(0.01, 0.10, 10), np.linspace(2, 3, 30)])
    x = np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
    classes = np.concatenate([[2], np.tile([1, 0], 5), np.full(30, 2)])
    seen = dm.look(x, np.arange(1, len(x)), np.eye(3)[classes], classes)
    assert seen.guess[0] == 1 and seen.agree[0] == pytest.approx(0.5) and seen.share[0] == 0
    assert 0 not in dm.doubtful(seen, classes)                  # they do not agree


def test_with_several_labels_what_counts_is_how_many_are_shared():
    x, classes, split = _blobs()
    labels = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]])[classes]
    seen = dm.look(x, np.flatnonzero(split == 0), labels, None)
    assert np.allclose(seen.share, 1) and (seen.guess == -1).all()          # without any label they are alike as well
    labels[0] = [1, 0, 0]
    assert dm.look(x, np.flatnonzero(split == 0), labels, None).share[0] == pytest.approx(0.5)


def test_the_classes_by_what_is_around_them():
    classes = np.repeat([0, 1, 2], [5, 5, 6])
    near = np.array([[0, 1, 2, 5]] * 5 + [[5, 6, 7, 8]] * 5 + [[0, 5, 6, 7]] * 6)
    rows = dm.by_class(near, classes, np.arange(16))
    assert [(r.group, r.n, r.share) for r in rows] == [(2, 6, 0.0), (0, 5, 0.75), (1, 5, 1.0)]      # the hardest first
    assert [(r.other, r.other_share) for r in rows] == [(1, 0.75), (1, 0.25), (-1, 0.0)]
    assert [r.group for r in dm.by_class(near, classes, np.arange(1, 16))] == [2, 1]        # four images say nothing


def test_whether_test_is_like_val():
    rng = np.random.default_rng(0)
    far = np.concatenate([rng.normal(size=1000), rng.normal(size=1000), rng.normal(loc=1, size=1000)])
    val, alike, other = np.arange(1000), np.arange(1000, 2000), np.arange(2000, 3000)
    assert dm.beyond(far, val, alike) == pytest.approx(dm.USUAL, abs=0.03)
    assert not dm.differs(dm.beyond(far, val, alike), 1000, 1000)
    assert dm.beyond(far, val, other) > 0.2 and dm.differs(dm.beyond(far, val, other), 1000, 1000)
    assert dm.beyond(far, val[:dm.MIN_SPLIT - 1], other) is None and not dm.differs(None, 1, 1)
    assert not dm.differs(0.10, 60, 60)                         # with a handful of images it may be the draw


def test_the_positions_are_centred_on_train():
    x, _, split = _blobs()
    train = np.flatnonzero(split == 0)
    xyz, kept = dm.positions(x, train)
    assert xyz.shape == (len(x), 3) and np.allclose(xyz[train].mean(axis=0), 0, atol=1e-6) and 0.9 < kept <= 1.0001


# ── What is saved ───────────────────────────────────────────────────────────────

def _saved(name="medmnist_derma", task="multiclass", made=1000.0, stamp=None) -> maps.SavedMap:
    x, classes, split = _blobs()
    classes = classes if task != "binary" else np.minimum(classes, 1)
    labels = {"multiclass": np.eye(3)[classes], "binary": (classes == 0)[:, None],
              "multilabel": np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]])[classes]}[task].astype(np.uint8)
    train = np.flatnonzero(split == 0)
    seen = dm.look(x, train, labels, None if task == "multilabel" else classes)
    xyz, kept = dm.positions(x, train)
    jpegs = [maps.jpeg(np.full((8, 8, 3), i % 250, dtype=np.uint8)) for i in range(len(x))]
    about = maps.About(name, TINY, made, task, False, ("a", "b", "c") if task != "binary" else ("a",),
                       {"train": 500, "val": 70, "test": 80}, kept, stamp)
    index = np.concatenate([np.arange((split == s).sum()) for s in range(3)])
    return maps.SavedMap(about, split.astype(np.uint8), index, labels, xyz, seen.near.astype(np.int32), seen.share, seen.guess.astype(np.int32),
                         seen.agree, seen.far, np.frombuffer(b"".join(jpegs), dtype=np.uint8), np.cumsum([len(j) for j in jpegs]))


def test_what_is_saved_is_what_is_read(tmp_path):
    path = maps.path_of("medmnist_derma", tmp_path)
    assert maps.load(path) is None
    one = _saved(stamp=(5, 6))
    maps.save(path, one)
    got = maps.load(path)
    assert got.about == one.about and np.array_equal(got.near, one.near) and got.of("val").tolist() == one.of("val").tolist()
    for i in (0, 7, len(one.ends) - 1):
        with Image.open(io.BytesIO(got.thumbnail(i))) as img:
            assert abs(int(np.asarray(img)[0, 0, 0]) - i % 250) <= 2
    assert [p.name for p in path.parent.iterdir()] == [path.name]           # nothing half written is left


def test_a_damaged_one_or_of_another_version_is_as_if_there_were_none(tmp_path, monkeypatch):
    path = maps.path_of("x", tmp_path)
    maps.save(path, _saved())
    whole = path.read_bytes()
    for left in (whole[:200], b""):
        path.write_bytes(left)
        assert maps.load(path) is None
    monkeypatch.setattr(maps, "VERSION", 0)
    maps.save(path, _saved())
    monkeypatch.undo()
    assert maps.load(path) is None
    assert maps.path_of("../../x", tmp_path).parent == tmp_path / maps.FOLDER


def test_if_it_cannot_be_written_the_previous_one_stays(tmp_path, monkeypatch):
    path = maps.path_of("x", tmp_path)
    maps.save(path, _saved())
    monkeypatch.setattr(maps.np, "savez", lambda *a, **k: (_ for _ in ()).throw(OSError("full")))
    later = _saved(made=2000.0)
    with pytest.raises(OSError, match="full"):
        maps.save(path, later)
    assert maps.load(path).about.made == 1000.0 and len(list(path.parent.iterdir())) == 1


# ── The web ──────────────────────────────────────────────────────────────────────

@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: [])
    monkeypatch.setattr(api_map, "downloaded_models", lambda: {TINY, SMALL, "resnet18.a1_in1k"})
    client = _client(tmp_path, {"medmnist": str(_medmnist(tmp_path))})
    asked = []

    def fake(script):
        def command(dataset, network, out, device):
            asked.append((dataset, network, device))
            return [sys.executable, "-u", "-c", script]
        monkeypatch.setattr(jobs, "command", command)
    fake("print('Imágenes 1/4', flush=True); import time; time.sleep(30)")
    folder = jobs.folder(client.app.state.launch.jobs_dir)
    yield client, folder, asked, fake
    for job in runner.list_jobs(folder):
        if preflight.occupies(job):
            runner.stop(job["id"], jobs_dir=folder)


URL = "/api/datasets/medmnist_derma/map"


def _array(blob):
    return np.frombuffer(base64.b64decode(blob["data"]), dtype="<" + blob["dtype"]).reshape(blob["shape"])


def test_without_a_map_it_says_what_it_would_be_made_with(web):
    client, *_ = web
    got = client.get(URL).json()
    assert got["made"] is None and got["state"] == "none" and got["reason"] == ""
    assert got["network"] == SMALL and got["networks"] == sorted([TINY, SMALL, "resnet18.a1_in1k"])
    assert client.get(URL + "/points").status_code == client.get(URL + "/images/0").status_code == 404
    assert client.get("/api/datasets/nope/map").status_code == client.get("/api/datasets/nope/map/points").status_code == 404


def test_why_it_cannot_be_made(web, monkeypatch):
    client, _, asked, _ = web
    assert "externa" in client.get("/api/datasets/sicapv2/map", headers={"X-Paravit-Lang": "es"}).json()["reason"]
    assert "data_roots.panda" in client.get("/api/datasets/panda/map").json()["reason"]
    monkeypatch.setattr(api_map, "downloaded_models", set)
    assert "Models" in client.get(URL).json()["reason"]
    assert client.post(URL, json={}, headers=GOOD).status_code == 409 and not asked


def test_the_points(web):
    client, folder, *_ = web
    saved = _saved()
    maps.save(maps.path_of("medmnist_derma", folder), saved)
    state = client.get(URL).json()
    assert state["made"] == 1000.0 and state["made_with"] == TINY and state["stale"] is False
    got = client.get(URL + "/points").json()
    assert got["groups"] == ["a", "b", "c", "multiple", "none"] and got["k"] == dm.K
    assert np.array_equal(_array(got["near"]), saved.near) and np.allclose(_array(got["xyz"]), saved.xyz)
    assert [s["split"] for s in got["splits"]] == ["train", "val", "test"]
    assert [(s["n"], s["total"]) for s in got["splits"]] == [(120, 500), (60, 70), (60, 80)]
    assert got["splits"][2]["beyond"] is not None and got["splits"][1]["beyond"] is None
    assert got["copying"] == 1.0 and got["largest"] == pytest.approx(1 / 3, abs=1e-3)
    assert got["score"] == 1.0 and got["chance"] == pytest.approx(1 / 3, abs=1e-3)
    assert got["doubtful"] == [] and got["n_doubtful"] == 0 and [c["other"] for c in got["classes"]] == [None] * 3
    image = client.get(URL + "/images/3")
    assert image.headers["content-type"] == "image/jpeg" and image.content == saved.thumbnail(3)
    assert client.get(URL + f"/images/{len(saved.ends)}").status_code == client.get(URL + "/images/-1").status_code == 404


def test_of_one_class_the_others_are_the_ones_that_do_not_have_it(web):
    client, folder, *_ = web
    maps.save(maps.path_of("medmnist_breast", folder), _saved("medmnist_breast", "binary"))
    got = client.get("/api/datasets/medmnist_breast/map/points").json()
    assert got["groups"] == ["a", "multiple", "none"] and set(got["guess"]) == {0, 2}
    assert got["labels"][0] == [0] and got["labels"][-1] == [] and got["copying"] == 1.0
    assert {c["group"] for c in got["classes"]} == {0, 2}


def test_with_several_labels_there_is_no_accuracy(web):
    client, folder, *_ = web
    maps.save(maps.path_of("medmnist_chest", folder), _saved("medmnist_chest", "multilabel"))
    got = client.get("/api/datasets/medmnist_chest/map/points").json()
    assert got["copying"] is None and got["guess"] == [] and got["classes"] == [] and got["doubtful"] == []
    # of the images with some label: a third have the same ones, a third half of them, and a third nothing
    assert got["chance"] == pytest.approx(0.5, abs=1e-3) and got["score"] == 1.0


def test_another_map_or_another_dataset_is_noticed(web, tmp_path):
    client, folder, *_ = web
    path = maps.path_of("medmnist_derma", folder)
    key = tmp_path / "medmnist" / "dermamnist.npz"
    maps.save(path, _saved(stamp=maps.stamp_of(key)))
    assert client.get(URL).json()["stale"] is False and client.get(URL + "/points").json()["network"] == TINY
    key.write_bytes(key.read_bytes() + b"x")
    assert client.get(URL).json()["stale"] is True
    maps.save(path, _saved(made=3000.0))
    assert client.get(URL).json()["made"] == 3000.0


def _wait(client, wanted, seconds=20):
    end = time.monotonic() + seconds
    while (got := client.get(URL, headers=GOOD).json())["state"] != wanted and time.monotonic() < end:
        time.sleep(0.1)
    assert got["state"] == wanted
    return got


def test_it_is_asked_for_with_a_network_of_this_machine(web):
    client, folder, asked, fake = web
    assert client.post(URL, json={"network": "../x"}, headers=GOOD).status_code == 409 and not asked
    assert client.post(URL, json={}).status_code == 403                     # without the header of the page
    assert client.post(URL, json={"network": TINY}, headers=GOOD).json()["state"] == "running"
    assert asked == [("medmnist_derma", TINY, "cpu")]
    end = time.monotonic() + 20
    while client.get(URL).json()["share"] is None and time.monotonic() < end:
        time.sleep(0.1)
    assert client.get(URL).json()["share"] == 0.25
    client.post(URL, json={}, headers=GOOD)
    assert len(asked) == 1                                      # the one that is running goes on
    busy = client.post("/api/datasets/medmnist_breast/map", json={}, headers=GOOD)
    assert busy.status_code == 409 and "GPU" in busy.json()["detail"]
    assert [j["spec"]["dataset"] for j in preflight.occupying(folder.parent)] == ["medmnist_derma"]
    runner.stop(runner.list_jobs(folder)[0]["id"], jobs_dir=folder)
    fake("import sys; sys.exit('ERROR: la red da valores que no son números')")
    client.post(URL, json={}, headers=GOOD)
    assert _wait(client, "failed")["error"] == "la red da valores que no son números"


def test_a_failed_one_leaves_the_map_there_was(web):
    client, folder, _, fake = web
    maps.save(maps.path_of("medmnist_derma", folder), _saved())
    fake("raise SystemExit('ERROR: x')")
    client.post(URL, json={}, headers=GOOD)
    assert _wait(client, "failed")["made"] == 1000.0
    maps.save(maps.path_of("medmnist_derma", folder), _saved(made=time.time()))         # made afterwards by `paravit map`
    assert client.get(URL).json()["state"] == "none" and client.get(URL).json()["error"] == ""


def test_the_hardest_classes_are_those_of_val_when_there_is_one(web):
    client, folder, *_ = web
    saved = _saved()
    test = saved.of("test")
    saved.near[test] = np.roll(saved.near[test], 1, axis=0)     # test is of another centre: around it there is anything
    maps.save(maps.path_of("medmnist_derma", folder), saved)
    got = client.get(URL + "/points").json()
    assert got["hard_in"] == "val" and got["least"] == 5 and [c["share"] for c in got["classes"]] == [1.0] * 3
    saved.split[saved.of("val")] = 0
    maps.save(maps.path_of("medmnist_derma", folder), replace(saved, about=replace(saved.about, made=2000.0)))
    got = client.get(URL + "/points").json()
    assert got["hard_in"] == "test" and min(c["share"] for c in got["classes"]) < 1.0 and got["copying"] is None


# ── The process ──────────────────────────────────────────────────────────────────

def test_which_network_looks():
    assert jobs.choose_network({TINY, SMALL}) == SMALL and jobs.choose_network({"b", "a"}) == "a" and jobs.choose_network(set()) is None
    assert jobs.choose_network({TINY}, "other") is None and jobs.choose_network({TINY}, TINY) == TINY


def test_the_commands(tmp_path):
    cmd = jobs.command("panda", TINY, tmp_path, "cpu")
    assert cmd[2].endswith("scripts/map_dataset.py") and cmd[3:] == ["panda", "--network", TINY, "--out", str(tmp_path), "--device", "cpu"]
    assert build_map_cmd("panda")[1:] == ["scripts/map_dataset.py", "panda"]
    assert build_map_cmd("panda", network=TINY, device="cpu", machine="local", overrides=["data.splits=x"])[1:] == [
        "scripts/map_dataset.py", "panda", "--network", TINY, "--device", "cpu", "--machine", "local", "--set", "data.splits=x"]
    res = CliRunner().invoke(cli, ["map", "panda", "--set", "data.splits=x", "--dry-run"])
    assert res.exit_code == 0 and "not executed" in res.output and "data.splits=x" in res.output


def test_unknown_names_never_reach_a_path(web):
    client, folder, *_ = web
    with pytest.raises(UnknownDataset):
        api_map.state(client.app.state.datasets, "../x", folder.parent)
    assert json.loads(client.get("/api/datasets/..%2Fx/map").text)["detail"]
