"""Explorar (src/explore, src/jobs/downloads.py, src/api/explore*.py): catálogo, recomendaciones,
comprobación de lo descargado y rutas. Nada sale a la red ni toca la caché de Hugging Face del equipo.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.data.cards import CARDS  # noqa: E402
from src.explore import catalog, families, fetch, local  # noqa: E402
from src.jobs import downloads, runner  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MODEL = "resnet18.a1_in1k"
BLOOD = "medmnist_blood"
DOWNLOAD = {"X-Paravit-Action": "download"}
STOP = {"X-Paravit-Action": "stop"}


# ── Catalogue and shelves ─────────────────────────────────────────────────────────────────

def test_the_catalogue_does_not_import_torch():
    code = ("import sys; import src.explore.catalog, src.explore.fetch, src.jobs.downloads, src.api.explore; "
            "print('torch' in sys.modules, 'timm' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_shelves_recommend_only_checked_networks_with_a_license_and_never_twice():
    shelves = catalog.shelves()
    assert list(shelves) == ["better", "families", "small", "unlabelled", "recent"]
    every = [m for found in shelves.values() for m in found]
    assert all(m.checked and m.license not in ("", "unknown") for m in every)
    assert len({m.architecture for m in every}) == len(every)
    assert all(len(found) <= catalog.SHELF for found in shelves.values())


def test_better_beats_the_reference_with_its_size_or_less_at_a_similar_resolution():
    base = catalog.models()[catalog.REFERENCE]
    for m in catalog.shelves()["better"]:
        assert m.top1 > base.top1 and m.params_m <= base.params_m and m.top1_px <= catalog.COMPARABLE_PX


def test_what_a_run_trained_is_not_recommended_again():
    first = catalog.shelves()["better"][0]
    again = catalog.shelves({first.architecture}, {first.family})
    assert first.architecture not in {m.architecture for found in again.values() for m in found}
    assert first.family not in {m.family for m in again["families"]}


def test_search_needs_every_word_and_pages():
    total, found = catalog.search("convnext tiny", limit=5)
    assert total > 5 and len(found) == 5
    assert all("convnext" in m.name and "tiny" in m.name for m in found)
    assert catalog.search("convnext tiny", limit=5, offset=5)[1][0] not in found
    assert catalog.search("no such network") == (0, [])


def test_a_family_without_a_sentence_is_shown_by_its_name():
    assert families.label("swin_transformer") == "Swin"
    assert (families.label("nobody"), families.idea("nobody")) == ("nobody", ("", ""))


def test_every_downloadable_dataset_has_a_card_and_a_config_that_names_it():
    assert set(local.downloadable_datasets()) == set(local.DATASET_BYTES) <= set(CARDS)
    for name in local.DATASET_BYTES:
        config = yaml.safe_load((REPO / "configs" / f"{name}_local.yaml").read_text(encoding="utf-8"))
        assert config["data"]["name"] == name


# ── What is here ──────────────────────────────────────────────────────────────────────────

def test_a_network_is_here_only_with_its_weights(tmp_path):
    for name, file in ((MODEL, local.WEIGHTS), ("vit_x.y", "config.json")):
        folder = tmp_path / f"models--timm--{name}" / "snapshots" / "abc"
        folder.mkdir(parents=True)
        (folder / file).write_bytes(b"x")
    assert local.downloaded_models(tmp_path) == {MODEL}
    assert local.downloaded_models(tmp_path / "none") == set()


# ── fetch ─────────────────────────────────────────────────────────────────────────────────

def test_fetch_refuses_an_unknown_name_and_a_full_disk(tmp_path, monkeypatch):
    with pytest.raises(fetch.Refused, match="not in the catalogue"):
        fetch.check("model", "../../etc/passwd")
    monkeypatch.setattr(local, "dataset_folder", lambda name: None)
    with pytest.raises(fetch.Refused, match="no folder"):
        fetch.check("dataset", BLOOD)
    monkeypatch.setattr(local, "dataset_folder", lambda name: tmp_path)
    monkeypatch.setattr(local, "free_bytes", lambda folder: fetch.MARGIN)
    with pytest.raises(fetch.Refused, match="GB free"):
        fetch.check("dataset", BLOOD)


def _cached(tmp_path: Path, content: bytes) -> Path:
    blob, snap = tmp_path / "blobs" / "xet", tmp_path / "snapshots" / "abc" / local.WEIGHTS
    blob.parent.mkdir()
    snap.parent.mkdir(parents=True)
    blob.write_bytes(content)
    snap.symlink_to("../../blobs/xet")
    return snap


def test_weights_with_another_sha256_are_removed_with_their_blob(tmp_path):
    snap = _cached(tmp_path, b"weights")
    fetch._check_sha256(snap, hashlib.sha256(b"weights").hexdigest())           # the right one stays
    assert snap.read_bytes() == b"weights"
    with pytest.raises(OSError, match="removed"):
        fetch._check_sha256(snap, "0" * 64)
    assert not snap.is_symlink() and not (tmp_path / "blobs" / "xet").exists()


def _hub(monkeypatch, etag):
    """A Hugging Face that announces ``etag`` (or raises it); returns the downloads it is asked for."""
    import huggingface_hub as hub
    asked = []

    def metadata(*_a, **_k):
        if isinstance(etag, Exception):
            raise etag
        return type("Meta", (), {"etag": etag})()
    monkeypatch.setattr(hub, "get_hf_file_metadata", metadata)
    monkeypatch.setattr(hub, "hf_hub_download", lambda *a, **k: asked.append(a))
    monkeypatch.setattr(local, "free_bytes", lambda folder: 10 ** 13)
    return asked


def test_weights_without_a_published_sum_are_not_downloaded(monkeypatch):
    asked = _hub(monkeypatch, '"not-a-sha"')
    with pytest.raises(OSError, match="nothing was downloaded"):
        fetch.fetch("model", MODEL)
    assert asked == []


def test_without_network_main_says_so_instead_of_a_traceback(monkeypatch, capsys):
    _hub(monkeypatch, RuntimeError("connection refused"))        # the hub's HTTP errors are not OSError
    assert fetch.main(["model", MODEL]) == 1
    assert capsys.readouterr().err.strip() == "error: Hugging Face did not answer: connection refused"


def test_a_dataset_goes_to_the_folder_of_the_active_profile_and_no_other(tmp_path):
    mine, other = tmp_path / "disk" / "medmnist", tmp_path / "other"
    other.mkdir()
    machines = tmp_path / "machines"
    machines.mkdir()
    for name, root in (("mine", mine), ("other", other)):
        (machines / f"{name}.yaml").write_text(yaml.safe_dump({"data_roots": {"medmnist": str(root)}}), encoding="utf-8")
    env = {"PARAVIT_MACHINE": "mine"}
    assert local.dataset_folder(BLOOD, env, machines) == mine           # not there yet, and still that one
    assert not local.dataset_here(BLOOD, env, machines)


def test_a_folder_on_a_disk_that_is_not_mounted_is_not_created(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "dataset_folder", lambda name: tmp_path / "disk" / "medmnist")
    with pytest.raises(fetch.Refused, match="is its disk mounted"):
        fetch.check("dataset", BLOOD)
    (tmp_path / "disk").mkdir()
    monkeypatch.setattr(local, "free_bytes", lambda folder: 10 ** 13)
    assert fetch.check("dataset", BLOOD)[1] == tmp_path / "disk" / "medmnist"


def test_main_prints_the_reason_in_the_language_asked(capsys):
    from src.i18n import set_lang
    try:
        assert fetch.main(["model", "nobody", "--lang", "es"]) == 1
    finally:
        set_lang("en")
    assert capsys.readouterr().err.strip() == "error: nobody no está en el catálogo"


# ── Downloads and routes ──────────────────────────────────────────────────────────────────

FAKE = "import sys,time; print('progress 10 100', flush=True); time.sleep(60)"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """The API on an empty root, with an empty cache and a process that stands for the download."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(local, "hub_cache", lambda: tmp_path / "hub")
    monkeypatch.setattr(local, "dataset_folder", lambda name, *a: tmp_path)
    monkeypatch.setattr(local, "dataset_here", lambda name, *a: (tmp_path / name).exists())
    monkeypatch.setattr(local, "free_bytes", lambda folder: 10**12)
    real, script = runner.start, [FAKE]
    asked: list[list[str]] = []

    def start(argv, spec, gpus=(), jobs_dir=None):
        asked.append(argv)
        return real([sys.executable, "-c", script[0]], spec, gpus, jobs_dir)
    monkeypatch.setattr(runner, "start", start)
    app = create_app(tmp_path, dist=tmp_path / "no-dist")
    jobs = app.state.launch.jobs_dir
    yield type("Env", (), {"client": TestClient(app, base_url="http://127.0.0.1"), "jobs": jobs, "asked": asked,
                           "script": script, "root": tmp_path})
    for d in downloads.all_downloads(jobs):
        if d.status == runner.RUNNING:
            downloads.stop(d.id, jobs)


def ask(env, kind="model", name=MODEL, headers=DOWNLOAD):
    return env.client.post("/api/downloads", json={"kind": kind, "name": name}, headers=headers)


def until(ready, seconds=20.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ready():
            return True
        time.sleep(0.05)
    return False


def _state(env, name=BLOOD):
    shelves = env.client.get("/api/explore/datasets").json()["shelves"]
    return next(d["download"] for s in shelves for d in s["datasets"] if d["name"] == name)


def test_a_download_runs_shows_its_progress_and_stops(env):
    r = ask(env, "dataset", BLOOD)
    assert r.status_code == 200 and r.json()["state"] == "running"
    assert env.asked[0][1:] == ["-m", "src.explore.fetch", "dataset", BLOOD, "--lang", "en"]
    assert until(lambda: _state(env)["done"] == 10)
    assert _state(env)["total"] == 100
    assert ask(env, "dataset", BLOOD).status_code == 409                       # already on its way
    assert env.client.get("/api/jobs").json() == []                            # it is not a training
    job = r.json()["job_id"]
    stopped = env.client.post(f"/api/downloads/{job}/stop", json={}, headers=STOP)
    assert stopped.status_code == 200 and stopped.json()["state"] == "absent"  # stopped is not a failure


def test_a_download_that_fails_says_why_and_one_that_ends_is_here(env):
    env.script[0] = "import sys; print('error: no network', file=sys.stderr); sys.exit(1)"
    ask(env, "dataset", BLOOD)
    assert until(lambda: _state(env)["state"] == "failed")
    assert _state(env)["error"] == "no network"
    env.script[0] = f"open({str(env.root / BLOOD)!r}, 'w').close()"
    ask(env, "dataset", BLOOD)
    assert until(lambda: _state(env)["state"] == "here")


def test_only_catalogued_names_are_downloaded(env):
    for kind, name in (("model", "someone/else"), ("model", BLOOD), ("dataset", "panda"), ("dataset", MODEL)):
        r = ask(env, kind, name)
        assert r.status_code == 422 and "catalogue" in r.json()["detail"], (kind, name)
    assert ask(env, "script", MODEL).status_code == 422
    assert env.asked == []


def test_three_downloads_at_most(env):
    for name in list(catalog.models())[:3]:
        assert ask(env, name=name).status_code == 200
    assert ask(env, "dataset", BLOOD).status_code == 409


def test_downloads_are_guarded_like_a_launch(env):
    assert ask(env, headers={}).status_code == 403
    assert ask(env, headers={"X-Paravit-Action": "launch"}).status_code == 403
    assert ask(env, headers={**DOWNLOAD, "Origin": "http://evil.example"}).status_code == 403
    reader = TestClient(create_app(env.root, dist=env.root / "no-dist", read_only=True), base_url="http://127.0.0.1")
    r = reader.post("/api/downloads", json={"kind": "model", "name": MODEL}, headers=DOWNLOAD)
    assert r.status_code == 403
    assert env.asked == []


def test_stop_only_knows_downloads(env):
    r = env.client.post("/api/downloads/06122026_100000_ab12/stop", json={}, headers=STOP)
    assert r.status_code == 404


def test_the_networks_come_with_their_reasons_in_the_language_of_the_page(env):
    out = env.client.get("/api/explore/models", headers={"X-Paravit-Lang": "es"}).json()
    assert [s["key"] for s in out["shelves"]] == ["better", "families", "small", "unlabelled", "recent"]
    first = out["shelves"][0]["models"][0]
    assert "ViT-B/16" in out["shelves"][0]["note"] and "{" not in out["shelves"][0]["note"]
    assert first["reason"] == "" and first["download"]["state"] == "absent"
    assert all("prendió" in m["reason"] for m in out["shelves"][3]["models"])
    assert out["reference"]["name"] == catalog.REFERENCE and len(out["points"]) > 100
    found = env.client.get("/api/explore/models/search", params={"q": "resnet18", "limit": 3}).json()
    assert found["total"] >= 3 and len(found["models"]) == 3


def test_the_example_pictures_the_api_counts_exist(env):
    pictures = REPO / "frontend" / "public" / "explore"
    for shelf in env.client.get("/api/explore/datasets").json()["shelves"]:
        for d in shelf["datasets"]:
            assert d["pictures"] >= 2
            assert all((pictures / f"{d['name']}_{k}.png").is_file() for k in range(d["pictures"]))


def test_the_catalogue_file_is_what_the_script_writes():
    raw = json.loads(catalog.CATALOG_PATH.read_text(encoding="utf-8"))
    names = [m["name"] for m in raw["models"]]
    assert len(set(names)) == len(names) and catalog.REFERENCE in names


# ── Families and outlines ─────────────────────────────────────────────────────

def _joined(runs):
    out = []
    for n, grid, channels, _ in runs:
        if out and out[-1][1:] == (grid, channels):
            out[-1] = (out[-1][0] + n, grid, channels)
        else:
            out.append((n, grid, channels))
    return out


def test_the_outlines_agree_with_the_sheets_of_the_project():
    """Both are measured, by two programs that find the blocks in different ways."""
    sheets = json.loads((REPO / "src/models/sheets.json").read_text())
    compared = 0
    for name, sheet in sheets.items():
        shape = catalog.shapes().get((name, sheet["img_size"]))
        if shape is None:
            continue
        compared += 1
        assert _joined(shape.runs) == _joined([(s["blocks"], s["grid"], s["channels"], 0) for s in sheet["stages"] if s["blocks"]]), name
    assert compared >= 10


@pytest.mark.parametrize("name,blocks,attending", [
    ("swin_tiny_patch4_window7_224", [2, 2, 6, 2], 12), ("convnext_tiny", [3, 3, 9, 3], 0), ("coatnet_0_rw_224", [2, 3, 7, 2], 9),
    ("vit_base_patch16_224", [12], 12), ("mixer_b16_224", [12], 0), ("resnet50", [3, 4, 6, 3], 0), ("pit_b_224", [3, 6, 4], 13)])
def test_the_blocks_are_those_of_the_papers(name, blocks, attending):
    shape = catalog.shapes()[name, 224]
    assert [n for n, _, _ in _joined(shape.runs)] == blocks
    assert shape.attending == attending


@pytest.mark.parametrize("name,size,depth,attending", [
    ("convmixer_1536_20", 224, 20, 0), ("vgg16", 224, 13, 0), ("resnetrs101", 192, 33, 0), ("mobilenetv3_large_100", 224, 15, 0),
    ("efficientnet_b0", 224, 16, 0), ("volo_d1_224", 224, 20, 20), ("visformer_small", 224, 15, 8), ("densenet121", 224, 58, 0),
    ("xception41", 299, 13, 0), ("dpn107", 224, 35, 0), ("edgenext_small", 256, 18, 0), ("emo2_1m", 224, 11, 9)])
def test_pieces_between_blocks_are_not_blocks(name, size, depth, attending):
    """Convolutions of the entrance, reductions and heads do not count; nor attention between channels."""
    shape = catalog.shapes()[name, size]
    assert (shape.depth, shape.attending) == (depth, attending)


def test_a_network_is_drawn_at_the_size_of_its_own_images():
    for m in catalog.models().values():
        shape = catalog.shape_of(m)
        assert shape is None or shape.img_size == m.input
    a, b = (catalog.shapes()["caformer_s36", s].runs[-1] for s in (224, 384))
    assert (a[1], b[1]) == (7, 12)


def test_every_network_belongs_to_one_family_with_its_idea():
    found = catalog.by_family()
    assert sum(len(f.models) for f in found) == len(catalog.models())
    assert [f.downloads for f in found] == sorted((f.downloads for f in found), reverse=True)
    assert [f.key for f in found if not all(families.idea(f.key))] == []
    without = {f.key for f in found if catalog.shape_of(f.face) is None}
    assert without == {"crossvit", "hrnet"}


def test_the_families_route_and_the_search_inside_one(tmp_path):
    client = TestClient(create_app(tmp_path, dist=tmp_path), base_url="http://127.0.0.1")
    got = client.get("/api/explore/models/families", headers={"X-Paravit-Lang": "es"}).json()
    assert got["total"] == len(catalog.models())
    swin = next(f for f in got["families"] if f["key"] == "swin_transformer")
    assert (swin["label"], swin["n_runs"]) == ("Swin", 0)
    assert swin["idea"].startswith("Atención dentro de ventanas")
    assert swin["outline"][0]["attention"] is True
    inside = client.get("/api/explore/models/search", params={"family": "swin_transformer", "q": "tiny"}).json()
    assert 0 < inside["total"] < swin["n_models"]
    assert {m["family"] for m in inside["models"]} == {"swin_transformer"}
