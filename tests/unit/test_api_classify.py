"""Probar una imagen con un run (src/api/classify.py, classify_routes.py).

Las rutas se prueban con ``scripts/predict.py`` sustituido; la última prueba lanza el de verdad con
un checkpoint de juguete y compara su respuesta con la de la orden de terminal. ``logs/`` y
``checkpoints/`` son temporales.
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import classify, classify_routes, write_security  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.runs.run_registry import discover_runs  # noqa: E402

HOST = "http://127.0.0.1"
GOOD = {"X-Paravit-Action": "classify", "Content-Type": "image/png"}
TS = "25102026_120000"
FOLDER = ("medmnist_derma", "single", "vit_tiny_patch16_224")
CONFIG = {"data": {"name": "medmnist_derma", "size": 28},
          "model": {"name": "vit_tiny_patch16_224", "dropout": 0.1},
          "training": {"batch_size": 8}, "checkpoint": {"dir": "checkpoints/local"}, "output": {"env": "local"}}


def png(size=(28, 28), kind="PNG") -> bytes:
    out = io.BytesIO()
    Image.effect_noise(size, 60).convert("RGB").save(out, kind)
    return out.getvalue()


def make_run(root: Path, config=CONFIG, *, weights=True) -> Path:
    logs = root.joinpath("logs", "local", *FOLDER)
    logs.mkdir(parents=True)
    (logs / f"train_{TS}.log").write_text("x\n", encoding="utf-8")
    if config is not None:
        (logs / f"run_{TS}.json").write_text(json.dumps(
            {"v": 1, "type": "run_manifest", "run_id": TS, "dataset": config["data"]["name"],
             "model": config["model"]["name"], "mode": "single", "config": config}), encoding="utf-8")
    folder = root.joinpath("checkpoints", "local", *FOLDER, TS)
    if weights:
        folder.mkdir(parents=True)
        (folder / "best.pt").write_bytes(b"toy")
    return folder


def _client(root, **kwargs):
    return TestClient(create_app(root, dist=root / "none", **kwargs), base_url=HOST)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    make_run(tmp_path)
    client = _client(tmp_path)
    return client, client.get("/api/runs").json()[0]["id"], tmp_path


@pytest.fixture
def fake(monkeypatch):
    """``scripts/predict.py`` replaced: it keeps what it was asked and writes a two-class answer."""
    seen, real = [], subprocess.run

    def run(cmd, **kwargs):
        script = next((i for i, part in enumerate(cmd) if part.endswith("predict.py")), None)
        if script is None:                               # the reading of the dataset registry
            return real(cmd, **kwargs)
        args = dict(zip(cmd[script + 1:-1:2], cmd[script + 2:-1:2]))
        image = Path(cmd[-1])
        seen.append({"cmd": cmd, "env": kwargs["env"], "timeout": kwargs["timeout"], "image": image.read_bytes(),
                     "mode": image.parent.stat().st_mode & 0o777, "folder": image.parent,
                     "config": yaml.safe_load(Path(args["--config"]).read_text())})
        Path(args["--out"]).write_text("file,predicted,prob,p_a,p_b\nx,b,0.75,0.25,0.75\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(classify.subprocess, "run", run)
    return seen


def send(client, run_id, data=None, headers=GOOD):
    return client.post(f"/api/runs/{run_id}/classify", content=png() if data is None else data, headers=headers)


def test_the_run_gives_the_command_config_and_checkpoint_and_nothing_is_left(env, fake):
    client, run_id, root = env
    info = client.get(f"/api/runs/{run_id}/classify").json()
    expects = info.pop("expects")
    assert "28 x 28 px colour image" in expects
    assert info.pop("samples") == "This run has no monitored samples."
    assert info == {"reason": "", "weights": "best.pt", "medical": "yes", "max_bytes": classify.MAX_IMAGE_BYTES}
    image = png()
    out = send(client, run_id, image)
    assert out.status_code == 200, out.text
    assert out.json() == {"predicted": ["b"], "expected_grade": None, "threshold": None, "threshold_stored": True,
                          "classes": [{"name": "a", "probability": 0.25}, {"name": "b", "probability": 0.75}],
                          "explanation": None, "place": None}
    call, = fake
    cmd = call["cmd"]
    assert cmd[:3] == [shutil.which("nice"), "-n", "10"]                  # low priority
    assert cmd[3] == sys.executable and cmd[4].endswith("scripts/predict.py")
    assert cmd[cmd.index("--device") + 1] == "cpu" and call["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert Path(cmd[cmd.index("--checkpoint") + 1]) == root.joinpath("checkpoints", "local", *FOLDER, TS, "best.pt")
    assert call["config"] == CONFIG and call["image"] == image and call["timeout"] == classify.TIMEOUT_S
    assert cmd[-1].endswith("image.png") and call["mode"] == 0o700 and not call["folder"].exists()


@pytest.mark.parametrize("config, weights, reason", [
    (None, True, "did not record its config"),
    (CONFIG, False, "no checkpoint of this run"),
    ({**CONFIG, "data": {"name": "bigearthnet"}}, True, "not a single image file"),
    ({**CONFIG, "data": {"name": "nope"}}, True, "not known"),
])
def test_why_a_run_cannot_classify(tmp_path, fake, config, weights, reason):
    make_run(tmp_path, config, weights=weights)
    client = _client(tmp_path)
    run_id = client.get("/api/runs").json()[0]["id"]
    assert reason in client.get(f"/api/runs/{run_id}/classify").json()["reason"]
    out = send(client, run_id)
    assert out.status_code == 409 and reason in out.json()["detail"] and fake == []


def test_the_model_is_the_one_trained_even_if_the_config_names_another(env, fake):
    client, run_id, root = env
    file = root.joinpath("logs", "local", *FOLDER, f"run_{TS}.json")
    manifest = json.loads(file.read_text())
    manifest["model"] = "swin_tiny_patch4_window7_224"              # given with --model
    file.write_text(json.dumps(manifest))
    assert send(client, run_id).status_code == 200
    assert fake[0]["config"]["model"] == {**CONFIG["model"], "name": "swin_tiny_patch4_window7_224"}


def test_what_is_not_an_accepted_image_is_refused(env, fake, monkeypatch):
    client, run_id, _ = env
    assert "not a PNG, JPEG" in send(client, run_id, b"not an image").json()["detail"]
    assert "PNG, JPEG" in send(client, run_id, png(kind="GIF")).json()["detail"]
    monkeypatch.setattr(classify, "MAX_PIXELS", 100)
    assert "too many pixels" in send(client, run_id).json()["detail"]
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)               # PIL's own bomb check
    assert send(client, run_id).status_code == 422
    assert fake == []
    for kind, ext in (("JPEG", ".jpg"), ("TIFF", ".tif"), ("BMP", ".bmp")):
        assert classify.image_extension(png(kind=kind, size=(8, 8))) == ext


def test_the_larger_limit_is_only_of_this_route(env, fake):
    client, run_id, _ = env
    big = b"\0" * (write_security.MAX_BODY_BYTES + 1)
    assert send(client, run_id, big).status_code == 422                 # read, and not an image
    json_headers = {"X-Paravit-Action": "report", "Content-Type": "application/json"}
    assert client.post("/api/launch/check", content=big, headers=json_headers).status_code == 413
    assert client.post(f"/api/runs/{run_id}/note", content=big, headers=json_headers).status_code == 413
    over = b"\0" * (classify.MAX_IMAGE_BYTES + 1)
    assert send(client, run_id, over).status_code == 413
    chunks = iter([over[:1000], over[1000:]])                            # no Content-Length
    assert client.post(f"/api/runs/{run_id}/classify", content=chunks, headers=GOOD).status_code == 413
    assert fake == []


def test_the_upload_is_guarded(env, fake):
    client, run_id, root = env
    assert send(client, run_id, headers={"Content-Type": "image/png"}).status_code == 403
    assert send(client, run_id, headers={**GOOD, "Content-Type": "application/json"}).status_code == 415
    assert send(client, run_id, headers={**GOOD, "Content-Type": "text/plain"}).status_code == 415
    assert send(client, run_id, headers={**GOOD, "Origin": "http://evil.test"}).status_code == 403
    assert send(client, run_id, headers={**GOOD, "Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert send(_client(root, read_only=True), run_id).status_code == 403
    assert send(_client(root, token="secret"), run_id).status_code == 403
    assert send(client, "nope").status_code == 404
    assert fake == []


def test_one_at_a_time_timeout_and_failure(env, monkeypatch):
    client, run_id, _ = env
    with classify._BUSY:
        busy = send(client, run_id)
        assert busy.status_code == 409 and "Another image" in busy.json()["detail"]
    folders = []

    def slow(cmd, **kwargs):
        folders.append(Path(cmd[-1]).parent)
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(classify.subprocess, "run", slow)
    assert send(client, run_id).status_code == 504

    def broken(cmd, **kwargs):
        folders.append(Path(cmd[-1]).parent)
        return subprocess.CompletedProcess(cmd, 1, "", f"ERROR: {cmd[-1]}: no se puede leer\n")

    monkeypatch.setattr(classify.subprocess, "run", broken)
    out = send(client, run_id)
    assert out.status_code == 500 and out.json()["detail"] == "ERROR: image.png: no se puede leer"
    assert len(folders) == 2 and not any(f.exists() for f in folders)
    assert not classify._BUSY.locked()


def test_sigmoid_answers_keep_the_classes_over_the_threshold(tmp_path):
    out = tmp_path / "out.csv"
    out.write_text("file,predicted,prob,p_a,p_b,p_c\nx,a;c,0.9,0.9,0.1,0.6\n")
    got = classify.read_answer(out, "Umbral     : 0.55\n")
    assert got["predicted"] == ["a", "c"] and got["threshold"] == 0.55 and got["threshold_stored"]
    out.write_text("file,predicted,prob,p_a\nx,-,0.2,0.2\n")
    got = classify.read_answer(out, "[aviso] el checkpoint no guarda el umbral; se usa 0.5\nUmbral     : 0.50\n")
    assert got["predicted"] == [] and not got["threshold_stored"]


def test_the_page_is_told_which_image_the_model_expects():
    from src.data import medmnist, panda
    from src.data.cards import card_of

    assert classify.MEDMNIST_SIZE == medmnist.DEFAULT_SIZE
    assert card_of("panda").default_mosaics == panda.DEFAULT_MOSAIC_DIR
    assert card_of("panda").input_size == panda.DEFAULT_IMAGE_SIZE
    assert "16 tissue tiles of 256 px (mosaics_l1_16x256), resized to 512 px" in classify.expected_input("panda", {}, 3)
    other = classify.expected_input("panda", {"mosaics": "mosaics_l1_36x256", "image_size": 768}, 3)
    assert "36 tissue tiles" in other and "768 px" in other
    assert "(mine), resized" in classify.expected_input("panda", {"mosaics": "/data/mine"}, 3)
    assert "36 tissue tiles" in classify.expected_input("sicapv2", {}, 3)
    assert "64 x 64 px grayscale" in classify.expected_input("medmnist_chest", {"size": 64}, 1)


def test_keep_all_takes_the_newest_epoch_file(tmp_path, fake):
    folder = make_run(tmp_path, weights=False)
    folder.mkdir(parents=True)
    for epoch, when in ((3, 100), (12, 200)):
        path = folder / f"checkpoint_epoch_{epoch:03d}.pt"
        path.write_bytes(b"toy")
        os.utime(path, (when, when))
    client = _client(tmp_path)
    run_id = client.get("/api/runs").json()[0]["id"]
    assert client.get(f"/api/runs/{run_id}/classify").json()["weights"] == "checkpoint_epoch_012.pt"
    assert send(client, run_id).status_code == 200
    cmd = fake[0]["cmd"]
    assert cmd[cmd.index("--checkpoint") + 1] == str(folder / "checkpoint_epoch_012.pt")


@pytest.mark.parametrize("declared", ["../elsewhere", "{tmp}/elsewhere", "checkpoints/../elsewhere"])
def test_the_manifest_cannot_lead_outside_checkpoints(tmp_path, declared):
    config = {**CONFIG, "checkpoint": {"dir": declared.format(tmp=tmp_path)}}
    make_run(tmp_path, config, weights=False)
    outside = tmp_path.joinpath("elsewhere", *FOLDER, TS)
    outside.mkdir(parents=True)
    (outside / "best.pt").write_bytes(b"toy")
    client = _client(tmp_path)
    run_id = client.get("/api/runs").json()[0]["id"]
    assert "no checkpoint" in client.get(f"/api/runs/{run_id}/classify").json()["reason"]


def test_a_stamp_in_the_manifest_is_not_a_path_and_a_linked_folder_is_followed(tmp_path, fake):
    folder = make_run(tmp_path, weights=False)
    manifest = tmp_path.joinpath("logs", "local", *FOLDER, f"run_{TS}.json")
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "run_id": "../../../../../../elsewhere"}))
    disk = tmp_path / "disk"                                             # checkpoints/local on another disk
    disk.joinpath(*FOLDER, TS).mkdir(parents=True)
    disk.joinpath(*FOLDER, TS, "best.pt").write_bytes(b"toy")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "local").symlink_to(disk)
    client = _client(tmp_path)
    run_id = client.get("/api/runs").json()[0]["id"]
    assert send(client, run_id).status_code == 200
    assert fake[0]["cmd"][fake[0]["cmd"].index("--checkpoint") + 1] == str(folder / "best.pt")


def test_phone_jpegs_are_accepted_and_cut_images_refused(env, fake):
    client, run_id, _ = env
    out = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(out, "MPO", save_all=True, append_images=[Image.new("RGB", (16, 16))])
    jpeg = {**GOOD, "Content-Type": "image/jpeg"}
    assert send(client, run_id, out.getvalue(), jpeg).status_code == 200
    assert fake[0]["cmd"][-1].endswith("image.jpg")
    for kind in ("PNG", "JPEG", "BMP"):
        whole = png((64, 64), kind)
        cut = send(client, run_id, whole[:len(whole) // 2])
        assert cut.status_code == 422 and "damaged or cut short" in cut.json()["detail"], kind
    spanish = send(client, run_id, png((64, 64))[:200], {**GOOD, "X-Paravit-Lang": "es"})
    assert "incompleto" in spanish.json()["detail"]
    assert len(fake) == 1


def test_the_negative_of_a_binary_task_is_an_answer(tmp_path):
    out = tmp_path / "out.csv"
    out.write_text("file,predicted,prob,p_malignant\nx,-,0.2,0.2\n")
    got = classify.read_answer(out, "Umbral     : 0.50\n", "binary")
    assert got["predicted"] == ["not malignant"]
    assert got["classes"] == [{"name": "malignant", "probability": 0.2},
                              {"name": "not malignant", "probability": 0.8}]
    out.write_text("file,predicted,prob,p_malignant\nx,malignant,0.9,0.9\n")
    assert classify.read_answer(out, "Umbral     : 0.50\n", "binary")["predicted"] == ["malignant"]


def test_the_web_answers_the_same_as_predict_in_the_terminal(tmp_path, monkeypatch):
    """The real script, on the CPU, with a toy checkpoint of the model of the config."""
    torch = pytest.importorskip("torch")
    from src.models.vit import build_model

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    folder = make_run(tmp_path)
    torch.manual_seed(0)
    model = build_model(model_name=CONFIG["model"]["name"], num_classes=7, pretrained=False)
    torch.save({"model_state_dict": model.state_dict(), "model_name": CONFIG["model"]["name"], "epoch": 1},
               folder / "best.pt")
    client = _client(tmp_path)
    run_id = client.get("/api/runs").json()[0]["id"]
    image = tmp_path / "lesion.png"
    image.write_bytes(png())

    out = send(client, run_id, image.read_bytes())
    assert out.status_code == 200, out.text
    config, table = tmp_path / "config.yaml", tmp_path / "preds.csv"
    config.write_text(yaml.safe_dump(CONFIG))
    subprocess.run([sys.executable, str(classify.ROOT / "scripts" / "predict.py"), "--config", str(config),
                    "--checkpoint", str(folder), "--device", "cpu", "--out", str(table), str(image)],
                   check=True, capture_output=True)
    with open(table, newline="") as f:
        row = next(csv.DictReader(f))
    got = out.json()
    assert got["predicted"] == [row["predicted"]]
    assert {f"p_{c['name']}": c["probability"] for c in got["classes"]} == {
        k: float(v) for k, v in row.items() if k.startswith("p_")}
    assert len(got["classes"]) == 7

    explained = client.post(f"/api/runs/{run_id}/classify?explain=true", content=image.read_bytes(), headers=GOOD)
    assert explained.status_code == 200, explained.text
    found = explained.json()
    assert found["classes"] == got["classes"]
    e = found["explanation"]
    assert e["grid"] == 7
    assert e["target"] == got["predicted"][0]
    assert len(e["maps"]) == 7
    assert e["before"] == pytest.approx(max(c["probability"] for c in got["classes"]), abs=1e-3)


def test_the_folder_of_a_hub_dataset_is_the_one_of_this_machine(tmp_path):
    """Its classes are in its folder, also to classify a loose image; the manifest hides where it was."""
    name = "hf_someone_fields"
    make_run(tmp_path, {**CONFIG, "data": {"name": name, "root": "<data_root:huggingface>", "image_size": 64}})
    run = discover_runs(tmp_path)[0]
    entry = {"loose_images": True, "task": "multiclass", "in_channels": 3}
    assert classify.setup_of(run, tmp_path, {name: entry}).config["data"] == {"name": name, "image_size": 64}


def test_nothing_is_known_of_the_images_of_the_hub():
    assert [classify.medical(d) for d in ("medmnist_derma", "bigearthnet", "hf_blanchon_eurosat_rgb")] == ["yes", "no", "unknown"]


def test_a_binary_answer_has_the_map_of_its_negative(tmp_path):
    found = {"file": "x", "grid": 2, "target": "malignant", "negative": True, "under": False,
             "drops": {"malignant": [[-0.3, 0.0], [0.1, 0.0]]},
             "check": {"covered": 0.25, "before": 0.8, "hot": 0.5, "moved": 0.8, "clear": True}}
    file = tmp_path / "explain.json"
    file.write_text(json.dumps([found]))
    e = classify.read_explanation(file)
    assert e["target"] == "not malignant" == e["maps"][1]["name"]
    assert e["maps"][1]["drops"] == [[0.3, 0.0], [-0.1, 0.0]]
    file.write_text(json.dumps([{"file": "x", "grid": None}]))
    assert "paravit explain" in classify.read_explanation(file)["reason"]


# ── The samples of the monitor ─────────────────────────────────────────────────

JSON = {"X-Paravit-Action": "classify", "Content-Type": "application/json"}


def add_monitor(root: Path, config=CONFIG, **arrays) -> Path:
    folder = root.joinpath("logs", "local", *FOLDER, f"inspect_{TS}")
    folder.mkdir()
    np.savez_compressed(folder / "monitor_set.npz", **{
        "indices": np.array([4, 7]), "targets": np.eye(7, dtype=np.uint8)[:2], "classes": np.array(list("abcdefg")),
        "task": np.array("multiclass"), **arrays})
    return folder


def ask(client, run_id, pos=1, headers=JSON):
    return client.post(f"/api/runs/{run_id}/errors/samples/{pos}/explain", content="{}", headers=headers)


def test_a_monitored_sample_is_explained_by_its_position(env, monkeypatch):
    client, run_id, root = env
    folder, seen = add_monitor(root), []

    def explain(setup, monitor, pos):
        seen.append((setup.checkpoint.name, monitor, pos))
        return {"predicted": ["b"], "classes": [{"name": "b", "probability": 1.0}]}

    monkeypatch.setattr(classify, "explain_sample", explain)
    assert client.get(f"/api/runs/{run_id}/classify").json()["samples"] == ""
    assert ask(client, run_id).json()["predicted"] == ["b"]
    assert seen == [("best.pt", folder, 1)]
    assert ask(client, run_id, 2).status_code == 404
    assert ask(client, run_id, -1).status_code == 422
    assert ask(client, run_id, headers={**JSON, "X-Paravit-Action": "launch"}).status_code == 403
    assert ask(_client(root, read_only=True), run_id).status_code == 403
    assert len(seen) == 1


def test_why_a_monitored_sample_cannot_be_explained(tmp_path, fake):
    make_run(tmp_path, {**CONFIG, "data": {"name": "bigearthnet"}})
    client = _client(tmp_path)
    run_id = client.get("/api/runs").json()[0]["id"]
    out = ask(client, run_id)
    assert out.status_code == 409
    assert "no monitored samples" in out.json()["detail"]
    folder = add_monitor(tmp_path)
    info = client.get(f"/api/runs/{run_id}/classify").json()
    assert "not a single image file" in info["reason"]          # its samples can be read all the same
    assert info["samples"] == ""
    assert info["weights"] == "best.pt"
    (folder / "monitor_set.npz").write_bytes(b"cut")
    assert "cannot be read" in ask(client, run_id).json()["detail"]
    assert fake == []


def test_a_split_that_is_not_here_is_told_before_asking(tmp_path, fake, monkeypatch):
    config = {**CONFIG, "data": {"name": "panda", "root": "<data_root:panda>", "splits": "<abs>/splits_fold1.csv"}}
    make_run(tmp_path, config)
    add_monitor(tmp_path, config)
    data = tmp_path / "panda"
    data.mkdir()
    monkeypatch.setattr(classify_routes, "dataset_root", lambda name: data)
    client = _client(tmp_path)
    run_id = client.get("/api/runs").json()[0]["id"]
    why = client.get(f"/api/runs/{run_id}/classify").json()["samples"]
    assert "put splits_fold1.csv in the folder of the dataset" in why
    assert ask(client, run_id).status_code == 409
    (data / "splits_fold1.csv").write_text("image_id,split\n")
    assert client.get(f"/api/runs/{run_id}/classify").json()["samples"] == ""


def test_the_hidden_folders_of_the_manifest_are_left_to_the_machine_profile():
    from src.machine import MachineProfile, apply_profile
    from src.run_manifest import for_this_machine

    data = {"name": "bigearthnet", "size": 28, "root": "<data_root:bigearthnet>", "splits": "<abs>/fold1.csv",
            "metadata": "<data_root:bigearthnet.metadata>/metadata_demo.parquet"}
    cfg = {"data": for_this_machine(data), "output": {"env": "local"}}
    assert cfg["data"] == {"name": "bigearthnet", "size": 28, "splits": "fold1.csv", "metadata": "metadata_demo.parquet"}
    assert for_this_machine({"root": "<abs>/panda"}) == {}
    apply_profile(cfg, MachineProfile(name="pc", env="local", data_roots={
        "bigearthnet": {"root": "/data/s2", "metadata_dir": "/data"}}))
    assert (cfg["data"]["root"], cfg["data"]["metadata"]) == ("/data/s2", "/data/metadata_demo.parquet")


def test_the_real_script_explains_a_sample_of_the_validation(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from src.models.vit import build_model
    from src.training.monitor import thumbnails
    from src.data.registry import dataset_spec_from_config

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (9, 28, 28, 3), dtype=np.uint8)
    (tmp_path / "data").mkdir()
    np.savez(tmp_path / "data" / "dermamnist.npz", val_images=images, val_labels=np.arange(9)[:, None] % 7)
    config = {**CONFIG, "data": {**CONFIG["data"], "root": str(tmp_path / "data")}}
    folder = make_run(tmp_path, config)
    torch.manual_seed(0)
    model = build_model(model_name=CONFIG["model"]["name"], num_classes=7, pretrained=False)
    torch.save({"model_state_dict": model.state_dict(), "model_name": CONFIG["model"]["name"], "epoch": 1},
               folder / "best.pt")
    val = dataset_spec_from_config(config).dataset(config["data"], "val")
    shown = torch.stack([val[i][0] for i in (4, 7)])
    monitor = add_monitor(tmp_path, targets=np.eye(7, dtype=np.uint8)[[4, 0]], thumbs=thumbnails(shown, 28))
    client = _client(tmp_path)
    run_id = client.get("/api/runs").json()[0]["id"]
    out = ask(client, run_id)
    assert out.status_code == 200, out.text
    with torch.inference_mode():
        expected = torch.softmax(model.eval()(shown[1:]), 1)[0]
    assert [c["probability"] for c in out.json()["classes"]] == pytest.approx(expected.tolist(), abs=1e-3)
    assert out.json()["explanation"]["grid"] == 7
    shutil.rmtree(monitor)
    add_monitor(tmp_path, targets=np.eye(7, dtype=np.uint8)[[4, 0]], thumbs=thumbnails(shown.flip(0), 28))
    other = ask(client, run_id)
    assert other.status_code == 500
    assert "no es la del entrenamiento" in other.json()["detail"]
    (tmp_path / "data" / "dermamnist.npz").unlink()
    assert "en esta máquina no está" in ask(client, run_id).json()["detail"]
