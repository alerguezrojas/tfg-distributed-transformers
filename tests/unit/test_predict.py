"""Unit tests for scripts/predict.py — classify loose images with a trained checkpoint.

A tiny timm model (resnet18, random weights) is saved with the checkpoint format of
``Trainer._checkpoint_state``; the images are synthetic PNGs. All on CPU, no dataset.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location("predict_script", ROOT / "scripts" / "predict.py")
predict = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(predict)

from src.data.registry import dataset_spec_from_config  # noqa: E402
from src.training.monitor import thumbnails  # noqa: E402
from src.training.tasks import MultiLabelTask  # noqa: E402
from eval import build_eval_model  # noqa: E402

N_CLASSES = 6        # PANDA: ISUP 0-5


def _cfg(name="panda", **data):
    return {"data": {"name": name, "root": "unused", "image_size": 32, **data},
            "model": {"name": "resnet18"}, "training": {}}


def _save_checkpoint(path, cfg, seed, metrics=None):
    spec = dataset_spec_from_config(cfg)
    torch.manual_seed(seed)
    model = build_eval_model(cfg, "resnet18", spec)
    torch.save({"epoch": 3, "model_state_dict": model.state_dict(), "metrics": metrics or {},
                "model_name": "resnet18"}, path)


def _images(folder, n=3, size=40):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    paths = []
    for i in range(n):
        p = folder / f"img_{i}.png"
        Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(p)
        paths.append(p)
    return paths


@pytest.fixture
def setup(tmp_path):
    cfg = _cfg()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    ck1, ck2 = tmp_path / "a.pt", tmp_path / "b.pt"
    _save_checkpoint(ck1, cfg, 1)
    _save_checkpoint(ck2, cfg, 2)
    return cfg, cfg_path, ck1, ck2, _images(tmp_path / "imgs")


def _run(cfg_path, cks, inputs, *extra):
    args = ["--config", str(cfg_path), *[a for c in cks for a in ("--checkpoint", str(c))],
            *map(str, extra), *map(str, inputs)]
    predict.main(args)


# ── Inputs ─────────────────────────────────────────────────────────────────────

def test_collect_inputs_folder_is_sorted_recursive_and_deduplicated(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("b.png", "a.jpg", "sub/c.TIF", "notes.txt"):
        Image.new("RGB", (4, 4)).save(tmp_path / name, format="PNG")
    files = predict.collect_inputs([tmp_path, tmp_path / "b.png"])
    assert [f.name for f in files] == ["a.jpg", "b.png", "c.TIF"]


def test_collect_inputs_errors_are_clear(tmp_path):
    with pytest.raises(ValueError, match="no contiene imágenes"):
        predict.collect_inputs([tmp_path])
    txt = tmp_path / "x.txt"
    txt.write_text("hola")
    with pytest.raises(ValueError, match="no es un fichero de imagen"):
        predict.collect_inputs([txt])
    with pytest.raises(ValueError, match="no existe"):
        predict.collect_inputs([tmp_path / "missing.png"])


def test_walk_skips_links_that_leave_the_folder(tmp_path):
    inside, outside = tmp_path / "in", tmp_path / "out"
    inside.mkdir()
    outside.mkdir()
    Image.new("RGB", (4, 4)).save(inside / "ok.png")
    Image.new("RGB", (4, 4)).save(outside / "secret.png")
    (inside / "link.png").symlink_to(outside / "secret.png")
    (inside / "dirlink").symlink_to(outside, target_is_directory=True)
    assert [f.name for f in predict.collect_inputs([inside])] == ["ok.png"]


# ── Output table ───────────────────────────────────────────────────────────────

def test_ordinal_table_has_expected_grade_and_all_probabilities():
    spec = dataset_spec_from_config(_cfg())
    probs = torch.tensor([[0.0, 0.0, 0.5, 0.5, 0.0, 0.0], [1.0, 0, 0, 0, 0, 0]])
    t = predict.build_table(["a", "b"], probs, spec.classes, spec.make_task(), 0.5)
    assert list(t["predicted"]) == [spec.classes[2], spec.classes[0]]
    assert list(t["expected_grade"]) == [2.5, 0.0]
    assert [c for c in t if c.startswith("p_")] == [f"p_{c}" for c in spec.classes]


def test_multilabel_lists_classes_above_the_threshold():
    probs = torch.tensor([[0.9, 0.2, 0.6], [0.1, 0.1, 0.1]])
    t = predict.build_table(["a", "b"], probs, ("x", "y", "z"), MultiLabelTask(), 0.5)
    assert list(t["predicted"]) == ["x;z", "-"]
    assert "expected_grade" not in t


def test_threshold_comes_from_the_checkpoint_or_defaults():
    task = MultiLabelTask()
    infos = [{"epoch": 1, "metrics": {"optimal_threshold": 0.35}}]
    assert predict.decision_threshold(task, infos) == (0.35, True)
    assert predict.decision_threshold(task, [{"epoch": 1, "metrics": {}}]) == (0.5, False)


# ── End to end ─────────────────────────────────────────────────────────────────

def test_predict_prints_table_and_writes_csv(setup, tmp_path, capsys):
    _, cfg_path, ck1, _, imgs = setup
    out = tmp_path / "o" / "preds.csv"
    _run(cfg_path, [ck1], [tmp_path / "imgs"], "--out", out, "--batch-size", "2")
    shown = capsys.readouterr().out
    assert "expected_grade" in shown and "img_0.png" in shown and "resnet18" in shown
    df = pd.read_csv(out)
    assert len(df) == 3 and list(df["file"]) == [str(p) for p in imgs]
    probs = df[[c for c in df if c.startswith("p_")]].to_numpy()
    assert probs.shape == (3, N_CLASSES)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)
    assert np.allclose(df["prob"], probs.max(axis=1), atol=1e-3)
    assert np.allclose(df["expected_grade"], (probs * np.arange(N_CLASSES)).sum(axis=1), atol=1e-2)


def test_ensemble_is_the_mean_of_the_members(setup, tmp_path):
    _, cfg_path, ck1, ck2, _ = setup
    outs = {}
    for name, cks in (("a", [ck1]), ("b", [ck2]), ("ab", [ck1, ck2])):
        outs[name] = tmp_path / f"{name}.csv"
        _run(cfg_path, cks, [tmp_path / "imgs"], "--out", outs[name])
    cols = None
    p = {}
    for name, path in outs.items():
        df = pd.read_csv(path)
        cols = [c for c in df if c.startswith("p_")]
        p[name] = df[cols].to_numpy()
    assert not np.allclose(p["a"], p["b"])
    assert np.allclose(p["ab"], (p["a"] + p["b"]) / 2, atol=2e-5)


def test_single_image_matches_the_same_image_in_a_batch(setup, tmp_path):
    _, cfg_path, ck1, _, imgs = setup
    _run(cfg_path, [ck1], [imgs[1]], "--out", tmp_path / "one.csv")
    _run(cfg_path, [ck1], imgs, "--out", tmp_path / "all.csv")
    one, allp = pd.read_csv(tmp_path / "one.csv"), pd.read_csv(tmp_path / "all.csv")
    cols = [c for c in one if c.startswith("p_")]
    assert np.allclose(one[cols].to_numpy()[0], allp[cols].to_numpy()[1], atol=1e-4)


def test_explain_writes_a_map_per_image_and_the_check(setup, tmp_path, capsys):
    cfg, cfg_path, ck1, ck2, images = setup
    out = tmp_path / "maps"
    _run(cfg_path, [ck1], images, "--explain", out)
    found = json.loads((out / "explain.json").read_text())
    assert [f["file"] for f in found] == [str(p) for p in images]
    assert {f["grid"] for f in found} == {8}                    # PANDA: 16 tiles, four parts each
    first = found[0]
    assert len(first["drops"]) == N_CLASSES
    assert np.shape(first["drops"][first["target"]]) == (8, 8)
    falls = np.array(list(first["drops"].values())).sum(axis=0)
    assert np.abs(falls).max() < 1e-3                           # softmax: what some lose, others gain
    assert set(first["check"]) == {"covered", "before", "hot", "moved", "clear"}
    assert Image.open(out / "000_img_0.png").size == (40, 40)
    assert "tapando lo mismo en otro sitio" in capsys.readouterr().out
    _run(cfg_path, [ck1], images[:1], "--explain", out, "--explain-seconds", 0)
    assert json.loads((out / "explain.json").read_text())[0]["grid"] is None
    with pytest.raises(SystemExit):
        _run(cfg_path, [ck1, ck2], images, "--explain", out)    # not an ensemble


@pytest.mark.parametrize(("threshold", "under"), [(0.5, True), (0.27, True), (0.2, False)])
def test_explain_tells_when_no_class_of_a_multilabel_task_passes(tmp_path, capsys, threshold, under):
    class Net(torch.nn.Module):
        def forward(self, x):
            return torch.logit(torch.tensor([[0.27, 0.1]], dtype=torch.float64)).expand(len(x), -1)

    image, = _images(tmp_path / "one", n=1)
    found, = predict.explain_files([image], [torch.rand(3, 32, 32)], Net(), torch.device("cpu"), MultiLabelTask(),
                                   ["a", "b"], threshold, tmp_path / "out", (4,), None, 8)
    assert (found["target"], found["under"], found["negative"]) == ("a", under, False)
    assert ("Ninguna clase supera el umbral" in capsys.readouterr().out) is under


def test_the_vectors_are_what_the_last_layer_reads(setup, tmp_path):
    cfg, cfg_path, checkpoint, _, images = setup
    out, csv = tmp_path / "v.npz", tmp_path / "p.csv"
    _run(cfg_path, [checkpoint], images, "--vectors", str(out), "--out", str(csv))
    table = pd.read_csv(csv)
    with np.load(out) as z:
        vectors, epoch, metrics = z["vectors"], int(z["epoch"]), json.loads(str(z["metrics"]))
    model = build_eval_model(cfg, "resnet18", dataset_spec_from_config(cfg))
    model.load_state_dict(torch.load(checkpoint, weights_only=True)["model_state_dict"])
    head = predict.last_linear(model)
    with torch.no_grad():
        probs = head(torch.as_tensor(vectors)).softmax(1).numpy()
    assert vectors.shape == (len(images), 512) and epoch == 3 and metrics == {}
    np.testing.assert_allclose(probs, table[[c for c in table if c.startswith("p_")]].to_numpy(), atol=1e-4)
    with pytest.raises(SystemExit):
        predict.parse_args(["x.png", "--checkpoint", "a", "--checkpoint", "b", "--vectors", "v.npz"])


def test_the_picture_of_a_sixteen_bit_image_is_not_white(tmp_path):
    ramp = np.linspace(0, 40000, 64 * 64).reshape(64, 64).astype(np.uint16)
    Image.fromarray(ramp).save(tmp_path / "x.png")
    seen = np.asarray(predict.picture(tmp_path / "x.png", np.zeros((4, 4)), False))
    assert seen.min() == 0
    assert seen.max() == 255
    assert 100 < seen.mean() < 155


class _Val(torch.utils.data.Dataset):
    """Multiband patches, as those of BigEarthNet: no image file gives them."""
    def __init__(self, n=5):
        g = torch.Generator().manual_seed(0)
        self.x, self.y = torch.rand(n, 12, 32, 32, generator=g), (torch.rand(n, 3, generator=g) > 0.5).float()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def _monitor(folder, val, indices=(3, 1)):
    folder.mkdir()
    at = list(indices)
    np.savez(folder / "monitor_set.npz", indices=np.array(at), targets=val.y[at].numpy().astype(np.uint8),
             thumbs=thumbnails(val.x[at], 16), classes=np.array(["a", "b", "c"]), task=np.array("multilabel"))
    return folder


def test_monitored_samples_are_the_ones_of_the_training(tmp_path):
    val = _Val()
    samples = predict.MonitoredSamples(_monitor(tmp_path / "m", val), [1, 0], val, MultiLabelTask())
    assert len(samples) == 2
    assert torch.equal(samples[0], val.x[1])
    assert torch.equal(samples[1], val.x[3])
    with pytest.raises(ValueError, match="no tiene la muestra 2"):
        predict.MonitoredSamples(tmp_path / "m", [2], val, MultiLabelTask())


@pytest.mark.parametrize("change", ["label", "image", "shorter"])
def test_a_sample_of_another_split_is_refused(tmp_path, change):
    val = _Val()
    folder = _monitor(tmp_path / "m", val)
    if change == "label":
        val.y[3] = 1 - val.y[3]
    elif change == "image":
        val.x[3] = val.x[0]
    else:
        val.x = val.x[:3]
    with pytest.raises(ValueError, match="muestra 0: la validación de esta máquina no es"):
        predict.MonitoredSamples(folder, [0], val, MultiLabelTask())[0]


def test_a_sample_whose_file_is_missing_fails_clearly(tmp_path):
    class Broken(_Val):
        def __getitem__(self, i):
            raise FileNotFoundError(2, "No such file", "patch.tif")

    samples = predict.MonitoredSamples(_monitor(tmp_path / "m", _Val()), [1], Broken(), MultiLabelTask())
    with pytest.raises(ValueError, match="muestra 1: no se puede leer .*patch.tif"):
        samples[0]


def test_without_a_folder_of_the_data_the_error_names_the_profile(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"data": {"name": "medmnist_derma"}, "model": {"name": "resnet18"}}))
    with pytest.raises(SystemExit, match="falta data.root.*perfil"):
        predict.main(["--config", str(cfg), "--checkpoint", "a.pt", "--machine", "none", "--monitor-set", "m", "--sample", "0"])


@pytest.mark.parametrize("extra", [["--sample", "0"], ["--monitor-set", "m"], [], ["x.png", "--monitor-set", "m", "--sample", "0"]])
def test_samples_and_files_do_not_mix(extra, capsys):
    with pytest.raises(SystemExit):
        predict.parse_args(["--config", "c.yaml", "--checkpoint", "a.pt", *extra])
    assert "sample" in capsys.readouterr().err


def test_unreadable_image_fails_clearly(setup, tmp_path):
    _, cfg_path, ck1, _, _ = setup
    fake = tmp_path / "fake.png"
    fake.write_text("esto no es un PNG")
    with pytest.raises(SystemExit, match="fake.png"):
        _run(cfg_path, [ck1], [fake])


def test_empty_folder_and_non_image_fail_before_loading(setup, tmp_path):
    _, cfg_path, ck1, _, _ = setup
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="no contiene imágenes"):
        _run(cfg_path, [ck1], [empty])
    txt = tmp_path / "a.txt"
    txt.write_text("x")
    with pytest.raises(SystemExit, match="no es un fichero de imagen"):
        _run(cfg_path, [ck1], [txt])


def test_out_must_be_csv(setup, tmp_path):
    _, cfg_path, ck1, _, imgs = setup
    with pytest.raises(SystemExit, match=r"\.csv"):
        _run(cfg_path, [ck1], imgs, "--out", tmp_path / "x.npz")


def test_dataset_without_image_reader_is_rejected(tmp_path):
    cfg = {"data": {"name": "bigearthnet", "root": "r", "metadata": "m"},
           "model": {"name": "resnet18"}}
    cfg_path = tmp_path / "ben.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    img = _images(tmp_path / "i", n=1)[0]
    with pytest.raises(SystemExit, match="no se puede leer desde imágenes sueltas"):
        _run(cfg_path, [tmp_path / "unused.pt"], [img])


def test_medmnist_reader_gives_grayscale_or_rgb_arrays(tmp_path):
    from src.data import medmnist
    p = tmp_path / "g.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(p)
    assert medmnist.read_image(p, 1).shape == (8, 8)
    assert medmnist.read_image(p, 3).shape == (8, 8, 3)


# ── CLI ────────────────────────────────────────────────────────────────────────

def test_cli_predict_dry_run_builds_the_command():
    from typer.testing import CliRunner
    from src.cli import app
    from src.commands import build_predict_cmd
    r = CliRunner().invoke(app, ["predict", "a.png", "dir/", "--checkpoint", "x.pt",
                                 "--checkpoint", "y.pt", "--config", "c.yaml", "--out", "p.csv",
                                 "--batch-size", "4", "--device", "cpu", "--dry-run"])
    assert r.exit_code == 0
    assert "not executed" in r.output
    cmd = build_predict_cmd(["x.pt", "y.pt"], "c.yaml", ["a.png", "dir/"], out="p.csv",
                            batch_size=4, device="cpu")
    here = Path.cwd()                  # user paths are made absolute (scripts run from the repo)
    assert cmd[1] == "scripts/predict.py"
    assert cmd[-2:] == [str(here / "a.png"), str(here / "dir")]
    assert cmd[2:6] == ["--checkpoint", str(here / "x.pt"), "--checkpoint", str(here / "y.pt")]
    assert f"--out {here / 'p.csv'} --batch-size 4 --device cpu" in " ".join(cmd)
    assert build_predict_cmd("x.pt", "c.yaml", ["a.png"])[-1] == str(here / "a.png")



def test_cli_explain_is_predict_with_maps(monkeypatch):
    from typer.testing import CliRunner
    from src import cli
    seen = []
    monkeypatch.setattr(cli, "run_command", lambda cmd, dry_run: seen.append(cmd))
    out = CliRunner().invoke(cli.app, ["explain", "a.png", "--checkpoint", "ck.pt", "--out", "maps", "--grid", "5"])
    assert out.exit_code == 0, out.output
    cmd, = seen
    assert cmd[1] == "scripts/predict.py"
    assert cmd[cmd.index("--explain-grid") + 1] == "5"
    assert cmd[cmd.index("--explain") + 1] == str(Path("maps").resolve())
    assert cmd[-1].endswith("a.png")


def test_config_is_read_as_given_never_substituted(tmp_path):
    """The config is the user's file, wherever it is (a Kaggle results/<run>/config.yaml)."""
    from src.config_io import load_config
    far = tmp_path / "kaggle" / "results" / "run"
    far.mkdir(parents=True)
    (far / "config.yaml").write_text(yaml.safe_dump({"data": {"image_size": 1024}}))
    assert load_config(far / "config.yaml")["data"]["image_size"] == 1024
    with pytest.raises(SystemExit, match="no existe"):
        load_config(tmp_path / "missing.yaml")
    with pytest.raises(SystemExit, match=".yaml"):
        load_config(tmp_path / "notes.txt")
    (tmp_path / "list.yaml").write_text("- a\n- b\n")
    with pytest.raises(SystemExit, match="diccionario"):
        load_config(tmp_path / "list.yaml")


def test_checkpoint_that_does_not_fit_is_a_clear_error(setup, tmp_path):
    cfg, cfg_path, ck1, _, imgs = setup
    torch.save({"epoch": 1, "model_state_dict": {"bogus.weight": torch.zeros(1)}, "metrics": {},
                "model_name": "resnet18"}, tmp_path / "bad.pt")
    with pytest.raises(SystemExit, match="no encaja"):
        _run(cfg_path, [tmp_path / "bad.pt"], imgs)


def test_sixteen_bit_images_are_rescaled_not_clipped(tmp_path):
    from src.data.image_io import open_image
    arr = (np.linspace(0, 4000, 64 * 64).reshape(64, 64)).astype(np.uint16)
    Image.fromarray(arr).save(tmp_path / "xray.png")
    out = open_image(tmp_path / "xray.png", "L")
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255
    assert (out == 255).mean() < 0.01            # convert("L") alone would clip ~all to 255


def test_medmnist_reader_uses_the_training_size(tmp_path):
    from src.data.registry import get_dataset_spec
    Image.fromarray(np.zeros((512, 512, 3), np.uint8)).save(tmp_path / "derm.png")
    spec = get_dataset_spec("medmnist_derma")
    arr = spec.image_reader({"root": "x", "size": 28})(tmp_path / "derm.png")
    assert arr.shape == (28, 28, 3) and arr.dtype == np.uint8


def test_panda_dataset_and_reader_give_the_same_pixels(tmp_path):
    """PandaDataset.__getitem__ (no transform) and read_mosaic see identical arrays."""
    import pandas as pd
    from src.data.panda import PandaDataset, read_mosaic
    rng = np.random.default_rng(0)
    root = tmp_path / "panda"
    mosaics = root / "mosaics"
    mosaics.mkdir(parents=True)
    ids = ["a1", "b2"]
    for i in ids:
        Image.fromarray(rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)).save(mosaics / f"{i}.jpg")
    pd.DataFrame({"image_id": ids, "data_provider": ["radboud", "karolinska"],
                  "isup_grade": [1, 3], "gleason_score": ["3+3", "4+3"]}).to_csv(root / "train.csv", index=False)
    pd.DataFrame({"image_id": ids, "split": ["test", "test"]}).to_csv(root / "splits.csv", index=False)
    ds = PandaDataset(root, "test", transform=None, image_size=64, mosaics=mosaics)
    for k, i in enumerate(sorted(ids)):
        x, _ = ds[k]
        assert np.array_equal(x.permute(1, 2, 0).numpy(), read_mosaic(mosaics / f"{i}.jpg", 64))


def test_predict_applies_the_exif_orientation_and_the_readers_of_the_datasets_do_not(tmp_path):
    from src.data.image_io import open_image

    pixels = Image.new("RGB", (16, 16), "white")
    pixels.paste((0, 0, 0), (0, 0, 16, 8))                          # black on top
    exif = Image.Exif()
    exif[0x0112] = 3                                                # "rotate 180"
    path = tmp_path / "photo.jpg"
    pixels.save(path, exif=exif, quality=100)

    def reader(p):
        return open_image(p, "L")

    assert predict.read_upright(path, reader)[0].mean() > 200       # turned: white on top
    assert reader(path)[0].mean() < 50                              # what training reads

    tif = tmp_path / "photo.tif"                                   # Pillow turns TIFFs on load: only once
    pixels.save(tif, exif=exif)
    assert predict.read_upright(tif, reader)[0].mean() > 200
