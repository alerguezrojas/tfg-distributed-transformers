"""API de la reproducción de un run (src/api/replay.py), con runs sintéticos del monitor."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("fastapi")
from tests.unit.test_api_cases import M, STAMP, make_client  # noqa: E402, F401

URL = f"/api/runs/{STAMP}/replay"


def _inspect(tmp_path):
    return next(tmp_path.glob(f"logs/**/inspect_{STAMP}"))


def test_replay_gives_every_sample_at_every_epoch(make_client, tmp_path):  # noqa: F811
    body = make_client().get(URL).json()
    assert body["epochs"] == [1, 2] and body["elapsed_s"] == [1.0, 2.0]
    s = body["samples"]
    assert s["available"] and s["epochs"] == [1, 2] and s["classes"] == ["a", "b", "c"]
    assert s["ordinal"] is True and s["panel"] == [0, 2, 4, 6]
    with np.load(_inspect(tmp_path) / "monitor_set.npz") as z:
        labels = z["targets"].argmax(axis=1)
    assert s["labels"] == labels.tolist()
    for k, epoch in enumerate((1, 2)):
        with np.load(_inspect(tmp_path) / f"epoch_{epoch:03d}.npz") as z:
            probs = z["probs"].astype(np.float32)
        assert s["preds"][k] == probs.argmax(axis=1).tolist()
        assert s["true_prob"][k] == pytest.approx(100 * probs[np.arange(M), labels], abs=0.5)


def test_replay_skips_epochs_it_cannot_read(make_client, tmp_path):  # noqa: F811
    client = make_client()
    (_inspect(tmp_path) / "epoch_001.npz").write_bytes(b"not a zip")
    np.savez(_inspect(tmp_path) / "epoch_003.npz", probs=np.zeros((M + 1, 3), np.float32))
    np.savez(_inspect(tmp_path) / "epoch_004.npz", loss=np.zeros(M))
    assert client.get(URL).json()["samples"]["epochs"] == [2]


def test_replay_skips_an_epoch_that_is_still_being_written(make_client, tmp_path):  # noqa: F811
    client = make_client()
    path = _inspect(tmp_path) / "epoch_001.npz"
    path.write_bytes(b"")                                  # just opened: NumPy raises EOFError
    assert client.get(URL).json()["samples"]["epochs"] == [2]
    np.savez_compressed(path, probs=np.random.default_rng(0).random((M, 3)).astype(np.float32))
    raw = bytearray(path.read_bytes())
    raw[60:90] = b"\xff" * 30                              # a damaged deflate stream: zlib.error
    path.write_bytes(bytes(raw))
    assert client.get(URL).json()["samples"]["epochs"] == [2]


def test_replay_without_monitor_still_gives_the_times(make_client, tmp_path):  # noqa: F811
    client = make_client()
    for f in _inspect(tmp_path).iterdir():
        f.unlink()
    body = client.get(URL).json()
    assert body["elapsed_s"] == [1.0, 2.0]
    assert body["samples"]["available"] is False and "inspection" in body["samples"]["reason"]


def test_replay_of_a_multilabel_run_says_why_it_has_no_samples(make_client):  # noqa: F811
    samples = make_client(task="multilabel").get(URL).json()["samples"]
    assert samples["available"] is False and "multilabel" in samples["reason"]
    assert samples["preds"] == []


def test_replay_with_too_many_classes(make_client, monkeypatch):  # noqa: F811
    monkeypatch.setattr("src.api.replay.MAX_CLASSES", 2)
    samples = make_client().get(URL).json()["samples"]
    assert samples["available"] is False and "2 classes" in samples["reason"]


def test_replay_elapsed_stops_at_an_epoch_without_time(monkeypatch):
    from types import SimpleNamespace

    import pandas as pd

    from src.api import replay

    state = SimpleNamespace(epoch_ends=[{"epoch": 1, "epoch_time_s": 3.0}, {"epoch": 3, "epoch_time_s": 2.0}])
    monkeypatch.setattr(replay, "_samples", lambda _: replay.case_schemas.ReplaySamples(available=False))
    view = replay.replay_view(SimpleNamespace(), state, pd.DataFrame(), [1, 2, 3])
    assert view.elapsed_s == [3.0, None, None]


def test_replay_unknown_run(make_client):  # noqa: F811
    assert make_client().get("/api/runs/nope/replay").status_code == 404
