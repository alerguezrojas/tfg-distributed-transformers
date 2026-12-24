"""Importar runs desde la web (src/api/import_routes.py): la guardia, los límites y lo que responde."""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import import_routes  # noqa: E402
from src.api.app import create_app  # noqa: E402
from tests.unit.test_run_import import RUN, STAMP, _under, _zip  # noqa: E402

GOOD = {"X-Paravit-Action": "import", "Content-Type": "application/zip"}


def _client(root, **kwargs):
    return TestClient(create_app(root, dist=root / "none", **kwargs), base_url="http://127.0.0.1")


def _post(client, data, headers=GOOD):
    return client.post("/api/runs/import", content=data, headers=headers)


def test_the_run_is_listed_after_importing_it(tmp_path):
    client = _client(tmp_path)
    assert client.get("/api/runs").json() == []
    data = _zip(_under("logs/kaggle/panda/ddp/vit/")).getvalue()
    out = _post(client, data).json()
    assert (out["runs"], out["files"], out["n_different"], out["n_unplaced"]) == (1, len(RUN), 0, 0)
    (row,) = client.get("/api/runs").json()
    assert (row["id"], row["env"], row["dataset"]) == (STAMP, "kaggle", "panda")
    again = _post(client, data).json()
    assert (again["runs"], again["runs_present"], again["repeated"]) == (0, 1, len(RUN))
    assert list((tmp_path / "jobs").iterdir()) == []            # the upload leaves nothing


def test_a_body_that_is_not_a_zip_says_so(tmp_path):
    r = _post(_client(tmp_path), b"hello")
    assert r.status_code == 422 and "zip" in r.json()["detail"]


def test_it_has_its_own_size_limit(tmp_path, monkeypatch):
    big = _zip({"relleno.bin": b"x" * 200_000}).getvalue()              # over the limit of the other routes
    assert _post(_client(tmp_path), big).status_code == 200
    monkeypatch.setattr(import_routes, "MAX_ZIP_BYTES", 100_000)
    assert _post(_client(tmp_path), big).status_code == 413
    assert _post(_client(tmp_path), (big[i:i + 50_000] for i in range(0, len(big), 50_000))).status_code == 413


def test_writing_is_guarded(tmp_path):
    client, data = _client(tmp_path), _zip(_under("logs/kaggle/ddp/vit/")).getvalue()
    assert _post(client, data, {"Content-Type": "application/zip"}).status_code == 403
    assert _post(client, data, {**GOOD, "Content-Type": "application/json"}).status_code == 415
    assert _post(client, data, {**GOOD, "Origin": "http://evil.test"}).status_code == 403
    assert _post(_client(tmp_path, read_only=True), data).status_code == 403
    assert _post(_client(tmp_path, token="secret"), data).status_code == 403
    assert not (tmp_path / "logs").exists()


def test_one_at_a_time(tmp_path):
    with import_routes._LOCK:
        assert _post(_client(tmp_path), b"").status_code == 409
