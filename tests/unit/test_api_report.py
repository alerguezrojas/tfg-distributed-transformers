"""Informe de un run desde la web (src/api/report_routes.py, src/jobs/reports.py).

La primera prueba genera un informe de verdad (``paravit report`` como proceso aparte, sobre un run
sintético); las demás sustituyen la orden por una que acaba como haga falta. ``logs/`` y ``jobs/``
son temporales.
"""
from __future__ import annotations

import sys
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import report_routes  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.jobs import preflight, reports, runner  # noqa: E402
from tests.fixtures.make_inspector_run import make_inspector_run  # noqa: E402

HOST = "http://127.0.0.1"
GOOD = {"X-Paravit-Action": "report", "Content-Type": "application/json"}
TS = "25102026_120000"


def _client(root, **kwargs):
    return TestClient(create_app(root, dist=root / "none", **kwargs), base_url=HOST)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    make_inspector_run(tmp_path)
    client = _client(tmp_path)
    return client, client.get("/api/runs").json()[0]["id"], tmp_path


@pytest.fixture
def fake(monkeypatch):
    """The command of the job replaced by a Python one-liner; ``fake.code`` is what it runs."""
    class Fake:
        code = "import sys, pathlib; pathlib.Path(sys.argv[1]).write_text('<p>ok</p>')"

    real = runner.start

    def start(argv, spec, gpus=(), jobs_dir=None):
        return real(lambda job: [sys.executable, "-c", Fake.code, str(job / reports.OUTPUT)], spec, gpus, jobs_dir)

    monkeypatch.setattr(runner, "start", start)
    return Fake


def post(client, run_id, headers=GOOD, body=None):
    return client.post(f"/api/runs/{run_id}/report", json=body or {}, headers=headers)


def wait(client, run_id, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        out = client.get(f"/api/runs/{run_id}/report").json()
        if out["state"] != "running":
            return out
        time.sleep(0.05)
    raise AssertionError("the report did not end")


def test_the_real_report_is_written_outside_logs_and_served_isolated(env):
    client, run_id, root = env
    before = client.get(f"/api/runs/{run_id}/report").json()
    assert before["state"] == "none" and before["reason"] == "" and before["inspected"] == "yes"
    logs = sorted(p for p in (root / "logs").rglob("*"))

    assert post(client, run_id).status_code == 200
    done = wait(client, run_id)
    assert done["state"] == "ready", done["error"]
    assert done["file"]["size"] > 0 and done["file"]["outdated"] is False
    assert sorted(p for p in (root / "logs").rglob("*")) == logs          # nothing written there
    assert preflight.gpu_jobs(root / "jobs") == []                        # not a GPU job

    opened = client.get(f"/api/runs/{run_id}/report/html")
    assert opened.status_code == 200 and "Run report" in opened.text
    csp = opened.headers["content-security-policy"]
    assert csp == report_routes.REPORT_CSP
    assert "sandbox allow-scripts" in csp and "allow-same-origin" not in csp and "connect-src 'none'" in csp
    assert opened.headers["content-disposition"] == f'inline; filename="report_{TS}.html"'
    assert opened.headers["x-content-type-options"] == "nosniff"
    saved = client.get(f"/api/runs/{run_id}/report/html?download=1")
    assert saved.headers["content-disposition"].startswith("attachment")
    # The rest of the web keeps its own policy.
    assert "sandbox" not in client.get(f"/api/runs/{run_id}/report").headers["content-security-policy"]


def test_a_run_without_monitor_data_says_so(tmp_path, monkeypatch):
    make_inspector_run(tmp_path, with_inspect=False)
    client = _client(tmp_path)
    run_id = client.get("/api/runs").json()[0]["id"]
    assert client.get(f"/api/runs/{run_id}/report").json()["inspected"] == "no"


def test_a_run_without_events_cannot_have_a_report(tmp_path):
    make_inspector_run(tmp_path, with_events=False, with_inspect=False)
    client = _client(tmp_path)
    run_id = client.get("/api/runs").json()[0]["id"]
    assert "no events file" in client.get(f"/api/runs/{run_id}/report").json()["reason"]
    assert post(client, run_id).status_code == 409
    assert not (tmp_path / "jobs" / "reports").exists()


def test_a_failure_gives_its_reason_and_there_is_no_file(env, fake):
    client, run_id, _ = env
    fake.code = "raise SystemExit('the events file has no usable events')"
    assert post(client, run_id).status_code == 200
    out = wait(client, run_id)
    assert out["state"] == "failed" and "no usable events" in out["error"]
    assert client.get(f"/api/runs/{run_id}/report/html").status_code == 404


def test_one_report_at_a_time_and_the_new_one_replaces_the_old(env, fake):
    client, run_id, root = env
    make_inspector_run(root, ts="26102026_120000")
    client = _client(root)
    other = next(r["id"] for r in client.get("/api/runs").json() if r["id"] != run_id)

    writes, fake.code = fake.code, "import time; time.sleep(30)"
    assert post(client, run_id).json()["state"] == "running"
    assert post(client, run_id).json()["state"] == "running"               # the same one, not a second
    assert len(runner.list_jobs(reports.folder(root / "jobs"))) == 1
    busy = post(client, other)
    assert busy.status_code == 409 and run_id in busy.json()["detail"]
    runner.stop(runner.list_jobs(reports.folder(root / "jobs"))[0]["id"], jobs_dir=reports.folder(root / "jobs"))
    assert wait(client, run_id)["state"] == "failed"

    fake.code = writes
    post(client, run_id)
    assert wait(client, run_id)["state"] == "ready"
    assert len(runner.list_jobs(reports.folder(root / "jobs"))) == 1      # the failed one is gone


def test_a_failed_attempt_leaves_the_good_report(env, fake):
    client, run_id, root = env
    writes = fake.code
    post(client, run_id)
    good = wait(client, run_id)["file"]
    fake.code = "import os; os._exit(3)"
    post(client, run_id)
    out = wait(client, run_id)
    assert (out["state"], out["file"], out["error"]) == ("failed", good, "exit code 3")
    assert client.get(f"/api/runs/{run_id}/report/html").text == "<p>ok</p>"
    fake.code = writes                                   # the failed one goes, and at most one good stays
    post(client, run_id)
    assert wait(client, run_id)["state"] == "ready"
    assert len(runner.list_jobs(reports.folder(root / "jobs"))) == 2


def test_a_report_of_a_run_that_went_on_is_out_of_date(env, fake):
    client, run_id, root = env
    post(client, run_id)
    assert wait(client, run_id)["file"]["outdated"] is False
    (events,) = (root / "logs").rglob("events_*.jsonl")
    with events.open("a") as f:
        f.write("{}\n")
    assert client.get(f"/api/runs/{run_id}/report").json()["file"]["outdated"] is True


def test_the_reason_of_a_boxed_traceback_is_its_last_line(tmp_path):
    box = "+--- Traceback (most recent call last) ---+\n| in report:10 |\n+----+\nBadZipFile: not a zip"
    job = runner.start([sys.executable, "-c", f"print({box!r}); raise SystemExit(1)"], {"run_id": "r"},
                       jobs_dir=reports.folder(tmp_path))
    end = time.monotonic() + 20
    while runner.list_jobs(reports.folder(tmp_path))[0]["status"] == runner.RUNNING and time.monotonic() < end:
        time.sleep(0.05)
    attempt, good = reports.latest("r", tmp_path)
    assert (attempt.id, attempt.error, good) == (job.id, "BadZipFile: not a zip", None)


def test_writing_is_guarded(env, fake):
    client, run_id, root = env
    assert post(client, run_id, headers={"Content-Type": "application/json"}).status_code == 403
    assert post(client, run_id, headers={**GOOD, "Origin": "http://evil.test"}).status_code == 403
    assert post(client, run_id, body={"output": "/tmp/x"}).status_code == 422       # no path from the client
    assert post(client, "nope").status_code == 404
    assert client.get("/api/runs/nope/report/html").status_code == 404
    assert post(_client(root, read_only=True), run_id).status_code == 403
    assert post(_client(root, token="secret"), run_id).status_code == 403
    assert not (root / "jobs" / "reports").exists()
