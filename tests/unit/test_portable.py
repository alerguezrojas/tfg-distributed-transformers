"""La web en otro equipo (src/portable): qué se comparte, a quién se le da y dónde se deja (docs/portatil.md)."""
from __future__ import annotations

import http.client
import io
import json
import re
import subprocess
import threading
import zipfile
from pathlib import Path

import pytest

from src.portable import PHOTOS, PROFILE, bundle, frontend, receive as r, share as s

ROOT = Path(__file__).resolve().parents[2]
RUN = "logs/local/panda/single/vit"
CODE = "ABCD2345"


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@example.com", *args], cwd=cwd,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def _write(root: Path, name: str, text: str = "x") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def clones(tmp_path):
    """Two clones of the same repository; the first has a run and a map that are not in it."""
    origin, home, away = tmp_path / "origin", tmp_path / "home", tmp_path / "away"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _write(origin, "pyproject.toml", '[project]\nversion = "1.2.3"\n')
    _write(origin, ".gitignore", "jobs/\nfrontend/dist/\n/data/shared/\nlogs/**/inspect_*/\nconfigs/machines/*.local.yaml\n")
    _write(origin, f"{RUN}/train_01012026_000000.log", "in git")
    _write(origin, "configs/machines/pc.yaml", "env: local\n")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "1")
    for clone in (home, away):
        _git(tmp_path, "clone", "-q", str(origin), str(clone))
    _write(home, f"{RUN}/train_02012026_000000.log", "new run")
    _write(home, f"{RUN}/inspect_02012026_000000/epoch_1.npz", "arrays" * 1000)
    _write(home, "logs/run_notes.json.bak")
    _write(home, "jobs/maps/saved/panda.npz", "map")
    _write(home, "jobs/20260101/state.json")
    return home, away


@pytest.fixture
def served(clones):
    home, away = clones
    files = bundle.collect(home, photos=False)
    photo = _write(home, "elsewhere/labels.csv", "a,b")
    files |= {f"{PHOTOS}/panda/labels.csv": photo, f"{PHOTOS}/ben/metadata.parquet": photo}
    server = s.Server(files, s.listing(files), CODE, host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, home, away
    server.shutdown()
    server.server_close()


def _from(server: s.Server, code: str = CODE) -> r.Network:
    return r.Network(f"127.0.0.1:{server.server_port}", code)


def test_it_takes_what_git_does_not_have(clones):
    home, _ = clones
    assert list(bundle.collect(home, photos=False)) == [
        "jobs/maps/saved/panda.npz", f"{RUN}/inspect_02012026_000000/epoch_1.npz", f"{RUN}/train_02012026_000000.log"]
    _write(home, "frontend/dist/index.html")
    _write(home, "frontend/dist/version.txt", "1.2.2")
    assert not any(n.startswith("frontend") for n in bundle.collect(home, photos=False))      # of another version
    _write(home, "frontend/dist/version.txt", "1.2.3")
    assert "frontend/dist/index.html" in bundle.collect(home, photos=False)


def test_the_other_clone_ends_with_the_same(served):
    server, home, away = served
    told = []
    result = r.receive(_from(server), away, lambda n, size: told.append((n, size)))
    assert (result.new, result.same, result.kept, result.refused) == (5, 0, [], [])
    assert told == [(5, sum(p.stat().st_size for p in server.paths))]
    name = f"{RUN}/inspect_02012026_000000/epoch_1.npz"
    assert (away / name).read_bytes() == (home / name).read_bytes()
    assert int((away / name).stat().st_mtime) == int((home / name).stat().st_mtime)
    from src.machine import load_profile
    roots = load_profile(PROFILE, away / "configs" / "machines").data_roots
    assert roots["panda"] == str(away / PHOTOS / "panda")
    assert roots["bigearthnet"]["metadata_dir"] == str(away / PHOTOS / "ben")
    again = r.receive(_from(server), away)
    assert (again.new, again.same) == (0, 5)
    assert _git(away, "status", "--short") == ""


def test_a_run_committed_later_does_not_stop_git_pull(served):
    server, home, away = served
    r.receive(_from(server), away)
    _git(home, "add", "logs/local")
    _git(home, "commit", "-qm", "2")
    _git(home, "push", "-q", "origin", "main:next")
    _git(away, "pull", "-q", "origin", "next")
    assert (away / f"{RUN}/train_02012026_000000.log").read_text() == "new run"
    assert f"{RUN}/train_02012026_000000.log" in _git(away, "ls-files")


def test_a_run_with_another_content_stays_as_it_is(served):
    server, _, away = served
    mine = _write(away, f"{RUN}/train_02012026_000000.log", "mine")
    _write(away, "jobs/maps/saved/panda.npz", "old map")
    result = r.receive(_from(server), away)
    assert result.kept == [f"{RUN}/train_02012026_000000.log"] and mine.read_text() == "mine"
    assert (away / "jobs/maps/saved/panda.npz").read_text() == "map"


def test_a_file_cut_on_the_way_is_not_left(served):
    server, _, away = served
    entries = json.loads(server.list)
    entries[0]["size"] += 1
    server.list = json.dumps(entries).encode()
    source = _from(server)
    with pytest.raises(r.CannotReceive, match="did not arrive whole"):
        r.receive(source, away)
    assert not (away / entries[0]["name"]).exists()
    assert not list(away.rglob("*.part"))


def test_what_changes_there_meanwhile_does_not_stop_the_rest(served):
    server, home, away = served
    names = [e["name"] for e in json.loads(server.list)]
    _write(home, names[names.index(f"{RUN}/train_02012026_000000.log")], "new run, one more epoch")
    (home / "jobs/maps/saved/panda.npz").unlink()
    entries = json.loads(server.list)
    entries[names.index(f"{PHOTOS}/ben/metadata.parquet")]["sha256"] = "0" * 64
    server.list = json.dumps(entries).encode()
    result = r.receive(_from(server), away)
    assert sorted(result.changed) == sorted([f"{PHOTOS}/ben/metadata.parquet", f"{RUN}/train_02012026_000000.log", "jobs/maps/saved/panda.npz"])
    assert result.new == 2 and not any((away / n).exists() for n in result.changed)
    assert not list(away.rglob("*.part"))


def test_git_pull_does_not_replace_what_is_of_this_machine(served, tmp_path):
    """What git ignores it replaces without a word: neither the notes nor a run kept as it was may be ignored."""
    _, home, away = served
    _write(home, "logs/run_notes.json", "notes of home")
    _write(home, "logs/comparisons.json", "of home")
    _write(away, "logs/run_notes.json", "notes of away")
    mine = f"{RUN}/train_02012026_000000.log"
    _write(away, mine, "mine")
    files = bundle.collect(home, photos=False)
    s.write_zip(files, s.listing(files), tmp_path / "x.zip")
    assert sorted(r.receive(r.Zip(tmp_path / "x.zip"), away).kept) == [mine, "logs/run_notes.json"]
    assert (away / "logs/comparisons.json").read_text() == "of home"
    exclude = (away / ".git/info/exclude").read_text()
    assert ".json" not in exclude and mine not in exclude


@pytest.mark.parametrize(("theirs", "here", "taken"), [("1.2.3", None, True), ("1.2.2", None, False), ("1.2.3", "1.2.3", False)])
def test_the_built_web_only_comes_if_it_is_of_this_version(clones, tmp_path, theirs, here, taken):
    home, away = clones
    _write(home, "pyproject.toml", f'[project]\nversion = "{theirs}"\n')
    for root, version, text in ((home, theirs, "theirs"), (away, here, "mine")):
        if version:
            _write(root, "frontend/dist/version.txt", version)
            _write(root, "frontend/dist/index.html", text)
    files = bundle.collect(home, photos=False)
    s.write_zip(files, s.listing(files), tmp_path / "x.zip")
    r.receive(r.Zip(tmp_path / "x.zip"), away)
    page = away / "frontend/dist/index.html"
    assert (page.is_file() and page.read_text() == "theirs") is taken


@pytest.mark.parametrize("name", [
    "../out.log", "logs/../../out.log", "/etc/passwd", "logs", "logs/", "logs//a.log", "logs/./a", "src/cli.py",
    "configs/machines/pc.yaml", ".git/hooks/post-merge", "logs\\..\\a", "C:/a", "logs/a\0b", "logsx/a", ""])
def test_a_name_from_outside_does_not_choose_the_place(tmp_path, name):
    assert bundle.place(tmp_path, name) is None


def test_a_link_does_not_take_it_out(tmp_path):
    (tmp_path / "clone").mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "clone" / "logs").symlink_to(tmp_path / "out")
    assert bundle.place(tmp_path / "clone", "logs/a.log") is None
    assert bundle.place(tmp_path / "clone", "frontend/dist/a.js") == tmp_path / "clone" / "frontend/dist/a.js"


def test_a_list_with_other_names_is_refused(served):
    server, _, away = served
    entries = json.loads(server.list)
    entries[0]["name"] = "src/planted.py"
    server.list = json.dumps(entries).encode()
    result = r.receive(_from(server), away)
    assert result.refused == ["src/planted.py"] and not (away / "src").exists()


def _ask(server: s.Server, path: str, code: str | None = CODE) -> int:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request("GET", path, headers={} if code is None else {"Authorization": f"Bearer {code}"})
    status = connection.getresponse().status
    connection.close()
    return status


def test_only_what_is_in_the_list_and_with_the_code(served):
    server, _, away = served
    assert _ask(server, "/list.json") == 200 and _ask(server, "/0") == 200
    for path in ("/99", "/-1", "/..", "/etc/passwd", "/logs", "/", "/%30"):
        assert _ask(server, path) == 404
    assert _ask(server, "/0", None) == 403
    wrong = _from(server, "WRONG")
    with pytest.raises(r.CannotReceive, match="code"):
        r.receive(wrong, away)
    for _ in range(s.MAX_WRONG):
        _ask(server, "/0", "WRONG")
    assert _ask(server, "/0") == 403                     # closed also for the right one


def test_the_code_is_typed_by_hand():
    code = s.new_code()
    assert re.fullmatch("[2-9A-HJ-NP-Z]{8}", code) and code != s.new_code()


def test_nobody_there_says_what_to_look_at():
    nobody = r.Network("127.0.0.1:9", CODE)
    with pytest.raises(r.CannotReceive, match="paravit share"):
        nobody.entries()
    with pytest.raises(r.CannotReceive, match="not an address"):
        r.Network("host:port", CODE)


def test_the_same_in_a_zip(clones, tmp_path):
    home, away = clones
    files = bundle.collect(home, photos=False)
    target = tmp_path / "share.zip"
    assert s.write_zip(files, s.listing(files), target) == target.stat().st_size
    assert r.receive(r.Zip(target), away).new == 3
    assert (away / f"{RUN}/train_02012026_000000.log").read_text() == "new run"
    other = r.Zip(_write(tmp_path, "other.zip"))
    with pytest.raises(r.CannotReceive, match="not a file of"):
        other.entries()


def test_without_space_nothing_is_written(served, monkeypatch):
    server, _, away = served
    monkeypatch.setattr(r.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    source = _from(server)
    with pytest.raises(r.CannotReceive, match="not enough space"):
        r.receive(source, away)
    assert not (away / "jobs").exists()


# ── The built frontend ──────────────────────────────────────────────────────────────────────

def _release(files: dict[str, str]):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    asked = []

    def opener(url, timeout):
        asked.append(url)
        return io.BytesIO(data.getvalue())
    return opener, asked


def test_the_frontend_of_the_version_replaces_the_old_one(clones):
    home, _ = clones
    _write(home, "frontend/dist/old.js")
    assert frontend.built_version(home) is None
    opener, asked = _release({"index.html": "<html>", "version.txt": "1.2.3", "../../out.txt": "x"})
    frontend.bring(home, opener)
    assert asked == [frontend.url_of("1.2.3")] and frontend.is_current(home)
    assert not (home / "frontend/dist/old.js").exists() and not (home / "out.txt").exists() and not (home.parent / "out.txt").exists()
    assert [p.name for p in (home / "frontend").iterdir()] == ["dist"]


def test_a_bad_download_leaves_the_one_there(clones):
    home, _ = clones
    _write(home, "frontend/dist/index.html", "old")
    for opener in (_release({"readme": "x"})[0], lambda url, timeout: io.BytesIO(b"not a zip")):
        with pytest.raises(frontend.NotAvailable):
            frontend.bring(home, opener)
    with pytest.raises(frontend.NotAvailable, match="downloaded"):
        frontend.bring(home, lambda url, timeout: (_ for _ in ()).throw(OSError("no network")))
    assert (home / "frontend/dist/index.html").read_text() == "old"


def test_the_build_writes_its_version():
    config = (ROOT / "frontend" / "vite.config.ts").read_text(encoding="utf-8")
    assert 'fileName: "version.txt"' in config
    assert "./paravit web --check" in (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "paravit-frontend-" in release and "paravit-frontend-" in frontend.url_of("1.0.0")


# ── The web without PyTorch ─────────────────────────────────────────────────────────────────

def test_the_known_profiles_are_up_to_date():
    """If it fails: ``python scripts/build_web_profiles.py`` (it measures only what is missing)."""
    pytest.importorskip("torch")
    from src.api import profile_worker, profiles
    known = json.loads(profiles.KNOWN_PATH.read_text(encoding="utf-8"))
    assert known[profiles.KNOWN_CATALOG] == profile_worker._catalog()
    measured = json.loads(json.dumps(profile_worker._model("efficientnet_b3", 3, 6, 224)))
    assert known[profiles.model_key("efficientnet_b3", 3, 6, 224)] == measured


def test_without_torch_it_answers_with_the_known_ones(tmp_path, monkeypatch):
    from src.api import profiles
    monkeypatch.setattr(profiles, "has_torch", lambda: False)
    asked = []
    store = profiles.ProfileStore(tmp_path / "p.json", run=lambda args: asked.append(args), known=profiles.KNOWN_PATH)
    assert "panda" in store.catalog()
    assert store.model("vit_tiny_patch16_224", 3, 9, 224).params_m > 5
    assert store.dataset("panda") == (3, 6)
    assert asked == []


def test_without_torch_nothing_is_kept_as_impossible(tmp_path, monkeypatch):
    from src.api import profiles
    monkeypatch.setattr(profiles, "has_torch", lambda: False)
    store = profiles.ProfileStore(tmp_path / "p.json", known=tmp_path / "none.json")
    assert store.model("resnet50d", 3, 6, 224) is None
    assert not (tmp_path / "p.json").exists()                 # with torch, later, it is measured


@pytest.fixture
def no_torch(monkeypatch):
    from src.api import classify, dataset_map, explore_routes, launch_routes
    from src.jobs import preflight
    for module in (classify, dataset_map, explore_routes, launch_routes, preflight):
        monkeypatch.setattr(module, "has_torch", lambda: False)


def test_without_torch_the_routes_that_need_it_say_so(tmp_path, no_torch):
    from fastapi.testclient import TestClient
    from src.api.app import create_app
    client = TestClient(create_app(tmp_path, dist=tmp_path / "none"), base_url="http://127.0.0.1")
    a_dataset = {"kind": "dataset", "name": "medmnist_breast"}
    for path, action, body in (("/api/launch", "launch", {}), ("/api/benchmarks", "benchmark", {}),
                               ("/api/datasets/panda/map", "map", {}), ("/api/downloads", "download", a_dataset)):
        answer = client.post(path, json=body, headers={"X-Paravit-Action": action})
        assert answer.status_code == 409 and "PyTorch" in answer.json()["detail"], path


def test_without_torch_launch_says_it_among_its_checks(tmp_path, no_torch):
    from src.jobs.preflight import NO_TORCH, TORCH, preflight
    from src.jobs.spec import JobSpec
    check = {c.name: c for c in preflight(JobSpec(config="configs/train.yaml"), [], tmp_path)}[TORCH]
    assert not check.ok and check.detail == NO_TORCH


def test_the_web_does_not_import_what_its_small_environment_lacks():
    """Only ``web`` in ``pyproject.toml`` is installed on another machine."""
    code = "import sys; import src.api.app, src.cli, src.portable.bundle, src.portable.receive; " \
           "print([m for m in ('torch', 'timm', 'torchvision', 'rasterio', 'sklearn', 'matplotlib') if m in sys.modules])"
    import sys
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_the_benchmarks_go_by_the_date_of_their_name(tmp_path):
    import os
    from src.runs.run_registry import discover_benchmark_csvs
    for i, stamp in enumerate(("19122026_103358", "27052026_160313", "02012027_090000")):
        os.utime(_write(tmp_path, f"logs/local/benchmark_{stamp}.csv"), (1000 - i, 1000 - i))
    assert [p.stem[10:] for p in discover_benchmark_csvs(tmp_path)] == ["02012027_090000", "19122026_103358", "27052026_160313"]


def _check(root, monkeypatch, lines):
    from fastapi.testclient import TestClient
    from src.api.app import create_app
    from src.portable import check
    client = TestClient(create_app(root, dist=root / "frontend" / "dist"), base_url="http://127.0.0.1", raise_server_exceptions=False)
    asked = []

    def get(port, path):
        asked.append(path)
        answer = client.get(path)
        return answer.status_code, answer.content
    monkeypatch.setattr(check, "_get", get)
    return check.check(0, say=lines.append), asked


def test_the_check_asks_for_every_page_and_says_what_fails(tmp_path, monkeypatch):
    from src.api import datasets
    from tests.unit.test_run_import import RUN as FILES, STAMP
    _write(tmp_path, "frontend/dist/index.html", "<html>")
    for name, data in FILES.items():
        path = _write(tmp_path, f"logs/kaggle/panda/ddp/vit/{name}")
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
    lines = []
    result, asked = _check(tmp_path, monkeypatch, lines)
    assert (result.runs, result.failed, lines) == (1, [], [])
    assert result.asked == len(asked) and {"/", "/api/datasets/panda", f"/api/runs/{STAMP}", f"/api/runs/{STAMP}/errors"} <= set(asked)
    assert not any("stream" in p or "/hub/" in p for p in asked)
    monkeypatch.setattr(datasets.DatasetCatalog, "info", lambda *a: 1 / 0)
    result, _ = _check(tmp_path, monkeypatch, lines)
    assert "/api/datasets/panda: 500" in result.failed and any("FAILS /api/datasets/panda (500)" in x for x in lines)


# ── The browser ─────────────────────────────────────────────────────────────────────────────

def test_in_wsl_it_opens_the_browser_of_windows(monkeypatch):
    from src.api import app
    assert app.in_wsl("5.15.167.4-microsoft-standard-WSL2") and not app.in_wsl("6.8.0-generic")
    ran, opened = [], []
    monkeypatch.setattr(app.subprocess, "run", lambda cmd, **kw: ran.append(cmd))
    monkeypatch.setattr(app.webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr(app, "in_wsl", lambda: True)
    assert app.url_of(8600) == "http://localhost:8600"
    assert app.open_browser("http://localhost:8600/?token=x")
    assert ran == [["rundll32.exe", "url.dll,FileProtocolHandler", "http://localhost:8600/?token=x"]]
    monkeypatch.setattr(app, "in_wsl", lambda: False)
    assert app.url_of(8600) == "http://127.0.0.1:8600"
    assert app.open_browser("http://127.0.0.1:8600/") and opened == ["http://127.0.0.1:8600/"] and len(ran) == 1
