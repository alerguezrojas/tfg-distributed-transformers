"""Índice en SQLite de los runs terminados (src/api/index_store.py): mismo resultado que los logs,
se rehace si cambian los ficheros o el código, y ningún fallo suyo se nota salvo en el tiempo."""
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from src.api import index_store, service
from src.api.index_store import IndexStore, code_files, code_fingerprint
from src.api.service import RunStore
from src.i18n import use_lang

REPO = Path(__file__).resolve().parents[2]
STAMP = "01102026_100000"
RUNNING = "02102026_100000"


def _make_run(root, stamp=STAMP, *, ended=True, epochs=3):
    folder = root / "logs" / "local" / "medmnist_breast" / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True, exist_ok=True)
    events = [{"v": 1, "type": "run_start", "time": 1e9, "epochs": epochs, "dataset": "medmnist_breast",
               "select_metric": "auc"}]
    # val loss up from the first epoch: the verdict carries phrases, which depend on the language
    events += [{"v": 1, "type": "epoch_end", "time": 1e9 + e, "epoch": e, "train_loss": 1.0 / e,
                "val_loss": 0.5 + e / 2, "epoch_time_s": 10.0 + e, "val": {"auc": 0.7 + e / 100}}
               for e in range(1, epochs + 1)]
    if ended:
        events.append({"v": 1, "type": "run_end", "time": 1e9 + 60, "status": "completed", "total_time_s": 60.0})
    (folder / f"train_{stamp}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    (folder / f"events_{stamp}.jsonl").write_text("\n".join(map(json.dumps, events)) + "\n", encoding="utf-8")
    return folder


@pytest.fixture
def root(tmp_path):
    project = tmp_path / "project"
    _make_run(project)
    return project


@pytest.fixture
def db(tmp_path):
    return tmp_path / "cache" / "runs_index.sqlite3"


def _store(root, db, **kw):
    return RunStore(root, registry_ttl_s=0, index=IndexStore(root, db, **kw))


def _results(store):
    out = {}
    for lang in ("en", "es"):
        with use_lang(lang):
            out[lang] = [(r.run_id, store.summary(r)) for r in store.runs()]
    out["measures"] = store.measures()
    return out


@pytest.fixture
def reads(monkeypatch):
    """Events files read from now on."""
    seen = []
    real = service.fold_events
    monkeypatch.setattr(service, "fold_events", lambda path, *a: seen.append(Path(path).name) or real(path, *a))
    return seen


def test_the_index_says_the_same_as_the_logs_in_each_language(root, db, reads):
    from_logs = _results(RunStore(root))
    _store(root, db).warm().join(timeout=30)
    reads.clear()
    assert _results(_store(root, db)) == from_logs
    assert reads == []
    assert from_logs["en"][0][1].verdict.headline != from_logs["es"][0][1].verdict.headline
    assert len(from_logs["measures"]) == 1


@pytest.mark.parametrize("asked", ["en", "es"])
def test_one_request_stores_every_language_with_its_own_words(root, db, reads, asked):
    with use_lang(asked):
        store = _store(root, db)
        store.summary(store.runs()[0])
    assert len(reads) == 1
    store, from_logs = _store(root, db), _results(RunStore(root))
    reads.clear()
    for lang in ("en", "es"):
        with use_lang(lang):
            assert [(r.run_id, store.summary(r)) for r in store.runs()] == from_logs[lang]
    assert reads == []


def test_a_changed_file_is_read_again(root, db, reads):
    _results(_store(root, db))
    folder = _make_run(root, epochs=5)
    reads.clear()
    store = _store(root, db)
    assert store.summary(store.runs()[0]).epochs_done == 5
    assert reads == [f"events_{STAMP}.jsonl"]
    (folder / f"run_{STAMP}.json").write_text("{}", encoding="utf-8")      # the manifest counts too
    reads.clear()
    _results(_store(root, db))
    assert reads


def test_a_run_that_has_not_ended_is_not_stored(root, db):
    folder = _make_run(root, RUNNING, ended=False)
    old = 1.6e9                                                    # silent for years: "no updates for..."
    for p in folder.glob(f"*{RUNNING}*"):
        os.utime(p, (old, old))
    _results(_store(root, db))
    with sqlite3.connect(db) as con:
        assert {r[0].rsplit("_", 2)[-2] for r in con.execute("SELECT run FROM entries")} == {STAMP[:8]}


def test_a_measure_keeps_the_id_the_run_has_now(root, db):
    """A second run with the same timestamp gives both of them a tag."""
    _results(_store(root, db))
    twin = root / "logs" / "local" / "medmnist_breast" / "ddp" / "vit_tiny_patch16_224"
    twin.mkdir(parents=True)
    for p in list((root / "logs").rglob(f"*{STAMP}*")):
        (twin / p.name).write_bytes(p.read_bytes())
    store = _store(root, db)
    ids = {r.run_id for r in store.runs()}
    assert len(ids) == 2 and STAMP not in ids
    assert {m.run_id for m in store.measures()} == ids


def test_a_log_that_changed_after_listing_the_runs_is_not_stored_with_its_old_metadata(tmp_path, db):
    root = tmp_path / "project"
    folder = root / "logs" / "local" / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True)
    log = folder / f"train_{STAMP}.log"

    def write(text):
        log.write_text(text, encoding="utf-8")
        os.utime(log, (1.6e9 + len(text), 1.6e9 + len(text)))       # an old date, as rsync keeps it

    start = "Iniciando entrenamiento — 30 epochs\n"
    write(start)
    store = _store(root, db)
    run = store.runs()[0]
    write(start + "[Early stopping] sin mejora\nEntrenamiento completado\n")
    store.summary(run)
    store.measure(run)
    assert _results(_store(root, db)) == _results(RunStore(root))


def test_the_size_limit_counts(root, db, monkeypatch):
    _results(_store(root, db))
    monkeypatch.setenv("PARAVIT_WEB_MAX_BYTES", "100")
    assert _results(_store(root, db)) == _results(RunStore(root))


def test_other_code_starts_again(root, db, reads):
    _results(_store(root, db, code="one"))
    reads.clear()
    _results(_store(root, db, code="two"))
    assert reads
    reads.clear()
    _results(_store(root, db, code="two"))
    assert reads == []
    _make_run(root, RUNNING)
    IndexStore(root, db, code="three").keep_only([])
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT count(*) FROM entries").fetchone()[0] == 0


def test_runs_that_are_gone_are_forgotten_but_not_those_of_other_projects(root, db, tmp_path):
    other = tmp_path / "other"
    _make_run(other)
    _store(other, db).warm().join(timeout=30)
    _store(root, db).warm().join(timeout=30)
    for p in (root / "logs").rglob(f"*{STAMP}*"):
        p.unlink()
    _make_run(root, RUNNING)
    _store(root, db).warm().join(timeout=30)
    with sqlite3.connect(db) as con:
        rows = set(con.execute("SELECT root, substr(run, -19, 15) FROM entries"))
    assert rows == {(str(other), STAMP), (str(root), RUNNING)}


@pytest.mark.parametrize("damage", [b"not a database" * 500, b""])
def test_a_damaged_file_is_made_again(root, db, reads, damage):
    db.parent.mkdir(parents=True)
    db.write_bytes(damage)
    assert _results(_store(root, db)) == _results(RunStore(root))
    reads.clear()
    _results(_store(root, db))
    assert reads == []


def test_an_entry_that_cannot_be_understood_is_worked_out_again(root, db):
    _results(_store(root, db))
    for bad in ("{", "[]", '{"verdict": {}}', '{"other": 1}', "null", b"\xff\xfe"):
        with sqlite3.connect(db) as con:
            con.execute("UPDATE entries SET value = CAST(? AS TEXT) WHERE kind LIKE 'summary%'", (bad,))
        con.close()
        assert _results(_store(root, db)) == _results(RunStore(root))


def test_an_index_that_cannot_be_opened_changes_nothing(root, tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("x")
    assert _results(_store(root, blocked / "index.sqlite3")) == _results(RunStore(root))
    assert blocked.read_text() == "x"


def test_a_damaged_index_that_cannot_be_deleted_is_ignored(root, db, monkeypatch):
    db.parent.mkdir(parents=True)
    db.write_bytes(b"not a database" * 500)

    def refuse(self, missing_ok=False):
        raise PermissionError(self)
    monkeypatch.setattr(Path, "unlink", refuse)
    assert _results(_store(root, db)) == _results(RunStore(root))


def test_a_locked_index_is_ignored_and_kept(root, db, monkeypatch):
    monkeypatch.setattr(index_store, "_BUSY_S", 0.05)
    _results(_store(root, db))
    _make_run(root, RUNNING)
    con = sqlite3.connect(db)
    con.execute("BEGIN IMMEDIATE")
    try:
        assert _results(_store(root, db)) == _results(RunStore(root))
    finally:
        con.rollback()
        con.close()
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT count(*) FROM entries").fetchone()[0] == 3


def test_many_recent_runs_are_not_read_on_every_look_at_what_is_running(tmp_path, reads):
    from src.api import live_board

    for i in range(service._MAX_STATES + 4):
        _make_run(tmp_path, f"01102026_1000{i:02d}")
    store = RunStore(tmp_path, registry_ttl_s=0)
    first = live_board.board(store, tmp_path / "jobs", tmp_path / "logs", now=1e9 + 60)
    assert len(first.ended) == live_board.MAX_ENDED and reads
    reads.clear()
    assert live_board.board(store, tmp_path / "jobs", tmp_path / "logs", now=1e9 + 60) == first
    assert reads == []


def test_only_the_running_web_uses_the_cache_folder(tmp_path):
    from src.api.app import create_app

    assert create_app(tmp_path, dist=tmp_path / "x").state.store._index is None


def test_the_fingerprint_covers_every_module_the_results_come_from():
    code = ("import sys, src.api.service\n"
            "print(*(m.__file__ for n, m in sorted(sys.modules.items()) if n.startswith('src.') and m.__file__))")
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    # Shapes of the answers and empty packages: they do not take part in the calculation.
    outside = {REPO / "src/api" / f"{name}_schemas.py" for name in ("run", "launch")}
    used = {Path(p) for p in done.stdout.split() if Path(p).name != "__init__.py"} - outside
    assert used <= set(code_files())
    assert len(code_fingerprint()) == 64
