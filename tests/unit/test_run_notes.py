"""The user's notes and tags of the runs, and what changed since the previous run."""
import json

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.run_notes import MAX_TAG, MAX_TAGS, NotesFile, NotesUnreadable, RunNote, clean_tags, make_note

FIRST, SECOND, THIRD = "01122026_100000", "02122026_100000", "03122026_100000"
HEADERS = {"X-Paravit-Action": "note"}


def _run(root, stamp, model="vit_tiny", source="training", **training):
    folder = root / "logs" / "local" / "single" / model
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{stamp}.log").write_text("Entrenamiento completado\n", encoding="utf-8")
    (folder / f"run_{stamp}.json").write_text(json.dumps({
        "type": "run_manifest", "v": 1, "run_id": stamp, "dataset": "bigearthnet", "model": model, "source": source,
        "config": {"training": {"lr": 0.001, **training}}, "env": {"torch": "2.9", "git_commit": stamp}}), encoding="utf-8")


@pytest.fixture
def client(tmp_path):
    _run(tmp_path, FIRST)
    _run(tmp_path, SECOND, lr=0.003, batch_size=64)
    _run(tmp_path, THIRD, model="vit_small")
    return TestClient(create_app(tmp_path, tmp_path / "no-dist"), base_url="http://127.0.0.1:8600")


def _post(client, run_id=FIRST, **body):
    return client.post(f"/api/runs/{run_id}/note", json=body, headers=HEADERS)


# ── the file ──────────────────────────────────────────────────────────────────

def test_tags_are_cleaned_and_said_once():
    assert clean_tags([" #Bueno ", "bueno", "", "para  el, tutor", "#"]) == ("Bueno", "para el tutor")


@pytest.mark.parametrize("text, tags", [("x" * 2001, []), ("", ["a" * (MAX_TAG + 1)]),
                                        ("", [str(k) for k in range(MAX_TAGS + 1)])])
def test_limits(text, tags):
    with pytest.raises(ValueError):
        make_note(text, tags)


def test_a_note_is_kept_replaced_and_removed_and_the_version_before_stays(tmp_path):
    notes = NotesFile(tmp_path)
    notes.put("a.log", RunNote("con más ñ", ("bueno",)))
    notes.put("b.log", RunNote("otra"))
    assert NotesFile(tmp_path).get("a.log") == RunNote("con más ñ", ("bueno",))
    assert "con más ñ" in notes.path.read_text(encoding="utf-8")         # readable without the web
    notes.put("a.log", RunNote())
    assert not notes.get("a.log")
    assert notes.get("b.log").text == "otra"
    assert "a.log" in json.loads((tmp_path / "run_notes.json.bak").read_text(encoding="utf-8"))["runs"]
    assert not list(tmp_path.glob("*.tmp")) + list(tmp_path.glob(".*.tmp"))


def test_a_change_made_outside_the_web_is_seen(tmp_path):
    notes = NotesFile(tmp_path)
    notes.put("a.log", RunNote("uno"))
    NotesFile(tmp_path).put("a.log", RunNote("dos, desde otro proceso"))
    assert notes.get("a.log").text == "dos, desde otro proceso"


@pytest.mark.parametrize("content", ["{", "[]", '{"version": 2, "runs": {}}', '{"version": 1, "runs": {"a": 3}}'])
def test_a_file_it_does_not_understand_is_never_overwritten(tmp_path, content):
    notes = NotesFile(tmp_path)
    notes.path.write_text(content, encoding="utf-8")
    assert notes.get("a.log") == RunNote()
    with pytest.raises(NotesUnreadable):
        notes.put("a.log", RunNote("nueva"))
    assert notes.path.read_text(encoding="utf-8") == content
    assert not (tmp_path / "run_notes.json.bak").exists()


# ── the API ───────────────────────────────────────────────────────────────────

def test_a_note_reaches_the_list_and_the_run(client, tmp_path):
    before = {p: p.read_bytes() for p in (tmp_path / "logs").rglob("*") if p.is_file()}
    assert _post(client, text=" probé otro lr ", tags=["#bueno"]).json() == {"text": "probé otro lr", "tags": ["bueno"]}
    row = next(r for r in client.get("/api/runs").json() if r["id"] == FIRST)
    assert (row["user_note"], row["tags"]) == ("probé otro lr", ["bueno"])
    assert client.get(f"/api/runs/{FIRST}").json()["run"]["user_note"] == "probé otro lr"
    assert {p: p.read_bytes() for p in before} == before                # the files of the run are not touched
    assert _post(client).json() == {"text": "", "tags": []}
    assert client.get(f"/api/runs/{FIRST}").json()["run"]["tags"] == []


def test_what_a_note_cannot_be(client, tmp_path):
    assert _post(client, "31122026_000000", text="x").status_code == 404
    assert _post(client, text="x" * 2001).status_code == 422
    assert _post(client, tags=["a" * (MAX_TAG + 1)]).status_code == 422
    assert client.post(f"/api/runs/{FIRST}/note", json={"text": "x"}).status_code == 403        # no action header
    (tmp_path / "logs" / "run_notes.json").write_text("{", encoding="utf-8")
    assert _post(client, text="x").status_code == 409
    assert client.get("/api/runs").status_code == 200


def test_read_only_does_not_write(tmp_path):
    _run(tmp_path, FIRST)
    client = TestClient(create_app(tmp_path, tmp_path / "no-dist", read_only=True), base_url="http://127.0.0.1:8600")
    assert _post(client, text="x").status_code == 403
    assert not (tmp_path / "logs" / "run_notes.json").exists()


def test_changes_against_the_previous_run_of_the_same_model(client):
    got = client.get(f"/api/runs/{SECOND}/changes").json()
    assert (got["base_id"], got["same_model"]) == (FIRST, True)
    assert {s["key"]: (s["values"], s["unset"]) for s in got["settings"]} == {
        "training.lr": (["0.001", "0.003"], [False, False]), "training.batch_size": ([None, "64"], [True, False])}
    assert got["environment"] == []                                     # the commit is left to Compare


def test_changes_of_a_new_model_and_of_the_first_run(client):
    got = client.get(f"/api/runs/{THIRD}/changes").json()
    assert (got["base_id"], got["same_model"]) == (SECOND, False)
    assert "model.name" in {s["key"] for s in got["settings"]}
    assert client.get(f"/api/runs/{FIRST}/changes").json()["base_id"] is None
