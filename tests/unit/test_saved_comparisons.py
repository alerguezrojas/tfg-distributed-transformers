"""The comparisons the user saves with a name: the file and its routes."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.saved_comparisons import (
    MAX_ITEMS, MAX_NAME, MAX_SEARCH, ComparisonChanged, ComparisonsFile, ComparisonsUnreadable, TooManyComparisons,
    clean_name, clean_search,
)

SEARCH = "?dataset=panda&runs=29112026_100000,29112026_110000-a1&ref=29112026_100000&agg=0&base=29112026_100000"
HEADERS = {"X-Paravit-Action": "comparison"}


def _client(root, **kwargs):
    return TestClient(create_app(root, root / "no-dist", **kwargs), base_url="http://127.0.0.1:8600")


def test_the_query_string_is_the_one_of_compare():
    assert clean_search(SEARCH) == SEARCH
    assert clean_search(SEARCH[1:]) == SEARCH
    assert clean_search("runs=a%20b,c") == "?runs=a%20b,c"


@pytest.mark.parametrize("search", [
    "", "?", "?dataset=panda", "?runs=", "?runs=%2C", "?runs=a&theme=dark", "?runs=a&runs=b", "?runs=a&ref",
    "http://example.org/compare?runs=a", "/compare?runs=a", "//example.org", "?runs=a#x", "?runs=a b",
    "?runs=" + "a" * MAX_SEARCH,
])
def test_what_is_not_a_selection_of_compare_is_refused(search):
    with pytest.raises(ValueError):
        clean_search(search)


def test_names():
    assert clean_name("  las   de\n PANDA ") == "las de PANDA"
    assert clean_name("a\x00b\x07\x9f") == "ab"
    family = "\U0001F468\u200d\U0001F469\u200d\U0001F467"
    assert clean_name(family) == family                 # its joiners are format characters
    for name in ("", "  ", "x" * (MAX_NAME + 1), "\x00\x1b", "\u200b\u200d\u2060", "\ufeff \u00a0", "\u0301"):
        with pytest.raises(ValueError):
            clean_name(name)


def test_saved_renamed_and_removed_and_the_version_before_stays(tmp_path):
    store = ComparisonsFile(tmp_path / "logs")          # the folder is made if it is not there
    first = store.add("una", SEARCH)
    second = store.add("dos, con ñ", "?runs=a,b")
    assert ComparisonsFile(tmp_path / "logs").all() == [first, second]
    assert "con ñ" in store.path.read_text(encoding="utf-8")
    assert store.rename(first.id, "otra", seen="una").name == "otra"
    store.remove(second.id)
    assert [(c.id, c.name, c.search) for c in store.all()] == [(first.id, "otra", SEARCH)]
    backup = json.loads((tmp_path / "logs" / "comparisons.json.bak").read_text(encoding="utf-8"))
    assert [c["name"] for c in backup["comparisons"]] == ["otra", "dos, con ñ"]
    assert not list((tmp_path / "logs").glob(".*.tmp"))
    with pytest.raises(KeyError):
        store.remove(second.id)
    with pytest.raises(KeyError):
        store.rename(second.id, "x")


def test_a_name_changed_elsewhere_is_not_overwritten(tmp_path):
    store = ComparisonsFile(tmp_path)
    saved = store.add("una", SEARCH)
    store.rename(saved.id, "desde otra pestaña", seen="una")
    with pytest.raises(ComparisonChanged):
        store.rename(saved.id, "la mía", seen="una")
    store.rename(saved.id, "desde otra pestaña", seen="una")        # the same thing twice is no conflict
    assert store.all()[0].name == "desde otra pestaña"


def test_there_is_a_limit(tmp_path):
    store = ComparisonsFile(tmp_path)
    store.path.write_text(json.dumps({"version": 1, "comparisons": [
        {"id": str(k), "name": "x", "search": "?runs=a", "created": ""} for k in range(MAX_ITEMS)]}), encoding="utf-8")
    with pytest.raises(TooManyComparisons):
        store.add("una más", SEARCH)


@pytest.mark.parametrize("content", ["{", "[]", '{"version": 2, "comparisons": []}',
                                     '{"version": 1, "comparisons": {}}', '{"version": 1, "comparisons": [{"id": 3}]}'])
def test_a_file_it_does_not_understand_is_never_overwritten(tmp_path, content):
    store = ComparisonsFile(tmp_path)
    store.path.write_text(content, encoding="utf-8")
    assert store.problem() is not None
    with pytest.raises(ComparisonsUnreadable):
        store.add("nueva", SEARCH)
    assert store.path.read_text(encoding="utf-8") == content
    assert not (tmp_path / "comparisons.json.bak").exists()


def test_if_the_file_is_gone_its_copy_is_kept(tmp_path):
    store = ComparisonsFile(tmp_path)
    store.add("una", SEARCH)
    store.add("dos", SEARCH)
    store.path.unlink()
    backup = (tmp_path / "comparisons.json.bak").read_bytes()
    problem = store.problem()
    assert problem is not None and problem.missing
    with pytest.raises(ComparisonsUnreadable):
        store.add("tres", SEARCH)
    assert (tmp_path / "comparisons.json.bak").read_bytes() == backup and not store.path.exists()


def test_two_processes_do_not_lose_comparisons(tmp_path):
    code = ("import sys; from pathlib import Path; from src.saved_comparisons import ComparisonsFile\n"
            "s = ComparisonsFile(Path(sys.argv[1]))\n"
            "for k in range(20): s.add(f'{sys.argv[2]}{k}', '?runs=a,b')")
    root = Path(__file__).resolve().parents[2]
    jobs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), who], cwd=root) for who in "ab"]
    assert [j.wait(timeout=60) for j in jobs] == [0, 0]
    assert len(ComparisonsFile(tmp_path).all()) == 40


# ── the API ───────────────────────────────────────────────────────────────────

def test_create_list_rename_and_delete(tmp_path):
    client = _client(tmp_path)
    assert client.get("/api/comparisons").json() == {"items": [], "problem": None, "detail": ""}
    made = client.post("/api/comparisons", json={"name": " una ", "search": SEARCH}, headers=HEADERS)
    assert made.status_code == 200
    one = made.json()
    assert (one["name"], one["search"]) == ("una", SEARCH)
    client.post("/api/comparisons", json={"name": "dos", "search": "?runs=a,b"}, headers=HEADERS)
    assert [c["name"] for c in client.get("/api/comparisons").json()["items"]] == ["dos", "una"]
    url = f"/api/comparisons/{one['id']}"
    assert client.post(url, json={"name": "otra", "seen": "una"}, headers=HEADERS).json()["name"] == "otra"
    assert client.post(url, json={"name": "x", "seen": "una"}, headers=HEADERS).status_code == 412
    stale = client.delete(url, params={"seen": "una"}, headers={**HEADERS, "Content-Type": "application/json"})
    assert stale.status_code == 412
    assert len(client.get("/api/comparisons").json()["items"]) == 2
    left = client.delete(url, params={"seen": "otra"}, headers={**HEADERS, "Content-Type": "application/json"})
    assert [c["name"] for c in left.json()["items"]] == ["dos"]
    assert client.delete(url, headers={**HEADERS, "Content-Type": "application/json"}).status_code == 404


def test_what_the_api_refuses(tmp_path):
    client = _client(tmp_path)

    def post(**body):
        return client.post("/api/comparisons", json={"name": "una", "search": SEARCH, **body}, headers=HEADERS)
    assert post(name="  ").status_code == 422
    assert post(name="x" * (MAX_NAME + 1)).status_code == 422
    assert post(search="http://example.org/?runs=a").status_code == 422
    assert client.post("/api/comparisons", json={"name": "una", "search": SEARCH}).status_code == 403
    assert client.post("/api/comparisons/nope", json={"name": "x"}, headers=HEADERS).status_code == 422
    assert client.post("/api/comparisons/" + "0" * 32, json={"name": "x"}, headers=HEADERS).status_code == 404
    assert not (tmp_path / "logs" / "comparisons.json").exists()
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs" / "comparisons.json").write_text("{", encoding="utf-8")
    assert post().status_code == 409
    got = client.get("/api/comparisons").json()
    assert (got["items"], got["problem"]) == ([], "damaged")


def test_read_only_shows_them_but_does_not_change_them(tmp_path):
    saved = ComparisonsFile(tmp_path / "logs").add("una", SEARCH)
    before = (tmp_path / "logs" / "comparisons.json").read_bytes()
    client = _client(tmp_path, read_only=True)
    assert [c["name"] for c in client.get("/api/comparisons").json()["items"]] == ["una"]
    headers = {**HEADERS, "Content-Type": "application/json"}
    assert client.post("/api/comparisons", json={"name": "x", "search": SEARCH}, headers=HEADERS).status_code == 403
    assert client.post(f"/api/comparisons/{saved.id}", json={"name": "x"}, headers=HEADERS).status_code == 403
    assert client.delete(f"/api/comparisons/{saved.id}", headers=headers).status_code == 403
    assert (tmp_path / "logs" / "comparisons.json").read_bytes() == before
