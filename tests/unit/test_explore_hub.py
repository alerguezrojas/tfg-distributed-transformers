"""Buscar y mirar datasets de Hugging Face (src/explore/hub.py, src/api/explore_hub.py). La red está sustituida:
ninguna prueba sale del equipo."""
from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.explore import hub  # noqa: E402

REAL_DOWNLOAD = hub.download
PICTURE = "https://datasets-server.huggingface.co/assets/{k}.png"


def _png(size=(900, 600), mode="RGB") -> bytes:
    out = io.BytesIO()
    Image.new(mode, size).save(out, "PNG")
    return out.getvalue()


def _listed(name: str, *tags: str, **over) -> dict:
    return {"id": name, "downloads": 10, "likes": 1, "gated": False, "lastModified": "2026-01-02T03:04:05.000Z",
            "tags": list(tags), "description": "\n\t\n\t\tDataset Card for X\n\t\n\nPhotos of flowers.\n", **over}


FLOWERS = _listed("ana/flowers", "task_categories:image-classification", "license:cc-by-nc-4.0", "size_categories:1K<n<10K")
INFO = {"dataset_info": {
    "text": {"features": {"caption": {"_type": "Value"}}, "splits": {"train": {"num_examples": 3}}},
    "main": {"features": {"image": {"_type": "Image"}, "label": {"_type": "ClassLabel", "names": ["rose", "tulip"]}},
             "splits": {"test": {"num_examples": 40}, "train": {"num_examples": 1200}}, "download_size": 5000}}}
STATS = {"partial": False, "statistics": [
    {"column_name": "image", "column_type": "image", "column_statistics": {"min": 200, "max": 640}},
    {"column_name": "label", "column_type": "class_label", "column_statistics": {"frequencies": {"rose": 900, "tulip": 300}}}]}


def _rows(*labels):
    return {"rows": [{"row_idx": k, "row": {"image": {"src": PICTURE.format(k=k)}, "label": v}} for k, v in enumerate(labels)]}


class Net:
    """Answers by path; a number is an HTTP error."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.answers = {"/api/datasets": [FLOWERS], "/api/datasets/ana/flowers": FLOWERS, "/info": INFO, "/statistics": STATS,
                        "/first-rows": _rows(*[0] * 10), "/rows": _rows(1)}

    def __call__(self, url: str, limit: int) -> bytes:
        self.asked.append(url)
        path = urlsplit(url).path
        if path.startswith("/assets/"):
            return _png()
        found = self.answers.get(path, 404)
        if callable(found):
            found = found(parse_qs(urlsplit(url).query))
        if isinstance(found, int):
            raise hub.HubError(f"error {found}", found)
        return json.dumps(found).encode()


@pytest.fixture
def net(monkeypatch):
    fake = Net()
    monkeypatch.setattr(hub, "download", fake)
    hub.forget()
    yield fake
    hub.forget()


@pytest.fixture
def client(tmp_path, net):
    return TestClient(create_app(tmp_path, dist=tmp_path), base_url="http://127.0.0.1")


# ── The network ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("url,ok", [
    ("https://huggingface.co/a", True), ("https://datasets-server.huggingface.co/x", True), ("https://cdn-lfs.hf.co/x", True),
    ("http://huggingface.co/a", False), ("https://huggingface.co.evil.com/a", False), ("https://evilhf.co/a", False),
    ("https://huggingface.co@127.0.0.1/a", False), ("https://huggingface.co:8080/", False), ("https://[bad", False), ("file:///etc/passwd", False),
])
def test_only_addresses_of_hugging_face_are_trusted(url, ok):
    assert hub.trusted(url) is ok


def test_an_address_or_a_redirect_out_of_hugging_face_is_not_followed():
    with pytest.raises(hub.HubError):
        hub.download("https://example.com/x", 10)
    with pytest.raises(urllib.error.URLError):
        hub._StayHome().redirect_request(None, None, 302, "", {}, "http://127.0.0.1:8600/")


@pytest.mark.parametrize("err,status", [
    (urllib.error.HTTPError("u", 429, "", {}, None), 503), (urllib.error.HTTPError("u", 401, "", {}, None), 404),
    (urllib.error.HTTPError("u", 500, "", {}, None), 502), (urllib.error.URLError("no network"), 503), (TimeoutError(), 503),
])
def test_a_failure_of_the_network_says_what_happened(monkeypatch, err, status):
    def fail(*_, **__):
        raise err
    monkeypatch.setattr(hub._opener, "open", fail)
    with pytest.raises(hub.HubError) as caught:
        hub.download("https://huggingface.co/x", 10)
    assert caught.value.status == status


# ── Search ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("tag,expected", [
    ("1K<n<10K", (1000, 10_000)), ("n<1K", (None, 1000)), ("100M<n<1B", (10**8, 10**9)), ("n>1T", (10**12, None)), ("", (None, None)), ("odd", (None, None))])
def test_the_declared_size_is_read_as_a_range(tag, expected):
    assert hub.size_range(tag) == expected


def test_search_puts_the_ones_for_classification_first_and_leaves_some_out(net):
    other = _listed("bob/photos", "modality:image", downloads=999)
    net.answers["/api/datasets"] = lambda q: ([FLOWERS] if "classification" in q["filter"][0] else [
        other, FLOWERS, _listed("x/adult", "not-for-all-audiences"), _listed("x/off", disabled=True), _listed("../../etc", "modality:image"), {"id": 3}])
    assert [d.id for d in hub.search("  flowers ")] == ["ana/flowers", "bob/photos"]
    hub.search("Flowers")
    assert len(net.asked) == 2                      # the second time it comes from memory
    assert hub.search("  ") == []


def test_the_search_route_sends_only_the_text(client, net):
    got = client.get("/api/explore/hub/search", params={"q": "flowers"}).json()["datasets"][0]
    assert got["description"] == "Photos of flowers."
    assert (got["license"], got["non_commercial"], got["at_least"], got["at_most"]) == ("cc-by-nc-4.0", True, 1000, 10_000)
    assert {k for url in net.asked for k in parse_qs(urlsplit(url).query)} == {"search", "filter", "sort", "direction", "limit", "full"}
    assert client.get("/api/explore/hub/search", params={"q": "a"}).status_code == 422


# ── One dataset ───────────────────────────────────────────────────────────────

def test_a_dataset_with_its_class_can_be_learnt_from(client):
    got = client.get("/api/explore/hub/dataset", params={"dataset": "ana/flowers"}).json()
    assert (got["fit"], got["config"], got["split"], got["configs"]) == ("labelled", "main", "train", 2)
    assert got["splits"] == [{"name": "test", "images": 40}, {"name": "train", "images": 1200}]
    assert (got["width"], got["bytes"]) == ([200, 640], 5000)
    assert got["labels"][0]["classes"] == [{"name": "rose", "count": 900}, {"name": "tulip", "count": 300}]


def test_text_columns_with_few_values_are_offered_but_not_taken_as_the_class(client, net):
    features = {"image": {"_type": "Image"}, "sex": {"_type": "Value"}, "dx": {"_type": "Value"}, "note": {"_type": "Value"}}
    net.answers["/info"] = {"dataset_info": {"default": {"features": features, "splits": {"train": {"num_examples": 9}}}}}
    few = {"column_type": "string_label", "column_statistics": {"frequencies": {"b": 4, "a": 5}}}
    net.answers["/statistics"] = {"statistics": [{"column_name": "sex", **few}, {"column_name": "dx", **few},
                                                 {"column_name": "note", "column_type": "string_text", "column_statistics": {"min": 1}}]}
    got = client.get("/api/explore/hub/dataset", params={"dataset": "ana/flowers"}).json()
    assert got["fit"] == "choose"
    assert [x["column"] for x in got["labels"]] == ["dx", "sex"]
    assert got["labels"][0]["declared"] is False


@pytest.mark.parametrize("column,figures,expected", [
    ("dr_grade", {"min": 0, "max": 4, "histogram": {"hist": [5, 4, 3, 2, 1]}}, (("0", "1", "2", "3", "4"), (5, 4, 3, 2, 1))),
    ("dr_grade", {"min": 0, "max": 4, "histogram": {"hist": [5, 4, 3, 3]}}, (("0", "1", "2", "3", "4"), None)),   # its last bar is two numbers
    ("age", {"min": 0, "max": 90, "histogram": {"hist": [1] * 10}}, None),
    ("label", {"min": 0, "max": 99, "histogram": {"hist": [1] * 10}}, (tuple(map(str, range(100))), None)),
    ("shift", {"min": -3, "max": 3}, None), ("always", {"min": 1, "max": 1}, None), ("empty", {}, None),
])
def test_whole_numbers_can_be_classes(column, figures, expected):
    assert hub._numbers(column, {"column_type": "int", "column_statistics": figures}) == expected
    assert hub._numbers(column, {"column_type": "float", "column_statistics": figures}) is None


def test_a_dataset_of_more_than_a_thousand_classes_has_classes(client, net):
    names = [f"c{k}" for k in range(1001)]
    net.answers["/info"] = {"dataset_info": {"d": {"features": {"image": {"_type": "Image"}, "label": {"_type": "ClassLabel", "names": names}},
                                                   "splits": {"train": {"num_examples": 9}}}}}
    got = client.get("/api/explore/hub/dataset", params={"dataset": "ana/flowers"}).json()
    assert (got["fit"], got["labels"][0]["n_classes"], len(got["labels"][0]["classes"])) == ("labelled", 1001, 1000)


def test_an_old_name_leads_to_the_one_it_has_now(client, net):
    net.answers["/api/datasets/flowers"] = FLOWERS
    assert client.get("/api/explore/hub/dataset", params={"dataset": "flowers"}).json()["fit"] == "labelled"
    assert any("/info?dataset=ana%2Fflowers" in url for url in net.asked)


def test_pictures_for_adults_only_are_not_served(client, net):
    net.answers["/api/datasets/ana/flowers"] = {**FLOWERS, "tags": ["not-for-all-audiences"]}
    for route in ("samples", "picture", "dataset"):
        assert client.get(f"/api/explore/hub/{route}", params={"dataset": "ana/flowers"}).status_code == 404
    assert not any("/rows" in url or "/first-rows" in url for url in net.asked)


def test_another_page_of_the_browser_cannot_ask(client, net):
    for site, status in (("cross-site", 403), ("same-site", 403), ("same-origin", 200), ("none", 200)):
        assert client.get("/api/explore/hub/search", params={"q": "blood"}, headers={"Sec-Fetch-Site": site}).status_code == status


def test_a_search_without_connection_says_it_in_the_language_of_the_request(client, monkeypatch):
    def down(*_, **__):
        raise urllib.error.URLError("down")
    hub.forget()
    monkeypatch.setattr(hub, "download", REAL_DOWNLOAD)
    monkeypatch.setattr(hub._opener, "open", down)
    r = client.get("/api/explore/hub/search", params={"q": "blood"}, headers={"X-Paravit-Lang": "es"})
    assert r.status_code == 503 and "No se puede conectar" in r.json()["detail"]


def test_opening_one_that_was_found_does_not_ask_what_is_known(client, net):
    client.get("/api/explore/hub/search", params={"q": "flowers"})
    client.get("/api/explore/hub/dataset", params={"dataset": "ana/flowers"})
    assert not any(urlsplit(url).path == "/api/datasets/ana/flowers" for url in net.asked)


def test_several_labels_per_image_are_recognised(net):
    names = {"_type": "ClassLabel", "names": ["a", "b", "c"]}
    assert hub._names({"_type": "Sequence", "feature": names}) == (True, ["a", "b", "c"])
    assert hub._names([names]) == (True, ["a", "b", "c"])
    assert hub._names({"_type": "Value"}) is None
    label = hub.Label("labels", True, ("a", "b", "c"), None, True)
    assert hub._value([0, 2], label) == "a, c"
    assert hub._value(-1, label) == ""


@pytest.mark.parametrize("over,answers,fit", [
    ({"gated": "auto"}, {}, "gated"),
    ({}, {"/info": 502}, "no_viewer"),
    ({}, {"/info": {"dataset_info": {}}}, "no_viewer"),
    ({}, {"/info": {"dataset_info": {"d": {"features": {"text": {"_type": "Value"}}, "splits": {}}}}}, "no_images"),
    ({}, {"/info": {"dataset_info": {"d": {"features": {"image": {"_type": "Image"}}, "splits": {"train": {}}}}}, "/statistics": 404}, "unlabelled"),
    ({}, {"/info": {"dataset_info": {"d": {"features": {"images": [{"_type": "Image"}]}, "splits": {"train": {}}}}}}, "several"),
    ({}, {"/info": {"dataset_info": {"d": {"features": {"images": {"_type": "List", "feature": {"_type": "Image"}}}, "splits": {}}}}}, "several"),
])
def test_what_cannot_be_learnt_from_says_why(client, net, over, answers, fit):
    net.answers.update({"/api/datasets/ana/flowers": {**FLOWERS, **over}, **answers})
    got = client.get("/api/explore/hub/dataset", params={"dataset": "ana/flowers"}).json()
    assert got["fit"] == fit
    assert got["note"]


def test_without_connection_it_is_an_error_and_not_a_verdict(client, net):
    net.answers["/info"] = 503
    assert client.get("/api/explore/hub/dataset", params={"dataset": "ana/flowers"}).status_code == 503


@pytest.mark.parametrize("name", ["../x", "a/b/c", "a b", "", "a/..", "a?x=1", "a/b\n"])
def test_a_name_that_is_not_of_a_dataset_never_reaches_the_network(client, net, name):
    for route in ("dataset", "samples", "picture"):
        assert client.get(f"/api/explore/hub/{route}", params={"dataset": name}).status_code == 422
    assert net.asked == []


# ── Pictures ──────────────────────────────────────────────────────────────────

def test_samples_come_from_all_along_the_split(client, net):
    offsets = []

    def rows(q):
        offsets.append(int(q["offset"][0]))
        return _rows(int(offsets[-1] >= 900))
    net.answers["/rows"] = rows
    got = client.get("/api/explore/hub/samples", params={"dataset": "ana/flowers"}).json()["samples"]
    assert [s["labels"]["label"] for s in got] == ["rose"] * 9 + ["tulip"] * 3
    assert (min(offsets), max(offsets)) == (50, 1150)


def test_samples_fall_back_to_the_first_rows(net):
    net.answers["/rows"] = 502
    samples, spread = hub.spread_samples("ana/flowers")
    assert (len(samples), spread) == (10, False)


def test_a_busy_viewer_is_not_taken_for_one_that_cannot_jump(client, net):
    net.answers["/rows"] = 503
    assert client.get("/api/explore/hub/samples", params={"dataset": "ana/flowers"}).status_code == 503
    net.answers["/rows"] = _rows(1)
    assert client.get("/api/explore/hub/samples", params={"dataset": "ana/flowers"}).json()["spread"] is True


def test_only_formats_of_pictures_are_opened():
    out = io.BytesIO()
    Image.new("RGB", (9, 9)).save(out, "EPS")
    with pytest.raises(hub.HubError):
        hub._thumbnail(out.getvalue())


def test_a_picture_is_encoded_again_and_small(client, net):
    r = client.get("/api/explore/hub/picture", params={"dataset": "ana/flowers", "k": 3})
    assert r.headers["content-type"] == "image/jpeg"
    assert "max-age" in r.headers["cache-control"]
    assert Image.open(io.BytesIO(r.content)).size == (320, 213)
    assert client.get("/api/explore/hub/picture", params={"dataset": "ana/flowers", "k": 9}).status_code == 404


def test_pictures_from_elsewhere_or_that_are_not_pictures_are_left_out(net):
    net.answers["/first-rows"] = {"rows": [{"row": {"image": {"src": "http://127.0.0.1/x"}}}, {"row": {"image": None}}, {}]}
    assert hub.first_samples("ana/flowers") == []
    with pytest.raises(hub.HubError):
        hub._thumbnail(b"<svg onload=alert(1)>")


def test_sixteen_bit_pictures_keep_their_contrast():
    out = io.BytesIO()
    Image.fromarray(np.linspace(1000, 3000, 64 * 64).reshape(64, 64).astype(np.uint16)).save(out, "PNG")
    small = np.asarray(Image.open(io.BytesIO(hub._thumbnail(out.getvalue()))).convert("L"))
    assert small.min() < 10
    assert small.max() > 245


def test_the_client_does_not_import_torch():
    import subprocess
    import sys
    code = "import sys; import src.api.explore_hub; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
