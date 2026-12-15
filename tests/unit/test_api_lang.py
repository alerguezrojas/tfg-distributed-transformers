"""Idioma de las frases que genera el servidor (``X-Paravit-Lang``, docs/web_idiomas.md §3).

Cubre: el helper ``src/i18n.py`` (idioma por petición, formatos), el middleware, que ninguna
caché de texto sirva el idioma equivocado y un barrido en español de los endpoints de la API que
falla si queda una frase en inglés fuera de los términos que el glosario conserva.
"""
from __future__ import annotations

import re
import threading

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.analysis.verdict import compare_verdict  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src import i18n  # noqa: E402
from src.i18n import fmt_int, get_lang, normalize, tr, use_lang  # noqa: E402
from src.models.cards import CARDS  # noqa: E402
from tests.unit import test_api, test_api_compare, test_api_errors  # noqa: E402

ES = {"X-Paravit-Lang": "es"}
EN = {"X-Paravit-Lang": "en"}
THIN = " "


# ── El helper ─────────────────────────────────────────────────────────────────────────────

def test_the_default_language_is_english_and_only_en_es_exist():
    assert get_lang() == "en"
    assert [normalize(v) for v in ("es", "ES", " es ", "en", "fr", "", None)] == [
        "es", "es", "es", "en", "en", "en", "en"]


def test_tr_picks_the_language_of_the_context_and_fills_the_fields():
    assert tr("{n} epochs", "{n} épocas", n=3) == "3 epochs"
    with use_lang("es"):
        assert get_lang() == "es"
        assert tr("{n} epochs", "{n} épocas", n=3) == "3 épocas"
    assert get_lang() == "en"            # restored on exit


def test_the_language_does_not_leak_between_threads():
    seen = []
    with use_lang("es"):
        t = threading.Thread(target=lambda: seen.append(get_lang()))
        t.start()
        t.join()
    assert seen == ["en"]


def test_numbers_use_the_decimal_point_and_a_thin_space_for_thousands_in_spanish():
    assert fmt_int(15807) == "15,807"
    with use_lang("es"):
        assert fmt_int(15807) == f"15{THIN}807"
        assert i18n.pct("20") == "20 %"
    assert i18n.pct("20") == "20%"


# ── El middleware ─────────────────────────────────────────────────────────────────────────

@pytest.fixture
def client(tmp_path):
    test_api._make_run(tmp_path)
    return TestClient(create_app(tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")


RUN = test_api.STAMP


def test_a_request_without_or_with_a_wrong_header_is_in_english(client):
    plain = client.get("/api/runs").json()[0]["verdict"]
    assert client.get("/api/runs", headers={"X-Paravit-Lang": "fr"}).json()[0]["verdict"] == plain
    assert client.get("/api/runs", headers=EN).json()[0]["verdict"] == plain
    assert client.get("/api/runs", headers=ES).json()[0]["verdict"] != plain


def test_unknown_run_errors_follow_the_language(client):
    en = client.get("/api/runs/01012026_000000").json()["detail"]
    es = client.get("/api/runs/01012026_000000", headers=ES).json()["detail"]
    assert en != es and "no" in es.lower()


# ── Ninguna caché sirve el idioma equivocado ───────────────────────────────────────────────

def _both_ways(client, url, **kw):
    """The same url asked in en, es, en: the second differs and the third equals the first."""
    en1 = client.get(url, headers=EN, **kw).json()
    es = client.get(url, headers=ES, **kw).json()
    en2 = client.get(url, **kw).json()
    es2 = client.get(url, headers=ES, **kw).json()
    assert en1 == en2 and es == es2
    assert en1 != es, url
    return en1, es


def test_run_table_and_detail_are_not_stuck_in_the_first_language(client):
    en, es = _both_ways(client, "/api/runs")
    assert en[0]["state_label"] == "Finished" and es[0]["state_label"] == "Terminado"
    en, es = _both_ways(client, f"/api/runs/{RUN}")
    assert en["verdict"]["headline"] != es["verdict"]["headline"]


def test_inside_endpoints_follow_the_language(client):
    for part in ("layer-study", "alerts", "attention", "histograms"):
        _both_ways(client, f"/api/runs/{RUN}/{part}")


def test_compare_is_not_stuck_in_the_first_language(tmp_path):
    for stamp, q in (("02122026_100000", (0.4, 0.6, 0.8)), ("02122026_110000", (0.5, 0.7, 0.7))):
        test_api_compare._make_run(tmp_path, stamp, qwk=q, energy=True)
    c = TestClient(create_app(tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")
    en, es = _both_ways(c, "/api/compare", params={"runs": "02122026_100000,02122026_110000"})
    assert [col["key"] for col in en["table"]["columns"]] == [col["key"] for col in es["table"]["columns"]]
    assert es["table"]["columns"][1]["label"] == "Estado"


def test_the_errors_tab_is_not_stuck_in_the_first_language(tmp_path):
    test_api_errors.make_run(tmp_path)
    c = TestClient(create_app(tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")
    _both_ways(c, f"/api/runs/{test_api_errors.STAMP}/errors")


def test_the_predictor_is_not_stuck_in_the_first_language(client):
    for lang in ("en", "es"):          # the pass over the runs is a thread; wait for it
        client.app.state.predictor.engine.compute_pending(lang)
    _both_ways(client, "/api/predictor/estimate")
    _both_ways(client, "/api/predictor/quality")
    en_opt = client.get("/api/predictor/options").json()
    es_opt = client.get("/api/predictor/options", headers=ES).json()
    assert en_opt != es_opt


def test_predictor_bad_parameters_are_explained_in_spanish(client):
    r = client.get("/api/predictor/estimate", params={"model": "not a model"}, headers=ES)
    assert r.status_code in (400, 422)
    assert "modelo" in str(r.json()).lower()


# ── Veredictos ────────────────────────────────────────────────────────────────────────────

def test_the_verdict_exposes_the_epoch_where_the_loss_starts_rising(client):
    detail = client.get(f"/api/runs/{RUN}", headers=ES).json()["verdict"]
    assert "loss_rise_from" in detail
    assert client.get(f"/api/runs/{RUN}").json()["verdict"]["loss_rise_from"] == detail["loss_rise_from"]


def test_compare_verdict_reads_in_each_language():
    en = compare_verdict("A", "B", 0.02, 0.004, 0.038, "test QWK")
    with use_lang("es"):
        es = compare_verdict("A", "B", 0.02, 0.004, 0.038, "QWK de test")
    assert "beats" in en and "supera" in es and "IC del 95 %" in es


# ── Barrido: nada en inglés en español ─────────────────────────────────────────────────────

# Heurística documentada (docs/web_idiomas.md §3): palabras inglesas corrientes que en una frase
# española delatan un texto sin traducir. Los términos que el glosario conserva en inglés (run,
# batch, loss en nombres de métricas, F1, AUC, QWK, Grad-CAM, nombres de modelos, datasets y
# comandos) no están en la lista.
ENGLISH_WORDS = re.compile(
    r"\b(the|with|was|were|from|and|not|is|are|this|that|for|has|have|than|which|but|rose|"
    r"finished|epoch|epochs|loss|validation|best|per epoch|because|since|while|after|before|"
    r"below|above|does|did|no run|failed|started|stopped|running|waiting|needs|only|until)\b")

# Campos que no son prosa: identificadores, rutas, datos o el SVG formal de la red (que sigue
# la figura del artículo original y se queda en inglés a propósito). Los artículos, por su título.
SKIP_KEYS = {"svg", "id", "run_id", "key", "kind", "code", "model", "dataset", "command", "env",
             "mode", "tone", "metric_name", "path", "gpu", "devices", "strategy", "precision",
             "classes", "class_name", "papers"}


def _strings(obj, key=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k not in SKIP_KEYS:
                yield from _strings(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v, key)
    elif isinstance(obj, str) and len(obj) > 12 and " " in obj:
        yield key, obj


def _english(obj):
    return sorted({f"{k}: {s}" for k, s in _strings(obj) if ENGLISH_WORDS.search(s.lower())})


@pytest.fixture
def full_client(tmp_path):
    test_api._make_run(tmp_path)
    test_api_errors.make_run(tmp_path)
    for stamp, q in (("02122026_100000", (0.4, 0.6, 0.8)), ("02122026_110000", (0.5, 0.7, 0.7))):
        test_api_compare._make_run(tmp_path, stamp, qwk=q, energy=True,
                                   perclass={"ISUP 0": 0.9, "ISUP 1": 0.6})
    return TestClient(create_app(tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")


def _urls(client):
    runs = client.get("/api/runs").json()
    ids = [r["id"] for r in runs]
    parts = ("", "/training", "/log", "/layers", "/layer-study", "/architecture", "/attention",
             "/histograms", "/alerts", "/classes", "/cases", "/prediction", "/errors",
             "/errors/confusion", "/errors/samples", "/errors/per-class", "/errors/curves",
             "/errors/calibration", "/errors/operating-point", "/errors/subgroups")
    urls = ["/api/runs", "/api/predictor/options", "/api/predictor/estimate",
            "/api/predictor/quality", "/api/predictor/scaling", "/api/predictor/benchmarks",
            "/api/predictor/runs", "/api/compare?runs=02122026_100000,02122026_110000",
            "/api/compare/speedup?runs=02122026_100000,02122026_110000",
            "/api/runs/01012026_000000", "/api/predictor/estimate?model=zzz",
            "/api/compare?runs=02122026_100000,01012026_000000"]
    urls += [f"/api/runs/{i}{p}" for i in ids for p in parts]
    urls += ["/api/models"] + [f"/api/models/{c.id}" for c in CARDS]
    return urls


def test_nothing_is_left_in_english_when_the_language_is_spanish(full_client):
    pred = full_client.app.state.predictor
    pred.engine.compute_pending("es")
    left, reached = [], 0
    for url in _urls(full_client):
        r = full_client.get(url, headers=ES)
        if r.headers.get("content-type", "").startswith("application/json"):
            reached += r.status_code == 200
            left += [f"{url} -> {s}" for s in _english(r.json())]
    assert reached > 20          # the walk really reached the endpoints
    assert not left, "English phrases in Spanish mode:\n" + "\n".join(left)


def test_the_sweep_would_catch_an_english_phrase():
    assert _english({"note": "The validation loss was rising from epoch 3"})
    assert not _english({"note": "La pérdida de validación subió desde la época 3"})
