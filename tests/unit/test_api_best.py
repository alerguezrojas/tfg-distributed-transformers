"""Mejor run por dataset (src/api/best.py y GET /api/runs/best): puro, sobre filas de la tabla."""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import run_schemas  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.api.best import best_by_dataset, standing  # noqa: E402
from tests.unit.test_api import STAMP, _make_run  # noqa: E402


def _row(id_, dataset, best, *, metric="QWK", state="completed", started="2026-11-29T10:00:00", test=None):
    return run_schemas.RunRow(
        id=id_, title=f"vit ({id_})", started_at=started, dataset=dataset, env="local", mode="single",
        model="vit_tiny_patch16_224", precision="amp", state=state, state_label=state, tone="ok",
        verdict="", metric_name=metric, best_val=best, test=test)


def test_the_best_run_of_each_dataset_by_its_own_metric():
    rows = [_row("a", "panda", 0.80), _row("b", "panda", 0.83, test=0.79), _row("c", "medmnist_breast", 0.91, metric="AUC")]
    best = best_by_dataset(rows)
    assert [(b.dataset, b.run_id, b.metric_name, b.best_val) for b in best] == [
        ("medmnist_breast", "c", "AUC", 0.91), ("panda", "b", "QWK", 0.83)]
    assert best[1].test == pytest.approx(0.79) and best[1].n_runs == 2


def test_running_failed_and_unscored_runs_do_not_compete():
    rows = [_row("a", "panda", 0.70), _row("b", "panda", 0.95, state="running"), _row("c", "panda", None, state="failed")]
    assert [b.run_id for b in best_by_dataset(rows)] == ["a"]
    assert best_by_dataset([_row("c", "panda", None)]) == []


def test_only_runs_of_the_datasets_usual_metric_compete_and_ties_go_to_the_newest():
    rows = [_row("a", "panda", 0.8, started="2026-11-01T10:00:00"), _row("b", "panda", 0.8, started="2026-11-02T10:00:00"),
            _row("odd", "panda", 0.99, metric="F1")]
    top = best_by_dataset(rows)[0]
    assert (top.run_id, top.metric_name, top.n_runs) == ("b", "QWK", 2)


def test_the_endpoint_gives_the_figure_of_the_table(tmp_path):
    _make_run(tmp_path)
    client = TestClient(create_app(tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")
    table = client.get("/api/runs").json()[0]
    best = client.get("/api/runs/best").json()
    assert len(best) == 1
    assert best[0]["run_id"] == STAMP == table["id"]
    assert best[0]["best_val"] == table["best_val"] and best[0]["metric_name"] == table["metric_name"]


def test_a_tie_between_metrics_goes_to_the_one_of_the_newest_run():
    rows = [_row("a", "d", 0.9, metric="AUC", started="2026-10-01T10:00:00"), _row("b", "d", 0.5, metric="F1", started="2026-11-01T10:00:00")]
    assert (best_by_dataset(rows)[0].metric_name, best_by_dataset(rows)[0].run_id) == ("F1", "b")


def test_top_runs_rank_with_the_rule_of_best_by_dataset():
    from src.api.best import top_runs
    rows = [_row("a", "panda", 0.80), _row("b", "panda", 0.83), _row("c", "panda", 0.81),
            _row("odd", "panda", 0.99, metric="F1"), _row("run", "panda", 0.97, state="running"),
            _row("m", "medmnist_breast", 0.9, metric="AUC")]
    pool, top = top_runs(rows, "panda", 2)
    assert (pool.metric, len(pool.runs), [r.id for r in top]) == ("QWK", 3, ["b", "c"])
    assert top[0].id == best_by_dataset(rows)[1].run_id            # the first one is the one of /api/runs/best
    assert top_runs(rows, "sicapv2", 5) is None
    assert top_runs([_row("c", "panda", None)], "panda", 5) is None


def test_a_dataset_with_a_main_metric_in_its_card_counts_the_runs_that_lack_it():
    rows = [_row("a", "medmnist_derma", 0.90, metric="AUC"), _row("b", "medmnist_derma", 0.95, metric="AUC"),
            _row("f1", "medmnist_derma", 0.99, metric="F1"),                       # recorded no AUC
            _row("none", "medmnist_derma", None, metric="AUC"),                      # no score at all
            _row("live", "medmnist_derma", 0.97, metric="AUC", state="running")]    # not final: not counted
    top = best_by_dataset(rows)[0]
    assert (top.run_id, top.metric_name, top.primary, top.n_runs, top.n_without_metric) == ("b", "AUC", True, 2, 2)


def test_the_main_metric_is_the_cards_even_when_most_runs_used_another_one():
    rows = [_row(f"f{i}", "medmnist_derma", 0.99, metric="F1") for i in range(3)] + [_row("a", "medmnist_derma", 0.80, metric="AUC")]
    top = best_by_dataset(rows)[0]
    assert (top.run_id, top.metric_name, top.n_runs, top.n_without_metric) == ("a", "AUC", 1, 3)


def test_without_any_run_of_the_main_metric_the_dataset_falls_back_to_the_most_used_one():
    rows = [_row("a", "medmnist_derma", 0.7, metric="F1"), _row("b", "medmnist_derma", 0.9, metric="F1"),
            _row("c", "medmnist_derma", 0.8, metric="Accuracy")]
    top = best_by_dataset(rows)[0]
    assert (top.run_id, top.metric_name, top.primary, top.missing_metric, top.n_runs) == ("b", "F1", False, "AUC", 2)
    from src.api.best import top_runs
    pool, ranked = top_runs(rows, "medmnist_derma", 5)
    assert (pool.metric, pool.primary, pool.missing, [r.id for r in ranked]) == ("F1", False, "AUC", ["b", "a"])


def test_a_tie_in_the_main_metric_goes_to_the_newest_run():
    rows = [_row("old", "medmnist_derma", 0.9, metric="AUC", started="2026-10-01T10:00:00"),
            _row("new", "medmnist_derma", 0.9, metric="AUC", started="2026-11-01T10:00:00")]
    assert best_by_dataset(rows)[0].run_id == "new"


def test_a_dataset_without_a_card_keeps_the_most_used_metric_rule():
    top = best_by_dataset([_row("a", "unknown", 0.5, metric="F1"), _row("b", "unknown", 0.6, metric="F1"),
                           _row("c", "unknown", 0.9, metric="AUC")])[0]
    assert (top.metric_name, top.primary, top.run_id, top.n_without_metric) == ("F1", False, "b", 1)


def test_the_place_of_a_run_among_the_ones_that_compete():
    rows = [_row("a", "panda", 0.80), _row("b", "panda", 0.83), _row("c", "panda", 0.80), _row("d", "panda", 0.70),
            _row("odd", "panda", 0.99, metric="F1"), _row("now", "panda", 0.95, state="running"), _row("x", "bigearthnet", 0.9)]
    at = lambda i: standing(rows, i)  # noqa: E731
    assert [(at(i).place, at(i).n_runs, at(i).rival_id) for i in "abcd"] == [(2, 4, "b"), (1, 4, "a"), (2, 4, "b"), (4, 4, "b")]
    assert (at("b").value, at("b").rival_value, at("b").metric_name) == (0.83, 0.80, "QWK")
    # Another metric, still training, alone in its dataset, or not there.
    assert [at(i) for i in ("odd", "now", "x", "nope")] == [None] * 4


def test_the_endpoint_of_the_place(tmp_path):
    client = TestClient(create_app(tmp_path, dist=tmp_path / "none"), base_url="http://127.0.0.1")
    assert client.get("/api/runs/nope/standing").status_code == 404
