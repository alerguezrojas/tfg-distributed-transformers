"""Páginas de modelo de la web v2 (src/api/model_catalog.py y /api/models): catálogo, ficha, coste,
resultados y rechazos; nada importa torch."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import run_schemas  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.api.model_catalog import ModelCatalog  # noqa: E402
from src.models.cards import CARDS  # noqa: E402

VIT_B = "vit_base_patch16_224"
SWIN = "swin_tiny_patch4_window7_224"


def _row(id_, model, best, dataset="panda", metric="QWK", test=None):
    return run_schemas.RunRow(
        id=id_, title=f"{model} ({id_})", started_at="2026-12-01T10:00:00", dataset=dataset, env="local", mode="single",
        model=model, precision="amp", state="completed", state_label="", tone="ok", verdict="", metric_name=metric,
        best_val=best, test=test)


class _Store:
    """The two things the catalogue asks of the store."""

    def __init__(self, rows):
        self._rows = rows

    def runs(self):
        return [SimpleNamespace(model=r.model) for r in self._rows]

    def ranking_rows(self):
        return self._rows


ROWS = [
    _row("a", VIT_B, 0.80), _row("b", f"{VIT_B}.augreg2_in21k_ft_in1k", 0.84, test=0.82), _row("c", SWIN, 0.85),
    _row("d", f"{SWIN}.ms_in22k_ft_in1k", 0.83), _row("e", "otra_red", 0.99), _row("f", "", 0.5),
    _row("g", VIT_B, None),
]


def test_the_index_has_every_card_with_its_runs():
    view = ModelCatalog(_Store(ROWS)).index()
    assert [m.id for m in view.models] == [c.id for c in CARDS]
    runs = {m.id: m.n_runs for m in view.models}
    assert (runs[VIT_B], runs[SWIN], runs["resnet50"]) == (3, 2, 0)
    assert (view.other_runs, view.unnamed_runs) == (1, 1)
    assert {m.family for m in view.models} == {f.key for f in view.families}


def test_results_compare_the_best_run_of_each_network():
    view = ModelCatalog(_Store(ROWS)).view(VIT_B)
    result, = view.results
    assert (result.run_id, result.best_val, result.test, result.rank, result.n_runs) == ("b", 0.84, 0.82, 2, 2)
    assert [(p.id, p.run_id) for p in result.points] == [(SWIN, "c"), (VIT_B, "b")]     # a network without a sheet stays out


def test_the_default_weights_count_the_runs_without_a_tag():
    vit = ModelCatalog(_Store(ROWS)).view(VIT_B).weights
    assert [(w.tag, w.default, w.n_runs) for w in vit] == [("augreg2_in21k_ft_in1k", True, 3)]
    swin = ModelCatalog(_Store(ROWS)).view(SWIN).weights
    assert [(w.tag, w.n_runs) for w in swin] == [("ms_in1k", 1), ("ms_in22k_ft_in1k", 1)]
    assert swin[1].label == "ImageNet-22k, then ImageNet-1k"


def test_the_cost_is_the_predictors_and_carries_the_measure_of_the_same_setup():
    from src.performance_model import GPU_TABLE, MODEL_TABLE, three_term_ips
    view = ModelCatalog(_Store([])).view("resnet50")
    by_gpu = {c.gpu: c for c in view.costs}
    assert set(by_gpu) == {"RTX 3060 Ti", "Tesla T4", "Tesla V100"}
    expected, _ = three_term_ips(MODEL_TABLE["resnet50"], GPU_TABLE["Tesla T4"], view.batch)
    assert by_gpu["Tesla T4"].img_s == pytest.approx(expected)
    same = [m.img_s for m in view.measured if (m.gpu, m.img_size, m.batch) == ("Tesla T4", 224, view.batch)]
    assert same and by_gpu["Tesla T4"].measured_img_s == same[0]
    vit_b = {c.gpu: c.measured_img_s for c in ModelCatalog(_Store([])).view(VIT_B).costs}
    assert vit_b == {"RTX 3060 Ti": None, "Tesla T4": None, "Tesla V100": 325.1}   # VERODE, 18/12/2026


def test_measured_speeds_go_from_fast_to_slow_and_only_where_the_network_was_measured():
    view = ModelCatalog(_Store([])).view(SWIN)
    assert {s.key for s in view.speeds} == {"RTX 3060 Ti", "Tesla T4", "Tesla V100"}
    for s in view.speeds:
        values = [p.value for p in s.points]
        assert values == sorted(values, reverse=True) and SWIN in [p.id for p in s.points]
    assert ModelCatalog(_Store([])).view("ijepa_vith14_1k").speeds == []


def test_the_routes_answer_in_the_language_of_the_request_and_refuse_unknown_names(tmp_path):
    client = TestClient(create_app(tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")
    assert len(client.get("/api/models").json()["models"]) == len(CARDS)
    en = client.get(f"/api/models/{SWIN}").json()
    es = client.get(f"/api/models/{SWIN}", headers={"X-Paravit-Lang": "es"}).json()
    assert (en["stages"][1]["name"], es["stages"][1]["name"]) == ("Stage 1", "Etapa 1")
    assert client.get(f"/api/models/{SWIN}.ms_in1k").json()["id"] == SWIN
    for bad in ("nada", "..%2F..%2Fetc", "vit_base"):
        assert client.get(f"/api/models/{bad}").status_code == 404


def test_the_catalogue_does_not_import_torch():
    code = ("import sys; from src.api.model_catalog import ModelCatalog; "
            "from types import SimpleNamespace as S; "
            "ModelCatalog(S(runs=lambda: [], ranking_rows=lambda: [])).view('resnet50'); "
            "sys.exit(int('torch' in sys.modules or 'timm' in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2]).returncode == 0


def test_only_standard_vits_carry_the_sizes_of_their_block():
    """The 3D figure draws them to scale: they come from the network, and the parameters must match."""
    catalog = ModelCatalog(_Store([]))
    b = catalog.view(VIT_B).block
    assert (b.grid, b.n_prefix, b.heads, b.dim, b.units, b.blocks) == ([14, 14], 1, 12, 768, 3072, 12)
    assert catalog.view("ijepa_vith14_1k").block.has_cls is False
    assert catalog.view(SWIN).block is None and catalog.view("eva02_small_patch14_224").block is None
