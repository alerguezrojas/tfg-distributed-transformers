"""Mejor run de cada dataset para el bloque superior de Runs (puro: trabaja sobre las filas de la tabla).

Cada dataset tiene una métrica principal fija en su ficha (``DatasetCard.primary_metric``: QWK en
PANDA y los externos de próstata, F1 macro en BigEarthNet, AUC en MedMNIST). Compiten los runs
terminados que la registraron, con su mejor valor de validación de esa métrica aunque el run eligiera
su mejor época con otra (``RunStore.ranking_rows`` pone esa cifra en ``best_val``); los que no la
registraron quedan fuera y se cuentan en ``n_without_metric``. Si el dataset no tiene métrica
principal en la ficha, o ningún run la registró, se usa la regla anterior (``primary=False``; ``missing_metric`` dice cuál faltaba): la métrica que más runs usan (si empatan, la del
run más reciente).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple

from src.api import run_schemas
from src.data.cards import card_of
from src.runs.run_meta import metric_info

# Un run en marcha aún no tiene una cifra final con la que competir.
_NOT_FINAL = {"running", "waiting"}


def primary_name(dataset: str) -> str | None:
    """Nombre corto de la métrica principal de ``dataset`` (``None`` si su ficha no la fija)."""
    key = card_of(dataset).primary_metric
    return metric_info(key).name if key else None


class _Pool(NamedTuple):
    metric: str
    runs: list[run_schemas.RunRow]      # the ones that compete
    primary: bool                   # the metric comes from the card (else the most used one)
    n_without_metric: int           # finished runs of the dataset that did not record it
    missing: str | None = None      # the card's metric when no run recorded it (the most used one is used)


def _pool(rows: Sequence[run_schemas.RunRow], dataset: str) -> _Pool | None:
    """Métrica de ``dataset`` y los runs que compiten con ella (``None`` si no hay ninguno)."""
    done = [r for r in rows if r.dataset == dataset and r.state not in _NOT_FINAL]
    mine = [r for r in done if r.best_val is not None]
    fixed = primary_name(dataset)
    if fixed is not None:
        pool = [r for r in mine if r.metric_name == fixed]
        if pool:
            return _Pool(fixed, pool, True, len(done) - len(pool))
    if not mine:
        return None
    counts = Counter(r.metric_name for r in mine)
    newest = {m: max(r.started_at for r in mine if r.metric_name == m) for m in counts}
    metric = max(counts, key=lambda m: (counts[m], newest[m]))     # the most used; a tie, the newest
    pool = [r for r in mine if r.metric_name == metric]
    return _Pool(metric, pool, False, len(done) - len(pool), fixed)


def best_by_dataset(rows: Sequence[run_schemas.RunRow]) -> list[run_schemas.BestRun]:
    """Una entrada por dataset: el run de mayor ``best_val`` de su métrica principal.

    Entre dos empates gana el más reciente. Los datasets sin ningún run puntuado no aparecen;
    salen ordenados por nombre."""
    out: list[run_schemas.BestRun] = []
    for dataset in sorted({r.dataset for r in rows}):
        found = _pool(rows, dataset)
        if found is None:
            continue
        metric, pool = found.metric, found.runs
        top = max(pool, key=lambda r: (r.best_val, r.started_at))
        out.append(run_schemas.BestRun(
            dataset=dataset, metric_name=metric, run_id=top.id, title=top.title, model=top.model,
            started_at=top.started_at, best_val=top.best_val, test=top.test, n_runs=len(pool),
            primary=found.primary, n_without_metric=found.n_without_metric, missing_metric=found.missing))
    return out


def standing(rows: Sequence[run_schemas.RunRow], run_id: str) -> run_schemas.RunStanding | None:
    """Puesto de un run entre los de su dataset, con la misma regla y las mismas cifras que
    ``best_by_dataset`` (``None`` si no compite o no hay otro). Los empatados comparten puesto."""
    mine = next((r for r in rows if r.id == run_id), None)
    found = _pool(rows, mine.dataset) if mine else None
    if found is None or len(found.runs) < 2 or not any(r.id == run_id for r in found.runs):
        return None
    mine = next(r for r in found.runs if r.id == run_id)         # con la métrica con la que se compite
    others = [r for r in found.runs if r.id != run_id]
    top = max(others, key=lambda r: (r.best_val, r.started_at))
    return run_schemas.RunStanding(
        dataset=mine.dataset, metric_name=found.metric, value=mine.best_val,
        place=1 + sum(r.best_val > mine.best_val for r in others), n_runs=len(found.runs),
        rival_id=top.id, rival_model=top.model, rival_started_at=top.started_at, rival_value=top.best_val)


def top_runs(rows: Sequence[run_schemas.RunRow], dataset: str,
             limit: int) -> tuple[_Pool, list[run_schemas.RunRow]] | None:
    """Los ``limit`` mejores runs de ``dataset`` por ``best_val`` de su métrica principal (la misma
    regla que ``best_by_dataset``, así que el primero es el de ``/api/runs/best``): el grupo que
    compite (métrica, runs, si es la de la ficha y cuántos quedaron fuera) y los runs, de mejor a
    peor. ``None`` si ninguno compite."""
    found = _pool(rows, dataset)
    if found is None:
        return None
    ranked = sorted(found.runs, key=lambda r: (r.best_val, r.started_at), reverse=True)
    return found, ranked[:limit]
