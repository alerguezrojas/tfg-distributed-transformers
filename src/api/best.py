"""Mejor run de cada dataset para el bloque superior de Runs (puro: trabaja sobre las filas de la tabla).

Usa las mismas cifras que la tabla (``best_val`` y ``metric_name`` de cada ``RunRow``), así que lo que
muestra el bloque y lo que muestra la tabla no pueden discrepar. Los datasets no se mezclan y, dentro
de uno, solo compiten los runs medidos con la misma métrica (la más frecuente; si empatan, la del
run más reciente), como en ``runs_table.comparison_line``. No hay una métrica por dataset en la
ficha: cada run lleva la suya (``select_metric``), de modo que los datasets con runs de dos métricas
muestran la que más se ha usado.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from src.api import schemas

# Un run en marcha aún no tiene una cifra final con la que competir.
_NOT_FINAL = {"running", "waiting"}


def best_by_dataset(rows: Sequence[schemas.RunRow]) -> list[schemas.BestRun]:
    """Una entrada por dataset: el run de mayor ``best_val`` de su métrica principal.

    Entre dos empates gana el más reciente. Los datasets sin ningún run puntuado no aparecen;
    salen ordenados por nombre."""
    scored = [r for r in rows if r.best_val is not None and r.state not in _NOT_FINAL]
    out: list[schemas.BestRun] = []
    for dataset in sorted({r.dataset for r in scored}):
        mine = [r for r in scored if r.dataset == dataset]
        counts = Counter(r.metric_name for r in mine)
        newest = {m: max(r.started_at for r in mine if r.metric_name == m) for m in counts}
        metric = max(counts, key=lambda m: (counts[m], newest[m]))     # the most used; a tie, the newest
        pool = [r for r in mine if r.metric_name == metric]
        top = max(pool, key=lambda r: (r.best_val, r.started_at))
        out.append(schemas.BestRun(
            dataset=dataset, metric_name=metric, run_id=top.id, title=top.title, model=top.model,
            started_at=top.started_at, best_val=top.best_val, test=top.test, n_runs=len(pool)))
    return out
