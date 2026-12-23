"""Rutas para medir esta máquina desde la web. Lanzar y parar pasan por la misma guardia que Launch
(``write_guard``); el benchmark corre como proceso aparte (``src/jobs/benchmarks.py``)."""
from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException

from src.api import benchmark_schemas as bs
from src.api.launch_routes import JobId, LaunchState, get_state, write_guard
from src.i18n import tr
from src.jobs import benchmarks

router = APIRouter(prefix="/api", tags=["benchmarks"])


def _busy(err: benchmarks.Busy) -> HTTPException:
    detail = {
        "job": tr("{d} is running. A benchmark needs the machine to itself: wait for it to end.",
                  "{d} está en marcha. Un benchmark necesita la máquina para él solo: esperar a que termine.", d=err.detail),
        "other": tr("Another program is using that GPU ({d} MB): the measurement would be wrong.",
                    "Otro programa está usando esa GPU ({d} MB): la medida saldría mal.", d=err.detail),
        "missing": tr("This machine has no GPU {d}.", "Esta máquina no tiene la GPU {d}.", d=err.detail),
    }[err.by]
    return HTTPException(status_code=409, detail=detail)


def _find(job_id: str, state: LaunchState) -> bs.BenchmarkJob:
    found = next((b for b in benchmarks.recent(state.jobs_dir) if b.id == job_id), None)
    if found is None:
        raise HTTPException(status_code=404, detail=tr("Benchmark not found", "Benchmark no encontrado"))
    return bs.BenchmarkJob(**asdict(found))


@router.get("/benchmarks", response_model=list[bs.BenchmarkJob], summary="Benchmarks launched from the web")
def list_benchmarks(state: LaunchState = Depends(get_state)) -> list[bs.BenchmarkJob]:
    """Newest first. The reports they write are in ``/predictor/benchmarks``."""
    return [bs.BenchmarkJob(**asdict(b)) for b in benchmarks.recent(state.jobs_dir)]


@router.post("/benchmarks", response_model=bs.BenchmarkJob, summary="Measure this machine",
             dependencies=[Depends(write_guard("benchmark"))])
def start_benchmark(body: bs.BenchmarkRequest, state: LaunchState = Depends(get_state)) -> bs.BenchmarkJob:
    """Starts it as a detached process, only when nothing else is running: it measures the GPU."""
    fields = body.model_dump()
    spec = benchmarks.BenchSpec(**{**fields, "batch_sizes": tuple(fields["batch_sizes"]),
                                   "overrides": tuple(f"{k}={v}" for k, v in fields["overrides"].items())})
    try:
        with state.lock:                               # a launch and a benchmark cannot both find the GPU free
            job_id = benchmarks.start(spec, state.jobs_dir)
    except benchmarks.Refused as err:
        raise HTTPException(status_code=422, detail=tr("It cannot be measured: {e}", "No se puede medir: {e}", e=err)) from err
    except benchmarks.Busy as err:
        raise _busy(err) from err
    return _find(job_id, state)


@router.post("/benchmarks/{job_id}/stop", response_model=bs.BenchmarkJob, summary="Stop a benchmark",
             dependencies=[Depends(write_guard("stop"))])
def stop_benchmark(_: bs.BenchmarkStop, job_id: str = JobId, state: LaunchState = Depends(get_state)) -> bs.BenchmarkJob:
    _find(job_id, state)
    benchmarks.stop(job_id, state.jobs_dir)
    return _find(job_id, state)
