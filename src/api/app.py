"""Aplicación FastAPI de la web v2 (docs/web_v2.md).

Solo lectura de ``logs/``. Nunca importa torch ni timm. Escucha solo en 127.0.0.1 y rechaza
cualquier otro ``Host`` (también frente a DNS rebinding). Sirve la API en ``/api`` y, si existe,
el frontend construido (``frontend/dist``) como SPA en ``/``.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response
from starlette.types import Scope

from src.api import schemas
from src.api.service import RunStore

HOST = "127.0.0.1"
DEFAULT_PORT = 8600
ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "frontend" / "dist"
_ALLOWED_HOSTS = [HOST, "localhost"]

router = APIRouter(prefix="/api", tags=["runs"])


def get_store(request: Request) -> RunStore:
    return request.app.state.store


def _run_or_404(store: RunStore, run_id: str):
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.get("/runs", response_model=list[schemas.RunRow], summary="Runs table")
def list_runs(store: RunStore = Depends(get_store)) -> list[schemas.RunRow]:
    """Every run found under ``logs/``, newest first, with a one-sentence verdict."""
    return store.rows()


@router.get("/runs/{run_id}", response_model=schemas.RunDetail, summary="Run summary")
def get_run(run_id: str, store: RunStore = Depends(get_store)) -> schemas.RunDetail:
    """Configuration, final metrics, verdict and per-epoch curves of one run."""
    return store.detail(_run_or_404(store, run_id))


@router.get("/runs/{run_id}/layers", response_model=schemas.RunLayers, summary="Layer heatmaps")
def get_run_layers(run_id: str, store: RunStore = Depends(get_store)) -> schemas.RunLayers:
    """Layer x time matrices of the ``layers`` and ``activations`` events of the run."""
    return store.layers(_run_or_404(store, run_id))


class SPAStaticFiles(StaticFiles):
    """Static files with the single-page-app fallback: an unknown path serves ``index.html``
    (the React router resolves it). The API keeps its own 404s."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        if path == "api" or path.startswith("api/"):
            raise StarletteHTTPException(status_code=404)
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404:
                raise
            return await super().get_response("index.html", scope)


def create_app(root: Path | None = None, dist: Path | None = None) -> FastAPI:
    """The app for the logs of ``root`` (default: this repository) and the frontend ``dist``."""
    app = FastAPI(title="ParaViT-Lab API", version="0.1.0",
                  description="Read-only API over the logs/ of a ParaViT-Lab project.")
    app.state.store = RunStore(root or ROOT)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=_ALLOWED_HOSTS)
    app.include_router(router)

    dist = DIST if dist is None else dist
    if (dist / "index.html").is_file():
        app.mount("/", SPAStaticFiles(directory=dist, html=True), name="frontend")
    return app


def serve(port: int = DEFAULT_PORT, root: Path | None = None) -> None:
    """Run the app with uvicorn on 127.0.0.1 (the host is not configurable)."""
    import uvicorn

    uvicorn.run(create_app(root), host=HOST, port=port, log_level="info")


def dist_ready(dist: Path | None = None) -> bool:
    return ((DIST if dist is None else dist) / "index.html").is_file()
