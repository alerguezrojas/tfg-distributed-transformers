"""Mide las redes que la web puede enseñar y escribe ``src/api/known_profiles.json``.

La web no importa torch: el *Predictor*, *Lanzar* y la estimación de cada run leen de ese fichero los
parámetros, las operaciones y la memoria de cada red, así que responden también en un equipo sin torch
(``paravit pack``, ``uv run --only-group web paravit.py web``). Lo que no esté en él se sigue midiendo en un
proceso aparte.

Entran las redes de los runs de ``logs/`` tal como se entrenaron y, a 224 px, esas mismas redes y las de la
tabla del predictor con los canales y las clases de cada dataset. Se regenera al añadir un dataset, runs de
una red nueva o al subir ``MODEL_PROFILE_VERSION``; solo mide lo que falta (``--all``, todo):

    python scripts/build_web_profiles.py
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import profile_worker as worker  # noqa: E402
from src.api.predictor import Predictor  # noqa: E402
from src.api.profiles import KNOWN_CATALOG, KNOWN_PATH, ProfileStore, dataset_key, model_key, table_spec  # noqa: E402
from src.api.service import RunStore  # noqa: E402

IMG_SIZE = 224
SAVE_EVERY = 5                  # what is measured is not lost if it runs out of memory: run it again


def _measure(args: list[str]):
    """``profile_worker`` in this process: torch is imported once."""
    if args[0] == "model":
        return worker._model(args[1], int(args[2]), int(args[3]), int(args[4]))
    return worker._dataset(args[1]) if args[0] == "dataset" else worker._catalog()


def wanted(root: Path) -> tuple[list[tuple[str, int, int, int]], dict]:
    """``(name, channels, classes, pixels)`` of every network to measure, the ones of the runs first, and the
    catalogue of datasets."""
    asked: set[tuple[str, int, int, int]] = set()

    def note(args: list[str]):
        if args[0] == "model":
            asked.add((args[1], int(args[2]), int(args[3]), int(args[4])))
            return None
        return _measure(args)

    predictor = Predictor.for_store(RunStore(root), ProfileStore(root / "no-cache" / "none.json", note))
    predictor.profiles._save = lambda: None      # nothing of this pass is worth keeping
    for run in predictor.store.runs():
        predictor.engine.live_estimate(run)
    catalog = worker._catalog()
    inputs = {(d["in_channels"], len(d["classes"])) for d in catalog.values()} | {
        (3, len(m["classes"])) for m in (predictor.profiles.catalog() or {}).values()}
    names = predictor.known_models()
    others = {(n, c, k, IMG_SIZE) for n in names for c, k in inputs if table_spec(n, c, IMG_SIZE) is None}
    return [*sorted(asked), *sorted(others - asked)], catalog


def _save(out: dict[str, object]) -> None:
    lines = ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in sorted(out.items()) if v is not None)
    KNOWN_PATH.write_text("{\n" + lines + "\n}\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--all", action="store_true", help="medir también lo que ya está en el fichero")
    ap.add_argument("--root", type=Path, default=ROOT, help="proyecto del que se leen los runs")
    args = ap.parse_args()
    old = {} if args.all or not KNOWN_PATH.is_file() else json.loads(KNOWN_PATH.read_text(encoding="utf-8"))
    asked, catalog = wanted(args.root)
    out: dict[str, object] = {KNOWN_CATALOG: catalog, **{dataset_key(n): worker._dataset(n) for n in catalog}}
    keys = {model_key(*shape): shape for shape in asked}
    out |= {k: old[k] for k in keys if k in old}
    missing = [k for k in keys if k not in out]
    for i, key in enumerate(missing, 1):
        out[key] = worker._model(*keys[key])
        gc.collect()
        print(f"{i}/{len(missing)} {key}", flush=True)
        if i % SAVE_EVERY == 0:
            _save(out)
    _save(out)
    print(f"{KNOWN_PATH}: {len(out)} entradas, {KNOWN_PATH.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
