"""Quita rutas personales y el nombre del host de los ``run_*.json`` y ``events_*.jsonl`` de ``logs/``.

Aplica la misma anonimización que el entrenamiento (``src/run_manifest.anonymize_run_start``):
las rutas bajo un ``data_roots`` de ``configs/machines/`` pasan a ``<data_root:NOMBRE>/resto``, el
resto de rutas absolutas personales a ``<abs>/<nombre>`` y ``env.host`` pasa a ser la etiqueta del
entorno. Es idempotente (volver a ejecutarlo no cambia nada) y con ``--dry-run`` solo lista lo que
cambiaría.

Uso:
    python scripts/anonymize_logs.py --dry-run
    python scripts/anonymize_logs.py [--logs logs] [--home /home/otro] [--root panda=/ruta/panda]
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.log_storage import is_packed, write_packed  # noqa: E402
from src.machine import data_root_paths  # noqa: E402
from src.run_manifest import anonymize_run_start  # noqa: E402


def _env_of_path(path: Path, logs: Path) -> str | None:
    """``logs/<env>/...`` -> ``env`` (etiqueta de respaldo si la config no la lleva)."""
    try:
        return path.relative_to(logs).parts[0]
    except (ValueError, IndexError):
        return None


def anonymize_record(rec: dict, roots, home: str | None, fallback_env: str | None) -> dict:
    out = anonymize_run_start(rec, roots, home)
    if isinstance(out.get("env"), dict) and out["env"].get("host") == "unknown" and fallback_env:
        out["env"] = {**out["env"], "host": fallback_env}
    return out


def process_manifest(path: Path, roots, home, fallback_env, dry_run: bool) -> bool:
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(rec, dict):
        return False
    new = anonymize_record(rec, roots, home, fallback_env)
    if new == rec:
        return False
    if not dry_run:
        path.write_text(json.dumps(new, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    return True


def process_events(path: Path, roots, home, fallback_env, dry_run: bool) -> bool:
    """Solo la primera línea (``run_start``) lleva la config y el entorno."""
    try:
        raw = path.read_bytes()             # this very file: an interrupted pass may leave both forms
        text = (gzip.decompress(raw) if is_packed(path) else raw).decode("utf-8")
    except (OSError, EOFError, zlib.error):
        return False
    first, sep, rest = text.partition("\n")
    try:
        ev = json.loads(first)
    except ValueError:
        return False
    if not isinstance(ev, dict) or ev.get("type") != "run_start":
        return False
    new = anonymize_record(ev, roots, home, fallback_env)
    if new == ev:
        return False
    if not dry_run:
        text = json.dumps(new, ensure_ascii=False, allow_nan=False) + sep + rest
        if is_packed(path):
            write_packed(path, text.encode("utf-8"), path.stat())
        else:
            path.write_text(text, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", default="logs", help="carpeta raíz de los logs (por defecto logs/)")
    ap.add_argument("--home", default=None,
                    help="$HOME a tratar como personal (por defecto el actual)")
    ap.add_argument("--root", action="append", default=[], metavar="NOMBRE=RUTA",
                    help="raíz extra a reconocer (p. ej. la de otra máquina); repetible")
    ap.add_argument("--dry-run", action="store_true", help="solo lista los ficheros que cambiarían")
    args = ap.parse_args(argv)
    logs = Path(args.logs)
    roots = data_root_paths()
    for item in args.root:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            ap.error(f"--root espera NOMBRE=RUTA, no {item!r}")
        roots.setdefault(name, []).append(path)
    changed = 0
    for paths, fn in ((sorted(logs.rglob("run_*.json")), process_manifest),
                      (sorted(logs.rglob("events_*.jsonl*")), process_events)):
        for path in paths:
            if fn(path, roots, args.home, _env_of_path(path, logs), args.dry_run):
                changed += 1
                print(("[dry-run] " if args.dry_run else "") + f"anonimizado: {path}")
    print(f"{changed} fichero(s) {'por cambiar' if args.dry_run else 'cambiados'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
