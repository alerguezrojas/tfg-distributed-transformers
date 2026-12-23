"""What the modules of the command line share: the console, running a command and reading options."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Mapping

import typer
from rich.console import Console
from rich.panel import Panel

ROOT = Path(__file__).resolve().parents[1]


console = Console()


def run_command(cmd: list[str], dry_run: bool, env: Mapping[str, str] | None = None) -> None:
    """Run ``cmd`` (``env``: extra variables, shown as a prefix in the printed command)."""
    pretty = " ".join([f"{k}={v}" for k, v in (env or {}).items()] + cmd)
    console.print(Panel(pretty, title="command", border_style="cyan", expand=False))
    if dry_run:
        console.print("[yellow]--dry-run: not executed.[/]")
        return
    full_env = {**os.environ, **env} if env else None
    raise SystemExit(subprocess.run(cmd, cwd=str(ROOT), env=full_env).returncode)


def resolve_dataset_n(dataset: str, dataset_size: int | None = None) -> int:
    """Map a dataset choice to a train-image count. ``full``/``subset`` are the
    project's two canonical sizes; an explicit ``dataset_size`` overrides them."""
    from src.performance_model import N_FULL_TRAIN, N_SUBSET_TRAIN
    if dataset_size:
        return int(dataset_size)
    return N_FULL_TRAIN if str(dataset).lower().startswith("full") else N_SUBSET_TRAIN


def parse_gpus(text: str | None) -> tuple[int, ...]:
    """``--gpus 0,1`` as GPU indices (nvidia-smi order)."""
    try:
        return tuple(int(g) for g in split_csv(text) or ())
    except ValueError:
        raise typer.BadParameter("--gpus must be comma-separated integers") from None


def split_csv(s: str | None) -> list[str] | None:
    """Parse a comma-separated option (e.g. ``32,64`` or ``plot,confusion``)."""
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip()]


def fmt_secs(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.1f} h"
