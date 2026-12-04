"""Tope de tamaño de los ficheros que la web lee entero (``events_*.jsonl``, ``train_*.log``).

Un run con GB de eventos o de log agotaría la memoria del servidor de la web. Por encima del
límite el run se marca como demasiado grande para la web, con un mensaje, en vez de leerlo. El
límite es 1 GB y se cambia con ``PARAVIT_WEB_MAX_BYTES`` (bytes). Puro: sin Streamlit ni torch.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MAX_BYTES = 1 << 30         # 1 GiB
ENV_VAR = "PARAVIT_WEB_MAX_BYTES"


def max_bytes() -> int:
    """The limit in force: the environment variable when it is a positive integer, else 1 GiB."""
    try:
        value = int(os.environ.get(ENV_VAR, ""))
    except ValueError:
        return DEFAULT_MAX_BYTES
    return value if value > 0 else DEFAULT_MAX_BYTES


def _human(n: int) -> str:
    return f"{n / (1 << 30):.1f} GB" if n >= 1 << 30 else f"{n / (1 << 20):.1f} MB" \
        if n >= 1 << 20 else f"{n} bytes"


def too_large_note(path: Path | str, limit: int | None = None) -> str | None:
    """Why ``path`` is not read (its size against the limit), or None when it can be read
    (or does not exist)."""
    limit = max_bytes() if limit is None else limit
    try:
        size = Path(path).stat().st_size
    except OSError:
        return None
    if size <= limit:
        return None
    return (f"{Path(path).name} is {_human(size)}, over the {_human(limit)} the web reads "
            f"({ENV_VAR} changes it): this run is too large for the web.")
