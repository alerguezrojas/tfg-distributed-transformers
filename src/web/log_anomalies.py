"""Líneas del log que avisan de una anomalía (puro: sin Streamlit ni torch).

Las usan la pestaña *Details* de Streamlit y la pestaña *Log* de la web v2 (``src/api/training.py``),
para que las dos marquen exactamente las mismas líneas.
"""
from __future__ import annotations

from collections.abc import Iterable

ANOMALY_KEYWORDS = ("EXPLODE", "VANISH", "DEAD", "OOM", "explosivo", "evanescente", "muertas")


def is_anomaly(line: str) -> bool:
    return any(kw in line for kw in ANOMALY_KEYWORDS)


def detect_anomalies(lines: Iterable[str]) -> list[str]:
    """The stripped lines that mention an anomaly, in order."""
    return [ln.strip() for ln in lines if is_anomaly(ln)]
