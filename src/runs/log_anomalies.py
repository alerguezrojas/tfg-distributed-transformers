"""Líneas del log que avisan de una anomalía (puro: sin torch).

Las usan la pestaña *Log* de la web (``src/api/training.py``) y la consola en directo
(``src/api/live_stream.py``), para que las dos marquen exactamente las mismas líneas.
"""
from __future__ import annotations

ANOMALY_KEYWORDS = ("EXPLODE", "VANISH", "DEAD", "OOM", "explosivo", "evanescente", "muertas")


def is_anomaly(line: str) -> bool:
    return any(kw in line for kw in ANOMALY_KEYWORDS)
