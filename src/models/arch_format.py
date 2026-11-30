"""Pure formatting helpers of the architecture spec (no torch), shared with the web."""
from __future__ import annotations


def fmt_shape(shape: dict | None) -> str:
    """``{"h": 56, "w": 56, "c": 96}`` → ``56 × 56 × 96``; tokens ``{"n": 197, "c": 192}`` →
    ``197 × 192``."""
    if not shape:
        return "-"
    keys = [k for k in ("n", "h", "w", "c") if k in shape]
    return " × ".join(str(shape[k]) for k in keys)
