"""Which of several finished runs is worth its time: what each one reached against how long it took. Pure.

Only runs of the same machine are compared: the same training takes three times longer on another GPU.
"""
from __future__ import annotations

from collections.abc import Sequence

#: How much below the best one still counts as nearly as good. Repeating a run with another seed moves the QWK and the F1 by
#: 0.01 or more, and the AUC by 0.001-0.003 but in the smallest datasets.
NEAR = 0.02
_NEAR_OF = {"AUC": 0.005}
#: A run saves time when it takes at most this share of what the best one took.
SAVES = 0.75


def near_of(metric: str | None) -> float:
    return _NEAR_OF.get(metric or "", NEAR)


def frontier(seconds: Sequence[float], values: Sequence[float]) -> list[int]:
    """Positions of the runs that no other one equals in the same time or less, the quickest first: the rest cost more
    to get no further."""
    order = sorted(range(len(values)), key=lambda i: (seconds[i], -values[i], i))
    out: list[int] = []
    for i in order:
        if not out or values[i] > values[out[-1]]:
            out.append(i)
    return out


def enough(seconds: Sequence[float], values: Sequence[float], near: float = NEAR) -> int | None:
    """The quickest run within ``near`` of the best one; ``None`` if none of them saves time (:data:`SAVES`)."""
    edge = frontier(seconds, values)
    if not edge:
        return None
    best = edge[-1]
    first = next(i for i in edge if values[i] >= values[best] - near)
    return first if seconds[first] <= SAVES * seconds[best] else None
