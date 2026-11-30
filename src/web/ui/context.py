"""Shared context object passed to every page's render() function."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DashboardContext:
    """The runs, the active run and the registered pages, built once per script run."""

    runs: list[Any]
    selected_run: Any | None
    run: Any | None
    pages: dict[str, Any] = field(default_factory=dict)     # page key -> st.Page
