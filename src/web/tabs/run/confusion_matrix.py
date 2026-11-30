"""Run results, confusion of a single-label task: the confusion matrix with its reading.

True class in the rows, predicted in the columns, each row normalised (the share of the true
class assigned to every column) with the number of samples in the cell. The diagonal, the right
answers, is blue; the mistakes are orange, darker the more frequent. What the matrix says leads
the view (``src/web/confusion_reading.py``)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.web.confusion_reading import (MAX_CLASSES_WITH_COUNTS, Reading, cell_counts, cell_text,
                                       read_matrix)
from src.web.dataset_view import inspect_dir_of, val_class_counts
from src.web.ui.charts import _show

# Opaque, light enough for dark text on every cell in both themes.
_ERROR_SCALE = [[0.0, "#F6EBDD"], [1.0, "#E2A65F"]]
_RIGHT_SCALE = [[0.0, "#D3E4F3"], [1.0, "#6FA8DC"]]
_CELL_TEXT = "#1F2328"


def class_support(run, labels: list[str]) -> np.ndarray | None:
    """Validation samples of each class (in ``labels`` order) from the run's monitor, or None."""
    found = val_class_counts(inspect_dir_of(run))
    if found is None:
        return None
    names, counts = found
    by_name = dict(zip(names, counts))
    if not all(label in by_name for label in labels):
        return None
    return np.array([by_name[label] for label in labels], dtype=float)


def _mask(matrix: np.ndarray, diagonal: bool) -> list[list[float | None]]:
    """``matrix`` keeping only its diagonal or only what is off it (None hides a cell)."""
    c = matrix.shape[0]
    return [[float(matrix[i, j]) if (i == j) == diagonal else None for j in range(c)]
            for i in range(c)]


def matrix_figure(labels: list[str], matrix: np.ndarray, counts: np.ndarray | None,
                  epoch: int) -> go.Figure:
    """Heatmap of the matrix: right answers (diagonal) in blue, mistakes in orange."""
    c = len(labels)
    with_counts = counts is not None and c <= MAX_CLASSES_WITH_COUNTS
    text = [[cell_text(matrix[i, j], int(counts[i, j]) if with_counts else None, i == j)
             for j in range(c)] for i in range(c)]
    hover = [[f"True {labels[i]}, predicted {labels[j]}: {matrix[i, j] * 100:.1f} % of {labels[i]}"
              + (f", {int(counts[i, j])} samples" if counts is not None else "")
              for j in range(c)] for i in range(c)]
    errors = matrix[~np.eye(c, dtype=bool)]
    top_error = float(errors.max()) if errors.size and errors.max() > 0 else 1.0
    common = {"x": labels, "y": labels, "text": text, "texttemplate": "%{text}",
              "hovertext": hover, "hoverinfo": "text", "showscale": False, "zmin": 0.0,
              "xgap": 2, "ygap": 2, "textfont": {"size": 12 if c <= MAX_CLASSES_WITH_COUNTS else 10, "color": _CELL_TEXT}}
    fig = go.Figure([
        go.Heatmap(z=_mask(matrix, False), colorscale=_ERROR_SCALE, zmax=top_error, **common),
        go.Heatmap(z=_mask(matrix, True), colorscale=_RIGHT_SCALE, zmax=1.0, **common)])
    fig.update_layout(
        title={"text": f"Confusion matrix, epoch {epoch} (each row adds up to 100 %)",
               "font": {"size": 13}},
        height=min(720, 150 + 62 * c), margin={"l": 20, "r": 20, "t": 50, "b": 20},
        xaxis={"title": "Predicted", "side": "bottom", "type": "category", "automargin": True},
        yaxis={"title": "True", "autorange": "reversed", "type": "category", "automargin": True})
    return fig


def render_reading(reading: Reading) -> None:
    """The sentence that leads the view, and the +-1 grade line below it."""
    st.markdown(f"**{reading.sentence}**")
    if reading.detail:
        st.caption(reading.detail)


def render(run, labels: list[str], matrix: np.ndarray, epoch: int, ordinal: bool) -> None:
    support = class_support(run, labels)
    render_reading(read_matrix(labels, matrix, support, ordinal))
    counts = cell_counts(matrix, support)
    st.caption("True class in the rows, predicted in the columns. Blue is a right answer, "
               "orange a mistake, darker the more frequent." +
               ("" if counts is not None else " Sample counts need the monitor (`--monitor`)."))
    _show(matrix_figure(labels, matrix, counts, epoch), f"confusion_matrix_ep{epoch}")
