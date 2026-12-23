"""Unit tests for the multi-label confusion helpers."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.runs.confusion_matrix_parser import (
    top_confusions, top_confusions_by_lift,
)


def _df():
    # 3 classes, epoch 1. Diagonal = recall; off-diagonal = co-activation.
    rows = [
        (1, "A", "A", 0.90), (1, "A", "B", 0.40), (1, "A", "C", 0.05),
        (1, "B", "A", 0.30), (1, "B", "B", 0.50), (1, "B", "C", 0.02),
        (1, "C", "A", 0.10), (1, "C", "B", 0.20), (1, "C", "C", 0.10),
    ]
    return pd.DataFrame(rows, columns=["epoch", "true_class", "pred_class", "value"])


def test_top_confusions_excludes_diagonal_and_sorts():
    top = top_confusions(_df(), 1, k=3)
    # diagonal never appears
    assert not ((top["true_class"] == top["pred_class"]).any())
    # strongest off-diagonal is A→B (0.40)
    assert top.iloc[0]["true_class"] == "A" and top.iloc[0]["pred_class"] == "B"
    assert top.iloc[0]["value"] == 0.40


def test_top_confusions_min_value_filters():
    top = top_confusions(_df(), 1, k=99, min_value=0.25)
    assert set(zip(top["true_class"], top["pred_class"])) == {("A", "B"), ("B", "A")}


def test_top_confusions_by_lift_denoises_base_rate():
    # B is a near-majority prediction (predicted a lot for every true class → high
    # base rate), so A→B (raw 0.6) has LOW lift. C→A is rarer overall but specific
    # to C → highest lift. Lift must reorder C→A above the higher-raw pairs.
    rows = [
        (1, "A", "A", 0.9), (1, "A", "B", 0.6), (1, "A", "C", 0.05),
        (1, "B", "A", 0.1), (1, "B", "B", 0.7), (1, "B", "C", 0.05),
        (1, "C", "A", 0.5), (1, "C", "B", 0.6), (1, "C", "C", 0.2),
    ]
    df = pd.DataFrame(rows, columns=["epoch", "true_class", "pred_class", "value"])
    top = top_confusions_by_lift(df, 1, k=99)
    assert "lift" in top.columns
    assert not (top["true_class"] == top["pred_class"]).any()      # no diagonal
    # base(A)=0.5 → C→A lift 1.0; base(B)=0.633 → A→B/C→B lift 0.95. Lift wins:
    assert top.iloc[0]["true_class"] == "C" and top.iloc[0]["pred_class"] == "A"
    # raw ranking would have put A→B (0.6) first, not C→A (0.5)
    assert top.iloc[0]["value"] == 0.5
