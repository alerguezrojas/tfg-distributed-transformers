"""Errors tab: where the model fails (confusions, classes, calibration, clinical operating point)
on the validation monitor or on the test predictions of ``eval`` (which only feed the views that
need probabilities and targets: ROC and PR, calibration, clinical and subgroups)."""
from __future__ import annotations

import streamlit as st

from src.web.tabs.inspector import (
    calibration, clinical, curves, errors, predictions, subgroups,
)
from src.web.tabs.run.confusions import _confusions_view
from src.web.tabs.run.perclass import _per_class
from src.web.tabs.run_view.context import TEST_SOURCE, VAL_SOURCE, RunCtx
from src.web.tabs.run_view.sections import View, draw_views

TAB = "Errors"
_NEEDS_MONITOR = "Needs --monitor."
_NEEDS_CONFUSION = "Needs --layers confusion."
_NEEDS_VAL_MONITOR = "Needs --monitor and the validation source."


def _monitored(rc: RunCtx) -> bool:
    c = rc.ic()
    return c.has_monitor and c.epoch_data() is not None


def _validation_only(rc: RunCtx) -> bool:
    return not rc.ic().is_test and _monitored(rc)


def _has_groups(rc: RunCtx) -> bool:
    return bool(rc.ic().groups) and _monitored(rc)


def _has_confusion(rc: RunCtx) -> bool:
    path = rc.run.confusion_matrix_csv_path
    return path is not None and path.exists()


def _has_perclass(rc: RunCtx) -> bool:
    path = rc.run.perclass_csv_path
    return path is not None and path.exists()


def _on_ic(render):
    """A view of the inspection context as a view of the run."""
    return lambda rc: render(rc.ic())


VIEWS = [
    View("Confusion", lambda rc: _confusions_view(rc.run), _has_confusion, _NEEDS_CONFUSION),
    View("Per class", lambda rc: _per_class(rc.dash), _has_perclass, _NEEDS_CONFUSION),
    View("ROC and PR", _on_ic(curves.render), _monitored, _NEEDS_MONITOR, per_epoch=True),
    View("Calibration", _on_ic(calibration.render), _monitored, _NEEDS_MONITOR, per_epoch=True),
    View("Clinical", _on_ic(clinical.render), _monitored, _NEEDS_MONITOR, per_epoch=True),
    View("Subgroups", _on_ic(subgroups.render), _has_groups,
         "Needs per-sample groups (groups.npz) next to the monitor data.", per_epoch=True),
    View("Misclassified", _on_ic(errors.render), _validation_only, _NEEDS_VAL_MONITOR,
         per_epoch=True),
    View("Samples", _on_ic(predictions.render), _validation_only, _NEEDS_VAL_MONITOR,
         per_epoch=True),
]


def _choose_source(rc: RunCtx) -> None:
    """Validation (monitor, per epoch) or test (eval), when the run has both."""
    if not rc.has_test_preds:
        return
    has_val = rc.ic(VAL_SOURCE).has_monitor
    rc.source = st.segmented_control(
        "Source", [VAL_SOURCE, TEST_SOURCE], default=VAL_SOURCE if has_val else TEST_SOURCE,
        key=f"run_source_{rc.run.timestamp}", label_visibility="collapsed",
        help="Validation is the monitor, per epoch. Test is the evaluation saved by "
             "`eval --save-predictions`.") or VAL_SOURCE


def render(rc: RunCtx) -> None:
    _choose_source(rc)
    draw_views(rc, TAB, VIEWS)
