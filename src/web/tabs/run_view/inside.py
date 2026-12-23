"""Inside the model tab: architecture, per-layer statistics, Grad-CAM, embeddings and dynamics."""
from __future__ import annotations

from src.web.tabs.inspector import architecture, dynamics, embeddings, explain, layers
from src.web.tabs.run_view.context import RunCtx
from src.web.tabs.run_view.sections import View, draw_views

TAB = "Inside the model"
_NEEDS_MONITOR = "Needs --monitor."
_MIN_EPOCHS_FOR_DYNAMICS = 2


def _epoch_has(rc: RunCtx, field: str) -> bool:
    c = rc.ic()
    data = c.epoch_data() if c.has_monitor else None
    return data is not None and getattr(data, field) is not None


def _has_architecture(rc: RunCtx) -> bool:
    return rc.state is not None and bool(rc.state.architecture)


def _has_layers(rc: RunCtx) -> bool:
    s = rc.state
    return s is not None and bool(s.layers or s.histograms or s.grad_histograms)


def _has_gradcam(rc: RunCtx) -> bool:
    return _epoch_has(rc, "cam") and rc.ic().monitor.panel is not None


def _has_dynamics(rc: RunCtx) -> bool:
    c = rc.ic()
    return c.has_monitor and len(c.epochs) >= _MIN_EPOCHS_FOR_DYNAMICS


def _on_ic(render):
    return lambda rc: render(rc.ic())


VIEWS = [
    View("Architecture", _on_ic(architecture.render), _has_architecture,
         "Needs --monitor with monitor.architecture."),
    View("Layers", _on_ic(layers.render), _has_layers,
         "Needs --monitor with monitor.layers: true."),
    View("Grad-CAM", _on_ic(explain.render), _has_gradcam,
         "Needs --monitor with monitor.gradcam: 16.", per_epoch=True),
    View("Embeddings", _on_ic(embeddings.render), lambda rc: _epoch_has(rc, "embeddings"),
         "Needs --monitor with monitor.embeddings: true; not every epoch keeps them.", per_epoch=True),
    View("Dynamics", _on_ic(dynamics.render), _has_dynamics,
         "Needs --monitor and at least two inspected epochs.", per_epoch=True),
]


def render(rc: RunCtx) -> None:
    draw_views(rc, TAB, VIEWS)
