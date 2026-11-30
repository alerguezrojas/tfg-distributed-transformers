"""Design system of the web: colours, chart rules, theme/TOML coherence and Compare tables."""
import os
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import plotly.graph_objects as go

from src.web import compare_tables as ct
from src.web.run_meta import F1
from src.web.run_status import run_state
from src.web.seed_agg import Series
from src.web.ui import theme
from src.web.ui.charts import bounded_range, epoch_axis, style_figure

ROOT = Path(__file__).resolve().parents[2]


def test_categorical_palette_matches_the_streamlit_theme():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    assert [c.upper() for c in cfg["theme"]["chartCategoricalColors"]] == \
        [c.upper() for c in theme.CATEGORICAL]


def test_server_listens_only_on_localhost_with_xsrf_on():
    # The web can launch training runs (docs/web_producto.md): never on an open port.
    server = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())["server"]
    assert server["address"] == "127.0.0.1"
    assert server.get("enableXsrfProtection", True) is True


def test_run_color_is_stable_and_follows_order_of_appearance():
    reg: dict[str, int] = {}
    a = theme.assign_run_color(reg, "run_a")
    b = theme.assign_run_color(reg, "run_b")
    assert a == theme.CATEGORICAL[0]
    assert b == theme.CATEGORICAL[1]
    assert theme.assign_run_color(reg, "run_a") == a          # same run, same colour
    for i in range(len(theme.CATEGORICAL)):                    # the palette cycles
        theme.assign_run_color(reg, f"x{i}")
    assert theme.assign_run_color(reg, "x9") in theme.CATEGORICAL


def test_split_colors_are_fixed_by_trace_name():
    fig = go.Figure([go.Scatter(x=[1, 2], y=[1, 2], name="Train"),
                     go.Scatter(x=[1, 2], y=[2, 3], name="Val"),
                     go.Scatter(x=[1, 2], y=[2, 3], name="Val F1")])
    style_figure(fig)
    assert fig.data[0].line.color == theme.SPLIT_COLORS["train"]
    assert fig.data[1].line.color == theme.SPLIT_COLORS["val"]
    assert fig.data[2].line.color is None                      # not a split
    assert theme.split_color("Validation") == theme.SPLIT_COLORS["val"]


def test_epoch_axis_is_integer_and_padded():
    ax = epoch_axis([1, 2])
    assert ax["dtick"] == 1
    assert ax["tickformat"] == "d"
    assert ax["range"] == [0.5, 2.5]
    assert epoch_axis(range(1, 101))["dtick"] > 1
    fig = go.Figure(go.Scatter(x=[1, 2], y=[0.5, 0.6], name="Val"))
    fig.update_layout(xaxis_title="Epoch", yaxis_title="F1")
    style_figure(fig)
    assert fig.layout.xaxis.dtick == 1
    assert list(fig.layout.xaxis.range) == [0.5, 2.5]


def test_bounded_metrics_never_pass_one_and_markers_show_on_short_series():
    rng = bounded_range([0.95, 0.99])
    assert rng[1] == pytest.approx(1.0)
    assert rng[0] > 0.8
    assert bounded_range([0.2, 0.4])[0] >= 0.0
    assert bounded_range([]) is None
    fig = go.Figure(go.Scatter(x=[1, 2], y=[0.7, 0.72], name="Val", mode="lines"))
    fig.update_layout(xaxis_title="Epoch", yaxis_title="AUC")
    style_figure(fig)
    assert fig.layout.yaxis.range[1] <= 1.0
    assert "markers" in fig.data[0].mode
    loss = go.Figure(go.Scatter(x=[1, 2], y=[1.4, 1.2], name="Val"))
    loss.update_layout(yaxis_title="Loss")
    style_figure(loss)
    assert loss.layout.yaxis.range is None                     # loss is not bounded


def test_hide_identical_columns_keeps_run_and_what_differs():
    df = pd.DataFrame({"Run": ["a", "b"], "Model": ["vit", "vit"], "LR": ["1e-4", "1e-3"]})
    assert list(ct.hide_identical_columns(df).columns) == ["Run", "LR"]
    assert list(ct.hide_identical_columns(df.iloc[:1]).columns) == ["Run", "Model", "LR"]
    same = df.assign(LR="1e-4")
    assert list(ct.hide_identical_columns(same).columns) == ["Run"]


def _series(label, f1, auc):
    run = SimpleNamespace(timestamp=label)
    df = pd.DataFrame({"epoch": [1, 2], "val_f1": f1, "val_auc": auc})
    return Series(label, [run], [df])


def test_metric_matrix_best_and_difference():
    s = [_series("a", [0.5, 0.6], [0.7, 0.8]), _series("b", [0.4, 0.7], [0.9, 0.85])]
    m = ct.metric_matrix(s, F1)
    assert list(m.index) == ["F1", "AUC"]
    assert m.loc["F1", "a"] == pytest.approx(0.6)
    assert m.loc["F1", "b"] == pytest.approx(0.7)
    assert ct.best_per_row(m) == {"F1": "b", "AUC": "b"}
    d = ct.difference_matrix(m, "a")
    assert d.loc["F1", "a"] == pytest.approx(0.0)
    assert d.loc["F1", "b"] == pytest.approx(0.1)
    assert ct.leading_number("0.721 ± 0.011") == 0.721


def test_run_state_from_events_and_log(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("x")
    old = time.time() - 3600
    os.utime(log, (old, old))
    assert run_state(SimpleNamespace(events_path=None, log_path=log)) == "completed"
    assert run_state(SimpleNamespace(events_path=None, log_path=log), now=old + 5) == "running"
    ev = tmp_path / "events.jsonl"
    ev.write_text('{"type": "run_end", "status": "failed", "v": 1}\n')
    assert run_state(SimpleNamespace(events_path=ev, log_path=log)) == "failed"
    ev.write_text('{"type": "heartbeat", "v": 1}\n')
    os.utime(ev, (old, old))
    assert run_state(SimpleNamespace(events_path=ev, log_path=log)) == "stalled"


def test_status_text_and_alert_html():
    assert theme.status_text("failed") == "● Failed"
    assert theme.style_status(theme.status_text("failed")).startswith("color: #D1242F")
    assert theme.style_status("other") == ""
    html = theme.alert_html("critical", "GPU memory high", "Epoch 3, gpu0")
    assert "GPU memory high" in html
    assert "Epoch 3, gpu0" in html
    assert theme.BAD in html
