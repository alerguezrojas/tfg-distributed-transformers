"""Tab render module — see src/web/app.py for the orchestrator."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.web.dataset_stats import (
    CLASS_NAMES, SPLIT_SIZES, class_distribution_approximate,
)

_BEST = "Best val"
_CURVE = "Val curve"
_BEST_EPOCH = "Best epoch"
_EVAL_ENERGY = "Eval energy (Wh)"
_NO_VALUE = "-"

from src.web.ui.charts import (
    COLORS, _show, _dl_csv, _base_layout, _CLASS_GROUPS,
)
from src.web.data_paths import NOT_AVAILABLE
from src.web.run_registry import _DEFAULT_DATASET
from src.web.run_select import gpu_count, best_test_by_dataset
from src.web.ui import dataset_panels, theme
from src.web.run_status import run_state
from src.web.ui.context import DashboardContext
from src.web.ui.helpers import (
    _bigearthnet_paths, _load_df, _load_test_aggregate, _get_benchmark_csvs,
    _load_class_distribution, _class_gallery,
    _safe_max, _safe_val_at_best, _dur_str,
    _run_metric, _scope_dataset, _scope_run, _loss_label, _fmt_span,
)


def render(ctx: DashboardContext) -> None:
    runs = ctx.runs
    selected_run = ctx.selected_run
    st.markdown("## Overview")

    # The dataset the dataset-specific panels are about: the sidebar filter, else the
    # active run's. Metrics are never mixed across datasets: each run is read with ITS
    # main metric (QWK for PANDA, AUC for MedMNIST, F1 for BigEarthNet).
    scope = _scope_dataset(selected_run)
    scope_run = _scope_run(runs, selected_run, scope)

    # ── One pass over the runs (stats + per-run main-metric curve + epoch time) ──
    best_by_ds: dict[str, tuple] = {}     # dataset → (metric, value, label)
    scope_epoch_s: list[float] = []       # mean epoch time of each run of the scope dataset
    total_gpu_h = 0.0
    total_energy_wh = 0.0
    benchmark_csvs_home = _get_benchmark_csvs()
    curve_by_label: dict[str, list[float]] = {}
    gpu_secs_by_env: dict[str, float] = {}     # total GPU seconds per environment

    gpus_unknown = 0                      # runs whose log does not say how many GPUs they used
    for r in runs:
        try:
            df_r = _load_df(str(r.log_path),
                            str(r.epoch_csv_path) if r.epoch_csv_path else None)
            metric = _run_metric(r, df_r)
            if not df_r.empty and metric.column in df_r.columns:
                curve_by_label[r.label] = df_r[metric.column].dropna().round(4).tolist()
                run_best = _safe_max(df_r[metric.column])
                if not pd.isna(run_best) and (
                        r.dataset not in best_by_ds or run_best > best_by_ds[r.dataset][1]):
                    best_by_ds[r.dataset] = (metric, run_best, r.label)
            if not df_r.empty and "epoch_time" in df_r.columns and df_r["epoch_time"].notna().any():
                n_gpus = gpu_count(r)
                gpus_unknown += n_gpus is None
                # GPU time = wall time x GPUs; a run with an unknown count is counted once.
                secs = float(df_r["epoch_time"].dropna().sum()) * (n_gpus or 1)
                total_gpu_h += secs / 3600
                gpu_secs_by_env[r.env] = gpu_secs_by_env.get(r.env, 0.0) + secs
                if r.dataset == scope:
                    scope_epoch_s.append(float(df_r["epoch_time"].dropna().mean()))
            for _c in ("energy_train_wh", "energy_eval_wh"):
                if _c in df_r.columns and df_r[_c].notna().any():
                    total_energy_wh += float(df_r[_c].dropna().sum())
        except Exception:
            pass

    n_models = len({r.model for r in runs if r.model})
    n_envs = len({r.env for r in runs})
    n_scope = sum(1 for r in runs if r.dataset == scope)
    best_scope = best_by_ds.get(scope)

    # ── Compact KPI strip (one dense row) ───────────────────────────────────────
    theme.kpi_strip([
        ("Runs" if n_scope == len(runs) else "Runs in scope",
         f"{n_scope} of {len(runs)}" if scope and n_scope != len(runs) else str(len(runs))),
        (f"Best val {best_scope[0].name}" if best_scope else "Best val metric",
         f"{best_scope[1]:.3f}" if best_scope else _NO_VALUE),
        ("Fastest epoch", _fmt_span(min(scope_epoch_s)) if scope_epoch_s else _NO_VALUE),
        ("GPU time", f"{total_gpu_h:.0f} h"),
        ("Energy", f"{total_energy_wh:.0f} Wh" if total_energy_wh else _NO_VALUE),
        ("Models", str(n_models)),
        ("Environments", str(n_envs)),
        ("Benchmarks", str(len(benchmark_csvs_home))),
    ])
    notes = []
    if scope:
        notes.append(f"Scope: {scope}")
    if gpus_unknown:
        notes.append(f"{gpus_unknown} {'run' if gpus_unknown == 1 else 'runs'} without a recorded GPU count counted with one GPU")
    if notes:
        st.caption(". ".join(notes) + ".")

    # ── Row 1: GPU time + two panels about the dataset of the scope. BigEarthNet has
    #          its own (split pie, class-imbalance treemap); any other dataset gets the
    #          generic ones built from the run's logs ──────────────────────────────
    is_ben = scope == _DEFAULT_DATASET
    paths = _bigearthnet_paths()
    meta, root = paths.metadata, paths.root

    # Panels without data are left out and the grid closes up.
    panels = [("GPU time by environment (hours)", lambda: _time_by_env_bars(gpu_secs_by_env))]
    if is_ben:
        panels.append(("Dataset split", _split_pie))
        panels.append(("Class imbalance (tile area = patches)",
                       lambda: _class_treemap(_dataset_dist(meta))))
    else:
        if dataset_panels.has_class_mix(scope_run):
            panels.append((f"Class mix, {scope} validation set",
                           lambda: dataset_panels.class_mix(scope_run, key="ov_class_mix")))
        panels.append(("Best result per dataset", lambda: _best_by_dataset(best_by_ds, runs)))
    for col, (title, draw) in zip(st.columns(len(panels)), panels):
        with col, st.container(border=True):
            st.caption(title)
            draw()

    # ── Row 2: active-run card (with mini metric/loss curves) + sample images ───────
    show_examples = (_photo_ready(meta, root) if is_ben
                     else dataset_panels.has_examples(scope_run))
    a_left, a_right = st.columns([1.4, 1]) if show_examples else (st.container(), None)
    with a_left:
        with st.container(border=True):
            _df_active = pd.DataFrame()
            if selected_run is not None:
                try:
                    _df_active = _load_df(
                        str(selected_run.log_path),
                        str(selected_run.epoch_csv_path) if selected_run.epoch_csv_path else None)
                except Exception:
                    pass
            st.caption(f"Active run: {selected_run.label if selected_run else _NO_VALUE}")
            if selected_run is not None and not _df_active.empty and \
                    _run_metric(selected_run, _df_active).column in _df_active.columns:
                _run_highlight(_df_active, selected_run)
            else:
                st.info("No metrics for this run.")
    if a_right is not None:
        with a_right, st.container(border=True):
            if is_ben:
                st.caption("Sample Sentinel-2 patches (RGB proxy)")
                _photo_strip(meta, root)
            else:
                st.caption(f"Examples, {scope}")
                dataset_panels.example_strip(scope_run)

    # ── Held-out test results, one row per dataset ──────────────────────────────
    st.markdown("#### Test results")
    _test_by_dataset(runs)

    # ── All runs — selectable table (click a row → active run) ──────────────────
    st.markdown("#### All runs")
    st.caption("Select a row to make it the active run.")
    _all_runs_table(runs, curve_by_label)


def _test_by_dataset(runs) -> None:
    """Best held-out test result of each dataset (from `scripts/eval.py`), with the main
    metric of that dataset: datasets are never ranked against each other."""
    rows = best_test_by_dataset(
        runs, parse=lambda p: _load_test_aggregate(str(p)))
    if not rows:
        st.caption("No test results. Evaluate a run with `paravit eval`.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 height=min(38 + 35 * len(rows), 220),
                 column_config={
                     "Test": st.column_config.NumberColumn("Test", format="%.3f"),
                     "Run": st.column_config.TextColumn("Run", width="large"),
                     "Evaluated": st.column_config.NumberColumn("Evaluated runs", format="%d"),
                 })


def _best_by_dataset(best_by_ds: dict, runs) -> None:
    """Small table: for each dataset, its main metric and the best validation value."""
    rows = [{"Dataset": ds, "Runs": sum(1 for r in runs if r.dataset == ds),
             "Metric": m.name, "Best": round(v, 4)}
            for ds, (m, v, _lbl) in sorted(best_by_ds.items())]
    if not rows:
        st.info("No metrics yet.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 height=min(35 + 35 * len(rows), 320),
                 column_config={
                     "Runs": st.column_config.NumberColumn("Runs", format="%d", width="small"),
                     "Best": st.column_config.NumberColumn("Best val", format="%.3f", width="small"),
                 })


def _dataset_dist(meta):
    """Per-class train counts — from the parquet if mounted, else an approximation."""
    dist = _load_class_distribution(str(meta)) if meta else None
    if dist is None:
        dist = class_distribution_approximate()
    return dist


def _group_of(class_name: str):
    """(group name, colour) for a class name, via its index in CLASS_NAMES."""
    idx = CLASS_NAMES.index(class_name) if class_name in CLASS_NAMES else -1
    for gname, (idxs, color) in _CLASS_GROUPS.items():
        if idx in idxs:
            return gname, color
    return "Other", COLORS[0]


def _short_cls(name: str, n: int = 13) -> str:
    return name if len(name) <= n else name[:n - 1] + "…"


def _time_by_env_bars(gpu_secs_by_env: dict[str, float]) -> None:
    """Vertical bars of total GPU hours per environment — where the project's
    compute actually ran (local RTX 3060 Ti, Verode V100, Kaggle T4)."""
    if not gpu_secs_by_env:
        st.info("No timing data.")
        return
    items = sorted(gpu_secs_by_env.items(), key=lambda x: -x[1])
    envs = [e for e, _ in items]
    hrs = [s / 3600 for _, s in items]
    fig = go.Figure(go.Bar(
        x=[e.capitalize() for e in envs], y=hrs,
        marker={"color": theme.ACCENT, "line": {"width": 0}},
        text=[f"{h:.0f} h" for h in hrs], textposition="outside",
        hovertemplate="<b>%{x}</b><br>%{y:.1f} GPU hours<extra></extra>",
    ))
    fig.update_layout(**_base_layout(145), showlegend=False,
                      margin={"l": 10, "r": 10, "t": 20, "b": 10})
    fig.update_yaxes(visible=False)
    _show(fig, "ov_time_env_bars")


def _split_pie() -> None:
    """Pie of the dataset partition: train, val and test patch counts."""
    labels = ["Train", "Val", "Test"]
    vals = [SPLIT_SIZES["train"], SPLIT_SIZES["val"], SPLIT_SIZES["test"]]
    fig = go.Figure(go.Pie(
        labels=labels, values=vals, sort=False,
        marker={"colors": [theme.SPLIT_COLORS["train"], theme.SPLIT_COLORS["val"],
                                theme.SPLIT_COLORS["test"]],
                    "line": {"width": 1.5, "color": "white"}},
        textinfo="label+percent", textfont={"size": 11},
        hovertemplate="<b>%{label}</b><br>%{value:,} patches (%{percent})<extra></extra>",
    ))
    fig.update_layout(**_base_layout(145), showlegend=False,
                      margin={"l": 6, "r": 6, "t": 10, "b": 6})
    _show(fig, "ov_split_pie")


def _class_treemap(dist) -> None:
    """Treemap of the 19 classes (tile area = number of train patches): the imbalance that
    caps macro F1."""
    d = dist.sort_values("train_count", ascending=False)
    colors = [_group_of(c)[1] for c in d["class"]]
    fig = go.Figure(go.Treemap(
        labels=[_short_cls(c, 16) for c in d["class"]], parents=[""] * len(d),
        values=d["train_count"],
        marker={"colors": colors, "line": {"width": 1, "color": "white"}},
        texttemplate="%{label}", textfont={"size": 9}, customdata=list(d["class"]),
        hovertemplate="<b>%{customdata}</b><br>%{value:,} patches (%{percentRoot})<extra></extra>",
        tiling={"pad": 2},
    ))
    fig.update_layout(**_base_layout(145), margin={"t": 6, "l": 0, "r": 0, "b": 0})
    _show(fig, "ov_class_treemap")


def _photo_ready(meta, root) -> bool:
    """True when the BigEarthNet sample patches can be drawn (dataset mounted)."""
    if not (meta and root):
        return False
    try:
        return bool(_class_gallery(str(meta), str(root))[1])
    except Exception:
        return False


def _photo_strip(meta, root) -> None:
    """Real Sentinel-2 patches (RGB proxy), one per class: a small carousel paged
    5 at a time with previous and next buttons. Skipped when not mounted."""
    if not (meta and root):
        st.info(f"{NOT_AVAILABLE} Sample patches need the dataset.")
        return
    try:
        _avg, gallery = _class_gallery(str(meta), str(root))
    except Exception:
        gallery = []
    if not gallery:
        st.info("No sample patches available.")
        return

    per_page = 5
    n = len(gallery)
    pages = (n + per_page - 1) // per_page
    page = st.session_state.get("ov_photo_page", 0) % pages

    nav1, nav2, nav3 = st.columns([1, 5, 1])
    if nav1.button("Prev", key="ov_photo_prev", width="stretch"):
        st.session_state["ov_photo_page"] = (page - 1) % pages
        st.rerun()
    lo, hi = page * per_page, min(page * per_page + per_page, n)
    nav2.markdown(
        f"<div style='text-align:center;font-size:0.75rem;opacity:0.7;"
        f"padding-top:0.4rem'>Classes {lo + 1} to {hi} of {n}</div>",
        unsafe_allow_html=True)
    if nav3.button("Next", key="ov_photo_next", width="stretch"):
        st.session_state["ov_photo_page"] = (page + 1) % pages
        st.rerun()

    cols = st.columns(per_page, gap="small")   # fixed 5 columns → stable layout
    for col, (cls, cnt, pct, img, labels) in zip(cols, gallery[lo:hi]):
        col.image(img, width="stretch")
        title = ", ".join(labels).replace("'", "")
        col.markdown(
            f"<div title='{title}' style='font-size:0.6rem;line-height:1.05;"
            f"height:2.2rem;overflow:hidden'>{_short_cls(cls, 14)}</div>",
            unsafe_allow_html=True)


def _run_highlight(df: pd.DataFrame, run) -> None:
    """Metric strip, the two mini curves (main metric and loss) and a one-line verdict
    (card body). Names and values follow the run's own main metric and loss."""
    metric = _run_metric(run, df)
    best = _safe_max(df[metric.column])
    best_ep = _safe_val_at_best(df, metric.column, "epoch")
    dur = (_dur_str(df["epoch_time"].dropna().sum())
           if "epoch_time" in df.columns and df["epoch_time"].notna().any() else _NO_VALUE)
    thr = (_safe_max(df["f1_at_threshold"])
           if "f1_at_threshold" in df.columns and df["f1_at_threshold"].notna().any() else None)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Epochs", len(df))
    m2.metric(f"Best val {metric.name}", f"{best:.3f}" if not pd.isna(best) else _NO_VALUE)
    m3.metric(_BEST_EPOCH, int(best_ep) if best_ep is not None else _NO_VALUE)
    m4.metric("Duration", dur)
    if thr is not None and metric.key == "f1":
        st.caption(f"F1 at the optimal threshold: {thr:.3f}")

    cc1, cc2 = st.columns(2)
    with cc1:
        fig = go.Figure()
        train_col = f"train_{metric.key}"      # only F1 has a train-side value
        if train_col in df.columns:
            fig.add_trace(go.Scatter(x=df["epoch"], y=df[train_col], name="Train"))
        fig.add_trace(go.Scatter(x=df["epoch"], y=df[metric.column], name="Val"))
        fig.update_layout(**_base_layout(150, metric.long_name), xaxis_title="Epoch",
                          yaxis_title=metric.name)
        _show(fig, "hub_metric")
    with cc2:
        if "val_loss" in df.columns:
            fig = go.Figure()
            if "train_loss" in df.columns:
                fig.add_trace(go.Scatter(x=df["epoch"], y=df["train_loss"], name="Train"))
            fig.add_trace(go.Scatter(x=df["epoch"], y=df["val_loss"], name="Val"))
            fig.update_layout(**_base_layout(150, f"Loss ({_loss_label(run)})"),
                              xaxis_title="Epoch", yaxis_title="Loss")
            _show(fig, "hub_loss")

    # One-line summary: overfitting gap at the best epoch (in F1, the only train-side metric).
    if "train_f1" in df.columns and "val_f1" in df.columns and not pd.isna(best):
        ep_f1 = _safe_val_at_best(df, "val_f1", "epoch")
        f1_best = _safe_max(df["val_f1"])
        _tr = df.loc[df["epoch"] == ep_f1, "train_f1"] if ep_f1 is not None else []
        gap = float(_tr.iloc[0]) - float(f1_best) if len(_tr) else None
        note = " (overfitting)" if gap is not None and gap > 0.1 else ""
        gap_txt = f". Train-val F1 gap {gap:+.2f}{note}" if gap is not None else ""
        st.caption(f"Best val {metric.name} {best:.3f} at epoch "
                   f"{int(best_ep) if best_ep is not None else _NO_VALUE}{gap_txt}")


def _all_runs_table(runs, curve_by_label: dict[str, list[float]]) -> None:
    """Runs table with a wandb-style sparkline of each run's own main metric."""
    rows = []
    labels: list[str] = []          # RunInfo.label of each row (the key of the active run)
    for r in runs[:40]:
        try:
            df_r = _load_df(str(r.log_path),
                            str(r.epoch_csv_path) if r.epoch_csv_path else None)
            metric = _run_metric(r, df_r)
            if df_r.empty or metric.column not in df_r.columns:
                continue
            best = _safe_max(df_r[metric.column])
            if pd.isna(best):
                continue
            best_ep = _safe_val_at_best(df_r, metric.column, "epoch")
            dur_s = df_r["epoch_time"].dropna().sum() if "epoch_time" in df_r.columns else float("nan")
            energy_wh = (df_r["energy_eval_wh"].sum()
                         if "energy_eval_wh" in df_r.columns and df_r["energy_eval_wh"].notna().any()
                         else None)
            rows.append({
                "Status": theme.status_text(run_state(r)),
                "Started": r.started,
                "Run": r.short_name(),
                "Dataset": r.dataset,
                "Env": r.env,
                "Metric": metric.name,
                _CURVE: curve_by_label.get(r.label, []),
                _BEST: round(best, 4),
                "Epochs": len(df_r),
                _BEST_EPOCH: int(best_ep) if best_ep is not None else None,
                "Duration": _dur_str(dur_s) if not pd.isna(dur_s) else _NO_VALUE,
                _EVAL_ENERGY: round(energy_wh) if energy_wh else None,
            })
            labels.append(r.label)
        except Exception:
            pass

    if not rows:
        st.info("No runs with readable metrics.")
        return

    ov_df = pd.DataFrame(rows)
    # Bounded height: ~8 rows are visible, the rest scroll *inside* the table so
    # the page itself stays within one screen (no page scroll on the Overview).
    _table_h = min(38 + 35 * len(ov_df), 300)
    event = st.dataframe(
        ov_df.style.map(theme.style_status, subset=["Status"]),
        width="stretch", hide_index=True, height=_table_h,
        on_select="rerun", selection_mode="single-row", key="runs_table",
        column_config={
            "Status": st.column_config.TextColumn("Status", width="small"),
            "Started": st.column_config.TextColumn("Started", width="small"),
            "Run": st.column_config.TextColumn("Run", width="large"),
            "Dataset": st.column_config.TextColumn("Dataset", width="small"),
            "Env": st.column_config.TextColumn("Env", width="small"),
            "Metric": st.column_config.TextColumn("Metric", width="small"),
            _CURVE: st.column_config.LineChartColumn(
                _CURVE, y_min=0.0, y_max=1.0, width="small"),
            _BEST: st.column_config.NumberColumn(_BEST, format="%.3f", width="small"),
            "Epochs": st.column_config.NumberColumn("Epochs", format="%d", width="small"),
            _BEST_EPOCH: st.column_config.NumberColumn(_BEST_EPOCH, format="%d", width="small"),
            _EVAL_ENERGY: st.column_config.NumberColumn(_EVAL_ENERGY, format="%d"),
        },
    )
    # Clicking a row makes that run active across the whole dashboard. We act
    # only when the selected ROW changes (tracked in _last_table_row); otherwise
    # a stale table selection would override a run picked from the sidebar.
    sel = event.selection.rows if event and event.selection else []
    if sel:
        chosen = labels[sel[0]]
        if st.session_state.get("_last_table_row") != chosen:
            st.session_state["_last_table_row"] = chosen
            st.session_state["run_label"] = chosen
            st.rerun()
    _dl_csv(ov_df.drop(columns=[_CURVE]), "runs_summary.csv", "Download runs table")
