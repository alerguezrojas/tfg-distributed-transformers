"""Renders the real Streamlit app (AppTest) on a synthetic logs/ tree.

Three runs from the same session: a BigEarthNet run whose epoch CSV predates
``val_auc`` (and has no events stream) and two MedMNIST runs (seeds 42 and 43) that log it. Every
page must render without exceptions with either run active, the Run page must lead with each
run's own metric, the Runs filters must narrow the table and a row must open its run. A page is
chosen the way the older direct links did, with ``?tab=``.
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "src" / "web" / "app.py")
PAGES = ["runs", "run", "launch", "compare", "predictor", "dataset"]
# The Run page has no title: it opens with the run selector.
PAGE_TITLES = {"runs": "## Runs", "launch": "## Launch", "compare": "## Compare", "predictor": "## Predictor",
               "dataset": "## Dataset"}

_BEN_TS, _MED_TS, _MED2_TS = "17102026_100000", "17102026_110000", "17102026_120000"
_CFG = ("2026-10-17 10:00:00 [INFO ] Configuración: modelo=vit_tiny_patch16_224 | "
        "batch=32/GPU (global=32) | epochs=3 | lr=0.0001 | precision=fp32 | loss=bce | "
        "train=500 | val=100{extra}\n")


def _write_run(folder: Path, ts: str, with_auc: bool, dataset_tag: str,
               auc=(0.71, 0.78, 0.76)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{ts}.log").write_text(_CFG.format(extra=dataset_tag), encoding="utf-8")
    df = pd.DataFrame({
        "epoch": [1, 2, 3],
        "train_loss": [0.30, 0.22, 0.18], "val_loss": [0.28, 0.24, 0.25],
        "train_f1": [0.20, 0.35, 0.45], "val_f1": [0.18, 0.30, 0.29],
        "train_acc": [0.80, 0.85, 0.88], "val_acc": [0.79, 0.83, 0.84],
        "val_prec": [0.30, 0.40, 0.41], "val_rec": [0.15, 0.25, 0.24],
        "epoch_time_s": [12.0, 11.5, 11.8],
    })
    if with_auc:
        df["val_auc"] = list(auc)
    df.to_csv(folder / f"epoch_metrics_{ts}.csv", index=False)
    old = time.time() - 3600           # written long ago: a run that is over, not one in progress
    for f in folder.glob(f"*{ts}*"):
        os.utime(f, (old, old))


@pytest.fixture(scope="module")
def fake_root(tmp_path_factory):
    import streamlit as st
    from src.web.ui import helpers

    root = tmp_path_factory.mktemp("webroot")
    _write_run(root / "logs/local/single/vit_tiny_patch16_224", _BEN_TS, False, "")
    _write_run(root / "logs/local/medmnist_chest/single/vit_tiny_patch16_224", _MED_TS, True,
               " | dataset=medmnist_chest | seed=42")
    _write_run(root / "logs/local/medmnist_chest/single/vit_tiny_patch16_224", _MED2_TS, True,
               " | dataset=medmnist_chest | seed=43", auc=(0.73, 0.82, 0.80))
    for folder, ts, agg in (("logs/local/single/vit_tiny_patch16_224", _BEN_TS, "f1_t05=0.31"),
                            ("logs/local/medmnist_chest/single/vit_tiny_patch16_224", _MED_TS,
                             "f1_t05=0.2,auc=0.91")):
        (root / folder / f"test_{ts}.csv").write_text(
            "class_idx,class_name,f1,precision,recall\n0,a,0.5,0.5,0.5\n\n"
            f"# aggregate,loss=0.2,{agg}\n", encoding="utf-8")
    old = helpers.ROOT
    helpers.ROOT = root          # _get_runs / _get_benchmark_csvs read it at call time
    st.cache_data.clear()
    yield root
    helpers.ROOT = old
    st.cache_data.clear()


@pytest.fixture(scope="module")
def labels(fake_root):
    from src.web.run_registry import discover_runs
    by_ts = {r.timestamp: r.label for r in discover_runs(fake_root)}
    return {"bigearthnet": by_ts[_BEN_TS], "medmnist": by_ts[_MED_TS],
            "medmnist2": by_ts[_MED2_TS]}


def _run_app(page: str, run_label: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["tab"] = page
    at.session_state["run_label"] = run_label
    at.run()
    return at


def _on_page(at: AppTest, page: str) -> bool:
    """Is ``page`` the one on screen? (the Run page is the one with the run selector)"""
    if page == "run":
        return any(s.key == "run_picker" for s in at.selectbox)
    return any(md.value == PAGE_TITLES[page] for md in at.markdown)


def _metric_labels(at: AppTest) -> list[str]:
    return [m.label for m in at.metric]


def _table(at: AppTest):
    return next(d.value for d in at.dataframe if "Summary" in d.value.columns)


@pytest.mark.parametrize("dataset", ["medmnist", "bigearthnet"])
@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(labels, page, dataset):
    at = _run_app(page, labels[dataset])
    assert not at.exception, [e.value for e in at.exception]
    assert _on_page(at, page), f"{page} did not render"


def test_run_page_leads_with_the_runs_own_metric(labels):
    med = _run_app("run", labels["medmnist"])
    assert _metric_labels(med)[:2] == ["Best val AUC (epoch 2)", "Test AUC"]   # MedMNIST: AUC
    assert next(m.value for m in med.metric if m.label == "Test AUC") == "0.910"

    ben = _run_app("run", labels["bigearthnet"])          # no events, no AUC in its epoch table
    assert _metric_labels(ben)[0] == "Best val F1 (epoch 2)"
    assert next(m.value for m in ben.metric if m.label == "Test F1") == "0.310"


def test_run_page_states_the_verdict_with_a_dot_and_text(labels):
    at = _run_app("run", labels["bigearthnet"])
    line = next(m.value for m in at.markdown if m.value.startswith("<span class='pv-status'>"))
    assert "Finished in" in line and "Best val F1" in line
    assert not at.success and not at.info          # no loud callouts for the verdict


def test_run_page_without_events_opens_on_the_curves(labels):
    at = _run_app("run", labels["bigearthnet"])
    assert not at.exception
    progress = at.segmented_control(key=f"run_Progress_{_BEN_TS}")
    assert progress.value == "Curves"
    assert progress.options[-1].startswith("System") and progress.options[-1].endswith("(no data)")


def test_run_page_segmented_control_puts_views_without_data_last(labels):
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["tab"] = "run"
    at.session_state["run_label"] = labels["bigearthnet"]
    at.session_state["run_tab"] = "Errors"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    control = at.segmented_control(key=f"run_Errors_{_BEN_TS}")
    assert all(o.endswith("(no data)") for o in control.options)      # no monitor, no confusion
    control.set_value("Calibration").run()
    assert not at.exception
    assert any(c.value == "Needs --monitor." for c in at.caption)


def test_run_page_only_computes_the_open_tab(labels):
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["tab"] = "run"
    at.session_state["run_label"] = labels["bigearthnet"]
    at.session_state["run_tab"] = "Details"
    at.run()
    assert not at.exception
    keys = {s.key for s in at.segmented_control}
    assert f"run_Details_{_BEN_TS}" in keys and f"run_Progress_{_BEN_TS}" not in keys


def test_compare_aggregates_seeds_of_one_dataset(labels):
    at = _run_app("compare", labels["medmnist"])
    assert not at.exception
    summary = at.dataframe[0].value       # default selection = both MedMNIST runs, one group
    assert len(summary) == 1               # the two seeds are aggregated into one row
    row = summary.iloc[0]
    assert row["Seeds"] == "42, 43" and "×2" in row["Run"]
    assert "±" in row["Best val AUC"]      # mean ± std over the seeds
    assert row["Best val AUC"] == "0.800 ± 0.028"   # mean ± std of 0.78 and 0.82
    overlay = next(m for m in at.multiselect if m.label == "Metrics")
    assert overlay.options[0] == "val_auc"            # the main metric leads
    at.toggle(key="compare_aggregate").set_value(False).run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 2            # one row per run again


def test_runs_page_lists_every_run_with_its_verdict(labels):
    at = _run_app("runs", labels["bigearthnet"])
    table = _table(at)
    assert len(table) == 3 and set(table["Dataset"]) == {"bigearthnet", "medmnist_chest"}
    ben = table[table["Dataset"] == "bigearthnet"].iloc[0]
    assert ben["Status"] == "● Finished" and ben["Metric"] == "F1"
    assert ben["Best val"] == "0.300" and ben["Test"] == "0.310"
    assert ben["Summary"] == ""            # a finished run says it all in the other columns
    assert any(c.value == "3 of 3 runs" for c in at.caption)
    assert any(c.value == "No run in progress." for c in at.caption)


def test_runs_page_lists_test_results_by_dataset(labels):
    at = _run_app("runs", labels["bigearthnet"])
    text = next(c.value for c in at.caption if c.value.startswith("Best test result"))
    assert "**BigEarthNet** F1 0.310" in text
    assert "**medmnist_chest** AUC 0.910" in text


def test_dataset_filter_narrows_the_table(labels):
    at = _run_app("runs", labels["bigearthnet"])
    ds = at.selectbox(key="run_dataset_filter")
    assert ds.options == ["All", "bigearthnet", "medmnist_chest"]
    ds.set_value("medmnist_chest").run()
    assert not at.exception
    assert set(_table(at)["Dataset"]) == {"medmnist_chest"} and len(_table(at)) == 2
    assert any(c.value == "2 of 3 runs" for c in at.caption)


def test_search_filters_the_table(labels):
    at = _run_app("runs", labels["medmnist"])
    at.text_input(key="run_search").set_value("seed 43").run()
    assert not at.exception
    assert len(_table(at)) == 1 and any(c.value == "1 of 3 runs" for c in at.caption)
    at.text_input(key="run_search").set_value("no-such-run").run()
    assert any("No run matches" in i.value for i in at.info)


def test_selecting_a_row_opens_that_run(labels):
    from src.web.run_registry import discover_runs
    from src.web.tabs.runs import table_key
    from src.web.ui import helpers
    at = _run_app("runs", labels["bigearthnet"])
    shown = discover_runs(helpers.ROOT)
    assert at.session_state["run_label"] == labels["bigearthnet"]
    at.session_state[table_key(shown)] = {"selection": {"rows": [0], "columns": []}}
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["run_label"] == shown[0].label      # the newest run, row 0
    assert _on_page(at, "run")


def test_run_page_follows_the_active_run_and_the_selector_changes_it(labels):
    at = _run_app("run", labels["medmnist"])
    assert at.selectbox(key="run_picker").value == labels["medmnist"]
    at.selectbox(key="run_picker").set_value(labels["medmnist2"]).run()
    assert not at.exception
    assert at.session_state["run_label"] == labels["medmnist2"]
    at.session_state["run_label"] = labels["bigearthnet"]       # changed outside the widget
    at.run()
    assert at.selectbox(key="run_picker").value == labels["bigearthnet"]


@pytest.mark.parametrize("tab,page", [("overview", "runs"), ("live", "run"), ("inspector", "run"),
                                      ("run", "run"), ("compare", "compare"),
                                      ("benchmark", "predictor"), ("data", "dataset"), ("launch", "launch"),
                                      ("predictor", "predictor"), ("dataset", "dataset")])
def test_older_direct_links_open_the_right_page(labels, tab, page):
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["run"] = _MED2_TS
    at.query_params["tab"] = tab
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["run_label"] == labels["medmnist2"]
    assert _on_page(at, page)
    assert at.query_params["run"] == _MED2_TS          # the URL keeps pointing at the run


def test_stale_link_falls_back_to_the_runs_page(labels):
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["run"] = "00000000_000000"
    at.query_params["tab"] = "nonsense"
    at.run()
    assert not at.exception
    assert _on_page(at, "runs")


def test_navigation_has_the_pages_in_order_and_no_sidebar_widgets(labels):
    at = _run_app("runs", labels["bigearthnet"])
    assert len(at.sidebar) == 0                      # filters and the run selector left the sidebar
    source = Path(APP).read_text(encoding="utf-8")
    order = [source.index(f'"{key}": (') for key in ("runs", "run", "launch", "compare",
                                                      "predictor", "dataset")]
    assert order == sorted(order)
    assert 'position="top"' in source and "option_menu" not in source


def test_launch_button_on_runs_goes_to_the_launch_page(labels):
    at = _run_app("runs", labels["bigearthnet"])
    at.button(key="runs_launch").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert _on_page(at, "launch")


def test_estimate_tab_lets_you_pick_the_resolution_of_a_table_model(labels):
    at = _run_app("predictor", labels["bigearthnet"])
    assert not at.exception
    at.number_input(key="predict_table_img_size").set_value(512).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Profiled at 512 px" in c.value for c in at.caption)


def test_predictor_opens_with_the_answer_and_the_record_on_that_gpu(labels):
    at = _run_app("predictor", labels["medmnist"])
    assert not at.exception, [e.value for e in at.exception]
    line = next(m.value for m in at.markdown if m.value.startswith("**vit_base on T4: "))
    assert " per epoch, " in line and " GB per GPU, " in line and line.endswith(" kWh.**")
    assert any(c.value.startswith("No real run on Tesla T4") for c in at.caption)  # synthetic logs
    assert at.segmented_control(key="predictor_view").value == "Formulas"


def test_predictor_changes_the_answer_with_the_configuration(labels):
    at = _run_app("predictor", labels["medmnist"])
    first = next(m.value for m in at.markdown if m.value.startswith("**vit_base on T4: "))
    at.selectbox(key="predict_strategy").set_value("ddp").run()
    assert not at.exception, [e.value for e in at.exception]
    second = next(m.value for m in at.markdown if m.value.startswith("**vit_base on 2 x T4 (ddp): "))
    assert first != second


@pytest.mark.parametrize("view", ["Quality", "Scaling and cost", "Benchmark"])
def test_predictor_views_render_behind_the_segmented_control(labels, view):
    at = _run_app("predictor", labels["medmnist"])
    at.segmented_control(key="predictor_view").set_value(view).run()
    assert not at.exception, [e.value for e in at.exception]


def test_validate_tab_lists_the_estimate_of_each_run_without_benchmarks(labels):
    at = _run_app("predictor", labels["medmnist"])
    at.segmented_control(key="predictor_view").set_value("Against real runs").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(md.value == "##### Analytic estimate and measured epoch time" for md in at.markdown)
    table = next(d.value for d in at.dataframe if "Predicted (s/epoch)" in d.value.columns)
    assert "Notes" in table.columns                  # says why a run has no estimate
