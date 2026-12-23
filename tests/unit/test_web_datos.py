"""Arreglos de la auditoría de datos de la web v2: lo que muestra la web se recalcula desde los
ficheros crudos de ``logs/`` (plan, estado, métrica rotulada, parámetros, posición de las capturas,
filas vacías y textos). Cada test falla sin su arreglo."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis import layer_study as ls
from src.run_manifest import read_log_markers
from src.views.architecture_view import complete_spec, diagnose, spec_of, stage_rows
from src.runs.inspector_data import layer_matrix
from src.runs.run_meta import resolve_meta
from src.runs.run_registry import RunInfo
from src.runs.run_status import finished_log_state, settle_state
from src.runs.run_summary import summarize

NOW = 1_800_000_000.0
_OLD = NOW - 7200


def _log(tmp_path: Path, *, planned=30, stopped_at=17, config=False, ts="27052026_210223") -> Path:
    lines = []
    if config:
        lines.append("2026-05-27 21:02:27 [INFO ] Configuración: modelo=vit | batch=8/GPU "
                     "| epochs=30 | lr=0.0001 | precision=amp | loss=bce | train=100 | val=10")
    if planned:
        lines.append(f"2026-05-27 21:02:27 [INFO ] Iniciando entrenamiento — {planned} epochs")
    lines += [f"2026-05-27 21:03:00 [INFO ] [Epoch {i:03d}/{planned or 30}] algo" for i in range(5)]
    if stopped_at:
        lines.append("2026-05-28 16:00:54 [INFO ] [Early stopping] Sin mejora en 10 epochs "
                     f"consecutivos. Parado en epoch {stopped_at}. Mejor Val F1: 0.6816")
    path = tmp_path / f"train_{ts}.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.utime(path, (_OLD, _OLD))
    return path


def _frame(n: int, col="val_f1") -> pd.DataFrame:
    return pd.DataFrame({"epoch": range(1, n + 1), "train_loss": [0.9] * n, "val_loss": [1.0] * n,
                         col: [0.4 + 0.01 * i for i in range(n)], "epoch_time": [60.0] * n})


def _run(log: Path, dataset="bigearthnet") -> RunInfo:
    run = RunInfo(timestamp="27052026_210223", log_path=log, trace_mode="simple",
                  dataset=dataset, model="vit_base_patch16_224")
    run.meta = resolve_meta(manifest=None, run_start=None, log_path=log, dataset=dataset)
    return run


# 1. BigEarthNet antiguos: el plan sale de "Iniciando entrenamiento" y del "[Early stopping]"

def test_log_markers_read_plan_and_early_stop(tmp_path):
    assert read_log_markers(_log(tmp_path)) == (30, 17)
    assert read_log_markers(_log(tmp_path, planned=None, stopped_at=None)) == (None, None)
    assert read_log_markers(tmp_path / "no.log") == (None, None)


def test_old_bigearthnet_run_without_config_line_keeps_its_plan(tmp_path):
    run = _run(_log(tmp_path))
    assert run.meta.epochs == 30 and run.meta.early_stop_epoch == 17
    s = summarize(run, _frame(17), None, None, NOW)
    assert (s.epochs_done, s.planned_epochs) == (17, 30)          # not "17/17"
    assert s.state == "early_stopped"
    assert "early stopped at epoch 17" in s.verdict.headline


def test_the_config_line_still_wins_over_the_log_markers(tmp_path):
    meta = _run(_log(tmp_path, config=True)).meta
    assert meta.epochs == 30 and meta.batch_size == 8 and meta.early_stop_epoch == 17


# 2 y 11. Estado sin eventos y "early stopped" con todas las épocas hechas

@pytest.mark.parametrize("status,done,planned,marker,expected", [
    ("completed", 12, 15, False, "early_stopped"),      # menos épocas que las planificadas
    ("completed", 15, 15, True, "completed"),           # la paciencia se agotó en la última
    ("early_stopped", 15, 15, True, "completed"),
    ("early_stopped", 10, 15, True, "early_stopped"),
    ("completed", 8, None, True, "early_stopped"),      # sin plan decide la línea del log
    ("completed", 8, None, False, "completed"),
    ("failed", 3, 15, True, "failed"),
    ("running", 3, 15, False, "running"),
])
def test_settle_state(status, done, planned, marker, expected):
    assert settle_state(status, done, planned, marker) == expected


def test_log_only_run_with_early_stopping_line_and_missing_epochs_is_early_stopped(tmp_path):
    log = _log(tmp_path, stopped_at=12)
    s = summarize(_run(log), _frame(12), None, None, NOW)
    assert s.state == "early_stopped" and "early stopped at epoch 12" in s.verdict.headline


def test_log_only_run_that_did_all_its_epochs_is_completed(tmp_path):
    log = _log(tmp_path, planned=15, stopped_at=15)
    s = summarize(_run(log), _frame(15), None, None, NOW)
    assert s.state == "completed" and "early stopped" not in s.verdict.headline


# Log sin marcas de final: early stopped solo con "[Early stopping]"; si no, interrumpido

def _cut_log(tmp_path, *, finished=False, stopped_at=None):
    log = _log(tmp_path, planned=5, stopped_at=stopped_at, ts="27052026_211432")
    if finished:
        with log.open("a") as f:
            f.write("2026-05-28 [INFO ] Entrenamiento completado — mejor Val F1: 0.6\n")
    return log


def test_log_cut_before_the_end_is_interrupted_not_early_stopped(tmp_path):
    s = summarize(_run(_cut_log(tmp_path)), _frame(4), None, None, NOW)
    assert s.state == "interrupted" and (s.epochs_done, s.planned_epochs) == (4, 5)
    assert "interrupted after 4 epochs" in s.verdict.headline
    assert "early stopped" not in s.verdict.headline


def test_log_with_early_stopping_line_or_completion_line_keeps_its_state(tmp_path):
    early = summarize(_run(_cut_log(tmp_path, stopped_at=4)), _frame(4), None, None, NOW)
    assert early.state == "early_stopped"
    done = summarize(_run(_cut_log(tmp_path, finished=True)), _frame(4), None, None, NOW)
    assert done.state == "completed"


@pytest.mark.parametrize("marker,finished,expected", [
    (False, False, "interrupted"), (True, False, "early_stopped"),
    (False, True, "completed")])
def test_settle_state_of_a_log_only_run(marker, finished, expected):
    assert settle_state("completed", 4, 5, marker, log_only=True,
                        finished_marker=finished) == expected
    assert settle_state("completed", 5, 5, False, log_only=True) == "completed"


# 4. Parámetros de los tokens

def _spec(table_params, total):
    rows = [{"stage": "Patch embedding", "operator": "Conv", "shape": "", "blocks": None,
             "params": 100, "ids": []},
            {"stage": "Tokens", "operator": "class token", "shape": "", "blocks": None,
             "params": table_params, "ids": []},
            {"stage": "Head", "operator": "Linear", "shape": "", "blocks": None,
             "params": 50, "ids": []}]
    nodes = [{"key": "tokens", "params": table_params}]
    return {"family": "vit", "table": rows, "nodes": nodes, "params": total}


def test_old_spec_with_zero_token_params_adds_up_to_the_total():
    spec = _spec(0, 1_000_150)
    rows = stage_rows(spec)
    assert rows[1]["Parameters"] == "1.00 M"
    done = complete_spec(spec)
    assert sum(r["params"] for r in done["table"]) == 1_000_150
    assert done["nodes"][0]["params"] == 1_000_000


def test_old_spec_separates_the_final_norm_from_the_tokens():
    spec = _spec(0, 1_000_150 + 1536)
    spec["nodes"].append({"key": "norm", "kind": "norm", "params": 1536, "lines": ["LayerNorm"]})
    rows = {r["Stage"]: r["Parameters"] for r in stage_rows(spec)}
    assert rows["Tokens"] == "1.00 M" and rows["Final norm"] == "1.5 k" and "Other" not in rows
    done = complete_spec(spec)
    assert [r["stage"] for r in done["table"]][-2:] == ["Final norm", "Head"]
    assert done["nodes"][0]["params"] == 1_000_000
    assert spec["table"][1]["params"] == 0                      # a copy: the input is untouched


def test_a_spec_that_adds_up_is_untouched_and_a_remainder_without_tokens_gets_a_row():
    spec = _spec(900, 1050)
    assert complete_spec(spec) is spec
    no_tokens = {**_spec(0, 160), "table": [_spec(0, 0)["table"][0], _spec(0, 0)["table"][2]]}
    rows = stage_rows(no_tokens)
    assert rows[-1]["Stage"] == "Other" and rows[-1]["Parameters"] == "10"
    assert spec_of({"spec": _spec(0, 1_000_150)})["table"][1]["params"] == 1_000_000


def test_vit_spec_counts_the_token_parameters():
    torch = pytest.importorskip("torch")
    from src.models.arch_spec import arch_spec
    from src.models.vit import TimmClassifier
    model = TimmClassifier("vit_tiny_patch16_224", num_classes=3, pretrained=False, img_size=32)
    spec = arch_spec(model, 32)
    b = model.backbone
    tokens = b.cls_token.numel() + b.pos_embed.numel()
    row = next(r for r in spec["table"] if r["stage"] == "Tokens")
    node = next(n for n in spec["nodes"] if n["key"] == "tokens")
    assert row["params"] == node["params"] == tokens > 0
    assert sum(r["params"] for r in spec["table"]) == spec["params"]       # the table adds up
    assert torch.is_tensor(b.cls_token)


# 5. Posición de las capturas dentro de su época

def test_last_capture_of_an_epoch_stays_inside_it():
    events = [{"epoch": e, "batch": b, "groups": [{"name": "a", "grad_norm": 1.0}]}
              for e in (1, 2) for b in (5, 10)]
    x, _, _ = layer_matrix(events, "grad_norm", {1: 10, 2: 10})
    assert [int(np.floor(v)) + 1 for v in x] == [1, 1, 2, 2]     # the label the heatmap prints
    assert x[1] < 1.0 and x[0] == pytest.approx(0.4)


# 6/7. Textos y formato

def test_fmt_fixed_never_rounds_a_near_one_to_one_nor_shows_negative_zero():
    assert ls.fmt_fixed(0.997) == "0.997" and ls.fmt_fixed(1.0) == "1.00"
    assert ls.fmt_fixed(0.93) == "0.93" and ls.fmt_fixed(-0.001) == "0.00"
    assert ls.fmt_fixed(-0.001, signed=True) == "0.00" and ls.fmt_fixed(0.2, signed=True) == "+0.20"


def test_readings_say_where_they_come_from_and_drop_the_backbone_prefix():
    events = [{"type": "activations", "epoch": 1, "batch": 1, "modules": [
        {"id": "backbone.blocks.0", "eff_rank_frac": 0.4}], "attention": []},
        {"type": "activations", "epoch": 2, "batch": 1, "modules": [
            {"id": "backbone.blocks.0", "eff_rank_frac": 0.4}], "attention": []}]
    msgs = [r.message for r in ls.readings(events)]
    assert any("last epoch (median of its captures)" in m and "blocks.0" in m
               and "backbone." not in m for m in msgs)


def _acts(grad_first, grad_last):
    blocks = [{"id": "backbone.blocks.0", "grad_rms": grad_first},
              {"id": "backbone.blocks.1", "grad_rms": grad_last}]
    arch = {"nodes": [{"id": b["id"], "kind": "block"} for b in blocks]}
    return arch, {"modules": blocks}


def test_a_tenfold_gradient_gap_is_not_called_similar():
    arch, act = _acts(1.0, 0.098)           # last/first = 0.098 as in the ResNet of the audit
    found = dict((lv, m) for lv, m in diagnose(arch, act))
    assert "info" in found and "similar size" not in " ".join(found.values())
    assert "two orders of magnitude" in found["info"]
    arch, act = _acts(1.0, 0.5)
    assert diagnose(arch, act)[0][0] == "ok" and "within 10" in diagnose(arch, act)[0][1]
    arch, act = _acts(1.0, 0.001)
    assert diagnose(arch, act)[0][0] == "warn"


def test_figure_tooltip_names_the_geometric_mean_on_a_log_scale():
    from src.views.arch_figure import _Painter
    log = _Painter({"a": 1.0, "b": 100.0}, True, 0.0, 2.0)
    assert "geometric mean of 2 modules" in log.fill(["a", "b"], "blocks")[2]
    lin = _Painter({"a": 1.0, "b": 3.0}, False, 0.0, 4.0)
    assert "(mean of 2 modules)" in lin.fill(["a", "b"], "blocks")[2]


@pytest.mark.parametrize("status, log_only, finished, expected", [
    ("running", True, True, "completed"),     # fresh clone: new mtime, but the log says it ended
    ("running", True, False, "running"),      # still being written
    ("running", False, True, "running"),      # events decide for runs that have them
    ("stalled", True, True, "stalled"),
])
def test_a_finished_log_only_run_is_not_running_after_a_fresh_clone(status, log_only, finished, expected):
    assert finished_log_state(status, log_only=log_only, finished_marker=finished) == expected


def test_a_just_copied_finished_log_reads_completed_and_an_unfinished_one_running(tmp_path):
    import time
    now = time.time()                                   # the log was written a moment ago
    done = summarize(_run(_cut_log(_dir(tmp_path, "a"), finished=True)), _frame(4), None, None, now)
    assert done.state == "completed"
    live = summarize(_run(_cut_log(_dir(tmp_path, "b"))), _frame(4), None, None, now)
    assert live.state == "running"


def _dir(base, name):
    path = base / name
    path.mkdir()
    return path
