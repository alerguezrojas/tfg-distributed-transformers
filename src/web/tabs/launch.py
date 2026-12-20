"""Launch page: pick what to train, see the estimate and the checks, launch it and follow it.

The page only draws widgets; the logic (options, the ``JobSpec``, the estimate) is in
``src/web/launch_form.py`` and the processes are started by ``src/jobs`` as detached jobs, so
closing the browser or the web does not stop a training. No torch is imported here (the model
profile is loaded only when the estimate needs a model outside the curated table).
"""
from __future__ import annotations

import html
import shlex
import sys
import time
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from urllib.parse import urlencode

import streamlit as st

from src.jobs import hardware, preflight, runner
from src.jobs.spec import CONFIGS_DIR, OVERRIDE_KEYS, PRECISIONS, gpu_env
from src.performance_model import GPU_TABLE
from src.web import launch_form as lf
from src.web import run_estimate, run_select
from src.web.ui import theme
from src.web.ui.context import DashboardContext

_GREEN, _RED, _GREY = "#1A7F37", "#D1242F", "#59636E"
_DOUBLE_SUBMIT_S = 10.0
_LAST_LAUNCH = "launch_last_job"
_RECENT = "launch_recent"
_JOBS_SHOWN = 8
_TAIL_LINES = 25
_REFRESH_S = 5
_JOB_STATES = {runner.RUNNING: ("Running", "#0969DA"), runner.FINISHED: ("Finished", _GREEN),
               runner.FAILED: ("Failed", _RED), runner.UNKNOWN: ("Unknown", _GREY)}


# ── Small helpers ────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=32)
def _dataset_info(name: str) -> tuple[int, int] | None:
    """``(input channels, classes)`` of a dataset (imports the registry once, on demand)."""
    return run_estimate.dataset_input(name)


@st.cache_data(show_spinner=False, ttl=300)
def _config_sizes(path: str):
    """Split sizes the config points to (reads its metadata once per few minutes)."""
    return lf.sizes_from_config(CONFIGS_DIR.parent / path)


@st.cache_data(show_spinner=False, max_entries=64)
def _resolve(name: str, in_chans: int, num_classes: int, img_size: int):
    """Model card for the predictor (profiles the model only if it is not in the table)."""
    return run_estimate.resolve_spec(name, in_chans, num_classes, img_size)


def _dot(label: str, color: str) -> str:
    return f"<span class='pv-status'><i style='background:{color}'></i>{html.escape(label)}</span>"


def _command_text(spec) -> str:
    """The exact command, environment first, with ``python`` for this interpreter."""
    env = " ".join(f"{k}={v}" for k, v in gpu_env(spec.gpus).items())
    argv = ["python" if part == sys.executable else part for part in spec.command()]
    return (env + " " if env else "") + shlex.join(argv)


def _gb(mb: float) -> str:
    return f"{mb / 1024:.1f}"


def _run_link(runs, stamp: str | None) -> str | None:
    """Query string that opens the run of ``stamp``, or ``None`` if it is not listed yet."""
    # A job knows the stamp only: with a duplicated one, the newest run of that stamp.
    run = next((r for r in runs if r.run_id == stamp or r.timestamp == stamp), None) if stamp else None
    return "?" + urlencode(run_select.query_params_for(run, "run")) if run else None


# ── 1. Machine ───────────────────────────────────────────────────────────────────────

def _machine(gpus) -> None:
    st.markdown("### Machine")
    if not gpus:
        st.write("No NVIDIA GPU detected on this machine. You can still estimate, "
                 "and copy the command to run it elsewhere.")
    else:
        rows = [{"GPU": g.index, "Name": g.name,
                 "Memory": f"{_gb(g.memory_used_mb)} of {_gb(g.memory_total_mb)} GB",
                 "Used": 100.0 * g.memory_used_mb / max(1, g.memory_total_mb),
                 "Utilization": g.utilization_pct,
                 "Status": "Free" if lf.is_free(g) else
                           (f"In use, {len(g.processes)} process" +
                            ("es" if len(g.processes) != 1 else "") if g.processes else "In use")}
                for g in gpus]
        st.dataframe(rows, hide_index=True, width="stretch", column_config={
            "Used": st.column_config.ProgressColumn("Used", min_value=0, max_value=100,
                                                    format="%d%%"),
            "Utilization": st.column_config.NumberColumn("Utilization", format="%d%%")})
    machine = lf.active_machine()
    st.caption(f"Machine profile: {machine[0]} ({machine[1]})." if machine
               else "Machine profile: none, configs are used as written.")


# ── 2. What to train ─────────────────────────────────────────────────────────────────

def _custom_logging(strategy: str) -> lf.Logging:
    """The widgets of the "Custom" logging level; what a strategy cannot run is disabled."""
    c1, c2 = st.columns(2)
    with c1:
        can_monitor = lf.monitor_supported(strategy)
        monitor = st.checkbox("Monitor (system sampler)", key="launch_monitor",
                              disabled=not can_monitor,
                              help=None if can_monitor else
                              f"Not available in {strategy}: it reads weights on rank 0 only.")
        trace = st.selectbox("Trace", lf.trace_choices(strategy), key=f"launch_trace_{strategy}")
        layers = st.multiselect("Layers", lf.LAYERS, key="launch_layers")
    with c2:
        fn = st.multiselect("Function decorators", lf.FNS, key="launch_fn")
        can = lf.inspect_supported(strategy)
        inspect = st.multiselect("Inspect", lf.INSPECTS, key="launch_inspect", disabled=not can,
                                 help=None if can else f"Not available in {strategy}.")
    return lf.Logging(monitor and can_monitor, trace, tuple(layers), tuple(fn),
                      tuple(inspect) if can else ())


def _logging_widgets(strategy: str) -> lf.Logging:
    st.markdown("**Logging**")
    level = st.segmented_control("Logging", lf.LOGGING_LEVELS, default="Basic",
                                 key="launch_logging", label_visibility="collapsed") or "Basic"
    custom = _custom_logging(strategy) if level == "Custom" else None
    chosen = lf.logging_for_preset(level, strategy, custom)
    parts = [f"trace {chosen.trace}"]
    for label, value in (("monitor", chosen.monitor or None), ("layers", ", ".join(chosen.layers)),
                         ("fn", ", ".join(chosen.fn)), ("inspect", ", ".join(chosen.inspect))):
        if value:
            parts.append(label if value is True else f"{label} {value}")
    st.caption(", ".join(parts))
    return chosen


def _advanced(cfg, strategy: str) -> tuple[dict[str, str], int | None, int | None]:
    """The ``--set`` keys, the micro-batches of the pipeline and the image count of the estimate."""
    with st.expander("Advanced options"):
        st.caption("Each value replaces the config's own (the command gets --set key=value).")
        cols = st.columns(2)
        values = {}
        for i, key in enumerate(OVERRIDE_KEYS):
            values[key] = cols[i % 2].text_input(key, key=f"launch_set_{cfg.path}_{key}")
        micro = None
        if strategy == "pipeline":
            micro = st.number_input("Micro-batches", min_value=1, max_value=256, value=None,
                                    key="launch_micro", placeholder="Default of the strategy")
        n_train = st.number_input("Training images per epoch (for the estimate)", min_value=1,
                                  value=None, key=f"launch_ntrain_{cfg.path}",
                                  placeholder="From the config or its latest run")
    return lf.overrides_from(values), (int(micro) if micro else None), \
        (int(n_train) if n_train else None)


def _what_to_train(gpus, runs, configs):
    st.markdown("### What to train")
    options = lf.strategy_options(gpus)
    enabled = [o for o in options if o.enabled] or options          # no GPU: estimate everything
    left, right = st.columns(2)
    with left:
        cfg = st.selectbox("Config", configs, format_func=lambda c: c.label, key="launch_config")
        models = lf.frequent_models([r.model for r in runs], [c.model for c in configs])
        model_key = f"launch_model_{cfg.path}"
        if cfg.model and cfg.model not in models:
            models.append(cfg.model)
        model = st.selectbox("Model", models, index=models.index(cfg.model) if cfg.model in models
                             else None, accept_new_options=True, key=model_key,
                             help="Pick one or type a timm model name.")
        disabled = [f"{o.name}: {o.reason}" for o in options if not o.enabled]
        strategy = st.selectbox("Strategy", [o.name for o in enabled], key="launch_strategy",
                                help="Not available here. " + " ".join(disabled) if disabled else None)
        free = {g.index: g for g in gpus}
        chosen = st.multiselect(
            "GPUs", [g.index for g in gpus], default=lf.default_gpus(strategy, gpus),
            key=f"launch_gpus_{strategy}", disabled=not gpus,
            format_func=lambda i: f"{i}: {free[i].name}, {lf.free_gb_of(free[i]):.1f} GB free",
            help="Free GPUs are preselected." if gpus else "No GPU detected.")
    hetero = lf.hides_batch_and_precision(strategy)
    note = "Set per rank in the config for this strategy." if hetero else None
    with right:
        epochs = st.number_input("Epochs", min_value=1, max_value=1000, value=cfg.epochs,
                                 key=f"launch_epochs_{cfg.path}")
        batch = st.number_input("Batch size per GPU", min_value=1, max_value=4096,
                                value=cfg.batch_size, key=f"launch_batch_{cfg.path}",
                                disabled=hetero, help=note)
        precision = st.selectbox("Precision", PRECISIONS, index=PRECISIONS.index(lf.default_precision(cfg)),
                                 key=f"launch_precision_{cfg.path}", disabled=hetero, help=note)
        seed = st.number_input("Seed", min_value=0, value=cfg.seed, key=f"launch_seed_{cfg.path}",
                               placeholder="Config default")
    logging = _logging_widgets(strategy)
    overrides, micro, n_train_manual = _advanced(cfg, strategy)
    values = lf.FormValues(
        strategy=strategy, config=cfg.path, model=model, gpus=tuple(chosen),
        epochs=int(epochs) if epochs else None, batch_size=int(batch) if batch else None,
        precision=precision, seed=int(seed) if seed is not None else None, logging=logging,
        micro_batches=micro, overrides=overrides)
    return cfg, values, n_train_manual


# ── 3. Estimate ──────────────────────────────────────────────────────────────────────

def _estimate_target(gpus, values, spec):
    """``(GPU name, free GB or None, spec used for the count of GPUs)`` of the estimate."""
    if gpus:
        by_index = {g.index: g for g in gpus}
        gpu = by_index[values.gpus[0]] if values.gpus else gpus[0]
        return gpu.name, lf.free_gb_of(gpu), spec
    names = sorted(GPU_TABLE)
    name = st.selectbox("GPU to estimate for", names, index=names.index("Tesla T4"),
                        key="launch_est_gpu", help="No GPU detected: the estimate needs one.")
    n = 1
    if values.strategy in ("ddp", "fsdp", "model_parallel", "pipeline"):
        n = int(st.number_input("Number of GPUs", min_value=2, max_value=16, value=2,
                                key="launch_est_n"))
    return name, None, replace(spec, gpus=tuple(range(n)))


def _estimate(gpus, runs, cfg, values, spec, n_train_manual) -> lf.Estimate:
    st.markdown("### Estimate")
    gpu_name, free_gb, est_spec = _estimate_target(gpus, values, spec)
    size = _config_sizes(cfg.path) or lf.sizes_from_runs(runs, cfg.path)
    if n_train_manual:
        size = lf.DatasetSize(n_train_manual, None, "set by hand")
    n_train, n_val = (size.n_train, size.n_val) if size else (None, None)
    info = _dataset_info(cfg.dataset)
    img = lf.image_size(cfg, values.overrides)
    est = lf.estimate(
        est_spec, gpu_name=gpu_name, n_train=n_train, n_val=n_val,
        in_chans=info[0] if info else None, num_classes=info[1] if info else None,
        img_size=img, model_name=values.model, epochs=values.epochs,
        batch_size=values.batch_size or cfg.batch_size, free_gb=free_gb, resolve=_resolve,
        zero_optimizer=cfg.zero_optimizer, dataset=cfg.dataset)
    if est.skipped:
        st.write(f"No estimate. {est.skipped}" + (" Set them in Advanced options." if "training images" in est.skipped else ""))
        return est
    memory = (f"{est.vram_gb:.1f} of {est.free_gb:.1f} GB free" if est.free_gb is not None
              else f"{est.vram_gb:.1f} of {est.capacity_gb:.0f} GB")
    theme.kpi_strip([("Time per epoch", lf.format_duration(est.epoch_s)),
                     (f"Total, {values.epochs} epochs", lf.format_duration(est.total_s)),
                     ("Memory per GPU", memory),
                     ("Energy, whole run", f"{est.energy_wh:.0f} Wh")])
    st.caption(f"{est.gpu}, {est.n_gpus} GPU, {n_train:,} images ({size.source}). "
               f"Typical error: time {est.time_error}, memory {est.memory_error}.")
    if not est.calibrated:
        st.caption("Extrapolated from another GPU's fit." if "three" in est.basis else
                   "This precision uses the FLOPs-only model, which is not fitted.")
    advice = lf.memory_advice(est, values.precision or "fp32")
    if advice:
        st.warning(advice)
    if est.notes:
        with st.expander("Notes of the predictor"):
            for note in est.notes:
                st.write(note)
    return est


# ── 4. Checks ────────────────────────────────────────────────────────────────────────

def _checks(gpus, values, spec, est) -> bool:
    """Draw the checks; ``True`` when every one passes."""
    st.markdown("### Checks")
    problems = lf.form_problems(values, spec)
    rows = [("Form", not problems, "Valid." if not problems else " ".join(problems))]
    if not problems:
        rows += [(c.name.capitalize(), c.ok, c.detail) for c in preflight.preflight(spec, gpus)
                 if c.name != "spec"]
    if est is not None and not est.skipped and gpus:
        rows.append(("Fits in memory", est.fits, "Yes." if est.fits else "No, see the estimate."))
    lines = ["| Status | Check | Detail |", "|---|---|---|"]
    for name, ok, detail in rows:
        cell = html.escape(detail).replace("|", "/").replace("\n", " ")
        lines.append(f"| {_dot('Pass' if ok else 'Fail', _GREEN if ok else _RED)} | {name} | {cell} |")
    st.markdown("\n".join(lines), unsafe_allow_html=True)
    return all(ok for _, ok, _ in rows)


# ── 5. Command and launch ────────────────────────────────────────────────────────────

def _launch(spec, command: str) -> None:
    """Start the job once: a second click of the same command within seconds is ignored."""
    recent = st.session_state.get(_RECENT)
    if recent and recent[0] == command and time.time() - recent[1] < _DOUBLE_SUBMIT_S:
        return
    st.session_state[_RECENT] = (command, time.time())
    try:
        record = runner.launch(spec)
    except (ValueError, OSError) as err:
        st.session_state[_RECENT] = None
        st.error(f"Could not launch: {err}")
        return
    st.session_state[_LAST_LAUNCH] = record.id
    st.rerun()


@st.dialog("Launch this training?")
def _confirm(spec, command: str) -> None:
    gpus = ", ".join(str(g) for g in spec.gpus)
    st.write(f"Strategy {spec.strategy}, config {spec.config}, model {spec.model or 'of the config'}, "
             f"GPU {gpus}.")
    st.code(command, language="bash")
    st.caption("It runs as a separate process. Closing this page does not stop it.")
    left, right = st.columns(2)
    if left.button("Launch", type="primary", key="launch_confirm", width="stretch"):
        _launch(spec, command)
    if right.button("Cancel", key="launch_cancel", width="stretch"):
        st.rerun()


def _command_and_button(spec, can_launch: bool, has_gpu: bool, runs) -> None:
    st.markdown("### Command")
    try:
        command = _command_text(spec)
    except ValueError:
        st.write("The command appears when the form is valid.")
        command = None
    else:
        st.code(command, language="bash")
    last = st.session_state.get(_LAST_LAUNCH)
    if last:
        stamp = runner.attach_run(last)
        link = _run_link(runs, stamp)
        where = f" [Open the run]({link})." if link else " Its run opens from the list below once it starts logging."
        st.success(f"Job {last} started.{where}")
    help_text = (None if has_gpu else "No GPU detected: copy the command and run it elsewhere.") \
        if command else None
    if st.button("Launch", type="primary", disabled=not (can_launch and has_gpu and command),
                 key="launch_button", help=help_text):
        _confirm(spec, command)


# ── 6. Jobs ──────────────────────────────────────────────────────────────────────────

def _flag(key: str, value: bool) -> None:
    st.session_state[key] = value


def _job_row(job: dict, runs) -> None:
    label, color = _JOB_STATES.get(job["status"], _JOB_STATES[runner.UNKNOWN])
    stamp = job.get("run_stamp") or runner.attach_run(job["id"])
    link = _run_link(runs, stamp)
    started = datetime.fromtimestamp(job["started"]).strftime("%d %b %H:%M")
    gpus = ", ".join(str(g) for g in job["gpus"]) or "all"
    with st.container(border=True):
        a, b, c = st.columns([2, 5, 1.2])
        a.markdown(f"{_dot(label, color)}<br><small>{started}, GPU {html.escape(gpus)}</small>",
                   unsafe_allow_html=True)
        b.markdown(f"`{job['id']}`\n\n`{lf.short_command(job['command']).replace('`', '')}`"
                   + (f"\n\n[Open the run]({link})" if link else ""))
        if job["status"] == runner.RUNNING:
            key = f"launch_stop_{job['id']}"
            if st.session_state.get(key):
                st.write("Stop this job? Its processes receive SIGTERM and then SIGKILL.")
                s1, s2 = st.columns(2)
                if s1.button("Stop now", key=key + "_yes", type="primary"):
                    with st.spinner("Stopping"):
                        runner.stop(job["id"])
                    st.session_state[key] = False
                s2.button("Keep running", key=key + "_no", on_click=_flag, args=(key, False))
            else:
                c.button("Stop", key=key + "_ask", on_click=_flag, args=(key, True))
        with st.expander("Last output lines"):
            text = runner.tail(job["id"], _TAIL_LINES)
            st.code(text if text else "No output yet.", language=None)


@st.fragment(run_every=_REFRESH_S)
def _jobs(runs) -> None:
    jobs = runner.list_jobs()
    if not jobs:
        st.write("No jobs launched from this machine yet.")
        return
    show_all = st.session_state.get("launch_all_jobs", False)
    for job in jobs if show_all else jobs[:_JOBS_SHOWN]:
        _job_row(job, runs)
    if len(jobs) > _JOBS_SHOWN:
        st.toggle(f"Show all {len(jobs)} jobs", key="launch_all_jobs")


# ── Page ─────────────────────────────────────────────────────────────────────────────

def render(ctx: DashboardContext) -> None:
    st.markdown("## Launch")
    gpus = hardware.gpus()
    _machine(gpus)
    configs = lf.train_configs()
    if not configs:
        st.write("No training configs found in configs/.")
        return
    cfg, values, n_train_manual = _what_to_train(gpus, ctx.runs, configs)
    spec = lf.build_spec(values, cfg)
    est = _estimate(gpus, ctx.runs, cfg, values, spec, n_train_manual)
    ok = _checks(gpus, values, spec, est)
    _command_and_button(spec, ok, bool(gpus), ctx.runs)
    st.markdown("### Jobs launched from this machine")
    _jobs(ctx.runs)
