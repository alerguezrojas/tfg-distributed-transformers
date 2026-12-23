"""Health report of one run, as plain text or JSON (``paravit health``; pure: no Streamlit, no torch).

Joins what the web already knows about a run: its state and verdict (``src/analysis/verdict.py``
through :class:`~src.api.service.RunStore`), the best value of the dataset's main metric and the
``alert`` events of the stream. No rule lives here: every finding is something the run recorded,
with the datum that proves it and where to see it (a page of the web and a command).

JSON contract (``SCHEMA``; documented in ``docs/guia_de_uso.md``): keys are only added, never
renamed. Exit codes: ``EXIT_OK``; ``EXIT_ERROR`` (run not found or ambiguous); ``EXIT_CRITICAL`` (the run
raised a critical alert); ``EXIT_FAILED`` (it failed, whatever the cause). 2 is left to the usage errors
of Click/Typer.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.analysis.verdict import SERIOUS_KINDS
from src.api.service import RunStore
from src.log_storage import is_packed
from src.web.run_registry import RunInfo

SCHEMA = 1
EXIT_OK, EXIT_ERROR, EXIT_CRITICAL, EXIT_FAILED = 0, 1, 3, 4
CRITICAL = "critical"

_STAMP = re.compile(r"(\d{8}_\d{6})")
_STATUS = {
    "completed": "finished", "early_stopped": "finished", "running": "running", "waiting": "running",
    "stalled": "stalled", "failed": "failed", "interrupted": "failed", "unknown": "unknown",
}
# Alerts whose proof is a curve of the Training page; the rest are in the alerts panel of Inside.
_TRAINING_CODES = frozenset({"nan_loss", "loss_divergence", "overfitting", "dataloader_bound",
                             "throughput_drop", "gpu_memory_high", "gpu_temp_high"})
_NO_EVENTS = "no events file (not traced, or not copied: events are not versioned)"


_EXIT_WHY = {EXIT_CRITICAL: " (critical alert)", EXIT_FAILED: " (the run failed)"}


class RunNotFound(ValueError):
    """The run argument matches no run, or more than one."""


@dataclass
class Finding:
    """One alert code of the run (grouped), with its first occurrence as the proof."""
    code: str
    level: str                          # "warning" | "critical" (critical if any event was)
    serious: bool                       # one of the alerts that make a verdict a problem
    count: int
    first_epoch: int | None
    evidence: dict[str, Any]            # the first event: epoch, batch, group, value, threshold, message
    page: str                           # where to see it in the web v2
    command: str                        # a command that prints the raw events

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "level": self.level, "serious": self.serious, "count": self.count,
                "first_epoch": self.first_epoch, "evidence": self.evidence,
                "where": {"page": self.page, "command": self.command}}


@dataclass
class HealthReport:
    run: dict[str, Any]
    status: str                         # finished | running | stalled | failed | unknown
    state: str                          # the run state as the web names it
    verdict: dict[str, Any]
    epochs: dict[str, Any]
    best: dict[str, Any]
    alerts_available: bool
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def critical(self) -> bool:
        return any(f.level == CRITICAL for f in self.findings)

    @property
    def exit_code(self) -> int:
        """Critical alerts first (they say why), then a failed run, else 0."""
        if self.critical:
            return EXIT_CRITICAL
        return EXIT_FAILED if self.status == "failed" else EXIT_OK

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "run": self.run, "status": self.status, "state": self.state,
                "verdict": self.verdict, "epochs": self.epochs, "best": self.best,
                "alerts_available": self.alerts_available, "critical": self.critical, "exit_code": self.exit_code,
                "findings": [f.to_dict() for f in self.findings], "notes": self.notes}


# ── Resolve ─────────────────────────────────────────────────────────────────────────────────

def resolve(store: RunStore, spec: str | Path) -> RunInfo:
    """The run ``spec`` designates: a run id or stamp (``DDMMYYYY_HHMMSS``), or a path to any file
    of the run (its log, CSV or events) or to its folder (the newest run inside). Several runs
    with the same stamp in different folders are ambiguous: pass the id with its tag or a path."""
    text = str(spec)
    runs = store.runs()
    path = Path(text)
    if path.exists():
        folder = (path if path.is_dir() else path.parent).resolve()
        m = _STAMP.search(path.name) if path.is_file() else None
        found = [r for r in runs if r.log_path.parent.resolve() == folder
                 and (m is None or r.timestamp == m.group(1))]
        if not found:
            raise RunNotFound(f"no run of logs/ in {text}")
        return max(found, key=lambda r: r.sort_key)
    found = [r for r in runs if r.run_id == text] or [r for r in runs if r.timestamp == text]
    if not found:
        raise RunNotFound(f"{text!r} is not a run id, a stamp DDMMYYYY_HHMMSS or a path of a run")
    if len(found) > 1:
        raise RunNotFound(f"stamp {text} is ambiguous: use one of " + ", ".join(r.run_id for r in found))
    return found[0]


# ── Build ───────────────────────────────────────────────────────────────────────────────────

def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _findings(run: RunInfo, root: Path, alerts: list[dict]) -> list[Finding]:
    """Alerts grouped by code: critical first, then serious ones, then by first epoch."""
    by_code: dict[str, list[dict]] = {}
    for ev in alerts:
        if isinstance(ev.get("code"), str):
            by_code.setdefault(ev["code"], []).append(ev)
    events = _rel(run.events_path, root) if run.events_path else ""
    out = []
    for code, evs in by_code.items():
        first = evs[0]
        epochs = [e["epoch"] for e in evs if isinstance(e.get("epoch"), int)]
        level = CRITICAL if any(e.get("level") == CRITICAL for e in evs) else str(first.get("level", "warning"))
        evidence = {"epoch": first.get("epoch"), "batch": first.get("batch"), "group": first.get("group"),
                    "value": _num(first.get("value")), "threshold": _num(first.get("threshold")),
                    "message": first.get("message", "")}
        out.append(Finding(
            code=code, level=level, serious=code in SERIOUS_KINDS, count=len(evs),
            first_epoch=min(epochs) if epochs else None, evidence=evidence,
            page=f"/runs/{run.run_id}/{'training' if code in _TRAINING_CODES else 'inside'}",
            command=_alert_command(code, events)))
    out.sort(key=lambda f: (f.level != CRITICAL, not f.serious, f.first_epoch is None, f.first_epoch or 0, f.code))
    return out


def _alert_command(code: str, events: str) -> str:
    """The shell line that shows those alerts in the events file, packed or not."""
    query = f"jq -c 'select(.type==\"alert\" and .code==\"{code}\")'"
    return f"zcat {events} | {query}" if is_packed(events) else f"{query} {events}"


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _run_block(run: RunInfo, root: Path) -> dict[str, Any]:
    return {"id": run.run_id, "stamp": run.timestamp, "dataset": run.dataset, "model": run.model,
            "strategy": run.mode, "env": run.env, "precision": run.precision or None,
            "folder": _rel(run.log_path.parent, root),
            "events": _rel(run.events_path, root) if run.events_path else None}


def build(store: RunStore, run: RunInfo) -> HealthReport:
    """The report of ``run`` from what ``store`` reads of it (nothing is written)."""
    s = store.summary(run)
    state = store.state(run)
    metric, best, test = store.primary_score(run)
    v = s.verdict
    own_metric = metric.name == s.metric_name
    report = HealthReport(
        run=_run_block(run, store.root), status=_STATUS.get(s.state, "unknown"), state=s.state,
        verdict={"headline": v.headline, "tone": v.tone, "problems": list(v.problems),
                 "levels": list(v.levels)},
        epochs={"done": s.epochs_done, "planned": s.planned_epochs, "duration_s": _num(s.duration_s)},
        best={"metric": metric.name, "key": metric.key, "val": _num(best),
              "epoch": s.best_epoch if own_metric else None, "test": _num(test)},
        alerts_available=run.events_path is not None,
        findings=_findings(run, store.root, list(state.alerts) if state is not None else []))
    if not report.alerts_available:
        report.notes.append(_NO_EVENTS)
    if best is not None and not own_metric:
        report.notes.append(f"{metric.name} is the main metric of {run.dataset}; the run selected "
                            f"its best epoch by {s.metric_name}, so the best epoch is not given")
    return report


# ── Text ────────────────────────────────────────────────────────────────────────────────────

def _duration(seconds: float | None) -> str:
    """As ``fmtDuration`` of the web (``frontend/src/lib/utils.ts``): seconds under a minute, else whole
    minutes, else hours and minutes; halves round up."""
    if seconds is None:
        return "duration unknown"
    if seconds < 60:
        return f"{math.floor(seconds + 0.5)} s"
    minutes = math.floor(seconds / 60 + 0.5)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def _finding_lines(f: Finding) -> list[str]:
    ev = f.evidence
    where = ", ".join(f"{k} {ev[k]}" for k in ("batch", "group") if ev.get(k) is not None)
    epoch = f.first_epoch if f.first_epoch is not None else "-"
    return [f"  {f.level:8s} {f.code}  x{f.count}, first at epoch {epoch}",
            f"    proof: value {_fmt(ev['value'])} vs threshold {_fmt(ev['threshold'])}"
            + (f" ({where})" if where else "") + f": {ev['message']}",
            f"    see:   {f.page}",
            f"           {f.command}"]


def render_text(r: HealthReport) -> str:
    """The report as plain text: one line per fact, each finding with its proof and where to see it."""
    run, e, b = r.run, r.epochs, r.best
    precision = f", {run['precision']}" if run["precision"] else ""
    lines = [f"Run {run['id']}: {run['dataset']} / {run['model'] or '-'} ({run['env']}, {run['strategy']}{precision})",
             f"Status:   {r.status}" + (f" ({r.state})" if r.state != r.status else ""),
             f"Verdict:  {r.verdict['headline']}",
             f"Epochs:   {e['done']}" + (f" of {e['planned']}" if e["planned"] else "") + f", {_duration(e['duration_s'])}"]
    if b["val"] is not None:
        at = f" at epoch {b['epoch']}" if b["epoch"] is not None else ""
        test = f", test {_fmt(b['test'])}" if b["test"] is not None else ""
        lines.append(f"Best:     {b['metric']} {_fmt(b['val'])} in validation{at}{test}")
    else:
        lines.append(f"Best:     no {b['metric']} recorded")
    levels = r.verdict["levels"] or ["info"] * len(r.verdict["problems"])
    if r.verdict["problems"]:
        lines.append("Verdict notes:")
        lines += [f"  - [{lvl}] {p}" for p, lvl in zip(r.verdict["problems"], levels)]
    if not r.alerts_available:
        lines.append(f"Alerts:   not available: {_NO_EVENTS}")
    elif not r.findings:
        lines.append("Alerts:   none")
    else:
        lines.append(f"Alerts:   {len(r.findings)} kind(s)" + ("  (critical)" if r.critical else ""))
        for f in r.findings:
            lines += _finding_lines(f)
    lines += [f"Note:     {n}" for n in r.notes if n != _NO_EVENTS]
    lines.append(f"Exit code: {r.exit_code}" + _EXIT_WHY.get(r.exit_code, ""))
    return "\n".join(lines)
