"""Asks the web of this machine for everything its pages show, and says what does not answer.

``paravit web --check`` runs it, for example on the machine where the web will be shown. The routes come from the
API itself, so a new page is checked without touching this. An answer that says there is no data (404,
422) is fine unless the run says it has it; an error of the server or no answer at all is not.
"""
from __future__ import annotations

import http.client
import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import quote

HOST = "127.0.0.1"
TIMEOUT_S = 90
#: What a run says it has -> the views that must answer then.
NEEDS = {"has_cloud": ("cloud", "relief"), "has_sheets": ("sheets",), "has_depth": ("depth",),
         "has_xray": ("xray",), "has_flow": ("flow",), "has_layers": ("layers",)}
_RUN = "/api/runs/{run_id}/"
_SKIP = re.compile(r"/stream$|/explore/hub/|/report/html$")          # endless, needs internet, only after making it


@dataclass
class Result:
    asked: int = 0
    runs: int = 0
    failed: list[str] = field(default_factory=list)


def _get(port: int, path: str) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection(HOST, port, timeout=TIMEOUT_S)
    try:
        connection.request("GET", path)
        answer = connection.getresponse()
        return answer.status, answer.read()
    except OSError:
        return 0, b""
    finally:
        connection.close()


def routes(openapi: dict) -> list[str]:
    """The paths that can be read with no query."""
    out = []
    for path, methods in openapi["paths"].items():
        asks = [p for p in methods.get("get", {}).get("parameters", []) if p["in"] == "query" and p.get("required")]
        if "get" in methods and not asks and not _SKIP.search(path):
            out.append(path)
    return sorted(out)


def _chosen(runs: list[dict], details: Callable[[str], dict], per_dataset: int) -> list[dict]:
    """Of each dataset, the recent runs with most views."""
    by_dataset: dict[str, list[dict]] = {}
    for run in runs:
        mine = by_dataset.setdefault(run["dataset"], [])
        if len(mine) < 12:
            mine.append({"id": run["id"], **{k: bool(v) for k, v in details(run["id"]).items() if k in NEEDS}})
    best = lambda run: -sum(run.get(k, False) for k in NEEDS)  # noqa: E731
    return [r for mine in by_dataset.values() for r in sorted(mine, key=best)[:per_dataset]]


class _Asker:
    """Asks and notes what fails."""

    def __init__(self, port: int, say: Callable[[str], None]) -> None:
        self.result, self._port, self._say = Result(), port, say

    def __call__(self, path: str, must: bool = False) -> bytes:
        status, body = _get(self._port, path)
        self.result.asked += 1
        if status in (0, 500) or status > 500 or (must and status != 200):
            self.result.failed.append(f"{path}: {status or 'no answer'}")
            self._say(f"  FAILS {path} ({status or 'no answer'})")
        return body if status == 200 else b"null"


def _datasets(ask: _Asker) -> None:
    for name in [quote(d["name"]) for d in json.loads(ask("/api/datasets", must=True)) or []]:
        ask(f"/api/datasets/{name}", must=True)
        page = json.loads(ask(f"/api/datasets/{name}/map")) or {}
        ask(f"/api/datasets/{name}/map/points", must=bool(page.get("available")))
        ask(f"/api/datasets/{name}/classes/0/image")


def check(port: int, per_dataset: int = 1, say: Callable[[str], None] = print) -> Result:
    ask = _Asker(port, say)
    ask("/", must=True)
    known = routes(json.loads(ask("/openapi.json", must=True)) or {"paths": {}})
    for path in known:
        if "{" not in path:
            ask(path)
    runs = json.loads(ask("/api/runs", must=True)) or []
    ask.result.runs = len(runs)
    _datasets(ask)
    views = [p.removeprefix(_RUN) for p in known if p.startswith(_RUN) and "{" not in p.removeprefix(_RUN)]
    for run in _chosen(runs, lambda i: json.loads(ask(f"/api/runs/{i}", must=True)) or {}, per_dataset):
        needed = {view for flag, of_flag in NEEDS.items() if run.get(flag) for view in of_flag}
        for view in views:
            ask(f"/api/runs/{run['id']}/{view}", must=view in needed)
    return ask.result


def run(port: int, wait_s: float = 120) -> int:
    """Start the web, :func:`check` it and say how it went. 0 if everything answered."""
    from src.api.app import port_taken, serve
    threading.Thread(target=serve, args=(port,), kwargs={"read_only": True, "log_level": "error"}, daemon=True).start()
    end = time.monotonic() + wait_s
    while not port_taken(port) and time.monotonic() < end:
        time.sleep(0.2)
    print("Checking the web, a minute or two...", flush=True)
    result = check(port)
    if result.failed:
        print(f"{len(result.failed)} of {result.asked} checks failed.", flush=True)
        return 1
    print(f"Everything answers: {result.asked} checks, {result.runs} runs.", flush=True)
    return 0
