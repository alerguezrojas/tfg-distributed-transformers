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


def check(port: int, per_dataset: int = 1, say: Callable[[str], None] = print) -> Result:
    result = Result()

    def ask(path: str, must: bool = False) -> bytes:
        status, body = _get(port, path)
        result.asked += 1
        if status in (0, 500) or status > 500 or (must and status != 200):
            result.failed.append(f"{path}: {status or 'no answer'}")
            say(f"  FAILS {path} ({status or 'no answer'})")
        return body if status == 200 else b"null"

    ask("/", must=True)
    known = routes(json.loads(ask("/openapi.json", must=True)) or {"paths": {}})
    for path in known:
        if "{" not in path:
            ask(path, must=True)
    runs = json.loads(ask("/api/runs")) or []
    result.runs = len(runs)
    names = [d["name"] for d in (json.loads(ask("/api/datasets")) or {}).get("datasets", [])]
    for name in names:
        ask(f"/api/datasets/{quote(name)}", must=True)
        page = json.loads(ask(f"/api/datasets/{quote(name)}/map")) or {}
        ask(f"/api/datasets/{quote(name)}/map/points", must=bool(page.get("available")))
        ask(f"/api/datasets/{quote(name)}/classes/0/image")
    of_run = [p.removeprefix("/api/runs/{run_id}/") for p in known
              if p.startswith("/api/runs/{run_id}/") and "{" not in p.removeprefix("/api/runs/{run_id}/")]
    chosen = _chosen(runs, lambda i: json.loads(ask(f"/api/runs/{i}", must=True)) or {}, per_dataset)
    for run in chosen:
        needed = {view for flag, views in NEEDS.items() if run.get(flag) for view in views}
        for view in of_run:
            ask(f"/api/runs/{run['id']}/{view}", must=view in needed)
    return result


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
