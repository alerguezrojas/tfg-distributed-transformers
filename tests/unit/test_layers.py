"""Who may import whom: ``src/runs`` reads the logs, ``src/views`` prepares what the pages show with it, and
``src/api`` serves both. The web process must never load torch (AGENTS.md)."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = {"src/runs": ("views", "explore", "api"), "src/views": ("api",), "src/explore": ("views", "api")}


@pytest.mark.parametrize("folder", FORBIDDEN)
def test_a_layer_does_not_import_the_ones_above(folder):
    files = list((ROOT / folder).glob("*.py"))
    assert len(files) > 1
    above = re.compile(rf"^\s*(?:from|import) src(?:\.| import .*)(?:{'|'.join(FORBIDDEN[folder])})\b", re.MULTILINE)
    assert [f.name for f in files if above.search(f.read_text(encoding="utf-8"))] == []


def test_the_layers_do_not_load_torch():
    code = ("import sys, pkgutil, importlib, src.runs, src.views, src.explore\n"
            "for p in (src.runs, src.views, src.explore):\n"
            "    for m in pkgutil.walk_packages(p.__path__, p.__name__ + '.'):\n"
            "        importlib.import_module(m.name)\n"
            "print('torch' in sys.modules, 'timm' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT)
    assert out.stdout.split() == ["False", "False"]
