"""Los documentos que lee quien visita el repositorio no enlazan a ficheros ni a apartados que no
existen, y la ficha de cita lleva la versión del proyecto."""
from __future__ import annotations

import re
import tomllib
import unicodedata
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
DOCS = sorted([*REPO.glob("*.md"), *(REPO / "docs").rglob("*.md"),
               *(REPO / d / "README.md" for d in ("configs", "cluster", "kaggle"))])
LINK = re.compile(r"\]\(([^()\s]+(?:\([^()]*\))?[^()\s]*)\)")
FENCE = re.compile(r"^```.*?^```", re.S | re.M)


def _anchors(path: Path) -> set[str]:
    """Anclas que GitHub genera para los títulos de un Markdown."""
    out: dict[str, int] = {}
    anchors = set()
    for title in re.findall(r"^#{1,6} +(.+?) *$", FENCE.sub("", path.read_text("utf-8")), re.M):
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", title).lower()
        slug = "".join("-" if c == " " else c for c in text
                       if c in " -_" or unicodedata.category(c)[0] in "LNM")
        n = out.get(slug, 0)
        out[slug] = n + 1
        anchors.add(slug if n == 0 else f"{slug}-{n}")
    return anchors


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(REPO)))
def test_relative_links_exist(doc):
    broken = []
    for target in LINK.findall(FENCE.sub("", doc.read_text("utf-8"))):
        if re.match(r"[a-z]+:", target):
            continue
        name, _, anchor = target.partition("#")
        path = (doc.parent / name).resolve() if name else doc
        if not path.exists():
            broken.append(target)
        elif anchor and path.suffix == ".md" and anchor not in _anchors(path):
            broken.append(target)
    assert not broken


def test_citation_matches_the_project_version():
    cite = yaml.safe_load((REPO / "CITATION.cff").read_text("utf-8"))
    project = tomllib.loads((REPO / "pyproject.toml").read_text("utf-8"))["project"]
    assert cite["version"] == project["version"]
    assert cite["license"] == project["license"]
