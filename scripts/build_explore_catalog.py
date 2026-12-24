"""Prepara lo que la web ofrece en Explorar y escribe ``src/explore/timm_catalog.json``.

De dónde sale cada dato de una red:

- nombre, licencia, tamaño de entrada y familia, de la versión de timm instalada (así todo lo que se
  ofrece se puede construir aquí);
- acierto en ImageNet, de ``results/results-imagenet.csv`` del repositorio de timm;
- peso del fichero, fecha de publicación y descargas del último mes, de la API pública de Hugging Face.

``checked`` marca las redes que se han construido con ``TimmClassifier`` y han pasado una imagen de
224 px: los estantes de recomendaciones solo salen de ellas. Las candidatas son las mejores de cada
familia por tamaño, las preentrenadas sin etiquetas y las últimas en llegar.

    python scripts/build_explore_catalog.py            # descarga los listados y comprueba (1 a 2 min)
    python scripts/build_explore_catalog.py --previews CARPETA   # miniaturas de los datasets, de sus .npz
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "src" / "explore" / "timm_catalog.json"
PREVIEWS = ROOT / "frontend" / "public" / "explore"
RESULTS = "https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/results-imagenet.csv"
HUB = ("https://huggingface.co/api/models?author=timm&limit=1000&expand[]=createdAt&expand[]=gated"
       "&expand[]=safetensors&expand[]=downloads")
SIDE = 224
BANDS = (10, 30, 90)                 # millions of parameters: up to each of them
NEWEST = 40
WORKERS = 4
#: Weights learnt without labels, by the tag timm gives them.
UNSUPERVISED = re.compile(r"(lvd142m|lvd1689m|\.mae$|\.fcmae$|\.mim_in22k$|\.sam_|\.dino$)")


def _get(url: str) -> tuple[bytes, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "catalog-builder"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        return answer.read(), answer.headers.get("Link", "")


def hub_models() -> dict[str, dict]:
    found, url = {}, HUB
    while url:
        body, link = _get(url)
        found.update({m["id"]: m for m in json.loads(body)})
        nxt = re.search(r'<([^>]+)>; rel="next"', link)
        url = nxt.group(1) if nxt else ""
    return found


def accuracies() -> dict[str, dict]:
    return {r["model"]: r for r in csv.DictReader(io.StringIO(_get(RESULTS)[0].decode()))}


def entries() -> list[dict]:
    from timm.models import get_pretrained_cfg, list_models
    from timm.models._registry import _model_to_module
    hub, scores = hub_models(), accuracies()
    out = []
    for name in list_models(pretrained=True):
        cfg, repo = get_pretrained_cfg(name), hub.get(f"timm/{name}")
        if repo is None or cfg.hf_hub_id != f"timm/{name}" or cfg.custom_load or cfg.hf_hub_filename:
            continue
        weights = repo.get("safetensors")
        if repo.get("gated") or not weights or cfg.input_size[0] != 3:
            continue
        score = scores.get(name)
        out.append({
            "name": name, "family": _model_to_module[name.partition(".")[0]],
            "params_m": round(weights["total"] / 1e6, 2), "bytes": weights["totalFileSize"],
            "input": cfg.input_size[-1], "fixed": bool(cfg.fixed_input_size),
            "top1": round(float(score["top1"]), 2) if score else None,
            "top1_px": int(score["img_size"]) if score else None,
            "license": cfg.license or "", "created": repo["createdAt"][:10],
            "downloads": int(repo.get("downloads") or 0), "checked": False})
    return out


def candidates(items: list[dict]) -> list[dict]:
    chosen: dict[str, dict] = {}
    best: dict[tuple, dict] = {}
    for m in items:
        band = next((b for b in BANDS if m["params_m"] <= b), None)
        if band is None or (m["fixed"] and m["input"] != SIDE and not UNSUPERVISED.search(m["name"])):
            continue
        if UNSUPERVISED.search(m["name"]):
            chosen[m["name"]] = m
        key = (m["family"], band)
        if m["top1"] is not None and (key not in best or m["top1"] > best[key]["top1"]):
            best[key] = m
    for m in best.values():
        chosen[m["name"]] = m
    by_family = defaultdict(int)
    recent = 0
    for m in sorted(items, key=lambda m: m["created"], reverse=True):
        if recent < NEWEST and m["params_m"] <= BANDS[-1] and by_family[m["family"]] < 2:
            chosen[m["name"]] = m
            by_family[m["family"]] += 1
            recent += 1
    return list(chosen.values())


def check(name: str, resize: bool) -> str:
    """'' if the project can build it and train on 224 px images, else why not."""
    import torch
    from src.models.vit import TimmClassifier
    torch.set_num_threads(2)
    try:
        net = TimmClassifier(name, num_classes=3, pretrained=False, img_size=SIDE if resize else None).eval()
        with torch.no_grad():
            shape = tuple(net(torch.zeros(1, 3, SIDE, SIDE)).shape)
        return "" if shape == (1, 3) else f"output {shape}"
    except Exception as err:                    # any family may refuse in its own way
        return f"{type(err).__name__}: {str(err)[:100]}"


def build() -> None:
    items = entries()
    picked = candidates(items)
    print(f"{len(items)} networks; checking {len(picked)}")
    with ProcessPoolExecutor(WORKERS) as pool:
        results = pool.map(check, [m["name"] for m in picked],
                           [m["fixed"] and m["input"] != SIDE for m in picked])
        for m, problem in zip(picked, results):
            m["checked"] = not problem
            if problem:
                print(f"  {m['name']}: {problem}")
    body = ",\n".join(json.dumps(m, separators=(",", ":")) for m in sorted(items, key=lambda m: m["name"]))
    OUT.write_text(f'{{"built":"{date.today()}","models":[\n{body}\n]}}\n', encoding="utf-8")
    print(f"{sum(m['checked'] for m in items)} checked; {OUT.stat().st_size / 1e3:.0f} kB")


def previews(folder: Path) -> None:
    """Four images of different classes of every MedMNIST subset (CC BY 4.0), at 28 px as published."""
    import numpy as np
    from PIL import Image
    from src.data.medmnist import SUBSETS, npz_filename
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    for name, subset in SUBSETS.items():
        path = folder / npz_filename(subset)
        if not path.is_file():
            continue
        with np.load(path) as data:
            labels = data["train_labels"].reshape(len(data["train_labels"]), -1)[:, 0]
            images = data["train_images"]
        kinds = np.unique(labels)
        kinds = kinds[np.linspace(0, len(kinds) - 1, min(4, len(kinds))).astype(int)]
        for k, kind in enumerate(kinds):
            img = Image.fromarray(images[int(np.flatnonzero(labels == kind)[0])])
            img.save(PREVIEWS / f"{name}_{k}.png", optimize=True)
        print(name, len(kinds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--previews", type=Path, help="folder with the MedMNIST .npz files")
    args = parser.parse_args()
    if args.previews:
        previews(args.previews)
    else:
        build()
