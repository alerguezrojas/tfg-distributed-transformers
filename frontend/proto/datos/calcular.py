"""Posiciones por lámina y época, orden (vecinos) y cambio de cada bloque -> laminas_<nombre>.json"""
import sys, json, gzip, base64
from pathlib import Path
import numpy as np
W = str(Path(__file__).resolve().parents[3]); sys.path.insert(0, W)
from src.analysis.cloud import chance, likeness, neighbours
L, name = Path.cwd(), sys.argv[1]
d = sorted((L / "logs").rglob(f"medmnist_{name}*/**/inspect_*"))[-1]; print(d)
ms = np.load(d / "monitor_set.npz"); y = ms["targets"]; cls = y.argmax(1); like = likeness(y)
files = [(0, d / "antes.npz")] + [(int(f.stem[6:]), f) for f in sorted(d.glob("epoch_*.npz"))]
Z = {e: np.load(f) for e, f in files}; E = sorted(Z); X = {e: Z[e]["means"].astype("f8") for e in E}
B = X[E[-1]].shape[0]
def pca(x):
    _, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False); return vt[:2], (s[:2] ** 2).sum() / (s ** 2).sum()
axes, kept = [None] * B, [0] * B
prev = None
for b in range(B - 1, -1, -1):                      # de la última a la primera: cada lámina se gira para parecerse a la siguiente
    x = X[E[-1]][b]; v, kept[b] = pca(x); p = (x - x.mean(0)) @ v.T; p /= np.sqrt((p ** 2).sum(1).mean())
    if prev is not None:
        u, _, wt = np.linalg.svd(p.T @ prev); r = u @ wt; p = p @ r; v = r.T @ v
    axes[b], prev = v, p
pos, order, drift, same = {}, {}, {}, {}
for e in E:
    q = []
    for b in range(B):
        x = X[e][b]; p = (x - x.mean(0)) @ axes[b].T; q.append(p / np.sqrt((p ** 2).sum(1).mean()))
    pos[e] = np.stack(q); order[e] = [neighbours(X[e][b], like, cls).score for b in range(B)]
    pr = Z[e]["probs"].argmax(1); same[e] = (pr == cls)
print("azar", round(chance(like, cls), 3), "varianza en el plano (última época)", np.round(kept, 2))
for e in E: print("época", e, "orden", np.round(order[e], 2), "aciertos", round(same[e].mean(), 3))
for a, c in zip(E, E[1:]):                          # cuánto cambia lo que sale de cada bloque
    drift[c] = [float(np.linalg.norm((X[c][b] - X[c][b].mean(0)) - (X[a][b] - X[a][b].mean(0))) / np.linalg.norm(X[a][b] - X[a][b].mean(0))) for b in range(B)]
    print("salida", a, "->", c, np.round(drift[c], 2))
ev = next(d.parent.glob(f"events_{d.name[8:]}.jsonl*")); op = gzip.open if ev.suffix == ".gz" else open
acc = {}
for l in op(ev, "rt"):
    j = json.loads(l)
    if j["type"] == "layers":
        for g in j["groups"]:
            if ".blocks." in g["name"]: acc.setdefault(j["epoch"], {}).setdefault(int(g["name"].split(".")[-1]), []).append(g["update_ratio"])
for e in sorted(acc): print("pesos", e, ["%.1e" % np.mean(acc[e][b]) for b in sorted(acc[e])])
blob = lambda a: base64.b64encode(np.asarray(a, "f4").tobytes()).decode()
json.dump({"classes": ms["classes"].tolist(), "cls": cls.tolist(), "epochs": E, "blocks": B, "chance": float(chance(like, cls)),
           "pos": {e: blob(pos[e]) for e in E}, "order": order, "drift": drift, "ok": {e: same[e].tolist() for e in E},
           "pred": {e: Z[e]["probs"].argmax(1).tolist() for e in E}}, open(L / f"laminas_{name}.json", "w"))
