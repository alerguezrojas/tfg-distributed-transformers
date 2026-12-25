"""Prototipo de las láminas: un entrenamiento normal con --monitor que además guarda la media de los parches tras cada
bloque, también antes de empezar (época 0)."""
import sys
W = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, W)
import numpy as np, torch
from src.training import depth, monitor
from src.training.launch import main
real = depth.DepthReader.arrays
def arrays(self, probs, targets):
    out = real(self, probs, targets)
    out["means"] = np.stack([torch.cat(self._mean[i]).numpy() for i in self._kept()]).astype(np.float16)
    return out
depth.DepthReader.arrays = arrays
prep = monitor.PredictionMonitor.prepare
def prepare(self):
    prep(self)
    np.savez_compressed(self.dir / "antes.npz", **self.read())
monitor.PredictionMonitor.prepare = prepare
main("single", sys.argv[1:])
