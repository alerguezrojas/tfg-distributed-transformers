"""Web helpers for validation AUC and the dataset run filter (torch-free)."""
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.runs.run_registry import RunInfo, discover_runs  # noqa: E402


# ── filter_runs ────────────────────────────────────────────────────────────────

def _run(ts: str, env: str, dataset: str) -> RunInfo:
    return RunInfo(timestamp=ts, log_path=Path("x.log"), trace_mode="simple",
                   env=env, dataset=dataset)


def test_discover_runs_reads_dataset_from_folder(tmp_path):
    """logs/{env}/{dataset}/{mode}/{model}/ → dataset; the 4-level layout is BigEarthNet."""
    ben = tmp_path / "logs/local/single/vit_tiny_patch16_224"
    med = tmp_path / "logs/local/medmnist_chest/single/vit_tiny_patch16_224"
    for d, ts in ((ben, "17102026_100000"), (med, "17102026_110000")):
        d.mkdir(parents=True)
        (d / f"train_{ts}.log").write_text("", encoding="utf-8")
    by_ts = {r.timestamp: r for r in discover_runs(tmp_path)}
    assert by_ts["17102026_100000"].dataset == "bigearthnet"
    assert by_ts["17102026_110000"].dataset == "medmnist_chest"
    assert by_ts["17102026_110000"].mode == "single"
    assert by_ts["17102026_110000"].model == "vit_tiny_patch16_224"
