"""Fully sharded data parallel training (FSDP2, ``fully_shard``); dataset from data.name.

Launch with torchrun, like DDP (needs torch >= 2.6):
    torchrun --nproc_per_node=2 scripts/train_fsdp.py --config configs/train_fsdp_kaggle.yaml

Parameters, gradients and optimizer state are split among the ranks; ``fsdp.reshard_after_forward``
(true = ZeRO-3, false = ZeRO-2) is read from the config. The batch_size in the config is PER GPU.
The monitors (--monitor, --xray, --inspect) are not available with this strategy.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.launch import main as launch  # noqa: E402


def main():
    """The flow lives in src/training/launch.py; this strategy is registered in strategies.py."""
    launch("fsdp")


if __name__ == "__main__":
    main()
