#!/bin/bash
# Coste de los ViT elásticos en la V100 de VERODE (docs/performance_model.md §10), con la GPU libre.
#   srun -p batch -w verode21 -n 1 --cpus-per-task=8 -t 3:00:00 -J elastico bash cluster/experiments/v100_elasticos.sh
set -uo pipefail
WT=${WT:-$HOME/paravit-elastico}
PY=${PY:-$HOME/tfg-distributed-transformers/.venv/bin/python}
cd "$WT" || exit 1
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
$PY scripts/elastic_cost_study.py --models tiny small base --batches 32 64 --precision amp \
    --out "${OUT:-$HOME/paravit_runs/costes_elasticos_v100.csv}"
echo "=== fin $(date '+%d/%m %H:%M')"
