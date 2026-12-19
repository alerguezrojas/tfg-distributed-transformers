#!/bin/bash
# Validación fuera de muestra del coste fijo por kernel (docs/performance_model.md §8): cuenta los
# kernels CUDA de un paso en esta GPU (solo las redes que falten en lanzamientos_cuda_<gpu>.csv) y
# mide sin trazas las arquitecturas nuevas (DermaMNIST a 224 px, AMP, sin pesos preentrenados).
# Las siete de VALIDATION (scripts/fixed_cost_study.py) se fijaron antes de medirlas; las cuatro
# últimas son las que eligieron la forma el 18/12.
#   VERODE: srun -p batch -w verode21 -n 1 --cpus-per-task=8 -t 01:30:00 -J kernels \
#             bash cluster/experiments/kernels_validacion.sh
#   PC:     PY=.venv/bin/python BATCHES="32 64" bash cluster/experiments/kernels_validacion.sh
# Luego: python scripts/fixed_cost_study.py collect logs/<entorno>/benchmark/benchmark_<fecha>_*.csv
set -uo pipefail
WT=${WT:-$(pwd)}
PY=${PY:-$HOME/tfg-distributed-transformers/.venv/bin/python}
BATCHES=${BATCHES:-"32 64 128"}
MODELS=${MODELS:-"mixer_b16_224 densenet121 twins_svt_small mobilevitv2_100 focalnet_tiny_srf
                  edgenext_small hrnet_w18_small_v2 pvt_v2_b2 poolformer_s24 regnety_032 coatnet_0_rw_224"}
COUNT_KERNELS=${COUNT_KERNELS:-1}
COMMON=(--config configs/medmnist_derma_local.yaml --set model.pretrained=false --set training.precision=amp)
cd "$WT" || exit 1
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
if [ "$COUNT_KERNELS" = 1 ]; then
  echo "=== kernels $(date '+%H:%M')"
  "$PY" scripts/fixed_cost_study.py cuda 2>&1 | grep "^{"
fi
for m in $MODELS; do
  echo "=== $m $(date '+%H:%M')"
  # shellcheck disable=SC2086  # BATCHES es una lista
  "$PY" scripts/benchmark.py "${COMMON[@]}" --model "$m" --batch-sizes $BATCHES --trace-modes off \
    --device 0 2>&1 | grep -E "^\s*[0-9]+\s+off"
done
echo "=== fin $(date '+%d/%m %H:%M')"
