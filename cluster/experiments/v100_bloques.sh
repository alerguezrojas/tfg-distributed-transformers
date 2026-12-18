#!/bin/bash
# Estudio bloque a bloque (docs/performance_model.md §9) en la V100 de VERODE: los mismos nueve runs
# que en la RTX 3060 Ti (DermaMNIST a 224 px, AMP, 3 épocas, --xray), sin pesos preentrenados (no
# cambian el tiempo), y después el paso limpio de referencia (benchmark sin monitor ni radiografía).
#   srun -p batch -w verode21 -n 1 --cpus-per-task=8 -t 01:30:00 -J bloques bash cluster/experiments/v100_bloques.sh
# Luego, en el PC: python scripts/block_time_study.py logs/verode/medmnist_derma/single --markdown --write
set -uo pipefail
WT=${WT:-$HOME/paravit-bloques}
PY=${PY:-$HOME/tfg-distributed-transformers/.venv/bin/python}
cd "$WT" || exit 1
CONFIGS="vit_tiny_patch16_224:128 vit_small_patch16_224:32 vit_small_patch16_224:64 vit_small_patch16_224:128
         deit3_small_patch16_224:64 vit_base_patch16_224:32 convnext_tiny:32 resnet50:64
         swin_tiny_patch4_window7_224:32"
COMMON=(--config configs/medmnist_derma_local.yaml --set model.pretrained=false --set training.precision=amp)
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
for mb in $CONFIGS; do
  m=${mb%%:*}; b=${mb##*:}
  echo "=== radiografía $m b$b $(date '+%H:%M')"
  "$PY" scripts/train_single_gpu.py "${COMMON[@]}" --set training.epochs=3 --set model.name="$m" \
    --set training.batch_size="$b" --trace simple --monitor --xray 2>&1 | tail -1
done
for mb in $CONFIGS; do
  m=${mb%%:*}; b=${mb##*:}
  echo "=== paso limpio $m b$b $(date '+%H:%M')"
  "$PY" scripts/benchmark.py "${COMMON[@]}" --model "$m" --batch-sizes "$b" --trace-modes off --device 0 \
    2>&1 | grep -E "^\s*$b\s+off" | head -1
done
echo "=== fin $(date '+%d/%m %H:%M')"
