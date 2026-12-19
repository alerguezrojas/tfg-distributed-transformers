#!/bin/bash
# Primer entrenamiento conjunto real de MatViT (docs/performance_model.md §10, "Con datos") en la
# V100 de VERODE: lo mismo que en la RTX 3060 Ti (PathMNIST a 224 px, AMP, lote 128, 5 épocas,
# semillas 42, 43 y 44, pesos preentrenados de vit_small_patch16_224): el modelo conjunto y una red
# independiente por ancho del FFN, con el mismo presupuesto de épocas. Después, el test de cada uno
# (el conjunto, en sus cuatro anchos). Una semilla tarda algo más de una hora.
#   SEEDS="43 44" srun -p batch -w verode21 -n 1 --cpus-per-task=8 -t 03:00:00 -J matvit \
#     bash cluster/experiments/v100_matvit.sh
# Luego, en el PC: python scripts/matvit_joint_study.py logs/verode/medmnist_path/single \
#   --gpu "Tesla V100" --seeds 42 43 44
set -uo pipefail
WT=${WT:-$HOME/paravit-bloques}
PY=${PY:-$HOME/tfg-distributed-transformers/.venv/bin/python}
cd "$WT" || exit 1
MODELS=${MODELS:-"matvit_small_patch16_224 vit_small_patch16_224 matvit_small_patch16_224.ffn50
        matvit_small_patch16_224.ffn25 matvit_small_patch16_224.ffn12"}
SEEDS=${SEEDS:-42}
CFG=configs/medmnist_path_local.yaml
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
for s in $SEEDS; do
for m in $MODELS; do
  marca=$(mktemp)
  echo "=== entrenamiento $m semilla $s $(date '+%H:%M')"
  "$PY" scripts/train_single_gpu.py --config "$CFG" --set model.name="$m" \
    --set training.precision=amp --set training.seed="$s" 2>&1 | tail -1
  ck=$(find -L checkpoints -name best.pt -newer "$marca" -path "*/$m/*" | head -1)
  rm -f "$marca"
  if [ -z "$ck" ]; then echo "sin checkpoint de $m"; continue; fi
  extra=()
  [ "$m" = matvit_small_patch16_224 ] && extra=(--ffn-width all)
  echo "=== test $m semilla $s $(date '+%H:%M')"
  "$PY" scripts/eval.py --config "$CFG" --checkpoint "$ck" --output \
    ${extra[@]+"${extra[@]}"} 2>&1 | grep -E "Accuracy|AUC|Resultados"
done
done
echo "=== fin $(date '+%d/%m %H:%M')"
