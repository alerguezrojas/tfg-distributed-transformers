#!/bin/bash
# Cola del 30/11/2026 en verode21: runs con TODAS las opciones de registro para que cada sección
# de la web tenga datos (Inspector completo, Run results con per-class, confusiones y batch,
# Compare con energía y tiempos, Cost model con estudio de convergencia, bloque de test en
# Overview). Inventario de qué opción alimenta cada vista: docs/roadmap.md, "Estado actual".
#
#   PANDA (ordinal, multiclase): Swin-T y ViT-S, 16 tiles a 512 px, semilla 42, AMP.
#   BigEarthNet (multietiqueta): ViT-S en el subconjunto demo, traza deep.
#   Benchmark de Swin-T en PANDA con estudio de convergencia.
#
# Uso (desde el nodo de login, dentro de tmux):
#   srun -p batch -w verode21 -n 1 --cpus-per-task=32 -t 0-10:00:00 -J v100web \
#       bash cluster/experiments/v100_web_completo.sh > ~/paravit_runs/queue_web_30112026.out 2>&1
set -uo pipefail
WT=${WT:-$HOME/paravit_diag}                                   # worktree con el código
PY=${PY:-$HOME/tfg-distributed-transformers/.venv/bin/python}  # .venv del repo principal
OUT=${OUT:-$HOME/paravit_runs/web}
W=24
FULL=(--monitor --trace simple --layers confusion,batch-monitor,hooks --fn energy,timing
      --inspect model-summary,grad-monitor,batch-table,anomalies --precision amp --seed 42)
cd "$WT"
mkdir -p "$OUT"

run() {        # nombre config [opciones extra de train...]
    local name=$1 cfg=$2; shift 2
    mkdir -p "$OUT/$name"
    echo "=== $name ($cfg $*) $(date '+%d/%m %H:%M')"
    if $PY paravit.py train --strategy single --config "$cfg" "${FULL[@]}" "$@" \
        --set "data.num_workers=$W" --set "checkpoint.dir=$OUT/$name/ckpt" \
        > "$OUT/$name/train.out" 2>&1; then
        local best; best=$(find "$OUT/$name/ckpt" -name best.pt | head -1)
        local model_args=(); local args=("$@")
        for i in "${!args[@]}"; do
            case "${args[$i]}" in --model|--set) model_args+=("${args[$i]}" "${args[$((i+1))]}");; esac
        done
        # --output y --save-predictions sin ruta: test_<sello>.csv y test_preds_<sello>.npz en la
        # carpeta de logs del run (la web los asocia por sello).
        $PY scripts/eval.py --checkpoint "$best" --config "$cfg" --split test "${model_args[@]}" \
            --set "data.num_workers=$W" --output --save-predictions \
            > "$OUT/$name/eval_test.out" 2>&1 || echo "FALLO eval $name"
        echo "$name: $(grep -h -i -E 'QWK \(cuadr|macro.?F1|AUC' "$OUT/$name/eval_test.out" | head -2 | tr '\n' ' ')"
    else
        echo "FALLO entrenamiento $name"
    fi
}

run panda_swint_web configs/train_panda.yaml --model swin_tiny_patch4_window7_224
run panda_vits_web configs/train_panda.yaml
$PY -c "import pandas as pd; d = pd.read_parquet('$HOME/datasets/bigearthnet/metadata_demo.parquet'); \
print('BigEarthNet demo:', len(d), 'filas')" || true
run ben_vits_web configs/train.yaml --model vit_small_patch16_224 --epochs 8 \
    --set data.metadata=metadata_demo.parquet --set training.warmup_epochs=1 --trace deep

echo "=== benchmark $(date '+%d/%m %H:%M')"
$PY paravit.py benchmark --model swin_tiny_patch4_window7_224 --config configs/train_panda.yaml \
    --batch-sizes 16,32 --convergence-study --study-steps 60 > "$OUT/benchmark.out" 2>&1 \
    || echo "FALLO benchmark"
echo "=== fin $(date '+%d/%m %H:%M')"
