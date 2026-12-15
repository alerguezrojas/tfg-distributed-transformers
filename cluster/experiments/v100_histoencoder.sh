#!/bin/bash
# HistoEncoder en PANDA con 36 tiles a 1024 px (verode21, V100): ¿aporta el preentrenamiento en
# próstata cuando la entrada ya tiene detalle? Control: la misma red (XCiT-S/16) con los pesos de
# ImageNet. Misma receta que los runs de Swin-T y ViT-B a 1024 px del 27-29/11/2026. Cada run:
# entrenamiento y test sin TTA y con TTA x8.
#
# Uso (desde el nodo de login, en tmux):
#   srun -p batch -w verode21 -n 1 --cpus-per-task=32 -t 3-00:00:00 -J histo \
#       bash cluster/experiments/v100_histoencoder.sh > ~/paravit_runs/queue_histo.out 2>&1
set -uo pipefail
WT=${WT:-$HOME/paravit-dic}                                    # worktree con el código
PY=${PY:-$HOME/tfg-distributed-transformers/.venv/bin/python}  # .venv del repo principal
OUT=${OUT:-$HOME/paravit_runs/histo}
CFG=configs/train_panda_36.yaml
COMMON=(--set data.num_workers=24 --set data.image_size=1024 --set model.img_size=1024)
export HF_HUB_DISABLE_PROGRESS_BARS=1
cd "$WT"

run() {        # nombre modelo semilla
    local name=$1 model=$2 seed=$3
    mkdir -p "$OUT/$name"
    echo "=== $name ($model, semilla $seed) $(date '+%d/%m %H:%M')"
    $PY paravit.py train --strategy single --config "$CFG" --model "$model" --seed "$seed" \
        --precision amp --monitor --fn energy "${COMMON[@]}" --set "checkpoint.dir=$OUT/$name/ckpt" \
        > "$OUT/$name/train.out" 2>&1 || { echo "FALLO entrenamiento $name"; return; }
    local best; best=$(find "$OUT/$name/ckpt" -name best.pt | head -1)
    $PY scripts/eval.py --checkpoint "$best" --config "$CFG" --model "$model" "${COMMON[@]}" \
        --output --save-predictions > "$OUT/$name/eval_test.out" 2>&1 || echo "FALLO eval $name"
    $PY scripts/eval.py --checkpoint "$best" --config "$CFG" --model "$model" "${COMMON[@]}" --tta 8 \
        --save-predictions "$OUT/$name/test_preds_tta8.npz" > "$OUT/$name/eval_test_tta8.out" 2>&1 \
        || echo "FALLO eval TTA $name"
    echo "$name: $(grep -h -i 'QWK (cuadr' "$OUT/$name"/eval_test*.out | tr '\n' ' ')"
}

for seed in ${SEEDS:-42 43 44}; do
    run "histo_s_1024_s$seed" histoencoder_prostate_s "$seed"
    run "xcit_in1k_1024_s$seed" xcit_small_12_p16_224.fb_in1k "$seed"
done
echo "=== fin $(date '+%d/%m %H:%M')"
