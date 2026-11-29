#!/bin/bash
# Cola del 29-30/11/2026 en verode21: mosaicos de 36 tiles de 256 px a su resolución completa
# (1536 px, sin reducir), la de las mejores soluciones de PANDA. A 1024 px la mejora de más
# tejido y más resolución ya se vio con Swin-T y ViT-B; aquí, tres arquitecturas que a 1536 px
# caben en tiempo (estimación del predictor, corregida con los runs reales a 1024 px: 2-4 h cada
# una; ViT-B no, ~16 h): ConvNeXt-T in22k (la mejor CNN de la criba a 512 px), EfficientNet-B0
# (la red de casi todos los equipos punteros) y SwinV2-T (ventana 8: 1536/32 es múltiplo de 8).
# Una semilla cada una (exploración). Cada run: entrenamiento, eval normal y TTA x8.
set -uo pipefail
WT=$HOME/tfg-distributed-transformers
PY=$WT/.venv/bin/python
OUT=$HOME/paravit_runs
W=24
SWIN=swin_tiny_patch4_window7_224
cd "$WT"

best_of() { find "$OUT/$1/ckpt" -name best.pt -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2; }

evaluate() {   # nombre config tta [--set ...]
    local name=$1 cfg=$2 tta=$3; shift 3
    local best; best=$(best_of "$name")
    [ -n "$best" ] || { echo "FALLO sin best.pt $name"; return; }
    local suf=""; [ "$tta" -gt 1 ] && suf="_tta$tta"
    for split in test val; do
        $PY scripts/eval.py --checkpoint "$best" --config "$cfg" --split "$split" --tta "$tta" \
            --set "data.num_workers=$W" "$@" --save-predictions "$OUT/$name/${split}_preds$suf.npz" \
            > "$OUT/$name/eval_${split}$suf.out" 2>&1 || echo "FALLO eval $split tta$tta $name"
    done
    echo "$name tta$tta: $(grep -h -i 'QWK (cuadr' "$OUT/$name/eval_test$suf.out" | head -1)"
}

train() {      # nombre config semilla [--set ...]
    local name=$1 cfg=$2 seed=$3; shift 3
    mkdir -p "$OUT/$name"
    echo "=== $name ($cfg, semilla $seed, $*) $(date '+%d/%m %H:%M')"
    $PY scripts/train_single_gpu.py --config "$cfg" --model "$SWIN" --seed "$seed" --precision amp \
        --set "data.num_workers=$W" --set "checkpoint.dir=$OUT/$name/ckpt" "$@" \
        --trace simple --fn energy > "$OUT/$name/train.out" 2>&1 || { echo "FALLO entrenamiento $name"; return 1; }
}

run() {        # nombre config semilla modelo [--set ...]
    local name=$1 cfg=$2 seed=$3 model=$4; shift 4
    SWIN=$model
    if train "$name" "$cfg" "$seed" "$@"; then
        evaluate "$name" "$cfg" 1 "$@"
        evaluate "$name" "$cfg" 8 "$@"
    fi
}
C36=configs/train_panda_36.yaml
# Lote 16 no cabe en 32 GB a 1536 px (OOM en las tres el 29/11): lote 8 con dos pasos de
# acumulación (el mismo lote global de 16 y el mismo lr). Sonda en la V100 (lote 8, AMP; pico de
# memoria y s/paso): ConvNeXt-T 22,4 GiB y 0,56 s; EfficientNet-B0 15,9 GiB y 0,33 s; SwinV2-T no
# cabe sin gradient checkpointing (con él, 9,7 GiB y 1,19 s), así que solo SwinV2-T lo usa.
R1536=(--set data.image_size=1536 --set model.img_size=1536 --set training.batch_size=8
       --set training.grad_accum_steps=2)
CKPT=(--set training.grad_checkpointing=true)
run convnext36_1536_s42 $C36 42 convnext_tiny.fb_in22k "${R1536[@]}"
run effb0_36_1536_s42 $C36 42 efficientnet_b0 "${R1536[@]}"
run swinv2_36_1536_s42 $C36 42 swinv2_tiny_window8_256 "${R1536[@]}" "${CKPT[@]}"
echo "=== fin $(date '+%d/%m %H:%M')"
