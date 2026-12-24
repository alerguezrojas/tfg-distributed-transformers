# Analytic performance model

`src/performance_model.py` predicts training **time, speedup, memory and the
bottleneck** for any combination of *(strategy, model, GPU, number of GPUs,
dataset size, batch, precision)* **without running a benchmark**. It generalizes
the feasibility checker — which until now needed a real measurement on the target
machine — into a closed-form predictor, as requested by the tutor.

It is a pure module (no torch, no GPU, no I/O), so it is fully unit-testable and
runs instantly. If a real measured throughput is available it can be passed in to
**calibrate** the prediction (it overrides the estimate).

---

## 1. Parameters

| Symbol | Meaning | How it is obtained |
|--------|---------|--------------------|
| `N`    | train images per epoch | input |
| `n`    | number of GPUs (ranks) | input |
| `b`    | batch size per GPU | input (global batch ÷ n for DDP) |
| `P`    | model parameters | `MODEL_TABLE`, or an automatic profile (§7) |
| `r_c`  | pure compute throughput (img/s, 1 GPU) | **estimated from specs** |
| `r_io` | disk read throughput (img/s) | `DISK_RIO` table or a real probe |
| `π`    | precision / Tensor-core speedup | `GPU_TABLE` (fp32 → 1) |
| `β`    | all-reduce bus bandwidth (B/s) | measured per GPU (`allreduce_busbw_gbs`: T4 on Kaggle 4.05 GB/s), else NVLink / PCIe nominal × 0.5 |
| `φ`    | NFS penalty | 1.3 on the cluster, 1.0 local |

### Estimating `r_c` without a benchmark (the key piece)

```
r_c(fp32) = MFU · TFLOPS_fp32(gpu) / FLOPs_train(model)
r_c(prec) = π(gpu, prec) · r_c(fp32)
FLOPs_train = 3 · FLOPs_forward      (forward + backward ≈ 3× forward)
```

`MFU` (model-FLOPs utilization) is the calibration constant of this form. It is fitted
so the model reproduces the real measurements: vit_base on a T4 (fp32) measured
**≈ 26 img/s**, and with `FLOPs_train = 3 × 17.6 GFLOP` and the T4's `8.1` fp32
TFLOPS that pins **MFU ≈ 0.17**.

`π` is the *measured* Tensor-core speedup per GPU (T4 = 3.8, RTX 3060 Ti = 2.54),
not the raw fp16/fp32 TFLOPS ratio (which is ~8× and never reached in practice).

**Three terms (`amp` since 23/11/2026, `fp32` since 24/12/2026).** In these two precisions `r_c` comes
from the three-term model of section 8 instead, with coefficients for each, when the model has a
saved-activation figure (`bf16` and `tf32`, not measured, keep MFU × π):

```
1 / r_c(prec) = a·F + b·A + d/B     (F: GFLOPs fwd, A: GB saved by autograd, B: images per step)
```

That adds the memory traffic the FLOPs-only form misses (Swin, CNNs, EfficientNet). A measured `r_c`
always wins.

---

## 2. Master formula — DDP train epoch

```
T(N, n) = φ · [ max( N/(π·r_c·n) , N/r_io )  +  (2(n−1)/n · 4P/β)·⌈N/(b·n)⌉ ]
               \________ compute ∥ disk ________/   \_______ gradient sync _______/
```

* compute and disk run **at the same time** → the **slower** one counts (`max`);
* the gradient all-reduce runs **after** → it is **added**. A ring all-reduce over `n` GPUs
  moves `2(n−1)/n` of the `4P` bytes of fp32 gradients through each link per batch, and `β` is
  the bus bandwidth that the links sustain (nccl-tests convention, `scripts/measure_allreduce.py`).
  Its overlap with the backward pass (DDP buckets) is not modelled, so the term is an upper bound.
  `β` is measured only for the T4 pair on Kaggle (4.05 GB/s with large messages, 4.01 GB/s with
  16 MB, close to DDP's 25 MB buckets; 2 GPUs only, n > 2 is an extrapolation). Every other GPU
  uses its nominal interconnect derated by half (`NOMINAL_ALLREDUCE_DERATE`), which keeps its
  prediction where it was with 2 GPUs (with 4 or 8 the term grows to 1.5-1.75× the former
  `8P/β`), and the prediction carries a note: the measured T4 pair sustained a
  quarter of its nominal. With gradient accumulation (`grad_accum_steps = k`) DDP only syncs once
  per group, so the term overestimates by about k (not modelled yet).
  *(Until 24/11/2026 the term was `8P/β` with the PCIe nominal 16 GB/s; the measured T4 pair on
  Kaggle sustains 4.05 GB/s and the ring formula halves the bytes for n = 2. The model-parallel and
  heterogeneous strategies keep the old coarse `8P/β` term, with which they were calibrated.)*

### Speedup and the three regimes

```
S(n) = T(N,1)/T(N,n)
```

| Regime | Condition | Limit | Example |
|--------|-----------|-------|---------|
| **Compute-bound** | `r_c ≪ r_io`, sync ~ 0 | `S(n) → n` (≈linear) | vit_base |
| **I/O-bound** | `r_io ≪ r_c` | `S(n) → 1` (disk dominates) | vit_tiny |
| **Sync-bound** | big model / low β | sync dominates → S flattens | vit_large multi-node |

Defining the serial fraction `s = (non-scaling part)/(T(1)/φ)`, this **is** Amdahl
`S(n) = 1/(s + (1−s)/n)` — which is why the dashboard overlays Linear / Amdahl /
Gustafson on the predicted curve.

### Variants per strategy

* **single** (`n=1`): `T = φ · max(N/(π·r_c), N/r_io)` — no sync.
* **ddp**: the master formula.
* **precision/AMP**: `π` scales **only** compute. So DDP+AMP does **not** multiply
  (measured 5.97× < 1.96 × 3.80 = 7.4×): shrinking compute makes sync weigh more,
  so DDP efficiency drops 98% → 78%.
* **model-parallel** (naive pipeline): stages serialize → `T ≈ N/r_c + transfer ≥
  T_single` → `S ≈ 1`. It does not accelerate; it exists to **fit models too big
  for one GPU** (vit_large OOMs on one T4, trains split across two).
* **pipeline** (GPipe, since 24/11/2026): the same split into `p = n` stages, but each batch
  goes through in `m` micro-batches, so while stage 1 runs micro-batch `i`, stage 0 runs `i+1`.
  Each GPU idles `(p−1)/(m+p−1)` of the step (the *bubble*):
  `T ≈ N/r_c' · (m+p−1)/(m·p) + transfer`, with `1/r_c' = 1/r_c(b) + c·(m−1)/b`: the
  throughput of the **full** batch `b` (the fixed cost per step `d` of the three-term model is
  paid once per step) plus `c = PIPELINE_MICRO_BATCH_COST_S = 3.4 ms` per extra micro-batch.
  So `S ≈ m·p/(m+p−1)` (1.6× with 2 GPUs and 4 micro-batches) when the stages are balanced and
  `c` is small next to the compute of a micro-batch. Power per GPU is linear in the busy
  fraction, `train_power_w · (0.664 + 0.390 · m/(m+p−1))` (naive model parallelism is `m = 1`).
  **Calibrated and validated on 2 × T4 (24/11/2026, Kaggle, ViT-B, 512 px;
  [panda.md](datasets/panda.md#pipeline-gpipe-en-las-dos-t4-24112026)):**
  `c` and the power line are fitted to the batch-16 runs with `m` = 1/2/4/8 and checked out of
  sample on two runs with 1-image micro-batches (`m = 16` at batch 16, `m = 8` at batch 8):

  | Run | Epoch time, measured | Predicted | Error | Power (2 GPU), measured | Predicted |
  |---|---|---|---|---|---|
  | model parallel (`m = 1`) | 430 s | 455 s | +6 % | 109.7 W | 110.0 W |
  | `m = 2` | 335 s | 351 s | +5 % | 118.8 W | 118.3 W |
  | `m = 4` | 296 s | 301 s | +1 % | 125.0 W | 124.9 W |
  | `m = 8` | 282 s | 278 s | −1 % | 129.2 W | 129.4 W |
  | `m = 16`, batch 16 (validation) | 287 s | 272 s | **−5 %** | 131.7 W | 132.0 W |
  | `m = 8`, batch 8 (validation) | 306 s | 296 s | **−3 %** | 132.0 W | 129.4 W |

  Before (fixed cost `d` charged to every micro-batch, interpolated power) the validation runs
  erred +19 %; charging `d` once per step and nothing per micro-batch, −10 % and −8 %. Caveat:
  the value of `c` is fitted without the validation runs, but the *form* (a cost per micro-batch)
  was chosen after seeing them (16 micro-batches ran slower than 8). The predictor caps `m` at the
  batch size, as `ModelParallelViT` does, and notes that power and `c` are extrapolated outside
  the T4 with AMP. The
  measured speedups over one T4 are ×1.38, ×1.56 and ×1.64 with 2, 4 and 8 micro-batches (ideal
  ×1.33, ×1.60, ×1.78), despite the host-staged copy between the T4s. Naive model parallelism ran
  7 % *faster* than one T4: the 70 W cap throttles a fully busy T4 to 720 MHz, while each
  half-busy T4 stays under it (and that is why the power fraction exceeds 1 near `busy = 1`:
  the reference 64 W is a capped single T4). The stages are unbalanced (GPU 0 at 88 % vs GPU 1 at
  74 % with m = 8). Both constants come from the T4 only. The implementation has 2 stages;
  `--layers hooks` synchronizes CPU and GPU on every layer and cancels the overlap.
* **VRAM of the split strategies**: each GPU holds `1/p` of the weights, optimizer state and
  activations (GPipe keeps those of every micro-batch until the backward), plus its own CUDA
  overhead. Before 24/11/2026 the predictor put the whole model on one GPU and flagged OOM in the
  very case the strategy exists for (vit_large, batch 48, fp32 trained split over 2 × T4:
  `logs/kaggle/model_parallel/vit_large_patch16_224/train_10062026_214332`).
* **heterogeneous** (GPU + CPU, synchronous DDP): the slowest rank sets the pace.
  Ceiling `S ≤ 1 + r_CPU/r_GPU ≈ 1.02×`; in practice 0.12× from the synchronous
  barrier + gloo/Ethernet overhead. Imbalanced hardware penalizes.

### Dataset en memoria (20/12/2026)

`r_io` mide leer y decodificar **un fichero por imagen** (los TIFF de BigEarthNet: unas 130 img/s
en SSD). Un dataset que se carga entero en memoria no hace eso: MedMNIST lee su `.npz` una vez y
cada `__getitem__` toma una fila de un array. Hasta ahora el predictor le ponía igualmente el suelo
de SSD y daba la época por limitada por el disco. La ficha del dataset
(`DatasetCard.in_memory`, `src/data/cards.py`) dice ahora si se carga en memoria; entonces
`run_estimate` pasa `disk_type="ram"`, que en `DISK_RIO` es `inf`: sin suelo de disco, la época es
cómputo más sincronización. En el formulario del predictor y en la CLI es el disco `ram`
("dataset en memoria"). Los datasets traídos de Hugging Face van en un solo fichero de imágenes pequeñas y tampoco lo
tienen ([comprobación](datasets/huggingface.md#cuánto-tarda)).

**Validación (fuera de muestra: no se ajusta nada).** Los 82 runs de MedMNIST de `logs/` con todo
lo que el predictor necesita (DermaMNIST 38, PathMNIST 34, ChestMNIST 5 y BreastMNIST 5; 3060 Ti, V100 y T4; ViT, DeiT,
Swin, ConvNeXt, ResNet-50 y MatViT), comparando la época predicha con la medida (mediana sin la
primera época), como en `/predictor/runs`:

| | Runs | \|error\| mediano, con el suelo de SSD | Sin suelo | Error con signo, mediana |
|---|---|---|---|---|
| Todos | 82 | 366 % | **18,5 %** | −8,4 % |
| V100 | 24 | | 8,5 % | −3,1 % |
| 3060 Ti | 52 | | 19,0 % | −17,8 % |
| T4 | 6 | | 24,7 % | +24,7 % |

46 de los 82 quedan a menos del 20 %. Lo que queda es sobre todo **corto en la 3060 Ti y en redes
pequeñas** (ViT-Ti en fp32, −20 a −30 %; cuatro runs de ViT-Ti en AMP con la inspección completa
—monitor, capas, arquitectura y activaciones—, −85 a −89 %, porque sus épocas medidas incluyen ese
coste): el coste fijo por paso y el de preparar cada imagen
(`ToTensor` y redimensionar de 28-224 px a 224 px en los procesos de carga) no son cero aunque los
datos estén en memoria. MatViT conjunto sale +27 a +36 % por lo ya visto en §10 (el predictor
exagera lo que cuesta ensanchar el FFN). Los 148 runs de otros datasets no cambian.

---

## 3. Memory model (OOM prediction)

```
VRAM ≈ weights+grad+optimizer(P, precision) + activations(P, batch) + overhead
     = 16·P  (+ 2·P fp16 copy for AMP)  +  k · P · batch  +  0.6 GB
```

`k = 0.86e-9 GB / (param · image)` is fitted to the precisely measured
`vit_large = 13.78 GB at batch 32 on a T4`. It predicts the largest batch that
fits and flags OOM for any (model, GPU).

> **29/11/2026:** la parte de activaciones de esta fórmula se sustituye, cuando el modelo tiene
> los bytes guardados medidos, por la de [§3.1](#31-memoria-con-los-bytes-guardados-29112026).
> Lo de arriba queda para los modelos sin esa medida.

### 3.1 Memoria con los bytes guardados (29/11/2026)

**Por qué.** La regla por FLOPs de `estimate_act_gb_per_img` (y la cifra por imagen de la tabla)
no crece con la resolución ni distingue la arquitectura: en la V100 de VERODE, con 1536 px, lote 8
y AMP, predecía 8,7 GB para ConvNeXt-T (medido 22,4 GiB) y 1,7 GB para EfficientNet-B0 (medido
15,9 GiB), y SwinV2-T, que no cabe en 31,7 GiB, salía con 4,8 GB. Los bytes que autograd guarda
por imagen (`ModelSpec.saved_gb_per_img`, ya medidos para el término de tráfico del throughput)
sí crecen con los píxeles y con la arquitectura.

**Fórmula** (`estimate_vram_gb`, cuando `saved_gb_per_img` existe):

```
pico = 16·P (+ 2·P con AMP)  +  K · saved_gb_per_img · lote        [GB, P en parámetros]
K    = 0,99 (fp32/tf32) · 0,52 (AMP/bf16) · 0,64 (AMP, familia Swin)
```

> **19/12/2026:** en AMP/bf16, si el modelo tiene los bytes guardados **contados bajo autocast**
> (`saved_amp_gb_per_img`), el pico es `16·P + 1,02 · saved_amp · lote`, con una sola `K` para
> todas las familias; ver [«Bajo autocast»](#bajo-autocast-19122026) al final de esta sección. La
> fórmula de arriba queda para fp32 y para los modelos sin esa medida (maxvit).

Cada `K` es el ajuste de mínimos cuadrados sobre el error relativo con **todos los puntos de su
grupo** (misma regla en las dos precisiones: fp32 0,9917 con 39 puntos; AMP 0,5242 con los 93 de
modelos sin ventanas, maxvit incluido; AMP con ventanas 0,6421 con los 18 de Swin y SwinV2). Sin
término constante: el ajuste libre dio un intercepto de −0,02 GB. El pico que se ajusta es el de
`torch.cuda.max_memory_allocated`, así que **no suma** los 0,6 GB de `CUDA_OVERHEAD_GB` (el
contexto de CUDA, 0,3-0,5 GB, queda cubierto por el margen de `USABLE_VRAM_FRACTION`). Sin
`saved_gb_per_img` se usa la fórmula de siempre.

*Alternativa descartada: la media de los ajustes por modelo* (fp32 0,975; da el mismo peso a cada
modelo en vez de a cada punto, y los ResNet y EfficientNet, con más puntos, tiran de la
otra). Se fijó la regla por puntos en las dos precisiones antes de mirar qué cambiaba. La
diferencia práctica: con 0,99, vit_large con lote 32 en la T4 (13,78 GB medidos, cabe) se predice
con 14,74 GB frente a 14,72 utilizables, es decir, OOM (un fallo del 0,1 %, con el 7 % de
sobreestimación); con 0,975 cabría. Y resnet50 a 512 px con lote 16 en la 3060 Ti (OOM medido)
sale OOM con 0,99 (7,49 GB) y por poco también con 0,975.

**Qué familia lleva el 0,64.** Los nombres base que empiezan por `swin_` o `swinv2` (se excluye
`hiera_*_abswin_*`, que contiene «swin»). Solo están calibrados `swin_tiny_patch4_window7_224` y
`swinv2_tiny_window8_256`: `swinv2_cr_*` y `swin_s3_*` casan con el prefijo y reciben el 0,64 sin
haberse medido. maxvit (K medido 0,44, 2 puntos a 512 px) no es de esta familia y va con el 0,52
general, así que se sobrepredice (+23 %). Bajo AMP las ventanas guardan más porque las copias de
las particiones y su LayerNorm/softmax siguen en fp32; en fp32 Swin sigue el `K` común.

**Qué mide cada fuente.** Los CSV de `throughput_*.csv` y `logs/*/benchmark/*.csv` guardan
`peak_vram_gb` = `torch.cuda.max_memory_allocated / 1e9` (**GB decimales**, sin contexto de CUDA
ni caché; el benchmark usa AdamW y 19 clases). La sonda de 1536 px
(`cluster/benchmark/probe_memoria.py`, salida en `docs/research/datos/sonda_memoria_1536_v100.csv`)
da el mismo contador pero en **GiB** (×1,0737 para pasarla a GB); se convierte antes de comparar.
Ninguna fuente usa `nvidia-smi`.

**Calibración (in-sample).** 150 medidas (`docs/research/datos/memoria_bytes_guardados.csv`, con
los parámetros y los bytes guardados de cada modelo a su resolución y el fichero de origen de cada
una): 111 en AMP (3060 Ti, T4 y V100; 13 modelos; 224, 384 y 512 px; lotes 8-64) y 39 en fp32 (las
tres GPU; 224 y 512 px; lotes 8-128). Error absoluto medio / máximo:

| Medidas | Modelo de siempre | Con los bytes guardados |
|---|---|---|
| AMP, 111 puntos | 45 % / 123 % | **3,9 % / 17,5 %** (maxvit a 512 px) |
| fp32, 39 puntos | 24 % / 85 % | **2,3 % / 7,5 %** |
| AMP en 3060 Ti / T4 / V100 | 42 / 48 / 48 % | 4,0 / 3,7 / 4,1 % |
| AMP a 224 / 384 / 512 px | 46 / 30 / 49 % | 3,2 / 4,7 / 5,1 % |

El modelo de siempre pierde sobre todo con CNN y Swin a 512 px (EfficientNet-B3 y SwinV2 salían
con 1,9 y 2,3 GB frente a 7,4 y 8,0 medidos) y por el 0,6 GB fijo en los modelos pequeños a 224 px.
Dejando fuera una resolución, el ajuste de `K` (AMP, sin Swin) sin ella predice esos puntos con un
error medio del 3,6 % (224 px), 5,0 % (384) y 5,6 % (512, máximo 18 %).

**Validación 1 (out-of-sample): sonda de 1536 px, lote 8, AMP, V100 de 32 GB**, sin tocarla al
calibrar (lo más grande de la calibración está a 512 px). `saved_gb_per_img` a 1536 px es el de
512 px ×9. Son **dos puntos con pico más el de OOM**:

| Modelo | `saved` (GB/img) | Medido | Modelo de siempre | Con los bytes guardados |
|---|---|---|---|---|
| ConvNeXt-T | 5,132 | 22,4 GiB (24,05 GB) | 8,7 GB (−64 %) | **21,9 GB (−9 %)** |
| EfficientNet-B0 | 4,147 | 15,9 GiB (17,07 GB) | 1,7 GB (−90 %) | **17,3 GB (+1,5 %)** |
| SwinV2-T | 6,543 | OOM en 31,7 GiB | 4,8 GB: cabe | **34,0 GB: no cabe** |
| Error medio de los dos con pico | | | 77 % | **5,3 %** |

Los picos medidos pasan de infrapredecirse por un factor de 3 a 10 a quedar a menos del 10 %. El
cociente pico/(8·saved) crece algo con la resolución (0,59 en ConvNeXt-T a 1536 px frente a 0,545
de media en 224-512 px), de ahí el −9 %.

**SwinV2-T está en el borde.** Físicamente el pico predicho (34,0 GB) apenas supera lo que mide
`total_vram_gb` de la tarjeta (34,08 GB), así que no es una predicción holgada. El predictor lo
rechaza con margen porque `GPU_TABLE` guarda la V100 con **32 GB nominales** (34,0 > 29,4
utilizables, y también > 32). Un solo punto no valida el factor de Swin, que sale de 18 medidas a
224-512 px. Nota general: las capacidades de `GPU_TABLE` (32/16/8 GB) son nominales, no los GB
decimales que miden `total_vram_gb` o `nvidia-smi` (V100 34,08; T4 15,64; 3060 Ti 8,2), y la
frontera de «cabe / no cabe» depende de ello; pasarlas a medidas queda pendiente (roadmap).

**Validación 2: la frontera con los 10 OOM medidos** de `throughput_fp32_3060ti.csv` (fp32, 3060 Ti,
8 GB nominales = 7,36 utilizables; no estaban en la calibración, que usa solo picos de ejecuciones
que cabían; `docs/research/datos/memoria_oom_fp32_3060ti.csv`):

| Modelo | px | Lote | Predicho (GB) | Antes (GB) | Nuevo | Antes |
|---|---|---|---|---|---|---|
| eva02_small | 512 | 16 | 8,62 | 3,38 | OOM, acierto | cabe, fallo |
| swin_tiny | 512 | 16 | 9,81 | 2,92 | OOM, acierto | cabe, fallo |
| convnext_tiny | 512 | 16 | 9,48 | 5,21 | OOM, acierto | cabe, fallo |
| resnet50 | 512 | 16 | 7,49 | 4,86 | OOM, acierto | cabe, fallo |
| efficientnet_b0 | 512 | 16 | 7,36 | 1,78 | OOM, acierto (en el límite) | cabe, fallo |
| tf_efficientnetv2_s | 512 | 16 | 13,08 | 3,97 | OOM, acierto | cabe, fallo |
| vit_base | 512 | 16 | 11,11 | 7,74 | OOM, acierto | OOM, acierto |
| efficientnet_b3 | 512 | 16 | 14,28 | 2,54 | OOM, acierto | cabe, fallo |
| convnext_tiny | 224 | 64 | 7,36 | 7,72 | OOM, acierto (en el límite) | OOM, acierto |
| swin_tiny | 224 | 64 | 7,23 | 4,05 | **cabe, fallo** | cabe, fallo |

El modelo nuevo clasifica bien **9 de 10** (el antiguo, 2 de 10). Falla `swin_tiny` a 224 px con
lote 64 (predicho 7,23 GB frente a 7,36 utilizables) y dos aciertos están pegados al umbral
(efficientnet_b0 a 512 px y convnext_tiny a 224 px con lote 64). El único fallo es decir que cabe
cuando no cabe. No hay medidas de configuraciones que quepan justo debajo del umbral en esta
tabla, así que valida el lado «no cabe» y no estima la tasa de falsos OOM.

**Modelos de `MODEL_TABLE` a 224 px.** También usan la fórmula nueva: sus cifras por imagen se
ajustaron a mano con un 0,6 GB de contexto y un 0,6 de AMP que no salen de ninguna medida, y
sobrepredecían (AMP: +58 % de media sobre las 37 medidas de la tabla a 224 px; fp32: +23 %). Con
los bytes guardados el error medio es 5,2 % (AMP) y 2,5 % (fp32). Los dos puntos de partida:
`vit_large` fp32 lote 32 en la T4 pasa a predecirse OOM (ver arriba) y `resnet50` fp32 lote 96 en
la T4 da 8,61 GB frente a 8,64 medidos (antes 10,61). Cambian por ello las cifras de VRAM fijadas
en `test_model_profile.py`; el tiempo y la energía no se mueven.

**Gradient checkpointing: pendiente.** La sonda da 6,3 / 5,3 / 9,7 GiB con checkpointing
(ConvNeXt-T, EfficientNet-B0, SwinV2-T; 0,68 / 0,43 / 1,19 s por paso frente a 0,56 / 0,33 / OOM),
pero con tres puntos y sin saber qué parte del grafo se recomputa por modelo no hay con qué ajustar
ni validar un factor sin sobreajustar. El predictor no lo modela (un entrenamiento con
`training.grad_checkpointing: true` se predice con la memoria de sin él, que es una cota segura).

---|---|---|
| AMP, 111 puntos | 45 % / 123 % | **3,9 % / 17,5 %** (maxvit a 512 px) |
| fp32, 39 puntos | 24 % / 85 % | **3,0 % / 6,3 %** |
| AMP en 3060 Ti / T4 / V100 | 42 / 48 / 48 % | 4,0 / 3,7 / 4,1 % |
| AMP a 224 / 384 / 512 px | 46 / 30 / 49 % | 3,2 / 4,7 / 5,1 % |

El modelo de siempre pierde sobre todo con CNN y Swin a 512 px (EfficientNet-B3 y SwinV2 salían
con 1,9 y 2,3 GB frente a 7,4 y 8,0 medidos) y por el 0,6 GB fijo en los modelos pequeños a 224 px.
Dejando fuera una resolución, el ajuste de `K` sin ella predice esos puntos con un error medio del
3,6 % (224 px), 5,0 % (384) y 5,6 % (512, máximo 18 %).

**Validación (out-of-sample): sonda de 1536 px, lote 8, AMP, V100 de 32 GB**, sin tocarla al
calibrar (las medidas más grandes de la calibración están a 512 px). `saved_gb_per_img` a 1536 px
es el de 512 px ×9:

| Modelo | `saved` (GB/img) | Medido | Modelo de siempre | Con los bytes guardados |
|---|---|---|---|---|
| ConvNeXt-T | 5,132 | 22,4 GiB (24,05 GB) | 8,7 GB (−64 %) | **21,9 GB (−9 %)** |
| EfficientNet-B0 | 4,147 | 15,9 GiB (17,07 GB) | 1,7 GB (−90 %) | **17,3 GB (+1,5 %)** |
| SwinV2-T | 6,543 | OOM en 31,7 GiB (34,0 GB) | 4,8 GB: cabe | **34,0 GB: no cabe** (justo en el límite; con el 92 % utilizable, `fits_in_memory` lo rechaza) |
| Error medio | | | 77 % | **5,4 %** |

Lectura: los picos medidos pasan de infrapredecirse por un factor de 3 a 10 a quedar a menos del
10 %. El cociente pico/(8·saved) crece algo con la resolución (0,59 en ConvNeXt-T a 1536 px frente
a 0,545 de media en 224-512 px), de ahí el −9 %. SwinV2-T es un caso en el borde: su 34,0 GB
predicho coincide con los 34,04 GB de la tarjeta, así que la decisión de «no cabe» descansa en el
margen del 8 % de `USABLE_VRAM_FRACTION`, no en que el pico sea mayor; un solo punto no valida el
factor de Swin, que se calibró con 18 medidas a 224-512 px.

**Modelos de `MODEL_TABLE` a 224 px.** También usan la fórmula nueva: sus cifras por imagen se
ajustaron a mano con un 0,6 GB de contexto y un 0,6 de AMP que no salen de ninguna medida, y
sobrepredecían (AMP: +58 % de media sobre las 37 medidas de la tabla a 224 px; fp32: +23 %). Con
los bytes guardados el error medio es 5,2 % (AMP) y 3,0 % (fp32). Los dos puntos medidos de
partida siguen bien: `vit_large` fp32 lote 32 en la T4, 14,6 GB frente a 13,78 medidos (+6 %), cabe
con lote 32 y no con 48; `resnet50` fp32 lote 96 en la T4, 8,45 GB frente a 8,64 medidos (antes
10,61). Cambian por ello las cifras de VRAM fijadas en `test_model_profile.py`; el tiempo y la
energía no se mueven.

**Gradient checkpointing: pendiente.** La sonda da 6,3 / 5,3 / 9,7 GiB con checkpointing
(ConvNeXt-T, EfficientNet-B0, SwinV2-T), pero con tres puntos y sin saber qué parte del
grafo se recomputa por modelo no hay con qué ajustar ni validar un factor sin sobreajustar. El
predictor no lo modela (un entrenamiento con `training.grad_checkpointing: true` se predice con la
memoria de sin él, que es una cota segura).


#### Bajo autocast (19/12/2026)

**Por qué.** Con AMP, `K = 0,52` supone que la misma fracción de los bytes guardados en fp32 sigue
viva en el pico para cualquier red. Ajustada familia a familia (pendiente del pico frente a
`saved · lote`, con término independiente), esa fracción va de 0,50-0,52 en ResNet y EfficientNet a
0,55-0,59 en ViT, DeiT, EVA-02 y ConvNeXt y 0,67 en Swin: depende de qué operaciones guardan su
entrada en 2 B y cuáles siguen en fp32. La `K` común coincide con la de las CNN, así que los
transformers se quedan cortos, y más con lotes grandes: el primer entrenamiento conjunto de MatViT
(§10) salió un 10 % corto con ViT-S a lote 128 y un 18-19 % con el FFN más estrecho. La recta
medida de ViT-S en la calibración (lotes 8-64), extrapolada a lote 128, da 4,83 GB, y el
entrenamiento real midió 4,80: no es que el entrenamiento gaste más que el *benchmark*, es la `K`.

**Qué se mide.** `saved_activation_gb(..., amp=True)` cuenta los mismos bytes con la pasada hacia
delante dentro de `torch.autocast("cpu", dtype=torch.bfloat16)`, con dos ajustes:

- **La política de CUDA.** El autocast de CPU deja en bf16 operaciones que el de CUDA pasa a fp32:
  según la tabla de *dispatch* de torch, LayerNorm, GroupNorm, RMSNorm, softmax, log_softmax, exp,
  log, pow, rsqrt, sum, las normas y la interpolación, entre otras, tienen un *kernel* de autocast
  en CUDA y ninguno en CPU. El recuento pasa sus entradas a fp32 (un `TorchFunctionMode`, por encima
  de autograd), así que guarda la copia en fp32, como en la GPU. Sin esto, Swin salía con un 12 %
  menos de bytes y ConvNeXt con un 9 % menos (sus LayerNorm reciben la salida de una lineal o de una
  convolución); en ViT no cambia nada, porque su flujo residual ya está en fp32. Lo detectó la
  revisión del PR #437.
- **Sin las copias de los pesos.** Las copias en 2 B de los parámetros se hacen una vez por lote,
  como los pesos, y no cuentan; se reconocen por ser `_to_copy` de un parámetro y se mantienen
  vivas durante el recuento para que su dirección no la reutilice una activación.

Con ViT-S sale 0,0334 GB por imagen frente a 0,0594 en fp32 (0,56); con ResNet-50, 0,0442 frente a
0,0863 (0,51); con Swin-T, 0,0700 frente a 0,1072 (0,65). Si la atención no puede ir por el *kernel*
flash en CPU (maxvit: su sesgo de posición relativa es un parámetro y flash no tiene gradiente para
la máscara), el *kernel* por defecto guarda la matriz N×N, que la GPU no guarda: la medida se
rechaza (`NoFlashAttention`) y el modelo sigue con la fórmula de fp32 × 0,52. *Comprobaciones
puntuales, hechas antes de añadir la política de CUDA y que el script no repite:* contar en una
pasada coincide (±1,7 %) con contar la
diferencia entre lotes de 2 y 1 imagen; bf16 y fp16 dan el mismo recuento; maxvit, contado sin
flash, saldría un 44 % alto.

**Fórmula** (`vram_terms`/`estimate_vram_gb`, AMP o bf16 con `saved_amp_gb_per_img`):

```
pico = 16·P  +  K_SAVED_AUTOCAST · saved_amp_gb_per_img · lote        K_SAVED_AUTOCAST = 1,02
```

El término fijo es el de fp32 (16 B por parámetro), sin la copia fp16 de 2 B: con los dos libres el
ajuste da 15,8 B por parámetro y `K` = 1,025. `K` es el ajuste de mínimos cuadrados sobre el error
relativo con los 109 puntos AMP de la calibración sin maxvit (1,0231). Por familia, la pendiente
con el recuento bajo autocast va de 1,00 a 1,05 (frente a 0,50-0,67 con el de fp32): algo más que
lo guardado, por los búferes transitorios del paso hacia atrás. ZeRO-1 y `stages` se aplican igual
que antes.

**Calibración (in-sample) y familia fuera.** Error absoluto medio / máximo sobre los 109 puntos:

| | Antes (fp32 × 0,52 / 0,64) | Bajo autocast (una `K`) |
|---|---|---|
| Calibración | 3,7 % / 10,0 % | **1,2 % / 5,0 %** |
| Con la `K` ajustada sin la familia de cada punto | (Swin tenía su propia `K`) | **1,4 % / 5,2 %** |

Dejando fuera cada familia, `K` se mueve entre 1,020 (sin ViT-S) y 1,025 (sin Swin o sin ResNet-50). Por familia,
el error medio queda entre −1,9 % (ViT-S) y +1,8 % (EfficientNetV2-S); antes iba de −6,4 % (DeiT)
a +4,5 %.

**Validación (out-of-sample).** Ninguno de estos puntos se usó para ajustar `K`
(`docs/research/datos/memoria_autocast_validacion.csv`; se quitan las configuraciones de GPU, red,
resolución y lote que ya están en la calibración: el estudio elástico repitió cuatro). Cada
configuración cuenta una vez (las semillas o repeticiones de una configuración dan el mismo pico):

| Fuente | Configuraciones | Antes | Bajo autocast |
|---|---|---|---|
| Entrenamientos reales: ViT-S y MatViT a lote 128 (3 semillas, 3060 Ti y V100), XCiT-S a 512/1024 px | 12 | 13,6 % / 19,3 % | **3,2 % / 5,0 %** |
| Estudio elástico (lotes sintéticos): ViT-Ti/S/B y sus anchos de FFN, 3060 Ti y V100 | 32 | 12,2 % / 23,8 % | **4,1 % / 11,8 %** |
| Sonda de 1536 px, V100: ConvNeXt-T y EfficientNet-B0 | 2 | 5,3 % / 9,2 % | **1,0 % / 1,5 %** |
| ViT-B, lote 64, T4 (Kaggle) | 1 | 3,1 % | **1,0 %** |
| **Una GPU, todo** | **47** | **12,1 % / 23,8 %** | **3,7 % / 11,8 %** |
| Una GPU sin la familia ViT-Ti | 35 | 10,3 % / 19,3 % | 2,5 % / 5,6 % |
| Familia ViT-Ti (ViT-Ti y sus anchos de MatViT), una GPU | 12 | 17,2 % / 23,8 % | 7,2 % / 11,8 % |
| DDP en 2 × T4 (Kaggle), ViT-B y ViT-L, con y sin ZeRO-1 | 8 | 5,7 % / 8,4 % | **7,3 % / 9,0 %** (peor) |

Con datos concretos: ViT-S y MatViT a lote 128, 4,71 GB frente a 4,80 / 4,87 medidos (−2,0 / −3,4 %;
antes 4,35); `.ffn12`, 2,85 frente a 2,94 / 2,99 (−3,0 / −4,6 %; antes 2,41); XCiT-S, −5,0 % a 512 px
y −2,7 % a 1024 px (antes −11,8 y −10,7 %). SwinV2-T a 1536 px con lote 8 sigue saliendo OOM, como se
midió (34,4 GB frente a 29,4 utilizables).

**Lectura.**

- **En una GPU** el error medio baja del 12,1 % al 3,7 %, y donde más es en los entrenamientos
  reales (13,6 → 3,2 %), que eran el motivo del cambio.
- **Fuera de muestra el modelo se queda corto:** casi todos los errores son negativos, y más cuanto
  más pequeña es la red: ViT-Ti de −2,5 a −11,8 %, ViT-S de −1 a −6 %, ViT-B entre −2 y +4 %. La
  calibración no tiene ninguna ViT-Ti en AMP, así que ahí el modelo extrapola. Una `K` algo mayor
  (1,05, la del recuento sin la política de CUDA) daba mejor validación, pero elegirla por eso sería
  ajustar con los datos de validación: se queda la de la calibración.
- **Con DDP empeora** (5,7 → 7,3 %): las ocho configuraciones se quedan cortas con las dos
  fórmulas, y la nueva baja además el término fijo de 18 a 16 B por parámetro. Lo que DDP añade al
  pico no está modelado: lo que falta son unos 2-3 B por parámetro (0,65 GB en ViT-L, unos 2,1 B;
  0,26 GB en ViT-B, unos 3 B), que encaja con los *buckets* del reductor, aunque no está medido;
  es el siguiente paso de la memoria, con medidas de un paso con DDP en una máquina.

**Qué cambia en el código.** `ModelSpec.saved_amp_gb_per_img` (medido en `MODEL_TABLE`, en
`resolve_model_spec` para los modelos perfilados y en `src/models/sheets.json` para la página
Modelos), `K_SAVED_AUTOCAST` y `vram_terms`, el desglose que usan `estimate_vram_gb`, la CLI
(`paravit predict`) y la tabla de memoria de la web. Sin `saved_amp_gb_per_img` (maxvit) el cálculo
es el de antes. La caché de perfiles de la web v2 pasa a la versión 2
(`src/api/profiles.py`, `MODEL_PROFILE_VERSION`): las entradas anteriores, sin el campo, se vuelven a
perfilar. Las columnas `pred_vram_gb` de `costes_elasticos_*.csv` son las del predictor de cuando se
midieron (no se regeneran: hacen falta las GPU); las de `matvit_conjunto_*.csv` sí se regeneraron.
Se reproduce con `python scripts/memory_autocast_study.py measure` (CPU, unos 15 minutos) y
`... report` (puro).

### 3.2 ZeRO-1: el estado de Adam repartido (14/12/2026)

Con `distributed.zero_optimizer: true` (estrategia `ddp`) el AdamW va envuelto en
`ZeroRedundancyOptimizer`: cada GPU guarda solo `1/N` de `exp_avg` y `exp_avg_sq` (fp32, 8 B por
parámetro). Los pesos y los gradientes siguen enteros en todas, y las activaciones no cambian. De
los 16 B por parámetro de §3 (4 de pesos, 4 de gradiente, 8 de Adam) solo se reparten los 8 de Adam:

```
VRAM_ZeRO-1 = VRAM_DDP − (1 − 1/N) · 8 B · P
```

Es una cuenta de primeros principios, **sin ninguna constante ajustada** (`ADAM_STATE_BYTES_PER_PARAM`
en `src/performance_model.py`). En el código es el parámetro `optimizer_shards` de `estimate_vram_gb`,
`fits_in_memory` y `max_batch`, y `zero1=True` de `predict` (`paravit estimate --zero1`); por omisión
(1) el resultado es el de siempre. Solo tiene sentido con `ddp`: `predict` lanza `ValueError` con otra
estrategia, porque ignorarlo en silencio ocultaría un run mal configurado. Con una sola GPU no hay
nada que repartir.

**Calibración: ninguna. Validación (fuera de muestra):** 2 × T4 de Kaggle, AMP, DermaMNIST
([`estrategias_t4.md`](estrategias_t4.md) §5, `research/datos/estrategias_t4_kaggle.csv`). El ahorro
medido es el pico DDP menos el pico ZeRO-1 (`peak_alloc_mib`, mismo lote global):

| Modelo | Parámetros | Lote global | Ahorro predicho | Ahorro medido | Error |
|---|---:|---:|---:|---:|---:|
| ViT-B | 85 804 039 | 64 | 327,3 MiB | 327 MiB | +0,1 % |
| ViT-L | 303 308 807 | 32 | 1 157,0 MiB | 1 156 MiB | +0,1 % |
| ViT-L | 303 308 807 | 48 | 1 157,0 MiB | 1 163 MiB | −0,5 % |
| ViT-L | 303 308 807 | 64 | 1 157,0 MiB | 1 151 MiB | +0,5 % |

**Qué no se modela:** el coste en **tiempo** de ZeRO-1 (+6-9 % medido, una sola máquina): el
tiempo predicho de un run con ZeRO-1 es el de DDP, y la nota de la predicción lo avisa. Por eso la
validación del tiempo contra runs reales sigue excluyendo los runs con `zero=1` (`ddp_variant`). La
memoria de DDP en sí queda un 3-8 % por debajo de lo medido (nota de `estrategias_t4.md` §5); el
ahorro de ZeRO-1 es una diferencia y no hereda ese sesgo. La página Lanzar lee
`distributed.zero_optimizer` de la config del formulario y lo aplica a la memoria de la estimación.
FSDP sigue sin modelarse.

---

## 4. Calibration vs. validation (be honest about which is which)

The first model had **two** fitted constants, each pinned by **one** measurement:

* `MFU = 0.17` — from the single-GPU fp32 throughput of vit_base on a T4. Since 24/12/2026 it is only
  used where the three terms do not apply (§1), so that run is no longer a calibration target.
* `k = 0.86e-9` — from the measured vit_large OOM point (13.78 GB @ batch 32, T4).

AMP and fp32 have three coefficients per GPU each (`THROUGHPUT_FITS`, `THROUGHPUT_FITS_FP32`, section
8), fitted on synthetic benchmarks of 8-13 architectures; the rows below that use AMP are marked ¹.

Reproducing a calibration point is **interpolation, not prediction**: those rows are marked
**(in-sample)** below.

The genuinely predictive results are the **speedups and regimes**, and they are
**out-of-sample because they do not depend on the fitted constants**. A speedup is
a ratio `S(n)=T(N,1)/T(N,n)`: in the compute-bound regime `MFU` cancels, so `S→n`
regardless of its value; the FP32→AMP factor comes from the two three-term fits (see ¹); the I/O-bound and heterogeneous regimes are set by
`r_io`/β, again independent of the calibration. These are the rows that actually
test the model.

| Quantity | Predicted | Real | Error | Kind |
|----------|-----------|------|-------|------|
| **Single fp32, train/epoch** | **195 s** | **194 s** | **+0%** | **validation (out-of-sample)** |
| vit_large @ batch 32, T4 | 13.8 GB, fits | 13.78 GB, fits | <1% | calibration (in-sample) |
| **DDP 2×T4 speedup** | **1.91×** | **1.96×** | **−3%** | **validation (out-of-sample)** ² |
| **FP32 → AMP speedup** | **3.96×** | **3.80×** | **+4%** | **validation (out-of-sample)** ¹ |
| **Model-parallel speedup** | **1.00×** | **1.02×** | **−2%** | **validation (out-of-sample)** |
| **vit_tiny DDP regime** | I/O-bound, <1.4× | 1.27× | matches | **validation (out-of-sample)** |
| **vit_large @ batch 48, T4** | OOM | OOM | matches | **validation (out-of-sample)** |
| **Heterogeneous V100+CPU** | < 1× | 0.12× | matches (penalizes) | **validation (out-of-sample)** |
| Energy single fp32, train/epoch | 3.5 Wh | 3.2 Wh | +8% | calibration (power in-sample) |
| **Energy single AMP, train/epoch** | **0.87 Wh** | **0.84 Wh** | **+4%** | **validation (time-driven)** ¹ |
| **Energy model-parallel/epoch** | **6.0 Wh** | **5.4 Wh** | **+10%** | validation (MP factor in-sample) |

All rows are reproduced by the unit tests in `tests/unit/test_performance_model.py`.

¹ Since 23/11/2026 mixed precision uses the three-term throughput model of section 8 (T4 fit on
synthetic 512 px batches of 13 architectures, none of them this BigEarthNet run at 224 px).
Before, AMP was the fp32 MFU estimate × π, and π for the T4 (3.8) had been measured from this
very ratio, so the old 3.80× row was not a real test; the energy row moved from 0.90 to 0.87 Wh.

² Since 24/11/2026 the DDP sync term is the ring all-reduce with the bandwidth measured between
the two Kaggle T4s (4.05 GB/s, `docs/research/datos/allreduce_t4_kaggle.csv`) instead of `8P` at
the 16 GB/s PCIe nominal; the speedup moved from 1.95× to 1.91×.

### Out-of-sample check: PANDA on 2×T4 (Kaggle, 20/11/2026)

A new dataset, a new resolution and a profiled model (ViT-S/16 at 512 and 1024 px, not a table
entry), so nothing here was fitted. DDP on 2 × T4, global batch 16 (8 per GPU), AMP, 7,433 train
images, `--monitor`. "Real" is the median train time per epoch of the run's `epoch_end` events
(`logs/kaggle/panda/ddp/vit_small_patch16_224/`); "Predicted" is `time_per_epoch_train_s`.

| Run | Predicted train/epoch | Real train/epoch | Error | Predicted regime | Measured |
|---|---|---|---|---|---|
| 512 px (`20112026_163243`) | 73 s | 122 s | −40 % | I/O-bound ³ | GPU util. median 71 %, data wait 1.9 % |
| 1024 px (`20112026_171003`) | 523 s | 620 s | −16 % | compute-bound | GPU util. 100 %, data wait 0.4 % |
| VRAM per GPU, 1024 px | 4.9 GB | 7.0 GB median (nvidia-smi) | — | fits | fits (15.0 GB peak with the monitor's Grad-CAM) |

Both times are **under-estimated**, and the regime is only half right:

* At 1024 px the regime is right (compute-bound), but the T4s run **power-capped**: the median SM
  clock is 960 MHz against a 1,590 MHz boost, at ~65 W of their 70 W. The `MFU = 0.17`
  calibration comes from short vit_base runs at 224 px. The monitor's per-batch work also counts
  in the measured time.
* At 512 px the GPU waits on its input for only 1.9 % of the time, so the epoch is not I/O-bound
  as predicted. 71 % utilisation with 8 images per GPU suggests the small per-GPU batch, not the
  disk, limits throughput. The model has no batch-size term in `MFU`.
* The memory model gives the PyTorch peak of the training step; nvidia-smi adds the CUDA context
  and the allocator's cache, so the two are not the same quantity. A peak from
  `torch.cuda.max_memory_allocated` is needed to settle it.

³ *24/11/2026:* that "I/O-bound" label came from a bug in the bottleneck test (it divided the
wall-clock compute time by the GPU count a second time). With the same numbers the compute term
(85 s) exceeded the disk one (57 s), so the predictor actually said compute-bound; the regime
discussion below is about the label, not the predicted times, which are unchanged.

These rows are **validation, not calibration**: no constant was changed after seeing them. They
point at two missing terms (sustained clock under a power cap, efficiency at small per-GPU
batches) that need measurements on more machines before they are added.

**Revisión (23/11/2026).** El *benchmark* sintético en una T4 (sin datos ni I/O, kernel
`kaggle/benchmark_t4`) da para ViT-S a 512 px 48 img/s con lote 8 y 51 con lote 16: el lote pequeño
por GPU apenas cuesta un 5 %, así que no explica el −40 %. Las muestras del sistema del run de
512 px dicen otra cosa: **CPU al 100 %** (mediana), GPU al 71 % y reloj a 1.275 MHz (no limitado
por potencia). Las 4 vCPU de Kaggle no dan abasto entre la decodificación de los mosaicos JPEG de
512 px y los dos procesos de entrenamiento; la contención de CPU frena el paso aunque el bucle
apenas espere al *loader* (1,9 %). Con 2 × 48 img/s la GPU haría la época en ~77 s (el predictor
dice 73), así que los 122 s medidos no son la GPU. La hipótesis más probable es la **contención
de CPU**, pero no está probada: EfficientNet-B3 se comporta igual (GPU al 76 %), y en cambio
ConvNeXt-S y SwinV2-T tienen la CPU casi igual de saturada (97 %) con la GPU al 95-97 %, de modo
que "CPU al 100 %" no basta para distinguir unos runs de otros (los procesos esperan activamente a
la GPU). Lo que sí la apoya es que el proceso de entrenamiento de ViT-S usa el 44 % de un núcleo,
frente a ~100 % en los modelos pesados. El experimento que la cierra: el mismo run en Kaggle con
`num_workers=2`, o con los mosaicos ya decodificados. En los modelos pesados (ViT-B, ConvNeXt-S,
SwinV2-T, MaxViT-T: GPU al 94-100 %, reloj a 817-967 MHz) sí manda la GPU.

**Resuelto (24/11/2026): manda la decodificación en CPU, no la contención.** El control con
`num_workers=2` (lote `strategies_512`) hizo la época **más lenta** (164 s frente a 144 s con 4
procesos por GPU), con la CPU al 100 %: el límite es cuántos mosaicos puede decodificar la CPU de
Kaggle (4 vCPU), no que los procesos se estorben. Con una sola T4 la misma receta va al 98 % de GPU
(195 s/época, reloj a 795 MHz por el límite de potencia). El ancho de banda de all-reduce medido
entre las dos T4 es de 4,05 GB/s, no los 16 GB/s de PCIe de `INTERCONNECT_BW`. Detalle en
[datasets/panda.md](datasets/panda.md#una-t4-frente-a-dos-en-la-misma-máquina-23-24112026).

---

## 5. Energy model

Energy is just **power × the time the model already predicts**, so the only missing
term is the average power the GPU draws while training. Instead of the nameplate TDP
(a ceiling the GPU rarely reaches), the **effective** average power is calibrated from
the project's own `--fn energy` logs (the `potencia media XX W` lines):

```
energy_train_wh = power_total · time_train_s / 3600
power_total     = train_power_w(gpu) · n_working_gpus · f_split   (f_split = 1 unless split)
energy_eval_wh  = 0.9 · train_power_w · n · time_eval_s / 3600   (eval ≈ 0.9× train power)
```

Two measured facts shape it:

1. **Power is almost precision-independent** (T4 fp32 ≈ 64 W ≈ AMP ≈ 63 W). AMP saves
   energy by finishing ~4× faster — through **time** — not by drawing less power. So
   precision is not a parameter of the power, only of the time.
2. **n_working_gpus**: `single`/`heterogeneous` = 1 (the heterogeneous second worker is
   a CPU, not a GPU), `ddp`/`model_parallel`/`pipeline` = n. The split strategies keep every
   GPU powered but idling part of the step, so each draws
   `f_split = 0.664 + 0.390 · m/(m+p−1)` (0.86 for naive model parallelism on 2 GPUs; calibrated
   on 2 × T4 runs of 24/11/2026, see the pipeline bullet in §4; an older model-parallel run gave
   0.83).

Calibrated per GPU: **T4 64 W, V100 181 W (103 W until 26/11/2026, see §8), RTX 3060 Ti 180 W**
(measured); the rest fall
back to `0.65 × nameplate TDP` and are flagged `power_calibrated=False`.

**Consequence for DDP:** the total energy is **conserved across GPUs only when
compute-bound** (n GPUs each do 1/n of the work in 1/n the time, at n× the power). When
the run is **I/O-bound**, the wall-clock does not drop while n GPUs draw full power, so
total energy rises toward ~n×.

**Known over-estimates (documented, not bugs):** the analytic energy reads **high** when
the GPU is under-used, because it inherits the time model's I/O floor and uses a
compute-bound power: (a) light/I/O-bound models on a RAM-cached subset (vit_tiny);
(b) **DDP+AMP on a RAM-cached subset** — AMP shrinks compute below the disk floor, the
epoch goes I/O-bound in the model and energy ~doubles, while the real RAM-cached run
stays compute-bound (`predict()` flags this with an "I/O floor active under this
precision" note; pass `rio_measured` to correct it); (c) heterogeneous (the GPU idles
near ~45 W waiting on the slow CPU, below its compute-bound power).

---

## 6. Unified API

```python
from src.performance_model import predict

p = predict(strategy="ddp", model_name="vit_base_patch16_224",
            gpu_name="Tesla T4", n_gpus=2, dataset_size=5000, batch=96,
            precision="amp", epochs=15, disk_type="ssd", nfs=False, val_size=1500)
# time:   p.time_per_epoch_train_s, p.time_per_epoch_eval_s, p.time_per_epoch_total_s
# scaling: p.speedup, p.efficiency, p.bottleneck
# memory: p.vram_per_gpu_gb, p.fits_in_memory, p.recommended_batch
# energy: p.avg_power_w, p.power_total_w, p.energy_train_wh, p.energy_eval_wh,
#         p.energy_per_epoch_wh, p.energy_total_wh, p.power_calibrated
# p.notes
```

`strategy ∈ {single, ddp, model_parallel, heterogeneous}` (an unknown strategy returns
`None`). Pass `model=<ModelSpec>` to predict a model outside
`MODEL_TABLE` (see §7). Pass `rc_measured` / `rio_measured` to calibrate against a real benchmark.
Exposed in the web at **Estimate → Predict** and in the CLI as `paravit estimate`
(predict for hardware you don't have in front of you).

---

## 7. Modelos fuera de la tabla: perfilado automático

`MODEL_TABLE` solo recoge seis modelos. Para cualquier otro modelo de timm,
`src/model_profile.py` mide del propio modelo lo que el predictor necesita, sin
entrenar y sin GPU:

* **Parámetros** (millones), con el `in_chans` y el `num_classes` indicados.
* **FLOPs de la pasada hacia delante por imagen**, con
  `torch.utils.flop_counter.FlopCounterMode`. El modelo se instancia en el dispositivo
  `meta` (solo formas, sin reservar pesos: vit_large tarda ~0,3 s); si un modelo no se
  puede construir o ejecutar ahí, se repite en CPU. La atención se fuerza por el kernel
  SDPA `math` para que el contador vea sus multiplicaciones de matrices (el kernel
  fusionado de CPU no se cuenta e infravalora los ViT un ~4 %).

**Unidad.** `FlopCounterMode` cuenta una multiplicación-suma como 2 FLOPs (vit_base =
35,1 G), pero la columna `gflops_fwd` de `MODEL_TABLE` —como las tablas de timm— la
cuenta como 1 (vit_base = 17,6, es decir, GMACs). La MFU = 0,17 se calibró con esos
números, así que el perfil divide su cuenta entre 2 para quedarse en la unidad de la
tabla.

**Comprobación contra la tabla** (cabeza de 1000 clases, como en timm):

| Modelo | Parámetros (perfil / tabla) | GFLOPs (perfil / tabla) |
|---|---|---|
| vit_tiny_patch16_224 | 5,72 / 5,7 (+0,3 %) | 1,25 / 1,3 (−3,6 %) |
| vit_small_patch16_224 | 22,05 / 22,0 (+0,2 %) | 4,60 / 4,6 (0,0 %) |
| vit_base_patch16_224 | 86,57 / 85,8 (+0,9 %) | 17,56 / 17,6 (−0,2 %) |
| vit_large_patch16_224 | 304,33 / 303,0 (+0,4 %) | 61,55 / 61,6 (−0,1 %) |
| resnet50 | 25,56 / 25,6 (−0,2 %) | 4,09 / 4,1 (−0,3 %) |
| efficientnet_b0 | 5,29 / 5,3 (−0,2 %) | 0,39 / 0,4 (−3,5 %) |

(La tabla mezcla convenios de cabeza: vit_base y vit_large aparecen con la cabeza de 19
clases de BigEarthNet —85,81 y 303,32 M en el perfil—; el resto, con la de 1000.)

**Memoria de activaciones: estimada, no calibrada.** Un contador de FLOPs no da la
memoria por imagen (`act_gb_per_img`), así que para estos modelos se estima con una
regla anclada en los dos puntos ViT calibrados (vit_base 0,093 GB a 17,6 GFLOPs y
vit_large 0,260 GB a 61,6 GFLOPs):

```
act(G) = 0,093 · (G / 17,6)^e        e = 0,82 si G > 17,6  (ley de potencia por base y large)
                                     e = 0,5  si G ≤ 17,6
act    = act(G) · 2,23               si la red es convolucional
```

* Por debajo de vit_base el exponente es 0,5: con la profundidad fija, las activaciones
  de un ViT crecen con la anchura `d` y los FLOPs con `d²` (es el escalado por
  hidden_dim × capas que ya usa la tabla para vit_tiny/vit_small; la regla los
  reproduce a ±3 %). Es la opción prudente: una regla proporcional a los FLOPs daría a
  vit_tiny 0,007 GB en vez de 0,024 y predeciría que cabe cuando no.
* Las CNN guardan mapas de activación a resolución completa (y BatchNorm), con mucha más
  memoria por FLOP. Se considera convolucional un modelo con convoluciones además de la
  del *patch embedding*, y se multiplica por el factor que lleva la regla a la entrada de
  resnet50 (2,23). Esa entrada ya sobrestima los picos medidos de resnet50 en
  `logs/*/benchmark` (×1,2–1,5), así que el factor queda del lado seguro.
* Limitación conocida: efficientnet_b0 sale con 0,031 GB frente a los 0,060 de la tabla
  (que también es una estimación, sin medir). Las redes con convoluciones *depthwise*
  y bloques SE pueden necesitar más de lo que da la regla.

**Qué se considera "de la tabla".** La búsqueda en `MODEL_TABLE` es **exacta** (solo se
descarta una etiqueta de pesos del tipo `nombre.tag`). `model_spec()` casa por subcadena,
lo cual vale para nombres de GPU pero habría tratado `wide_resnet50_2` como `resnet50`
(26 M de parámetros en vez de 68,9 M) y lo habría dado por calibrado. Un modelo de la
tabla al que se pide otro `in_chans` o `img_size` también se perfila (su entrada solo vale
para 3 canales a 224²): `vit_base_patch16_224` a 384² sale con 55,5 GFLOPs frente a los
17,6 de la tabla (×3,15). `num_classes` por sí solo no invalida la entrada (solo cambia la
cabeza).

**Heurística "convolucional".** Una red se considera convolucional si tiene más de una
capa de convolución (la del *patch embedding* no cuenta). Eso también clasifica como CNN a
los híbridos (p. ej. LeViT, con un tronco convolucional): su memoria de activaciones sale
multiplicada por 2,23, lo que es una estimación conservadora (del lado de predecir más
VRAM de la necesaria).

**Qué no está calibrado en estos modelos.** El **tiempo y la energía** salen de los tres términos en AMP y
en fp32 (§8); en bf16 y tf32 descansan en la MFU = 0,17, calibrada con vit_base, que en otras
arquitecturas se desvía (resnet50 −24 %, vit_large +18 % en la sesión de Kaggle del 24/06/2026). La **calidad** esperada
(`predict_quality`) usa el prior de la familia más cercana (vit_base si ninguna casa), que
no es una ejecución de esa arquitectura: con `calibrated=False` la confianza se **fuerza a
"low"** (banda ±0,050) y se añade una nota. Es la opción menos sorprendente: se sigue
mostrando un orden de magnitud, pero sin aparentar la confianza de un modelo medido.

Estos modelos se marcan `calibrated=False`; `predict()` añade la nota *"Model profiled
automatically …"*, con el origen de su memoria, que muestran el CLI y la web.
Para los seis modelos de la tabla se sigue usando su entrada; su VRAM cambió el 29/11/2026
al pasar a la memoria con los bytes guardados ([§3.1](#31-memoria-con-los-bytes-guardados-29112026)),
que también usan estos modelos perfilados: la memoria deja de ser una regla sin calibrar.

```bash
uv run paravit.py estimate --model convnext_tiny --gpu "Tesla T4"
uv run paravit.py estimate --model deit_small_patch16_224 --in-chans 1 --num-classes 9
```

En la web, el desplegable *Model* de **Estimate** ofrece *Other timm model…*. Como
cualquier capacidad nueva del predictor, la regla de activaciones necesita medidas reales
de modelos fuera de la tabla para validarse (fase 4 del roadmap).

---

## 8. Arquitecturas distintas de ViT: FLOPs frente a FLOPs + memoria (23/11/2026)

**Pregunta.** La MFU se calibró con vit_base y el predictor supone que el tiempo de cómputo sigue
a los FLOPs. En la criba de modelos de PANDA (512 px, AMP, lote 16, RTX 3060 Ti) eso falla fuera
de los ViT: el tiempo por época predicho se queda corto un 44 % en Swin-T, un 30 % en ConvNeXt-T,
un 26 % en ResNet-50 y un 50 % en EfficientNetV2-S, mientras que en ViT-S, DeiT-III y EVA-02 el
error está entre −8 % y +12 %. (Predicho: `paravit estimate --model M --gpu "RTX 3060 Ti" --batch 16
--precision amp --img-size 512 --dataset-size 7433`; medido: mediana de `epoch_time_s`, sin la
primera época, de `logs/local/panda/single/<modelo>/epoch_metrics_22112026_*.csv`, que incluye
también la validación.)

**Medidas.** Throughput de entrenamiento con lotes sintéticos (`paravit benchmark`, sin I/O) de
13 arquitecturas a 512 px con AMP: 10 en la RTX 3060 Ti local (las otras tres no caben en 8 GB) y
las 13 en una T4 de Kaggle (`kaggle/benchmark_t4`). Datos en
[`research/datos/throughput_arquitecturas_amp.csv`](research/datos/throughput_arquitecturas_amp.csv)
(logs originales en `logs/local/benchmark/benchmark_23112026_10*` y
`logs/kaggle/benchmark/throughput_t4_23112026.csv`).

**Modelo.** Segundos por imagen en una GPU:

```
t = a · F + b · A
```

`F` son los GFLOPs del *forward* por imagen (la unidad de `MODEL_TABLE`) y `A` los GB que autograd
guarda para el *backward* de una imagen, sin contar los parámetros
(`src/model_profile.py: saved_activation_gb`, medido en CPU en menos de un segundo por modelo, con
el núcleo de atención *flash*, que como los de la GPU no guarda la matriz N×N; que en AMP se guarde
más o menos la mitad es un **supuesto**: LayerNorm y softmax siguen en fp32). `a` es la inversa de un ritmo de cómputo efectivo y `b`
la de un ritmo de memoria efectivo. La forma actual del predictor es `t = a · F`. Ajuste y
validación en `src/analysis/throughput_model.py` (puro, con tests) y el estudio completo, en un
comando:

```bash
uv run python scripts/predictor_architecture_study.py --markdown
```

**Calibración (RTX 3060 Ti, 10 modelos).** Error del throughput predicho; *LOO* = cada modelo
predicho con un ajuste que no lo incluye:

| Modelo | GFLOPs | Activ. GB | GFLOPs/GB | img/s | Solo FLOPs (LOO) | 2 términos (LOO) |
|---|---|---|---|---|---|---|
| ViT-S/16 | 31,7 | 0,309 | 103 | 92,8 | −1 % | −2 % |
| DeiT-III-S | 31,7 | 0,347 | 92 | 86,1 | +7 % | +1 % |
| EVA-02-S | 43,3 | 0,522 | 83 | 54,6 | +27 % | +14 % |
| ViT-B/16 | 107,0 | 0,615 | 174 | 33,9 | −42 % | −17 % |
| Swin-T | 25,5 | 0,591 | 43 | 57,1 | +109 % | +34 % |
| ConvNeXt-T | 23,3 | 0,570 | 41 | 78,0 | +64 % | +0 % |
| ResNet-50 | 21,4 | 0,449 | 48 | 91,9 | +51 % | +2 % |
| EfficientNet-B0 | 2,0 | 0,461 | 4 | 152,8 | +855 % | −5 % |
| EfficientNetV2-S | 14,9 | 0,805 | 18 | 79,2 | +153 % | −15 % |
| EfficientNet-B3 | 5,0 | 0,890 | 6 | 81,4 | +623 % | −13 % |

Error medio (LOO): **solo FLOPs 193 %, dos términos 10 %** (máximo 34 %, Swin-T). Un error positivo
es un modelo que el ajuste cree más rápido de lo que es.

**Validación en otra GPU (T4, 13 modelos, tres que no estaban en la calibración).** Sin reajustar:
`a` se escala con los TFLOPS·π de `GPU_TABLE` (×1,34) y `b` con el ancho de banda de las hojas de
NVIDIA (448 → 320 GB/s, ×1,40). "Forma" es el error una vez quitado el factor común a todos los
modelos, es decir, el coste **relativo** de las arquitecturas:

| Modelo | img/s | Solo FLOPs | Solo FLOPs, forma | 2 términos | 2 términos, forma | En la calibración |
|---|---|---|---|---|---|---|
| ViT-S/16 | 50,6 | +36 % | −55 % | +33 % | −11 % | sí |
| DeiT-III-S | 47,9 | +44 % | −52 % | +33 % | −11 % | sí |
| EVA-02-S | 28,1 | +80 % | −40 % | +60 % | +7 % | sí |
| ViT-B/16 | 18,6 | +10 % | −63 % | +28 % | −14 % | sí |
| Swin-T | 28,9 | +197 % | −1 % | +85 % | +24 % | sí |
| SwinV2-T | 22,7 | +306 % | +35 % | +112 % | +42 % | **no** |
| MaxViT-T | 14,2 | +363 % | +54 % | +53 % | +3 % | **no** |
| ConvNeXt-T | 38,8 | +142 % | −19 % | +46 % | −2 % | sí |
| ConvNeXt-S | 22,6 | +113 % | −29 % | +45 % | −3 % | **no** |
| ResNet-50 | 46,5 | +120 % | −27 % | +46 % | −2 % | sí |
| EfficientNet-B0 | 75,9 | +1.336 % | +378 % | +38 % | −7 % | sí |
| EfficientNet-B3 | 38,4 | +1.035 % | +278 % | +39 % | −7 % | sí |
| EfficientNetV2-S | 35,7 | +312 % | +37 % | +41 % | −6 % | sí |

- **Forma:** con dos términos el coste relativo de las arquitecturas se predice con un **11 %** de
  error medio en una GPU que no se usó para ajustar (frente a 82 % con solo FLOPs): 9 % en los
  diez modelos de la calibración y 16 % en los tres que no estaban (ConvNeXt-S −3 %, MaxViT-T
  +3 %, SwinV2-T +42 %).
- **Absoluto:** casi todo el error es **un factor común de 1,49** que la transferencia por hoja
  técnica no recoge. Su causa **no está identificada**: la T4 trabaja limitada a 70 W y con el reloj
  por debajo del nominal (817-967 MHz en los entrenamientos de Kaggle, frente a 1.590 de *boost*),
  pero el reloj solo escala el término de cómputo, y ese término es un 6-7 % del tiempo de las
  EfficientNet en la T4. Un ajuste directo en la T4 (solo como diagnóstico; lo imprime el script)
  da `b` 1,65 veces mayor que el transferido y `a` solo 1,24 veces: la mayor parte del factor está
  en el término de memoria (ancho de banda efectivo de la GDDR6 a 70 W, u otra causa).
- **Lo que no recoge:** la familia Swin (+24 % Swin-T, +42 % SwinV2-T, no calibrado). La atención
  por ventanas (particiones, desplazamientos, la MLP de sesgos de SwinV2) lanza muchas operaciones
  pequeñas que no son ni FLOPs ni bytes guardados. EVA-02 (+7 %) va en la misma dirección, más
  suave.

**Otras resoluciones (misma GPU, 23/11/2026).** Las mismas 10 arquitecturas a 224 y 384 px en la
RTX 3060 Ti (`logs/local/benchmark/benchmark_23112026_16*`), predichas con el ajuste de 512 px sin
reajustar. A 384 px los dos términos bastan (10 % de error medio, frente a 218 % con solo FLOPs). A
224 px los dos términos creen todos los modelos un ~40 % más rápidos de lo que son: con imágenes
pequeñas pesa un **coste fijo por paso** que no depende de la imagen (lanzamiento de *kernels*,
paso del optimizador, Python). Con un tercer término, `t = a·F + b·A + d/B` (`fit_with_overhead`;
`B` = 16 imágenes por paso), ajustado también solo a 512 px (d ≈ 30 ms por paso):

| Resolución | Solo FLOPs | 2 términos | 2 términos + d/B |
|---|---|---|---|
| 384 px | 218 % | 10 % | 10 % (máx. 22 %) |
| 224 px | 324 % | 43 % | **15 %** (máx. 31 %) |

Calibrando con dos resoluciones y prediciendo la tercera, el error medio queda en 8-11 % y `d` en
19-24 ms por paso. Un término proporcional a los parámetros (el paso del optimizador) no se
sostiene: su coeficiente cambia de signo según la calibración. El coste fijo es otro candidato para
integrar en el predictor, que hoy no tiene ningún término por paso.

**Conclusión del estudio.** El tiempo de entrenamiento de arquitecturas distintas no sigue a
los FLOPs: hace falta un segundo término de tráfico de memoria, medible en CPU sin GPU, y con él
el coste relativo se transfiere entre GPUs a partir de las hojas técnicas.

### Integración en el predictor (23/11/2026)

`src/performance_model.py` usa desde el 23/11/2026 el modelo de tres términos para el throughput
de entrenamiento **en precisión mixta AMP** (`amp`), que es donde está medido (`bf16` no se ha
medido y sigue con la MFU × π):

- **Coeficientes por GPU** (`THROUGHPUT_FITS`, `fit_with_overhead`):
  - RTX 3060 Ti: ajuste conjunto con 45 medidas (10 arquitecturas a 224, 384 y 512 px con lote 16,
    y 5 de ellas a 224 px con lotes 8, 32 y 64). Da a = 2,05·10⁻⁴ s/GFLOP, b = 1,25·10⁻² s/GB y
    d = 18 ms por paso.
  - T4: ajuste conjunto con 33 medidas (13 arquitecturas a 512 px con lote 16, y 5 de ellas a
    224 px con lotes 8, 16, 32 y 64; kernel `kaggle/benchmark_t4`, 24/11/2026): a = 3,36·10⁻⁴,
    b = 3,12·10⁻² y d = 20 ms.

  Ambos son calibración: cada GPU reproduce sus propias medidas a 512 px con un error medio del
  8,3 % (3060 Ti) y del 11,4 % (T4).
- **El coste fijo por paso (d/B) está medido.** Sin variar el lote, d no se puede separar de los
  términos por imagen: el primer ajuste, solo a 512 px y lote 16, daba 30 ms y con lote 8 se
  quedaba un 30 % corto. El barrido de lotes de la 3060 Ti (`logs/local/benchmark/
  benchmark_23112026_223*`) da, para cada modelo, un tiempo por paso que crece en línea recta
  con el lote. La ordenada en el origen es de 12-20 ms según el modelo, y el ajuste conjunto
  da 18 ms. Error por lote: 13 % (8), 8 % (16), 9 % (32) y 8 % (64). Dejando fuera cada modelo
  entero, el error es del 11 %. En la T4 el mismo barrido da ordenadas de 15-40 ms por modelo y
  el ajuste conjunto, 20 ms (13 % de error; 14 % dejando fuera cada modelo). **Validación fuera de
  muestra:** el ajuste anterior de la T4, solo con 512 px y lote 16 (d = 24 ms), predijo las 20
  medidas nuevas a 224 px con lotes 8-64 con un 13 % de error medio antes de incorporarlas.
- **GPU sin medidas** (A100, H100…; la V100 tiene las suyas desde el 26/11/2026): los coeficientes de la 3060 Ti se escalan por TFLOPS·π y
  por el ancho de banda (`GpuSpec.mem_bw_gbs`, de las hojas de NVIDIA). La predicción lleva una
  nota: el coste relativo entre arquitecturas se sostiene (11 % en la T4 con los tres términos),
  pero el absoluto puede ser optimista (×1,5 en la T4, mediana de los 13 modelos).
- **Rasgos del modelo**: `ModelSpec.saved_gb_per_img`, medido con `saved_activation_gb` (en
  `MODEL_TABLE`, a 224 px; para los modelos perfilados, a la resolución pedida, o a 512 px y escalado por los píxeles si es mayor, para no retener gigas
  de activaciones al perfilar). Sin ese dato, o en bf16 o tf32, el predictor sigue con la MFU (en fp32, hasta el 24/12/2026).
- `Prediction` informa de `train_ips_per_gpu` y del origen del throughput (`throughput_model`:
  `three-term`, `mfu` o `measured`); la CLI y la web lo muestran en la línea de supuestos.

**Validación con entrenamientos reales.** Es el tiempo por época (con la validación) de
entrenamientos de PANDA que no intervinieron en ningún ajuste: el ajuste se hizo con lotes
sintéticos sin I/O. Los modelos y las GPU son los mismos que en la calibración, pero la magnitud
es otra: entrenamiento real con lectura de datos, validación, DDP y, en Kaggle, 8 imágenes por
GPU. Se compara con la forma anterior del predictor (la misma ficha sin el dato de activaciones).
La última sección de `scripts/predictor_architecture_study.py` lo reproduce:

| Entrenamientos | Modelos | Solo FLOPs | 3 términos | Peor caso (3 términos) |
|---|---|---|---|---|
| 1 × RTX 3060 Ti, lote 16 | 8 | 20 % | **8 %** | Swin-T −22 % |
| 2 × T4 (Kaggle, DDP), 8 por GPU | 7 | 45 % | **15 %** | SwinV2-T −29 % |

Con 2 × T4, MaxViT-T pasa de −67 % a +3 % y ConvNeXt-S de −37 % a −1 % (cifras con el all-reduce
medido y el ajuste conjunto de la T4, 24/11/2026). Siguen quedándose cortos
la familia Swin, por el mismo motivo que en el estudio (operaciones pequeñas que no son ni FLOPs
ni bytes), y ViT-S y EfficientNet-B3 en Kaggle (−26 % y −19 %): son los dos runs en los que se
sospecha que manda la CPU de Kaggle (sección 4, "Revisión"), algo que el predictor no modela.

**Lo que gana AMP depende de la arquitectura (24/11/2026).** El predictor pasaba
de fp32 a AMP con un π fijo por GPU (2,54 en la RTX 3060 Ti); con los tres términos ya no lo usa, salvo en
bf16 y tf32. Medido en la 3060 Ti (`docs/research/datos/throughput_fp32_3060ti.csv`, frente a
las filas AMP del estudio), el cociente AMP/fp32 va de **×1,0 a ×3,4**:

| Modelo | 224 px, lote 8 | 224 px, lote 16 | 224 px, lote 64 | 512 px, lote 16 |
|---|---|---|---|---|
| ViT-S | 1,81 | 2,05 | 2,56 | 3,44 |
| ResNet-50 | 1,78 | 1,91 | 2,32 | — |
| ConvNeXt-T | 2,17 | 2,61 | (lote 32: 2,55) | — |
| Swin-T | 1,40 | 1,92 | (lote 32: 1,89) | — |
| EfficientNet-B0 | 1,00 | 1,48 | 1,90 | — |

Con lotes pequeños manda el coste fijo por paso, que AMP no acelera. EfficientNet, con mucho
tráfico de memoria, gana poco; los ViT a 512 px, con mucho cálculo en matrices grandes, ganan más
que el π de la tabla.

### Los tres términos en fp32 (24/12/2026)

Hasta ese día fp32 usaba solo los FLOPs (MFU): acertaba en ViT, pero en los runs reales
EfficientNet-B0 tardaba ×6 lo predicho y ConvNeXt casi ×4. Ahora tiene sus propios coeficientes (`THROUGHPUT_FITS_FP32`), con la misma fórmula.
`scripts/fp32_throughput_study.py` mide (`measure`) y ajusta (`report`):

| GPU | Medidas | a (s/GFLOP) | b (s/GB) | d (ms/paso) | Error medio | Dejando fuera cada red |
|---|---|---|---|---|---|---|
| RTX 3060 Ti | 61, de 8 redes, 224-512 px, lotes 4-64 | 7,455·10⁻⁴ | 2,708·10⁻² | 12,6 | 10 % | 12 % |
| Tesla T4 | 26 (barrido del 24/11) | 1,899·10⁻³ | 4,603·10⁻² | 6,8 | 5 % | 7 % |
| Tesla V100 | 27 (barrido del 26/11) | 4,829·10⁻⁴ | 1,326·10⁻² | 18,7 | 10 % | 14 % |

- **Se mide como se entrena.** Un run con semilla pone cuDNN en modo determinista
  (`src/training/reproducibility.py`), y en fp32 eso cuesta: ConvNeXt-T, de ×1,4 a ×2,9; ConvNeXt-S, de ×1,2 a
  ×1,9; ResNet-50, de ×1,2 a ×1,9; EfficientNet, de ×1,04 a ×1,18; ViT, DeiT, EVA-02 y Swin, nada (hasta un
  5 %). Las medidas de la 3060 Ti son en ese modo
  ([datos](research/datos/throughput_fp32_determinista_3060ti.csv), con y sin él); las de la T4 y la V100 no,
  así que ahí las CNN pueden salir optimistas.
- **ResNet-50 en la 3060 Ti sale optimista** por ese modo: un 28 % de media en sus medidas, y un 74 % en la peor
  (512 px, lote 4). Sus runs, con lotes de 8 y 64, tardaron ×1,20 y ×1,11 lo predicho. Con menos de 8 imágenes por
  GPU, el lote más pequeño de los runs, no se da rango.
- **ConvNeXt queda fuera del ajuste:** es más lento que los tres y un factor único no lo recoge. En la 3060 Ti los
  runs tardaron entre ×1,5 y ×2,9 lo predicho, casi todo por el modo determinista (sin él, las medidas quedan entre
  ×1,07 y ×1,27). En la T4 y la V100 ya era más lento sin ese modo (de ×1,27 a ×2,94 y de ×1,11 a ×2,25), por una causa
  que no se ha estudiado, y un run con semilla podría tardar aún más. La predicción lo avisa y no da rango. Con AMP,
  sus runs limitados por el cómputo quedan entre ×0,94 y ×1,06.
- **Las medidas de la T4 son ruidosas**, probablemente por el límite de 70 W: ViT-S no acelera al crecer el lote (94,7,
  88,9 y 86,8 img/s con 16, 32 y 64), así que su `d` no es fiable por separado. Por eso no se usaban para ajustar. Ahora
  sí, porque el ajuste conjunto aguanta dejando fuera cada red (7 %) y acierta los runs reales (11 %).
- **Se ajusta el error relativo**, no los segundos, para que no decidan solas las redes más lentas. Dejando fuera
  cada red baja del 16 al 12 % en la 3060 Ti, queda igual en la T4 (7 %) y sube del 13 al 14 % en la V100.
- **Contra entrenamientos reales**, que no entran en el ajuste: 28 configuraciones entre ×0,82 y ×1,20 de lo
  predicho, con un error medio del 11 % en la 3060 Ti (23) y en la T4 (5, todas de BigEarthNet
  y casi todas de ViT-B) (§11). *Reserva:* el criterio del error relativo se
  eligió conociendo ya los runs de la 3060 Ti, aunque lo respalda la comprobación por redes de arriba.
- **GPU sin medidas:** el ajuste de la 3060 Ti pasado por TFLOPS (sin π) y ancho de banda. Como si no se
  hubieran medido, la T4 sale con un 22 % de error (mediana ×1,20, optimista) y la V100 con un 25 % (×0,76,
  pesimista); quitado el factor común, 6 y 17 %.

### Tercera GPU: la V100 de VERODE (26/11/2026)

Medidas en la V100-PCIE-32GB de `verode21` (límite de 250 W), en dos pasos y en este orden:

1. **Barrido sintético** (`cluster/benchmark/throughput_sweep.py`, las campañas de la T4 más la de
   AMP a 512 px: 79 medidas, ninguna sin memoria; `logs/verode/benchmark/throughput_v100_26112026.csv`).
2. **Ocho entrenamientos reales de PANDA** (512 px, AMP, lote 16, 4 épocas; `cluster/experiments/v100_panda.sh`;
   `logs/verode/panda/single/`), que no intervienen en ningún ajuste del throughput (de ellos
   sale, en cambio, la potencia: ver el final de la sección).

**Sin calibrar (validación fuera de muestra del traslado por hoja técnica).** Con el ajuste de la
3060 Ti escalado por TFLOPS·π y ancho de banda, el predictor acertó las medidas sintéticas con un
19 % de error medio a 512 px (mediana ×1,09 optimista con lote 16, ×1,12 con lotes 8 y 16; en la
T4 fue ×1,46) y un 36 % a 224 px con
lotes de 8 a 64, donde se queda corto: el coste fijo por paso de la V100 es casi el doble que el de
la 3060 Ti. En fp32, donde el predictor usaba entonces solo FLOPs (MFU), el error era de 114 % a 224 px y
54 % a 512 px, en las dos direcciones (−40 % en ViT y ResNet, +200 % o más en EfficientNet).

**Calibración (dentro de muestra, 26/11/2026; ampliada el 18/12, abajo).** El mismo diseño de 33
medidas que la T4 (13 modelos a 512 px con lote 16 y 5 a 224 px con lotes 8-64) dio
`a = 1,24e-4 s/GFLOP`, `b = 8,75e-3 s/GB` y **`d = 34 ms` por paso**: 13 % de error medio, 15 %
dejando fuera cada modelo. Desde el 18/12, `THROUGHPUT_FITS` usa el ajuste de 52 puntos (`d = 32 ms`).
`d` duplica el de las otras dos GPU (18-20 ms). Hipótesis sin medir: es trabajo del procesador del
nodo (un Xeon Gold 6230N a 2,3 GHz), no de la GPU.

**Validación con entrenamientos reales** (tiempo por época con validación, mediana sin la primera
época; `scripts/predictor_architecture_study.py`; la columna "Calibrado" es la del ajuste del 26/11,
y el del 18/12 da el mismo 13 % de media):

| Modelo | Real | Sin calibrar | Calibrado | Solo FLOPs |
|---|---|---|---|---|
| ViT-S | 77 s | −2 % | +1 % | +26 % |
| DeiT-III-S | 80 s | −3 % | +0 % | +22 % |
| Swin-T | 105 s | −23 % | −14 % | −23 % |
| ConvNeXt-T | 80 s | −4 % | +8 % | −7 % |
| ResNet-50 | 65 s | +6 % | +18 % | +6 % |
| EfficientNet-B0 | 49 s | +42 % | +42 % | +42 % |
| EfficientNetV2-S | 81 s | −5 % | +16 % | −14 % |
| ViT-B | 157 s | +18 % | +6 % | +95 % |
| **\|error\| medio** | | **13 %** | **13 %** | **30 %** |

- **Los tres términos funcionan en una tercera GPU** (13 % frente al 30 % de solo FLOPs), pero la
  calibración con lotes sintéticos **no mejora** el error medio con entrenamientos reales: acerca
  los *transformers* (ViT-B +18 → +6 %, Swin-T −23 → −14 %) y aleja las CNN (ResNet-50 +6 → +18 %,
  EfficientNetV2-S −5 → +16 %). Con datos reales y procesos de carga en paralelo, parte del coste
  fijo por paso que mide el barrido sintético se solapa.
- **EfficientNet-B0 (+42 %) no es un fallo del cómputo:** el predictor la da por limitada por el
  disco (el suelo `DISK_RIO` de SSD, 69 s por época), pero los mosaicos estaban en la caché de RAM
  del nodo (270 GB) y la época dura 49 s. El término de I/O no conoce la caché.
- **La primera época es lenta por el disco de red:** el ViT-S tardó 143 s en la primera (lectura en
  frío desde NFS: ~62 img/s con 8 procesos de carga) y 77 s en las demás, cuando los mosaicos ya
  están en la caché de RAM y ViT-S entrena a ~113 img/s, como en sintético. Además, guardar
  `best.pt` y `last.pt` en el NFS alarga el tiempo de reloj de cada época (~42 s con ViT-S, ~164 s
  con ViT-B); `epoch_time_s`, que es lo que se compara, no lo incluye.
- **Potencia:** entrenando, la V100 gasta **181 W** de mediana (142-218 W según el modelo; evaluando,
  0,65 de eso en estos runs, con la evaluación esperando al disco). La tabla decía 103 W, sacados de lecturas escasas de la fase de evaluación de mayo,
  y la energía de toda predicción en V100 salía un 45 % baja: `train_power_w` pasa a 181 W
  (calibración con estos mismos runs).

**Ampliación de la calibración (18/12/2026).** A la V100 le faltaban los puntos que la 3060 Ti sí
tiene: las 10 arquitecturas a 384 px y 5 de ellas a 224 px, con lote 16. Se midieron con el mismo
benchmark, junto con ViT-Ti y ViT-B a 224 px con lotes 32 y 64: 19 puntos nuevos
(`logs/verode/benchmark/throughput_v100_18122026.csv`). Repetidos, ViT-S a 224 px con lotes 32 y 64
dan un 3-5 % menos que el 26/11: es la variación entre días del propio benchmark.

- **Validación fuera de muestra:** el ajuste de 33 puntos predijo los 19 nuevos con un **16,5 % de
  error medio, pesimista en 15 de 19** (mediana −15 %). El peor caso, ViT-B a 224 px: −27 a −32 %.
- **Recalibrado con los 52 puntos:** `a = 1,16e-4 s/GFLOP`, `b = 8,95e-3 s/GB`, `d = 32 ms`. Error
  medio dentro de muestra del 13 % (12,7 % a 512 px), 15 % dejando fuera cada arquitectura; en los 19
  puntos nuevos baja al 14,7 %. **Con los ocho entrenamientos reales no cambia nada:** 13 % de error
  medio, con ViT-B de +6 a +2 % y ResNet-50 de +18 a +15 %.
- **Lo que la recalibración no arregla** (mediana del error por familia, dentro de muestra, todos los
  lotes; MaxViT solo está a 512 px):

| Familia | 224 px | 384 px | 512 px |
|---|---|---|---|
| ViT, DeiT, EVA | −13 % | −11 % | +7 % |
| Swin, SwinV2, MaxViT | +13 % | +15 % | +24 % |
| CNN | −7 % | −14 % | −10 % |

  En las redes de atención global, el coste en la V100 crece con la resolución más deprisa de lo que
  explican FLOPs y bytes guardados: el modelo es pesimista con pocos *tokens* y optimista con muchos.
  En la 3060 Ti la tendencia es mucho más suave (−11 %, −4 %, −3 %). Swin y MaxViT siguen
  optimistas en las dos GPU, por el coste por bloque sin FLOPs de §9. Con este dato, ViT-B a 224 px
  queda un 25 % pesimista: es un límite de la forma `a·F + b·A + d/B`, no de los datos.
- **Comprobado: la V100 no tiene FlashAttention, pero eso no explica el error** (18/12/2026). La
  hipótesis era que en sm70 la atención va por un kernel más lento. `scripts/attention_backend_study.py`
  mide la atención sola (fwd+bwd en fp16, cabezas de 64) en las dos GPU
  (`docs/research/datos/atencion_sdpa_*.csv`), con las formas exactas de cada punto de calibración
  (`atencion_formas_*.csv`):

| Con forma de ViT-B, lote 32 | 197 *tokens* | 577 | 1025 |
|---|---|---|---|
| V100: kernel `efficient` (TFLOPS útiles) | 7,3 | 12,9 | 15,1 |
| V100: GEMM de la MLP | 68,5 | 75,6 | 77,8 |
| 3060 Ti: kernel `flash` | 9,0 | 17,7 | 19,5 |
| 3060 Ti: GEMM de la MLP | 24,3 | 30,7 | 33,4 |

  - **La primera parte se cumple.** PyTorch elige `efficient` en la V100 porque `flash` no está
    disponible en sm70. Ese kernel rinde entre 5 y 9 veces menos que un GEMM de la misma GPU (de
    197 a 1025 *tokens*); en la 3060 Ti, `flash` rinde entre 1,7 y 2,7 veces menos. En los puntos de
    calibración, la atención es el 12-45 % del paso de un ViT en la V100 y el 7-32 % en la 3060 Ti:
    lo que `a·F` cobra por esos FLOPs se queda corto.
  - **Pero no es lo que falla.** El contraste resta del paso medido la atención medida (y sus
    FLOPs de `F`) y reajusta `a`, `b` y `d`. La tendencia con la resolución desaparece: en la V100,
    la mediana de los ViT queda en −12 %, −13 % y −7 % a 224, 384 y 512 px. Pero el error medio no
    baja (13,5 % → 13,3 % en la V100) y en la 3060 Ti sube (9,0 % → 10,4 %). Los ViT siguen un 10 %
    pesimistas en la V100.
  - **Decisión:** no se añade un término de atención. Exigiría medir la atención en cada GPU, no
    mejora la predicción y deja `a` en un valor imposible: equivale a 126 TFLOPS en fp16, por
    encima de los 112 de pico de la V100 (sin el término, 52). Es señal de que el ajuste compensa
    con `b`. El desfase de la familia ViT en la V100 sigue sin explicar. Una pista para seguir, en
    los propios datos de calibración: a 224 px, con lotes de 8 y 16, todas las redes de la V100
    tardan 42-49 ms por paso, sea cual sea el modelo, el mismo suelo de coste fijo que en §10.
    `tests/unit/test_attention_hypothesis.py` fija estas cifras. **Seguido en §9 ("En la V100"):**
    la radiografía muestra que el error de los ViT está fuera de los bloques, en el coste fijo `d`,
    que con la GPU cargada se solapa con ella en vez de sumarse.
- **Descartado: que el coste fijo `d` se solape con la GPU.** Con un procesador lento parecía
  razonable usar `max(GPU, d)` en vez de la suma. Con el mismo protocolo para las dos formas
  (mínimos cuadrados del error en logaritmo, dejando fuera cada modelo), `max` empeora en la 3060 Ti
  (14,5 % frente a 10,5 %) y empata en la V100 (13,5 % frente a 13,8 %); con otras pérdidas sale peor
  en las dos. No compensa cambiar la forma. El
  benchmark copia cada lote desde la CPU, y esa copia obliga a la CPU a esperar a la GPU en cada paso,
  como en un entrenamiento real.

**Coste fijo por kernel (18-19/12/2026), probado y no adoptado.** El coste fijo `d` es el mismo para
todas las redes. Pero un paso de ViT lanza unos 730 kernels y uno de MaxViT o EfficientNetV2 unos
2300-2700, y cada lanzamiento cuesta tiempo de CPU. La prueba sustituye `d/B` por `k·S/B`, con `S`
el número de operaciones del paso de cada red, y mantiene tres parámetros por GPU. Ajuste por
mínimos cuadrados sobre el tiempo por imagen, el protocolo de `THROUGHPUT_FITS`.
`scripts/fixed_cost_study.py` lo calcula todo a partir de los datos. `S` se probó de dos maneras:

- **Operaciones en CPU** (`src.model_profile.op_count`): operaciones de ATen de un forward y un
  backward, sin vistas ni reservas de memoria. Se calcula sin GPU, como los FLOPs.
- **Kernels CUDA medidos**: los lanzamientos de un paso real, con AMP y AdamW, contados con
  `torch.profiler` en la 3060 Ti
  ([`lanzamientos_cuda_3060ti.csv`](research/datos/lanzamientos_cuda_3060ti.csv)). Se usa la misma
  cuenta en las tres GPU.

| GPU | Puntos | Arquitecturas | `d/B`: dentro / sin la arquitectura | `k·ops/B` | `k·kernels/B` |
|---|---|---|---|---|---|
| RTX 3060 Ti | 45 | 10 | 9,0 % / 10,8 % | 8,0 % / 9,5 % | 7,5 % / 8,9 % |
| Tesla T4 | 33 | 13 | 12,5 % / 14,2 % | 12,2 % / 13,7 % | 11,6 % / 12,9 % |
| Tesla V100 | 52 | 14 | 13,4 % / 15,3 % | 13,1 % / 15,3 % | 12,2 % / 14,3 % |

**Fuera de muestra.** Se midieron cinco arquitecturas que ningún ajuste ha visto
([`throughput_fuera_muestra_3060ti.csv`](research/datos/throughput_fuera_muestra_3060ti.csv)):
PVTv2-B2, PoolFormer-S24, RegNetY-3.2GF y CoAtNet-0 a 224 px con lotes 16 y 32, y XCiT-S a 512 px.
Para predecirlas se usa el ajuste de la 3060 Ti con sus 45 puntos.

| Red | Lote | Medido (img/s) | `d/B` | `k·ops/B` | `k·kernels/B` |
|---|---|---|---|---|---|
| PVTv2-B2 | 16 / 32 | 229,8 / 277,8 | +10 % / +6 % | +9 % / +8 % | −2 % / +0 % |
| PoolFormer-S24 | 16 / 32 | 239,7 / 280,7 | +28 % / +31 % | +26 % / +33 % | +11 % / +22 % |
| RegNetY-3.2GF | 16 / 32 | 256,1 / 295,1 | +30 % / +38 % | +16 % / +30 % | +9 % / +25 % |
| CoAtNet-0 | 16 / 32 | 232,8 / 274,0 | +1 % / −1 % | +3 % / +2 % | +0 % / +0 % |
| XCiT-S, 512 px | 8 / 16 | 50,3 / 57,6 | +35 % / +28 % | +14 % / +17 % | +16 % / +19 % |
| **Error medio** | | | **20,9 %** | **15,8 %** | **10,7 %** |

- **Con los kernels medidos, el error con arquitecturas nuevas se reduce a la mitad** (20,9 → 10,7 %),
  aunque no todo es acierto (siguiente punto). Dejando fuera cada arquitectura también gana en las
  tres GPU, de 1 a 2 puntos. `k` sale entre 17 y 30 µs por kernel, el orden del coste de lanzar una
  operación desde PyTorch.
- **La cuenta en CPU se queda a medio camino** (15,8 %) y en la V100 no gana nada. Sigue a los
  kernels con R² = 0,905, pero a PoolFormer y PVTv2 les cuenta menos de la mitad (670-700 frente a
  1600-1670): en CUDA sus capas lanzan varios kernels donde en CPU hay una sola operación.
- **Parte de la mejora es compensación de errores.** Con los dos lotes de cada red se puede
  separar el error en una parte por imagen y otra por paso.
  - En PoolFormer y RegNetY, con `d/B`, falta coste por imagen (0,8-1,0 ms, un 19-25 % del tiempo)
    y el coste por paso sale casi bien. Con `k·kernels/B` sigue faltando lo mismo por imagen, pero
    el término por paso cobra 7-11 ms de más. Ese exceso tapa parte del hueco, y más cuanto menor
    es el lote: PoolFormer pasa del 28 al 11 % con lote 16, pero solo del 31 al 22 % con lote 32.
    Estas dos redes aportan unos 60 de los 102 puntos de error que se ganan.
  - La mejora que sí se debe a contar bien el coste fijo está en XCiT: con `d/B` le faltaban
    22,5 ms por paso y con los kernels, −0,9 ms. En PVTv2 ocurre en parte.
  - Por tanto, el 10,7 % depende del lote, y solo se midieron lotes de 8 a 32. Además, estas cinco
    redes sirvieron para elegir la forma, así que no es una validación limpia de ella.
  - Lo que sigue fallando, un 22-25 % en PoolFormer y RegNetY con lote 32 y un 16-19 % en XCiT, es
    coste por imagen que F y A no ven.
- **Por qué no se adopta todavía.** Haría falta guardar en cada `ModelSpec` los kernels medidos
  (una GPU para medirlos) o aceptar la mitad de la mejora con la cuenta en CPU. Además, la cuenta de
  la 3060 Ti se usa también en la T4 y la V100, donde la atención va por otros kernels. Antes de
  tocar `THROUGHPUT_FITS` hay que contar los kernels en la propia V100 y repetir la validación
  fuera de muestra en una segunda GPU, con lotes grandes (64), y con arquitecturas que no se hayan
  usado para elegir la forma. Hecho el 19/12: "Validación limpia en dos GPU", más abajo.
- **Límites de la comparación.** Los kernels se contaron a la resolución menor de cada red y se
  aplican a las demás. En Swin el número de operaciones cambia con el tamaño: 811 a 224 px y 860 a
  384 y 512 px. Además, ViT-Ti, ViT-S y ViT-B tienen la misma cuenta y son grupos distintos: al dejar
  fuera uno, los otros siguen en el ajuste, con la misma convención que el ajuste de producción.
- **Dos fallos encontrados al medir.** MobileNetV3 no entrenaba: la cabeza tomaba `num_features`
  en vez de `head_hidden_size`. Se arregló en `src/models/vit.py`. CaiT no se puede perfilar: el
  contador de FLOPs falla con su atención de clase. Por eso queda fuera de la tabla, aunque su
  benchmark está medido (`logs/local/benchmark/benchmark_18122026_130749.*`).

**Validación limpia en dos GPU (19/12/2026): mejora modesta, no se adopta.** Se hizo lo que pedía
el punto anterior. Primero se fijaron en el código siete arquitecturas que no se habían usado para
elegir la forma (`VALIDATION` en `scripts/fixed_cost_study.py`: MLP-Mixer-B/16, DenseNet-121,
Twins-SVT-S, MobileViTv2, FocalNet-T, EdgeNeXt-S y HRNet-W18-small), con el protocolo de antes:
cada forma ajustada con toda la calibración de su GPU. Después se midieron a 224 px en la 3060 Ti
(lotes 32 y 64) y en la V100 (32, 64 y 128), y se contaron los kernels en la propia V100
([`lanzamientos_cuda_v100.csv`](research/datos/lanzamientos_cuda_v100.csv); experimento en
`cluster/experiments/kernels_validacion.sh`; datos en
[`throughput_fuera_muestra_3060ti.csv`](research/datos/throughput_fuera_muestra_3060ti.csv) y
[`throughput_fuera_muestra_v100.csv`](research/datos/throughput_fuera_muestra_v100.csv)).

| Error medio, siete redes nuevas | Puntos | `d/B` | `k·ops/B` | `k·kernels/B` |
|---|---|---|---|---|
| RTX 3060 Ti, lote 32 | 7 | 23,4 % | 17,7 % | 11,7 % |
| RTX 3060 Ti, lote 64 | 7 | 29,8 % | 25,7 % | 21,5 % |
| **RTX 3060 Ti, total** | 14 | **26,6 %** | **21,7 %** | **16,6 %** |
| Tesla V100, lote 32 | 7 | 17,5 % | 11,5 % | 14,3 % |
| Tesla V100, lote 64 | 7 | 21,2 % | 20,0 % | 14,5 % |
| Tesla V100, lote 128 | 7 | 26,6 % | 31,0 % | 25,3 % |
| **Tesla V100, total** | 21 | **21,8 %** | **20,8 %** | **18,1 %** |

- **El coste por kernel sigue ganando, pero menos.** En la 3060 Ti mejora 10 de los 14 puntos; en
  la V100, 12 de 21. Cuatro de las redes del 18/12 medidas en la V100 (todas menos XCiT, 12 puntos)
  no ganan nada (9,9 → 9,8 %).
- **Con lotes grandes la ganancia casi desaparece**, como se espera de un término dividido por `B`:
  con lote 128 en la V100 queda en 1,3 puntos. No baja de forma regular: en la V100 gana 3,2 puntos
  con lote 32 y 6,7 con 64, y con lote 32 la cuenta en CPU (`k·ops/B`, 11,5 %) va mejor que los
  kernels (14,3 %).
- **Contar los kernels en la propia V100 no ayuda.** La mayoría salen entre un 2 y un 5 % más que en
  la 3060 Ti. Las excepciones son ConvNeXt-S (2444 frente a 1734, +41 %), EfficientNet-B0 (1559
  frente a 1053, +48 %) y EVA02-S (1614 frente a 1320, +22 %), con convoluciones *depthwise* o
  atención sin FlashAttention, y en menor medida FocalNet-T y ViT-Ti (+9 %), ResNet-50 (+7 %) y Swin-T
  (+5 %). Dejando fuera cada arquitectura dan un 15,5 % de error, frente al 14,3 % con la cuenta de
  la 3060 Ti y el 15,3 % de `d/B`. Con las redes nuevas, 18,1 % frente a 17,6 %. Los kernels se
  contaron con lote 4; en esas operaciones el número puede cambiar con el lote.
- **Lo que domina es coste por imagen que F y A no ven.** Con `d/B`, Twins, EdgeNeXt, FocalNet y HRNet
  salen optimistas, y más cuanto mayor es el lote (HRNet en la V100: +51, +59 y +73 %). En la 3060 Ti
  la forma con `d/B` es optimista en 13 de los 14 puntos. En cambio, MLP-Mixer, casi todo GEMM,
  sale pesimista en la V100 con cualquier lote (un 23-28 % con `d/B`), como ViT-B a 224 px.
- **Decisión: `THROUGHPUT_FITS` no cambia.** Adoptar `k·kernels/B` exigiría medir en una GPU los
  kernels de cada red para una ganancia de 4 a 10 puntos que desaparece con lotes grandes. El
  siguiente paso del predictor es el coste por imagen: qué tráfico de memoria de las operaciones sin
  FLOPs (normalizaciones, activaciones, reordenaciones) no recoge `A`. Para ese estudio, estas
  siete redes pasan a ser de desarrollo: antes de medir habrá que fijar otro conjunto de validación.
- **Un fallo de medida, corregido.** La primera tanda de benchmarks salió en FP32: con
  `paravit benchmark`, la precisión se elige con `--precision amp`, no con
  `--set training.precision=amp`. Se descartó entera y se repitió; todos los ficheros usados dicen
  `#precision,amp`.
- **Desfase entre sesiones: la 3060 Ti iba un 5,7 % más lenta.** Para separar el error del modelo
  del estado de la sesión de medida, se volvieron a medir en la misma sesión redes de la calibración (puntos
  de control: ViT-S, ResNet-50, EfficientNet-B0, ConvNeXt-T y Swin-T con lotes de 16 a 64, y en la
  V100 también ViT-B). En la 3060 Ti todas salieron entre un 3,5 y un 6,8 % más lentas que el 23/11
  (media −5,7 %, 15 puntos, igual con todos los lotes). Entre las dos fechas cambiaron la ficha de
  dataset (`panda` el 23/11, `medmnist_derma` el 19/12) y algunas dependencias (timm 1.0.31 →
  1.0.32; torch es el mismo); como los controles se midieron igual que las redes nuevas, el factor
  recoge todo eso. En la V100, igual
  que en su calibración (−0,3 %, 18 puntos; los de lote 16 van de −7 a +11 % porque ahí manda la CPU).
  Descontado el desfase, las siete redes nuevas en la 3060 Ti dan un 20,9 % con `d/B` y un 12,4 %
  con `k·kernels/B` (siguen un 19 % optimistas con `d/B`); la conclusión no cambia. Desde ahora,
  cada tanda fuera de muestra lleva sus puntos de control: `scripts/fixed_cost_study.py` calcula el
  desfase de cada sesión (`session_drift`) y da los errores con y sin él. Las tandas anteriores (las
  cinco redes del 18/12) no tienen control.

**Tiempo por clase de operación (19/12/2026): un indicio, sin adoptar.** Para saber en qué se va
el coste por imagen que F y A no ven, `scripts/op_class_study.py` mide en la GPU un paso de
entrenamiento real (AMP, AdamW, datos sintéticos, lotes 32 y 64) repartido por clase de operación.
Con `torch.profiler`, cada kernel se carga a la operación con clase más externa que lo lanza. Las
clases son GEMM, convolución densa, convolución agrupada o *depthwise*, atención, normalización, el
paso del optimizador y el resto, sobre todo elementales. Cada clase se compara con su *roofline*,
calculado con los totales de la clase: `max(FLOPs/pico, bytes/ancho de banda)` con los FLOPs y bytes
de todas sus operaciones (tipos reales) y el pico en AMP y el ancho de banda de `GPU_TABLE`. No es el
*roofline* operación a operación: cuando una clase mezcla operaciones limitadas por cómputo y por
memoria, sale más bajo y el cociente medido/*roofline*, más alto. El pico de `GPU_TABLE` es una
eficacia medida, no un techo físico, así que un cociente puede bajar de 1 (GEMM en la V100). El
contador de FLOPs de PyTorch infla el backward de las convoluciones agrupadas (un paso de
EfficientNet o ConvNeXt sumaba de 17 a 89 veces los FLOPs del forward, frente a unas 6), así que las
convoluciones se cuentan a partir de sus formas. Datos en
[`tiempo_por_clase_3060ti.csv`](research/datos/tiempo_por_clase_3060ti.csv) y
[`tiempo_por_clase_v100.csv`](research/datos/tiempo_por_clase_v100.csv).

| Medido / *roofline*, 3060 Ti | Calibración | Redes del 18/12 | Redes del 19/12 | Validación 2 |
|---|---|---|---|---|
| GEMM | 1,4× | 1,6× | 1,7× | 1,7× |
| Convolución densa | 2,9× | 2,5× | 3,2× | 2,4× |
| Convolución agrupada | 4,3× | 3,7× | 3,7× | 4,9× |
| Atención | 3,4× | 4,1× | 21,1× | 5,9× |
| Normalización | 2,0× | 2,2× | 2,5× | 2,4× |
| Resto (elementales) | 1,3× | 1,3× | 1,3× | 1,3× |
| Paso del optimizador | 1,7× | 1,6× | 1,7× | 1,7× |

- **Casi todas las clases rinden parecido en todas las redes; lo que cambia es la mezcla.** En la
  calibración la GEMM es el 30 % del tiempo de kernels, y en las redes nuevas, entre el 11 y el
  20 %; las convoluciones densas pasan del 13 % al 24-27 %. Un FLOP de convolución cuesta unas dos
  veces lo que uno de GEMM, y `a·F` los cobra igual: por eso las redes convolucionales nuevas
  salían optimistas. En la V100 pasa lo mismo, con la agrupada de 4,8 a 6×, la normalización de 3,8
  a 5,9× y la GEMM de 0,8 a 1,5×.
- **La excepción es la atención**, que pesa poco (2-4 % del tiempo en la 3060 Ti) pero varía mucho: 21× en las
  redes del 19/12 de la 3060 Ti y 23,5× en la V100, por Twins. En Twins la GEMM va a 2,3× (1,4× en la
  V100) y su atención, a 21×.
- **Lo que queda son operaciones pequeñas.** Las convoluciones de 18-36 canales de HRNet tardan 4-5
  veces su *roofline* (4,7× en la 3060 Ti, 4,0× en la V100). Es donde ayuda el término por kernel.
- **Forma candidata.** El tiempo por imagen es el *roofline* de cuatro grupos de clases, cada uno
  con su eficiencia (GEMM y atención, convoluciones, normalización y resto, paso del optimizador),
  más `k·K/B`, con `K` los kernels del paso. Son cinco parámetros por GPU, ajustados con las redes
  de calibración. Se eligió mirando las redes del 18 y el 19/12; esas primeras medidas no están en el
  repo: las de los ficheros se repitieron todas juntas después de congelar la forma.

**Validación.** La forma (`FROZEN_FORM`) y siete arquitecturas nuevas (`VALIDATION_2`:
MobileNetV3-L, GhostNet, DLA-34, Visformer-S, DaViT-T, GCViT-T y CSPResNet-50, ninguna medida antes
en el repo) quedaron fijadas en el código antes de medirlas (commit `a3c30aa`). Son 13 puntos en la
3060 Ti (GCViT no cabe con lote 64) y 14 en la V100. Error medio del tiempo por imagen; todas las
formas se ajustan igual, con el paso medido en la GPU de las redes de calibración:

| Forma | 3060 Ti: sin la arquitectura | 3060 Ti: validación 2 | V100: sin la arquitectura | V100: validación 2 |
|---|---|---|---|---|
| `a·F + b·A + d/B` (la forma de `THROUGHPUT_FITS`, reajustada) | 10,7 % | 15,1 % | 14,4 % | 18,0 % |
| `a·F + b·A + k·K/B` | 8,5 % | 14,5 % | 11,9 % | 11,9 % |
| **4 grupos + `k·K/B` (congelada)** | **6,0 %** | **10,5 %** | **13,3 %** | **13,4 %** |
| 4 grupos + `d/B` | 8,8 % | 9,2 % | 20,6 % | 21,2 % |

- **La congelada mejora a `a·F + b·A + d/B` en media**, unos 4,6 puntos en cada GPU, **pero no es
  concluyente.** Por arquitectura gana en 6 de 7 en la 3060 Ti (MobileNetV3 empeora 16 puntos) y en
  4 de 7 en la V100 (empeoran DaViT, MobileNetV3 y Visformer; la media la sostienen CSPResNet y
  GCViT). Con un *bootstrap* por arquitectura, el intervalo del 90 % de la ganancia es [−1,3; +11,6]
  puntos en la 3060 Ti y [−3,1; +12,4] en la V100: los dos incluyen el cero.
- **Tampoco es la mejor forma en ninguna GPU.** En la 3060 Ti los cuatro grupos sin término por
  kernel dan menos error (9,2 %). En la V100, el término por kernel con F y A (11,9 %) es mejor que
  la congelada, y los cuatro grupos sin él van mal (21 %). Allí, con lote 32, muchas redes las
  limita la CPU del nodo (el paso dura 1,8 veces la suma de kernels en EfficientNetV2-S y el doble en
  ViT-Ti), que es lo que recoge `k·K/B`. El ajuste de la congelada en la V100 da además un
  coeficiente negativo al grupo del optimizador (−0,62), sin sentido físico. Con las redes del 19/12,
  en la V100 empeora (14,8 → 20,6 %).
- **Qué queda.** Un indicio de que separar las convoluciones de la GEMM ayuda en la 3060 Ti, y de que
  en la V100 lo que más pesa es el coste de lanzar kernels. Las medidas son el paso en la GPU con
  datos sintéticos, no el benchmark con el que se calibra `THROUGHPUT_FITS`, y los rasgos (*roofline*
  por clase y kernels) se sacan hoy con una GPU. Para seguir: más arquitecturas de validación
  (siete dan intervalos muy anchos), rasgos sin GPU y validación contra el benchmark.

**Validación con runs largos (26-27/11/2026).** Doce entrenamientos de hasta 15 épocas (dos
pararon antes por *early stopping*) de PANDA en la misma V100, que no intervienen en ningún ajuste: Swin-T con 16 tiles a 512 px, 36 tiles a 768 y
1024 px y 64 tiles a 768 px, ViT-B y SwinV2-T con 36 tiles a 768 px (`docs/datasets/panda.md`,
"Mosaicos más grandes"). Predicho con el ajuste del 26/11; con el del 18/12 el cómputo por imagen baja
un poco (Swin-T a 512 px y lote 16, −2 %), así que estos errores, ya optimistas, crecerían 1-3 puntos:

| Modelo y entrada | Runs | Real (s/época) | Predicho | Error |
|---|---|---|---|---|
| Swin-T, 512 px | 1 | 106 | 90 | −15 % |
| Swin-T, 768 px (36 y 64 tiles) | 6 | 212 | 165 | −22 % |
| Swin-T, 1024 px | 3 | 374 | 279 | −25 % |
| SwinV2-T, 768 px | 1 | 252 | 184 | −27 % |
| ViT-B, 768 px | 1 | 474 | 405 | −15 % |

- **Tiempo: 22 % de error medio, siempre por debajo**, y más cuanto mayor es la resolución en la
  familia Swin, el punto débil ya conocido del modelo de tres términos (ajustado a 224 y 512 px).
- **Potencia: 191 W medidos frente a 181 W predichos (+5 %)**, fuera de muestra. Son todos runs de
  la familia Swin y de ViT-B (Swin-T ya gastaba 182 W en la calibración): validan el paso a más
  resolución, no la dispersión entre modelos (142-218 W).
- **Potencia de evaluación:** depende del modelo, no del disco. En los ocho runs de 512 px los
  ligeros evalúan a 0,58-0,69 de la potencia de entrenamiento (ViT-S, DeiT-S, ResNet-50,
  EfficientNet-B0 y V2-S, ConvNeXt-T) y Swin-T y ViT-B a 0,86-0,93; el control de Swin-T con 24
  procesos de carga da 0,87, lo mismo que con 8. Los doce runs largos, todos de modelos pesados,
  dan 0,89. La V100 se queda con la mediana de los ocho (`eval_power_fraction = 0,65`); una
  fracción por modelo queda pendiente. El tiempo de evaluación lo predice `max(cómputo, suelo de
  I/O)`: con los mosaicos de PANDA en Swin-T sale el suelo de I/O (12 s).

**Pendiente.** Un término de I/O que distinga disco, caché y decodificación en CPU, y entender
por qué el coste por paso del barrido sintético no se ve entero en los entrenamientos.

### Comparación con modelos de referencia (29/11/2026)

Lo que pediría un revisor: ¿gana el modelo de tres términos a modelos más simples con los mismos
datos? Se comparan sobre las 36 medidas del barrido a 512 px, AMP y lote 16 (10 modelos en la 3060 Ti y
13 en la T4 y en la V100; `throughput_arquitecturas_amp.csv`), con calibración y validación
separadas (`src/analysis/baselines.py`, `scripts/predictor_baselines.py`):

- `flops`: `t = a·F`.
- `roofline_peak`: `t = máx(3·2·F / P, A / BW)` con los picos de la GPU (`P` = TFLOPS fp32 de la hoja × π,
  con π medido en cada GPU sobre otra carga: 2,54 en la 3060 Ti, 3,8 de BigEarthNet en la T4 y 3,5
  típico en la V100; `BW` = ancho de banda de DRAM de la hoja), sin ajustar nada.
- `roofline_fit`: el mismo roofline dividido por una eficiencia común `η` ajustada (media geométrica
  de lo que todos los modelos pierden respecto al pico).
- `params`: `t = c·parámetros`.
- `free_ols`: `t = a·F + b·A + c₀` por mínimos cuadrados, sin física ni hoja técnica.
- `free_ols_spec`: `t = a·F/P + b·A/BW + c₀` por mínimos cuadrados con los puntos de varias GPU
  juntos: la hoja técnica entra en las variables, pero no hay constantes por GPU que trasladar.
- `three_term`: el modelo del predictor, `t = a·F + b·A + d/B`.

Dos protocolos; en los dos, el modelo o la GPU evaluados no intervienen en el ajuste:

- **Modelo fuera:** cada medida se predice con un ajuste de los demás modelos de su misma GPU.
- **GPU fuera:** se calibra con las otras dos GPU y se traslada a la tercera solo con las hojas
  técnicas (`a` por el cociente de TFLOPS·π, con π medido en cada GPU; `b` y `c` por el de ancho de banda; `η` y `d` sin
  cambio), promediando geométricamente las dos trasladadas. `free_ols` no tiene física con la que
  trasladar: se ajusta con los puntos de las otras dos GPU juntos, sin saber de cuál vienen;
  `free_ols_spec` también los junta, pero tras dividir por `P` y `BW`.

Error medio absoluto / percentil 90 del throughput (img/s):

| Modelo fuera | 3060 Ti | T4 | V100 | Global |
|---|---|---|---|---|
| `flops` | 194 % / 648 % | 159 % / 493 % | 162 % / 492 % | 170 % / 599 % |
| `roofline_peak` | 300 % / 520 % | 552 % / 862 % | 347 % / 786 % | 408 % / 859 % |
| `roofline_fit` | 42 % / 79 % | 46 % / 70 % | 59 % / 152 % | 49 % / 81 % |
| `params` | 61 % / 146 % | 58 % / 157 % | 66 % / 139 % | 62 % / 153 % |
| `free_ols` | 13 % / 21 % | 14 % / 24 % | 16 % / 27 % | 15 % / 26 % |
| `free_ols_spec` | 13 % / 21 % | 14 % / 24 % | 16 % / 27 % | 15 % / 26 % |
| **`three_term`** | **13 % / 21 %** | **14 % / 24 %** | **16 % / 27 %** | **15 % / 26 %** |

| GPU fuera | 3060 Ti | T4 | V100 | Global |
|---|---|---|---|---|
| `flops` | 135 % / 468 % | 317 % / 907 % | 110 % / 342 % | 191 % / 541 % |
| `roofline_peak` | 300 % / 520 % | 552 % / 862 % | 347 % / 786 % | 408 % / 859 % |
| `roofline_fit` | 33 % / 52 % | 83 % / 157 % | 47 % / 99 % | 56 % / 147 % |
| `params` | 35 % / 53 % | 84 % / 199 % | 93 % / 191 % | 74 % / 189 % |
| `free_ols` | 29 % / 41 % | 141 % / 205 % | 52 % / 65 % | 78 % / 152 % |
| `free_ols_spec` | 27 % / 42 % | 48 % / 77 % | 34 % / 44 % | 37 % / 61 % |
| **`three_term`** | **25 % / 40 %** | **43 % / 72 %** | **13 % / 21 %** | **27 % / 48 %** |

Lectura:

- **Ningún baseline supera a los tres términos** con el protocolo principal; con el modelo fuera,
  `free_ols` (y `free_ols_spec`) empatan porque es la misma regresión: con un solo tamaño de lote,
  `d/B` es el término independiente. No es una victoria sobre la estadística libre; es lo que cabe
  esperar cuando `F` y `A` ya traen la información.
- **La hoja técnica y el ajuste por GPU aportan cosas distintas** al cambiar de GPU. Meter la hoja
  en las variables (`free_ols_spec`) baja el error global de 78 % a 37 % (en la T4, de 141 % a
  48 %); ajustar además `a`, `b` y `d` por GPU y trasladarlos baja de 37 % a 27 %.
- **Solo FLOPs falla por la falta del término de memoria, no por el ajuste:** 170 % de error medio con
  la constante ya ajustada, porque EfficientNet, Swin y MaxViT no cuestan lo que dicen sus FLOPs.
- **El roofline sin ajustar es inútil en absoluto** (408 %): ningún modelo se acerca al pico. Con una
  sola eficiencia común es una referencia decente (49 % y 56 %). En la 3060 Ti con la GPU fuera, la
  referencia más cercana a los tres términos (25 % / 40 %) es `free_ols_spec` (27 % / 42 %), luego
  `free_ols` (29 % / 41 %) y `roofline_fit` queda en 33 % / 52 %.
- **Parámetros** (62-74 %) mejora a solo FLOPs, pero no ve el tráfico de activaciones ni la
  resolución.
- **π es una elección, y pesa.** El π de cada GPU está medido sobre otra carga (no es de la hoja).
  Con un π común (`scripts/predictor_baselines.py --common-pi`), de modo que solo cuente el cociente
  de TFLOPS fp32 de la hoja, el modelo fuera no cambia para los tres términos ni las regresiones, pero con la GPU
  fuera:

  | GPU fuera, π común | 3060 Ti | T4 | V100 | Global |
  |---|---|---|---|---|
  | `three_term` (π = 1) | 19 % / 39 % | 31 % / 56 % | 15 % / 25 % | **22 % / 40 %** |
  | `free_ols_spec` (π = 1) | 18 % / 39 % | 33 % / 59 % | 20 % / 32 % | 24 % / 43 % |
  | `roofline_fit` (π = 3,5) | 30 % / 44 % | 61 % / 121 % | 45 % / 86 % | 47 % / 113 % |
  | `roofline_fit` (π = 1) | 87 % / 317 % | 104 % / 329 % | 70 % / 133 % | 87 % / 289 % |

  Los tres términos mejoran (27 → 22 %): con π = 1 la traslación es solo por TFLOPS fp32 y no
  arrastra un π mal medido. Pero es un caso en el que un baseline gana: **en la 3060 Ti,
  `free_ols_spec` (18 %) queda por debajo de los tres términos (19 %)**, y en general los dos están
  a 2 puntos globales. El roofline depende mucho de π (87 % con π = 1, 47 % con 3,5).
- **Límites.** Son 36 medidas con un único lote (16) y una única resolución (512 px): `d` no se
  identifica por separado de la constante. Con solo dos GPU de calibración el traslado a la
  tercera es una estimación ruidosa (T4: 43 %, con un factor común de ×1,42 en este protocolo; el ×1,5 de la sección anterior era
  trasladando solo desde la 3060 Ti). Los
  parámetros salen de timm con 1000 clases.

### Una arquitectura nueva: XCiT (15/12/2026)

XCiT-S/16, la red de HistoEncoder, no intervino en ningún ajuste y calcula la atención entre canales
en lugar de entre parches: es una prueba fuera de muestra con una familia distinta. Medida en la
3060 Ti con la GPU libre, 512 px y AMP, junto a dos redes ya conocidas como control
([`throughput_xcit_3060ti.csv`](research/datos/throughput_xcit_3060ti.csv)):

| Modelo | Lote | img/s medidas | Predichas | Error | Memoria medida | Predicha |
|---|---|---|---|---|---|---|
| XCiT-S/16 | 8 | 50,3 | 68,1 | +35 % | 3,17 GB | 2,92 GB |
| XCiT-S/16 | 16 | 57,6 | 73,6 | **+28 %** | 5,96 GB | 5,37 GB |
| Swin-T (control) | 16 | 57,1 | 73,0 | +28 % | 6,74 GB | 6,55 GB |
| ViT-S (control) | 16 | 92,4 | 87,3 | −6 % | 3,25 GB | 2,97 GB |

- **El predictor es optimista con XCiT**, en la misma medida que con Swin-T. Los FLOPs y el tráfico de
  memoria de las dos son casi iguales (25 GFLOPs y 0,59 GB por imagen) y su velocidad medida también.
- **No es la máquina:** los controles repiten las medidas del 23/11 (92,8 y 57,1 img/s).
- **La memoria se queda un 10 % corta** con lote 16 (con los bytes guardados bajo autocast, del 19/12,
  un 5,0 % en los entrenamientos reales a 512 px y un 2,7 % a 1024 px: §3.1,
  [«Bajo autocast»](#bajo-autocast-19122026)).
- **En los entrenamientos reales** de PANDA, cinco de los seis runs dan entre 158 y 165 s por época
  (mediana, sin la primera). El sexto, con 205 s, coincidió con otras tareas en el mismo PC y no se usa.

La lectura es la ya conocida para Swin: muchas operaciones pequeñas que no aparecen ni en los FLOPs ni
en los bytes. Con XCiT son dos familias, así que el límite es del modelo y no de una red concreta.

## 9. El modelo de tres términos bloque a bloque (12/12/2026)

**Pregunta.** El modelo de §8 predice el tiempo de un paso entero. ¿Acierta también en cada
bloque, y dónde falla cuando falla? Es la idea 4.3 de la
[comparativa con tvis y Deepkit](research/comparativa_tvis_deepkit.md).

**Medida.** La radiografía (`--xray`, [diseño](diseno_radiografia.md)) mide con eventos CUDA el
forward y el backward de cada bloque en un paso real por época, y aparte el coste de sus propias
estadísticas (`overhead_ms`). Se usaron runs de 3 épocas en DermaMNIST a 224 px con AMP en la RTX
3060 Ti (12/12/2026; ViT-B, tres runs del 08/12, el último de 2 épocas). Se toma la mediana de los
pasos de las épocas 2 y 3: la 1 lleva el calentamiento de la GPU. Cada bloque se predice con su parte de los GFLOPs y de los GB
guardados, `a·F_bloque + b·A_bloque`, con los `a`, `b` y `d` de `THROUGHPUT_FITS` sin tocar. F y A
por bloque salen de `src.model_profile.block_costs`: cada operación cuenta para el bloque que la
ejecuta y cada tensor guardado para el backward, para el bloque que lo guarda. Bloques y resto
suman los totales de `profile_model` y `saved_activation_gb` (lo comprueba un test).

**Qué es dentro y qué fuera de muestra.** El ajuste de la 3060 Ti (§8) usa 45 pasos enteros de
benchmark, entre ellos 224 px con lotes de 8 a 64 para ViT-S, Swin-T, ConvNeXt-T y ResNet-50, y
224 px con lote 16 para ViT-B y DeiT-III. Por eso, para el **paso entero**, cinco de las nueve
configuraciones son puntos del propio ajuste (columna "En el ajuste": sí), tres son arquitecturas
del ajuste con otro lote y solo ViT-Ti queda fuera del todo. El **reparto por bloques** sí es una
predicción nueva: el ajuste nunca vio tiempos por bloque. No es, en cambio, una validación
independiente de `a` y `b`, que salen en parte de estos mismos modelos.

**Referencia limpia.** Para saber si la medida perturba el paso, se compara con el paso del
benchmark (`paravit benchmark --trace-modes off`: datos sintéticos, sin monitor ni *hooks*) del
mismo modelo, lote y GPU, en [`research/datos/paso_limpio_3060ti.csv`](research/datos/paso_limpio_3060ti.csv).
El paso de la radiografía va del inicio del forward a `optimizer.step()`; el del benchmark incluye
además la copia a la GPU, `zero_grad` y `scaler.update`.

```bash
uv run python scripts/block_time_study.py logs/local/medmnist_derma/single --markdown --write
```

Datos por bloque en [`research/datos/tiempo_bloques_3060ti.csv`](research/datos/tiempo_bloques_3060ti.csv)
y por run en [`research/datos/tiempo_bloques_resumen_3060ti.csv`](research/datos/tiempo_bloques_resumen_3060ti.csv).

**Bloques.**

| Modelo | Lote | En el ajuste | Bloques: medido (ms/img) | Predicho | Error de la suma | Error por bloque | Error de forma | Fuera de las hojas |
|---|---|---|---|---|---|---|---|---|
| ViT-Ti/16 | 128 | no | 0,679 | 0,613 | −10 % | −12 a −8 % | 1 % | 31 % |
| ViT-S/16 | 32 | sí | 1,731 | 1,654 | −4 % | −6 a −3 % | 1 % | 30 % |
| ViT-S/16 | 64 | sí | 1,633 | 1,654 | +1 % | −10 a +6 % | 4 % | 26 % |
| ViT-S/16 | 128 | otro lote | 1,546 | 1,654 | +7 % | +5 a +9 % | 1 % | 23 % |
| DeiT-III-S | 64 | otro lote | 1,776 | 1,745 | −2 % | −17 a +1 % | 2 % | 27 % |
| ViT-B/16 (3 runs) | 32 | otro lote | 4,745-4,870 | 5,019 | +3 a +6 % | +1 a +7 % | 0-1 % | 14 % |
| ConvNeXt-T | 32 | sí | 2,283 | 2,158 | −6 % | −27 a +1 % | 6 % | 20 % |
| ResNet-50 | 64 | sí | 2,039 | 1,781 | −13 % | −26 a +6 % | 6 % | 17 % |
| Swin-T | 32 | sí | 3,046 | 2,139 | **−30 %** | −36 a −22 % | 6 % | 42 % |

"Error por bloque" es el rango de `predicho/medido − 1` entre los bloques del modelo. "Error de
forma", la desviación media del cociente medido/predicho de cada bloque respecto a su mediana: mide
si el reparto entre bloques es correcto aunque falle la escala. "Fuera de las hojas" es la mediana,
por bloque, de la parte de su forward que no corre dentro de ningún módulo hoja (productos de
atención, dentro de SDPA en ViT y explícitos en Swin, que timm crea sin atención fusionada;
*reshapes*, partición en ventanas, sumas residuales, máscaras).

**Paso entero.**

| Modelo | Lote | En el ajuste | Paso limpio (benchmark, ms) | Radiografía sin su medida | Diferencia | Predicho `B·(a·F + b·A) + d` | Error del predicho |
|---|---|---|---|---|---|---|---|
| ViT-Ti/16 | 128 | no | 101,2 | 99,7 | −1 % | 98,3 | −3 % |
| ViT-S/16 | 32 | sí | 65,6 | 65,7 | +0 % | 71,4 | +9 % |
| ViT-S/16 | 64 | sí | 124,2 | 117,1 | −6 % | 125,1 | +1 % |
| ViT-S/16 | 128 | otro lote | 214,1 | 214,5 | +0 % | 232,5 | +9 % |
| DeiT-III-S | 64 | otro lote | 126,1 | 126,1 | −0 % | 130,9 | +4 % |
| ViT-B/16 | 32 | otro lote | 177,2 | 184,0 | +4 % | 179,6 | +1 % |
| ConvNeXt-T | 32 | sí | 94,3 | 90,4 | −4 % | 90,5 | −4 % |
| ResNet-50 | 64 | sí | 146,4 | 149,9 | +2 % | 140,2 | −4 % |
| Swin-T | 32 | sí | 110,8 | 115,8 | +4 % | 89,9 | **−19 %** |

(De los tres runs de ViT-B, solo el último, `08122026_220712`, guarda `overhead_ms`, y tiene un
único paso útil: su fila del paso entero sale de un solo paso.)

**Lectura.**

- **La medida no perturba el paso.** Restado su propio coste, el paso de la radiografía queda entre
  un 6 % por debajo y un 4 % por encima del paso limpio del benchmark, dentro de lo que explican
  las partes que uno incluye y el otro no. Los *hooks* no dejan la GPU esperando de forma
  apreciable, tampoco en Swin (+4 %), así que su déficit por bloque no es un artefacto de la medida.
- **ViT y DeiT:** la suma de los bloques sale entre un 10 % por debajo y un 7 % por encima de lo
  medido, y cada bloque entre −17 % y +9 %. En ViT-B los 12 bloques son idénticos y el error de
  forma es del 0-1 % en los tres runs, así que el ruido de la medida entre bloques es pequeño (el
  bloque más lento va como mucho un 5 % por encima del más rápido).
- **El paso entero** sale con un 6 % de error medio en valor absoluto en las nueve configuraciones
  (7 % en las cinco del ajuste, 4 % en las cuatro restantes). No es una validación fuera de muestra
  en sentido estricto: solo ViT-Ti es una arquitectura que el ajuste no vio.
- **Swin-T es el caso que falla, y la radiografía dice cómo.** Todos sus bloques van 1,3-1,6 veces
  más lentos de lo predicho, con un error de forma de solo el 6 %, aunque los bloques de la etapa 1
  guardan unas 8 veces más bytes que los de la 4. Lo que falta no escala con el tráfico de
  activaciones (el término `b`): es un coste por bloque que ni F ni A ven. El 42 % (mediana) del
  forward de cada bloque de Swin corre fuera de sus módulos hoja, frente al 14-31 % de ViT, el 20 %
  de ConvNeXt y el 17 % de ResNet; en el bloque 0 las dos LayerNorm suman 1,1 de 5,7 ms. Swin hace
  muchas operaciones pequeñas por bloque (partición y desplazamiento de ventanas, sesgo de posición
  relativa, máscara). **Hipótesis, sin medir aún:** son operaciones que mueven memoria sin guardar
  nada para el backward, o tan pequeñas que la GPU espera a que la CPU lance el siguiente núcleo;
  en ambos casos ni F ni A las cuentan. Algunas de las operaciones de fuera de las hojas sí tienen
  FLOPs (los productos de atención) y F los incluye.
- **ResNet-50 y ConvNeXt-T: los mapas pequeños rinden menos.** En ResNet el cociente medido/predicho
  crece con la profundidad, de 0,94-1,09 en `layer1` a 1,28-1,34 en `layer4`, con mapas de 7×7. En
  ConvNeXt las etapas 1-3 aciertan dentro del 5 % y la 4, también de 7×7, va 1,34-1,37 veces más
  lenta. Con mapas pequeños la GPU se aprovecha peor de lo que supone un ritmo constante por FLOP.
  En ResNet, el primer bloque de cada etapa incluye la convolución de reducción (`downsample`); en
  las etapas 2 y 3 va algo peor que los siguientes (1,25 y 1,21 frente a 1,11-1,18), en la 4 no.
- **Coste fijo dentro de los bloques (interpretación).** En ViT-S el tiempo de los bloques por
  imagen baja con el lote: 1,731, 1,633 y 1,546 ms con 32, 64 y 128 imágenes. Un ajuste por mínimos
  cuadrados a `c + k/lote` da `k ≈ 7,7 ms` por paso para los 12 bloques (residuos ≤ 0,02 ms).
  Sugiere que parte del coste fijo por paso `d` (17,8 ms en esta GPU) está dentro de los bloques
  y no solo fuera (optimizador, pérdida), algo que §8 no podía separar. Son tres puntos de un solo
  modelo.

**Qué no cambia.** No se toca ninguna constante del predictor. Un término nuevo, por ejemplo un
coste por bloque o por operación sin FLOPs para Swin, necesita medidas que lo validen fuera de
muestra (otras resoluciones, la T4 y la V100) antes de entrar.

**Límites.**

- Una sola GPU y dos pasos por run (épocas 2 y 3; uno en el último run de ViT-B). La coherencia entre bloques idénticos y entre
  los tres runs de ViT-B indica poco ruido, pero no sustituye a más pasos.
- Los tiempos son del primer micro-lote (aquí no hay acumulación).
- En Swin, la reducción entre etapas (*patch merging*) cae fuera de los bloques, en el resto del
  modelo; en ResNet la reducción está dentro del primer bloque de cada etapa.
- La radiografía añade un *hook* de Python por módulo hoja. El paso entero no se alarga, pero en
  modelos con muchas hojas por bloque, como Swin, el tiempo de un bloque concreto podría incluir
  algo de espera de la GPU que en el paso limpio se solapa con otro trabajo. Repetirlo con un
  perfilador de núcleos (`torch.profiler`) lo separaría.

### En la V100 (18/12/2026)

Los mismos nueve runs en la V100-PCIE-32GB de VERODE (DermaMNIST a 224 px, AMP, 3 épocas,
`--xray`, sin pesos preentrenados: no cambian el tiempo), con su paso limpio de referencia
([`paso_limpio_v100.csv`](research/datos/paso_limpio_v100.csv)) y el ajuste de la V100 del 18/12.
Datos en [`tiempo_bloques_v100.csv`](research/datos/tiempo_bloques_v100.csv) y
[`tiempo_bloques_resumen_v100.csv`](research/datos/tiempo_bloques_resumen_v100.csv); el lote está en
`cluster/experiments/v100_bloques.sh`.

| Modelo | Lote | Paso limpio (ms) | Radiografía sin su medida | Bloques: error de la suma | Error de forma | Predicho | Error del predicho |
|---|---|---|---|---|---|---|---|
| ViT-Ti/16 | 128 | 86,0 | +5 % | −30 % | 5 % | 84,5 | −2 % |
| ViT-S/16 | 32 | 48,7 | **+51 %** | −39 % | 13 % | 65,7 | +35 % |
| ViT-S/16 | 64 | 78,6 | +6 % | −7 % | 2 % | 99,7 | +27 % |
| ViT-S/16 | 128 | 143,7 | −3 % | +6 % | 1 % | 167,6 | +17 % |
| DeiT-III-S | 64 | 85,1 | +11 % | −11 % | 2 % | 103,8 | +22 % |
| ViT-B/16 | 32 | 98,7 | +9 % | +10 % | 1 % | 130,5 | +32 % |
| ConvNeXt-T | 32 | 65,5 | **+39 %** | −32 % | 22 % | 79,5 | +21 % |
| ResNet-50 | 64 | 99,4 | +14 % | −22 % | 13 % | 111,5 | +12 % |
| Swin-T | 32 | 81,5 | **+37 %** | −50 % | 23 % | 79,0 | −3 % |

(Signos como en la tabla de la 3060 Ti: en los bloques, negativo = más lentos de lo predicho; en el
paso, positivo = el predicho es más lento que el limpio.)

**Lectura.**

- **En la V100 la medida sí perturba el paso cuando hay poco trabajo por núcleo.** En la 3060 Ti la
  radiografía, restado su coste, quedaba a ±6 % del paso limpio. Aquí lo alarga un 37-51 % en ViT-S
  con lote 32, ConvNeXt-T y Swin-T, y un 11-14 % en DeiT-III-S y ResNet-50. Con la GPU bien cargada
  (ViT-B, ViT-S con lote 64 y 128, ViT-Ti con 128) queda entre −3 % y +9 %. La explicación coherente
  con todo lo medido: la CPU de ese nodo no lanza los núcleos a tiempo cuando son cortos, y cada
  *hook* de la radiografía le añade trabajo. En esos runs el tiempo por bloque es tiempo de CPU: los
  bloques idénticos de ViT-S con lote 32 van de 0,12 a 0,18 ms por imagen a lo largo de la red (error
  de forma 13 %), mientras que con lote 128 son iguales (1 %). Solo las configuraciones con la GPU
  cargada sirven para juzgar los bloques.
- **Con la GPU cargada, los bloques se predicen bien.** En ViT-B y ViT-S con lote 64 y 128 la suma
  de los bloques queda entre −7 % y +10 % de lo predicho, con un error de forma del 1-2 %, como en la
  3060 Ti. ViT-Ti con lote 128 es la excepción: el paso apenas cambia con la medida (+5 %), pero sus
  bloques van un 30 % más lentos de lo predicho; con 0,1 GFLOPs por bloque puede seguir limitado
  por la CPU.
- **El error del paso entero está fuera de los bloques: el coste fijo `d` se solapa con la GPU.** El
  predictor suma `d` = 32 ms por paso. En las configuraciones cargadas, el paso limpio menos los
  bloques medidos deja solo 7-17 ms para todo lo demás (*patch embedding*, cabeza, pérdida,
  optimizador y copia del lote): ViT-B, 98,7 − 89,0 = 9,7 ms; ViT-S con lote 64, 6,6 ms; con 128,
  17,4 ms. El predictor reserva 32-34 ms para eso. De ahí sale el pesimismo de los ViT a 224 px en la
  V100 que §8 no explicaba (ViT-B, +32 % en tiempo). Con lotes de 8 y 16 pasa lo contrario: el paso
  no baja de 42-49 ms sea cual sea la red. Las dos cosas encajan con un paso que es el máximo de
  dos tiempos, el de la GPU y el que tarda la CPU en lanzar el paso, y no su suma.
- **Por qué `max(GPU, d)` no ganó en §8 (interpretación).** Ese contraste usaba un `d` único para
  todas las redes. El suelo de CPU depende de cuántos núcleos lanza cada paso, que no es el mismo
  en Swin-T (muchas operaciones pequeñas) que en ViT-B. Un `d` por red, sacado del número de
  operaciones del perfil, es el candidato natural.

**Qué no cambia.** Ninguna constante del predictor. **Siguiente paso propuesto:** contar los
núcleos que lanza cada red por paso y probar un `d` por red proporcional a esa cuenta. Hecho en
parte en §8, "Coste fijo por kernel": la forma que se probó es la suma `B·(a·F + b·A) + k·kernels`,
no `max(B·(a·F + b·A), d_red)`. La forma con `max` y un `d` por red sigue sin probarse.

## 10. Entrenamiento conjunto de un modelo anidado (15-18/12/2026)

**Estado: calibrado en la RTX 3060 Ti (15/12/2026), validado fuera de muestra en la V100
(18/12/2026) y comprobado con entrenamientos reales en las dos (19/12/2026).** La media de tiempos
`Σ p_i · t_i` se cumple en las dos GPU, y con el término de los pesos que el ancho no usa
(`INACTIVE_PARAM_BYTES`, abajo) el paso conjunto se predice a menos del 1 % partiendo de las redes
pequeñas independientes, también en un entrenamiento real.

Cada submodelo de un ViT con el FFN anidado ([MatViT](modelos/README.md#matvit-ffn-anidado-modelo-elástico)) es otro `ModelSpec`: el perfilador
lo mide (`params`, `GFLOPs`, GB guardados) y el predictor ya da su tiempo (tres términos con AMP),
su memoria y su energía como los de cualquier ViT. El coste del entrenamiento *conjunto* lo da
`predict_joint_training(specs, probs, gpu, **predict_kwargs)`, así:

- **Tiempo por época: `Σ p_i · t_i`.** Cada paso entrena un solo ancho, así que una época de N pasos
  gasta `N·p_i` pasos en el ancho `i`. Se promedian los **tiempos** `t_i` (la época que daría
  `predict` con el ancho `i` solo), no los img/s: la media de throughputs sobrestimaría la
  velocidad. La energía sigue igual (la potencia del predictor no depende del modelo).
- **Memoria: la del modelo completo.** Pesos, gradientes y estado del optimizador son los de la red
  entera en todos los pasos (las neuronas sin usar reciben gradiente cero, no desaparecen) y el paso
  ancho tiene más activaciones: `estimate_vram_gb(spec_completo, lote)`. El pico no baja por
  entrenar anchos pequeños.
- **Pesos inactivos: `x_i`.** El ancho `i` corre dentro de la red completa y paga, en cada paso,
  los parámetros que no usa: `x_i = (P_completo − P_i) · INACTIVE_PARAM_BYTES / ancho de banda`,
  por el número de pasos de la época. Se suma al **cómputo**, dentro de `max(cómputo, E/S)`: con un
  disco lento queda escondido, como el resto del paso. Es la única constante propia; lo demás sale de
  `predict` (`THROUGHPUT_FITS`, `K_SAVED_*`). El tiempo queda `Σ p_i · T_i`, con
  `T_i = φ · (max(t_c,i + x_i, t_io) + t_sync)`.
- **Sincronización: la de la red completa.** El recorte del FFN usa una parte de los pesos, pero el
  gradiente tiene el tamaño del tensor entero (ceros incluidos) y DDP lo reduce todo: cada ancho se
  predice con los parámetros del modelo completo, que solo leen la sincronización y la memoria.
- **Solo donde se ha medido.** El término se aplica con `single` y `ddp` (cada GPU hace el mismo paso
  del optimizador sobre la red entera), con AMP y sin ZeRO-1. Con `pipeline` o `model_parallel` (los
  pesos se reparten), en fp32 (sin la pasada del `GradScaler`) o con ZeRO-1 (el estado de Adam se
  reparte) no se ha medido: `x_i` = 0, `inactive_modelled = False` y una nota lo dice.

Lo que podía fallar, escrito antes de medir: que el recorte del FFN (`F.linear` sobre un prefijo
no contiguo de `fc2`) cueste más que la red pequeña real; que la forma `a·F + b·A` no valga con un
FFN estrecho; que la potencia media baje con los anchos pequeños (el predictor la supone constante);
y que el sorteo (un ancho por paso, no la media de varios) no mida igual con pocos pasos.

**Cómo se mide.** `scripts/elastic_cost_study.py` mide, para tiny/small/base × cuatro anchos, el
paso de entrenamiento (ms e img/s), el pico de VRAM y la potencia media (NVML) de las redes
independientes, del elástico con el ancho fijado y del elástico con un reparto exacto de anchos
(un cuarto de los pasos de cada bloque, barajados), y escribe un CSV fila a fila con lo predicho al
lado y el error en %. El calentamiento y la medida duran un mínimo de segundos, y la lista de casos
se repite en orden alterno para no confundir la deriva térmica con el coste del recorte (columnas
`rep` y `order`); un CSV existente se amplía, no se pisa. En el elástico con un ancho fijo la VRAM
predicha lleva los pesos del modelo completo y las activaciones de ese ancho:

    python scripts/elastic_cost_study.py --models tiny small --batches 32 --precision amp

### Resultado en la 3060 Ti (15/12/2026)

54 medidas, sin ningún fallo de memoria, 224 px y AMP
([`costes_elasticos_3060ti.csv`](research/datos/costes_elasticos_3060ti.csv)). Milisegundos por paso,
media de las dos pasadas:

| Modelo y lote | Medida | dff/8 | dff/4 | dff/2 | dff | Media de los cuatro | Conjunto, medido |
|---|---|---|---|---|---|---|---|
| ViT-B, lote 16 | Redes independientes | 55,1 | 62,0 | 76,4 | 102,5 | 74,0 | |
| | Elástico, ancho fijo | 66,9 | 72,4 | 83,3 | 102,5 | **81,3** | **81,3** |
| ViT-S, lote 32 | Redes independientes | 38,4 | 40,8 | 46,6 | 58,0 | 46,0 | |
| | Elástico, ancho fijo | 41,3 | 43,4 | 48,5 | 58,0 | **47,8** | **47,8** |

- **`Σ p_i · t_i` se cumple** si cada `t_i` es el del elástico con ese ancho: la media y el paso
  conjunto difieren un 0,03 % en ViT-S y ViT-B. Alternar anchos no añade coste.
- **Con los `t_i` de las redes independientes (lo que usaba `predict_joint_training` antes del
  término de la V100) se queda corto** un 4 % en ViT-S y un 9 % en ViT-B, antes de sumar el error del propio predictor.
- **La diferencia crece en línea recta con los pesos que el ancho no usa:** 0,24 ms por millón de
  parámetros, tanto en ViT-S (0,23) como en ViT-B (0,24), con un residuo máximo de 0,23 ms; a ancho
  completo es cero. Encaja con que el optimizador recorre la red entera en cada paso (*interpretación*:
  no se ha medido el optimizador por separado). No es el recorte del FFN, que no depende de eso.
- **La memoria es la del modelo completo**, como decía la hipótesis: el conjunto llega al mismo pico
  que el ancho completo (2,33 y 2,34 GB en ViT-B; 1,45 y 1,45 en ViT-S).
- **La potencia apenas cambia con el ancho** en ViT-S (199 W) y ViT-B (191-195 W).
- **ViT-Ti no sirve para decidir:** sus pasadas difieren hasta un 12 % y las diferencias buscadas son
  menores. Está en el CSV.
- **Ahorro real:** con los cuatro anchos por igual, el paso conjunto cuesta el 79 % del paso completo
  en ViT-B y el 82 % en ViT-S.

El predictor, aparte de lo conjunto, acierta las redes independientes de ViT-B (a menos de un 4 %
en tiempo), pero es pesimista en las pequeñas a 224 px: +18 a +23 % en ViT-S y +35 a +46 % en ViT-Ti,
donde el coste fijo por paso calibrado (18 ms) es casi todo el paso medido (21-26 ms).

### Validación en la V100 (18/12/2026)

El mismo estudio en la V100-PCIE-32GB de VERODE con lotes 32 y 64, 108 medidas sin fallos
([`costes_elasticos_v100.csv`](research/datos/costes_elasticos_v100.csv)). ViT-Ti con los dos lotes y
ViT-S con lote 32 no sirven: todas sus variantes tardan unos 42 ms por paso, el suelo de coste fijo
de ese nodo, y no se distinguen. Quedan ViT-B con lotes 32 y 64 y ViT-S con lote 64.

- **`Σ p_i · t_i` se cumple otra vez:** el paso conjunto difiere de la media de los anchos un 0,0-0,2 %.
- **El coste de los pesos inactivos tiene la misma forma:** lineal en los parámetros sin usar, por
  el origen, 0,140 ms por millón, y **no depende del lote** (ViT-B: 6,65 y 6,63 ms con lotes 32 y 64
  en el ancho dff/8). Es un coste por paso, como el del optimizador.
- **Pasado a bytes, coincide entre las dos GPU:** 0,242 ms/M × 448 GB/s = 108 bytes por parámetro
  en la 3060 Ti y 0,140 ms/M × 900 GB/s = 126 bytes en la V100. Es del orden de lo que mueven el
  `GradScaler` y AdamW por parámetro en fp32 (*interpretación*: no se ha medido el optimizador
  aparte).

**Término añadido al predictor** (`INACTIVE_PARAM_BYTES` = 108, `inactive_weights_step_s`), con la
constante de la 3060 Ti y la V100 como validación: predice 0,120 ms/M frente a 0,140 medidos, un 14 %
corto en el término y menos del 1 % del paso. Paso conjunto, partiendo de los tiempos **medidos** de
las redes independientes para separar este término del error del propio predictor:

| GPU, modelo y lote | Conjunto medido | Media de las independientes | Con el término |
|---|---|---|---|
| RTX 3060 Ti, ViT-S, 32 (calibración) | 47,8 ms | 46,0 (−3,8 %) | 47,8 (+0,1 %) |
| RTX 3060 Ti, ViT-B, 16 (calibración) | 81,3 ms | 74,0 (−9,0 %) | 81,2 (−0,1 %) |
| V100, ViT-S, 64 | 59,4 ms | 58,4 (−1,6 %) | 59,3 (−0,1 %) |
| V100, ViT-B, 32 | 79,4 ms | 75,1 (−5,3 %) | 78,8 (−0,8 %) |
| V100, ViT-B, 64 | 138,0 ms | 133,5 (−3,2 %) | 137,2 (−0,6 %) |

Las columnas `pred_*` y `err_*` del CSV de la V100 se escribieron antes de este término: en las filas
`elastic_fixed` dan la predicción de la red independiente. La tabla de arriba no las usa.

**Dos medidas distintas del paso.** El estudio deja el lote fijo en la GPU; el benchmark de
calibración (`paravit benchmark`) copia cada lote desde la CPU, como el entrenamiento real. En la
V100, con un nodo de CPU lenta, eso pesa en las redes pequeñas: ViT-S a 224 px da un 14-17 % más
de img/s en el estudio que en el benchmark y ViT-B solo un 4 %. Por eso el error del predictor en
cada red suelta se mide contra el benchmark (§8), no contra este estudio; las diferencias entre
anchos, que comparan dos variantes con el mismo protocolo, no se ven afectadas.

### Con datos: primer entrenamiento conjunto real (19/12/2026)

**Estado: `Σ p_i · t_i` se cumple en entrenamientos reales en las dos GPU.** Con el paso de las
redes independientes medido en su propio entrenamiento, la época conjunta se predice a menos del 1 %.
Estos runs son compatibles con el término de los pesos inactivos, pero no lo distinguen de cero.

**Qué se entrenó.** PathMNIST (89 996 imágenes de entrenamiento, 28 px escaladas a 224), AMP,
lote 128, 5 épocas, pesos preentrenados de `vit_small_patch16_224` y semillas 42, 43 y 44. Con cada
semilla hay cinco runs: el conjunto `matvit_small_patch16_224` y la red independiente de cada ancho
(`.ffn12`, `.ffn25`, `.ffn50` y `vit_small_patch16_224`), todos con las mismas épocas. Son 15 runs en
la RTX 3060 Ti y otros 15 en la V100
([`v100_matvit.sh`](../cluster/experiments/v100_matvit.sh)), y el test de cada uno; el conjunto se
evalúa en sus cuatro anchos con `eval.py --ffn-width all`. Lo analiza
[`scripts/matvit_joint_study.py`](../scripts/matvit_joint_study.py), que lee los `events_*.jsonl`
(tiempo de entrenamiento de cada época, img/s, pico de memoria, espera de datos y potencia de las
muestras `system`), sin la primera época; la memoria se pasa de MiB a GB decimales, la unidad del
predictor. Datos:
[`matvit_conjunto_3060ti.csv`](research/datos/matvit_conjunto_3060ti.csv) y
[`matvit_conjunto_v100.csv`](research/datos/matvit_conjunto_v100.csv). El dataset se lee de
memoria y la espera de datos no llega al 1 % del paso en ningún run: todo el paso es cómputo, así que
esto no pone a prueba la E/S.

**La época conjunta, a partir de lo medido.** El sorteo de anchos es determinista
(`width_at(paso, 0)`: la semilla del modelo es 0 en todos los runs, no la de entrenamiento, así que
las tres semillas comparten el orden de anchos), y se sabe cuántos pasos `n_i` tuvo cada ancho en
cada época: entre 153 y 199 de 704, no 176 exactos. La predicción es
`Σ n_i · (s_i + x_i)`, con `s_i` el paso medido de la red independiente de ese ancho (en su propio
entrenamiento, con la carga de datos, el recorte del gradiente y las métricas) y `x_i` el término
de los pesos inactivos.

| GPU | Época conjunta medida | Con `Σ n_i · (s_i + x_i)` | Error por semilla | Sin `x_i` |
|---|---|---|---|---|
| RTX 3060 Ti | 127,1 s | 127,7 s | +0,7, −0,1 y +0,9 % | −0,4, −1,1 y −0,1 % |
| V100 | 85,8 s | 85,9 s | +0,2, −0,3 y +0,5 % | −0,5, −1,1 y −0,3 % |

`x_i` suma 1,3 s por época en la 3060 Ti y 0,7 s en la V100 (un 1 %), del orden de lo que varía la
época conjunta entre semillas (126,4-127,7 s): con él la media queda algo más cerca de cero, pero
el término se apoya en el estudio con lotes sintéticos, no en estos runs.

**Desde cero.** `predict_joint_training` con el reparto real y sin nada medido de estos runs se
equivoca un −6,1 % en la 3060 Ti y un +5,0 % en la V100. El error viene de cada ancho por separado,
no de lo conjunto: la red independiente sale entre −18 y +4 % en la 3060 Ti y entre −8 y +22 % en
la V100, y en las dos GPU el error sube con el ancho. Lo medido crece menos con el FFN que lo
predicho: de dff/8 al ancho completo, ×1,46 en la 3060 Ti y ×1,25 en la V100, frente a ×1,82 y ×1,64.
Esos FLOPs de más son casi todos GEMM, la clase de operación más eficiente frente a su *roofline*
(§8, "Tiempo por clase de operación"), y el coeficiente `a` es la media de muchas arquitecturas con
convoluciones (*interpretación*: no se ha medido el tiempo por clase en estos runs). Para que el
predictor no ponga el suelo de E/S de BigEarthNet, leído de disco, el estudio le pasa un `r_io` muy
alto: MedMNIST se lee de memoria.

**Memoria.** El pico del conjunto es el del modelo completo, como se suponía: 4,80 GB en la 3060 Ti y
4,87 en la V100, los mismos que `vit_small_patch16_224`. El predictor da 4,35 GB, un 9,5 y un
10,7 % corto. En las redes pequeñas se queda más corto aún: 2,41 GB frente a 2,94 y 2,99 en `.ffn12`
(−18 y −19 %). Corregido el mismo día contando los bytes guardados bajo autocast (§3.1,
[«Bajo autocast»](#bajo-autocast-19122026)): 4,71 GB para el conjunto y 2,85 para `.ffn12`, entre
−4,6 y −1,9 % en todos los anchos y las dos GPU (aún algo cortos).

**Coste frente a las redes independientes**, por época de entrenamiento y media de las tres
semillas:

| GPU | Conjunto | Ancho completo solo | Las cuatro redes independientes |
|---|---|---|---|
| RTX 3060 Ti, tiempo | 127,1 s | 158,4 s (el conjunto es el 80 %) | 508,0 s (el 25 %) |
| RTX 3060 Ti, energía | 6,68 Wh | 8,45 Wh (79 %) | 26,70 Wh (25 %) |
| V100, tiempo | 85,8 s | 97,3 s (88 %) | 341,9 s (25 %) |
| V100, energía | 4,62 Wh | 5,58 Wh (83 %) | 18,27 Wh (25 %) |

La potencia media apenas cambia con el ancho en la 3060 Ti (184-192 W), como supone el predictor;
en la V100 sí: de 178-185 W en `.ffn12` a 204-210 W en el ancho completo (el conjunto, 190-197 W).

**Calidad.** Por ancho, el conjunto empata con la red independiente salvo en dff/8, donde pierde
1,7-2,0 puntos de accuracy en test. El detalle está en el
[estudio](research/modelos_elasticos.md#resultado-del-experimento-mínimo-19122026) y en
[modelos/README.md](modelos/README.md#matvit-ffn-anidado-modelo-elástico).

**Siguiente.** Medir la T4, que no tiene ningún run conjunto; ver si el error de `a` con el ancho del
FFN se corrige con el tiempo por clase de operación antes de tocar `THROUGHPUT_FITS`. La memoria
de los ViT con FFN estrecho, que se quedaba un 18-19 % corta, baja a −3/−5 % (§3.1).

## 11. Rango probable del tiempo (24/12/2026)

La predicción es una cifra; los runs ya entrenados dicen cuánto fiarse de ella. `src/prediction_range.py` la
acompaña de un margen: el cociente *tiempo medido / predicho* que recoge el 80 % central de las configuraciones
conocidas (cuantiles de la predicción conforme). Los datos son 262 runs reales
([`error_predictor_runs.csv`](research/datos/error_predictor_runs.csv)); los rangos salen de los 209 que se parecen a lo
que se quiere predecir, y las repeticiones de una misma configuración cuentan una vez, con su mediana.

| Precisión | Configuraciones | Rango | Dentro | Con otra red | Sin los runs de su GPU | Con otro dataset |
|---|---|---|---|---|---|---|
| Mixta (tres términos) | 70 | de ×0,92 a ×1,39 | 58 de 70 | 77 % | 86 % | 64 % |
| fp32 (tres términos, sin ConvNeXt) | 28 | de ×0,84 a ×1,19 | 26 de 28 | 71 % | 71 % | 79 % |

Las tres últimas columnas son la comprobación: cuántas configuraciones caen dentro cuando el rango se calcula sin
ninguna de esa red, esa GPU o ese dataset (los de MedMNIST cuentan como uno). El objetivo es el 80 %. La de la GPU
**no** dice qué pasa con una GPU nueva: el predictor sigue calibrado en las tres.

**Cuándo se enseña** (*Predictor*, *Lanzar* y `paravit estimate`): en AMP y en fp32, con configuraciones como
las medidas, y siempre diciendo cuánto acierta con un dataset nuevo (64 y 79 %). En el resto se dice que no hay
rango:

- **Otra GPU u otro reparto:** los runs son de una RTX 3060 Ti, una T4, una V100 y dos T4 con `ddp`. Las demás GPU usan
  la velocidad de la 3060 Ti trasladada con su ficha técnica, que en la T4 se pasaba 1,5 veces.
- **Limitado por el disco**, con menos de 3500 imágenes o de 8 por GPU y paso, con ZeRO-1 o con una velocidad medida por el usuario.
- **ConvNeXt en fp32**, más lento de lo predicho (§8), **la V100 en fp32**, sin runs que no limite el
  disco, y **bf16 y tf32**, sin medir.
- **Trabajo que el predictor no cuenta**, medido en estos mismos runs:

| Opción | Runs | Medido / predicho |
|---|---|---|
| Inspección profunda (`--trace deep` o `--inspect` con `grad-monitor`, `batch-table` o `anomalies`) | 8 | de ×1,45 a ×9,30 |
| `data.color_jitter` | 4 | de ×2,11 a ×2,15 |
| `training.grad_checkpointing` | 1 | ×1,74 |
| MatViT, que entrena un ancho distinto en cada paso (§10) | 6 | de ×0,73 a ×0,79 |

Tampoco hay runs con el *backbone* congelado (`model.freeze_backbone`) ni con compresión del gradiente
(`distributed.comm_hook`). *Lanzar* conoce todas esas opciones y calla el rango; *Predictor* y `paravit estimate` no las preguntan, y lo avisan.

En AMP el rango es asimétrico porque el predictor se queda corto más a menudo de lo que se pasa: en la configuración
mediana, un 8 %. En fp32 pasa lo contrario, por un 6 %.

Se repite con `scripts/prediction_range_study.py collect` y `report`; una prueba comprueba que las constantes
coinciden con los datos.
