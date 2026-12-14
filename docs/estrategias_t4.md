# Estrategias de varias GPU en 2×T4 (Kaggle, 12/12/2026)

Resultado del kernel [`kaggle/estrategias_t4/`](../kaggle/estrategias_t4/) (versión 1, 12/12/2026):
las siete formas de repartir el entrenamiento que tiene ParaViT-Lab, medidas en la misma máquina y con
el mismo dataset. Responde a dos preguntas: qué gana o pierde cada estrategia frente a DDP, y qué
puede predecir de eso el modelo analítico sin inventar nada.

Datos: [`research/datos/estrategias_t4_kaggle.csv`](research/datos/estrategias_t4_kaggle.csv) (una
fila por run, con la memoria pico, que solo estaba en los `events_*.jsonl`, que no se versionan) y
los logs, manifiestos y métricas por época en `logs/kaggle/medmnist_derma/{single,ddp,fsdp,pipeline}/`. Las
estrategias se describen en la [guía de uso](guia_de_uso.md) y el porqué de cada una en
[`research/estrategias_distribuidas.md`](research/estrategias_distribuidas.md).

## 1. Montaje

- **Máquina:** Kaggle, 2 × Tesla T4 (16 GB) por PCIe, torch 2.11 + CUDA 13, commit `05fb006`.
- **Red:** *all-reduce* de NCCL entre las dos T4, 4,06 GB/s de 64 a 512 MB (`allreduce.log` del
  kernel). Repite la medida del 23/11 ([`allreduce_t4_kaggle.csv`](research/datos/allreduce_t4_kaggle.csv),
  4,05 GB/s) con menos de un 0,3 % de diferencia.
- **Datos y entrenamiento:** MedMNIST DermaMNIST (7 007 imágenes de entrenamiento, 1 003 de
  validación, ampliadas a 224 px), AMP, mismo lote global en cada comparación, semilla 42, sin
  monitor ni radiografía.
- **Lote "timing"** (ViT-B, `vit_base_patch16_224.augreg2_in21k_ft_in1k`, 85,8 M parámetros): lote
  global 64, 3 épocas. El tiempo es la mediana del entrenamiento de las épocas 2 y 3 (la primera se
  descarta por el calentamiento).
- **Lote "memory"** (ViT-L, `vit_large_patch16_224.augreg_in21k_ft_in1k`, 303,3 M parámetros): lotes
  globales 32, 48 y 64, una época. Era una escalera para buscar el lote que no cabe con DDP; no
  hubo ninguna falta de memoria, así que sirve para comparar memoria y tiempo, no para el límite.
- **Memoria:** pico de `torch.cuda.max_memory_allocated` del entrenamiento, en MiB (en el pipeline,
  la mayor de las dos GPU).

## 2. ViT-B, lote global 64

| Estrategia | Entrenamiento por época | img/s | Aceleración sobre 1 GPU | Memoria pico por GPU | Frente a DDP | AUC val. |
|---|---:|---:|---:|---:|---:|---:|
| 1 GPU (`single`) | 63,3 s | 111 | 1,00× | 5 391 MiB | | 0,943 |
| DDP | 35,1 s | 200 | 1,80× | 3 624 MiB | | 0,942 |
| DDP + ZeRO-1 | 37,6 s | 186 | 1,68× | 3 297 MiB | −327 MiB (−9 %) | 0,942 |
| DDP + gradiente en fp16 | 35,2 s | 199 | 1,80× | 3 820 MiB | +196 MiB | 0,943 |
| DDP + PowerSGD (rango 2) | 37,8 s | 185 | 1,67× | 4 094 MiB | +470 MiB | 0,939 |
| FSDP2, ZeRO-2 | 37,0 s | 190 | 1,71× | 3 159 MiB | −465 MiB (−13 %) | 0,942 |
| FSDP2, ZeRO-3 | 38,3 s | 183 | 1,65× | 2 882 MiB | −742 MiB (−20 %) | 0,942 |
| Pipeline GPipe, 4 micro-lotes | 38,8 s | 180 | 1,63× | 2 715 MiB | | 0,943 |

Lectura:

- **DDP sigue siendo lo más rápido** cuando el modelo cabe: 1,80× con dos GPU (90 % de eficiencia).
  El resto cambia memoria por tiempo, entre un 5 % y un 10 % más lento.
- **Comprimir el gradiente no compensa aquí.** El fp16 deja el tiempo igual: la comunicación ya se
  solapa con el *backward*. PowerSGD es un 8 % más lento, reserva 2,2 GB más (6 096 frente a
  3 834 MiB reservados) y da la AUC más baja. Solo tendría sentido con una red mucho más lenta que
  estos 4 GB/s.
- **ZeRO-1, ZeRO-2 y ZeRO-3 ahorran lo que dicen** y en ese orden: −9 %, −13 % y −20 % de memoria a
  cambio de un 5-9 % de tiempo.
- **El pipeline da 1,63×**, lo que predecía la fórmula de la burbuja de GPipe para dos etapas y
  cuatro micro-lotes (`p·m/(m+p−1) = 8/5 = 1,60×`). Cada GPU guarda la mitad del modelo y de las
  activaciones, y es la estrategia que menos memoria usa (−50 % frente a una GPU).
- **La calidad no cambia:** la AUC de validación queda entre 0,939 y 0,943 en todas. Es una sola
  semilla, así que diferencias de ese tamaño no se interpretan.

## 3. ViT-L, lotes globales 32, 48 y 64

| Lote global | Estrategia | Entrenamiento (1 época) | img/s | Memoria pico por GPU | Frente a DDP |
|---:|---|---:|---:|---:|---:|
| 32 | DDP | 139,5 s | 50,2 | 7 980 MiB | |
| 32 | DDP + ZeRO-1 | 151,9 s (+9 %) | 46,1 | 6 824 MiB | −1 156 MiB |
| 32 | FSDP2, ZeRO-3 | 158,2 s (+13 %) | 44,3 | 5 190 MiB | −2 790 MiB |
| 48 | DDP | 122,0 s | 57,4 | 9 369 MiB | |
| 48 | DDP + ZeRO-1 | 130,7 s (+7 %) | 53,6 | 8 206 MiB | −1 163 MiB |
| 48 | FSDP2, ZeRO-3 | 123,3 s (+1 %) | 56,8 | 6 570 MiB | −2 798 MiB |
| 64 | DDP | 113,0 s | 62,0 | 10 728 MiB | |
| 64 | DDP + ZeRO-1 | 119,9 s (+6 %) | 58,5 | 9 577 MiB | −1 151 MiB |
| 64 | FSDP2, ZeRO-3 | 113,0 s (0 %) | 62,0 | 7 951 MiB | −2 776 MiB |

Lectura:

- **El ahorro de memoria no depende del lote:** ZeRO-1 ahorra unos 1 155 MiB y ZeRO-3 unos
  2 790 MiB con los tres lotes. Es memoria de parámetros y estados, no de activaciones.
- **FSDP se pone a la par de DDP con lotes grandes.** Con lote 32 es un 13 % más lento; con 48 y 64
  el *all-gather* de cada bloque se esconde detrás del cómputo y el coste desaparece. Con ViT-B
  (paso más corto) queda un 9 % por detrás. Encaja con lo que se esperaba en
  [`research/estrategias_distribuidas.md`](research/estrategias_distribuidas.md), §3.2.
- **ZeRO-1 cuesta un 6-9 % de tiempo en todos los casos.** Lo esperable es que venga de la
  difusión de los parámetros actualizados tras el paso del optimizador (*interpretación*: el kernel
  no mide la comunicación por separado).
- Al ahorrar 2,8 GB por GPU, FSDP permitiría con ViT-L un lote por GPU bastante mayor que DDP en
  la misma T4; el kernel no llegó a buscar ese límite (ningún run se quedó sin memoria).

## 4. Hallazgo: guardar el checkpoint con ZeRO-1 es lento

Con ZeRO-1 cada GPU guarda solo su parte del estado del optimizador. Para escribir el checkpoint
hay que reunirlo antes en el rank 0 (`consolidate_state_dict`), y esa reunión es lenta: **unos 35 s
por guardado con ViT-B y entre 110 y 130 s con ViT-L**, frente a 1-4 s con DDP o FSDP. Además se
hacía dos veces en las épocas que mejoran (para `best.pt` y para `last.pt`). Por eso los runs con
ZeRO-1 tardaron más del doble en total (5,6 min frente a 2,4 min con ViT-B) aunque la época en sí
solo sea un 7 % más lenta. Desde el PR #400 se hace una sola reunión por época, que comparten
`best.pt` y `last.pt`. La reunión en sí sigue costando lo mismo; abaratarla (por ejemplo, que cada
rank guarde su parte) cambiaría el formato del checkpoint y queda pendiente.

## 5. Qué dice el predictor

Contraste fuera de muestra: ninguna de estas medidas se usó para calibrar el predictor.

| Qué | Predicho | Medido | Error |
|---|---:|---:|---:|
| Pipeline: tiempo frente a 1 GPU, `(m+p−1)/(p·m)` | 0,625 | 0,613 | +2 % |
| ZeRO-1: ahorro de memoria `(1−1/N)·8 B·P`, ViT-B | 327 MiB | 327 MiB | 0 % |
| ZeRO-1: ahorro de memoria, ViT-L (3 lotes) | 1 157 MiB | 1 151-1 163 MiB | ±0,5 % |
| Memoria DDP, ViT-L lotes 32 / 48 / 64 | 8,05 / 9,35 / 10,65 GB | 8,37 / 9,82 / 11,25 GB | −4 a −5 % |
| Memoria DDP, ViT-B lote 64 | 3,51 GB | 3,80 GB | −8 % |
| Memoria 1 GPU, ViT-B lote 64 | 5,47 GB | 5,65 GB | −3 % |
| Cómputo 1 GPU, ViT-B (época de entrenamiento) | 70 s | 63,3 s | +11 % |
| Comunicación DDP, ViT-B (por época) | 9,3 s | ~3,5 s visibles | sobrestima |

(Memoria predicha en GB = 10⁹ B, como la da `paravit estimate`; la medida pasada de MiB a GB.)

Decisiones:

- **ZeRO-1 en memoria: sí se puede predecir.** El ahorro sale de primeros principios (Adam guarda
  8 B por parámetro y cada GPU se queda con `1/N`), sin constantes ajustadas, y acierta en los cuatro
  casos. Ya está implementado en el predictor (`paravit estimate --zero1`, [`performance_model.md`](performance_model.md) §3.2). Su coste en tiempo (6-9 %) solo está medido en esta
  máquina y no se modela todavía.
- **La burbuja del pipeline queda validada** (+2 %); ya estaba en el predictor.
- **FSDP sigue sin modelarse.** El ahorro frente a DDP es estable por parámetro (9,1 B/parámetro
  con ViT-B y 9,6 con ViT-L), pero no coincide con la cuenta de manual (8 B con `N=2`) y con dos GPU
  de un solo tipo no se pueden separar los términos. Hacen falta medidas con `N=4` o en otra
  máquina (V100 de VERODE) antes de escribir una fórmula.
- **El término de comunicación de DDP es una cota superior**, como ya decía
  [`performance_model.md`](performance_model.md): con ViT-B a 4 GB/s solo se ve un tercio de lo que
  predice. No se recalibra con un único punto.
- **La compresión del gradiente no se modela:** aquí no mejora nada, así que no hay ganancia que
  predecir.
- La memoria de DDP queda entre un 3 % y un 8 % por debajo de lo medido, siempre del mismo lado. Se
  anota para la próxima recalibración de la memoria; no se toca ahora.

## 6. Cómo repetirlo

```bash
scripts/kaggle_push.sh kaggle/estrategias_t4        # sube el kernel (rellena {user})
uvx --with six kaggle kernels output <usuario>/paravit-estrategias-t4 -p <carpeta>
```

El kernel clona `develop`, descarga DermaMNIST, mide el *all-reduce* y lanza los 17 runs (unos
65 min de GPU). Deja `summary.csv`, `allreduce.log`, la carpeta `logs/kaggle/` y, por run, la config
y la salida en `results/<nombre>/`.
