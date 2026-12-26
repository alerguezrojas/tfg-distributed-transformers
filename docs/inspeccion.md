# Inspección del entrenamiento: datos que se capturan y cómo se guardan

Contrato entre lo que captura el entrenamiento (terminal) y lo que analiza la web. Amplía el
[flujo de eventos](eventos.md) (esquema v1: los tipos y campos nuevos no cambian la versión) con:

1. **Sistema** (siempre que haya flujo de eventos): uso de GPU, memoria, potencia, temperatura y
   relojes por GPU; CPU y RAM del proceso y del equipo.
2. **Rendimiento por batch:** espera del DataLoader, tiempo de paso y muestras/s.
3. **Monitor de predicciones** (opcional, `monitor.enabled`): un subconjunto fijo de validación
   cuyas predicciones, pérdida y mapas Grad-CAM se guardan **en cada época** (los *embeddings*, solo
   en algunas: `monitor.embeddings_every`), más
   las probabilidades de toda la validación para curvas y calibración.
4. **Capas** (opcional, `monitor.layers`): normas de gradientes y pesos, ratio de actualización e
   histogramas de pesos y de gradientes por grupo de capas.
5. **Alertas** (siempre que haya flujo de eventos, `monitor.alerts`): avisos de problemas del run
   (pérdida NaN, divergencia, sobreajuste, gradientes, cuello de I/O, GPU al límite).

Diseño y alternativas: [auditoría de observabilidad](roadmap.md). Inventario de lo que ofrecen
las herramientas del sector: [research/inventario_herramientas_observabilidad.md](research/inventario_herramientas_observabilidad.md).

## Principios

- **No altera el entrenamiento.** Ninguna captura consume números aleatorios globales, cambia el
  modo del modelo de forma persistente ni acumula gradientes en los parámetros. Con el monitor
  activado o no, los pesos y las métricas son idénticos (hay un test que lo comprueba).
- **Fuera del tiempo medido.** El monitor de predicciones trabaja en `on_epoch_end`, después de
  medir el tiempo de la época, y la energía solo envuelve `train_epoch`/`eval_epoch`.
- **Solo rank 0.** En DDP se usa el modelo desenvuelto (`model.module`) para no lanzar colectivas.
- **El entrenamiento registra, la web analiza.** El entrenamiento guarda datos en bruto; la web calcula
  curvas, calibración, dinámica y proyecciones en CPU con `src/analysis/` (puro, sin torch).

## Configuración

```yaml
monitor:
  enabled: false          # monitor de predicciones (también con --monitor en los scripts)
  samples: 512            # tamaño del subconjunto fijo de validación
  every: 1                # cada cuántas épocas
  seed: 0                 # semilla propia del subconjunto (no toca la global)
  thumbnail: 64           # lado de las miniaturas guardadas (px)
  embeddings: true        # vector de la penúltima capa de cada muestra
  embeddings_every: 5     # los conservan la primera época, una cada 5, la mejor y la última (1 = todas)
  depth: true             # qué sabe la red tras cada bloque y cómo ordena ahí las imágenes
  gradcam: 16             # nº de muestras del panel con mapa Grad-CAM (0 = desactivado)
  full_val_max: 4000000   # guarda probabilidades de toda la validación si N×C ≤ este valor
  layers: true            # estadísticas por grupo de capas (cada log_batch_every batches)
  architecture: true      # diagrama de la arquitectura en vivo (eventos architecture/activations)
  attention: true         # entropía de la atención por cabeza (ViT y Swin)
  system_interval_s: 5    # muestreo de sistema (también sin monitor; 0 = desactivado)
  alerts:                 # alertas (también sin monitor); todas las claves son opcionales
    enabled: true
    loss_divergence_factor: 2.0   # pérdida de validación > k × la mejor
    overfit_epochs: 3             # validación sube N épocas seguidas mientras la de train baja
    grad_explosion_factor: 100.0  # norma de gradiente de un grupo > k × su mediana reciente
    grad_history: 20              # muestras de `layers` que forman esa mediana
    update_ratio_min: 0.0000001    # ratio actualización/peso fuera de [min, max]...
    update_ratio_max: 0.1
    update_ratio_patience: 3      # ...en N muestras de `layers` seguidas
    data_wait_frac: 0.3           # fracción de la época esperando datos
    gpu_mem_pct: 95.0             # memoria de GPU usada (%)
    gpu_temp_c: 85.0              # temperatura de GPU (°C)
    throughput_drop_factor: 0.5   # muestras/s < k × mediana de las épocas anteriores
    attention_uniform_min: 0.99   # entropía media de un bloque por encima de esto: mira a todo por igual
    rank_collapse_max: 2.0        # rango efectivo por debajo de esto: tokens casi iguales
    collapse_patience: 5          # medidas de `activations` seguidas de cualquiera de las dos (y 40 batches)
    units_off_max: 0.95           # fracción de neuronas apagadas de una activación (con --xray)
  xray:                   # radiografía: una muestra y un paso, capa a capa (todas opcionales)
    enabled: false        # también con --xray
    samples: 4            # imágenes del panel de Grad-CAM que se siguen (las S primeras)
    attention_rows: 1     # de esas, cuántas guardan adónde mira cada parche (pesa más)
    queries: 6            # rejilla k × k de parches de consulta para esas filas
    key_grid: 16          # las claves se agregan a lo sumo a key_grid × key_grid (suma de masa)
    step: true            # radiografía de un paso de entrenamiento por época inspeccionada
    step_batch: 10        # batch capturado (se acota a la época y, con acumulación, al que cierra el grupo)
    histogram_bins: 32
    flow: true            # la red en 3D: fotos de una imagen dentro de la red cada pocos batches
    flow_every: 10        # batches entre fotos (y límites flow_max, flow_share, tensors_max_mb,
    tensors: true         # weights_max_params: ver diseno_red3d.md) y matrices completas
```

**Qué épocas conservan los *embeddings* y las respuestas de cada bloque (`depth_probs`).** Son casi todo lo que ocupa el
monitor y apenas se comprimen. Cada época inspeccionada los guarda y, al llegar la siguiente, se quitan de las que ya no hacen falta:
quedan la primera, una cada `embeddings_every` épocas, la mejor hasta el momento y la última. Así un
entrenamiento que se corta antes de tiempo también conserva su mejor época y la última. El resto de datos
(probabilidades, pérdida, Grad-CAM y el plano y los vecinos de cada bloque) sigue en todas. Los runs anteriores a este ajuste los tienen en todas.

`--monitor` en `train_single_gpu.py`, `train_ddp.py`, `train_heterogeneous_ddp.py` y el de
paralelismo de modelo equivale a `monitor.enabled: true`. `--xray` (también en `paravit train`)
equivale a `monitor.xray.enabled: true` e **implica el monitor**: pedir la radiografía a propósito
lo activa, con sus valores por omisión, aunque `monitor.enabled` esté apagado (lo mismo ocurre si
solo se escribe `monitor.xray.enabled: true` en el YAML). Se captura en las mismas épocas que el
monitor de predicciones (`monitor.every`). La muestra sale del panel de Grad-CAM, así que
`gradcam: 0` la deja sin muestra (el paso sigue funcionando).

## Eventos nuevos

| `type` | Campos | Cuándo |
|---|---|---|
| `system` | `gpus`: lista de `{index, uuid, name, util_pct, mem_used_mb, mem_total_mb, power_w, temp_c, sm_clock_mhz}`; `cpu_pct` (equipo), `ram_used_pct`, `proc_cpu_pct`, `proc_rss_mb` | Cada `system_interval_s` s desde un hilo aparte (sin NVML: `gpus` vacío) |
| `monitor_start` | `dir` (relativo al log), `samples`, `panel`, `classes`, `full_val`, `embedding_dim` | Al empezar el run, si el monitor está activo |
| `inspection` | `epoch`, `file` (relativo al log), `seconds` (lo que tardó la captura) | Tras cada época inspeccionada |
| `xray` | `epoch`, `files` (relativos al log: `xray_<EEE>.npz` y, si se capturó el paso, `step_<EEE>.npz`), `seconds` (lo que tardó la captura de la muestra más la escritura del paso, para el coste de la inspección) y, si se capturó el paso, `units` (lista de `{id, units_off, vectors}`: fracción de neuronas apagadas tras cada activación y con cuántos vectores se midió) | Tras cada época inspeccionada, si `monitor.xray` ([diseño](diseno_radiografia.md)) |
| `flow` | `epoch`, `step`, `snapshots` (fotos tomadas en la época), `files` (las dos últimas), `seconds` (lo que costaron) | Tras cada época con fotos, si `monitor.xray.flow` y la red es una ViT estándar ([diseño](diseno_red3d.md)) |
| `layers` | `epoch`, `batch`, `groups`: lista de `{name, grad_norm, weight_norm, update_ratio}` | Cada `log_batch_every` batches, si `monitor.layers` |
| `histograms` | `epoch`, `kind` (`"weights"` o `"gradients"`), `groups`: lista de `{name, edges (33), counts (32)}` | Al final de cada época, si `monitor.layers`: un evento de pesos y otro de gradientes del **último batch** de la época (los grupos sin gradiente o con NaN/inf no aparecen). Los eventos anteriores a `kind` eran de pesos |
| `architecture` | `family` (`vit`, `swin`, `cnn`, `other`), `model`, `img_size`, `in_chans`, `nodes`: lista de `{id, kind, cls, params, shape, parts, heads}`; `kind` ∈ `token`, `embed`, `block`, `stage`, `norm`, `head`; `parts`: `{id, label, cls, params, shape}`; `spec`: descripción formal de la red (ver `docs/eventos.md`) | Una vez, tras el primer batch capturado, si `monitor.architecture` |
| `activations` | `epoch`, `batch`, `modules`: lista de `{id, act_rms, grad_rms, rel_update, eff_rank, eff_rank_frac, rank_dim}` (nodos y partes; `rel_update` solo en nodos con entrada y salida de igual forma; `eff_rank` y `eff_rank_frac` solo en bloques y etapas), `attention`: lista de `{id, entropy}` (una entropía normalizada por cabeza) | El primer batch de cada época y el siguiente a cada `layers` (cada `log_batch_every`), si `monitor.architecture` |
| `alert` | `level` (`"warning"` o `"critical"`), `code`, `message` (inglés), `epoch`, `batch`, `value`, `threshold`, `group` (ver [Alertas](#alertas)) | Cuando una regla salta por primera vez, o de nuevo tras dejar de cumplirse |

**`batch`** añade a `metrics`: `data_time_s` (espera del DataLoader en ese batch), `step_time_s`
(resto del paso), `samples_per_s`. **`epoch_end.train`** añade `samples_per_s` y
`data_wait_frac` (fracción del tiempo de entrenamiento esperando datos: >0,3 indica cuello de I/O).

### Cómo se miden

- **Rendimiento por batch** (`src/training/throughput.py`, `StepTimer`): `data_time_s` es el
  tiempo desde que acaba la iteración anterior hasta tener el batch; `step_time_s`, el resto del
  paso (transferencia, forward, backward, optimizador y las lecturas que sincronizan la GPU).
  `samples_per_s = muestras del batch / (data_time_s + step_time_s)`. Se usa
  `time.perf_counter()` y no hay `cuda.synchronize`, porque `loss.item()` ya sincroniza. Los
  *batch hooks* (escribir el CSV o el evento) se ejecutan después y no cuentan en ninguno de los
  dos. A nivel de época, `data_wait_frac = Σ data_time_s / Σ (data_time_s + step_time_s)` (en
  [0, 1]) y `samples_per_s = muestras / Σ (data_time_s + step_time_s)`. Las claves salen en
  `epoch_end.train` solas; el CSV de épocas no cambia. Los `batch` solo se escriben con el monitor
  de batches (sin él no se calculan métricas por batch). Los cuatro bucles lo comparten: `Trainer`
  (también DDP y paralelismo de modelo), heterogéneo y el bucle de `--trace deep` con `batch-table`.
  - Con algún *batch hook* el bucle común de `Trainer` (no el heterogéneo ni `--trace deep` con `batch-table`, ni con varias GPU en el proceso) también
    reparte `step_time_s` en `prep`, `fwd`, `bwd`, `opt` y `other` (`*_time_s`) con eventos CUDA
    sin sincronizar; definición de cada fase en [eventos.md](eventos.md).
  - En DDP las cifras son **por rank** (el flujo lo escribe el rank 0): la capacidad global es
    aproximadamente `samples_per_s × world_size`. En DDP y heterogéneo, la espera al rank más
    lento (el *all-reduce*) cuenta como `step_time_s`, así que el `data_wait_frac` del rank 0 no
    refleja un cuello de I/O de otro rank.
  - El primer batch de cada época incluye el arranque de los *workers* del DataLoader (si no son
    persistentes), así que `data_wait_frac` puede salir alto con épocas muy cortas aunque los
    batches siguientes no esperen.
- **Sistema** (`src/training/system_sampler.py`, `SystemSampler`): hilo *daemon* que arranca en
  el primer `on_epoch_start` (cuando el sink ya ha escrito `run_start`) y se para (con `join` de
  5 s) en `on_fit_end`/`on_fit_error`. La primera muestra llega tras un intervalo, y una muestra
  en curso al parar se descarta, así que `system` no precede a `run_start` ni sigue a `run_end`.
  - `mem_used_mb` y `mem_total_mb` están en MiB (1024²); `power_w` en vatios; `cpu_pct` y
    `ram_used_pct` son del equipo; `proc_cpu_pct` y `proc_rss_mb` son del proceso de
    entrenamiento (pueden superar 100 con varios hilos) y **no** incluyen a los *workers* del
    DataLoader, que son procesos aparte.
  - Una consulta que la GPU no soporta (potencia, reloj…) da `null` en ese campo.
  - **GPUs visibles:** NVML numera por bus PCI y CUDA según `CUDA_DEVICE_ORDER` (por defecto,
    la más rápida primero), así que el índice de NVML puede no ser `cuda:N`. El builder pasa las
    UUID de las GPU que ve torch (`torch.cuda.get_device_properties(i).uuid`, que ya aplica
    `CUDA_VISIBLE_DEVICES` y `CUDA_DEVICE_ORDER`) y el probe las resuelve con
    `nvmlDeviceGetHandleByUUID` en ese orden: `index` coincide con `cuda:N` y con el orden de
    `env.devices` en `run_start`, y `uuid` (`GPU-…`) identifica la tarjeta. Sin torch/CUDA se
    usa la numeración de NVML filtrada a mano por `CUDA_VISIBLE_DEVICES` (índices, UUID o vacío =
    ninguna; se corta en la primera entrada inválida, como CUDA), donde `index` es la posición
    entre las visibles. Los UUID de MIG no se interpretan. El mismo criterio (índice de torch →
    UUID → NVML) lo aplica la medida de energía (`_PowerSampler`).
  - Errores: sin `pynvml` o sin driver, `gpus: []`; un fallo al leer o escribir se avisa una vez y
    el hilo sigue. Escribir eventos nunca detiene el entrenamiento.
  - Solo rank 0 y solo si hay flujo de eventos (`--trace` distinto de `off`). En DDP/heterogéneo se
    muestrean todas las GPU visibles para ese proceso, no solo la del rank 0.

### Arquitectura en vivo (`src/training/architecture_monitor.py`)

La vista **Run → Inside the model → Architecture** dibuja la red con la **figura formal de su familia**, la
que usa el artículo original, con los números reales del modelo (nada está escrito a mano por
modelo: salen de los módulos instanciados y de las formas medidas con un *forward* de una imagen
de ceros en CPU, o con las que el monitor ya midió en el batch capturado). Familias con figura:

| Familia | Figura | Referencia |
|---|---|---|
| ViT, DeiT, BEiT | parches, proyección lineal, token de clase y posición, "Transformer Encoder × L", cabeza, y el bloque del encoder (Norm, MHA, suma, Norm, MLP, suma) con sus conexiones residuales | Dosovitskiy et al. (2021), Fig. 1 |
| Swin, Swin V2 | Patch Partition, etapas con Patch Merging y "Swin Block × n", resolución y canales bajo cada etapa, y dos bloques consecutivos W-MSA y SW-MSA | Liu et al. (2021), Fig. 3; Liu et al. (2022, Swin V2) |
| ConvNeXt | stem, etapas con su reducción, y el bloque (convolución en profundidad, LayerNorm, 1×1 de expansión, GELU, 1×1, layer scale, suma) | Liu et al. (2022) |
| ResNet | etapas conv2_x a conv5_x, tabla por etapas y el bloque residual (Basic o Bottleneck) con su atajo | He et al. (2016), Tabla 1 |
| EfficientNet | tabla por etapas (operador, resolución, canales, capas) y el bloque MBConv | Tan y Le (2019), Tabla 1 |

Una familia que no se reconoce **no se dibuja**: solo se lista la tabla de sus módulos de primer
nivel. Debajo de la figura va la tabla por etapas (etapa, operador, forma de salida medida, bloques
y parámetros). El selector de métrica y el deslizador de muestra colorean etapas y bloques con una
escala viridis y su leyenda; en una pila "× L" aparece una franja de L celdas, una por bloque, para
ver el valor de cada uno sin perder la forma formal (en ViT, las cajas de atención y MLP del
detalle toman la media de sus partes). Debajo, la misma métrica a lo largo del entrenamiento, la
entropía de cada cabeza de atención y una lectura automática (gradiente que se desvanece, bloques
que apenas cambian su entrada, colapso de la atención, colapso de rango, ratio de actualización
fuera de rango). Los runs anteriores a esta vista no traen `spec`: se avisa y se muestra la tabla
genérica de `nodes`.

Fuera de un entrenamiento, `paravit arch --model <nombre timm> [--img-size N] [--out fig.svg]`
imprime la tabla por etapas y guarda la figura (sin pesos ni GPU). El catálogo de los modelos del
proyecto está en [`docs/modelos/figuras/`](modelos/figuras/).

- **Qué mide**, sobre las dos primeras imágenes del batch capturado: el RMS de la salida de cada
  nodo y parte, el RMS del gradiente que le llega en el *backward* (dividido por la escala de
  pérdida de AMP) y, en los nodos residuales, `‖salida − entrada‖ / ‖entrada‖`.
- **Rango efectivo** (`eff_rank`, `eff_rank_frac`): en la salida de cada bloque o etapa, la
  primera imagen del batch se toma como matriz tokens × canales (ViT `(N, D)`; Swin NHWC y CNN
  NCHW con el espacio aplanado a tokens), se le resta la media por canal y se calcula
  `exp(H(p))` con `p_i = s_i / Σ s` los valores singulares normalizados (Roy y Vetterli, 2007);
  `eff_rank_frac` es ese valor dividido por `min(tokens, canales)`. Mide cuántas direcciones
  distintas usan los tokens: 1 es el *rank collapse* de Dong et al. (2021, *Attention is not all
  you need*), donde todos los tokens acaban siendo casi iguales; cerca de 1 en fracción, los
  tokens están bien repartidos. Se lee en el diagrama con la métrica *Effective rank / min(tokens,
  channels)* (escala fija 0-1) y la lectura automática avisa si algún bloque baja de 0,05
  (`RANK_COLLAPSE`, regla práctica, no un teorema). Cálculo en float32 con `torch.linalg.svdvals`
  y sin gradiente; con más de 1024 tokens se usa un subconjunto uniforme. Coste medido (ViT-B a 224, CPU, lote de 8): ~6 ms por SVD, ~50 ms en los 12 bloques sobre un
  *forward* de ~740 ms, solo en el batch capturado.
- **Entropía de la atención:** timm usa atención fusionada (la matriz no se construye), así que se
  recalcula desde la proyección `qkv` de una imagen y 64 *queries* repartidas de forma uniforme,
  con el `q_norm`, `k_norm` y `scale` del propio módulo; un test la compara con la matriz
  materializada (`fused_attn = False`). Solo la `Attention` estándar de la familia ViT (`qkv` de
  ancho 3·C, sin sesgos aprendidos; EfficientFormer o TinyViT se dejan fuera). En Swin y Swin V2
  la atención de ventana sí construye su softmax (con el sesgo de posición relativa y la máscara
  del desplazamiento) y se lee tal cual, para las 16 primeras ventanas del batch, por bloque.
- **Con qué escala:** el gradiente se divide por la escala de pérdida de AMP solo si ese backward
  pasó por el `GradScaler` del `Trainer` (`Trainer.last_backward_scaled`); los bucles propios de
  `--trace deep` y del heterogéneo no escalan. La escala se lee al armar el batch, fuera del paso.
- **Con acumulación de gradientes** se captura el micro-lote siguiente al armado, y su gradiente
  incluye el factor `1/grad_accum_steps`. Con *pipeline* de varios micro-lotes, cada parte guarda
  el último micro-lote. `rel_update` solo se calcula en bloques y etapas (donde hay residual).
- **Robustez:** cualquier error dentro de un *hook* desactiva el monitor con un aviso (los *hooks*
  se quitan en el siguiente batch); nunca para el entrenamiento.
- **Coste:** los *hooks* están siempre registrados pero vuelven en seguida salvo en el batch
  capturado; allí guardan reducciones pequeñas en la GPU, y la copia a CPU y la entropía se hacen
  en el *batch hook*, fuera del tiempo medido. No usan números aleatorios ni modifican tensores:
  un test comprueba que los pesos tras entrenar son idénticos con el monitor y sin él. Medido
  (29/11/2026, RTX 3060 Ti, ViT-Ti en PathMNIST, una época de 703 batches, captura cada 10
  batches y el resto del monitor activo en los dos casos): 172 y 161 s por época sin la vista de
  arquitectura, 166 y 160 s con ella; la diferencia queda por debajo de la variación entre
  repeticiones (~7 %), es decir, no se detecta.
- **Lectura inicial normal:** con pesos aleatorios la atención es casi uniforme (entropía ≈ 1) y,
  en ResNet, la última BatchNorm de cada bloque empieza a cero (`zero_init_last` de timm), así que
  esos bloques no cambian su entrada ni reciben gradiente en sus convoluciones al principio.

## Inventario de las opciones por capa y su coste (01/12/2026; radiografía, 08/12/2026)

Hay cinco sistemas que miden cosas por capa. Se solapan en parte y cuestan muy distinto:

| Opción | Qué mide | Dónde lo deja | Cuándo | Sobrecoste medido |
|---|---|---|---|---|
| `--monitor` con `monitor.layers` | norma del gradiente y de los pesos y ratio actualización/peso por grupo de parámetros | eventos `layers` (los lee la web) | cada `log_batch_every` batches | +9 % (todo `--monitor`) |
| `--monitor` con `monitor.architecture`/`attention` | RMS de activación y gradiente, cambio relativo y rango efectivo por bloque; entropía por cabeza | eventos `architecture`/`activations` (web) | un batch capturado | incluido en el +9 % |
| `--trace deep --inspect grad-monitor` | media, desviación y máximo de la salida de **cada módulo hoja**, fracción de valores con \|x\| < 1e-6, norma del gradiente por módulo y por parámetro | solo el log de texto | **todos** los batches | **×3,0** |
| `… batch-table`, `anomalies`, `model-summary` | tabla por capa cada N batches; avisos de "neuronas muertas", gradiente que se desvanece o explota; resumen de torchinfo | log de texto | cada N batches / fin de época / inicio | sin coste extra apreciable sobre `grad-monitor` |
| `--layers hooks` | media de \|activación\| de cada `nn.Linear` | log de texto | cada 5 épocas | +8 % |
| `--xray` (radiografía, [diseño](diseno_radiografia.md)) | por imagen y bloque: norma y cambio de cada token, atención de cada cabeza y rollout; en un paso real, distribución de la salida, gradiente y tiempo de **cada módulo hoja** | `inspect_*/xray_*.npz` y `step_*.npz` (web) | 4 imágenes al final de la época y un paso por época | +0,5 % (ViT-Ti) y +0,2 % (ViT-B) sobre `--monitor` |

Medida: DermaMNIST, ViT-Ti a 224, lote 128, RTX 3060 Ti, tiempo de entrenamiento de la época 2,
dos repeticiones por opción (12,1-12,2 s sin nada; 36,6-37,6 s con `grad-monitor`). Ninguna opción
cambia el resultado: AUC de validación 0,9099 en las 12 ejecuciones. Datos:
[`research/datos/sobrecoste_inspeccion.csv`](research/datos/sobrecoste_inspeccion.csv).

La radiografía se midió aparte (08/12/2026), en la misma máquina y con DermaMNIST: ViT-Ti a 224 con
lote 128 en fp32, y ViT-B/16 a 224 con lote 32 y AMP. Hubo dos runs de 3 épocas con `--monitor` y dos
con `--monitor --xray` por modelo. En las épocas 2 y 3, la época pasa de 13,56 s a 13,64 s en ViT-Ti
y de 44,02 s a 44,11 s en ViT-B. En los dos casos la diferencia es lo que tarda la propia captura al
final de la época (0,07 s y 0,12 s): el paso medido y los *hooks* no se notan en el resto de la época.
Cada época deja unos 0,5 MB (ViT-Ti) o 2 MB (ViT-B) de `xray_*.npz` y unos 14 KB de `step_*.npz`.
Las cuatro ejecuciones de cada modelo dan la misma AUC (0,9210 y 0,9459): observar no cambia el
entrenamiento. Datos: [`research/datos/sobrecoste_radiografia.csv`](research/datos/sobrecoste_radiografia.csv)
(runs `08122026_2143`-`2156` en `logs/local/medmnist_derma/single/`).

**Lectura:**

- El modo deep triplica el tiempo porque pone *hooks* en los 280 módulos hoja y llama a `.item()`
  en cada uno y en cada batch, con lo que sincroniza la GPU cientos de veces por paso. El monitor
  mide algo parecido solo en el batch capturado y por eso cuesta diez veces menos.
- La fracción de "neuronas muertas" del modo deep es por elemento (\|x\| < 1e-6) y a la salida de
  capas lineales; en ViT da 0,0 % en todas las capas, así que no informa. Una medida útil sería por
  neurona (una unidad del MLP que no se activa con ninguna entrada) y tras la activación.
- `--layers hooks` repite, con menos información, lo que da el monitor de arquitectura.
- Recomendación: el monitor (eventos, web) es la vía principal. El modo deep queda para depurar
  en consola, y conviene que muestree (cada N batches) en vez de medir todos. `--layers hooks` es
  candidata a retirarse. La medida de activaciones muertas o saturadas, si se añade, va al monitor.

Launch muestra estas cifras (+9 %, ×3,0, sobre el tiempo de entrenamiento de la época) junto a lo medido en los runs anteriores del mismo modelo:
los segundos de una captura frente a la época y la razón entre épocas (con validación) con y sin el modo deep, solo entre runs iguales en batch, imágenes, resolución y monitor
(`src/analysis/inspection_cost.py`; [`web_v2.md`](web_v2.md)). Un test comprueba las constantes contra el CSV.

El análisis conjunto de estos datos en varios runs (LLRD, cambios por profundidad, colapso y
si anticipan problemas) está en [estudio_capas.md](estudio_capas.md).

## Alertas

`src/training/alerts.py`. Reglas puras (`check_*`, sin torch) y un `AlertMonitor`
(`TrainingListener`) que las evalúa con lo que ya produce el run y escribe un evento `alert` por
cada hallazgo nuevo. **Contrato del evento** (esquema v1; los campos de abajo siempre están):

```json
{"v": 1, "type": "alert", "time": 1761400061.9, "level": "warning", "code": "loss_divergence",
 "message": "Validation loss 2.1 is 2.6x the best so far (0.81).", "epoch": 7, "batch": null,
 "value": 2.1, "threshold": 1.62, "group": null}
```

| Campo | Tipo | Significado |
|---|---|---|
| `level` | `"warning"` o `"critical"` | `critical` solo para `nan_loss` |
| `code` | str | Identificador estable de la regla (tabla siguiente) |
| `message` | str | Frase en inglés legible, con las cifras |
| `epoch` | int o null | Época en que se detectó (la del bucle); `null` si no aplica |
| `batch` | int o null | Batch dentro de la época, si la regla mira batches (`nan_loss` con batch hook, `grad_explosion`, `update_ratio_out_of_range`, `attention_uniform`, `rank_collapse`); `null` si es de época o de sistema |
| `value` | float o null | Valor medido. `null` si no es representable en JSON (NaN/inf) |
| `threshold` | float o null | Umbral que se ha superado (ya multiplicado por el factor, p. ej. `2 × mejor`) |
| `group` | str o null | Instancia dentro del código: grupo de capas, `gpu<N>` o `train`/`val`; `null` si es global. Campo aditivo (no estaba en el contrato mínimo): un lector que no lo conozca lo ignora |

| `code` | Nivel | Regla (umbral por defecto) | Fuente |
|---|---|---|---|
| `nan_loss` | critical | La pérdida es NaN o infinita en un batch o en la media de la época (`group` `train` o `val`) | `epoch_end`; el batch hook si ya hay |
| `loss_divergence` | warning | Pérdida de validación > 2 × la mejor de las épocas anteriores | `epoch_end` |
| `overfitting` | warning | La de validación sube 3 épocas seguidas mientras la de train baja | `epoch_end` |
| `grad_explosion` | warning | Norma del gradiente de un grupo (`group` = capa) o del modelo entero (`group` `total`) > 100 × su mediana reciente (mínimo 5 muestras). Un gradiente no finito con pérdida finita es un paso que el `GradScaler` (fp16) salta: se ignora | `layers`; norma total del batch hook |
| `update_ratio_out_of_range` | warning | Ratio actualización/peso fuera de [1e-7, 1e-1] en 3 muestras seguidas | `layers` |
| `attention_uniform` | warning | Un bloque que ya distinguía unos tokens de otros (entropía media de sus cabezas < 0,90 en alguna medida) pasa a mirarlos todos por igual: > 0,99 en 5 medidas seguidas y al menos 40 batches (`group` = bloque) | `activations` |
| `rank_collapse` | warning | Rango efectivo de la salida de un bloque < 2 en 5 medidas seguidas y al menos 40 batches: sus tokens son casi iguales (`group` = bloque) | `activations` |
| `units_off` | warning | Más del 95 % de las neuronas de una activación no pasan de 0 en ningún token de las 2 imágenes radiografiadas (`group` = módulo) | `xray` (solo con `--xray`) |
| `dataloader_bound` | warning | `data_wait_frac` de la época > 0,3 | `epoch_end.train` |
| `gpu_memory_high` | warning | Memoria usada > 95 % del total (`group` `gpu<N>`) | `system` |
| `gpu_temp_high` | warning | Temperatura > 85 °C (`group` `gpu<N>`) | `system` |
| `throughput_drop` | warning | Muestras/s de la época < 50 % de la mediana de las anteriores (mínimo 2) | `epoch_end.train` |

Reglas de emisión:
- Una alerta se emite **una vez por (`code`, `group`)** y se **re-arma** solo cuando la condición
  deja de cumplirse (una evaluación sin hallazgo para ese par). Mientras persiste no se repite, salvo
  `attention_uniform` y `rank_collapse`: una vez por época mientras duren, para que el veredicto no los olvide.
  Una regla que afecta a muchos grupos (p. ej. ratio de actualización) emite un evento por grupo.
- `update_ratio_out_of_range` y `grad_explosion` por capa solo se evalúan si hay eventos `layers`
  (`monitor.layers`). `grad_explosion` con `group` `total` usa la norma global del gradiente
  **antes del recorte** (`Trainer.last_grad_norm`, lo que devuelve `clip_grad_norm_`; sin
  `grad_clip` se calcula, y solo si hay *batch hooks*), así que `grad_clip` no la oculta.
  `gpu_*` necesita el muestreo de sistema.
- **Las normas y los histogramas por capa son posteriores al recorte** (`grad_clip`): con el
  recorte activo el gradiente por grupo está acotado y por eso la regla de explosión mira
  también la norma total previa. Los histogramas de gradientes omiten los grupos con NaN/inf.
- El NaN por batch usa el *batch hook* **solo si el `Trainer` ya tiene alguno** (monitor de
  batches o de capas): no fuerza cálculo por batch. Sin hooks se detecta al final de la época. Un
  run con NaN no se detiene: sigue o termina como lo haría sin alertas.
- Los eventos `system`, `layers`, `activations` y `xray` llegan al `AlertMonitor` porque este se suscribe al sink
  (`JsonlEventSink.subscribe`); ni el muestreador ni el monitor de capas saben de alertas. Una
  alerta de GPU sale desde el hilo del muestreador; que no aparezca después de `run_end` depende
  de que el muestreador se pare a tiempo (espera de hasta 5 s en `on_fit_end`).
- Todo error de una regla o de escritura se convierte en un aviso; nunca detiene el
  entrenamiento ni cambia ningún número (test de invariancia de pesos y de RNG).
- Se cablea en rank 0 con el sink, también sin `--monitor`. `monitor.alerts.enabled: false` las
  desactiva. Las claves de `monitor.alerts` se validan (claves conocidas, tipos y mínimos).
- Con LLRD y con el *learning rate* decayendo al final de un *schedule* coseno, las capas de
  normalización y los grupos más bajos del ViT bajan de 1e-6 sin que haya ningún problema (visto
  en DermaMNIST, vit_tiny, época 5: `backbone.norm` ≈ 2e-7…2e-6). Por eso el límite inferior por
  defecto es 1e-7; se ajusta con `update_ratio_min`.

### De dónde salen los umbrales de colapso (24/12/2026)

De los eventos de 53 runs guardados (15 469 medidas; ViT, DeiT3, Swin, SwinV2, ConvNeXt,
ResNet, EfficientNet, XCiT e HistoEncoder, ajuste fino y desde cero) y de entrenamientos cortos de DermaMNIST (2 épocas, batch 32,
sin *warmup*) con el *learning rate* forzado hasta estropearlos:

| Red, *learning rate* | Mejor AUC | Aviso | Papel |
|---|---|---|---|
| 53 runs guardados | normal | ninguno | fijar umbrales |
| ViT-Ti, 0,0001 y 0,003 | 0,931 y 0,920 | ninguno | fijar umbrales |
| ViT-Ti, 0,03 | 0,665 | atención en 7 bloques; rango en 1, época 2 | fijar umbrales |
| ViT-Ti (otra semilla), 0,0003 | 0,945 | ninguno | comprobar |
| ViT-S, 0,0003 | 0,949 | ninguno | comprobar |
| ViT-Ti, 0,01 | 0,917 | atención en 4 bloques; neuronas apagadas | comprobar |
| ViT-Ti (otra semilla), 0,03 | 0,776 | atención en 6 bloques | comprobar |
| ViT-S, 0,03 | 0,700 | atención en 1 bloque | comprobar |
| DeiT3-S, 0,03 | 0,638 | atención en 4 bloques; neuronas apagadas | comprobar |
| Swin-T, 0,03 | 0,522 | **ninguno** | comprobar |

En todos los que avisan, el primer aviso llega en el batch 51 de la primera época: lo antes posible midiendo
cada 10 batches (la primera medida y cinco seguidas).
Esos runs de prueba no se guardan en el repositorio; se repiten en menos de un minuto (ViT-Ti, 3060 Ti) con
`python scripts/train_single_gpu.py --config configs/medmnist_derma_local.yaml --monitor --xray --epochs 2
--batch-size 32 --set training.warmup_epochs=0 --set training.lr=0.01`.

- **Hay que perder el foco, no carecer de él.** Los ViT, DeiT3 y Swin entrenados desde cero empiezan
  con atención uniforme y pueden seguir así tres épocas. Por eso solo cuenta un bloque que haya estado por
  debajo de 0,90. Algunos bajan de ahí mientras aprenden (hasta 0,75) y vuelven a > 0,99 hasta tres medidas
  seguidas sin que pase nada: de eso protege la paciencia.
- **La paciencia son 5 medidas y, además, 40 batches.** Midiendo en todos los batches, 5 medidas serían un
  instante; un ViT-Ti con 0,003 (AUC 0,920) tuvo la atención uniforme durante 20 batches y se recuperó.
- **No se avisa por cabeza.** Una sola cabeza puede quedarse en 0,003 (mira un único token) en redes sanas
  (DeiT3); la media del bloque nunca baja de 0,25. Tampoco se avisa de la entropía cercana a cero: en los
  colapsos provocados aparece suelta, sin durar.
- **El rango se mira en valor absoluto**, no como fracción: la fracción baja a 0,016 en redes sanas.
- **Neuronas apagadas:** en redes preentrenadas sanas hay capas con el 83 % (ConvNeXt-T, ViT-B) y el
  92 % (ConvNeXt-S), así que un límite intuitivo del 50 % avisaría casi siempre. Solo se juzgan activaciones
  con al menos 64 vectores: las de *squeeze-excite* (EfficientNet) y la atención de clase de XCiT dan uno por
  imagen y salen casi todas apagadas en redes sanas. El rango, igual: solo con 16 tokens y canales o más.
- **Límites:** en Swin `attention_uniform` no sirve: en el run estropeado la atención dejó de depender de la
  imagen, pero el sesgo de posición y la máscara de las ventanas la dejaron fija entre 0,55 y 0,96, sin
  llegar a ser uniforme. Los colapsos son todos de DermaMNIST y por *learning rate* alto; `rank_collapse`
  se apoya en un solo caso y `units_off` en dos de cinco. En XCiT e HistoEncoder no se mide la entropía, así que
  la regla de la atención no actúa. Al reanudar (`--resume`) se empieza de nuevo: un bloque que ya estaba
  uniforme no se detecta. Que no haya aviso no prueba que la red esté bien.

## Veredicto de un run

`src/analysis/verdict.py` (puro) resume un run en una frase y un estado para que la web abra cada
pantalla con una conclusión. Los adaptadores de `src/runs/verdict_adapters.py` convierten los eventos
(`RunState`) o un `epoch_metrics_*.csv` en un `RunSnapshot`; `verdict(snapshot, now)` devuelve un
`Verdict` con `state`, `tone` (`ok`/`info`/`warn`/`error`), `headline` (en inglés, como la web),
`problems`, `best_epoch`, `best_metric` y `eta` (media de las últimas 3 épocas por las que faltan).

| Estado | Cuándo |
|---|---|
| `FINISHED` | Hay `run_end` correcto: tiempo total, mejor valor de la métrica principal y época (y test si se conoce) |
| `FAILED` | `run_end` con error o `interrupted`; el fallo de memoria de la GPU se explica en llano |
| `STALLED` | Sin `run_end` y sin eventos desde hace más de 180 s |
| `STARTING` | Empezó (hay `run_start`) y aún no ha terminado la primera época |
| `RUNNING_PROBLEM` | En marcha y con una alerta **grave** en las últimas 2 épocas |
| `RUNNING_IMPROVING` | En marcha y las últimas 3 épocas superan a todas las anteriores |
| `RUNNING_PLATEAU` | En marcha sin mejora reciente: dice desde qué época |
| `NO_DATA` | Todavía no hay nada que resumir |

Alertas **graves**: `nan_loss`, `loss_divergence`, `overfitting`, `attention_uniform`, `rank_collapse`
y `grad_explosion`. El resto
(`update_ratio_out_of_range`, `dataloader_bound`, `gpu_memory_high`, `gpu_temp_high`,
`throughput_drop`, `units_off`) son informativas: salen en `problems`, pero no cambian el estado. Las alertas
repetidas del mismo tipo se agrupan en una sola frase. Se cuentan por orden de importancia (`nan_loss`, `attention_uniform`, `rank_collapse`, `overfitting`,
`loss_divergence`, `grad_explosion`). Si el run recorta el gradiente (`training.grad_clip`), los
picos de gradiente pasan a informativos ("Gradient spikes ... (clipped to 1, so harmless)"):
el recorte evita que dañen el entrenamiento.
Del mismo modo, `overfitting` pasa a informativa si la métrica de selección (QWK, F1...) alcanzó
su mejor valor después de que empezara a subir la pérdida de validación: el checkpoint que se guarda
se elige por esa métrica y no se ve afectado ("Val loss rising since epoch N while the selection
metric still improves..."). En PANDA el QWK sigue mejorando 6-9 épocas después del mínimo de la
pérdida ([estudio_capas.md](estudio_capas.md), resultado 5). La alerta sigue siendo `warning` en
el flujo de eventos. Su mensaje lo indica ("The selection metric still reached a new best...")
solo si la nueva mejor época ya ha llegado cuando salta; el veredicto usa la mejor época de todo el
run, así que puede darla por informativa aunque el mensaje no lleve la nota. Con varias alertas de
sobreajuste en el mismo run (se rearman en cuanto la pérdida deja de subir una época), basta una
que no cumpla la condición para que cuente como grave.

## Directorio de inspección

`logs/<env>/<subdir>/inspect_<ts>/`, junto al log del run. **No se versiona** (`.gitignore`):
puede ocupar decenas de MB. Ficheros NumPy comprimidos (`np.savez_compressed`):

**`monitor_set.npz`** (una vez):

| Clave | Forma y tipo | Significado |
|---|---|---|
| `indices` | `(M,)` int64 | Índices de las muestras dentro de la partición de validación |
| `targets` | `(M, C)` uint8 | Etiquetas reales (0/1; *one-hot* en multiclase) |
| `thumbs` | `(M, t, t, 3)` uint8 | Miniaturas para la web (gris replicado a 3 canales; rango por imagen) |
| `panel` | `(P,)` int64 | Posiciones (en `0..M-1`) de las muestras con Grad-CAM |
| `classes` | `(C,)` str | Nombres de las clases |
| `task` | `()` str | `multilabel`, `binary` o `multiclass` |

**`epoch_<EEE>.npz`** (una por época inspeccionada):

| Clave | Forma y tipo | Significado |
|---|---|---|
| `probs` | `(M, C)` float16 | Probabilidades del subconjunto (sigmoide o *softmax* según la tarea) |
| `loss` | `(M,)` float32 | Pérdida por muestra (BCE media por clase o entropía cruzada) |
| `embeddings` | `(M, D)` float16 | Entrada de la última capa lineal (opcional; no en todas las épocas, ver `embeddings_every`) |
| `depth_blocks` | `(L,)` str | Bloques de la red, en orden (con `monitor.depth`) |
| `depth_probs` | `(L, M, C)` float16 | Probabilidades que daría la cabeza tras cada bloque (solo redes de ancho constante, como ViT, DeiT o EVA; las mismas épocas que `embeddings`; [detalle](diseno_bloques.md)) |
| `depth_near` | `(L, M)` float16 | Etiquetas que cada imagen comparte con sus 10 vecinas tras cada bloque, de 0 a 1 |
| `depth_plane` | `(L, M, 2)` float16 | Las imágenes en los dos ejes en los que más se diferencian tras cada bloque, propios de cada bloque y época ([detalle](diseno_laminas.md)) |
| `depth_kept` | `(L,)` float32 | Parte de las diferencias que recogen esos dos ejes, de 0 a 1 |
| `depth_same` | `(L,)` float32 | Parecido (CKA lineal) entre el orden de las imágenes y el de antes de entrenar; falta si no se leyó la red al empezar |
| `cam` | `(P, h, w)` uint8 | Grad-CAM de la clase predicha, normalizado a 0-255 (opcional) |
| `cam_class` | `(P,)` int64 | Clase explicada en cada mapa |
| `val_probs` | `(N, C)` float16 | Probabilidades de toda la validación (si `N×C ≤ full_val_max`) |
| `val_targets` | `(N, C)` uint8 | Etiquetas reales alineadas con `val_probs` |
| `threshold` | `()` float32 | Umbral óptimo de validación de la época (o 0,5) |

**`start.npz`** (una vez, antes del primer paso; no al reanudar un run): `probs`, `embeddings` y los `depth_*` de la red de partida,
salvo `depth_probs`. La web la enseña como «Antes de entrenar». La capa final está recién iniciada, así que sus `probs` son las de una
red que aún no sabe responder; `paravit inspect` la inicia de nuevo, con otra semilla.

**`xray_<EEE>.npz` y `step_<EEE>.npz`** (con `monitor.xray`, una pareja por época inspeccionada):
la muestra seguida bloque a bloque (mapas de tokens, atención por cabeza y *rollout*) y un paso
de entrenamiento módulo a módulo (estadísticos, histogramas, gradientes y tiempos medidos). Las
claves, formas y tipos están en el contrato [`diseno_radiografia.md`](diseno_radiografia.md) (§4.1
y §4.2); la captura es `src/training/xray.py`. Cómo se mide, en corto:

- **Muestra** (`capture_sample`): un *forward* aparte en el contexto de la captura del monitor (eval,
  sin gradiente, mismo *autocast*). La atención se recalcula desde la salida de `qkv` (como la
  entropía), **de una imagen en una**, para no materializar `S × N × N × H`. Solo la `Attention`
  estándar de ViT escribe `attn_*`, `rollout` y `query_index`; Swin y CNN solo los mapas de tokens
  (en la rejilla del primer bloque, repitiendo celdas). `token_change` es NaN donde el bloque cambia
  la forma de su entrada (el primer bloque de cada etapa de ResNet).
- **Paso** (`StepXRay`): *hooks* siempre registrados en cada módulo hoja y en cada bloque, que solo
  trabajan en el batch armado (`step_batch`). Lo escrito en el *batch hook*, que el `Trainer` llama
  tras el optimizador y antes del siguiente `zero_grad`: ahí `.grad` sigue disponible
  (`wgrad_rms`; bajo AMP ya viene sin escalar, y con `grad_clip` tras recortar). `grad_rms`, que se
  mide durante el *backward*, se divide por la escala de AMP como en el monitor de arquitectura.
  El histograma se calcula en el dispositivo (sin sincronizar, equivale a `torch.histc`). Los tiempos
  usan `torch.cuda.Event` (`timer = cuda_event`) o `perf_counter` en CPU (`cpu_wall`); a `block_fwd_ms`
  y `block_bwd_ms` se les resta el tiempo de las propias estadísticas que se calculan dentro del bloque,
  y `step_ms` es el paso entero con ese coste incluido. El fichero añade `blocks` (los nombres a los
  que apunta `block`).

Detalles del paso: con micro-lotes (`micro_batches > 1`) los tiempos y estadísticos son los del
**primer micro-lote**; el batch capturado se desplaza al siguiente que no capture el monitor de
arquitectura (sus SVD inflarían los tiempos; sin ninguno en la época, no hay paso); la atención y el
*rollout* se calculan en float32 sin *autocast*; `units_off` toma el eje de canales del módulo
anterior (`Linear`/`LayerNorm`: último; convolución o normalización por canal: el 1); y los eventos
se leen tras una sincronización explícita, fuera del paso medido. `--xray` activa de verdad el
monitor (`monitor.enabled` efectivo, también para las alertas por batch).

Observar no cambia el entrenamiento (sin números aleatorios, los *hooks* de tensor no devuelven
nada) y cualquier error desactiva la radiografía con un aviso, sin parar el run.

**`groups.npz`** (opcional; lo escribe el monitor cuando el dataset de validación expone un método
`groups()` que devuelve `{variable: vector por muestra}`, también si llega envuelto en `Subset`;
PANDA expone `data_provider`. Si no, la web lo lee si existe, p. ej. escrito a mano). Una clave por
variable de agrupación (sexo, centro, edad...), cada una un vector 1-D de `M` valores **alineado
con `monitor_set.npz`** (la fila `i` es la muestra `i` del subconjunto: el monitor indexa cada
variable con los mismos `indices`):

| Clave | Forma y tipo | Significado |
|---|---|---|
| `<nombre>` (p. ej. `sex`, `age`, `centre`) | `(M,)` cadenas o números | Etiqueta de grupo de cada muestra. Las numéricas con muchos valores distintos (edad) la web las parte en cuantiles; los datos faltantes se codifican como su propio valor (`"NA"`) |

Si alguna variable no tiene exactamente `M` entradas, el fichero se ignora entero (una variable
desalineada daría cifras falsas). Sin `groups.npz` la vista *Subgroups* no aparece.

En DDP, `val_probs` sale de las probabilidades ya reunidas de todos los ranks (el orden no es el
del dataset, pero cada fila está alineada con su `val_targets`; puede haber duplicados del relleno
del `DistributedSampler`).

**Grad-CAM:** ViT/DeiT, sobre la entrada de la atención del último bloque (`norm1`, tokens de
parche sin los de prefijo: con cabeza de token CLS, la salida del último bloque no llega a los
*logits* y su gradiente es cero);
CNN, sobre el último mapa de activación 4D. Se calcula con `torch.autograd.grad` respecto a la
activación, así que no toca los `.grad` de los parámetros. Funciona también con paralelismo de
modelo (los *hooks* van en el último bloque, en la segunda GPU), Swin (NHWC), ConvNeXt y
EfficientNet. Modelos sin capa compatible: sin `cam` (se avisa una vez); si Grad-CAM falla, se
desactiva y el resto de la captura se sigue guardando.

El monitor necesita el flujo de eventos: con `--trace off` no se activa (y se avisa). Las
`probs` del subconjunto se calculan con la misma precisión (autocast) que la validación. El
monitor de capas registra un *batch hook*, así que el `Trainer` calcula sus métricas por batch en
cada paso (trabajo pequeño en CPU; no cambia ningún número).

## Completar un run ya terminado (`paravit inspect`)

Un run entrenado sin `--monitor`, o antes de que existiera la lectura por bloques, puede completarse con los pesos que
guardó, sin volver a entrenar: `paravit inspect <id>`, o el botón **Calcularlo** de *Dentro del modelo* y de *Errores*.

| El run | Qué se añade | Qué se comprueba antes de escribir |
|---|---|---|
| Sin monitor | `inspect_<ts>/` con `monitor_set.npz` y la época de los pesos, con toda la validación | La AUC, el F1, la exactitud y el QWK (los que haya) son los del checkpoint, con 0,005 de margen |
| Con monitor, sin algún `depth_*` | Los `depth_*` que falten, en la época de los pesos | 16 imágenes repartidas tienen la misma etiqueta y miniatura, y las probabilidades se separan de las guardadas menos de 0,01 de media |

- **Siempre es una sola época**, la de los pesos (`best.pt`, si no `last.pt`): la del run cuyas métricas de validación son
  las del checkpoint, porque en un run reanudado este lleva otra cuenta. Las alertas, las estadísticas por capa, la
  radiografía y la red en 3D se miden durante el entrenamiento: no se pueden recuperar.
- **Antes de entrenar** (`start.npz`): se añade también si el run partió de los pesos preentrenados de timm y esos pesos están en la
  máquina. No se descarga nada. Sin ella no se sabe cuánto ha cambiado cada bloque. Si esos pesos llegan más tarde a la máquina,
  se puede repetir la orden: añade solo lo que falta.
- Si la comprobación falla, o el run no ha terminado, no se escribe nada y se dice por qué. La carpeta nueva
  aparece entera, de una vez.
- `after.json` (`epoch`, `added`, `date`) deja escrito qué se añadió después; `added` es `["all"]` si fue todo. La web lo
  dice en la página. *Errores* sigue enseñando las demás épocas, y la evolución por clase, si el run tiene los CSV de
  `--layers confusion`.
- El botón usa la primera GPU libre, o la CPU si la máquina no tiene, y no arranca mientras otro trabajo ocupe la GPU. La
  orden no lo mira: con la GPU ocupada, `--device cpu`.

**Medido el 25/12/2026** (RTX 3060 Ti): de 6 a 22 s por run en MedMNIST, PANDA y un subconjunto de BigEarthNet; unos
4 minutos con toda la validación de BigEarthNet y ViT-B. Las probabilidades recalculadas se separan de las
guardadas 0,000 en la GPU y entre 0,0001 y 0,0044 en la CPU; las de los mismos pesos frente a otra época del run, 0,013 o
más. De ahí sale el margen de 0,01.

Código: `scripts/inspect_run.py`, `src/training/afterwards.py`, `src/jobs/inspections.py` (el trabajo que lanza la web) y
`src/api/inspection_routes.py`.

## Análisis en la web (`src/analysis/`, puro: NumPy, sin torch)

| Función | Devuelve |
|---|---|
| `roc_curve(scores, target)` / `pr_curve(scores, target)` | Puntos de la curva y AUC / AP, por clase |
| `per_class_curves(probs, targets)` | ROC y PR de cada clase + macro y micro |
| `threshold_sweep(probs, targets, task)` | F1, precisión, recall, sensibilidad y especificidad frente al umbral |
| `calibration(probs, targets, task, bins=15)` | ECE, MCE, Brier y diagrama de fiabilidad (top-label en multiclase; por etiqueta agregada en multi-etiqueta) |
| `confusion(probs, targets, task, threshold)` | Matriz de confusión e índices de las muestras de cada celda |
| `cartography(prob_true_by_epoch, correct_by_epoch)` | Confianza, variabilidad y corrección por muestra; regiones fácil / ambigua / difícil (Swayamdipta et al., 2020) |
| `prob_of_true(probs, targets, task)` / `sample_correct(probs, targets, task)` | Probabilidad de la verdad y acierto por muestra: entradas de `cartography` (acierto multi-etiqueta = coincidencia exacta) |
| `load_monitor_set(dir)` / `list_epochs(dir)` / `load_epoch(dir, epoch)` | Lector de este directorio (`src/analysis/io.py`) |
| `flips(probs_prev, probs_curr, targets, task)` | Muestras que pasan de acierto a fallo y al revés entre épocas |
| `project_2d(embeddings, method="pca")` | Proyección 2D (PCA siempre; UMAP si `umap-learn` está instalado) |
| `worst_errors(probs, targets, loss, task, k)` | Las *k* muestras con mayor pérdida y sus etiquetas |
| `load_groups(dir, n=None)` | Lee el `groups.npz` opcional (`None` si no existe; `ValueError` si una variable no tiene `n` entradas) |
| `clinical_cutoffs(probs, targets, class_names)` | Tareas ordinales: para cada corte «grado ≥ k» (puntuación `P(grado ≥ k)`, regla `argmax ≥ k`), sensibilidad, especificidad, VPP, VPN y AUC |
| `group_summary(probs, targets, task, groups, threshold, ordinal)` | `n`, exactitud, F1 macro, AUC macro (y QWK si es ordinal) de cada valor de cada variable de grupo |
| `save_predictions(...)` / `load_predictions(path)` | Escribe y lee el `.npz` de predicciones en test (ver abajo) |

### Predicciones en test (`--save-predictions`)

`paravit.py eval ... --save-predictions RUTA.npz` (o `scripts/eval.py`) guarda, en el
orden del split evaluado, lo necesario para rehacer cualquier análisis sin volver a inferir:

| Clave | Forma y tipo | Significado |
|---|---|---|
| `probs` | `(N, C)` float32 | Probabilidades (sigmoide o *softmax* según la tarea) |
| `targets` | `(N, C)` uint8 | Etiquetas duras alineadas con `probs` |
| `threshold` | `()` float32 | Umbral de decisión usado (0,5 si la tarea no lo busca) |
| `classes` | `(C,)` cadenas | Nombres de clase, en el orden de las columnas |
| `task` | `()` cadena | `multilabel`, `binary` o `multiclass` |
| `ordinal` | `()` bool | Clases ordenadas (columnas = grados crecientes) |
| `group__<nombre>` | `(N,)` cadenas o números | Variables de grupo, solo si el dataset expone `groups()` (PANDA: `data_provider`) |

`src.analysis.io.load_predictions(path)` lo lee (`Predictions`). Con `--max-batches` el fichero
contiene solo las muestras evaluadas.

**Dónde vive para que la web lo vea.** La web (pestaña *Errors* de *Run*) busca `test_preds_<ts>.npz` en la carpeta de
logs del run (`logs/<output.env>/<run_subdir>/`), con el mismo sello `DDMMYYYY_HHMMSS` que
`train_<ts>.log`. Basta `--save-predictions` **sin ruta** (en `paravit.py eval`,
`--save-predictions-auto`). `eval` lo deduce como el *builder*: la carpeta del checkpoint es
`<checkpoint.dir>/<run_subdir>/<sello>/{best,last}.pt`, así que el sello es el nombre de esa carpeta
y la de logs es `logs/<output.env>/<run_subdir>` (con `checkpoint.dir` y `output.env` de la
config, no por sustitución de texto). Con la estructura antigua (`checkpoint_epoch_NNN.pt` en una
carpeta compartida) el sello es el del último `train_<ts>.log`, `train_deep_<ts>.log` o
`events_<ts>.jsonl` anterior a la fecha del checkpoint; si hay varios runs posibles o ninguno es
anterior (p. ej. copiado con `scp`), `eval` avisa por consola con el sello elegido. Si no puede
deducir la carpeta, guarda en `logs/` con el sello de la evaluación. Con `--save-predictions
RUTA.npz` guarda donde se le diga, pero la web solo lo encuentra si nombre y carpeta siguen la
convención.

Clave opcional `threshold_source` (`()` cadena: `checkpoint`, `val` o `test`, según
`--threshold-from`; ausente en ficheros antiguos y si la tarea no tiene umbral): la web la muestra
en *Clinical* y *Curves* y avisa cuando vale `test` (umbral elegido sobre el propio test: optimista).

### Estadística para publicación

Lo que ninguna herramienta general del [inventario](research/inventario_herramientas_observabilidad.md)
trae (secciones 3 y 4): intervalos de confianza en todas las métricas, calibración completa y
rendimiento por subgrupo (TRIPOD+AI, ítem 23a). Todo NumPy, sin dependencias nuevas.

| Función | Devuelve |
|---|---|
| `bootstrap_ci(metric_fn, probs, targets, n_boot=1000, alpha=0.05, seed=0, stratified=True)` | Intervalo percentil (Efron 1979) de cualquier `metric_fn(probs, targets) -> float`: `estimate`, `ci=(lo, hi)`, `n_boot` válidas, `n_degenerate` descartadas (métrica no finita, p. ej. AUC con una sola clase) y la distribución. Remuestreo por muestra, estratificado por clase en binaria y multiclase |
| `metrics_with_ci(probs, targets, task, threshold=0.5, n_boot=1000, ..., metrics=None)` | `estimate` e IC95 de AUC y AP (macro), F1, sensibilidad, especificidad (macro, al umbral), exactitud, ECE y Brier. Ruta vectorizada por pesos: 1000 remuestras de 10 000 × 10 en ~3 s en un núcleo; coincide remuestra a remuestra con las funciones del paquete |
| `calibration_curve_stats(probs, targets, task)` | Pendiente e intercepto de calibración (regresión logística de `y` sobre `logit(p)`, Newton/IRLS; Cox 1958, Van Calster et al. 2019) con error estándar, más el intercepto con pendiente fija a 1 (`intercept_citl`) y el ajuste por clase. Multiclase: top-label; multi-etiqueta: por elemento |
| `per_class_calibration(probs, targets, task, bins=15)` | ECE, MCE y Brier de la probabilidad de cada clase (SCE de Nixon et al. 2019) y su diagrama de fiabilidad por clase |
| `adaptive_ece(probs, targets, task, bins=15, classwise=False)` | ECE con bins de igual masa (Nixon et al. 2019); `classwise=True` da el ACE por clase |
| `operating_point(probs, targets, task, threshold, prevalence=None)` | Conteos, sensibilidad, especificidad, VPP y VPN por clase a un umbral fijo; la prevalencia por defecto es la observada |
| `threshold_for_sensitivity(probs, targets, task, target=0.90)` / `youden_threshold(...)` | Por clase, el umbral más alto que alcanza la sensibilidad objetivo (o que maximiza J de Youden, 1950) y la especificidad, VPP y VPN resultantes. El umbral cae entre dos puntuaciones distintas: vale igual con `>` y `>=` |
| `operating_points(probs, targets, task, threshold, sensitivities=(0.90, 0.95))` | Los tres criterios en una llamada |
| `predictive_values(sensitivity, specificity, prevalence)` | VPP y VPN por Bayes para otra prevalencia (Altman y Bland, 1994) |
| `subgroup_metrics(probs, targets, task, groups, threshold=0.5, min_size=20, n_boot=0)` | AUC, F1, sensibilidad, especificidad, ECE y `n` por valor de `groups` (sexo, centro, edad en tramos...), IC bootstrap opcional, `overall` y brecha máx-mín. Los grupos con menos de `min_size` muestras se marcan (`small`), no llevan IC y quedan fuera de la brecha |

Decisiones de método:
- El IC es el **percentil** simple: es optimista con pocas decenas de muestras o con una métrica
  pegada a su límite (AUC ≈ 1). Con multi-etiqueta se remuestrea la muestra completa (no hay una
  clase única por muestra para estratificar).
- Una remuestra es *degenerada* si la métrica no es finita; solo puede ocurrir en AUC/AP (ninguna
  clase conserva positivos y negativos). Se descarta y se cuenta.
- La ECE de `calibration` mide la confianza de la etiqueta predicha; la de `per_class_calibration`,
  la fiabilidad de la probabilidad de cada clase, que es lo que necesita una clase rara. Ambas
  conviven, no se sustituyen.
- La brecha por subgrupo es descriptiva (diferencia de estimaciones puntuales): para decir si
  supera el ruido hay que mirar los intervalos.
- Los umbrales de punto de operación deben fijarse en validación y aplicarse a test.

### Vistas clínicas (pestaña Errors de la página Run)

La web usa estas funciones en cuatro sitios (`src/views/inspector_stats.py` reúne los helpers puros):

- **ROC and PR:** AUC, AP, F1, sensibilidad, especificidad y exactitud macro con IC95 (`metrics_with_ci`),
  y opcionalmente IC por clase (un *bootstrap* por columna; en multiclase solo AUC y AP). Control de
  remuestras (200 / 1000 / 2000), semilla fija 0, resultados cacheados por (fichero, mtime,
  ajustes). Cada intervalo lleva la nota «95% CI, percentile bootstrap, n=…».
- **Clinical:** punto de operación de una clase (uno contra el resto en multiclase, sobre su
  probabilidad): umbral manual, el óptimo de validación del run (`threshold` del `.npz`),
  sensibilidad objetivo (0,80 / 0,90 / 0,95 / 0,99) o Youden. Muestra sensibilidad, especificidad,
  VPP, VPN, F1 y exactitud con IC, la matriz 2×2 y la ROC con el punto marcado. La prevalencia de
  VPP/VPN es la observada o la que indique el usuario (Bayes; con prevalencia impuesta el remuestreo
  se estratifica por etiqueta). Los IC son *condicionales al umbral*: si este se eligió con los
  mismos datos (sensibilidad objetivo, Youden) no recogen la incertidumbre de esa elección.
- **Calibration:** pendiente e intercepto (CITL) con interpretación (pendiente < 1 = sobreconfianza,
  > 1 = infraconfianza; se compara con 1 usando el IC de Wald), ECE adaptativa, ECE por clase (tabla
  con MCE, Brier, ACE, pendiente e intercepto por clase) y la pendiente en la evolución por época.
- **Subgroups:** solo si existe `groups.npz`. Métricas por grupo con IC opcional y brecha máx-mín;
  se calculan sobre el subconjunto monitorizado (el que tiene los grupos alineados), así que los
  grupos pequeños son ruidosos (`min_size` los marca y los excluye de la brecha).
- **Fuente de datos (validación o test):** si el run tiene `test_preds_<ts>.npz`, la pestaña
  *Errors* ofrece «Validation» (el monitor) o «Test» (`eval`). En test funcionan *ROC and PR*,
  *Clinical*, *Calibration* y *Subgroups* (las variables `group__*` del `.npz`), con los mismos cálculos de
  `src/analysis/` sobre `probs` y `targets`; el umbral por defecto es el guardado por `eval`. En
  tareas ordinales, *Clinical* añade la tabla de cortes «grado ≥ k» (`clinical_cutoffs`). No hay
  *Samples* ni *Misclassified* (necesitan miniaturas y pérdida por muestra), y *Dynamics*,
  *Embeddings* y *Grad-CAM* están en otra pestaña y solo leen el monitor, ni evolución por época
  (una sola evaluación). Un run necesita su `train_<ts>.log` para aparecer en la web. La web solo abre ficheros dentro de `logs/` y
  carga el `.npz` con `allow_pickle=False`.
- **Alerts** (pestaña *Details*): lista cronológica y filtrable de los eventos `alert`. El resumen
  de la página *Run* da una frase por código de alerta (`group_alerts`, las tres primeras), y el
  veredicto solo cambia de estado con las graves (ver `src/analysis/verdict.py`).
- **Layers:** si el run trae histogramas de gradientes (`kind: "gradients"`) aparece un selector
  Weights / Gradients.
