# Flujo de eventos del entrenamiento (`events_*.jsonl`)

Cada run escribe, además del log de texto y los CSV de siempre, un **flujo de eventos**
estructurado: un fichero JSON Lines con una línea por cosa que ocurre (empieza el run, termina
una época, para, falla…). Es la fuente estructurada del run para la vista en vivo de la web, el
análisis por muestra y las medidas del predictor. Motivación y alternativas en la
[auditoría de observabilidad](roadmap.md#auditoría-de-observabilidad-25102026).

## Fichero

- Ruta: `logs/<env>/<subdir>/events_<DDMMYYYY_HHMMSS>.jsonl`, junto al `train_*.log` del mismo
  run y con el mismo sello de tiempo (`<subdir>` es `mode/model` o `dataset/mode/model`).
- Lo escribe **solo el rank 0**. Una línea JSON por evento, con *flush* tras cada línea para
  que se pueda leer mientras el run sigue en marcha.
- Quien lo lea debe descartar una **última línea incompleta** (puede estar a medio escribir) y
  volver a leerla en la siguiente pasada.
- Un día después de terminar el run se guarda comprimido, `events_<sello>.jsonl.gz`, con el mismo
  contenido (`paravit compact`, [`src/log_storage.py`](../src/log_storage.py)). Un lector nuevo busca los
  ficheros con `event_files` y los abre con `open_events`, que aceptan las dos formas.
- Se escribe siempre que `--trace` no sea `off`, igual que `epoch_metrics_*.csv`.

## Campos comunes

Todas las líneas llevan:

| Campo | Tipo | Significado |
|---|---|---|
| `v` | int | Versión del esquema (ahora `1`) |
| `type` | str | Tipo de evento (tabla siguiente) |
| `time` | float | Momento del evento, en segundos Unix |

**Compatibilidad hacia delante:** un lector ignora, sin fallar, los tipos que no conoce y las
líneas con `v` mayor que la suya. Añadir campos o tipos nuevos no cambia la versión; quitar o
cambiar el significado de un campo sí.

## Tipos de evento (v1)

| `type` | Campos | Cuándo |
|---|---|---|
| `run_start` | `run_id` (el sello), `dataset`, `task` (`multilabel`/`binary`/`multiclass`), `classes`, `model`, `mode` (`single`/`ddp`/`ddp_hetero`/`model_parallel`, como la carpeta de `logs/`), `world_size`, `epochs` (planificadas), `ordinal` (clases ordenadas; solo si la ficha lo dice), `select_metric` (`f1`/`f1_optimal`/`auc`/`qwk`), `config` (YAML efectivo: con `--model`, `model.name` es el modelo realmente entrenado; con las rutas anonimizadas: `<data_root:NOMBRE>/resto` o `<abs>/nombre`), `job_id` (solo si el run lo lanzó `paravit train --detach`: el id del job, de la variable `PARAVIT_JOB_ID`; ausente en cualquier otro caso), `env` (`host`, la etiqueta `output.env`, no el nombre de la máquina; `python`, `torch`, `timm`, `git_commit` o `null`, `git_dirty`, `devices`) | Al empezar `fit()` |
| `epoch_start` | `epoch`, `epochs` | Al empezar cada época |
| `batch` | `epoch` (la del bucle, como en `epoch_start`, también tras `--resume`), `batch`, `n_batches`, `metrics` (`batch_loss`, `running_loss`, `lr`, `batch_f1`, `batch_acc`, `data_time_s`, `step_time_s`, `samples_per_s`, y el [desglose del paso](#desglose-del-paso): `prep_time_s`, `fwd_time_s`, `bwd_time_s`, `opt_time_s`, `other_time_s`…) | Cada `log_batch_every` batches, si está activo el monitor de batches |
| `epoch_end` | `epoch`, `epochs`, `train` (métricas), `val` (`loss`, `f1`, `accuracy`, `precision`, `recall`, `auc` y, si la tarea busca umbral, `optimal_threshold` y `f1_at_optimal_threshold`), `epoch_time_s`, `best`, `is_best` | Al terminar cada época |
| `early_stop` | `epoch`, `best`, `reason` (`time_budget`/`energy_budget`; no está si fue la paciencia) | Si el run para antes de su última época: parada temprana o presupuesto agotado |
| `heartbeat` | `epoch` (en curso o `null`), `elapsed_s` | Cada 30 s mientras el run está vivo, desde un hilo aparte: no añade trabajo al bucle |
| `run_end` | `status` (`completed`/`early_stopped`/`failed`/`interrupted`), `epochs_run`, `best`, `total_time_s`, `error` (si falló o se interrumpió) | Al terminar `fit()`, también si lanza una excepción; `interrupted` es Ctrl-C o `SystemExit` |

Un run sin `run_end` cuyo fichero lleva varios minutos sin cambiar se considera **parado**
(proceso muerto o máquina caída). Gracias al `heartbeat`, un run vivo escribe al menos cada 30 s
aunque una época dure una hora. `best` es `null` mientras no ha terminado ninguna época.

Escribir eventos nunca detiene el entrenamiento: un error de escritura (disco lleno, NFS caído)
se convierte en un aviso.

### Desglose del paso

`data_time_s` es la espera del DataLoader, `step_time_s` el resto del paso y `samples_per_s` las
muestras del batch / (`data_time_s` + `step_time_s`). Con el desglose, cinco claves más en
`batch.metrics`, en segundos, suman `step_time_s` (`other` tiene suelo en 0 si el redondeo la
dejara negativa):

| Clave | Qué incluye |
|---|---|
| `prep_time_s` | Desde que el batch está en mano hasta justo antes del *forward*: copia a la GPU, mixup, suavizado de etiquetas |
| `fwd_time_s` | *Forward* y pérdida |
| `bwd_time_s` | *Backward*. En DDP/FSDP incluye la sincronización de gradientes que no se solapa con el cálculo |
| `opt_time_s` | Recorte del gradiente, paso del optimizador y *scaler*; 0 en los micro-lotes que no cierran un grupo de acumulación |
| `other_time_s` | `step_time_s` menos las cuatro anteriores (lecturas de métricas, `.item()`, `.cpu()`, sobrecarga del *host*) |

Cada marca se cierra al acabar su fase. En CUDA son tiempos de GPU medidos con `torch.cuda.Event`
en el *stream* actual (sin sincronizar: el `loss.item()` posterior ya espera); en CPU,
`perf_counter`. Solo se miden con algún *batch hook* (monitor de batches o `--monitor`); sin él no hay
coste. Existen solo en el bucle común de `Trainer` (`single`, `ddp`, `fsdp`, paralelismo de modelo
con una GPU); no en el heterogéneo, en `--trace deep` con `batch-table`, ni con varias GPU en el
proceso (las marcas irían en el *stream* de una sola), ni en runs anteriores. El CSV de batches
(`batch_metrics_*.csv`) conserva sus columnas fijas y no las incluye.

### Ejemplo

```json
{"v": 1, "type": "run_start", "time": 1761400000.0, "run_id": "25102026_120000", "dataset": "medmnist_derma", "task": "multiclass", "classes": ["..."], "model": "vit_tiny_patch16_224", "mode": "single", "world_size": 1, "epochs": 15, "select_metric": "auc", "config": {"...": "..."}, "env": {"host": "local", "python": "3.12.3", "torch": "2.9.0", "timm": "1.0.20", "git_commit": "aee08bf", "git_dirty": false, "devices": ["NVIDIA GeForce RTX 3060 Ti"]}}
{"v": 1, "type": "epoch_start", "time": 1761400001.2, "epoch": 1, "epochs": 15}
{"v": 1, "type": "epoch_end", "time": 1761400061.9, "epoch": 1, "epochs": 15, "train": {"loss": 0.81, "f1": 0.42, "accuracy": 0.70}, "val": {"loss": 0.74, "f1": 0.47, "accuracy": 0.73, "precision": 0.55, "recall": 0.45, "auc": 0.90}, "epoch_time_s": 60.7, "best": 0.90, "is_best": true}
{"v": 1, "type": "run_end", "time": 1761400950.0, "status": "completed", "epochs_run": 15, "best": 0.93, "total_time_s": 950.0}
```

`env.git_dirty` es `true` si al empezar había cambios sin commitear en el código versionado (`src`,
`scripts`, `configs`, `paravit.py`, `pyproject.toml`, `uv.lock`, `frontend/src`; no cuentan docs ni
logs): `git --no-optional-locks status --porcelain --untracked-files=no -- <rutas>`, con *timeout* de
5 s y solo en el rank 0. Ese run puede no corresponder a `git_commit`. Es `null` si no hay git o la
orden falla, y no aparece en los runs anteriores (campo opcional: no cambia la versión del esquema).
La web lo muestra junto al commit.

`train` incluye, solo con CUDA, la memoria máxima de GPU de la época (en MB, desde
`torch.cuda.reset_peak_memory_stats` al empezar hasta `max_memory_allocated`/`max_memory_reserved`
al acabar): `gpu_peak_alloc_mb` y `gpu_peak_reserved_mb`. En estrategias de un dispositivo por
proceso (`single`, `ddp`) es el del rank que escribe los eventos (rank 0); en `model_parallel` y
`pipeline` es el máximo de las dos GPU y se añaden las listas `gpu_peak_alloc_mb_per_device` y
`gpu_peak_reserved_mb_per_device`. En CPU no aparecen. Son campos opcionales: no cambian la versión
del esquema.

## Tipos ampliados

Los eventos de sistema, rendimiento por batch, monitor de predicciones y capas (`system`,
`monitor_start`, `inspection`, `xray`, `flow`, `layers`, `histograms`, `architecture`, `activations`, con `eff_rank` y `eff_rank_frac`, el rango efectivo de la salida de cada bloque), las alertas (`alert`) y los datos por época que referencian se
describen en [inspeccion.md](inspeccion.md). Previstos para la fase 4: `io` / `power` (medidas del
predictor).

## Evento `alert`

Lo emiten las reglas de salud del entrenamiento y las resume la página *Run* y las lista la
vista *Alerts* (pestaña *Details*): `{"type": "alert", "level": "warning"|"critical", "code": str, "message": str,
"epoch": int|null, "batch": int|null, "value": float|null, "threshold": float|null, "group":
str|null}`. Códigos: `nan_loss` (el único `critical`), `loss_divergence`, `overfitting`,
`grad_explosion`, `update_ratio_out_of_range`, `dataloader_bound`, `gpu_memory_high`,
`gpu_temp_high`, `throughput_drop`, `attention_uniform`, `rank_collapse`, `units_off`. `group` es el nombre de la capa, `gpu<N>` o `train`/`val`;
`value` es `null` si no es finito. Una alerta por (`code`, `group`). Los lectores antiguos la
ignoran (tipo desconocido).

## Manifiesto del run (`run_<DDMMYYYY_HHMMSS>.json`)

El flujo de eventos pesa decenas de MB y el *pre-commit* rechaza ficheros de más de 2 MB, así que
normalmente **no se sube al repositorio**. Para que la web sepa de qué va cada run aunque solo
tenga el log, cada entrenamiento escribe también un **manifiesto**: un JSON pequeño (unos KB)
junto al `train_*.log`, con el mismo sello. Lo escribe el mismo observador que los eventos
(`JsonlEventSink`), **solo el rank 0**, al empezar `fit()` y de forma atómica (fichero temporal y
renombrado); un error al escribirlo es un aviso, nunca detiene el entrenamiento. Se escribe en
las mismas condiciones que los eventos (`--trace` distinto de `off`).

| Campo | Significado |
|---|---|
| `v`, `type` | Versión del esquema (`1`) y `"run_manifest"` |
| `source` | De dónde sale: `training` (lo escribió el propio run), `events` (reconstruido de `events_*.jsonl`) o `log` (de la línea `Configuración:` del log) |
| `run_id`, `dataset`, `task`, `ordinal`, `classes`, `model`, `mode`, `world_size`, `select_metric`, `config`, `env`, `epochs` | Los mismos que en `run_start` |
| `job_id` | Id del job que lo lanzó (`paravit train --detach`); solo si existe `PARAVIT_JOB_ID`. Con él `src/jobs` asocia el job con su run |
| `command` | Línea de comandos del entrenamiento (script y argumentos; solo si lo escribió el propio run) |
| `n_train`, `n_val` | Tamaños de las particiones; solo en los reconstruidos del log, que es lo único que los registra |

Un campo que el run no registró no aparece: no se inventa. La web lee los metadatos del run
(dataset, tarea, métrica principal, pérdida, semilla, hospital, color, resolución) del manifiesto;
si no lo hay, del `run_start` de los eventos; y si tampoco, de la línea `Configuración:` del log
(semilla, pérdida, precisión, lote, lr, épocas y tamaños), completando con la carpeta
(`env/[dataset/]modo/modelo`). Cada fuente solo rellena lo que le falta a la anterior.

Para los runs anteriores al manifiesto:

```bash
python scripts/backfill_run_manifests.py                              # logs/ de este repo
python scripts/backfill_run_manifests.py --events-from /otra/copia/logs   # con los eventos de otra copia
```

Por cada `train_*.log` sin manifiesto lo genera de sus eventos (completo) o, si no los hay, de la
línea `Configuración:` y de la carpeta, más la tarea y las clases de la ficha del dataset si está
registrado. `--force` sobrescribe y `--dry-run` solo cuenta.

### Clave `spec` del evento `architecture`

Descripción formal de la red, leída de los módulos instanciados (`src/models/arch_spec.py`), que
la web dibuja como la figura del artículo de su familia. Se emite junto con el resto del evento,
una vez, sin ningún *forward* propio (usa las formas que el monitor midió en el batch capturado).
Si construirla falla, el evento sale sin `spec` y la web cae a la tabla de `nodes`.

- `version`, `family` (`vit`, `swin`, `swinv2`, `convnext`, `resnet`, `efficientnet`, `other`),
  `model`, `reference`, `img_size`, `in_chans`, `params`, `measured` (si hay formas de salida).
- `nodes`: el flujo principal; cada uno con `key`, `kind`, `title`, `lines`, `shape` (`{h, w, c}`
  o `{n, c}`), `params`, `repeat` (la pila "× L"), `ids` (los ids de módulo del evento
  `architecture` que agrupa, para colorear con las métricas), `cells` (un id por bloque de la
  pila) y `meta` (cifras propias de la familia: cabezas, ventana, desplazamientos, kernel…).
- `detail`: el bloque, como columnas de operaciones (`op`, `label`, `sub`, `ids`) y conexiones
  residuales `skips` (`[origen, destino]`, con -1 para la entrada del bloque).
- `table`: filas `{stage, operator, shape, blocks, params, ids}` de la tabla por etapas.
- `extra`: resumen de la familia (profundidad, cabezas, anchuras, expansión…). Para una familia
  desconocida, `nodes` va vacío, `detail` es `null` y `table` lista los módulos de primer nivel.
