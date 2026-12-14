# ParaViT-Lab — Guía de uso

Manual de referencia del sistema por línea de órdenes. Complementa a la guía con capturas de la
memoria del TFG: aquí el foco son los comandos, las configuraciones y la resolución de problemas.

Índice:

1. [Instalación](#1-instalación)
2. [El conjunto de datos (opcional)](#2-el-conjunto-de-datos-opcional)
3. [El CLI `paravit`](#3-el-cli-paravit)
4. [Los ficheros de configuración](#4-los-ficheros-de-configuración)
5. [Las cuatro estrategias de entrenamiento](#5-las-cuatro-estrategias-de-entrenamiento)
6. [Artefactos: qué produce un entrenamiento](#6-artefactos-qué-produce-un-entrenamiento)
7. [El panel web](#7-el-panel-web)
8. [Un flujo de trabajo completo](#8-un-flujo-de-trabajo-completo)
9. [Las pruebas](#9-las-pruebas)
10. [Solución de problemas](#10-solución-de-problemas)

---

## 1. Instalación

Requisitos: `git` y [`uv`](https://docs.astral.sh/uv/) (instala la versión de Python necesaria de
forma automática).

```bash
# Instalar uv si no está presente (Linux/macOS)
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/alerguezrojas/tfg-distributed-transformers.git
cd tfg-distributed-transformers
uv sync
```

No hace falta GPU ni dataset para explorar el proyecto: el estimador analítico calcula con fórmulas
y el panel web lee los resultados reales ya incluidos en `logs/`. La GPU (NVIDIA) solo es necesaria
para entrenar o ejecutar el benchmark, y el dataset solo para entrenar o evaluar.

> **Nota (GPU con driver antiguo):** `uv sync` instala la build de PyTorch más reciente. Si el
> driver de la máquina no la soporta (por ejemplo CUDA 12.0 con driver 525), reinstalar con la
> variante adecuada: `uv pip install torch torchvision --index-url
> https://download.pytorch.org/whl/cu118 --force-reinstall`.

## 2. El conjunto de datos (opcional)

BigEarthNet-S2 v2.0 (549 488 recortes de Sentinel-2, 19 clases multietiqueta) se publica en Zenodo.
Descarga y extracción (63 GB comprimido, ~120 GB extraído; requiere `zstd`):

```bash
wget -c "https://zenodo.org/records/10891137/files/BigEarthNet-S2.tar.zst?download=1" \
     -O BigEarthNet-S2.tar.zst
wget -c "https://zenodo.org/records/10891137/files/metadata.parquet?download=1" \
     -O metadata.parquet
tar --use-compress-program=zstd -xf BigEarthNet-S2.tar.zst
```

Después, apuntar las claves `data.root` (directorio extraído) y `data.metadata` (el
`metadata.parquet`) del fichero de configuración que se vaya a usar.

Para trabajar en plataformas con límite de almacenamiento (Kaggle admite 20 GB por dataset),
`scripts/export_kaggle_subset.py` exporta un subconjunto autocontenido y reproducible (5 000
imágenes de entrenamiento y 1 500 de validación, semilla fija).

## 3. El CLI `paravit`

Punto de entrada único: `uv run paravit.py <comando>` (el antiguo `tfg.py` sigue funcionando como
alias). `--help` funciona en cada subcomando.

![Ayuda de ParaViT-CLI](img/term_help.png)

| Comando | Qué hace | ¿Necesita GPU? |
|---|---|---|
| `menu` | Menú interactivo: pregunta la acción y los parámetros paso a paso | — |

![Menú interactivo](img/term_menu.png)
| `estimate` | Predicción **analítica** de tiempo, memoria, energía, coste y F1 (solo fórmulas) | No |
| `benchmark` | Medición **empírica** en la máquina: throughput real, VRAM, I/O, escalado DDP | Sí |
| `train` | Entrenamiento con la estrategia elegida | Sí |
| `eval` | Evaluación de un checkpoint (o de un conjunto de ellos) sobre el split de test (o val) | Sí |
| `predict` | Clasifica imágenes sueltas (o carpetas) con un checkpoint entrenado | Sí (o CPU, más lento) |
| `compare-preds` | Compara dos grupos de runs (p. ej. 3 semillas) desde sus predicciones de test: media ± desviación, conjunto y bootstrap pareado | No |
| `select-ensemble` | Elige un conjunto de runs solo con validación y lo evalúa una vez en test | No |
| `runs` | Tabla de todos los entrenamientos registrados con su mejor F1 | No |
| `report` | Informe HTML autocontenido de un run (métricas con IC, calibración, TRIPOD+AI) | No |
| `health` | Informe de salud de un run en texto o JSON (estado, veredicto, alertas con su prueba); código de salida 2 si hay alertas críticas | No |
| `dashboard` | Abre el panel web en `http://localhost:8501` | No |

### `estimate` — predecir sin entrenar

```bash
uv run paravit.py estimate --model vit_base_patch16_224 --gpu "Tesla T4" \
    --strategy ddp --n-gpus 2 --precision amp
```

Devuelve el titular (s/época, aceleración, VRAM, energía, cuello de botella) y las tablas con las
fórmulas de tiempo `max(cómputo, I/O) + sincronización`, memoria, energía, calidad esperada,
escalado de 1 a 8 GPU y coste en proveedores de nube. Estrategias: `single`, `ddp`,
`model_parallel`, `heterogeneous`. La derivación completa del modelo está en
[`docs/performance_model.md`](performance_model.md).

`--model` acepta cualquier modelo de timm. Los seis de la tabla del predictor están calibrados;
el resto se perfila automáticamente (parámetros y FLOPs medidos sin GPU) y su memoria de
activaciones se estima por regla, sin calibrar, lo que se indica en la salida. Para esos modelos
se pueden ajustar `--in-chans`, `--num-classes` e `--img-size`.

![Salida de paravit estimate](img/term_estimate.png)

### `benchmark` — medir la máquina real

```bash
uv run paravit.py benchmark --batch-sizes 32,64 --epochs 15
uv run paravit.py benchmark --model resnet50 --batch-sizes 32,64
```

Usa datos sintéticos (no necesita el dataset para medir) y genera un informe de texto y un CSV en
`logs/<entorno>/benchmark/`, que el panel web muestra en *Predictor → Benchmark*. Con
`--convergence-study` añade un estudio de convergencia con datos reales (requiere el dataset).

Con `--config` usa el dataset (`data.name`) y la resolución (`model.img_size`) de esa config. Los
tiempos por época usan el tamaño de sus splits, leído de la partición del dataset; si no está en
disco, se indican con `--train-size` y `--val-size`. El perfil de I/O de parches `*.tif` y la
predicción empírica de F1 solo existen para BigEarthNet: con otro dataset el informe dice que no
hay prior calibrado.

### `train` — entrenar

```bash
# Una GPU, config por defecto
uv run paravit.py train --strategy single --config configs/train.yaml

# Con precisión mixta e instrumentación (decoradores)
uv run paravit.py train --strategy single --config configs/train.yaml \
    --precision amp --layers confusion,batch-monitor --fn energy,timing

# Ver el comando final sin ejecutarlo (útil para copiarlo en una máquina remota)
uv run paravit.py train --strategy ddp --config configs/train_demo_ddp.yaml --dry-run
```

Opciones principales:

| Opción | Valores | Efecto |
|---|---|---|
| `--strategy` | `single` · `ddp` · `fsdp` · `model_parallel` · `pipeline` · `heterogeneous` | Estrategia de distribución (también vale `model-parallel`); las distribuidas se lanzan solas con `torchrun` |
| `--micro-batches` | entero (por defecto 4) | Solo `pipeline` (GPipe): en cuántos micro-lotes se parte cada lote para que las dos GPU trabajen a la vez |
| `--config` | fichero YAML | Rutas, modelo, lote, épocas, regularización (sección 4) |
| `--model` | id de timm | Sustituye el modelo del config (`vit_tiny_patch16_224`, `resnet50`…) |
| `--epochs` | entero | Sustituye el número de épocas; si queda `epochs <= warmup_epochs`, baja `warmup_epochs` a `epochs - 1` (mínimo 0) y avisa |
| `--seed` | entero | Sustituye `training.seed` (repeticiones con distinta semilla) |
| `--data-root` | ruta | Sustituye `data.root` (dónde está el dataset en esta máquina). Solo esa clave: las rutas absolutas de `data.metadata` (BigEarthNet) o `data.splits`/`data.mosaics` (PANDA) se cambian en el YAML |
| `--precision` | `fp32` · `tf32` · `amp` · `bf16` | fp32 usa núcleos CUDA; el resto, núcleos tensoriales. No en `heterogeneous` (su bucle es fp32): la CLI avisa y lo descarta |
| `--batch-size` | entero | Sustituye `training.batch_size` (por GPU en `ddp`). No en `heterogeneous`: el lote va por rank en `distributed.ranks` |
| `--resume` | `.pt` o carpeta del run | Reanuda desde `last.pt` y entrena solo las épocas que faltan; en las distribuidas, todos los ranks cargan el mismo fichero |
| `--inspect` | `model-summary,grad-monitor,batch-table,anomalies` | Inspección modular (activa la traza profunda). No en `model_parallel`; en las distribuidas, solo el rank 0 |
| `--trace` | `off` · `simple` · `deep` | Solo consola / registro a fichero / traza profunda por capas |
| `--layers` | `plot,confusion,batch-monitor,hooks` | Decoradores de aspecto, combinables por comas |
| `--fn` | `timing,energy` | Cronometraje por fase y energía de todas las GPU del run |
| `--monitor` | | Monitor de predicciones: en cada época guarda qué predice el modelo para un subconjunto fijo de validación (con miniaturas), su pérdida por imagen, *embeddings*, mapas Grad-CAM y estadísticas por capa ([detalle](inspeccion.md)). No cambia el entrenamiento |
| `--xray` | | Radiografía: en cada época inspeccionada guarda una muestra seguida bloque a bloque (energía y cambio de cada token, atención por cabeza y *rollout*) y un paso de entrenamiento módulo a módulo (estadísticos, gradientes y tiempos medidos). Implica `--monitor`; se ajusta con `monitor.xray` ([detalle](inspeccion.md), [diseño](diseno_radiografia.md)) |
| (config) `monitor.alerts` | | Alertas en el flujo de eventos (NaN, divergencia, sobreajuste, gradientes, cuello de I/O, GPU al límite); activas por defecto, `monitor.alerts.enabled: false` las apaga y cada umbral se ajusta ([detalle](inspeccion.md#alertas)) |
| `--n-gpus`, `--nnodes`, `--node-rank`, `--master-addr`, `--master-port` | | Coordinación multi-GPU y multi-nodo |
| `--dry-run` | | Imprime el comando final sin ejecutarlo |
| `--detach`, `--gpus` | | Lanza en segundo plano como un job (ver abajo) |

Los scripts de `scripts/` (`train_single_gpu.py`, `train_ddp.py`, `train_model_parallel.py`,
`train_heterogeneous_ddp.py`) pueden ejecutarse también directamente: son envoltorios del mismo
lanzador y aceptan las mismas opciones, más `--metrics` (reporteros individuales de métricas),
`--batch-log-every` y las propias de cada estrategia (`--devices` y `--split-block` en
`model_parallel`).

![Listado de runs](img/term_runs.png)

### Lanzar en segundo plano: `--detach` y `paravit jobs`

```bash
# El entrenamiento se lanza como proceso aparte y el terminal queda libre
uv run paravit.py train --strategy single --config configs/train.yaml --detach --gpus 0

uv run paravit.py jobs list              # id, estado, código de salida, GPU, estrategia
uv run paravit.py jobs status <id>       # running | finished | failed | unknown (y el run asociado)
uv run paravit.py jobs log <id> --tail 50
uv run paravit.py jobs stop <id>         # SIGTERM al grupo de procesos y SIGKILL a los 10 s
```

Cada job vive en `jobs/<id>/` (no se commitea): `job.json` (comando, pid, GPU, hora, usuario,
versión de git), `output.log` (salida y errores) y `exit.json` (código de salida, lo escribe un
envoltorio al terminar, así el estado final no depende de quién lo lanzó). `--gpus 0,1` (también sin `--detach`) fija
`CUDA_VISIBLE_DEVICES` con los índices de `nvidia-smi` y `CUDA_DEVICE_ORDER=PCI_BUS_ID`, y `--dry-run`
lo muestra. `jobs stop` envía SIGTERM al grupo del job y, pasado el plazo (10 s; 35 s en las estrategias
con `torchrun`), SIGKILL a lo que quede, incluidos los procesos de DDP que `torchrun` pone en su
propia sesión; solo actúa sobre procesos que reconoce (mismo arranque y hora de inicio que al
lanzar, o con la variable `PARAVIT_JOB_ID` del job). El job inyecta esa variable y el run la registra
como `job_id` en su manifiesto: así `jobs status` enlaza el job con su run sin adivinar. Con `--detach` los valores se validan contra una lista blanca (la config debe
estar dentro de `configs/`, `--set` solo admite algunas claves) y no se admiten `--data-root`,
`--resume`, `--launcher` ni las opciones multinodo; para eso, sin `--detach`.

### `eval` — el número honesto final

```bash
uv run paravit.py eval --checkpoint checkpoints/verode/single/vit_base_patch16_224/19112026_101500 --split test
```

`--checkpoint` acepta un fichero (`best.pt`, `last.pt` o un `checkpoint_epoch_NNN.pt` antiguo) o la carpeta
de un run, que se resuelve a su `best.pt`. `--data-root RUTA` sustituye `data.root` del config (igual
que en `train`: solo esa clave), útil para evaluar en otra máquina donde el dataset está en otro sitio.

**Modelo.** Los checkpoints nuevos guardan el modelo con el que se entrenaron (`model_name`), así que
`eval` lo usa sin necesidad de `--model`, aunque el run se lanzase con `--model` distinto al del config.
Si se pasa `--model` y contradice al checkpoint, o un conjunto mezcla modelos, falla antes de cargar.
Los checkpoints antiguos (sin esa clave) siguen usando el modelo del config o `--model`.

**Conjunto de checkpoints.** Repetir `--checkpoint` evalúa un *ensemble*: se infiere el mismo split
con cada modelo (cargados de uno en uno, para no acumular memoria), se **promedian las
probabilidades** y todo lo demás (métricas, umbral, grupos, cortes clínicos, CSV) se calcula sobre
ese promedio con el mismo código. Todos deben dar la misma forma de salida y los mismos objetivos;
si no, falla con un error claro.

```bash
uv run paravit.py eval --config configs/train_panda.yaml \
    --checkpoint RUN_S42/best.pt --checkpoint RUN_S43/best.pt --checkpoint RUN_S44/best.pt \
    --save-predictions logs/local/panda/ensemble_preds.npz
```

El log abre con una línea `Conjunto   : N checkpoints (...)` y otra `Epochs     : ...`; el resto del
formato no cambia. La pérdida es la media de las de los miembros; con `--threshold-from checkpoint`
el umbral es la media de los guardados en los miembros (si falta alguno, se ajusta en validación).
`--save-predictions` **exige ruta explícita** con un conjunto (no hay un único run del que deducir el
sello); con un solo checkpoint no cambia nada.

Evalúa una única vez sobre el split de test y con `--output` (sin ruta: `test_<sello>.csv` en la carpeta de logs del run, el nombre que
empareja la web) escribe un CSV (métricas por clase + fila
agregada, con el AUC macro y, en tareas ordinales, el QWK) que el panel web muestra en la tarjeta «Held-out test set» del run.

Tras las métricas agregadas y por clase, `eval` añade (solo si procede):

- **Métricas por grupo** (`── Metrics by group: <variable> ──`): si el dataset expone `groups()`
  (PANDA: el centro, `data_provider`), `n`, exactitud, F1 macro, AUC macro y QWK (si es ordinal)
  de cada valor.
- **Cortes clínicos** (`── Clinical cut-offs ──`): en tareas ordinales, sensibilidad, especificidad,
  VPP, VPN y AUC de «grado ≥ k» para cada k (puntuación `P(grado ≥ k)`, regla `argmax ≥ k`). En
  PANDA, `≥ ISUP 1` es «hay cáncer» y `≥ ISUP 2` «cáncer clínicamente significativo».
- `--save-predictions RUTA.npz` guarda probabilidades, objetivos, umbral, clases, tarea y grupos
  por muestra para rehacer análisis sin reinferir (formato en [`inspeccion.md`](inspeccion.md)).
  Sin ruta (`scripts/eval.py --save-predictions`; en `paravit.py`, `--save-predictions-auto`) lo
  guarda en la carpeta de logs del run como `test_preds_<ts>.npz`, con el sello del run, y el
  la web lo ofrece como fuente «Test» en la pestaña *Errors* del run.
- `--tta N` (1, 2, 4 u 8) promedia las probabilidades de la imagen volteada y girada 90°
  (`src/training/tta.py`); solo para imágenes sin orientación (histología, satélite). En PANDA,
  `--tta 8` sube algo el QWK y el AUC y reduce la variación entre semillas
  ([datasets/panda.md](datasets/panda.md)).

En tareas con umbral (multi-etiqueta y binaria), el F1 "con umbral" usa el umbral **elegido en
validación** durante el entrenamiento, que va guardado en el checkpoint. Con checkpoints antiguos
que no lo guardan, se ajusta antes sobre el split de validación. `--threshold-from test` reproduce
el comportamiento anterior (ajustarlo sobre el propio test), que da una cifra optimista.

### `predict` — clasificar imágenes sueltas

```bash
uv run paravit.py predict --config configs/train_panda.yaml \
    --checkpoint checkpoints/local/single/swin_t/RUN mosaico.jpg carpeta/ --out preds.csv
```

Clasifica ficheros de imagen (PNG, JPEG, TIFF, BMP) o carpetas (recorrido recursivo, orden
alfabético) con un checkpoint, fuera del bucle de entrenamiento y sin tocar el dataset. Repetir
`--checkpoint` forma un conjunto (se promedian las probabilidades, igual que en `eval`); sin
`--model` se usa el modelo guardado en el checkpoint. `--batch-size` (16 por defecto) y
`--device cpu|cuda` (por defecto, CUDA si hay). La config es la del entrenamiento del checkpoint
(p. ej. `results/<run>/config.yaml` de Kaggle): la resolución y el *pooling* tienen que coincidir,
y si no encajan con los pesos `predict` lo dice. Las rutas relativas se toman desde donde se
ejecuta `paravit`.

**Qué hace la ficha del dataset.** La config (`data.name`) decide cómo se lee el fichero
(`DatasetSpec.image_reader`) y se le aplica **la misma transformación de evaluación** que en test
(`spec.transforms("test")`), así que el modelo ve los mismos píxeles que en `eval`. En PANDA la
entrada es el mosaico preparado (`prepare_panda.py`), redimensionado a `data.image_size`; en MedMNIST,
una imagen en gris o RGB según el subconjunto, llevada al tamaño de entrenamiento (`data.size`, p. ej.
28 px) como las del dataset. Las imágenes de 16 bits o de coma flotante (radiografías) se
reescalan a 0-255 con su propio rango en lugar de saturarse (`src/data/image_io.py`).
BigEarthNet (multibanda) no tiene lector de imagen suelta y `predict` falla con un error claro.

**Salida.** Una tabla por pantalla con `file`, `predicted`, `prob` (la mayor probabilidad) y, en
tareas ordinales como PANDA, `expected_grade` (el grado esperado, Σ k·p_k). Con `--out` (un `.csv`)
se guardan además las probabilidades de todas las clases (`p_<clase>`). En multietiqueta,
`predicted` lista las clases por encima del umbral guardado en el checkpoint (la media de los de un
conjunto; `-` si no hay ninguna; sin umbral guardado, 0,5 con un aviso).

**Seguridad.** Los checkpoints se cargan con `weights_only=True`. Las rutas de entrada son locales
y se leen tal cual, pero deben ser ficheros regulares con extensión de imagen; al recorrer una
carpeta no se siguen enlaces a directorios y se saltan los enlaces a ficheros que apuntan fuera de
ella.

### `compare-preds` — comparar dos grupos de runs

Con tres semillas por variante, la diferencia entre medias casi siempre cae dentro del ruido. Este
comando decide con las predicciones guardadas (`eval --save-predictions`): no usa GPU ni torch.

```bash
uv run paravit.py compare-preds \
    --a RUN_A_S42/test_preds.npz --a RUN_A_S43/test_preds.npz --a RUN_A_S44/test_preds.npz \
    --b RUN_B_S42/test_preds.npz --b RUN_B_S43/test_preds.npz --b RUN_B_S44/test_preds.npz \
    --label-a Variante --label-b Base --group data_provider --markdown
```

(`scripts/compare_predictions.py --a f1 f2 f3 --b g1 g2 g3` admite también la lista seguida.) Todos
los ficheros deben ser del mismo test y del mismo orden; si no, falla con un error claro. Hoy solo
admite tareas multiclase (con QWK y exactitud ±1 si son ordinales). Imprime:

- las métricas de cada run (QWK, exactitud, ±1 grado, AUC de «clase ≥ 1» con la puntuación
  1 − p(clase 0)) y la métrica principal por subgrupo (`--group`);
- la media ± desviación (ddof = 1) de cada grupo y su conjunto (media de probabilidades);
- el *bootstrap* emparejado A − B (`--n-boot`, por defecto 2000; `--seed`, por defecto 0; los
  mismos índices de remuestreo para todos los runs): media de las semillas, conjunto y, si los
  grupos tienen el mismo tamaño, cada pareja (la i-ésima de A con la i-ésima de B). IC 95 % por
  percentiles y P(d ≤ 0).

Con `--markdown` salen tablas con coma decimal, listas para pegar en `docs/datasets/*.md`.

### `select-ensemble` — elegir un conjunto en validación

Para combinar varios runs (arquitecturas y semillas) sin mirar el test al decidir. La elección usa
**solo validación**; el conjunto elegido se evalúa una única vez en test. Parte de las
predicciones guardadas de cada run (`eval --split val --save-predictions` y
`eval --split test --save-predictions`, guardadas como `val_preds.npz` y `test_preds.npz` en la
carpeta del run). No usa GPU ni torch.

```bash
uv run paravit.py select-ensemble \
    --runs RUN_VIT_S42 RUN_VIT_S43 RUN_SWIN_S42 RUN_DEIT_S42 \
    --group 'RUN_VIT_*=vit_s' --method per-group \
    --reference RUN_VIT_S42 RUN_VIT_S43 RUN_VIT_S44 --markdown
```

`--group PATRÓN=GRUPO` (se repite) asigna a un grupo, por ejemplo su arquitectura, los runs cuya
carpeta encaja con el patrón (comodines de la *shell*: `'panda_m_swin_t*=swin_t'`); gana el primer
patrón que encaja y un run sin patrón es su propio grupo. Los grupos se dan en la línea de
comandos y no en un fichero: la herramienta no lee nada más que las predicciones. Hay dos métodos:

- `per-group` (por defecto): el mejor run de cada grupo según validación, ordenados de mejor a peor;
  se evalúa en validación el conjunto de los k primeros (k = 1…) y se elige el k de máxima
  validación (a igualdad, el menor).
- `greedy`: selección hacia delante de Caruana et al. (2004). En cada paso se añade el run (con
  repetición, que equivale a darle más peso) que más sube la métrica del promedio de
  probabilidades en validación; termina al no mejorar o al llegar a `--max-size` (8).

El conjunto es siempre la media de probabilidades. La salida trae la tabla de candidatos (métrica
principal en validación y en test), la traza de la selección (solo validación) y la evaluación
única en test con todas las métricas de `compare-preds`. Con `--reference` (carpetas del conjunto
de referencia, p. ej. tres semillas de la base) añade la diferencia elegido − referencia con IC 95 %
por *bootstrap* emparejado (`--n-boot`, `--seed`). Los ficheros deben ser del mismo split y del
mismo orden en todos los runs (error claro si no), y solo se admiten tareas multiclase.

Aviso: elegir el conjunto mirando el test (por ejemplo, probar combinaciones y quedarse con la
mejor en test) sesga el resultado al alza: el test deja de ser una estimación honesta. Si se
repite la elección con otro criterio, hay que documentarlo; la cifra de test se da una sola vez.

### `report` — informe de un run

```bash
uv run paravit.py report 25102026_120000                 # por sello (se busca bajo logs/)
uv run paravit.py report logs/local/medmnist_derma/single/vit_tiny_patch16_224   # carpeta del run
uv run paravit.py report logs/.../events_25102026_120000.jsonl --epoch 12 --n-boot 2000 -o informe.html
```

Genera **un solo fichero HTML** (plotly.js embebido una vez, imágenes en base64, sin recursos
externos), que se puede enviar por correo. Por defecto queda en `report_<sello>.html` junto al
`events_*.jsonl` (los `report_*.html` no se versionan). Solo lee `logs/`: no usa GPU ni entrena.
Secciones: resumen (dataset, tarea, modelo, entorno con UUID de GPU, energía aproximada,
configuración plegable), entrenamiento (curvas, rendimiento, GPU, alertas), evaluación de la
época elegida (`--epoch`, por defecto la última inspeccionada: métricas con IC95 *bootstrap* con
semilla anotada, ROC/PR, tabla por clase, matriz de confusión, calibración con pendiente e
intercepto, puntos de operación, peores errores y Grad-CAM), dinámica (cartografía y PCA) y la
lista **TRIPOD+AI** (Collins et al., BMJ 2024, [doi:10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378)),
con cada ítem como *documentado*, *parcial* o *pendiente* (lo que exige a los autores no se marca).
Sin `inspect_<sello>/` o sin eventos `system`, la sección lo dice e indica qué activar
(`--monitor`, `monitor.system_interval_s`). La evaluación usa la validación: no sustituye a `eval`
sobre test.

### `health` — salud de un run, para la terminal y para agentes

```bash
uv run paravit.py health 29112026_223539                  # por sello o id (se busca bajo logs/)
uv run paravit.py health logs/local/medmnist_derma/single/vit_tiny_patch16_224   # carpeta o fichero del run
uv run paravit.py health 25102026_120000 --json           # lo mismo, estructurado
```

Resume un run en pocas líneas: estado, veredicto (el de la web), épocas y duración, mejor época y
valor de la métrica principal del dataset (la de su ficha: QWK en PANDA, AUC en MedMNIST, F1 macro en
BigEarthNet) y las alertas agrupadas por código con su recuento y la primera época. Cada hallazgo
lleva **el dato que lo prueba** (valor medido frente a umbral, época, batch y grupo de la primera
vez) y **dónde verlo**: la página de la web (`/runs/<id>/training` o `/runs/<id>/inside`) y un
comando `jq` que imprime los eventos `alert` de ese código. No hay reglas propias: usa el veredicto
(`src/analysis/verdict.py`) y los eventos `alert` que el run ya registró. Solo lee `logs/`, sin torch
ni GPU. Un run sin `events_*.jsonl` (sin traza) muestra el veredicto de su CSV y avisa de que no hay
alertas disponibles.

**Código de salida:** `0` correcto (aunque haya avisos `warning`), `1` si el argumento no identifica
un run (o el sello es ambiguo), `3` si el run lanzó alguna alerta `critical` (hoy solo `nan_loss`) y
`4` si el run falló (`status` `failed`, por cualquier causa, incluida la falta de memoria de la GPU).
Si pasa lo uno y lo otro sale `3`, que dice por qué. El `2` queda para los errores de uso de
Click/Typer (argumento que falta u opción desconocida). Así sirve en un `if` de un script o de un
agente.

**Esquema de `--json`** (`schema: 1`; solo se añaden claves, no se renombran ni se quitan):

| Clave | Contenido |
|---|---|
| `schema` | Versión del esquema (1) |
| `run` | `id`, `stamp`, `dataset`, `model`, `strategy`, `env`, `precision` (o `null`), `folder` y `events` (rutas relativas al repositorio; `events` es `null` sin traza) |
| `status` | `finished`, `running`, `stalled`, `failed` o `unknown` |
| `state` | Estado fino de la web: `completed`, `early_stopped`, `running`, `waiting`, `stalled`, `failed`, `interrupted` o `unknown` |
| `verdict` | `headline`, `tone` (`ok`, `info`, `warn`, `error`), `problems` (frases) y `levels` (`serious` o `info`, uno por frase) |
| `epochs` | `done`, `planned` (o `null`) y `duration_s` (o `null`) |
| `best` | `metric` (nombre), `key`, `val` (mejor valor de validación o `null`), `epoch` (o `null`: si el run eligió su mejor época con otra métrica no se da) y `test` (o `null`) |
| `alerts_available` | `false` si el run no tiene `events_*.jsonl` |
| `critical` | `true` si algún hallazgo es `critical` (el código de salida es 3) |
| `exit_code` | El código de salida del comando (0, 3 o 4; el 1 no genera informe) |
| `findings` | Lista ordenada: críticos primero, luego los `serious` y por último el resto, y dentro de cada grupo por primera época: `code`, `level`, `serious` (si hace que el veredicto sea un problema), `count`, `first_epoch`, `evidence` (`epoch`, `batch`, `group`, `value`, `threshold`, `message` de la primera vez) y `where` (`page`, `command`) |
| `notes` | Avisos en texto (sin eventos, métrica principal distinta de la del run) |

## 4. Los ficheros de configuración

Estructura de un config (YAML):

```yaml
data:
  name: bigearthnet                     # dataset registrado (opcional; por defecto bigearthnet)
  root: "/ruta/al/BigEarthNet-S2"      # directorio del dataset
  metadata: "/ruta/al/metadata.parquet"
  num_workers: 4
model:
  name: "vit_base_patch16_224"          # cualquier id de timm
  pretrained: true
  num_classes: 19                       # opcional: sale del dataset (si se pone, debe coincidir)
  dropout: 0.3
  img_size: 512                         # opcional: lado de entrada del ViT (por defecto 224)
training:
  epochs: 30
  batch_size: 64                        # por GPU en DDP
  lr: 0.0001                            # ojo: en el YAML no escribir 1e-4 (se lee como texto; con --set sí vale)
  weight_decay: 0.1
  warmup_epochs: 5
  llrd_decay: 0.75                      # learning rate por capas (cualquier modelo de timm)
  grad_clip: 1.0
  early_stopping_patience: 10
  select_by: f1                         # mejor checkpoint: f1 | f1_optimal | auc | qwk
  label_smoothing: 0.1                  # regularización opcional
  mixup_alpha: 0.2
  grad_accum_steps: 1                   # opcional: paso del optimizador cada k lotes (ver «Memoria»)
  grad_checkpointing: false             # opcional: activation checkpointing del backbone
checkpoint:
  dir: "checkpoints/local"
  keep: best_last                       # best_last (defecto: best.pt + last.pt) | all (uno por época mejorada)
output:
  env: "local"                          # local | verode | kaggle → organiza logs/
```

Configs incluidos: `train.yaml` / `train_v3.yaml` (local), `train_cluster*.yaml` (clúster),
`train_demo_single.yaml` / `train_demo_ddp.yaml` (estudio comparable sobre el subconjunto),
`train_model_parallel_kaggle.yaml`, `train_heterogeneous_ddp*.yaml` y la pareja
`train_cluster_focal.yaml` / `train_cluster_bce.yaml` (pérdidas para clases raras).

`model.img_size` construye el *backbone* de timm para otro tamaño de entrada (timm adapta los
*position embeddings* preentrenados); el dataset debe entregar imágenes de ese lado. `select_by: qwk`
(kappa cuadrático ponderado, columna `val_qwk` del CSV) solo vale para datasets con clases
ordenadas (`ordinal=True` en su ficha, p. ej. un grado de cáncer).

Las claves de `data:` dependen del dataset elegido con `data.name`. Los datasets disponibles y
cómo añadir uno nuevo están en [`datasets/README.md`](datasets/README.md).

### Memoria: acumulación de gradientes y activation checkpointing

Dos opciones, desactivadas por defecto, para cuando el lote o el modelo no caben en la GPU. Se
activan en el YAML o con `--set`:

```bash
uv run paravit.py train --config configs/train_panda.yaml \
  --set training.batch_size=8 --set training.grad_accum_steps=2      # lote efectivo 16
uv run paravit.py train --config configs/train_panda.yaml --set training.grad_checkpointing=true
```

- `training.grad_accum_steps: k` (entero ≥ 1): el optimizador da un paso cada `k` lotes y la
  pérdida de cada uno se divide entre `k`, así que el gradiente es el del lote efectivo
  `k × batch_size`. Con AMP, `grad_clip` y LLRD funciona igual (el recorte se hace sobre el
  gradiente ya acumulado, justo antes del paso); en DDP solo el último lote de cada grupo hace
  all-reduce. El último grupo incompleto de la época también da su paso. El *scheduler* sigue
  avanzando por época. Ojo con BatchNorm: cada micro-lote normaliza con sus propias estadísticas,
  así que en una CNN con BatchNorm `k × b` no equivale a un lote de `k·b` (los ViT, que usan
  LayerNorm, sí). No se admite en el DDP heterogéneo ni con `--trace deep` (batch-table).
- `training.grad_checkpointing: true`: *activation checkpointing* del backbone. No guarda las
  activaciones de cada bloque, las recalcula en el *backward*: menos memoria a cambio de ~25 %
  menos velocidad. Vale para cualquier modelo de timm que lo ofrezca (ViT, Swin, ResNet,
  ConvNeXt…) y para los backbones de `transformers`; si no, da un error claro. No se admite con
  paralelismo de modelo.

Medido en la RTX 3060 Ti (8 GB), PANDA a 512 px, AMP, lote sintético y `paravit benchmark`
aplicando las mismas opciones (pico de memoria de PyTorch, img/s de entrenamiento):

| Modelo | Lote | Acumulación | Checkpointing | Pico (GB) | img/s |
|---|---|---|---|---|---|
| Swin-T | 16 | 1 | no | 6,73 | 56,9 |
| Swin-T | 16 | 1 | sí | 2,27 | 43,1 |
| Swin-T | 8 | 2 (efectivo 16) | no | 3,71 | 54,5 |
| Swin-T | 8 | 2 (efectivo 16) | sí | 1,37 | 39,6 |
| Swin-T | 32 | 1 | sí | 4,08 | 44,4 |
| Swin-T | 48 | 1 | sí | 5,90 | 45,0 |
| Swin-T | 56 | 1 | sí | OOM | — |
| ViT-S/16 | 16 | 1 | no | 3,25 | 92,4 |
| ViT-S/16 | 16 | 1 | sí | 0,95 | 72,9 |
| ViT-S/16 | 8 | 2 (efectivo 16) | no | 1,89 | 84,3 |

Cuándo usar cada una: la **acumulación** es casi gratis en velocidad (−4 % en Swin-T, −9 % en
ViT-S, por el paso extra y el menor tamaño de cada lote) y reparte la memoria en `k`: úsenla para
mantener el lote efectivo de una receta con menos memoria. El **checkpointing** recorta la
memoria ~3× (6,73 → 2,27 GB) pero cuesta ~25 % de velocidad; con él cabe un lote de 48 (3× el de
16) y el rendimiento sube de 43 a 45 img/s, por lo que solo compensa si el modelo o la resolución
no caben de otra manera. Pueden combinarse. Medidas de un solo run por configuración: sirven de
orden de magnitud, no de intervalo.

### Perfiles de máquina y `--set`

Una config describe **qué** entrenar; las rutas y los ajustes que dependen del ordenador viven en
un **perfil de máquina** (`configs/machines/<nombre>.yaml`): `env`, `data_roots` (la ruta de cada
dataset según su `data.name`; BigEarthNet también `metadata_dir`), `checkpoint_dir`,
`num_workers` y, opcionalmente, `hosts` (patrones del nombre del host para reconocer la máquina).
Con un perfil activo se sobrescriben `data.root` (y las demás rutas del dataset),
`checkpoint.dir` y `output.env`, y rellena `data.num_workers` si la config no lo trae. Una config
cuyo `output.env` ya es el del perfil se considera de esa máquina y no cambia nada; sin perfil, la
config se usa tal cual.

El perfil se elige, por orden de prioridad, con `--machine NOMBRE`, con la variable
`PARAVIT_MACHINE` o por el nombre del host; `--machine none` lo desactiva. Lo aceptan `train`,
`eval`, `predict` y `benchmark` (y los scripts que hay debajo). Cada ejecución imprime una línea
`Machine profile: ...` con lo que cambió. Las opciones explícitas (`--data-root`, `--epochs`,
`--seed`) ganan al perfil.

`--set clave.sub=valor` (repetible) cambia cualquier clave de la config después del perfil; el
valor se lee como YAML (números, booleanos, listas) y `1e-4` se convierte a float:

```bash
uv run paravit.py train --config configs/train_panda.yaml --machine verode \
    --set training.lr=1e-4 --set data.num_workers=2 --dry-run
```

### `doctor` — comprobar la máquina

```bash
uv run paravit.py doctor                                   # Python, torch/CUDA, GPUs, AVX2, perfil
uv run paravit.py doctor --config configs/train_panda.yaml # además: rutas de la config y disco libre
```

Tabla con OK / WARN / FAIL y código de salida 1 si hay algún FAIL. Solo lee el estado (la GPU no se
toca). Una máquina sin GPU da WARN, salvo que la config pida NCCL o se pase `--require-gpu`.

## 5. Las cuatro estrategias de entrenamiento

**Una GPU (`single`).** El caso base. Incluye LLRD, calentamiento, decaimiento coseno, parada
temprana y las regularizaciones del config.

**Paralelismo de datos (`ddp`).** Réplica del modelo en cada GPU y sincronización de gradientes
(NCCL). Escala casi linealmente cuando el cuello es el cómputo (1,99× medido con 2 GPU). El lote del
config es **por GPU**. Con varios nodos, ejecutar el mismo comando en cada uno cambiando
`--node-rank` (el nodo 0 es `--master-addr`):

```bash
uv run paravit.py train --strategy ddp --config configs/train_ddp_verode.yaml \
    --nnodes 2 --node-rank 0 --master-addr nodo0 --n-gpus 1
```

Dos opciones de `ddp`, en la sección `distributed:` del config (o con `--set`), para ahorrar
memoria o tráfico; con otra estrategia el validador las rechaza:

| Clave | Valores (por omisión) | Qué hace |
|---|---|---|
| `distributed.zero_optimizer` | `true` · `false` (`false`) | ZeRO-1: reparte el estado de AdamW entre los ranks (`ZeroRedundancyOptimizer`). Misma trayectoria de entrenamiento, menos memoria por GPU; cuesta una difusión de los parámetros tras cada paso. |
| `distributed.comm_hook` | `none` · `fp16` · `powersgd` (`none`) | Comprime el gradiente en el all-reduce. `fp16` lo envía en media precisión; con AMP, un gradiente escalado que desborde fp16 hace que el `GradScaler` salte el paso. `powersgd` lo aproxima por bajo rango (solo CUDA); con AMP, si un bucket llega con inf/NaN (desbordamiento del `GradScaler`) el all-reduce de P y Q propaga el inf a todos los ranks y cada uno descarta la memoria de PowerSGD (sin colectivas extra), para que un desbordamiento no la envenene y congele el run. `bf16` no se admite (la T4 no lo soporta bien en NCCL). |
| `distributed.powersgd_rank` | entero ≥ 1 (`2`) | Rango de la aproximación; más bajo comprime más y converge peor. |
| `distributed.powersgd_warmup_steps` | entero ≥ 2 (`100`) | Pasos con all-reduce normal antes de comprimir. PyTorch recomienda empezar en torno al 10 % de los pasos del entrenamiento (su valor propio, 1000, no comprimiría nunca un run corto) y exige más de 1 por la realimentación de error. |

```bash
uv run paravit.py train --strategy ddp --config configs/train_demo_ddp.yaml \
    --set distributed.zero_optimizer=true --set distributed.comm_hook=fp16
```

**Datos con el modelo repartido (`fsdp`).** FSDP2: cada GPU guarda solo una parte de los pesos,
los gradientes y el estado de AdamW (se reúnen bloque a bloque al calcular). Se lanza igual que
`ddp` (`torchrun`, lote **por GPU**) y necesita torch >= 2.6. `fsdp.reshard_after_forward: true`
(por omisión) libera los pesos reunidos tras cada forward, como ZeRO-3; `false` los mantiene hasta
el backward, como ZeRO-2 (más memoria, menos tráfico). Los checkpoints son `state_dict` completos y
normales. No admite `--monitor`, `--xray`, `--inspect` ni `--trace deep` (leen pesos o hacen forwards solo en el rank 0), y el predictor aún no lo modela. Los pesos iniciales y los *buffers* (estadísticos de BatchNorm) se difunden desde el rank 0 (arranque y antes de cada evaluación), como hace DDP; `--resume` lee el checkpoint en CPU. Con
`grad_accum_steps` cada micro-lote sincroniza (correcto, pero sin el ahorro de DDP). Para comparar
la memoria por GPU con DDP, `epoch_end.train.gpu_peak_alloc_mb` (ver `docs/eventos.md`).

```bash
uv run paravit.py train --strategy fsdp --config configs/train_fsdp_kaggle.yaml --precision amp
```

**Paralelismo de modelo (`model-parallel`).** Parte el ViT en dos etapas, una por GPU
(`--split-block` en el script elige el punto de corte). No acelera (etapas en serie), pero permite
entrenar modelos que no entran en una sola GPU: vit_large (303 M parámetros) desborda una T4 y
entrena partido entre dos.

**Heterogéneo (`heterogeneous`).** GPU + CPU con reparto proporcional a la velocidad de cada
dispositivo (backend gloo) y normalización del gradiente por el lote global. Documenta el caso de
hardware desigual: el entrenamiento síncrono avanza al ritmo del dispositivo más lento (0,12×
medido), así que solo compensa distribuir entre dispositivos comparables.

## 6. Artefactos: qué produce un entrenamiento

Cada run escribe, bajo `logs/<entorno>/<estrategia>/<modelo>/`:

| Fichero | Contenido |
|---|---|
| `train_<fecha>.log` | Registro completo (config del run, época a época, energía, tiempos) |
| `epoch_metrics_*.csv` | Métricas por época (F1, pérdida, exactitud, tiempos…) |
| `perclass_metrics_*.csv` | Precisión/exhaustividad/F1 de cada clase por época |
| `confusion_matrix_*.csv` | Matriz por época normalizada por filas: de confusión en tareas de una etiqueta (multiclase, ordinal) y de co-activación (19×19) en BigEarthNet |
| `batch_metrics_*.csv` | Pérdida, F1 y learning rate por lote |
| `run_<fecha>.json` | Manifiesto del run (dataset, tarea, métrica principal, config completa y comando; unos KB, se versiona): lo que lee la web para saber de qué va el run ([esquema](eventos.md#manifiesto-del-run-run_ddmmyyyy_hhmmssjson)) |
| `events_*.jsonl` | Flujo de eventos del run ([esquema](eventos.md)): lo que lee la página *Run* |
| `inspect_<fecha>/` | Con `--monitor`: predicciones por imagen, *embeddings* y Grad-CAM por época ([formato](inspeccion.md)), y con `--xray` la pareja `xray_`/`step_` de cada época; no se versiona |
| `test_<fecha>.csv` | Resultado de la evaluación en test (si se ejecutó `eval`); el sello es el del run, y la web solo lo muestra en ese run (los `test_*.csv` sin el sello de ningún run quedan sin asignar) |
| `test_preds_<fecha>.npz` | Predicciones por muestra en test (`eval --save-predictions`); la pestaña *Errors* de *Run* las lee |

Los pesos van a `checkpoints/<env>/[<dataset>/]<modo>/<modelo>/<DDMMYYYY_HHMMSS>/` (fuera de git): una
carpeta por run, con el mismo sello que sus logs. Por defecto solo se conservan `best.pt` (mejor época
según `select_by`) y `last.pt` (última época, para reanudar con `--resume`, que también acepta la
carpeta del run); con `checkpoint.keep: all` se guarda un `checkpoint_epoch_NNN.pt` por época que
mejora. Los ficheros se escriben a un temporal y se renombran, así que un disco lleno no deja un
`best.pt` corrupto. Los checkpoints antiguos siguen sirviendo con `--checkpoint RUTA`.

Cada run deja dos ficheros (~0,5 GB con ViT-S) y los runs se acumulan: **hay que borrar a mano los
viejos**; esto evita mezclar runs, no libera disco por sí solo. `last.pt` guarda además la época
global (las reanudaciones encadenan), el estado del `GradScaler` (AMP), la mejor métrica y el
contador de *early stopping*, que `--resume` restaura. **No se restauran** el estado de los
generadores aleatorios ni el orden de los lotes (la reanudación no es bit a bit idéntica), y el
`best.pt` del run reanudado solo aparece si mejora la mejor métrica anterior (el anterior sigue en
la carpeta del run original). Si escribir `last.pt` falla (disco lleno) se avisa y el
entrenamiento continúa; si falla `best.pt`, el run aborta. El panel web descubre los runs automáticamente; los
entrenados en otra máquina se importan desde la sección *Dataset → Import* subiendo un zip de esos
ficheros.

## 7. El panel web

```bash
uv run paravit.py dashboard    # → http://localhost:8501
```

La web lee `logs/` (no entrena en su propio proceso ni usa la GPU) y está organizada por
preguntas, con la navegación nativa de Streamlit arriba. Seis páginas: **Runs** (¿qué está
pasando y qué ha salido?: los runs en marcha, el mejor resultado en test de cada dataset y la tabla
de todos los runs con su veredicto), **Run** (un run, del veredicto al detalle, ver más abajo),
**Launch** (lanzar un entrenamiento, ver más abajo), **Compare** (hasta 12 runs de un mismo dataset: abre con una frase sobre quién es mejor y si la
diferencia es real, sigue la tabla de valores finales y detrás van las métricas en la mejor época
con diferencias frente a un run de referencia, la aceleración, la energía y las curvas
superpuestas), **Predictor** (abre con la respuesta para la configuración elegida y detrás, con un
control segmentado, las fórmulas, la calidad esperada, el escalado y el coste, los informes del
benchmark y la comparación con los runs) y **Dataset** (composición del
conjunto e importación de runs). Interfaz en inglés. El modo claro u oscuro sigue el del sistema o el
menú *Settings* de Streamlit (tema nativo en `.streamlit/config.toml`). Cada run tiene un color fijo
en todas las gráficas de comparación y train, val y test tienen un color fijo en toda la web; el
estado del run (Running, Finished, Failed, Stalled) se muestra como un punto de color con su nombre.

**Elegir un run y enlazarlo.** En *Runs*, una fila de filtros (dataset, entorno, modelo, estrategia
y un buscador de texto: cada palabra debe aparecer en la etiqueta, el modelo, el dataset, el entorno
o la estrategia) acota la tabla y da el recuento «N of M runs». La primera columna es legible
(modelo, precisión y fecha), y siguen el dataset, el estado (*Finished*, *Running*, *Failed*,
*Stalled*), la métrica principal de validación (la mejor), la de test si existe, la duración y una frase
que solo aparece si añade algo (el veredicto de un run en marcha, parado o fallido, o la parada temprana). Seleccionar una fila, o pulsar **Open** en un run en marcha, abre la página
*Run* de ese run. La página *Run* tiene su propio selector, con búsqueda, en la cabecera. Los
filtros se recuerdan al cambiar de página. La URL refleja el run activo: `/run?run=<sello>` (por
ejemplo `/run?run=17102026_110000`). Los enlaces de antes, `?run=<sello>&tab=<sección>`, siguen
funcionando: `overview` abre *Runs*; `live`, `inspector` y `run`, *Run*; `compare`, *Compare*;
`benchmark`, *Predictor*; `data`, *Dataset*; `launch`, *Launch*. Un enlace con un run o una sección que no existen cae
en los valores por defecto. Encima de la tabla, una línea por dataset da el mejor resultado en test
(con `paravit eval`) con la métrica principal de ese dataset, sin mezclar datasets. Los veredictos
se cachean por ruta y fecha de modificación de los ficheros del run, así que 180 runs solo cuestan
una lectura la primera vez.

**Predictor: la respuesta primero.** La página abre con una línea para la configuración que se
elige debajo (modelo, GPU, estrategia, precisión, dataset, lote y épocas), por ejemplo «vit_small on
2 x T4 (ddp): 4 min per epoch, 1 h 02 min for 15 epochs, 3.1 GB per GPU, 0.21 kWh. Typical error
15 %.», y una frase con el historial del predictor en esa GPU («Against 12 real runs on this GPU the
median time error is 13 %»). El error es la mediana del error absoluto del tiempo por época de los
runs reales de esa GPU (los que registran lo que el predictor necesita; se ignoran los de
*freeze_backbone*), y si no hay ninguno la frase lo dice. Si la configuración no cabe en memoria,
la línea empieza avisándolo. Debajo, un control segmentado con cinco vistas: *Formulas* (tiempo,
memoria y energía con las fórmulas y sus valores), *Quality* (calidad esperada, solo con prior),
*Scaling and cost* (escalado de 1 a 8 GPU y coste en la nube), *Benchmark* (un informe generado con
`paravit benchmark`, con una línea que resume sus cifras) y *Against real runs* (lo siguiente).
Solo se calcula la vista abierta.

**Estimación frente a medida.** En *Predictor → Against real runs*, el
predictor analítico recibe de cada run su propia configuración, leída de su manifiesto (o de la
línea `Configuración:`): modelo, resolución, canales, clases, tamaños de train y val, lote,
precisión, estrategia, número de GPU y nombre de la GPU. Así PANDA a 512 px se estima con los
FLOPs de 512 y no con los de 224. La tabla *Analytic estimate and measured epoch time* compara el
tiempo por época predicho (train + val) con el medido (mediana sin la primera época) y muestra el
error, el origen del throughput (tres términos con AMP, solo FLOPs en fp32) y las notas del
predictor. La GPU es la que dejó el run en su manifiesto (`env.devices`); si no la registra, se
usa el nombre del informe de benchmark del mismo modelo (y la nota lo dice) y, si tampoco hay, no
se estima y la tabla lo avisa: la web no supone una GPU. La comparación de calidad (prior de F1)
solo existe para BigEarthNet; en los demás datasets la web dice que no hay prior. El benchmark
(medido a 224 px) no se compara con runs a otra resolución, y la pestaña funciona sin informes de
benchmark. En *Estimate* la resolución también se elige con los modelos de la tabla (se perfila
al vuelo), y la precisión del predictor por hardware y régimen está en
[`performance_model.md`](performance_model.md) (§4 y §8).

**Rutas de los datos.** La web no lleva rutas fijas: busca BigEarthNet en los perfiles de
`configs/machines/` (el activo por `PARAVIT_MACHINE` o por el host, y luego los demás). Si no
encuentra el dataset en esta máquina, lo dice y muestra cifras incluidas en el código. Las clases
y los nombres de la página *Run* salen del manifiesto del run (que los escribe desde su `DatasetSpec`);
los grupos de ecosistema de las confusiones son solo de BigEarthNet.

**La web conoce el dataset y la métrica de cada run.** Los metadatos salen del manifiesto del run
(`run_*.json`), de los eventos o de la línea `Configuración:` del log, por ese orden
([detalle](eventos.md#manifiesto-del-run-run_ddmmyyyy_hhmmssjson)). Con ellos:

- **Etiqueta del run:** además de fecha, entorno, dataset, modelo y precisión, añade solo lo que
  no es el valor por defecto: `· ce_emd · seed 43 · train: karolinska · color 0.2 · 512px`
  (pérdida, semilla distinta de 42, hospital, aumentos de color, resolución distinta de 224). Así
  dos runs se distinguen en el selector, en las tablas y en *Compare*.
- **Métrica principal por run** (la de `select_by`; si falta, la del dataset): **QWK** en PANDA,
  **AUC** en MedMNIST y **F1** en BigEarthNet. Runs, Run y Compare usan su nombre y su valor,
  dibujan su curva (también `val_qwk`) y rotulan la pérdida real (BCE, CE, CE + EMD). La
  comparación con el mejor run del dataset (en el resumen de *Run*) y la línea de test por dataset
  de *Runs* nunca mezclan F1 con QWK. Si el CSV de un run antiguo no tiene la columna (p. ej.
  `val_auc`), se usa F1.
- **Paneles por dataset:** la página *Dataset* muestra solo los del dataset del run activo. BigEarthNet conserva los
  suyos (reparto, desequilibrio de clases, un parche por clase). Los demás tienen una vista
  genérica con lo que hay en `logs/`: tarea, clases (y si son ordenadas), tamaños de train y val
  del run, hospitales (`data.providers`), la distribución de clases de la validación y miniaturas
  del panel fijo del monitor (ambas salen de `inspect_<fecha>/`; si el run no lo tiene, la web lo
  dice y no inventa nada).
- **Compare abre con una frase** antes de cualquier gráfica: quién es mejor en la métrica
  principal, por cuánto y si la diferencia es real. Compara en test si todos los runs tienen
  `paravit eval` y, si no, en validación (y lo dice). Si el mejor y el segundo guardaron
  predicciones de test (`eval --save-predictions`, `test_preds_<sello>.npz` junto al log), usa el
  *bootstrap* emparejado de `src/analysis/compare.py` (QWK en tareas ordinales, exactitud en las
  demás; si son grupos de semillas, la media del grupo) y escribe «A beats B on test QWK by +0.021
  (95% CI +0.004 to +0.038)» o «No significant difference». Sin predicciones emparejadas no
  afirma significación: «No paired test predictions to tell whether the gap is real.» Con tres o
  más runs compara los dos mejores. Después añade el coste del mejor frente al segundo («it used
  half the energy and 12 % more time»). Los runs se nombran por lo que los distingue (se quita lo
  que tienen todos en común). Sigue la tabla de **valores finales** (validación, test, duración y
  energía) con el mejor de cada columna en verde y negrita y, con *Hide identical columns*
  (activo), solo los ajustes que difieren entre los runs; las columnas de resultado sin ningún valor
  se ocultan.
- **Compare** trabaja con un dataset cada vez (selector arriba) y **agrupa los runs que solo
  difieren en la semilla**: una fila por configuración con *media ± desviación típica muestral*
  de la métrica principal, la época del mejor valor, el valor final, el AUC y las épocas; las
  curvas por época se dibujan como media con una banda de ±1 desviación (con las épocas a las que
  llegan menos runs por parada temprana, cada punto promedia los runs que llegaron). El
  interruptor «Aggregate runs that differ only in the seed» las desactiva. Dos runs son «solo
  semilla distinta» si coinciden en dataset, modelo, estrategia, entorno, pérdida, hospitales,
  color, resolución, lote, lr, épocas y precisión; un run que no registra su semilla nunca se
  agrupa. La tabla pone la métrica justo después del nombre del run y añade columnas de semillas,
  hospitales, color y resolución; el radar usa las métricas que registraron los runs.

### Lanzar desde la web

La página **Launch** lanza un entrenamiento en la máquina donde corre la web (el panel escucha solo
en 127.0.0.1; para usarlo desde otro equipo, un túnel SSH). Usa el mismo comando que la CLI y
`src/jobs/`: el entrenamiento es un proceso aparte, así que cerrar el navegador no lo para. De
arriba abajo:

1. **Machine.** Las GPU que ve `nvidia-smi` (memoria usada y total, utilización, si hay procesos) y
   el perfil de máquina activo. Sin GPU solo se ofrece la estimación y el comando para copiarlo.
2. **What to train.** Config (las de `configs/` salvo `eval_*`, demo y test), modelo (uno frecuente o
   cualquier nombre de timm), estrategia, GPU, épocas, lote, precisión y semilla. Las estrategias que
   no caben en la máquina no aparecen y su motivo está en la ayuda del selector. Las GPU libres vienen
   preseleccionadas. El **registro** es *Basic* (solo la traza simple), *Full* (monitor, capas, fn e
   inspección, como el preset de `JobSpec`) o *Custom*. *Advanced options* admite las claves `--set`
   que permite `JobSpec` y, si el dataset no tiene runs previos, el número de imágenes para la
   estimación.
3. **Estimate.** Tiempo por época y total, memoria pico por GPU frente a la libre, energía y el error
   típico del predictor en esa GPU (calibrada, extrapolada o con el modelo solo de FLOPs). Se
   recalcula al cambiar cualquier campo. Si no cabe, sugiere lote menor, AMP o *grad checkpointing*.
   Con el monitor o el modo deep activos aparece **Cost of recording**: lo que costaron en runs
   anteriores del mismo modelo (si no, de su familia o los más cercanos, y lo dice), con enlaces a
   esos runs, y la medida controlada de [`inspeccion.md`](inspeccion.md). Es lo medido, no una
   predicción: sin runs comparables lo indica.
4. **Checks.** Los de `preflight()` (formulario, config, dataset, GPU existentes y libres, choque con
   otros jobs) más la memoria. Con uno en rojo el botón queda deshabilitado.
5. **Command.** El comando exacto, con `CUDA_VISIBLE_DEVICES` delante. **Launch** pide confirmación
   y no lanza dos veces el mismo comando en pocos segundos.
6. **Jobs launched from this machine.** Estado, GPU, comando, enlace al run cuando aparece su
   manifiesto, últimas líneas de `output.log` y **Stop** (con confirmación). Se refresca cada 5 s.

### La página Run: un run, del veredicto al detalle

Arriba, un selector con búsqueda. Debajo, siempre visible, el **resumen**: el estado (punto de
color y texto) con la frase del veredicto, cuatro cifras (mejor métrica de validación y su época,
test si existe, duración o fin previsto, y energía si el run usó `--fn energy`), las alertas del
veredicto (las tres primeras) y cómo queda frente al mejor run del mismo dataset («0.012 below the
best PANDA run on validation (…)»). Si el run está en marcha, el resumen y la pestaña abierta se
refrescan solos cada 5 s (solo ese bloque se vuelve a pintar) y hay una barra con las épocas hechas;
al terminar el run, una última vuelta apaga el temporizador. El veredicto sale del flujo de eventos
(`events_*.jsonl`, ver [eventos.md](eventos.md)) o, en los runs antiguos, de su CSV de épocas o de su
log; el estado *Failed* solo se distingue con eventos.

Debajo, **una sola fila de pestañas** y, dentro de cada una, como máximo un control segmentado con
sus vistas. Solo se calcula la pestaña abierta, y cada control pone primero las vistas con datos y
al final las que no los tienen (marcadas «no data»); al elegir una, una frase dice la opción de
entrenamiento que la genera (`--monitor`, `--layers confusion`, `--layers batch-monitor`,
`--fn energy`…).

| Pestaña | Vistas |
|---|---|
| **Progress** | *Curves* (métrica principal con la época del mejor valor y su valor en test, y pérdida), *Pace* (segundos por época y, con `--layers batch-monitor`, rendimiento por lote: muestras/s, espera del DataLoader y tiempo de paso) y *System* (utilización, memoria, potencia, temperatura y reloj por GPU, CPU y RAM del proceso). |
| **Errors** | *Confusion* (de `--layers confusion`: en tareas de una etiqueta, la matriz de confusión con la clase verdadera en filas, el porcentaje por fila y las muestras en cada celda, la diagonal en azul y los errores en naranja, bajo una frase con el error más frecuente y, en ordinal, el porcentaje de errores a un grado; en multietiqueta, los pares de etiquetas con *lift*) y *Per class*, *ROC and PR* (con intervalos *bootstrap* al 95 %), *Calibration* (diagrama de fiabilidad, ECE, pendiente e intercepto), *Clinical* (punto de operación de una clase con sensibilidad, especificidad, VPP, VPN y matriz 2×2), *Subgroups* (solo con `groups.npz`), *Misclassified* (peores errores y matriz de confusión con imágenes) y *Samples* (galería con filtros y trayectoria por época). |
| **Inside the model** | *Architecture* (la figura formal de la familia, coloreada por una métrica), *Layers* (mapas de calor por grupo de capas e histogramas), *Grad-CAM*, *Embeddings* (PCA o UMAP) y *Dynamics* (cartografía de datos y cambios de acierto entre épocas). |
| **Details** | *Settings* (el comando para reproducir el run, tal como lo registró el manifiesto, y su configuración), *Test set* (resultados de `paravit eval`), *Alerts* (la lista completa y filtrable de alertas de salud) y *Log*. |

Las vistas por época (las de *Errors* salvo *Confusion* y *Per class*, y las de *Inside the model*
salvo *Architecture* y *Layers*) usan un deslizador de época; por defecto sigue la última. Si el run
tiene `test_preds_<ts>.npz` (de `eval --save-predictions`), *Errors* añade un selector de fuente,
«Validation» (el monitor) o «Test» (la evaluación): en test funcionan *ROC and PR*, *Calibration*,
*Clinical* y *Subgroups* sobre las predicciones de la evaluación; en tareas ordinales, *Clinical*
añade la tabla de cortes «grado ≥ k». Los datos de inspección se generan con `--monitor`
([inspeccion.md](inspeccion.md)) y se cachean por ruta y fecha de modificación.

![Página Runs](img/web_runs.png)

![Página Run](img/web_run.png)

![Compare](img/web_compare.png)

![Estimate en la web](img/web_estimate.png)

## 8. Un flujo de trabajo completo

Las dos interfaces se complementan: el terminal ejecuta y la web analiza. El flujo seguido en los
experimentos del TFG es el siguiente.

1. **Estimar.** Antes de gastar tiempo de GPU, `paravit estimate` predice el tiempo, la memoria, la
   energía y el coste de la configuración prevista, y avisa si el modelo no entra en la GPU elegida.
2. **Medir la máquina.** `paravit benchmark` comprueba sobre el equipo real el rendimiento, el estado
   del disco y el escalado esperado del paralelismo de datos.
3. **Entrenar.** `paravit train` lanza el entrenamiento con la estrategia y la instrumentación
   elegidas. En una máquina remota, `--dry-run` proporciona el comando exacto que hay que ejecutar.
4. **Analizar.** Los artefactos del entrenamiento se importan en el cuadro de mandos si vienen de otra
   máquina, y las páginas Run, Compare y Predictor permiten estudiar el run,
   compararlo con los demás y contrastar lo predicho con lo medido.

## 9. Las pruebas

```bash
uv run pytest            # más de 1.200 pruebas, también ejecutadas en CI en cada push
```

## 10. Solución de problemas

| Síntoma | Causa | Solución |
|---|---|---|
| `lr '<=' not supported between float and str` | `1e-4` en YAML se lee como texto | Escribir `0.0001` |
| `CUDA not available` con GPU presente | Build de PyTorch más nueva que el driver | Reinstalar con `--index-url .../cu118` (ver sección 1) |
| `CUDA out of memory` | Lote demasiado grande para la VRAM | Reducir `batch_size`; `paravit estimate` predice el lote máximo |
| `Duplicate GPU detected` (NCCL) | Dos procesos DDP en la misma GPU física | NCCL exige 1 proceso = 1 GPU; usar 2 GPU reales o backend gloo |
| `Cannot use ReduceOp.AVG with Gloo` | gloo no implementa la media | Ya mitigado en el código (SUM / world_size); actualizar el repo |
| `Illegal instruction` al importar torch | CPU sin AVX2 (nodos de login antiguos) | Ejecutar en un nodo de cómputo |
| El benchmark estima tiempos muy distintos del run | Subconjunto cacheado en RAM tras la primera época | Esperado en datasets pequeños: el disco deja de ser el límite |
| `[energy] GPU no disponible` | `nvidia-ml-py` no instalado o sin acceso al driver | `uv sync`; el aviso no afecta al entrenamiento |
| La web no muestra un run | Artefactos fuera de `logs/` | Importarlos desde *Dataset → Import* o copiarlos a `logs/` |
