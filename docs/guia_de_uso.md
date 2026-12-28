# ParaViT-Lab — Guía de uso

Manual de referencia: comandos, configuraciones, estrategias, artefactos y solución de problemas.
Para un recorrido guiado desde cero, [primeros pasos](primeros_pasos.md).

Índice:

1. [Instalación](#1-instalación)
2. [Los datos (opcional)](#2-los-datos-opcional)
3. [El CLI `paravit`](#3-el-cli-paravit)
4. [Los ficheros de configuración](#4-los-ficheros-de-configuración)
5. [Las estrategias de entrenamiento](#5-las-estrategias-de-entrenamiento)
6. [Artefactos: qué produce un entrenamiento](#6-artefactos-qué-produce-un-entrenamiento)
7. [La web](#7-la-web)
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
y la web lee los resultados reales ya incluidos en `logs/`. La GPU (NVIDIA) solo es necesaria
para entrenar o ejecutar el benchmark, y el dataset solo para entrenar o evaluar.

> **Nota (GPU con driver antiguo):** `uv sync` instala la build de PyTorch más reciente. Si el
> driver de la máquina no la soporta (por ejemplo CUDA 12.0 con driver 525), reinstalar con la
> variante adecuada: `uv pip install torch torchvision --index-url
> https://download.pytorch.org/whl/cu118 --force-reinstall`.

## 2. Los datos (opcional)

Cada dataset tiene una ficha con su descarga, su licencia y su configuración:
[MedMNIST](datasets/medmnist.md) (el más rápido para empezar), [PANDA](datasets/panda.md) y
[BigEarthNet-S2](datasets/bigearthnet.md). Las rutas de cada equipo se ponen una vez en un
[perfil de máquina](#perfiles-de-máquina-y---set), no en cada configuración.

### BigEarthNet-S2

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

| Comando | Qué hace | ¿Necesita GPU? |
|---|---|---|
| `doctor` | Comprueba que la máquina está lista: Python, torch, GPU, rutas y disco | No |
| `menu` | Menú interactivo: pregunta la acción y los parámetros paso a paso | No |
| `estimate` | Predicción **analítica** de tiempo, memoria, energía y coste | No |
| `benchmark` | Medición **empírica** en la máquina: rendimiento, memoria, disco y escalado con DDP | Sí |
| `train` | Entrenamiento con la estrategia elegida | Sí (o CPU, más lento) |
| `jobs` | Entrenamientos lanzados en segundo plano: estado, registro y parada | No |
| `eval` | Evalúa un checkpoint, o un conjunto de ellos, sobre test o validación | Sí (o CPU, más lento) |
| `predict` | Clasifica imágenes sueltas o carpetas con un checkpoint entrenado | Sí (o CPU, más lento) |
| `compare-preds` | Compara dos grupos de runs desde sus predicciones de test, con *bootstrap* emparejado | No |
| `select-ensemble` | Elige un conjunto de runs solo con validación y lo evalúa una vez en test | No |
| `runs` | Tabla de los entrenamientos registrados con la métrica principal de cada uno | No |
| `health` | Estado, veredicto y alertas de un run, en texto o JSON | No |
| `report` | Informe HTML autocontenido de un run | No |
| `compact` | Guarda los runs terminados en menos espacio, sin perder datos | No |
| `arch` | Descripción formal de una red: tabla por etapas y figura | No |
| `download` | Descarga los pesos de una red de timm o un subconjunto de MedMNIST | No |
| `web` | Abre la web en `http://127.0.0.1:8600` | No |

### `estimate` — predecir sin entrenar

```bash
uv run paravit.py estimate --model vit_base_patch16_224 --gpu "Tesla T4" \
    --strategy ddp --n-gpus 2 --precision amp
```

Devuelve el titular (s/época, aceleración, VRAM, energía, cuello de botella) y las tablas con las
fórmulas de tiempo `max(cómputo, I/O) + sincronización`, memoria, energía, calidad esperada,
escalado de 1 a 8 GPU y coste en proveedores de nube. La derivación completa del modelo está en
[`docs/performance_model.md`](performance_model.md).

`--model` acepta cualquier modelo de timm. Los seis de la tabla del predictor ya traen sus datos;
el resto se perfila automáticamente (parámetros, FLOPs y bytes que guarda para el paso hacia atrás,
medidos sin GPU), lo que se indica en la salida. Para esos modelos se pueden ajustar `--in-chans`,
`--num-classes` e `--img-size`.

Si la configuración se parece a las ya entrenadas, añade un **rango probable** del tiempo
([de dónde sale](performance_model.md#11-rango-probable-del-tiempo-24122026)). En `amp` y `fp32` la velocidad
sale de medidas en una RTX 3060 Ti, una T4 y una V100; en otras GPU se traslada con su ficha técnica, y
en `bf16` y `tf32` es solo orientativa. ConvNeXt en `fp32` tarda más de lo predicho, y la salida lo avisa.

```text
vit_base_patch16_224 · Tesla T4 · ddp ×2 · amp · 5,000 imgs/epoch
63 s/epoch (43 s train + 20 s val) · 1.17× (58% eff) · 4.5 GB/GPU fits · total 15.6 min for 15 ep
~2.2 Wh/epoch (32 Wh total) · bottleneck io
```

Aquí el límite es leer las imágenes del disco, no la GPU: por eso la segunda GPU aporta poco. Con las
imágenes ya en memoria, se le pasa un rendimiento medido y el resultado cambia.

`fsdp` se rechaza con un mensaje: todavía no hay medidas suficientes para predecirlo.

### `benchmark` — medir la máquina real

```bash
uv run paravit.py benchmark --batch-sizes 32,64 --epochs 15
uv run paravit.py benchmark --model resnet50 --batch-sizes 32,64
```

Usa datos sintéticos (no necesita el dataset para medir) y genera un informe de texto y un CSV en
`logs/<entorno>/benchmark/`, que la web muestra en *Predictor → Benchmarks* (también se puede
lanzar desde la web, en *Lanzar*). Con
`--convergence-study` añade un estudio de convergencia con datos reales (requiere el dataset). El batch que
sugiere (*gradient noise scale*, McCandlish et al. 2018) es el tamaño a partir del cual un batch mayor ahorra
cada vez menos pasos, medido tras el mini-entrenamiento. Es orientativo y tiende a quedarse corto, porque crece
al entrenar: en DermaMNIST con ViT-Ti preentrenada, unos 3 al empezar y unos 230 tras una época. El estudio
empieza con los pesos de la configuración (`model.pretrained`); hasta el 24/12/2026 eran siempre aleatorios.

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
| `--monitor` | | Monitor de predicciones: en cada época guarda qué predice el modelo para un subconjunto fijo de validación (con miniaturas), su pérdida por imagen, mapas Grad-CAM y estadísticas por capa; los *embeddings*, solo en algunas épocas (`monitor.embeddings_every`, [detalle](inspeccion.md)). No cambia el entrenamiento |
| `--xray` | | Radiografía: en cada época inspeccionada guarda una muestra seguida bloque a bloque (energía y cambio de cada token, atención por cabeza y *rollout*) y un paso de entrenamiento módulo a módulo (estadísticos, gradientes y tiempos medidos). Implica `--monitor`; se ajusta con `monitor.xray` ([detalle](inspeccion.md), [diseño](diseno_radiografia.md)) |
| (config) `monitor.alerts` | | Alertas en el flujo de eventos (NaN, divergencia, sobreajuste, gradientes, atención o tokens colapsados, neuronas apagadas, cuello de I/O, GPU al límite); activas por defecto, `monitor.alerts.enabled: false` las apaga y cada umbral se ajusta ([detalle](inspeccion.md#alertas)) |
| `--n-gpus`, `--nnodes`, `--node-rank`, `--master-addr`, `--master-port` | | Coordinación multi-GPU y multi-nodo |
| `--dry-run` | | Imprime el comando final sin ejecutarlo |
| `--detach`, `--queue`, `--gpus` | | Lanza en segundo plano como un job, o lo pone en la cola (ver abajo) |

Los scripts de `scripts/` (`train_single_gpu.py`, `train_ddp.py`, `train_model_parallel.py`,
`train_heterogeneous_ddp.py`) pueden ejecutarse también directamente: son envoltorios del mismo
lanzador y aceptan las mismas opciones, más `--metrics` (reporteros individuales de métricas),
`--batch-log-every` y las propias de cada estrategia (`--devices` y `--split-block` en
`model_parallel`).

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

### Cola de trabajos: `--queue` y `paravit jobs queue`

```bash
# En vez de lanzar, se añade a la cola; arranca solo cuando no hay ningún job en marcha
uv run paravit.py train --strategy single --config configs/train.yaml --epochs 20 --queue
uv run paravit.py train --strategy ddp --config configs/train.yaml --gpus 0,1 --queue

uv run paravit.py jobs queue             # pendientes en orden, estado del trabajador y últimos lanzados
uv run paravit.py jobs queue --remove <id>
uv run paravit.py jobs queue --pause     # no se lanza nada nuevo (el job en curso sigue)
uv run paravit.py jobs queue --resume
```

`--queue` valida igual que `--detach` (misma lista blanca y mismas opciones no admitidas) y deja la
entrada en `jobs/queue/`. Un trabajador aparte (se arranca solo al encolar si no hay uno vivo; solo
puede haber uno) toma la primera entrada cuando ningún job corre, la revalida, la lanza como un job
normal (`jobs list`, `jobs log`…) y espera a que acabe; cuando la cola se vacía, sale. Un job de la
cola que falla no detiene la cola, y una entrada que ya no pasa la validación (por ejemplo, su
config desapareció) se descarta con su motivo, visible en `jobs queue` y en la página Launch. La
web (Launch, «Add to queue») usa la misma cola.

#### Barridos: el mismo entrenamiento con varios valores

```bash
uv run paravit.py train --config configs/train.yaml --queue --sweep training.lr=0.0001,0.0003,0.001
uv run paravit.py train --config configs/train.yaml --queue --sweep seed=1,2,3
uv run paravit.py jobs sweeps                 # qué pasó con cada valor
uv run paravit.py jobs sweeps --cancel <id>   # quita de la cola los que no han empezado
```

`--sweep` pone en la cola un entrenamiento por valor (de 2 a 12) y no cambia nada más. Sirven los campos
`model`, `seed`, `batch_size`, `precision` y `epochs`, y las claves de config que admite `--set` en un job,
salvo el tamaño de imagen (imagen y red cambian juntas). Con `--dry-run` enseña los comandos sin encolar. En la web está en *Lanzar*, "Varios a la vez"
([`web_v2.md`](web_v2.md), "Barridos").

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
agregada, con el AUC macro y, en tareas ordinales, el QWK) que la web muestra en el resumen del run.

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

```bash
uv run paravit.py explain imagen.png --checkpoint checkpoints/local/single/swin_t/RUN --out mapas/
```

`explain` clasifica igual y además enseña **en qué partes de la imagen se apoya la respuesta**: tapa la imagen
por partes, vuelve a preguntar al modelo y comprueba si el mapa señala algo de verdad. Deja en `--out` una
imagen coloreada por entrada y `explain.json`. Método, límites y coste en [explicar.md](explicar.md).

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

### `compact` — menos espacio, los mismos datos

```bash
uv run paravit.py compact --dry-run    # cuánto liberaría
uv run paravit.py compact              # lo hace
```

Comprime los eventos de los runs terminados (`events_*.jsonl.gz`, la cuarta parte) y guarda una sola
vez los ficheros de inspección que se repiten de un run a otro. No toca lo escrito en las últimas 24
horas ni borra información. Cada entrenamiento lo hace al terminar, así que solo hace falta a mano la
primera vez. Para volver a ver los eventos como texto: `zcat events_<sello>.jsonl.gz`.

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
  ema_decay: null                       # opcional: media móvil de los pesos, p. ej. 0.999 (ver «Media de pesos»)
  max_hours: null                       # opcional: termina bien antes de pasar de estas horas
  max_energy_wh: null                   # opcional: lo mismo con la energía de la GPU, en Wh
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

### Media de pesos y presupuesto

Dos decoradores que actúan sobre el entrenamiento, desactivados por defecto. Se activan en el YAML,
con `--set` o en las opciones avanzadas de Launch:

```bash
uv run paravit.py train --config configs/medmnist_derma_local.yaml --set training.ema_decay=0.999
uv run paravit.py train --config configs/train.yaml --set training.max_hours=8.5
```

- `training.ema_decay: d` (entre 0 y 1, habitual 0,999): guarda una **media móvil de los pesos**
  (EMA) que se actualiza tras cada paso del optimizador, y **valida y guarda esa media** en vez de
  los pesos del último paso. El entrenamiento no cambia (mismas pérdidas y mismos pasos); cambia lo
  que se evalúa. `best.pt` y `last.pt` llevan la media en `model_state_dict`, así que `eval` y
  `predict` la usan sin hacer nada; `last.pt` añade los pesos de entrenamiento para que `--resume`
  siga exactamente donde estaba (reanudar desde `best.pt`, o con `checkpoint.keep: all`, que no
  guarda `last.pt`, parte de la media y avisa). Cuesta una copia más de los pesos en la GPU (unos 0,35 GB en
  ViT-B), que el predictor no cuenta. En runs muy cortos la media va por detrás de los pesos y
  puede validar peor. Con un *learning rate* que ya baja hasta casi cero la ganancia puede ser nula:
  en ViT-Ti sobre DermaMNIST (5 épocas, 3 semillas, `0.99`) el mejor AUC cambió entre −0,0008 y
  +0,0004, sin coste apreciable de tiempo. No se admite con `fsdp` ni con `--trace deep` (batch-table).
- `training.max_hours: h` y `training.max_energy_wh: e`: **presupuesto** del run. Al acabar cada
  época suma lo gastado y lo que costó la época más cara; si no cabe otra, el run termina ahí, con
  su checkpoint, sus métricas y su log completos, en vez de que lo corte la sesión de Kaggle o el
  `--time` de Slurm. Sigue luego con `--resume` (cada run tiene su propio presupuesto). El tiempo
  cuenta desde que el entrenador está construido: conviene dejar unos minutos de margen para la
  carga de datos. La primera época se hace siempre. La web lo cuenta como
  «parado por su presupuesto» y Compare no usa su coste como el de un entrenamiento completo. La energía sale del contador de la propia GPU
  (Volta o posterior; suma las de todos los ranks) e incluye a cualquier otro proceso que la use.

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

## 5. Las estrategias de entrenamiento

| Estrategia | Qué reparte | Cuándo usarla |
|---|---|---|
| `single` | Nada: una GPU | El caso base |
| `ddp` | Los datos; cada GPU tiene el modelo entero | El modelo cabe en una GPU y se quiere ir más rápido |
| `fsdp` | Los datos y también los pesos | El modelo cabe justo o no cabe con `ddp` |
| `model_parallel` | Las capas, en serie | El modelo no cabe en una GPU |
| `pipeline` | Las capas, con las dos GPU trabajando a la vez | Como la anterior, pero además acelera |
| `heterogeneous` | Los datos entre GPU y CPU | Estudiar hardware desigual; no acelera |

El tiempo, la memoria y la calidad medidos de casi todas están en
[estrategias en 2 × T4](estrategias_t4.md).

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

**Paralelismo de modelo (`model_parallel`).** Parte el ViT en dos etapas, una por GPU
(`--split-block` en el script elige el punto de corte). No acelera (etapas en serie), pero permite
entrenar modelos que no entran en una sola GPU: vit_large (303 M parámetros) desborda una T4 y
entrena partido entre dos.

***Pipeline* (`pipeline`).** El mismo corte en dos etapas, pero cada lote se divide en micro-lotes
(`--micro-batches`, 4 por defecto) para que las dos GPU trabajen a la vez, como GPipe. Con ViT-B en
2 × T4 da 1,63× y es la estrategia que menos memoria usa por GPU.

```bash
uv run paravit.py train --strategy pipeline --micro-batches 4 --precision amp
```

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
| `events_*.jsonl` | Flujo de eventos del run ([esquema](eventos.md)): lo que lee la página *Run*. Un día después de terminar el run pasa a `events_*.jsonl.gz` (`paravit compact`) |
| `inspect_<fecha>/` | Con `--monitor`: predicciones por imagen y Grad-CAM por época, y *embeddings* de algunas ([formato](inspeccion.md)), y con `--xray` la pareja `xray_`/`step_` de cada época; no se versiona |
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
entrenamiento continúa; si falla `best.pt`, el run aborta. La web descubre los runs automáticamente; los
entrenados en otra máquina se importan desde la sección *Dataset → Import* subiendo un zip de esos
ficheros.

## 7. La web

```bash
./paravit web                                                   # http://127.0.0.1:8600
./paravit web --check                                           # comprueba que todas las páginas contestan
```

`./paravit` usa el entorno completo (`.venv`) si está instalado y, si no, uno pequeño sin PyTorch, que basta para verla. La interfaz
construida viene con cada versión publicada; tras cambiarla: `(cd frontend && pnpm install --frozen-lockfile && pnpm build)`.
Para verla en otro equipo con los mismos datos, `paravit share` y `paravit receive` ([portatil.md](portatil.md)).

La web lee `logs/` y escucha solo en `127.0.0.1`; para usarla desde otro equipo, un túnel SSH. Al
arrancar muestra un enlace con un código de un solo arranque: quien abra la web con ese enlace puede
lanzar y parar entrenamientos y benchmarks y descargar datasets y redes. Con `--read-only` nadie
puede. La interfaz está en inglés y en español, en claro, en oscuro o según el sistema.

En `/` se ve primero la portada: las imágenes de los datasets en una órbita 3D (se puede parar), lo
que hace la aplicación y, debajo, la lista de runs.

| Página | Para qué |
|---|---|
| **Runs** | Entrenamientos en curso, una tarjeta por dataset con su mejor resultado (al pulsarla filtra la lista) y los runs por días, con su curva de validación |
| **Run** | Un entrenamiento: resumen, consola mientras entrena, curvas y reproducción época a época, errores, interior del modelo y registro |
| **En curso** | Entrenamientos y benchmark en marcha, cola, trabajos lanzados desde la web, clústeres remotos y avisos del navegador |
| **Comparar** | Hasta 12 runs de un mismo dataset, elegidos en tarjetas: si la diferencia es significativa, qué ajustes cambian, cuánto cuesta cada uno y qué imágenes acierta cada cual |
| **Lanzar** | Pestaña de entrenamiento (formulario, estimación y comprobaciones) y pestaña de benchmark de esta máquina |
| **Predictor** | Tiempo, memoria y energía de una configuración, con su rango probable; los ajustes recomendados para una red, unas GPU y unas horas (*Elegir ajustes*); su error frente a runs reales y los informes de benchmark |
| **Dataset** | Clases, particiones y resultados de cada dataset; en *Explorar*, buscar en Hugging Face y descargar uno para entrenar con él, o los de MedMNIST |
| **Modelos** | Catálogo de redes a la misma escala y ficha de cada una; en *Explorar*, todo timm por familias y redes para probar |
| **Espacio** | Qué ocupa cada run en `logs/` y `checkpoints/`, y borrar los pesos que ya no hagan falta |

**Explorar.** Los datasets de Hugging Face se buscan por texto o por tema (en inglés se encuentra más); al abrir uno
se ve si tiene clases, cuántas imágenes hay de cada una y su licencia, sin descargarlo ni tener cuenta. Con *Descargar* queda listo para
entrenar; su página dice de dónde salen sus particiones y si repiten imágenes ([detalle](datasets/huggingface.md)). Las
redes de timm están por familias, con un [dibujo de su forma](modelos/README.md#explorar-y-descargar-redes-de-timm).

Cada recomendación dice su motivo. Una descarga sigue aunque se cierre la web, y
después se puede abrir *Lanzar* ya relleno con ese dataset o esa red. Desde el terminal es
`uv run paravit.py download model|dataset|hub <nombre>` ([MedMNIST](datasets/medmnist.md#descarga),
[Hugging Face](datasets/huggingface.md), [modelos](modelos/README.md#explorar-y-descargar-redes-de-timm)).

**Benchmark.** Se lanza en *Lanzar* y solo arranca si la GPU está libre. El informe queda en `logs/`
y se abre en *Predictor*, pestaña *Benchmarks*.

**Esperado y medido.** El resumen de un run pone, para una época típica, lo que dice el predictor, lo
que midió un benchmark y lo que hizo el run. El benchmark solo se usa si coincide en red, GPU, tamaño
de imagen, opciones de memoria, lote y precisión. Si falta algo, la página dice qué.

![Página Runs](img/web/runs.png)

![Comparación de dos runs](img/web/comparar.png)

![Un paso de entrenamiento, módulo a módulo](img/web/radiografia.png)

![Cómo aprende: las imágenes de validación como nube en 3D](img/web/nube.png)

![Bloque a bloque: las imágenes en una lámina por bloque de la red](img/web/laminas.png)

![Relieve de errores: cada imagen a la altura de su error](img/web/relieve.png)

![Imagen a imagen: dos runs ante las mismas imágenes](img/web/frente.png)

![Dónde se decide la respuesta, bloque a bloque](img/web/bloques.png)

![Predicción de una configuración, con su rango probable](img/web/predictor.png)

**En qué se apoya una respuesta.** En *Errores* → *Muestras* (runs con `--monitor`) y en *Probar una imagen*,
un botón tapa la imagen por partes y colorea las que sostienen la respuesta del modelo. Necesita los pesos
guardados del run. Dice qué usa el modelo, no si hace bien en usarlo ([cómo leerlo](explicar.md)).

**Ver cómo aprende un modelo.** *Dentro del modelo* se abre con las imágenes de validación como puntos en 3D
(runs con `--monitor`): al reproducir el entrenamiento, si va bien, las de una misma clase se van juntando. Sirve para ver qué clases se
confunden y qué imágenes conviene revisar; al pulsar un punto se ve su foto ([cómo se calcula](diseno_nube.md)).

**Saber si una imagen es de las que la red conoce.** En la misma nube, *Una imagen propia* coloca cualquier imagen entre las de
validación y avisa si no se parece a ninguna. Una red responde siempre, también ante lo que nunca ha visto
([cuánto acierta el aviso](diseno_nube.md#5-una-imagen-propia)). Necesita los pesos guardados del run.

**Ver qué hace cada bloque.** *Cómo aprende* → *Bloque a bloque* pone las mismas imágenes en una lámina por bloque de la red.
Dice en cuáles se separan las clases y cuáles apenas ha cambiado el entrenamiento, que son los candidatos a congelar
([cómo se calcula](diseno_laminas.md)).

**Encontrar dónde falla.** *Cómo aprende* → *Relieve de errores* da a cada imagen la altura de su error. Las zonas que no se hunden
son grupos que la red no distingue; las imágenes altas entre otras acertadas son casos raros o etiquetas que conviene mirar
([cómo se calcula](diseno_relieve.md)). Funciona también con los runs antiguos con `--monitor`.

**Elegir entre dos runs, o juntarlos.** *Comparar* → *Imagen a imagen* pone dos runs ante las mismas imágenes de validación: cuáles
acierta cada uno, si la diferencia puede ser casualidad y si la media de los dos mejora al mejor ([cómo se calcula](diseno_frente.md)).
Hacen falta dos runs con `--monitor` del mismo dataset.

**Saber cuánta red hace falta.** *Dentro del modelo* → *Cómo funciona* → *Dónde se decide* dice en qué bloque queda
decidida la respuesta de cada imagen y qué clases necesitan llegar hasta el final. Si casi todo se decide mucho antes, puede
bastar una red con menos bloques ([cómo se mide](diseno_bloques.md)). En runs con `--monitor` desde la 1.20.0; a los demás se les puede añadir.

**Saber qué fue mal.** *Dentro del modelo* → *Diagnóstico* contesta en frases cortas si al run le faltó entrenar, si
memoriza, qué clase falla o si la GPU espera por los datos, con lo que conviene hacer y un enlace a la gráfica que lo
enseña ([de dónde salen los límites](diagnostico.md)). *Capa a capa* tiene todas las medidas.

Las pestañas *Errores* y *Dentro del modelo* necesitan datos que se capturan al entrenar: `--monitor`
para las predicciones, Grad-CAM y estadísticas por capa, y `--xray` para la radiografía y la red en
3D ([inspección](inspeccion.md)). La red en 3D dibuja la arquitectura del run y recorre cada pieza con
los valores medidos ([contrato](diseno_red3d.md)). Cuando faltan, la página dice qué opción los
genera. La arquitectura y la API están en [la web por dentro](web_v2.md).

**Mirar un dataset antes de entrenar.** En su página, *Antes de entrenar* → **Mirar el dataset** (o `uv run paravit.py map
medmnist_derma`) coloca sus imágenes en 3D con una red preentrenada que ya esté descargada. Dice qué clases van a costar, qué
imágenes conviene mirar, si test se parece a val y qué acierto hay que superar ([cuánto acierta](diseno_mapa.md)).

![Antes de entrenar: las imágenes de PathMNIST vistas por una red preentrenada](img/web/mapa.png)

**Saber qué run compensa.** En la misma página, debajo de *Mejores runs*, cada punto es un run terminado: a la derecha los que más
tardaron, arriba los que más alcanzaron. La frase dice cuánto costó el mejor y cuál se queda cerca en bastante menos tiempo (al
menos una cuarta parte menos). *Cerca* es 0,02, o 0,005 si la métrica es el AUC. Solo se comparan tiempos de la misma máquina, y
hacen falta tres runs terminados en ella. Mira la validación; para dar una diferencia tan pequeña por buena hacen falta varias semillas.

**Completar un run que ya terminó.** Si el run conserva sus pesos, el botón **Calcularlo** (o `uv run paravit.py inspect <id>`)
añade en unos segundos la nube, los errores y dónde se decide cada respuesta, sin volver a entrenar. Es de una sola época, y
antes de guardar comprueba que los pesos dan los resultados del run
([qué se puede recuperar](inspeccion.md#completar-un-run-ya-terminado-paravit-inspect)).

**Traer runs de otra máquina:** en *Runs*, el botón **Importar runs** recibe un zip con la carpeta `logs/`
de esa máquina (por ejemplo, la salida de un kernel de Kaggle). Cada run va a su carpeta y lo que ya
está no se cambia. Desde el terminal, con un zip o una carpeta ya descargada:

```bash
uv run paravit.py import salida_kaggle.zip
```

## 8. Un flujo de trabajo completo

Las dos interfaces se complementan: el terminal ejecuta y la web analiza. El flujo seguido en los
experimentos del TFG es el siguiente.

1. **Estimar.** Antes de gastar tiempo de GPU, `paravit estimate` predice el tiempo, la memoria, la
   energía y el coste de la configuración prevista, y avisa si el modelo no entra en la GPU elegida.
2. **Medir la máquina.** `paravit benchmark` comprueba sobre el equipo real el rendimiento, el estado
   del disco y el escalado esperado del paralelismo de datos.
3. **Entrenar.** `paravit train` lanza el entrenamiento con la estrategia y la instrumentación
   elegidas. En una máquina remota, `--dry-run` proporciona el comando exacto que hay que ejecutar.
4. **Analizar.** Los artefactos del entrenamiento se importan desde el panel clásico si vienen de otra
   máquina, y las páginas Run, Comparar y Predictor permiten estudiar el run,
   compararlo con los demás y contrastar lo predicho con lo medido.

## 9. Las pruebas

```bash
uv run pytest -q         # más de 3.000 pruebas en CPU, las mismas que ejecuta la CI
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
| La web no muestra un run | Artefactos fuera de `logs/` | Importarlos con *Runs → Importar runs* o `paravit import` |
