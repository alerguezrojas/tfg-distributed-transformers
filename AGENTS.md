# AGENTS.md

Instrucciones para agentes de código (Claude Code, Codex, Copilot, Cursor…) que trabajen en este
repositorio. Lo imprescindible está aquí; el detalle vive en `docs/` y se consulta bajo demanda.

## Qué es

**ParaViT-Lab** (`paravit`): framework para entrenar Vision Transformers (timm) de forma
distribuida y **predecir** su coste (tiempo, memoria, energía) antes de entrenar. Nació como TFG
(Universidad de La Laguna; autor Alejandro Rodríguez Rojas, tutor Francisco Almeida). La versión
entregada está etiquetada como **`v1.0-tfg`** (12/07/2026).

**Fase actual (desde oct. 2026):** trabajo de continuación, sin prisa, con vistas a una
**publicación**. Las líneas de trabajo están en [`docs/roadmap.md`](docs/roadmap.md): soporte
multi-dataset y mejora del predictor analítico con medidas de más máquinas.

## Comandos

```bash
uv sync                                  # entorno (Python 3.12, gestionado con uv)
uv run pytest -q                         # tests: solo CPU, sin GPU ni dataset (~1,5 min)
uv run paravit.py --help                 # CLI: train | estimate | benchmark | eval | predict | explain | compare-preds | select-ensemble | arch | runs | report | health | inspect | map | copies | share | receive | compact | import | web | download | menu
uv run paravit.py estimate --model vit_base_patch16_224 --gpu "Tesla T4" --strategy ddp --n-gpus 2
uv run paravit.py train --strategy single --config configs/train.yaml --dry-run   # ver el comando sin ejecutar
./paravit web                            # la web en 127.0.0.1:8600, también en un clon sin instalar nada (docs/portatil.md)
```

Entrenar de verdad necesita GPU y el dataset (rutas en `configs/*.yaml`). Para probar el código
basta un modelo pequeño: `--model vit_tiny_patch16_224 --epochs 1`.

## Mapa del código

| Ruta | Responsabilidad |
|---|---|
| `src/data/` | Fichas de dataset (`DatasetSpec`) y su registro por nombre (`data.name`): BigEarthNet, MedMNIST, PANDA y los traídos de Hugging Face (`hf_store.py`, `hf_images.py`; más SICAPv2 y Arvaniti, solo validación externa); `image_io.py` lee imágenes sueltas (`predict`) |
| `src/explore/` | Datasets y explorar (sin torch): datos de esta máquina según los perfiles (`data_paths.py`, `dataset_*.py`), catálogo de redes de timm (`timm_catalog.json`, `timm_shapes.json`, `catalog.py`, `families.py`), de datasets de MedMNIST y buscador de Hugging Face (`hub.py`; `hub_fetch.py` trae uno para entrenar, [cómo](docs/datasets/huggingface.md)), lo ya descargado (`local.py`), la descarga verificada (`fetch.py`) y las copias entre particiones (`copies.py` sobre `src/analysis/copies.py`; `paravit copies`, [cómo](docs/datasets/copias.md)) |
| `src/models/` | `arch_spec.py` (descripción formal de la red leída del modelo, para la figura de `src/views/arch_figure.py`), `TimmClassifier` (backbone + cabeza), registro de backbones no timm (`backbones.py`: `BackboneSpec`, `hf:`; [guía](docs/modelos/README.md)), `cards.py` + `sheets.json` (fichas de la página Modelos; las cifras las mide `scripts/build_model_sheets.py`), `elastic.py` (MatViT: ViT de timm con FFN anidado y sus submodelos; `scripts/elastic_cost_study.py` mide su coste), optimizador LLRD, `ModelParallelViT` |
| `src/training/` | `Trainer` y subclases por estrategia (DDP, heterogéneo, model-parallel), `TrainingSessionBuilder`, tareas (`tasks.py`), pérdidas, métricas |
| `src/training/fsdp_trainer.py` | Estrategia `fsdp` (FSDP2): `shard_model` (bloques de `xray.block_modules` + raíz, antes del optimizador), `FSDPTrainer`, checkpoints completos desde el rank 0 |
| `src/training/ddp_options.py` | Opciones solo de `ddp`: ZeRO-1 (`distributed.zero_optimizer`) y compresión del gradiente (`distributed.comm_hook`) |
| `src/training/strategies.py`, `launch.py` | Registro de estrategias (`StrategySpec`: lanzamiento, entorno, loaders, `with_*`, línea `Configuración:`) y lanzador común (`build_parser`, `main`) que usan los `scripts/train_*.py` y la CLI |
| `src/training/decorators/` | Decoradores GoF: controladores (`EpochController` → tracing/deep) y aspectos (plot, hooks, confusion, batch-monitor, reporters); `ema.py` y `budget.py` actúan sobre el entrenamiento (config `training.ema_decay`, `max_hours`, `max_energy_wh`; en todos los ranks) |
| `src/training/events.py` | Observadores del bucle (`TrainingListener`) y flujo de eventos `events_*.jsonl` ([esquema](docs/eventos.md)) |
| `src/training/monitor.py`, `xray.py` | Monitores de inspección (`--monitor`: predicciones, capas, arquitectura) y radiografía (`--xray`: una muestra bloque a bloque y un paso módulo a módulo con eventos CUDA; [contrato](docs/diseno_radiografia.md)) |
| `src/training/flow.py`, `src/api/flow.py` | La red en 3D (con `--xray`): fotos de una imagen dentro de la ViT durante el entrenamiento (atención y todas las neuronas) y sus matrices completas ([contrato](docs/diseno_red3d.md)) |
| `src/analysis/diagnosis.py`, `src/api/diagnosis.py` | *Diagnóstico* (Dentro del modelo): siete preguntas sobre un run con su respuesta y qué hacer ([límites](docs/diagnostico.md)) |
| `src/training/depth.py`, `src/analysis/depth.py`, `src/api/depth.py` | *Dónde se decide* (con `--monitor`): qué respondería la red tras cada bloque y en cuál queda decidida cada imagen ([diseño](docs/diseno_bloques.md)) |
| `src/analysis/dataset_map.py`, `src/explore/maps.py`, `src/api/dataset_map.py` | *Antes de entrenar* (página del dataset, `paravit map`, `scripts/map_dataset.py`): un dataset visto por una red preentrenada, con sus vecinas en train ([diseño](docs/diseno_mapa.md)) |
| `src/analysis/cloud.py`, `src/api/cloud.py` | *Cómo aprende* (con `--monitor`): las imágenes de validación como nube en 3D, época a época, y cuántos vecinos son de su clase ([diseño](docs/diseno_nube.md)) |
| `src/analysis/sheets.py`, `relief.py` y sus `src/api/` | *Bloque a bloque* y *Relieve de errores* (en *Cómo aprende*): las mismas imágenes en láminas, una por bloque ([diseño](docs/diseno_laminas.md)), y a la altura de su error ([diseño](docs/diseno_relieve.md)); lo común a las tres vistas, en `src/api/followed.py` y `components/inside/film.tsx` |
| `src/analysis/duel.py`, `src/api/duel.py` | *Imagen a imagen* (en *Comparar*, runs con `--monitor`): dos runs ante las mismas imágenes, con su prueba de casualidad ([diseño](docs/diseno_frente.md)) |
| `src/training/afterwards.py`, `src/runs/weights.py` | Completar un run ya terminado con los pesos que guardó (`paravit inspect`, `scripts/inspect_run.py`; desde la web, `src/jobs/inspections.py`): solo escribe si los pesos dan lo que el run guardó ([qué comprueba](docs/inspeccion.md#completar-un-run-ya-terminado-paravit-inspect)) |
| `src/training/checkpoints.py` | Política de checkpoints: carpeta por run, `best.pt`/`last.pt` (`checkpoint.keep`), escritura atómica y `resolve_checkpoint` |
| `src/training/fn_decorators.py` | Decoradores `@` de Python: `timed`, `measure_energy`, `retry_on_cuda_oom`, `retry` (fallos pasajeros de red o disco) |
| `src/performance_model.py` | **Predictor analítico** (puro: sin torch, sin GPU, sin I/O). Fórmula maestra en [`docs/performance_model.md`](docs/performance_model.md); con AMP y fp32, throughput de tres términos (cómputo + tráfico de memoria + coste por paso, `THROUGHPUT_FITS` y `THROUGHPUT_FITS_FP32`, §8) |
| `src/explain.py` | Qué partes de una imagen sostienen la respuesta (oclusión, con su comprobación): `paravit explain`, `scripts/predict.py --explain`, *Probar una imagen* y las muestras de *Errores* ([guía](docs/explicar.md)) |
| `src/prediction_range.py` | Entre qué valores quedará el tiempo predicho, según el error en los runs reales (puro; §11 de `docs/performance_model.md`, `scripts/prediction_range_study.py`) |
| `src/recommend.py` | Qué batch, estrategia y precisión usar con una red, unas GPU y un tiempo: compara predicciones de `performance_model` (puro); pestaña *Elegir ajustes* de Predictor |
| `src/analysis/` | Análisis puro (NumPy) de los datos de inspección: curvas, calibración, umbrales, confusión, dinámica, proyección, `compare.py`/`ensemble.py` (comparar y elegir conjuntos de runs), `worth.py` (qué run compensa), `throughput_model.py`, `block_time.py` (modelo de tres términos bloque a bloque contra la radiografía), `inspection_cost.py` (coste medido del monitor y del modo deep que muestra Launch); lo usa la web |
| `src/benchmark/` | Benchmark empírico en la máquina real (Facade `BenchmarkChecker`) |
| `src/jobs/` | Lanzar entrenamientos como procesos aparte (sin torch): `JobSpec` (validación por lista blanca), `runner` (`launch`/`status`/`stop`, carpeta `jobs/<id>/`), `hardware` (GPU por `nvidia-smi`), `preflight`, `job_queue` + `queue_worker` (cola: un trabajador de instancia única lanza de uno en uno), `sweeps` (barridos: un ajuste, varios valores, sobre la cola); `paravit train --detach`/`--queue` y `paravit jobs`; `downloads.py`, `benchmarks.py` y `reports.py` lanzan igual las descargas, los benchmarks y los informes de la web |
| `src/log_storage.py` | Cómo se guardan los ficheros grandes de un run: `compact` (eventos a `.jsonl.gz` y repetidos con enlaces duros, sin pérdida; `paravit compact` y al terminar cada entrenamiento) y su lectura; los eventos se buscan con `event_files` y se abren con `open_events`, nunca con `open` |
| `src/disk_usage.py` | Qué ocupa cada run en `logs/` y `checkpoints/` (cada inodo una vez) y borrado de sus `.pt`, uno a uno y contra la lista que se vio (página Espacio de la web, `src/api/disk.py`) |
| `src/run_import.py` | Traer runs de otra máquina (zip o carpeta) a `logs/` sin sobrescribir nada; `paravit import` y *Importar runs* en la web |
| `src/run_notes.py` | Notas y etiquetas del usuario (`logs/run_notes.json`): datos propios, no recalculables; nunca se pisa un fichero que no se entiende |
| `src/cli.py`, `src/commands.py`, `src/config_io.py` | CLI Typer (`cli_jobs.py`: `paravit jobs`, `--detach` y `--queue`; `cli_estimate.py`: lo que imprime `estimate`; `cli_menu.py`: menú; `cli_common.py`: lo que comparten), la orden de cada script (`build_*_cmd`, pura) y carga de YAML; lanzadores `paravit.py` / `tfg.py` (alias) |
| `src/saved_comparisons.py`, `src/user_file.py` | Comparaciones guardadas de la web (`logs/comparisons.json`) y el fichero de datos del usuario que comparten con las notas (escritura atómica, candado, copia `.bak`, nunca se pisa lo que no se entiende) |
| `src/portable/`, `paravit` | La web en otro equipo ([cómo](docs/portatil.md)): `./paravit` (lanzador; sin `.venv`, entorno pequeño del grupo `web`, sin torch), `paravit share`/`receive` (lo que no está en git, por la red local o en zip), `frontend.py` (interfaz construida de la versión), `check.py` (`web --check`); las redes sin torch salen de `src/api/known_profiles.json` (`scripts/build_web_profiles.py`) |
| `src/remote/` | `paravit sync`: copia por rsync/ssh (reutiliza una conexión maestra, `BatchMode`, sin contraseñas ni host en el repo) los logs de un clúster a `logs/<env>/`; estado en `jobs/remote/<perfil>.json` que lee `GET /api/live` ([guía](docs/web_v2.md)) |
| `src/runs/` | Leer e interpretar los runs de `logs/` (puro, sin torch), para la API, el informe y la CLI: descubrirlos (`run_registry.py`), lectores de logs/CSV/eventos, estado, veredicto y resumen (`run_summary.py`, sobre `analysis/verdict.py`) y cada run frente a su predicción y su benchmark (`run_check.py`) |
| `src/views/` | Lo que enseñan las páginas de la web, sin interfaz ni torch: figura de la arquitectura (`arch_figure.py`, también `paravit arch`), comparar (`compare_*.py`), textos y tablas del predictor (`predictor_*.py`) y lógica de Lanzar (`launch_form.py`). Usa `src/runs/`, nunca al revés; ninguna de las dos importa `src.api` |
| `src/api/` | API de la web v2 (FastAPI, sin torch; lee `logs/` y solo las rutas de Launch, notas, descargas y benchmarks escriben; `classify*.py` clasifica una imagen subida con `scripts/predict.py` en CPU, con guardia común y `--read-only`, [diseño](docs/web_v2.md)): `*_schemas.py` (modelos Pydantic, uno por página), `service.py` (reutiliza la lógica de `src/runs/` y `src/views/`), `run_health.py` (informe de `paravit health`), `live_stream.py` (flujo SSE `/stream` de eventos y log para la consola en directo), `index_store.py` (índice SQLite desechable de los runs terminados, en `~/.cache/paravit/`; la fuente es `logs/`), `explore*.py` y `benchmark_*.py` (Explorar y benchmarks), `error*.py` (pestaña *Errors*: datos, vistas y rutas), `app.py` (rutas `/api`, SPA en `/`, solo 127.0.0.1); `paravit web` ([diseño](docs/web_v2.md)) |
| `frontend/` | Web v2 (Vite + React 19 + TypeScript, pnpm, Tailwind 4, ECharts): portada, Runs, Run, En curso, Comparar, Lanzar, Predictor, datasets y modelos (con Explorar); tipos generados del OpenAPI (`pnpm gen:api`); `e2e/`: pruebas en Chrome (`pnpm test:e2e`) |
| `scripts/` | Puntos de entrada por estrategia (`train_single_gpu.py`, `train_ddp.py`, …) + `benchmark.py`, `eval.py`, `predict.py`, `select_ensemble.py`, `compare_predictions.py`, `predictor_architecture_study.py`, `block_time_study.py`, `attention_backend_study.py`, `fixed_cost_study.py`, `op_class_study.py`, `matvit_joint_study.py`, `explanation_fidelity_study.py`, `prediction_range_study.py`, `fp32_throughput_study.py`, `memory_autocast_study.py`, `build_explore_catalog.py`, `build_timm_shapes.py` |
| `src/slurm.py`, `cluster/` | `paravit train --launcher slurm` (rendezvous `c10d`, mismo comando en todos los nodos), plantillas `cluster/slurm/*.sbatch` y receta Apptainer; [guía](cluster/README.md) |
| `kaggle/` | Kernels de Kaggle (2 × T4): mosaicos y entrenamientos de PANDA con DDP, y `benchmark_t4/`; [guía](kaggle/README.md) |
| `configs/` | YAML de entrenamiento (índice en `configs/README.md`) |
| `logs/{env}/[{dataset}/]{mode}/{model}/` | Artefactos de cada run (se commitean); `checkpoints/<env>/.../<sello>/{best,last}.pt` no |
| `tests/unit`, `tests/integration` | pytest, todo en CPU |
| `.github/` | Plantillas de PR e issues, CI, CodeQL, Dependabot |

## Invariantes de diseño (no romper)

- **El bucle de entrenamiento vive solo en `EpochController.fit()`** (Template Method). `Trainer.fit()`
  lanza `NotImplementedError` a propósito. Todas las estrategias (`single`, `ddp`, `fsdp`, `heterogeneous`, `model_parallel`, `pipeline`) comparten el mismo bucle y los
  mismos decoradores; una estrategia nueva es una subclase de `Trainer` + un `with_*` en el builder + un `StrategySpec`
  registrado en `src/training/strategies.py` (la CLI, el menú y el lanzador salen del registro).
- **Nuevo comportamiento transversal = nuevo decorador**, no `if`s dentro de `Trainer`.
- **El núcleo no asume un dataset.** Clases, canales y lector vienen de la `DatasetSpec`; lo que
  depende del tipo de problema (pérdida, sigmoide/softmax, métricas, umbral) vive en la `Task`.
  Un dataset nuevo se añade sin tocar el entrenamiento ([guía](docs/datasets/README.md)); un
  backbone no timm, igual, con un `BackboneSpec` ([guía](docs/modelos/README.md)).
- **`tests/integration/test_behaviour_golden.py` fija números exactos** del entrenamiento. Si
  falla, el comportamiento ha cambiado: se investiga, no se reescriben los valores.
- **La web no entrena en su proceso:** nunca importa torch ni toca la GPU; para lanzar, usa
  `src/jobs/` (el mismo comando que la CLI, como proceso aparte que sobrevive a la web) y sigue
  el run leyendo `logs/`. Escucha solo en 127.0.0.1 ([diseño](docs/web_producto.md)).
- **`performance_model.py` se mantiene puro** (testeable sin hardware). Toda constante calibrada
  lleva un comentario con el run del que sale.
- **El formato de los logs es un contrato con la web.** Las claves en español que parsea
  (`Configuración:`, `threshold óptimo=`, `potencia media`, `RESUMEN`) no se cambian sin actualizar
  los parsers de `src/runs/` y sus tests.
- **No predecir lo que no se puede contrastar:** cada capacidad nueva del predictor necesita
  medidas reales que la validen, y se separa calibración (in-sample) de validación (out-of-sample).

## Convenciones

- **Git:** `main ← develop ← feature/*`. Las ramas salen de `develop` y hacen PR a `develop`; nunca
  directo a `main`. `develop → main` por PR, como versión: CI en verde, revisión del agente
  revisor en los cambios del núcleo, sección del `CHANGELOG.md` con fecha, versión en
  `pyproject.toml` y etiqueta `vX.Y.Z` (el autor lo delegó el 20/11/2026). GitHub borra la rama al
  mergear.
- **Commits:** Conventional Commits en español (`feat:`, `fix(web):`, `docs:`, `chore:`…), cortos.
  **Sin** `Co-Authored-By` ni "Generated with…" en commits ni PRs.
- **Máquina:** las rutas dependientes del equipo van en `configs/machines/<perfil>.yaml`
  (`--machine`, `PARAVIT_MACHINE` o host; `src/machine.py`), no en las configs de experimento; todo
  punto de entrada carga la config con `prepare_config` (perfil + `--set`) y `paravit doctor`
  diagnostica la máquina.
- **Idioma:** documentación en español (registro canario: "ustedes", no "vosotros"); UI de la web en
  inglés por omisión y en español con el selector, según el glosario de
  [`docs/web_idiomas.md`](docs/web_idiomas.md) (no todo se traduce). En el código, seguir el idioma
  del fichero que se edita.
- **YAML:** escribir los floats en decimal (`lr: 0.0001`); `1e-4` se parsea como string.
- **Nombres de artefactos:** `tipo_DDMMYYYY_HHMMSS.{log,csv}`.
- **Definición de hecho:** `uv run pytest -q` en verde, tests para la lógica nueva, docs afectadas
  al día y entrada en `CHANGELOG.md` (sección *Unreleased*).
- **Calidad:** SonarCloud analiza `main` (triple A). No introducir comparaciones de float con `==`,
  `torch.load` sin `weights_only=True` ni literales repetidos.

## Trampas conocidas

- Clúster VERODE: el nodo de login no tiene AVX2 (usar siempre `srun`); `uv sync` instala torch cu13,
  incompatible con el driver → reinstalar cu118. Detalle en [`docs/infraestructura.md`](docs/infraestructura.md).
- Los PR de seguridad de Dependabot se abren contra `main` (la rama por defecto), ignorando
  `target-branch`: cambiar la base a `develop` antes de mergear (`gh api -X PATCH repos/{owner}/{repo}/pulls/N -f base=develop`).
- NCCL no admite dos ranks en la misma GPU; gloo no admite `ReduceOp.AVG`. El grupo se
  cierra con `close_process_group` (`src/training/process_group.py`): con gloo, salir sin esperar aborta.
- Los tests y la CI usan torch CPU; no asumir CUDA en tests.
- PC del autor con 15 GB de RAM: la batería de tests llega a ~4,5 GB; nunca dos a la vez y, en
  local, con `systemd-run --user --scope -p MemoryMax=5G` (el 23/11 `systemd-oomd` cerró la sesión).

## Continuidad

El estado del proyecto vive en el repositorio, no en ningún chat. Al terminar un bloque de trabajo,
cualquier agente actualiza la sección **"Estado actual"** de [`docs/roadmap.md`](docs/roadmap.md),
las casillas del roadmap y `CHANGELOG.md`. Quien retome el proyecto empieza por ahí.

Los agentes especializados del proyecto están en `.claude/agents/` (revisor, implementador,
documentador, investigador, explorador); `CLAUDE.md` explica cuándo usar cada uno.

## Documentación

Índice completo en [`docs/README.md`](docs/README.md). Lo más consultado:
[arquitectura](docs/arquitectura.md) · [modelo de rendimiento](docs/performance_model.md) ·
[infraestructura](docs/infraestructura.md) · [datasets](docs/datasets/README.md) · [idiomas de la web](docs/web_idiomas.md) · [modelos](docs/modelos/README.md) · [roadmap](docs/roadmap.md) ·
[guía de uso](docs/guia_de_uso.md) · [primeros pasos](docs/primeros_pasos.md) (instalar y primer
entrenamiento).
