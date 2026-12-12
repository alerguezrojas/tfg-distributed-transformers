# Comparativa con tvis y Deepkit: qué se puede aprender de ellos

Fecha de consulta: 08/12/2026. Petición del tutor: comparar ParaViT-Lab con
[tvis](https://github.com/ahmadmustafaanis/tvis) y
[deepkit-ml](https://github.com/voided-org/deepkit-ml) y extraer ideas **como inspiración, sin
copiar** código, textos ni diseño visual.

Convención: "Fuente dice" es lo comprobado en el README, el código o la web del proyecto citado.
"Interpretación" es lo que deduce este documento. Los dos repositorios se clonaron (profundidad 50)
en una carpeta temporal y se leyeron sin ejecutar nada de su código.

## Resumen para el tutor

- **tvis** es un depurador de entrenamiento de PyTorch (un solo dispositivo): graba los primeros N
  pasos de un script sin modificarlo y los muestra en el navegador, capa a capa, con atención,
  Grad-CAM y *embeddings*. Es muy reciente (8-11/10/2026, 1 estrella) y **no declara licencia**.
- **Deepkit** es una plataforma de seguimiento y ejecución de experimentos con depurador de capas
  (Keras y PyTorch), servidor propio y gestión de proyectos. Licencia MIT, pero **sin actividad desde
  abril de 2023**.
- Ninguno de los dos predice coste ni entrena de forma distribuida: tvis declara fuera de alcance
  DDP/FSDP/`torchrun`; en Deepkit el "distribuido" es replicar tareas, no paralelizar un entrenamiento.
  Ahí está el foco propio de ParaViT-Lab.
- Donde ellos van por delante: la inspección por **muestra** (seguir una muestra por todas las
  capas), los mapas de **atención por token** y el *rollout*, y el acceso remoto sin abrir puertos
  (tvis); la comparación de experimentos con diferencias de código y parámetros (Deepkit).
- Ideas más útiles: (1) informe de salud del run en texto/JSON para la terminal y para agentes,
  (2) comparar dos runs también por configuración y entorno, (3) tiempo medido por bloque para
  validar el predictor, (4) registrar si el árbol de git estaba sucio, (5) mapas de atención por
  cabeza. No se reutiliza ningún código.

## 1. Qué es cada proyecto

### 1.1 tvis

| Dato | Valor (comprobado) |
|---|---|
| Qué es | "A step-through debugger for PyTorch training" (README) |
| Autor | Ahmad Anis (`pyproject.toml`); 32 commits, todos suyos |
| Actividad | Repositorio creado el 08/10/2026; último commit el 11/10/2026; 1 estrella, 0 forks, 0 incidencias (`gh api`, 08/12/2026) |
| Licencia | **Ninguna declarada**: no hay fichero `LICENSE`, `pyproject.toml` no tiene campo de licencia y GitHub devuelve `license: null`. Sin licencia, por defecto no se concede derecho de reutilización |
| Versión | 0.1.0, "Early development (v1)" |
| Tamaño | Unas 3.800 líneas de Python (`src/tvis/capture`, `store`, `viewer`) y 5.200 de JavaScript (`src/tvis/ui`), más `three.js` incluido en `ui/vendor` |
| Pila | Python con NumPy; el visor es HTML y JavaScript sin *framework*; el servidor es local |

Qué hace (README y `SCOPE.md`):

- `tvis run --steps N train.py ...` ejecuta el script **sin modificarlo**, graba los primeros N pasos
  del optimizador y termina. Captura el dato en bruto y cada transformación, cada llamada a módulo y
  a función del proyecto con forma, estadísticos e histograma, el gradiente de cada activación, la
  pérdida por muestra, la actualización de cada peso (‖Δw‖/‖w‖) y los tiempos de avance y retroceso
  por llamada, medidos con eventos CUDA (`capture/timing.py` usa `torch.cuda.Event`).
- `tvis open [host:ruta]` abre el visor en 127.0.0.1. Para runs remotos ejecuta
  `ssh host tvis agent --stdio` y lee por la entrada y salida estándar de esa sesión SSH: no se abre
  ningún puerto en el clúster (README, `SCOPE.md` y `viewer/transport.py`).
- Páginas del visor: *Replay* (reproduce el paso como una película, con vista de pila de capas o 3D),
  *Loss* (pérdida por muestra y matriz de confusión), *Weights*, *Insights* (atención con
  *rollout*, Grad-CAM, PCA de *embeddings*) y *Trace* (árbol de llamadas, código fuente anotado).
- Una **skill para agentes** (`.claude/skills/run-tvis/`) con un lector de línea de órdenes
  (`tvis_debug.py`, 1.456 líneas) que lee la grabación como texto y ejecuta comprobaciones
  heurísticas (NaN/Inf, `softmax` aplicado dos veces, falta de `zero_grad()`, capas fuera del
  optimizador, ReLU muertas, entradas sin normalizar, tasa de aprendizaje alta). Cada hallazgo indica
  el comando que enseña la evidencia (`SKILL.md`; las funciones `_check_*` están en `tvis_debug.py`).
- Garantía declarada: observar no cambia el entrenamiento (pérdidas y parámetros idénticos con y sin
  `tvis run`, comprobado en sus tests según el README) y lo aproximado se etiqueta como tal.

Límites declarados por el propio proyecto (README, "Limitations"): un proceso y un dispositivo, sin
DDP, FSDP ni `torchrun`; `torch.compile` puede ocultar los módulos; la atención solo se ve si el
`softmax` se calcula en el código del proyecto (los *kernels* fusionados como
`F.scaled_dot_product_attention` no exponen los pesos); es una **sesión de depuración de unos pocos
pasos**, no un seguimiento de todo el entrenamiento.

### 1.2 Deepkit (deepkit-ml)

| Dato | Valor (comprobado) |
|---|---|
| Qué es | "The collaborative real-time open-source machine learning devtool and training suite" (descripción del repositorio) |
| Autor | Marc J. Schmidt; 37 de 38 commits suyos |
| Actividad | Repositorio original de 2019-2020; **último commit el 05/04/2023** (un cambio de README); el último cambio de código es de julio de 2020. 379 estrellas, 27 forks, 10 incidencias abiertas |
| Licencia | **MIT** (fichero `LICENSE`, "Copyright (c) 2021 Marc J. Schmidt"; añadido en el commit del 24/12/2022). Ojo: el `package.json` raíz todavía dice `"license": "closed"`; manda el fichero `LICENSE`, pero conviene saberlo |
| Origen del repositorio pedido | `voided-org/deepkit-ml` es el mismo repositorio que `deepkit/deepkit`: GitHub redirige el nombre antiguo al nuevo (comprobado con la API el 08/12/2026: mismo id, creado el 20/09/2019, último commit `6e801ab` del 05/04/2023). Se trasladó de organización; no es una copia |
| Web | `ml.deepkit.io` sigue en línea, con "© 2026" y botón de descarga; la página no dice si el proyecto se mantiene. La sección de documentación enlazada no ofreció contenido legible (solo la navegación), así que lo que sigue sale del README y del código |
| Pila | TypeScript en todo (Angular 9, Electron, servidor propio con MongoDB, CLI con `oclif`), según el README |

Qué hace (README y código en `packages/`):

- Ejecuta experimentos definidos en un fichero `deepkit.yml` (imagen Docker, comandos de
  construcción, parámetros, tareas con `depends_on`, `replicate`, recursos), en local o en servidores
  que se conectan por SSH, con planificación de trabajos y límites de recursos.
- Seguimiento en tiempo real de métricas, texto, imágenes y *arrays* mediante un protocolo por salida
  estándar: el script imprime líneas como `{deepkit: loss, x: 1, training: ..., validation: ...}`
  (`examples/distributed/model.py`; el SDK de Python vive en otro repositorio,
  `deepkit/deepkit-python-sdk`, última actualización 02/08/2024, sin licencia declarada).
- **Depurador de capas** para Keras y PyTorch: grafo del modelo (`JobModelGraph`, nodos con forma y
  origen en el código), *snapshots* por época o por segundo de las capas "vigiladas" o de todas, con
  barra de historia y modo en vivo (`job-show-debugger.component.ts`). El propio diálogo avisa de que
  grabar muchas capas "can lead to dramatic extended training time and storage usage".
- Comparación de experimentos: lado a lado, diferencia de ficheros y de métricas (README y
  `job-compare.component.ts`); versionado automático del código fuente; gestión de proyectos
  (incidencias, tablero Kanban, notas) y servidor central para equipos.
- Lo "distribuido" de Deepkit: el ejemplo `examples/distributed/deepkit.yml` replica **tareas**
  (`params`, `workers` con `replicate: 2`) en un flujo con dependencias. No hay paralelismo de datos
  ni de modelo de un entrenamiento (no lo encontré en el README ni en `packages/`).

## 2. Comparativa por capacidades

"Sí" = comprobado en su README o código; "No" = no aparece o está declarado fuera de alcance. La
columna de ParaViT-Lab sale de `AGENTS.md` y de `docs/`.

| Capacidad | ParaViT-Lab | tvis | Deepkit |
|---|---|---|---|
| Entrenamiento distribuido (DDP, heterogéneo, model-parallel, Slurm) | Sí | No (declarado fuera de alcance) | No (replica tareas, no paraleliza un entrenamiento) |
| Predicción de tiempo, memoria y energía **antes** de entrenar | Sí (predictor analítico, validación fuera de muestra) | No | No |
| Medida de energía y de sistema (GPU, potencia, RAM) | Sí (eventos `system`, energía por época) | No | Estadísticas de nodos y GPU en el panel de clúster |
| Seguimiento de todo el entrenamiento | Sí (flujo `events_*.jsonl`, en directo) | No: solo los primeros N pasos | Sí (canales, métricas, en directo) |
| Estadísticas por capa durante el entrenamiento | Sí, por grupo de capas y bloque (`act_rms`, `step_norm`, rango efectivo) | Sí, por **llamada** y por parámetro, solo en los pasos grabados | Sí, con *snapshots* de capas elegidas |
| Atención | Entropía por cabeza (ViT y Swin) | **Mapas token a token por capa y cabeza, y *rollout*** | No |
| Grad-CAM, *embeddings* | Sí, de un subconjunto fijo de validación por época | Sí, en los pasos grabados | No |
| Seguir **una muestra** por todas las capas | No (hay predicciones por muestra, no activaciones por muestra) | **Sí** | No |
| Tiempo por módulo medido con eventos CUDA | No (tiempo por batch y por época) | **Sí** | No |
| Detección automática de problemas | Sí, reglas de alerta (`monitor.alerts`) y veredicto del run | Sí, comprobaciones sobre la grabación (algunas, como `softmax` doble, exigen trazar llamadas) | No encontrado |
| Comparar runs | Sí (métricas, *bootstrap* emparejado, semillas, aceleración frente a línea base) | Solo "antes y después" de una grabación | **Sí, también diferencias de ficheros y de parámetros** |
| Versionado de código | Hash de git del run (`git_commit`), sin marca de árbol sucio | Instantánea del código ejecutado | **Versionado automático del código** |
| Lanzar trabajos desde la interfaz | Sí (Launch, con estimación y comprobaciones) | No | Sí (servidores y clústeres propios) |
| Interfaz | Web v2 local (FastAPI y React), 127.0.0.1, token de escritura; Streamlit de apoyo | Visor local en HTML y JS, 127.0.0.1 | Aplicación de escritorio (Electron) y web, servidor central |
| Acceso remoto | Túnel SSH a la web local; los logs viajan por git | **`ssh host tvis agent --stdio`, sin puertos** | Servidor propio |
| Línea de órdenes | Typer (`train`, `estimate`, `runs`, `report`, `web`, `doctor`...) | `tvis run`, `open`, `target` y lector para agentes | `deepkit` (oclif) |
| Guía para agentes de código | `AGENTS.md`, agentes de proyecto | **Skill con lector de línea de órdenes** | No |
| Gestión de proyectos (incidencias, Kanban) | No | No | Sí |
| Licencia | Del proyecto | **Sin declarar** | MIT |
| Estado | Activo | Activo hasta el 11/10/2026, con 1 estrella | Sin actividad desde 2023 |

## 3. En qué se diferencia ParaViT-Lab

*(Interpretación, apoyada en la tabla.)*

1. **Predecir el coste antes de entrenar** y contrastarlo con lo medido (tiempo, memoria y energía):
   ninguno de los dos lo intenta. Es la contribución que sostiene la publicación.
2. **Entrenamiento distribuido propio**, con cuatro estrategias que comparten el mismo bucle, y la
   medida de su escalado real.
3. **Inspección basada en medidas reales y separada del entrenamiento:** el entrenamiento registra
   y la web analiza sin importar torch. tvis y ParaViT-Lab comparten el principio de que observar no
   altera el entrenamiento, pero tvis lo logra grabando unos pocos pasos y ParaViT-Lab, durante todo
   el entrenamiento y con coste acotado.
4. **Vigilancia de todo el run**, no solo de los primeros pasos: lo que tvis deja como tarea futura
   ("Light monitoring for the full run" en su `SCOPE.md`) ya es el modo normal aquí. Lo mismo ocurre
   con su *probe batch* fijo (otra tarea futura suya): el subconjunto fijo de validación del monitor
   cumple ese papel.

## 4. Ideas que merece la pena incorporar

Ordenadas por interés. Esfuerzo: S (menos de un día), M (de uno a tres días), L (más). "Invariantes"
se refiere a los de `AGENTS.md`.

### 4.1 Informe de salud de un run en texto y JSON, para la terminal y para agentes (M)

- **Estado.** Hecha (08/12/2026): `paravit health RUN [--json]`, en `src/api/run_health.py`
  ([guía de uso](../guia_de_uso.md)).
- **Inspiración.** El lector `tvis_debug.py`, que resume la grabación como texto y deja cada hallazgo
  con el comando que enseña la evidencia, y la skill que lo envuelve.
- **Problema.** Hoy el veredicto y las alertas solo se ven en la web o en el `report`; un agente de
  código (o ustedes por SSH en el clúster) no tiene una salida corta y estructurada.
- **Dónde.** Un `paravit health RUN [--json]` en `src/cli.py` sobre `analysis/verdict.py` y los
  eventos `alert`; una guía breve en `docs/` para agentes.
- **Invariantes.** Los respeta: análisis puro en CPU, sin torch. Se limita a lo que el run ya
  registra: de las comprobaciones de tvis solo se pueden replicar las que salen de nuestros eventos
  (NaN, divergencia, gradientes, ratio de actualización); las que exigen trazar cada llamada
  (`softmax` doble, falta de `zero_grad`) no.

### 4.2 Comparar dos runs también por configuración y entorno (S-M)

> **Hecho** (rama `feat/compare-diferencias`): sección "What changed" de Compare, `src/analysis/config_diff.py`.

- **Inspiración.** La comparación de Deepkit con diferencias de parámetros y de código, y el
  `compare` "antes y después" de tvis (qué hallazgos se corrigieron y cuáles son nuevos).
- **Problema.** La página Compare explica qué run es mejor y con qué incertidumbre, pero no qué
  cambió entre ellos. No he encontrado en `src/` una diferencia de configuraciones entre runs
  (comprobado solo por búsqueda en el código).
- **Dónde.** El evento `run_start` ya lleva `config` y `env`; bastaría un módulo puro en
  `src/analysis/compare.py` que dé las claves distintas, un campo nuevo en `CompareView` y un bloque
  "Qué cambió" en la página Compare.
- **Invariantes.** Los respeta (solo lectura de logs, sin torch). Cuidado con la privacidad: el
  flujo de eventos no debe llevar el nombre de la máquina (`SECURITY.md`).

### 4.3 Tiempo por bloque medido con eventos CUDA para validar el predictor (M-L)

- **Estado.** Hecha (12/12/2026): la radiografía mide cada bloque con eventos CUDA y
  [`performance_model.md`](../performance_model.md) §9 lo contrasta con el modelo de tres términos
  (`scripts/block_time_study.py`): la suma de los bloques de ViT y DeiT entre −10 % y +7 %,
  Swin-T −30 % por igual en todas sus etapas. Falta repetirlo en la T4 y la V100.

- **Inspiración.** tvis mide el avance y el retroceso por llamada con `torch.cuda.Event` y
  descuenta su propio coste.
- **Problema.** El predictor modela el tiempo por paso en tres términos (cómputo, tráfico de memoria
  y coste por paso) y se valida contra el tiempo de época. Un tiempo medido por bloque de
  Transformer permitiría contrastar la parte de cómputo con el modelo, bloque a bloque, y decir
  dónde falla.
- **Dónde.** Una pasada de sonda (como la de la entropía de atención) en `src/training/monitor.py`
  que guarde `fwd_ms` y `bwd_ms` por bloque en el evento `activations`; el análisis, en
  `src/analysis/throughput_model.py`. Las constantes nuevas llevarían su comentario con el run.
- **Invariantes.** Respeta "no predecir lo que no se puede contrastar" y es un caso de separar
  calibración de validación; el predictor sigue puro. Riesgo: medir por módulo con sincronización
  perturba el tiempo, así que solo en la sonda, fuera del tiempo medido, y con un test de que los
  pesos no cambian. Es la idea con más valor para el artículo.

### 4.4 Marcar si el árbol de git estaba sucio al entrenar (S)

> **Hecho** (rama `feat/compare-diferencias`): `env.git_dirty` en `run_start` y manifiesto.

- **Inspiración.** El versionado automático de código de Deepkit y la instantánea de código de tvis.
- **Problema.** `environment_fingerprint` guarda `git_commit` (`src/training/events.py`) pero no dice
  si había cambios sin commitear: un run puede no corresponder a ese hash y no hay manera de saberlo.
- **Dónde.** Un campo `git_dirty` en el mismo sitio, mostrado en la ficha del run y en 4.2.
- **Invariantes.** Los respeta. Es un campo nuevo del esquema de eventos (`docs/eventos.md`); no
  cambia la versión del esquema. Guardar el *diff* completo sería más invasivo y se descarta.

### 4.5 Mapas de atención por cabeza y *rollout* (M-L)

- **Estado.** Hecha (08/12/2026) con la radiografía (`--xray`, modo *X-ray* de "Dentro del
  modelo"): atención del token de clase por bloque y cabeza, adónde mira un patch elegido con un
  clic y *rollout* de Abnar y Zuidema, recalculados en fp32 sobre cuatro imágenes al final de la
  época ([`diseno_radiografia.md`](../diseno_radiografia.md)).

- **Inspiración.** La página *Insights, Attention* de tvis: mapas token a token por capa y cabeza,
  clic en un parche para ver a qué atiende y *rollout* entre capas.
- **Problema.** Hoy solo se guarda la entropía por cabeza; el mapa mismo no se puede ver. Ya está
  anotado como pendiente en `research/visualizacion_modelo.md` y `herramientas_comparables.md`.
- **Dónde.** Captura en la pasada de sonda con recálculo del `softmax` sobre 8-16 imágenes (la salida
  menos invasiva de `herramientas_comparables.md`, §1.5, sobre `fused_attn`: tvis reconoce la misma
  limitación); vista en el banco de trabajo de "Dentro del modelo".
- **Invariantes.** Respeta que la web no importe torch (la captura es del entrenamiento) y que
  observar no altere el entrenamiento (test de pesos idénticos). Coste de disco a vigilar.

### 4.6 Aviso del coste de la inspección en Launch, con datos medidos (S)

- **Estado.** Hecha (08/12/2026) en la web v2: "Cost of recording" en Launch, con lo medido en runs
  anteriores y la medida controlada ([`web_v2.md`](../web_v2.md)).
- **Inspiración.** El diálogo de Deepkit que avisa de que grabar todas las capas alarga mucho el
  entrenamiento.
- **Problema.** Quien activa el monitor en Launch no ve cuánto tiempo añade. El evento `inspection`
  ya guarda los `seconds` que tardó cada captura.
- **Dónde.** En "Antes de lanzar" (`src/web/launch_form.py`), mostrar la sobrecarga **medida** en
  runs anteriores con monitor, nunca una predicción.
- **Invariantes.** Respeta "no predecir lo que no se puede contrastar" precisamente por mostrar solo
  lo medido.

### 4.7 Seguir una muestra por las capas (L)

- **Estado.** Hecha (08/12/2026) con la radiografía: cada una de las cuatro imágenes se ve bloque
  a bloque (energía y cambio de cada token), sin guardar todos los tensores como tvis.

- **Inspiración.** El modo "follow a sample" de tvis: cada tensor se recorta a una muestra, desde
  el dato en bruto hasta el resultado.
- **Problema.** Ya hay predicciones por muestra a lo largo de las épocas, pero no activaciones de
  una muestra concreta por bloque.
- **Dónde.** Extensión del monitor para guardar `act_rms` por muestra en el subconjunto fijo, y una
  vista en el banco de trabajo.
- **Invariantes.** Los respeta, pero el volumen de datos y el esfuerzo son altos y la pregunta que
  responde se parece a la de Grad-CAM y *embeddings*. Interés medio.

### 4.8 Leer logs remotos sin túnel (L)

- **Inspiración.** `tvis agent --stdio` sobre SSH: el visor local lee los datos del clúster sin abrir
  puertos y trae solo lo que se mira.
- **Problema.** Los logs de VERODE se sincronizan por git; funciona, pero no hay lectura en vivo
  desde el portátil.
- **Dónde.** Un lector alternativo de `logs/` en `src/web/run_registry.py` sobre un proceso `ssh`.
- **Invariantes.** Compatible con 127.0.0.1 y solo lectura, pero amplía la superficie de seguridad
  que se ha cerrado en `web_v2.md`. Con el túnel SSH ya documentado, el beneficio no compensa ahora.

### 4.9 Ideas descartadas

| Idea | Origen | Motivo |
|---|---|---|
| Vista 3D del modelo como "túnel de losas" | tvis | Es vistosa pero aporta poca información medida; el criterio del proyecto es que todo elemento visual responda una pregunta (`visualizacion_modelo.md`). |
| Depurador en una grabación corta de N pasos | tvis | Ya tenemos monitor de todo el entrenamiento con coste acotado; el valor extra no compensa trazar cada llamada. |
| Trazado de cada función y línea del código del usuario | tvis | Es otro producto (un depurador general) y dispara el coste; ParaViT-Lab inspecciona ViT concretos. |
| Servidor central, equipos, gestión de proyectos, incidencias y Kanban | Deepkit | Fuera del foco; la web escucha solo en 127.0.0.1 por diseño (`web_v2.md`). |
| Aplicación de escritorio (Electron) | Deepkit | Duplica la web v2 sin ventaja. |
| Planificador propio de jobs y de GPU, Docker con construcción automática | Deepkit | Slurm y Apptainer ya cubren esto en el clúster; Launch ya avisa de GPU ocupada. |
| Protocolo de líneas `{deepkit: ...}` por salida estándar | Deepkit | Nuestro flujo `events_*.jsonl` con esquema es más robusto y ya es contrato con la web. |

## 5. Licencias

- **tvis: sin licencia declarada.** Sin una licencia, el autor conserva todos los derechos: no se
  puede copiar ni adaptar su código, textos ni diseño, ni siquiera con atribución, sin pedirle
  permiso. Lo que sí es libre son las **ideas** y los métodos (qué se mide, con qué orden). Todas las
  ideas de la sección 4 se reescribirían desde cero sobre nuestro código. Si en algún momento se
  quisiera reutilizar algo, habría que escribir al autor o abrir una incidencia pidiendo que declare
  una licencia. Su visor incluye `three.js` (con `THREE-LICENSE` en `ui/vendor`), que es un
  componente aparte.
- **Deepkit: MIT.** Permite copiar y modificar con una condición: conservar el aviso de derechos y
  el texto de la licencia en las copias o partes sustanciales. Aun así no se propone reutilizar
  código: está en TypeScript con Angular 9 y Electron, y nuestra web es React 19, así que no encaja.
  El `"license": "closed"` residual del `package.json` es una incongruencia con el `LICENSE`; para
  evitar dudas, mejor tomar solo ideas.
- **Texto y diseño:** no se copian de ninguno. En la memoria o el artículo, citarlos como trabajo
  relacionado (con su URL y la fecha de consulta) basta; no hay publicación académica de ninguno
  que yo haya encontrado.

## 6. Lo que no se ha podido verificar

- La documentación de `ml.deepkit.io/documentation` no devolvió contenido más allá de la navegación;
  no se sabe si el servicio se mantiene. Lo dicho de Deepkit sale del README y del código del
  repositorio, que no se actualiza desde 2023.
- El SDK de Python de Deepkit (donde reside la captura del depurador de capas) está en otro
  repositorio que no se leyó; lo que se dice del depurador se basa en el visor (TypeScript) y el
  modelo de datos del repositorio principal.
- Si el depurador de Deepkit funciona hoy con versiones recientes de PyTorch: no se probó (no se
  ejecuta código ajeno).
- Las afirmaciones de tvis sobre exactitud (pérdidas idénticas con y sin `tvis run`) las hace su
  README; no se reprodujeron.

## 7. Fuentes

- tvis: https://github.com/ahmadmustafaanis/tvis (ficheros `README.md`, `SCOPE.md`, `pyproject.toml`,
  `.claude/skills/run-tvis/SKILL.md`, `src/tvis/capture/timing.py`, `src/tvis/viewer/transport.py`,
  `src/tvis/ui/js/attention.js`).
- deepkit-ml: https://github.com/voided-org/deepkit-ml (ficheros `README.md`, `LICENSE`,
  `package.json`, `examples/distributed/`, `packages/core/src/model/job.ts`,
  `packages/deepkit/src/app/pages/project/job/job-show-debugger.component.ts`); nombre anterior del mismo repositorio:
  https://github.com/deepkit/deepkit; web: https://ml.deepkit.io; SDK:
  https://github.com/deepkit/deepkit-python-sdk.
