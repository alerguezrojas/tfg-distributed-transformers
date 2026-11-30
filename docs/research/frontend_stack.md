# Stack de frontend para el panel y el lanzamiento de entrenamientos

Fecha de consulta de todas las fuentes: 30/11/2026. Streamlit instalado en el proyecto: 1.67.0.

Convención: "Fuente dice" es lo comprobado en la documentación, el repositorio o el registro de paquetes citado. "Interpretación" es lo que esta revisión deduce o propone. Lo que no se pudo comprobar se marca como **no verificado**. Las versiones y fechas de paquetes son las de PyPI o npm del 30/11/2026. Las fechas del último commit son las de la API de GitHub de ese día. Las estimaciones de esfuerzo son del proyecto, no de ninguna fuente.

Esta nota complementa [`frontend_referencias.md`](frontend_referencias.md) (qué muestran W&B, Neptune, ClearML, Aim y los sistemas Primer y Carbon, y cómo darle estilo al panel actual). Aquí no se repite eso. Se responde a otra pregunta: qué pila usar si el panel, además de mostrar, tiene que lanzar y seguir entrenamientos.

## 0. Resumen y recomendación

1. **Seguir en Streamlit.** Streamlit 1.67 ya trae de serie casi todo lo que se iba a buscar en componentes de terceros: navegación superior o lateral con `st.navigation`, temas claro y oscuro nativos, diálogos como panel lateral, contenedores de estado en forma de línea de tiempo, gráficas ECharts, rejilla adaptable y botones dentro de las tablas (§1.1). Los componentes externos analizados están o abandonados o atados a versiones concretas de Streamlit (§1.2). No se recomienda ninguno como base.
2. **Quitar `streamlit-option-menu`.** Su última versión es de octubre de 2024 y el propio `app.py` necesita colores a mano y una clave distinta por modo para que no se descuadre. `st.navigation` lo sustituye.
3. **Separar el lanzador de la web.** Lo importante no es el framework sino dónde vive la lógica. Un módulo sin dependencia de Streamlit (detectar hardware, validar, construir el comando con `build_train_cmd`, estimar con el predictor, lanzar un proceso separado y registrar un manifiesto en disco) hace que la web sea intercambiable y que la CLI siga siendo igual de capaz (§5.2).
4. **No migrar ahora a FastAPI y React.** Con 12.227 líneas de Python en `src/web/` y un solo usuario, el coste (estimado en 3 a 5 meses a tiempo parcial para llegar a paridad, §5.4) no se justifica. Se vuelve a valorar con criterios concretos (§5.3).
5. **El problema de "se entiende mal" no se arregla con otro framework.** Se arregla con la estructura de la información: veredicto primero, detalle a demanda, un máximo de dos niveles de profundidad (§3).

## 1. Seguir en Streamlit con aspecto profesional

### 1.1 Lo que Streamlit 1.67 ya trae

Fuente dice (notas de versión de Streamlit 2026):

| Versión y fecha | Novedad relevante |
|---|---|
| 1.59 (06/07/2026) | `ButtonColumn` en `st.dataframe` (botones dentro de las celdas). `st.skeleton` (marcadores de carga animados). `st.mermaid_chart`. `st.fragment` puede escribir en contenedores definidos fuera del fragmento |
| 1.60 (21/07/2026) | `st.dataframe` conserva la selección de filas al ordenar. `st.tabs` con `height`. Opción `client.disableDataExport`. Cambios de seguridad que rompen compatibilidad (comprobación de mensajes del host, límites en la cadena de consulta) |
| 1.61 (04/08/2026) | `st.dataframe` con carga diferida para datos grandes. `st.Page` pasa a ser una clase real. `st.metric` con `icon` |
| 1.62 (19/08/2026) | Colores de gráfica separados para claro, oscuro y barra lateral. `st.text_input` con `validate` y tipos (correo, URL, teléfono, búsqueda) |
| 1.63 (01/09/2026) | `st.status` y `st.expander` con `type="step"` (línea de tiempo conectada). Reejecución de un solo fragmento desde un callback. `st.rerun` y `st.switch_page` dentro de callbacks |
| 1.64 (15/09/2026) | `st.echarts_chart` (Apache ECharts con el tema de Streamlit). `async` y `await` en el código de la app. Se retira la opción `mapbox.token` |
| 1.65 (02/10/2026) | `st.dialog` como panel lateral izquierdo o derecho. `theme.dataframeHeaderTextColor` |
| 1.66 (14/10/2026) | `theme.paddingTop` y `theme.paddingBottom`. Python 3.15 y fin de Python 3.10. Enlace de salto al contenido y marcas de accesibilidad |
| 1.67 (05/11/2026) | `st.grid` (rejilla que reorganiza tarjetas según el ancho). Parámetro `required` en `st.selectbox`, `st.text_area` y las entradas de fecha y hora. `st.dialog` con ancho en píxeles. `st.Page` con `help`. Los widgets no reejecutan si el valor no cambia. Los elementos con `key` conservan el estado al insertar contenido encima. `server.enableAgentApi` (experimental) |

Fuente: https://docs.streamlit.io/develop/quick-reference/release-notes y https://docs.streamlit.io/develop/quick-reference/release-notes/2026. La página de 2026 se leyó entera hasta la 1.59 y de la 1.53 a la 1.58 no se leyó nada (el texto se truncó). Sobre componentes v2, la documentación solo dice que es "la siguiente generación" con comunicación bidireccional.

`st.echarts_chart` (fuente: https://docs.streamlit.io/develop/api-reference/charts/st.echarts_chart): firma `st.echarts_chart(spec, *, width, height, theme, key, on_select, renderer, alt)`. No necesita paquetes extra con diccionarios o JSON. Admite selección de puntos y de regiones. Limitaciones: la especificación debe ser compatible con JSON, es decir, sin funciones de JavaScript (los `formatter` son plantillas de texto). No hay mapas, series personalizadas ni 3D. Se recomienda `dataset.source` a partir de unas 1.000 filas.

`st.navigation` y `st.Page` (fuente: https://docs.streamlit.io/develop/concepts/multipage-apps/page-and-navigation): menú en barra lateral o superior (`position`), secciones que en la barra superior salen como desplegables, `position="hidden"` para construir uno propio con `st.page_link`. Límites: `st.navigation` se llama una vez por ejecución desde el fichero de entrada, y una página no registrada no se alcanza por URL.

`st.status` (fuente: https://docs.streamlit.io/develop/api-reference/status/st.status): `st.status(label, *, expanded, state, type, width)` con estados `running`, `complete` y `error`, y `.update()` para cambiarlos.

Interpretación: con esto, la mayoría de lo que justificaba `streamlit-option-menu` (menú), `streamlit-echarts` (gráficas) y los paquetes de tarjetas o botones queda cubierto por la propia librería. Para un formulario de lanzamiento son útiles tres piezas concretas. `st.dialog` como panel lateral para confirmar el lanzamiento sin perder la página. `st.status(type="step")` para la lista de comprobaciones previas (GPU libre, datos presentes, memoria suficiente). `ButtonColumn` para acciones por fila (abrir, parar).

### 1.2 Componentes de terceros

Fuente: PyPI (versión y fecha de subida), API de GitHub (último commit, licencia) y el README cuando se indica.

| Paquete | Versión (fecha) | Último commit del repo | Licencia | Estado |
|---|---|---|---|---|
| `streamlit-shadcn-ui` | 1.5.0 (08/11/2026) | 08/11/2026 | MIT | Activo. Exige Streamlit 1.60 o superior (metadatos de PyPI y README) |
| `streamlit-aggrid` | 1.2.1.post2 (29/12/2025) | 18/08/2026 | MIT | Mantenido con lentitud, 106 incidencias abiertas |
| `streamlit-extras` | 1.6.0 (15/05/2026) | 25/11/2026 | Apache-2.0 | Activo |
| `streamlit-echarts` | 0.7.0 (08/06/2026) | no consultado | MIT | Redundante desde `st.echarts_chart` (1.64) |
| `streamlit-authenticator` | 0.4.2 (01/03/2025) | 01/07/2026 | MIT | Mantenido, redundante con `st.login` si hubiera un proveedor OIDC |
| `streamlit-option-menu` | 0.4.0 (09/10/2024) | 09/10/2024 | MIT según GitHub, sin licencia en los metadatos de PyPI | Estancado. Es el que usa el proyecto |
| `streamlit-antd-components` | 0.3.2 (19/01/2024) | 05/08/2024 | MIT según GitHub, sin licencia en los metadatos de PyPI | Estancado. No se ha comprobado con 1.67 |
| `streamlit-elements` | 0.1.0 (25/04/2022) | 01/09/2023 | MIT | Abandonado de hecho. El README recomienda fijar `0.1.*` |

Repositorios: `ObservedObserver/streamlit-shadcn-ui`, `PablocFonseca/streamlit-aggrid`, `arnaudmiribel/streamlit-extras`, `mkhorasani/Streamlit-Authenticator`, `victoryhb/streamlit-option-menu`, `nicedouble/StreamlitAntdComponents`, `okld/streamlit-elements`. La columna de licencia de PyPI para `streamlit-extras`, `streamlit-aggrid` y `streamlit-shadcn-ui` coincide con GitHub. `st-annotated-text` y otros paquetes de texto no se revisaron porque no aportan al caso: **no verificado**.

Lo que dicen los README relevantes:
- **streamlit-shadcn-ui.** Reimplementa los componentes de shadcn/ui sobre Streamlit Components V2, con React 19 y Tailwind 4, dentro del Shadow DOM y sin iframe. Ofrece botones, tarjetas, pestañas, selectores, diálogos, una tabla de datos (hasta 1.000 filas locales) y gráficas. Con Streamlit 1.60.0 el README recomienda fijar Starlette en 1.3.1 porque una resolución nueva (1.10.0) dio errores al servir los recursos, y dice que otras combinaciones "necesitan verificación aparte". La API 1.x no es compatible con la 0.1.x.
- **streamlit-aggrid.** Envuelve AG Grid. Aconseja comprar licencia de AG Grid si se usan funciones empresariales y hay un parámetro `license_key`. La versión 1.0.0 trajo cambios incompatibles y la 1.2.0 deprecó varios parámetros.
- **streamlit-elements.** Material UI, Nivo y el editor Monaco. Cada llamada reejecuta toda la app, los atajos de teclado no funcionan dentro del marco y algunos componentes (diálogos modales) "pueden no comportarse como se espera".

Interpretación:
- El único componente de terceros con aire de futuro es `streamlit-shadcn-ui`, pero pasaría a ser una dependencia que obliga a fijar versiones de Streamlit y de Starlette, con un mantenedor único. Para un proyecto que se quiere publicar y que otros reproduzcan, esa fragilidad pesa más que la estética. No se recomienda.
- `streamlit-aggrid` solo aportaría agrupación y edición en tablas. Para lo que se necesita (ordenar, seleccionar filas y botones por fila) bastan `st.dataframe` y `ButtonColumn`.
- Descartar `streamlit-antd-components` y `streamlit-elements` por mantenimiento.

### 1.3 Límites de Streamlit para esta app

Fuente dice (documentación de Streamlit):
- **Fragmentos** (https://docs.streamlit.io/develop/concepts/architecture/fragments). `st.fragment(run_every="10s")` reejecuta el fragmento por temporizador, incluso si la persona no interactúa. La página no da un intervalo mínimo. Las reejecuciones por temporizador son secuenciales. Los fragmentos no detectan cambios en entradas externas (se usa `st.session_state`). No se mezclan caché y fragmentos en la misma función. `st.rerun("<clave>")` solo vale dentro de un callback de widget. Un fragmento solo puede escribir en un contenedor exterior si también lo hace en cada ejecución completa del script.
- **Hilos** (https://docs.streamlit.io/develop/concepts/design/multithreading). Streamlit "no soporta oficialmente multihilo en el código de la app". Los comandos `st.*` desde un hilo propio fallan o no hacen nada sin contexto de ejecución. Un hilo no debe sobrevivir a la ejecución del script que le adjuntó el contexto.
- **Formularios** (https://docs.streamlit.io/develop/concepts/architecture/forms). Todo formulario necesita un botón de envío. No admite `st.button` dentro. Los cambios no llegan al servidor hasta enviar. Si un campo depende de otro dentro del formulario, el dependiente solo se actualiza al enviar.
- **Autenticación** (https://docs.streamlit.io/develop/concepts/connections/authentication). `st.login` usa OIDC con un proveedor externo y un `cookie_secret`. La cookie caduca a los 30 días y no es configurable. `st.user` se actualiza solo al inicio de sesión. OAuth 2.0 genérico no está soportado directamente.
- **Configuración del servidor** (https://docs.streamlit.io/develop/api-reference/configuration/config.toml.md). `server.address` sin definir por defecto. `server.enableXsrfProtection` y `server.enableCORS` activados por defecto. `server.maxMessageSize` de 200 MB.

Interpretación, para un formulario de lanzamiento con estado en directo:
- **El formulario de lanzamiento no debe ser un `st.form` simple.** Los campos dependen unos de otros (la estrategia limita el número de GPU, el modelo cambia la memoria prevista). Sin `st.form`, cada cambio reejecuta el script, lo que sirve para recalcular la estimación al instante. El botón "Lanzar" va fuera, tras la estimación.
- **El proceso no puede colgar de la sesión.** Streamlit ejecuta el script de nuevo con cada interacción y puede cerrarse la pestaña. Por eso el entrenamiento debe ser un proceso independiente (sesión nueva del sistema operativo) cuyo estado esté en ficheros. El `Popen` no se guarda en `st.session_state` como fuente de verdad. La web lo redescubre leyendo un manifiesto, igual que ya hace con `events_*.jsonl`.
- **El seguimiento en directo por sondeo es suficiente aquí.** El proyecto ya usa `st.fragment(run_every=...)` en las páginas Live e Inspector (`src/web/tabs/live.py`, intervalos de 2 a 30 s) con un `EventsFollower` que lee solo lo nuevo del fichero. Un entrenamiento emite eventos por época y por lote, así que no hace falta empuje del servidor. Lo que Streamlit no ofrece es empuje real ni varias vistas coordinadas con latencia baja: eso solo importaría con muchos usuarios o con gráficas por lote a más de 1 Hz.
- **Multipágina.** `st.navigation` encaja y permite una barra superior. El límite real es que el estado compartido entre páginas va en `st.session_state` y se pierde al recargar. Por eso el proyecto escribe la ejecución activa en la URL (`?run=` y `?tab=`), lo cual está bien y conviene mantenerlo.
- **`server.enableAgentApi`** (1.67, experimental) expone la app a agentes por HTTP o MCP. Con una app que lanza procesos debe quedar apagado.

## 2. Alternativas de stack

### 2.1 FastAPI con React

Versiones consultadas (npm, 30/11/2026): React 19.3.1, Vite 8.4.0, shadcn (CLI) 4.23.1, Mantine 9.8.3, Recharts 3.11.3, ECharts 6.1.0 (Apache-2.0), visx xychart 4.0.0, uPlot 1.6.32 (14/03/2025), TanStack Table 9.3.1, TanStack Query 5.108.4, Tailwind 4.3.5. Todas MIT salvo ECharts (Apache-2.0). Python: FastAPI 0.165.0 (18/11/2026, MIT) y sse-starlette 3.7.1 (22/11/2026, BSD-3-Clause).

Fuente dice:
- shadcn/ui no es una biblioteca instalable sino código que se copia al proyecto y se modifica, con CLI para añadirlo (https://ui.shadcn.com/docs). Su tabla de datos se construye sobre TanStack Table, que es "headless" (sin estilos), con ordenación, filtro, selección de filas, paginación y visibilidad de columnas (https://ui.shadcn.com/docs/components/data-table).
- uPlot dibuja en Canvas 2D, pesa unos 50 KB, construye 166.650 puntos en unos 25 ms y "puede empezar a sufrir" con más de 100.000 puntos visibles en directo. No tiene animaciones, ni zoom por arrastre integrado, ni agregación de datos (https://github.com/leeoniya/uPlot).
- FastAPI admite WebSockets heredados de Starlette. El ejemplo de varios clientes con lista en memoria solo vale con un proceso. La página no trata la comprobación del origen (https://fastapi.tiangolo.com/advanced/websockets/).
- sse-starlette implementa eventos enviados por el servidor con `EventSourceResponse`, detección de cliente desconectado y latido (`ping`) cada 15 s por defecto (https://github.com/sysid/sse-starlette).

No verificado: que TanStack Query tenga `refetchInterval` para sondeo (es una API conocida pero no se consultó) y el rendimiento relativo de Recharts frente a ECharts con series largas.

Interpretación:
- **Qué ganaría el proyecto.** Control total del aspecto (no hay "look de Streamlit"), tablas con fijado de columnas y selección múltiple como las de Neptune, gráficas con ojo por run y color estable, y un servidor propio con empuje por SSE.
- **Qué costaría.** Dos lenguajes, un build de Node, una API tipada, y rehacer las 36 llamadas a `st.plotly_chart`, `st.dataframe` y `st.data_editor` y todo el CSS. Los parsers y el análisis de `src/web/*.py` y `src/analysis/` se reutilizarían tras la API, pero buena parte de la lógica de presentación vive ahora dentro de los `tabs/`.
- **Mantenimiento.** El ecosistema JavaScript cambia deprisa (las versiones mayores actuales son Vite 8, TanStack Table 9 y Mantine 9). Que eso suponga cambios incompatibles frecuentes no se ha verificado, pero para una persona sola mantener dos ecosistemas es una carga continua.
- **Gráficas.** ECharts cubre en principio lo necesario (series largas, zoom, tooltip unificado) con una sola dependencia, aunque no se han comprobado aquí sus capacidades de vinculación entre gráficas. uPlot es lo más rápido pero exige construir a mano leyenda, tooltip y controles. Recharts es cómodo en React pero está pensado para series cortas (interpretación, no verificado). Para este caso se elegiría ECharts.

### 2.2 Reflex, NiceGUI, Panel y Dash con Mantine

| Opción | Versión (fecha) | Licencia | Qué es (fuente) | Encaje |
|---|---|---|---|---|
| NiceGUI | 4.1.0 (24/11/2026) | MIT | Marco en Python sobre FastAPI, Starlette y Uvicorn, frontend con Vue y Quasar, Tailwind. Un solo proceso Uvicorn y un WebSocket abierto tras la carga. Tiene `ui.log` (añade líneas sin reenviar el historial), `ui.table`, `ui.echart` y `ui.timer` | Es lo más cercano a "Streamlit pero sin reejecutar el script". Estado por elemento, eventos reales, tareas en segundo plano. Aspecto Material (Quasar) |
| Reflex | 0.11.0 (12/11/2026) | Apache-2.0 | Compila la interfaz escrita en Python a una app React con backend FastAPI. Eventos y estado por WebSocket, solo se reenvían las variables que cambian. Eventos "en segundo plano" sin bloquear la interfaz. Estado en memoria o en Redis | Versión 0.x, sin 1.0. Genera un frontend que no se controla a mano. Riesgo de cambios incompatibles |
| Panel | 1.11.1 (25/11/2026) | BSD | Servidor Bokeh. `pn.state.add_periodic_callback` para refrescos por sesión. Requiere Python 3.12 o superior | Bueno para gráficas científicas, aspecto menos moderno (interpretación) |
| Dash con Dash Mantine Components | Dash 4.5.2 (27/11/2026), DMC 3.0.0 (30/10/2026) | MIT | DMC ofrece más de 90 componentes sobre Mantine. Dash tiene "callbacks en segundo plano" con DiskCache (no recomendado en producción) o Celery con Redis | Gráficas Plotly nativas. Los trabajos largos reales piden Redis y Celery, desproporcionado para una máquina |

Fuentes: https://github.com/zauberzeug/nicegui, https://nicegui.io/documentation/section_data_elements, https://reflex.dev/docs/advanced-onboarding/how-reflex-works/, https://panel.holoviz.org/how_to/callbacks/periodic.html, https://dash.plotly.com/background-callbacks, https://github.com/snehilvj/dash-mantine-components. Nota: la versión de Mantine que usa DMC 3.0.0 **no verificada** (el README no la dice). En Dash, el README de background callbacks avisa de un problema conocido: `running` no se comporta como se espera en apps multipágina si se cambia de página durante el trabajo.

Interpretación:
- El proyecto ya descartó Dash frente a Streamlit y la página de background callbacks explica por qué la decisión era razonable: lanzar entrenamientos desde Dash exige una infraestructura (Redis, Celery) que aquí no existe y que no hace falta.
- NiceGUI es la única alternativa Python con una ventaja clara sobre Streamlit para este caso (eventos reales, `ui.log`, sin reejecución global). Pero obliga a reescribir las 12.227 líneas del panel, tiene una comunidad mucho menor y su aspecto Material no es de por sí más sobrio. Si en el futuro se saliera de Streamlit sin querer aprender React, sería la candidata.
- Reflex y Panel no ofrecen ventaja suficiente: el primero es 0.x, el segundo no mejora el aspecto.

### 2.3 Cómo lo hace el sector

Se separan tres cosas: cómo se lanza, cómo se ve el progreso y qué idea se traslada. Donde la documentación consultada no lo dice, se indica.

| Herramienta | Patrón de lanzamiento (fuente) | Progreso en directo | Idea trasladable |
|---|---|---|---|
| ClearML | Se encola una tarea en una cola y un agente que sirve esa cola la recoge, reconstruye el entorno y la ejecuta. En la interfaz se clona un experimento, se editan sus parámetros y se encola, sin tocar código. También `Task.enqueue()` (https://clear.ml/docs/latest/docs/clearml_agent/) | El agente informa de métricas del sistema al servidor. Mecanismo de refresco de la interfaz: **no verificado** | Clonar, editar y encolar como flujo básico. La web no ejecuta nada, solo escribe en una cola |
| Ray | El Jobs API (CLI, SDK de Python y REST) recibe un comando de entrada y un entorno, y el trabajo se ejecuta aunque se desconecte quien lo envió. Panel en el puerto 8265 con vistas de trabajos, clúster, actores, métricas y registros (https://docs.ray.io/en/latest/cluster/running-applications/job-submission/index.html y https://docs.ray.io/en/latest/ray-observability/getting-started.html) | La vista de métricas se refresca cada 15 s y necesita Prometheus y Grafana. Otros mecanismos: **no verificado** | El trabajo no depende de la conexión. El panel tiene una vista de recursos físicos y otra de recursos pedidos |
| SkyPilot | `sky jobs launch` por CLI. `sky dashboard` abre el panel de clústeres y trabajos, y la pestaña de trabajos muestra lo mismo que `sky jobs queue -a`. Registro con `sky jobs logs`. Detecta URL en los registros y las muestra como enlaces (https://docs.skypilot.co/en/latest/examples/managed-jobs.html). No se encontró lanzamiento desde la interfaz | **No verificado** | La interfaz como espejo de la CLI, con los mismos nombres. Enlaces extraídos del registro |
| Determined | El repositorio contiene `master`, `agent` y `webui` y describe CLI, biblioteca y WebUI (https://github.com/determined-ai/determined). Último commit: 20/03/2025 | **No verificado** | Solo como inspiración. Parece inactivo (interpretación a partir de la fecha) y no se debe tomar como referencia viva |
| Katib | Formulario con pestañas (metadatos, número de pruebas, métrica objetivo, algoritmo, hiperparámetros, plantilla) y alternativa de editar y enviar el YAML (https://www.kubeflow.org/docs/components/katib/user-guides/katib-ui/) | La página del experimento grafica resultados y la pestaña de pruebas lista cada una. Mecanismo: **no verificado**. La documentación indica que el proyecto está deprecado en favor de Kubeflow Trainer | Formulario y YAML como dos vistas del mismo objeto. Aplicable a "mostrar el comando y la configuración resultante" |
| Lightning Studios | Aplicación de entrenamiento multimáquina: se escribe el comando, se elige tipo y número de máquinas y se pulsa Run (guía de Fabric 2.2.0 en https://lightning.ai/docs/fabric/2.2.0/guide/multi_node/cloud.html, puede haber cambiado) | **No verificado** | Tres campos mínimos (comando, máquina, cantidad) y un botón. Lo demás, en "avanzado" |
| MLflow 3.18.0 | El servidor de seguimiento sirve la interfaz. La página consultada no dice que se lancen ejecuciones desde ella (https://mlflow.org/docs/latest/ml/tracking/) | No tratado | Jerarquía experimento, tabla de runs y comparación (ya recogida en la nota anterior) |
| Aim | Solo interfaz (`aim up`), sin lanzamiento. PyPI 3.29.1 de 08/05/2025, repositorio con commits en noviembre de 2026 | No tratado | Solo seguimiento. Ya recogido |
| AutoTrain (Hugging Face) | Interfaz local o en un Space. El README dice que **ya no se mantiene** (https://huggingface.co/docs/autotrain/index) | No tratado | Ninguna. No tomarlo como ejemplo |

Interpretación: el patrón común en las herramientas con lanzamiento (ClearML, Ray, SkyPilot) es que el servidor web no ejecuta el entrenamiento. Escribe una petición, y otro proceso con vida propia (agente, trabajador o controlador) la ejecuta y publica su estado. La interfaz se limita a mostrar ese estado. Para una sola máquina o un clúster Slurm, esto se reduce a algo más simple: el "agente" es el propio proceso de entrenamiento lanzado en una sesión aparte (o `sbatch`), y el "estado publicado" son los ficheros `events_*.jsonl` y un manifiesto. No hace falta cola de mensajes ni base de datos. Ninguna de las herramientas anteriores documenta (en las páginas consultadas) cómo refresca la interfaz, así que no se ha tomado de ellas la decisión entre sondeo, SSE y WebSocket.

## 3. Patrones de UX para que el panel no sea un volcado de datos

Fuentes de referencia con lo que dicen sus autores. La aplicación al panel es interpretación.

1. **Visibilidad del estado del sistema.** Nielsen (heurística 1): "mantener a los usuarios informados de lo que ocurre". Heurística 8: las interfaces "no deben contener información irrelevante o raramente necesaria". Heurística 9: los mensajes de error en lenguaje claro y con una solución. Fuente: https://www.nngroup.com/articles/ten-usability-heuristics/ (revisada por última vez el 30/01/2024).
2. **Revelado progresivo.** Nielsen (2006) recomienda mostrar al principio unas pocas opciones importantes y dejar las demás para cuando se pidan, con un control visible y bien rotulado. Dice que dos niveles es lo habitual y que los diseños con tres o más suelen tener mala usabilidad (https://www.nngroup.com/articles/progressive-disclosure/). Primer añade: usarlo con moderación y con icono acompañado de texto (https://primer.style/product/ui-patterns/progressive-disclosure/).
3. **Paneles de un vistazo.** Laubheimer (2017): un panel debe poder leerse de un vistazo y con poca interacción, no sirve para explorar datos complejos. Evitar tartas, medidores y 3D. No codificar cantidades con color. Distinguir paneles operativos (decisiones inmediatas) de analíticos (https://www.nngroup.com/articles/dashboards-preattentive/). Stephen Few definió el panel como una pantalla única con lo más importante para un objetivo, pensada para vigilar de un vistazo. La definición se confirmó solo por citas secundarias (reseña en UXmatters y una presentación de Tableau), no en el artículo de 2004: **no verificado en origen**.
4. **Tablas.** Laubheimer (2022): primera columna con un identificador legible por personas (no un id), columnas por orden de importancia, filtros visibles con indicador de filtro activo, cabeceras fijas, ocultar y reordenar columnas, acciones por lote con casillas, y panel lateral no modal en lugar de ventanas emergentes para ver el detalle de una fila (https://www.nngroup.com/articles/data-tables/).
5. **Estados vacíos.** Kaplan (2021): comunicar el estado del sistema (cargando, fallo o realmente vacío), enseñar qué hace la función y ofrecer un camino directo a la tarea clave (https://www.nngroup.com/articles/empty-state-interface-design/). Carbon distingue "sin datos", "acción del usuario" y "error", con título corto y positivo, cuerpo mínimo y una acción principal (https://carbondesignsystem.com/patterns/empty-states-pattern/).
6. **Estado con más que color.** Carbon: no depender solo del color, acompañarlo de forma o texto, con contraste mínimo 3:1, limitar a cinco o seis indicadores y consolidar un grupo con el color de mayor atención (https://carbondesignsystem.com/patterns/status-indicator-pattern/).
7. **Comparación.** Ya tratada en `frontend_referencias.md` (color único por run, ocultar campos idénticos, tabla de valores finales).

### 3.1 Qué preguntas debe contestar cada pantalla

Interpretación, a partir de lo anterior. Cada página tiene que poder responder una pregunta con una frase antes de enseñar un gráfico.

| Pregunta de la persona | Respuesta en una línea (veredicto) | Detalle a demanda |
|---|---|---|
| ¿Va bien el entrenamiento? | "En marcha. Época 7 de 30, QWK de validación 0,71, mejora en las últimas 3 épocas" o "Estancado desde la época 12" | Curvas, pérdida por lote, norma de gradiente |
| ¿Cuál es mejor? | "El run A supera al B en QWK (+0,02) con la mitad de energía" | Tabla de valores finales con extremos resaltados, curvas superpuestas, diferencias de configuración |
| ¿Cuánto tardará y cuánto costará? | "Previsto 3 h 10 min, 1,8 kWh, cabe en 2 de 2 GPU (11,2 de 15 GB)" con margen de error del predictor | Desglose del predictor (cómputo, memoria, comunicación), runs de calibración |
| ¿Puedo lanzar esto aquí? | Lista de comprobaciones con estado y causa ("GPU 1 ocupada por otro proceso") | Salida completa de `paravit doctor` |

### 3.2 Aplicado a este panel

Hechos medidos en el repositorio (30/11/2026): el panel tiene 7 páginas (`Overview`, `Live`, `Inspector`, `Run results`, `Compare`, `Cost model`, `Dataset`), 12.227 líneas de Python en `src/web/` (5.923 en `tabs/`, 989 en `ui/`), 10 ficheros con `unsafe_allow_html` y la barra lateral reúne navegación, búsqueda, selector de run y cuatro filtros.

Interpretación sobre por qué resulta difícil de interpretar y parece "de IA", sin que ninguna fuente lo afirme:
- Las páginas están organizadas por tipo de dato (curvas, calibración, confusión) y no por pregunta. Quien llega con la pregunta "¿va bien?" tiene que decidir en qué pestaña mirar.
- Hay más de un nivel de pestañas y de expanders dentro de las páginas. Nielsen recomienda dos niveles como máximo.
- Todas las secciones se renderizan con el mismo peso visual, así que nada indica qué importa.
- Los textos explicativos largos dentro de la página y las tarjetas con sombra ya se identificaron en `frontend_referencias.md` como rasgos que se corrigen con tema y redacción.

Propuesta de estructura (a validar con el autor): reducir el primer nivel a cuatro tareas, y mover el resto a "Análisis" como segundo nivel.

| Primer nivel | Contenido | Sustituye a |
|---|---|---|
| Runs | Lista con estado, veredicto de una línea, runs activos arriba, seguimiento en directo del seleccionado | Overview y Live |
| Lanzar | Hardware, formulario, estimación, comprobaciones, confirmación | Nuevo |
| Comparar | Selección de runs, tabla de valores finales, diferencias, curvas | Compare |
| Predictor | Estimación para una configuración, validación del predictor con runs reales | Cost model |
| Análisis (secundario) | Inspector, Run results, Dataset | Inspector, Run results y Dataset |

## 4. Seguridad al lanzar procesos desde una web local

Fuente dice:
- **Python, `subprocess`** (https://docs.python.org/3/library/subprocess.html). La biblioteca no invoca un shell salvo con `shell=True`. Con una secuencia de argumentos, "todos los caracteres, incluidos los metacaracteres del shell, pueden pasarse con seguridad". Con `shell=True` es responsabilidad de la aplicación entrecomillar (`shlex.quote`). Se recomienda pasar `args` como secuencia. `start_new_session=True` hace `setsid()` en el hijo y permite señalizar el grupo con `os.killpg`. Con `shell=True`, `Popen.pid` es el del shell y no el del comando.
- **OWASP, defensa contra inyección de comandos** (https://cheatsheetseries.owasp.org/cheatsheets/OS_Command_Injection_Defense_Cheat_Sheet.html). La defensa principal es no llamar a comandos del sistema. Si hay que hacerlo, parametrizar y validar con lista blanca tanto el comando como los argumentos (por ejemplo con una expresión regular que limite caracteres y longitud).
- **Ray, Jobs API sin autenticación** (CVE-2023-48022). Los avisos coinciden en que el endpoint `/api/v1/jobs` aceptaba trabajos sin autenticación. Anyscale lo calificó de característica y no de vulnerabilidad. Oligo Security llamó ShadowRay a la explotación activa. Bishop Fox recomienda aislar los endpoints del panel, activar autenticación y restringir el acceso a la API. La documentación actual de Ray muestra un aviso de que la autenticación por token está activada por defecto en clústeres locales desde Ray 2.59 y en todos desde 2.61. Fuentes: https://nvd.nist.gov/vuln/detail/cve-2023-48022 y https://www.theregister.com/security/2024/03/27/thousands-of-firms-vulnerable-to-security-bug-in-ray-ai/779533. Los avisos difieren en la puntuación (9,8 en un informe, 10 en otro).
- **Jupyter Server** (https://jupyter-server.readthedocs.io/en/latest/operators/security.html). Usa autenticación por token activada por defecto porque "el acceso al servidor Jupyter significa acceso a la ejecución de código arbitrario". Desactivarla "no se recomienda salvo que la autenticación se gestione en otra capa". La página no trata el enlace a localhost ni el DNS rebinding: **no verificado**.
- **Streamlit** (config). `server.address` queda sin definir por defecto. XSRF y CORS están activados por defecto. En 1.60 se endureció la comprobación de mensajes del host.

Interpretación, aplicada a un lanzador local:

1. **Enlazar a 127.0.0.1.** Arrancar con `--server.address 127.0.0.1` (o en `.streamlit/config.toml`), no dejarlo sin definir. Para ver el panel de VERODE desde el portátil, un túnel SSH (`ssh -L`) en lugar de abrir el puerto. Un panel que lanza procesos es, en la práctica, una puerta de ejecución de código, igual que Jupyter o el Jobs API de Ray.
2. **Dejar XSRF y CORS activados.** No tocar `enableXsrfProtection` ni `enableCORS`. Comprobar en una prueba que siguen en sus valores por defecto.
3. **Autenticación.** En local y con un solo usuario, el enlace a 127.0.0.1 y el túnel SSH son la barrera principal. Si alguna vez se expone en red, usar OIDC (`st.login`) o poner un proxy con autenticación delante. Un token propio en Streamlit exige código a medida y no se recomienda inventar el esquema. Un servidor FastAPI sí permite una dependencia de autenticación por token en cada ruta y WebSocket.
4. **Nada de `shell=True`.** El proyecto ya construye el comando como lista (`build_train_cmd(...) -> list[str]` en `src/cli.py`) y lo ejecuta con `subprocess.run(cmd, cwd=ROOT)`. El lanzador web debe reutilizar esa función y nunca concatenar texto del formulario.
5. **Lista blanca de campos, no solo de comandos.** Aunque no haya shell, un valor puede actuar como opción si empieza por un guion (inyección de argumentos). Interpretación, no está en las fuentes citadas. Reglas propuestas: cada campo del formulario se valida contra un tipo y un conjunto cerrado (estrategia entre las registradas en `StrategySpec`, modelo entre los de timm o `hf:` conocidos, épocas y lote como enteros con rango, precisión entre valores fijos). Las rutas se resuelven y se comprueba que quedan dentro de `configs/` o de las raíces de la máquina (`configs/machines/`), para evitar rutas con `..`.
6. **El parámetro `overrides` es el punto más delicado.** `build_train_cmd` acepta `overrides` (pares `clave=valor` de `--set`). Desde la web debe limitarse a un conjunto de claves permitidas, nunca texto libre.
7. **No lanzar como superusuario ni desde el nodo de login.** En VERODE el nodo de login no tiene AVX2 y la guía dice usar siempre `srun`. El lanzador web no debe intentar entrenar en el login. Para Slurm basta generar y mostrar el comando `sbatch` o `srun` (modo "ver comando", ya existe `--dry-run`) o ejecutarlo solo si la web corre en un nodo que lo permita.
8. **Un lanzamiento, una confirmación.** Mostrar el comando exacto antes de lanzar y pedir un clic explícito. Impedir doble envío. Registrar en el manifiesto quién y cuándo (en local, el usuario del sistema).
9. **Límites de recursos.** No permitir lanzar si las GPU elegidas ya tienen memoria ocupada. Una GPU solo puede asignarse a un rank (el proyecto ya anota que NCCL no admite dos ranks en la misma GPU). Limitar el número de entrenamientos simultáneos iniciados desde la web.
10. **Parada limpia.** Lanzar con `start_new_session=True` y parar con `SIGTERM` al grupo (`os.killpg`), con una espera y, si no responde, `SIGKILL`. Interpretación basada en la documentación de `subprocess`.
11. **Registros y datos sensibles.** Las rutas de datos clínicos (PANDA) y las claves de API no deben aparecer en el comando mostrado ni en el manifiesto. Pasarlas por entorno y no por argumentos.

## 5. Recomendación para este proyecto

### 5.1 Qué conviene y por qué

Contexto: una sola persona, Python, panel ya hecho en Streamlit (12.227 líneas), CLI Typer con `build_*_cmd` puras, logs en ficheros, `events_*.jsonl` con lector incremental, clúster Slurm y Kaggle.

Recomendación: **Streamlit 1.67 para la interfaz y un módulo de lanzamiento independiente de Streamlit**. Razones:
- **Coste y riesgo.** Las alternativas Python (NiceGUI, Reflex, Panel, Dash) obligan a reescribir el panel completo sin eliminar el problema de fondo, que es de estructura de la información y no de framework. La opción FastAPI con React da el mejor resultado visual pero es la más cara y exige mantener dos ecosistemas.
- **Streamlit ha cerrado la mayor parte de la distancia.** Desde 1.59 hay botones en tablas, líneas de tiempo de pasos, paneles laterales, ECharts y rejilla adaptable. Un lanzador con previsión, comprobaciones y seguimiento cabe dentro de lo que ofrece.
- **Reversibilidad.** Si el lanzador es una biblioteca (funciones puras más un gestor de procesos), se puede ofrecer después con FastAPI sin reescribirlo. La inversión no se pierde si se cambia de interfaz. Esto responde al aspecto crítico de la elección anterior: Streamlit está bien para un usuario local, pero no es el sitio para colocar la lógica de ejecución.
- **Sí hay razones de peso en contra de Streamlit** y conviene tenerlas presentes. No hay empuje del servidor, el estado vive en la sesión del navegador, cada interacción reejecuta el script, y la personalización visual por encima del tema pasa por CSS inyectado o por componentes de terceros frágiles (§1.2). Son límites aceptables a este tamaño y no a otro (§5.3).

### 5.2 Arquitectura propuesta del lanzador

Interpretación. Ninguna pieza requiere dependencias nuevas.

- **Hardware.** Reutilizar `src/doctor.py` (`collect` y `evaluate`, ya sin reservar memoria de GPU) y `src/gpu_specs.py`. Para memoria ocupada por GPU en vivo, `nvidia-smi` o `nvidia-ml-py` (13.615.71 de NVIDIA, licencia BSD, que es la distribución de los enlaces `pynvml`, según los ejemplos de su página, relación no declarada de forma expresa). Si no hay GPU, la pantalla lo dice y ofrece solo la estimación.
- **Validación.** Un modelo de datos (dataclass o pydantic) con los campos permitidos y sus rangos. Su salida es la entrada de `build_train_cmd`.
- **Estimación.** `performance_model` y `estimation_models` (los que usa la CLI `estimate`) con el hardware elegido. Se muestra con el margen de error documentado del predictor y se separan "calibrado" y "extrapolado".
- **Lanzamiento.** `subprocess.Popen(argv, cwd=ROOT, start_new_session=True, stdout=fichero, stderr=STDOUT)` y un manifiesto JSON en `logs/` con comando, PID, GPU, hora y versión del código.
- **Estado.** `os.kill(pid, 0)` más el último evento de `events_*.jsonl`, con las reglas de estado que ya tiene `EventsFollower` (estancado, final). Estados tomados de la nota anterior: Running, Finished, Failed, Crashed (latido perdido).
- **Parada.** `killpg` con SIGTERM y espera.
- **Sin cola.** Una máquina, una cola implícita: el lanzador rechaza si las GPU están ocupadas. Si se quisiera cola, ClearML y Ray enseñan que el agente es un proceso aparte. Un directorio `queue/` con un fichero por petición y un bucle que lance cuando haya GPU libres bastaría y se puede añadir después.
- **Clúster y Kaggle.** Slurm: generar la orden `sbatch` con las plantillas de `cluster/slurm/` y mostrarla, y seguir el run leyendo `logs/` sincronizados. Kaggle: la web no lanza, solo muestra (interpretación: los kernels de Kaggle se ejecutan fuera de la máquina y no se verificó ninguna API de lanzamiento).
- **La CLI no cambia.** La web llama a las mismas funciones. Cualquier lanzamiento web se puede reproducir con el comando mostrado.

### 5.3 Cuándo reconsiderarlo

Pasar a FastAPI con React (o NiceGUI) si ocurre alguna de estas cosas. Son criterios del proyecto, no de una fuente.
- Varias personas usan el panel a la vez o se despliega en red.
- Se necesita empuje con latencia baja (gráficas por lote a más de 1 Hz con varios clientes).
- Se quieren interacciones que Streamlit no ofrece, como selección enlazada entre varias gráficas con cientos de runs.
- Hay una persona que mantenga el frontend. Una tarea de TFG en solitario no justifica un segundo lenguaje.

### 5.4 Plan por fases y coste estimado

Estimaciones del proyecto en semanas de trabajo a tiempo parcial (unas 10 a 15 horas por semana, ritmo tranquilo de la fase actual). Son órdenes de magnitud, sin respaldo de ninguna fuente.

| Fase | Contenido | Esfuerzo | Entregable verificable |
|---|---|---|---|
| 1. Limpieza y veredictos | Sustituir `streamlit-option-menu` por `st.navigation`. Una línea de veredicto por run y por comparación. Estados vacíos con acción. Reducir a dos niveles de profundidad. Pasar el tema al TOML nativo y retirar CSS (ya iniciado según `frontend_referencias.md`). Retirar `unsafe_allow_html` donde sea posible | 2 a 3 semanas | Recorrido con `AppTest` y revisión visual del autor. Medida: nº de pestañas anidadas y de `unsafe_allow_html` |
| 2. Lanzador sin interfaz | Módulo con hardware, validación, estimación, lanzamiento detached, manifiesto, estado y parada. Tests con procesos falsos (`sleep`) y sin GPU | 2 a 3 semanas | `pytest` en CPU. La CLI gana `paravit launch` o `status`/`stop` si se desea |
| 3. Página "Lanzar" y seguimiento | Formulario con estimación en vivo, comprobaciones con `st.status(type="step")`, confirmación en `st.dialog`, lista de runs activos con parar. Seguimiento con el `EventsFollower` actual | 2 a 3 semanas | Entrenamiento real corto de `vit_tiny_patch16_224` lanzado y parado desde la web |
| 4. Seguridad y pruebas | Lista blanca de `overrides`, comprobación de enlace a 127.0.0.1, XSRF activo, pruebas de rutas con `..` y valores que empiezan por guion | 1 semana | Tests unitarios de validación |
| 5. Opcional, solo si se cumple §5.3 | Extraer una API FastAPI sobre el módulo de la fase 2 (SSE para el progreso) y un frontend React con ECharts y TanStack Table en tres vistas (Runs, Lanzar, Comparar) | 8 a 14 semanas para tres vistas, 3 a 5 meses para paridad con el panel actual | Solo si hay motivo |

Las fases 1 a 4 suman de 7 a 10 semanas a ese ritmo y no cierran puertas. La fase 1 se puede hacer ya sin esperar a la 2, y es la que más responde al comentario del autor sobre la dificultad de interpretación.

### 5.5 Qué no hacer

- No añadir `streamlit-shadcn-ui`, `streamlit-antd-components` ni `streamlit-elements` como base visual (§1.2).
- No guardar el `Popen` en `st.session_state` como único registro del proceso.
- No usar `st.form` para el lanzamiento (§1.3).
- No activar `server.enableAgentApi`.
- No abrir el puerto del panel en VERODE sin túnel ni autenticación.

## 6. Pendiente de comprobar

- Cómo refrescan la interfaz ClearML, Ray (más allá de las métricas), SkyPilot, Determined y Lightning (sondeo, SSE o WebSocket). No lo dicen las páginas consultadas.
- Capacidad de lanzar desde la interfaz de SkyPilot y de MLflow (no se encontró en la documentación).
- Funcionamiento de `streamlit-shadcn-ui` 1.5.0 con Streamlit 1.67.0 (solo se leyó que exige 1.60 o superior y que hay una advertencia sobre Starlette).
- Licencias de `streamlit-option-menu` y `streamlit-antd-components` (aparecen como MIT en GitHub, vacías en los metadatos de PyPI).
- Rendimiento comparado de Recharts, ECharts y uPlot con las series reales del proyecto.
- El enlace a localhost y el DNS rebinding en Streamlit (la documentación de configuración consultada no los trata). Conviene probarlo con una petición con cabecera `Host` ajena.
- Notas de versión de Streamlit 1.53 a 1.58 (no leídas).
- Qué versión de Mantine usa Dash Mantine Components 3.0.0.
- La definición original de Few (2004), solo confirmada por fuentes secundarias.
- La API de Kaggle para lanzar kernels desde la web (no consultada).

## 7. Fuentes consultadas (30/11/2026)

Streamlit:
- https://docs.streamlit.io/develop/quick-reference/release-notes
- https://docs.streamlit.io/develop/quick-reference/release-notes/2026
- https://docs.streamlit.io/develop/concepts/architecture/fragments
- https://docs.streamlit.io/develop/concepts/architecture/forms
- https://docs.streamlit.io/develop/concepts/multipage-apps/page-and-navigation
- https://docs.streamlit.io/develop/concepts/design/multithreading
- https://docs.streamlit.io/develop/concepts/connections/authentication
- https://docs.streamlit.io/develop/concepts/custom-components
- https://docs.streamlit.io/develop/api-reference/charts/st.echarts_chart
- https://docs.streamlit.io/develop/api-reference/status/st.status
- https://docs.streamlit.io/develop/api-reference/configuration/config.toml.md

Componentes y paquetes (PyPI y GitHub):
- https://github.com/ObservedObserver/streamlit-shadcn-ui
- https://github.com/PablocFonseca/streamlit-aggrid
- https://github.com/okld/streamlit-elements
- https://github.com/nicedouble/StreamlitAntdComponents
- https://github.com/victoryhb/streamlit-option-menu
- https://github.com/arnaudmiribel/streamlit-extras
- https://github.com/mkhorasani/Streamlit-Authenticator
- https://pypi.org/project/nvidia-ml-py/

Alternativas de stack:
- https://github.com/zauberzeug/nicegui y https://nicegui.io/documentation/section_data_elements
- https://github.com/reflex-dev/reflex y https://reflex.dev/docs/advanced-onboarding/how-reflex-works/
- https://panel.holoviz.org/how_to/callbacks/periodic.html
- https://dash.plotly.com/background-callbacks
- https://github.com/snehilvj/dash-mantine-components
- https://ui.shadcn.com/docs y https://ui.shadcn.com/docs/components/data-table
- https://github.com/leeoniya/uPlot
- https://fastapi.tiangolo.com/advanced/websockets/
- https://github.com/sysid/sse-starlette

Herramientas del sector:
- https://clear.ml/docs/latest/docs/clearml_agent/
- https://docs.ray.io/en/latest/cluster/running-applications/job-submission/index.html
- https://docs.ray.io/en/latest/ray-observability/getting-started.html
- https://docs.skypilot.co/en/latest/examples/managed-jobs.html (resultado de búsqueda, la página del panel dio 404)
- https://github.com/determined-ai/determined
- https://www.kubeflow.org/docs/components/katib/user-guides/katib-ui/
- https://mlflow.org/docs/latest/ml/tracking/
- https://github.com/aimhubio/aim
- https://huggingface.co/docs/autotrain/index
- https://lightning.ai/docs/fabric/2.2.0/guide/multi_node/cloud.html (resultado de búsqueda)

UX:
- https://www.nngroup.com/articles/progressive-disclosure/
- https://www.nngroup.com/articles/empty-state-interface-design/
- https://www.nngroup.com/articles/dashboards-preattentive/
- https://www.nngroup.com/articles/data-tables/
- https://www.nngroup.com/articles/ten-usability-heuristics/
- https://primer.style/product/ui-patterns/progressive-disclosure/
- https://carbondesignsystem.com/patterns/empty-states-pattern/
- https://carbondesignsystem.com/patterns/status-indicator-pattern/

Seguridad:
- https://docs.python.org/3/library/subprocess.html
- https://cheatsheetseries.owasp.org/cheatsheets/OS_Command_Injection_Defense_Cheat_Sheet.html
- https://nvd.nist.gov/vuln/detail/cve-2023-48022
- https://www.theregister.com/security/2024/03/27/thousands-of-firms-vulnerable-to-security-bug-in-ray-ai/779533
- https://jupyter-server.readthedocs.io/en/latest/operators/security.html
