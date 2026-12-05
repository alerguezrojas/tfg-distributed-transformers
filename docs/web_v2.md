# Web v2: FastAPI y React en paralelo a Streamlit

> Decisión del 01/12/2026, a petición del autor ("profesionalizar la web con React o algo que haga
> que valga la pena el salto"). Estado de cada fase en [`roadmap.md`](roadmap.md). La web actual
> (Streamlit, [`web_producto.md`](web_producto.md)) se mantiene hasta que la nueva llegue a paridad.

## 1. Por qué ahora

[`research/frontend_stack.md`](research/frontend_stack.md) (§2.1 y §5.3-5.4) recomendaba no migrar
mientras el problema fuera la estructura de la información, y esa estructura ya está resuelta
(`web_producto.md`). Lo que cambia es el criterio de §5.3, "interacciones que Streamlit no ofrece":
el estudio por capas (mapas de calor de capa × tiempo, la figura de la arquitectura coloreada,
atención por cabeza) pide enlaces entre vistas, selección que viaja de un gráfico a otro y gráficas
con miles de puntos, y ahí Streamlit repinta la página entera en cada gesto. Además el autor
quiere una interfaz que se vea y se sienta como un producto.

## 2. Qué se reutiliza

Casi nada se escribe de nuevo. Todos los módulos de `src/web/*.py` salvo `app.py` y `ui/` no
importan Streamlit y son la lógica de la web: `run_registry` (descubrir runs), `run_summary` y
`analysis/verdict.py` (estado y veredicto), `run_meta`, `run_details`, `events_reader`,
`inspector_data` (`layer_matrix`), `architecture_view`, `arch_figure`, `launch_form`… La API los
llama y da forma JSON a lo que devuelven; no hay lógica duplicada. Dos retoques mínimos para poder
hacerlo: `load_epoch_frame` (el cargador de la tabla de épocas) pasa de `ui/helpers.py` a
`log_parser.py`, y `run_summary.snapshot` se hace público.

## 3. Pila

| Pieza | Elección (versión fijada) |
|---|---|
| Backend | FastAPI 0.165 + uvicorn 0.55 (`src/api/`), modelos Pydantic en las rutas |
| Bundler y lenguaje | Vite 8, React 19.3, TypeScript 6 estricto, pnpm 11, Node 24 |
| Datos y rutas | TanStack Query 5, React Router 7 |
| Estilo | Tailwind 4 con componentes al estilo shadcn/ui copiados al proyecto (`components/ui/`) |
| Gráficas | ECharts 6 (importación modular: mapas de calor y series largas) |
| Tipos de la API | `openapi-typescript` a partir del OpenAPI de FastAPI (`pnpm gen:api`) |
| Tests | Vitest + Testing Library en el frontend; pytest con `TestClient` en el backend |

Las versiones exactas están en `frontend/package.json` y `frontend/pnpm-lock.yaml` (commiteado).
`openapi-typescript` declara soporte de TypeScript 5 y se usa con la 6 sin problemas; si se
quejara, basta fijar TypeScript 5.9.

## 4. Arquitectura

```
logs/  --lee-->  src/web/*.py (lógica pura)  -->  src/api/  (FastAPI, solo lectura)
                                                    |-- /api/*          JSON tipado (esquema OpenAPI en /openapi.json)
                                                    '-- /               frontend/dist (SPA)
```

- **Un solo proceso**: `paravit web [--port 8600]` sirve la API en `/api` y el frontend construido
  en `/` (cualquier ruta desconocida devuelve `index.html`, que resuelve React Router; `/api/*`
  mantiene sus propios 404). Si falta `frontend/dist`, lo dice con el comando para construirlo.
- **Solo 127.0.0.1**, sin opción de cambiar el host, y `TrustedHostMiddleware` rechaza cualquier
  otro `Host` (también frente a DNS rebinding). Para usarla en un clúster, túnel SSH.
- **Sin torch ni timm** (invariante de `AGENTS.md`): `tests/unit/test_api.py` lo comprueba
  importando todo `src.api` en un proceso limpio (tampoco Streamlit).
- **Identificador de run**: el sello de tiempo `DDMMYYYY_HHMMSS`, que ya es la clave con la que
  `discover_runs` indexa los runs. Es seguro en una URL y estable. El id nunca construye una ruta:
  se valida con una expresión regular y se busca en el registro ya descubierto; si no está, 404
  (S8707 de SonarCloud). Si dos runs de carpetas distintas comparten sello, cada uno es un run y su
  id lleva un sufijo de cuatro hexadecimales derivado de su carpeta
  (`DDMMYYYY_HHMMSS-a1b2`, regex `\d{8}_\d{6}(?:-[0-9a-f]{4})?`), estable mientras la carpeta no
  se mueva; el sello suelto de un sello repetido es ambiguo y da 404. `discover_runs` empareja los
  artefactos (CSV, eventos, tests) dentro de la carpeta de su `train_*.log`, y la tabla de runs
  avisa del duplicado (columna de nota en la web v2, *Summary* en Streamlit).
- **Caché**: el registro de runs se refresca cada 5 s; el estado plegado de los eventos y el
  resumen se guardan por versión del fichero (mtime **y tamaño**: dos escrituras dentro del mismo
  tic del reloj siguen cambiando la clave), con la misma regla de runs recientes que
  `ui/run_data.py`. Todas las respuestas de `/api/` llevan `Cache-Control: no-store`, para que ni
  el navegador ni un proxy congelen un run en curso. Un test (`test_a_growing_run_is_never_served_frozen`)
  hace crecer los eventos y el log entre dos llamadas, con el mismo mtime, y comprueba que cada
  endpoint ve lo nuevo.
- **Tipos**: `src/api/schemas.py` define las respuestas; `frontend/src/api/openapi.json` y
  `schema.d.ts` se generan y se commitean (el CI del frontend no necesita Python) y un test falla si
  el OpenAPI del backend se desincroniza.

### Seguridad

La auditoría de la incidencia #336 (listas `insecure-defaults` y `sharp-edges` de Trail of Bits) no
encontró bloqueantes; estos son los refuerzos aplicados:

- **Cabeceras en todas las respuestas** (`SecurityHeadersMiddleware` en `src/api/app.py`):
  `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` y
  `X-Frame-Options: DENY`. La CSP es la red de seguridad del único `dangerouslySetInnerHTML` (la
  figura de arquitectura):
  `default-src 'self'; script-src 'self' 'sha256-<script de tema>'; style-src 'self'
  'unsafe-inline'; img-src 'self' data:; font-src 'self'; object-src 'none'; base-uri 'none';
  frame-ancestors 'none'; connect-src 'self'`. El hash del script inline de tema se calcula al
  arrancar a partir de `frontend/dist/index.html`, así que no se rompe si el script cambia.
  `style-src 'unsafe-inline'` hace falta por los estilos que escriben React y ECharts. Se comprobó
  en Chrome sin ventana, con la consola abierta, en Runs y en Run (las siete pestañas de *Inside
  the model*, tema claro y oscuro): sin violaciones.
- **Sin `/docs` ni `/redoc`**: cargaban Swagger UI desde un CDN sin SRI en el origen de la API.
  `/openapi.json` se mantiene (`pnpm gen:api` lo lee).
- **Un spec de arquitectura mal formado no da 500**: `architecture_view` degrada a `svg=null` con
  una nota y la tabla genérica de módulos.
- **Tope de tamaño** (`src/web/size_limit.py`, compartido con Streamlit): un `events_*.jsonl` o un
  `train_*.log` por encima de 1 GB (`PARAVIT_WEB_MAX_BYTES` lo cambia, en bytes) no se lee entero:
  el run se muestra como *Too large for the web*, con el motivo.

### Endpoints de la fase 1

| Ruta | Respuesta |
|---|---|
| `GET /api/runs` | Filas de la tabla de runs: estado, veredicto de una frase, métrica principal, test, duración |
| `GET /api/runs/{run_id}` | Cabecera (veredicto, problemas), ajustes, comando y curvas por época; `val_metrics`: cada columna `val_*` del CSV de épocas salvo `val_loss` (con `label`, `higher_is_better` y un valor por época de `curves`), la métrica principal primero; vacía sin CSV |
| `GET /api/runs/{run_id}/layers` | Matrices capa × tiempo: `grad_norm`, `weight_norm`, `update_ratio` (evento `layers`); `act_rms`, `grad_rms`, `rel_update`, `eff_rank_frac` y entropía de atención media por bloque (evento `activations`). Cada una con su escala (log o 0-1) y una línea "How to read it" |

Las capas van en orden de profundidad (el de los eventos); las de activaciones se limitan a los
nodos de la figura de la arquitectura (sin atención ni MLP sueltos). El tiempo es la época
fraccionaria y se adelgaza a 300 columnas como máximo.

### Endpoints de la página Run: clases y casos

| Ruta | Respuesta |
|---|---|
| `GET /api/runs/{run_id}/classes?epoch=` | `ClassReport`: matriz de confusión (filas = etiqueta real), soporte y recall por clase, exactitud y, si la tarea es ordinal, `within_one` (a una clase como mucho); `first` da lo mismo en la primera época con datos, para las deltas. Sale de `val_probs`/`val_targets` de `inspect_<sello>/epoch_NNN.npz` (la validación completa, solo si el monitor la guardó) |
| `GET /api/runs/{run_id}/cases?epoch=` | `CaseSet`: los casos del panel de Grad-CAM (`index` = posición en `panel`) con etiqueta, predicción y probabilidades de la época; en PANDA también `sample_id`, `detail` (`Gleason 4+3`) y `provider` |
| `GET /api/runs/{run_id}/cases/{k}/image?layer=tissue\|cam&epoch=` | JPEG de 512 px como mucho. `tissue`: la imagen original si el dataset está en esta máquina (`image_source: "dataset"`), si no la miniatura de 64 px ampliada a 256 px. `cam`: el mapa de la época ampliado (bicúbico) sobre `tissue` con `alpha = 0,75·c^1,2` y color magma(0,25 + 0,75·c), con una LUT de NumPy (sin matplotlib) |

Solo tareas de una etiqueta (multiclase, ordinal o no); con multietiqueta o binaria, `available:
false` y una razón. Sin `epoch`, la época es la mejor del veredicto si tiene datos, si no la última;
una época sin `.npz` da 400 (`k` fuera de rango, 404; `layer` no válido, 400). Los `.npz` respetan el
tope de `size_limit` y las imágenes se cachean (LRU de 64).

**Imágenes originales (PANDA).** `src/web/case_images.py` (puro, sin torch) reconstruye la partición
de validación como `PandaDataset`: `train.csv` unido a `splits.csv` por `image_id`, solo `split ==
"val"`, los centros de `data.providers.val` si los hay y **ordenado por `image_id`** (no por el
orden de `train.csv`). La posición `indices[panel[k]]` da la biopsia; el mosaico está en
`data.mosaics` (por omisión `mosaics_l1_16x256`) bajo la raíz `data_roots.panda` de los perfiles de
máquina. Un test comprueba que el orden coincide con el del Dataset. Con otros datasets (o sin los
datos), `image_source: "thumbnail"` y `sample_id`, `detail` y `provider` a `null`.

### Endpoints de las pestañas Training y Log

Módulo `src/api/training.py` (reutiliza `inspector_data` y `log_anomalies`, sin Streamlit ni torch).

| Ruta | Respuesta |
|---|---|
| `GET /api/runs/{run_id}/training` | `TrainingView`: `curves` (épocas y, si la tabla de épocas tiene una columna `lr`, el LR de cada una; las pérdidas, las métricas de validación y el test salen de `RunDetail`), `pace` (segundos, muestras/s y espera del DataLoader por época; por lote si hay eventos `batch`; cifras y el diagnóstico de `diagnose_data_wait`) y `system` (una serie por GPU y del anfitrión de los eventos `system`, resumen por GPU y energía). Cada parte trae `available` y `needs`, la frase de la opción que la produce (la misma que `View.needs` de Streamlit) |
| `GET /api/runs/{run_id}/log?lines=` | `RunLog`: las últimas `lines` líneas (5000 por omisión, 1-20000), `total_lines`, `first_line`, `truncated`, el tamaño, y hasta 5 líneas con anomalías de todo el log (`EXPLODE`, `VANISH`, `DEAD`, `OOM`...) con su recuento. Un pase en streaming con una cola acotada; por encima de `PARAVIT_WEB_MAX_BYTES` no se lee y `note` lo dice |

Las series del sistema se adelgazan a 600 puntos por serie (`thinned`) y las de lote a 1500; el
resumen y la energía usan todas las muestras. La energía es la integral trapezoidal de la potencia
muestreada, no una medida. `RunDetail.live` (`epoch`, `epochs`, `batch`, `n_batches`) solo existe
mientras el run está `running`. La ruta del log sale del `RunInfo` ya descubierto, nunca de la URL.

### Endpoints de la fase 2 (*Inside the model*)

| Ruta | Respuesta |
|---|---|
| `GET /api/runs/{run_id}/layer-study` | Mapas capa × época de cada estadística (`layer_study.series`/`epoch_matrix`), con los valores y el cambio frente a la primera época (`change`: log10 del cociente en las métricas log, diferencia en las demás); comprobación del LLRD (`llrd_check`, solo ViT; si no aplica, la razón) y lecturas (`readings`) |
| `GET /api/runs/{run_id}/architecture?metric=&sample=&block=` | Figura formal como SVG (la de `arch_figure.render_svg`, leída de la spec del modelo real, con el texto en el color de la página), tabla por etapa, lectura de la captura (`diagnose`), métricas disponibles y lista de capturas (la última por defecto) |
| `GET /api/runs/{run_id}/attention?sample=` | Entropía de atención 0-1 por bloque y cabeza de una captura |
| `GET /api/runs/{run_id}/histograms?kind=&group=` | Histogramas de un grupo (pesos o gradientes) en todas las épocas, con las épocas a apilar |
| `GET /api/runs/{run_id}/alerts` | Tabla cronológica (`alert_frame`) y el resumen agrupado del veredicto |

La figura se dibuja en el servidor y el frontend solo la inserta: la geometría sale de la spec del
modelo (nada inventado) y no hay una segunda implementación en TypeScript. Sin monitor, los
endpoints responden con `available: false` y una razón, o con listas vacías, y la página dice que
el run no lo registró. Un parámetro fuera de rango (`sample`, `block`, `metric`, `group`) da 422.
La pestaña activa viaja en la URL (`?tab=architecture`) y `?theme=dark|light` fija el tema.

## 5. Desarrollar y construir

```bash
# Backend (en la raíz del repositorio)
uv sync
uv run paravit.py web --port 8600            # API en /api, esquema en /openapi.json

# Frontend (otra terminal)
cd frontend
pnpm install --frozen-lockfile
pnpm dev                                     # Vite en 127.0.0.1:5173, proxy de /api al 8600
pnpm test                                    # Vitest
pnpm typecheck && pnpm lint
pnpm build                                   # frontend/dist, lo que sirve `paravit web`
pnpm gen:api                                 # tras tocar schemas.py o las rutas
```

El CI (`.github/workflows/ci.yml`, job `frontend`) ejecuta instalación congelada, typecheck, lint,
tests y build.

## 5b. Sistema visual

Dirección **H**, aprobada por el autor el 04/12/2026 tras rechazar otras por "oler a IA": superficies
blancas redondeadas sobre un gris muy claro, un solo acento violeta, un bloque oscuro para *Inside
the model*, cifras grandes y casi nada de ornamento. Los valores viven en `frontend/src/index.css` y
los bloques de interfaz en `frontend/src/components/ui/primitives.tsx`.

- **Tokens** (claro por defecto; el oscuro sigue al sistema, o se fuerza con `?theme=dark|light` o el
  selector de la barra superior): `page #F5F5F7`, `surface #FFFFFF`, `surface-2 #F2F2F5`, `ink
  #1D1D1F`, `ink-2 #6E6E73` (`ink-3` es un alias del mismo valor), `rule #E3E3E8`, `rule-soft
  #EDEDF0`, `accent #4C3FB0`, `good #1F7A4D` sobre `#EEF7F1`, `critical #B23A0A` sobre `#FDF0E8`,
  `val-loss #D2557F`, `train #8E90A0` y el bloque oscuro `slab #17151F` con texto `#EDEBF5` y
  secundario `#B4B0C8`. El acento es para enlaces, selección, foco, cifras destacadas y notas.
- **Tema oscuro**: mismo violeta con matiz, subido de luminosidad (`page #0F0E14`, `surface
  #18161F`, `surface-2 #211F2B`, `ink #EDEBF5`, `ink-2 #A9A5BD`, `accent #A99DF2`) y los tonos de
  estado aclarados sobre tintes oscuros. El bloque oscuro se aclara un punto (`#1D1A2C`) para no
  perderse sobre la página. `charts.test.ts` comprueba 4,5:1 en `ink`, `ink-2`, `accent`, cada
  estado sobre su tinte y el texto del bloque oscuro, y 3:1 en las curvas, en los dos temas.
- **Tipografía**: Geist variable, auto-alojada con `@fontsource-variable/geist` (CSP `font-src
  'self'`; sustituye a IBM Plex). Cifras tabulares. Monoespaciada solo para comandos y código. Sin
  etiquetas en mayúsculas, sin cadenas con punto medio y sin flechas en los enlaces.
- **Forma**: superficies grandes de 24 px, el bloque oscuro de 32 px, imágenes de 14-16 px y
  botones, filtros y segmentados en píldora. Sin sombras salvo el realce de la píldora activa y el
  tooltip; las superficies no llevan borde.
- **Estado**: un punto en las tablas, o una píldora con tinte suave (`StatePill`) en la barra del
  run; los avisos del veredicto van en una nota con icono de información (de aviso solo los graves).
- **Gráficas** (`lib/charts.ts`, `lib/insideCharts.ts`): métrica de validación en el acento, pérdida
  de validación en rosa, entrenamiento en gris discontinuo; rejilla casi invisible, punto de la mejor
  época con su valor y, en la pestaña Loss, sombreado donde sube la pérdida (solo si el veredicto lo
  dice: `lossShadeFrom`). Rampas violeta para magnitudes y violeta a naranja para cambios. Canvas no
  lee variables CSS, así que `LIGHT` y `DARK` repiten los tokens y `charts.test.ts` comprueba que
  coinciden con `index.css`. Cada gráfica de curvas lleva su alternativa en tabla.
- **Página Run**: `/runs/:id` es el *Overview* y `/runs/:id/inside` es *Inside the model*, con una
  subbarra (título, estado y pestañas). El *Overview* tiene cabecera, banda de cifras (`KpiStrip`,
  con "delta desde la época 1", `lib/overview.ts`), *Case by case*, *How it learned*, el bloque
  oscuro, *Grade by grade* / *Class by class* y *Run details*. El bloque oscuro solo aparece con `has_layers` y mapa `act_rms`: la pila isométrica
  ilumina cada bloque por su recorrido (máximo menos mínimo del RMS de activación a lo largo de las
  épocas, en valores crudos y lineales, normalizado al mayor del run; en escala logarítmica los
  bloques de RMS pequeño se iluminarían tanto como los grandes) y el mapa de calor usa el mismo
  mapa como fracción del máximo (`lib/blocks.ts`). El texto se genera de los datos.
- **Banda de cifras**: métrica principal en `verdict.best_epoch` (con su cambio desde la primera
  época de `curves`); si las clases son ordinales y `/classes` está disponible, *Within one grade* y
  *Exact grade* (cambio en puntos frente a `first`); si no, *Accuracy* de `val_metrics`; y AUC si no
  es la principal. Duración, energía y épocas van en la línea de hechos de la cabecera.
- **Case by case** (`CaseViewer`, `lib/cases.ts`): sale de `/cases`; abre el caso fallido con menor
  probabilidad máxima (el más dudoso), o el 0. Las imágenes son `<img>` a `/cases/{k}/image` (la capa
  `cam` solo si `has_cam`); con `image_source: "thumbnail"` avisa de que son miniaturas. **Class by
  class** (`ClassSection`) usa `/classes` y, para el ejemplo, el primer caso del panel con esa
  etiqueta. Las dos secciones se ocultan sin datos (sin monitor, multietiqueta o binaria).
- **Nombres legibles**: `lib/names.ts` (modelo timm a "ViT-B/16", dataset a "PANDA"), con respaldo al
  id; el backend no tiene nombres visibles. *Run details* (`lib/details.ts`) resume los ajustes que
  existan (no inventa filas) y `RunDetail.devices` aporta el hardware.
- **Página Run, cinco pestañas previstas** (subbarra): *Overview*, *Training*, *Errors* (pendiente,
  fase 3b), *Inside the model* y *Log*. **Training** (`/runs/:id/training`, "How did training go?")
  tiene un solo segmentado en píldora (`?view=curves|pace|system`); las vistas sin datos pasan al
  final atenuadas (`muted`) y, al elegirlas, una frase dice la opción que las produce. Cada gráfica
  va en un `ChartCard` (la gráfica, "Show the values as a table" y un botón pequeño "CSV" que genera
  el fichero en el cliente, `lib/download.ts`). *Curves*: pérdidas, todas las métricas `val_*`
  (la principal en el acento y con el punto de la mejor época; a partir de la cuarta, punteadas),
  línea discontinua del test y línea fina en la mejor época de cada gráfica. *Pace*: cifras, el
  diagnóstico de espera del DataLoader y barras por época o líneas por lote. *System*: cifras,
  tabla por GPU y una gráfica por magnitud (una línea por GPU) y por la máquina. **Log**
  (`/runs/:id/log`): tabla completa de ajustes con filtro, el comando y el log con filtro de texto
  (se quedan las líneas que coinciden, con el texto marcado), aviso de anomalías, descarga de lo
  que se ve y, si el servidor solo envió la cola, el aviso y un botón para cargar hasta 20 000
  líneas.
- **Refresco en directo** (`lib/live.ts`): mientras `run.state === "running"` todas las consultas
  de la página de un run (Overview, Training, Inside the model, Log) usan `refetchInterval` de 5 s
  (`useLiveMs`, que comparte la consulta `["run", id]` y no añade peticiones); al terminar el run
  el último refresco trae los datos finales y se apaga solo. TanStack no refresca en pestañas en
  segundo plano. La subbarra muestra "Live" con un punto que late (solo con movimiento permitido) y
  la época y el lote actuales (`RunDetail.live`). El log sigue el final del texto mientras el
  lector no suba.
- **Mapa capa x tiempo**: con más de 60 columnas (una por captura del monitor, ~700 en un run
  largo) las celdas van contiguas, sin borde, para que no se lea como un código de barras. Vive en
  *Inside the model* (pestaña "Layer x time"), junto a "Layer x epoch" (una columna por época).
  La línea de la mejor época se dibuja con `markLine` (filete `rule-strong`, etiqueta "best").
- **Nivel de los problemas del veredicto**: icono de aviso solo para los graves y de nota para los
  informativos (`problem_levels` en `RunDetail.verdict`, calculado en `analysis/verdict.py` con la
  misma regla que ordena los problemas). La columna "Notes" de Runs muestra solo el primero (o el
  motivo del fallo), truncado con puntos suspensivos y el texto completo en `title`; por debajo de
  640 px el estado queda como un punto con su etiqueta en `aria-label`.
- **Contraste**: todos los tokens de texto, `ink-3` incluido, llegan a 4,5:1 sobre `page`,
  `surface` y `surface-2` en los dos temas (lo comprueba `charts.test.ts`).
- **Peso**: ECharts ya se importaba por módulos (`echarts/core` con los gráficos, componentes y
  renderer usados) y pesa ~600 kB por sí mismo; se carga bajo demanda (`EChart.tsx` hace `lazy` de
  `EChartCanvas.tsx`), de modo que la página Runs y el trozo de Run no lo descargan (el trozo de
  Run pasa de 610 a 32 kB; ECharts queda en su propio trozo de ~597 kB).
- **Panel o no**: un `Panel` (borde y fondo `surface`) solo contiene gráficas y tablas. Los
  resúmenes, lecturas y descripciones van directos sobre la página, separados por reglas y
  espacio, no en tarjetas anidadas.
- **Tablas**: cabecera fija de 32 px sobre `surface-2`, filas de 36 px, reglas de 1 px y, en
  estrecho, columnas secundarias ocultas o desplazamiento horizontal dentro del panel (`TH`/`TD`).
- **Responsive**: la barra superior se envuelve en estrecho; las rejillas de dos columnas
  usan `minmax(0, 1fr)` para que una gráfica no desborde la página a 400 px.

## 6. Plan por fases

1. **Runs + Run + Layers** (hecha): tabla de runs con orden y filtro; página de run con
   veredicto, métricas, curvas y mapas de calor por capa.
2. **Inside the model completo** (hecha): la figura de la arquitectura coloreada, atención por cabeza,
   histogramas de pesos y gradientes, alertas.
2b. **Run: Training y Log + refresco en directo** (fase 3a, hecha): curvas completas, ritmo y
   sistema con tabla y CSV por gráfica, ajustes completos y log filtrable, y todas las pestañas del
   run se refrescan cada 5 s mientras está en marcha. Sigue la pestaña *Errors* (fase 3b).
3. **Compare**: veredicto de comparación, tabla de valores finales y *bootstrap* emparejado.
4. **Launch**: formulario, estimación y comprobaciones, con lanzamiento sobre `src/jobs/` y el
   seguimiento en directo por SSE (la API deja de ser solo de lectura aquí).
5. **Predictor y Dataset**.
6. **Retirar Streamlit** cuando haya paridad y el autor lo apruebe.

Paridad con la web actual significa que cada pregunta que responde hoy una página se contesta igual
de bien en la nueva; no se borra `src/web/app.py` antes.

## Datos mostrados: reglas que conviene recordar

- **Duración:** `run_end.total_time_s` si el run tiene eventos (reloj de pared, evaluación incluida); si no, la suma de las épocas de su tabla. Es la misma regla en la tabla, la cabecera y el veredicto.
- **Estado:** `early_stopped` solo si hizo menos épocas que las planificadas; con todas hechas es `completed` aunque la paciencia se agotara en la última.
- **Ordenar por Best val / Test** agrupa por métrica (QWK, AUC y F1 no se comparan) y lo avisa sobre la tabla.
- **Posición en el mapa capa x tiempo:** `(epoca - 1) + (batch - 1) / n`; una captura nunca cae en la época siguiente.
