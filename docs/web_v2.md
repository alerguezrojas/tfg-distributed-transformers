# La web: FastAPI y React

> Decisión del 01/12/2026, a petición del autor ("profesionalizar la web con React o algo que haga
> que valga la pena el salto"). Estado de cada fase en [`roadmap.md`](roadmap.md). Convivió
> con la anterior (Streamlit, [`web_producto.md`](web_producto.md)) hasta igualarla; esa se retiró el
> 23/12/2026 (§6).

## 1. Por qué ahora

[`research/frontend_stack.md`](research/frontend_stack.md) (§2.1 y §5.3-5.4) recomendaba no migrar
mientras el problema fuera la estructura de la información, y esa estructura ya está resuelta
(`web_producto.md`). Lo que cambia es el criterio de §5.3, "interacciones que Streamlit no ofrece":
el estudio por capas (mapas de calor de capa × tiempo, la figura de la arquitectura coloreada,
atención por cabeza) pide enlaces entre vistas, selección que viaja de un gráfico a otro y gráficas
con miles de puntos, y ahí Streamlit repinta la página entera en cada gesto. Además el autor
quiere una interfaz que se vea y se sienta como un producto.

## 2. Qué se reutiliza

Casi nada se escribe de nuevo. Los módulos de `src/runs/` y `src/views/` (hasta el 23/12/2026, `src/web/`) son la lógica de la web: `run_registry` (descubrir runs), `run_summary` y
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
logs/  --lee-->  src/runs/, src/views/ (lógica pura)  -->  src/api/  (FastAPI, solo lectura)
                                                    |-- /api/*          JSON tipado (esquema OpenAPI en /openapi.json)
                                                    '-- /               frontend/dist (SPA)
```

- **Un solo proceso**: `paravit web [--port 8600]` sirve la API en `/api` y el frontend construido
  en `/` (cualquier ruta desconocida devuelve `index.html`, que resuelve React Router; `/api/*`
  mantiene sus propios 404). Si falta `frontend/dist`, lo dice con el comando para construirlo.
- **Solo 127.0.0.1**, sin opción de cambiar el host, y `TrustedHostMiddleware` rechaza cualquier
  otro `Host` (también frente a DNS rebinding). Para usarla en un clúster, túnel SSH.
- **Sin torch ni timm** (invariante de `AGENTS.md`): `tests/unit/test_api.py` lo comprueba
  importando todo `src.api` en un proceso limpio.
- **Identificador de run**: el sello de tiempo `DDMMYYYY_HHMMSS`, que ya es la clave con la que
  `discover_runs` indexa los runs. Es seguro en una URL y estable. El id nunca construye una ruta:
  se valida con una expresión regular y se busca en el registro ya descubierto; si no está, 404
  (S8707 de SonarCloud). Si dos runs de carpetas distintas comparten sello, cada uno es un run y su
  id lleva un sufijo de cuatro hexadecimales derivado de su carpeta
  (`DDMMYYYY_HHMMSS-a1b2`, regex `\d{8}_\d{6}(?:-[0-9a-f]{4})?`), estable mientras la carpeta no
  se mueva; el sello suelto de un sello repetido es ambiguo y da 404. `discover_runs` empareja los
  artefactos (CSV, eventos, tests) dentro de la carpeta de su `train_*.log`, y la tabla de runs
  avisa del duplicado (columna de nota).
- **Caché**: el registro de runs se refresca cada 5 s; el estado plegado de los eventos y el
  resumen se guardan por versión del fichero (mtime **y tamaño**: dos escrituras dentro del mismo
  tic del reloj siguen cambiando la clave), con la misma regla de runs recientes que
  `ui/run_data.py`. Todas las respuestas de `/api/` llevan `Cache-Control: no-store`, para que ni
  el navegador ni un proxy congelen un run en curso. Un test (`test_a_growing_run_is_never_served_frozen`)
  hace crecer los eventos y el log entre dos llamadas, con el mismo mtime, y comprueba que cada
  endpoint ve lo nuevo.
- **Tipos**: `src/api/*_schemas.py` definen las respuestas; `frontend/src/api/openapi.json` y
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
  'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; object-src 'none'; base-uri 'none';
  frame-ancestors 'none'; connect-src 'self'`. El hash del script inline de tema se calcula al
  arrancar a partir de `frontend/dist/index.html`, así que no se rompe si el script cambia.
  `style-src 'unsafe-inline'` hace falta por los estilos que escriben React y ECharts. Se comprobó
  en Chrome sin ventana, con la consola abierta, en Runs y en Run (las siete pestañas de *Inside
  the model*, tema claro y oscuro): sin violaciones.
- **Sin `/docs` ni `/redoc`**: cargaban Swagger UI desde un CDN sin SRI en el origen de la API.
  `/openapi.json` se mantiene (`pnpm gen:api` lo lee).
- **Un spec de arquitectura mal formado no da 500**: `architecture_view` degrada a `svg=null` con
  una nota y la tabla genérica de módulos.
- **Tope de tamaño** (`src/runs/size_limit.py`): un `events_*.jsonl` (sin
  comprimir) o un `train_*.log` por encima de 1 GB (`PARAVIT_WEB_MAX_BYTES` lo cambia, en bytes) no se lee entero:
  el run se muestra como *Too large for the web*, con el motivo.

### Rutas que escriben (Launch)

Primera vez que la API escribe: lanza, sigue y para entrenamientos con `src/jobs/` (el mismo
comando que la CLI, como proceso aparte que sobrevive a la web). Todo el código está en
`src/api/launch_routes.py` (rutas y guardia), `launch.py` (lógica) y `launch_schemas.py`.

| Ruta | Qué hace |
|---|---|
| `GET /api/launch/options` | Configs lanzables, estrategias y si esta máquina puede usarlas, GPU (`nvidia-smi`), modelos, presets, límites, `read_only` |
| `POST /api/launch/check` | Sin efectos: problemas, preflight, estimación del predictor, coste medido del registro (`overhead`) y comando exacto (argv) |
| `POST /api/launch` | Revalida todo y lanza; devuelve el job (idempotente por clave) |
| `GET /api/jobs`, `GET /api/jobs/{id}` | Lista y detalle (estado, cola de la salida, `run_id` cuando existe su manifiesto) |
| `POST /api/jobs/{id}/stop` | SIGTERM y luego SIGKILL, solo a lo que `runner` verifica como suyo |
| `GET /api/launch/prefill?run=<id>` (o `?job=<id>`) | Sin efectos: el formulario de un run o un job reconstruido, con `notes` y `source` (ver «Relanzar con cambios») |
| `GET /api/queue` | La cola: pendientes en orden, estado del trabajador (`running`, `paused`, `stopped`) y los 10 últimos que salieron, con su `job_id` o el motivo |
| `POST /api/queue` | Mismo cuerpo que `/launch` (clave de idempotencia y `confirm_warnings`); revalida y añade al final; arranca el trabajador si no hay uno vivo |
| `DELETE /api/queue/{id}`, `POST /api/queue/{id}/move` | Quitar un pendiente (404 si ya salió); subir o bajar un puesto (`{"direction": "up" \| "down"}`; 409 si ya está en el extremo) |
| `POST /api/queue/pause`, `POST /api/queue/resume` | Pausar o reanudar (reanudar arranca el trabajador si hay pendientes) |
| `GET /api/sweeps` | Los 10 últimos barridos: el estado de cada valor, su run y su mejor valor de validación |
| `POST /api/sweeps/check` | Sin efectos: un formulario, el ajuste que varía y sus valores; problemas y estimación de cada uno y tiempo total |
| `POST /api/sweeps` | Encola el barrido entero o nada (idempotente por clave, `confirm_warnings`) |
| `DELETE /api/sweeps/{id}` | Quita de la cola los valores que no han empezado |

**Cola de trabajos (`src/jobs/job_queue.py`, `queue_worker.py`).** Una entrada de la cola no es un
job: son ficheros `jobs/queue/<seq>_<id>.json` con el `JobSpec` validado, quién y cuándo, y su
orden es el del nombre (mover es intercambiar dos `seq`). Un trabajador (`python -m
src.jobs.queue_worker`, proceso aparte con `start_new_session` y salida en
`jobs/queue/worker.log`) toma la primera entrada **solo cuando ningún job está en marcha** (sondeo
cada 5 s; cuentan también los jobs que no vienen de la cola), la revalida (`JobSpec.validate` y
preflight: con errores la descarta, con el motivo, y sigue; un aviso como «GPU en uso» no la
descarta porque la persona ya lo confirmó), la lanza con `runner.launch` y espera a que termine.
La entrada pasa a `jobs/queue/done/` (se guardan 50) con el `job_id` resultante o el motivo. Un
job de la cola que falla **no detiene** la cola. El módulo se llama `job_queue` y no `queue` porque
`wrap.py` se ejecuta como script con esta carpeta primera en `sys.path` y taparía el `queue` de la
biblioteca estándar.

- *Instancia única:* el trabajador toma `flock(LOCK_EX | LOCK_NB)` sobre `jobs/queue/.lock` y lo
  mantiene mientras vive; si ya hay otro, sale en el acto. El núcleo suelta el cerrojo si el
  proceso muere, así que un trabajador caído nunca bloquea al siguiente. `worker_alive` prueba el
  mismo cerrojo; las lecturas no crean ficheros (tampoco con `--read-only`).
- *Si muere a mitad:* los jobs en marcha no se tocan (tienen su propia sesión). La entrada que
  estaba lanzando ya se había movido a `done/` como `launching` **antes** de lanzar, así que al
  arrancar el siguiente trabajador pasa a `interrupted` y no se reintenta (como mucho una vez, nunca
  dos). El resto sigue pendiente hasta que se encole algo o se reanude (`ensure_worker`).
- *Sin entradas huérfanas:* un trabajador que arranca reintenta el cerrojo 2 s (puede coincidir con
  otro que sale) y, al soltarlo, vuelve a mirar `pending()` y `paused`: si queda algo, retoma el
  cerrojo y sigue. Si aun así no hay trabajador (murió, o el servidor cayó antes de arrancarlo), la
  página muestra «Resume» con entradas pendientes, y `resume` arranca uno.
- *Esperar no es descartar:* el trabajador mira la primera entrada **sin tomarla** y espera (sondeo
  de 5 s) si una GPU elegida tiene memoria ocupada por algo que no es un job (otro usuario, un
  `paravit train` en primer plano), si un `--detach` se coló entre `busy()` y la toma, o si
  `nvidia-smi` devolvió una lista vacía (un parpadeo; tras 60 sondeos seguidos se descarta con
  motivo). Solo se descarta lo que no puede arreglarse esperando (spec inválido, config o dataset
  que ya no están, GPU inexistente). Al encolar, el aviso «GPU en uso» solo sale si la memoria
  ocupada no la explica un job de ParaViT en marcha.
- *Entradas dañadas:* una entrada editada a mano (`spec` que no es un dict, `queued` no numérico) se
  ignora al leer la cola (`GET /api/queue` y `paravit jobs queue` no fallan); una que pasa ese filtro
  pero lanza cualquier excepción se descarta con su motivo y la cola sigue.
- *Sin `/proc`* (macOS) `runner.status` siempre devuelve `unknown`: el trabajador cuenta como
  ocupado todo job `unknown` lanzado hace menos de 6 h, así que no los lanza en tanda; un job
  caído sin `exit.json` bloquea la cola hasta entonces (quitarlo de `jobs/` o esperar).
- *Sin `fcntl`* (Windows) la cola queda desactivada: `fcntl` se importa al usarlo, `paravit web`
  arranca igual, las lecturas funcionan, `check` da `can_queue: false` y las escrituras responden
  503 (`--queue` y `jobs queue` dan un error con el motivo). `train --detach` sigue valiendo.
- *Motivos del histórico:* los fijos del trabajador (entrada interrumpida) salen en el idioma de la
  petición; los que vienen de `JobSpec.validate` o del preflight se muestran tal cual, en inglés.
  Reintentar un `POST /api/queue` con la misma clave cuando la entrada ya salió devuelve esa
  entrada (`position: 0`, `already_queued`); si se quitó a mano, 409.
- *Pausa:* el fichero `jobs/queue/paused`; el trabajador acaba el job en curso y sale sin tomar
  más. `resume` lo borra y, si hay pendientes, arranca otro trabajador.
- *Al encolar:* el chequeo ignora «ningún job en las mismas GPU» (para eso está la cola), pero no
  el resto ni los avisos; `check` devuelve `can_queue` y `queue_needs_confirmation` aparte de
  `can_launch`. Las claves de idempotencia de la cola llevan el prefijo `queue:`, así que no chocan
  con las de `/launch`.

**Barridos (`src/jobs/sweeps.py`, `src/api/sweep_routes.py`).** El mismo entrenamiento de 2 a 12 veces
cambiando un solo ajuste (12 es lo que admite *Comparar*). En *Lanzar*, el paso "Varios a la vez" elige el
ajuste y sus valores, y la columna derecha pasa a decir qué tarda y qué memoria pide cada uno; en *En curso*
se ve el resultado de cada valor y se abren todos en *Comparar*. En la terminal,
`paravit train --queue --sweep training.lr=0.0001,0.0003` y `paravit jobs sweeps`.

- *Son entradas normales de la cola*, juntas y en orden; si un valor no es válido no se encola ninguno.
  `jobs/sweeps/<id>.json` guarda además qué pasó con cada valor (job o motivo), porque el histórico de la
  cola se recorta a 50 entradas.
- *Qué se puede variar:* los campos del formulario y las mismas claves de config que deja cambiar *Lanzar*
  (`OVERRIDE_KEYS`) salvo el tamaño de imagen (la imagen y la red cambian juntas), nunca una ruta. Cada valor se lee de una sola forma (`1e-4` y `0.0001` son el mismo)
  y no puede repetirse.
- *Ajustes que no cambian nada:* si dos valores dan el mismo comando (la precisión con la estrategia
  heterogénea, por ejemplo) se rechaza, en vez de entrenar dos veces lo mismo.
- *Lectura de los resultados:* se resalta el mejor valor solo si han terminado al menos dos con la misma
  métrica y no hay empate, y se recuerda que con un entrenamiento por valor una diferencia pequeña puede ser
  la semilla. Si lo que varía es la semilla no hay mejor: se da la media y la desviación típica muestral.

**Relanzar con cambios (`src/api/prefill.py`).** `GET /api/launch/prefill` devuelve el formulario
de un run (`?run=`) o de un job (`?job=`); nada se lanza. De un job sale su `spec` (lo que se
lanzó); de un run, del job que lo lanzó si su `job.json` sigue ahí y, si no, de su manifiesto
`run_<sello>.json` (`mode` da la estrategia, `command` se lee con `shlex`: `--config`, `--model`,
`--epochs`, `--seed`, `--batch-size`, `--precision`, `--set`, opciones de registro; lo que falta
sale de la `config` del manifiesto). Lo que no cabe en el formulario va a `notes` y no se inventa:
config que ya no existe, opciones (`--xray`, `--resume`, `--set` de claves no permitidas, perfil de
máquina), GPU que esta máquina no tiene, run de otro entorno (rutas y GPU) o sin manifiesto. La web
abre `/launch?from=run:<id>` (o `job:<id>`) desde la cabecera del run y del detalle del job, muestra
«Based on run …», las notas y un diff de lo que se cambia respecto al original («Changed: epochs
10 → 20»; los campos cambiados llevan un filo de acento). Se pide una sola vez: el punto de partida
no se mueve mientras se edita.

**Coste medido del registro (`overhead`).** Si el formulario activa el monitor o `--trace deep`,
`check` devuelve `overhead` con lo que esas opciones costaron en runs anteriores, nunca una
predicción (`src/analysis/inspection_cost.py`, puro; `RunStore.measures()` lee los runs terminados):

- `monitor`: segundos medios de una captura (los `seconds` del evento `inspection`, que se escribe
  tras el `epoch_end`, así que no cuenta en `epoch_time_s`) y su porcentaje de la época mediana del
  mismo run (entrenamiento y validación). El porcentaje es la mediana entre runs, por eso no es
  exactamente segundos entre época. No incluye lo que el monitor registra durante el paso.
- `deep`: cociente de la época mediana de runs con `--trace deep` entre la de runs de la misma
  configuración sin él (dataset, entorno, estrategia, precisión, modelo, tamaño de batch, imágenes de
  entrenamiento, resolución y si llevaban monitor, para no mezclar su coste); mediana de los
  cocientes. Si ninguna pareja coincide en todo eso no hay cifra (`deep` es `null`): la clave no
  se relaja. Es época completa (entrenamiento y validación, `epoch_time_s`), mientras que la
  referencia es solo el tiempo de entrenamiento de la época.
- `scope`: de qué runs sale (`model`, `family` si no hay del mismo modelo, `other`, otros modelos, si tampoco hay de
  su familia), con `models` y hasta cinco `run_ids` como prueba. Sin runs comparables, `monitor` o
  `deep` son `null` y la web lo dice (`model_runs` distingue "hay runs de este modelo pero ninguno
  comparable" de "no hay ninguno").
- `reference_*`: la medida controlada de `docs/inspeccion.md` (Inventario: +9 % el monitor, ×3,0 el
  modo deep; fuente `docs/research/datos/sobrecoste_inspeccion.csv`), que un test comprueba contra su
  CSV.

El texto lo pone la web (claves `launch.cost.*`): la API solo da cifras.

Amenazas y defensas (cada una con su test en `tests/unit/test_api_launch.py`):

| Amenaza | Defensa |
|---|---|
| CSRF desde otra web (un formulario o `fetch` a 127.0.0.1) | Solo `Content-Type: application/json`, cabecera propia obligatoria `X-Paravit-Action` (`check`, `launch`, `stop`, `queue`, `note`, `disk-delete`... según la ruta) y la API no habilita CORS: el navegador exige un preflight que nadie contesta, así que otra web no puede enviarla. Además `Origin`, si viene, debe ser exactamente `http://` + la cabecera `Host` de la petición (así valen un túnel SSH con otro puerto local o el proxy de `pnpm dev`), y `Sec-Fetch-Site`, si viene, `same-origin` |
| DNS rebinding | `TrustedHostMiddleware` (el nombre del `Host` solo puede ser `127.0.0.1` o `localhost`) y el chequeo de `Origin`; el servidor escucha solo en 127.0.0.1 |
| Otro usuario de la misma máquina (puede llegar a 127.0.0.1) | Token de escritura al estilo Jupyter: `paravit web` genera `secrets.token_urlsafe(32)` al arrancar, lo guarda en `~/.cache/paravit/web_token` (0600, el fichero se recrea sin seguir enlaces) e imprime `http://127.0.0.1:<puerto>/?token=...`. Pedir cualquier página con el token correcto (comparación en tiempo constante) pone la cookie `paravit_token` (`HttpOnly`, `SameSite=Strict`, `Path=/`) y redirige a la URL sin el token. `write_guard` exige la cookie en las rutas que escriben (403 con la instrucción si falta); las lecturas siguen abiertas y `check` no la exige. `paravit web --no-token` lo desactiva: entonces cualquier usuario local que alcance el puerto puede lanzar y parar jobs; úsese solo en una máquina de un solo usuario. El token llega ya generado a `create_app(token=...)`: no se lee el fichero en cada petición. Con `--read-only` no hay token (nada escribe) |
| Doble clic o reintento | Clave de idempotencia generada por el cliente (16 a 64 caracteres), guardada con la huella del formulario: la misma clave devuelve el mismo job y no lanza otro; con otro formulario, 409. Un cerrojo cubre validar y lanzar, así que dos peticiones no pasan a la vez el preflight; el botón se desactiva y se ignora el segundo clic |
| Inyección en argv | `JobSpec.validate` (lista blanca por campo, rangos, regex del modelo, claves de `--set` cerradas) y argv como lista, nunca shell; esquemas Pydantic estrictos (tipos exactos, campos de más prohibidos, topes de longitud) y un límite real del cuerpo: un middleware ASGI (`BodyLimitMiddleware`) rechaza con 413 los POST de `/api` de más de 64 KB, por `Content-Length` y, si no lo hay (chunked), contando los bytes al leer; además topes de longitud en cada texto, clave y valor del formulario y rangos en `n_train` y `estimate_n_gpus` |
| Config fuera de `configs/` | Debe ser una de las configs de entrenamiento que ofrece `options`, y `JobSpec.config_path` exige un `.yaml` dentro de `configs/` sin `..` |
| Id de job con `../` | Regex estricta `^[0-9]{8}_[0-9]{6}_[0-9a-f]{4}$` en la ruta (422) y `runner.job_dir` la repite |
| Parar procesos ajenos | Solo `runner.stop`: PID con el mismo arranque y hora de inicio, nunca el propio grupo ni init; solo jobs en marcha (409 si no) |
| Fiarse del chequeo previo | `POST /api/launch` vuelve a validar y a pasar el preflight; los avisos exigen `confirm_warnings: true` y los errores bloquean siempre |
| La web no debe lanzar ni parar | `paravit web --read-only`: las rutas que lanzan y paran dan 403 con un mensaje claro y la UI lo indica; `check` (sin efectos) sigue disponible |

Toda ruta que no es GET lleva `Depends(write_guard(...))`, y una prueba recorre los routers y falla
si aparece una sin guardia. Decisiones: `GPUs libres` es un aviso (se puede lanzar tras confirmarlo)
y el choque con otro job, un error; la estimación de modelos que no están en la tabla ni en ningún
run, o de resoluciones fuera de `predictor.IMG_SIZES`, se remite a la página Predictor (la API no perfila ni modelos ni resoluciones arbitrarios); los textos técnicos de
`JobSpec` (rutas, nombres de campo) se muestran tal cual en inglés. Las claves de idempotencia viven
en memoria (se pierden al reiniciar la web).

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
| `GET /api/runs/{run_id}/cases/{k}/evolution?max_epochs=` | `CamEvolution`: las épocas que guardaron mapa de Grad-CAM del caso `k` del panel (como mucho `max_epochs`, 8 por omisión, repartidas por igual con `thin_epochs`, siempre la primera y la última), cada una con la clase que explica el mapa (`cam_class`, `null` si no se guardó) y la predicha, y `total` de épocas con mapa. Las imágenes son `/cases/{k}/image?layer=cam&epoch=`. Mismo alcance que `/cases` (una etiqueta); 404 si no hay panel o el caso no existe |
| `GET /api/runs/{run_id}/embeddings?epoch=&method=pca\|umap` | `EmbeddingView`: la proyección 2D (`project_2d`) de los embeddings del monitor en la época (por omisión la mejor con embeddings, si no la última); por muestra `pos`, `x`, `y`, `true`/`pred` (texto) y `true_group`/`pred_group` (clave de color: la clase, `multiple` o `none`; la predicha es la top-1) y `correct`. `method` es el efectivo: `umap` sin `umap-learn` instalado cae a `pca` y `note` lo dice. `epochs` lista las épocas con embeddings; cada época se proyecta sobre sus propios ejes. Sin embeddings, 200 con `available: false` y `reason` (`monitor.embeddings: true` con `--monitor`); época sin ellos o `method` inválido, 400/422 |
| `GET /api/runs/{run_id}/dynamics` | `DynamicsView`: cartografía de datos (Swayamdipta et al., 2020) con `cartography()` sobre todas las épocas inspeccionadas: por muestra confianza media, variabilidad, fracción de épocas acertadas y `region` (`easy`/`ambiguous`/`hard`), `counts` por región, umbrales (`variability_cut`, `confidence_cut`) y `flips` (de acertar a fallar y al revés entre épocas inspeccionadas consecutivas, con el umbral de la última época). Con menos de dos épocas, 200 con `available: false` y la razón. Funciona con cualquier tarea; las miniaturas de la lista de muestras salen de `errors/samples/{pos}/image` (`has_thumbs`) |

Solo tareas de una etiqueta (multiclase, ordinal o no); con multietiqueta o binaria, `available:
false` y una razón. Sin `epoch`, la época es la mejor del veredicto si tiene datos, si no la última;
una época sin `.npz` da 400 (`k` fuera de rango, 404; `layer` no válido, 400). Los `.npz` respetan el
tope de `size_limit` y las imágenes se cachean (LRU de 64).

**Imágenes originales (PANDA).** `src/explore/case_images.py` (puro, sin torch) reconstruye la partición
de validación como `PandaDataset`: `train.csv` unido a `splits.csv` por `image_id`, solo `split ==
"val"`, los centros de `data.providers.val` si los hay y **ordenado por `image_id`** (no por el
orden de `train.csv`). La posición `indices[panel[k]]` da la biopsia; el mosaico está en
`data.mosaics` (por omisión `mosaics_l1_16x256`) bajo la raíz `data_roots.panda` de los perfiles de
máquina. Un test comprueba que el orden coincide con el del Dataset. Con otros datasets (o sin los
datos), `image_source: "thumbnail"` y `sample_id`, `detail` y `provider` a `null`.

### Endpoints de la página Compare

Las comparaciones guardadas (`/api/comparisons`) se describen en "Comparaciones guardadas".

| Ruta | Respuesta |
|---|---|
| `GET /api/compare?runs=a,b,c&aggregate=` | `CompareView`: veredicto (`headline.text` y `template` con `{s0}`, `{s1}`... para que la página nombre las series), tabla de valores finales (columnas con `result`, `identical`, `empty` y `best`), métricas en la mejor época, conjuntos de curvas (media y desviación si la serie agrega semillas), energía por run, F1 por clase y `diff` (qué cambió: ajustes de configuración y de entorno que difieren entre los runs, con los iguales aparte (`*_same`: al menos dos runs lo registraron y coinciden), lo que registró un solo run (`*_single`) y las rutas (`paths`, que dependen del equipo). Sin valor hay dos casos: `unset` es verdadero si la configuración del run es completa, un manifiesto `training` o `events`, y no tiene la clave, así que usó el valor por defecto del código y cuenta como diferencia (`data.name` ausente se rellena con el dataset por defecto, `src.machine.DEFAULT_DATASET`, el mismo que `dataset_name_from_config`); si no, el run no registró el dato (p. ej. un manifiesto `log`, reconstruido) y nunca es una diferencia. Lógica en `src/analysis/config_diff.py`) |
| `GET /api/compare/speedup?runs=...&baseline=` | `SpeedupView`: cada run frente a la línea base (por omisión un run `single` fp32), notas, predicción del benchmark frente a lo medido y escalado frente al ideal |
| `GET /api/compare/duel?runs=...&first=&second=` | `DuelView`: dos runs ante las mismas imágenes del monitor; sin `first` ni `second`, los dos primeros que las comparten. `available: false` con `reason` si no hay dos; 422 si se pide uno que no está entre ellos ([diseno_frente.md](diseno_frente.md)) |

`runs` son de 1 a 12 ids separados por comas, de un solo dataset (422 si no; 404 si un id no está
en el registro). Cada id se valida con la expresión regular de los ids y se busca en el registro
sin formar nunca una ruta. `aggregate` vacío promedia las semillas cuando las hay. La lógica es la
de la comparación, en módulos puros: `compare_headline` (frase y *bootstrap*
emparejado, con `test_preds`), `compare_summary` (tabla), `compare_speedup`, `compare_perclass`,
`compare_tables` y `seed_agg`. La métrica es la del run más reciente del dataset, o F1 si algún run
no registró esa. La selección entera (`dataset`, `runs`, `ref`, `agg`,
`base`) vive en la URL de la página.

### Endpoints de las pestañas Training y Log

Módulo `src/api/training.py` (reutiliza `inspector_data` y `log_anomalies`, sin torch).

| Ruta | Respuesta |
|---|---|
| `GET /api/runs/{run_id}/replay` | `ReplayView`: épocas terminadas, segundos acumulados al acabar cada una y `samples` (por época, la clase predicha y la probabilidad de la clase real de cada muestra del monitor; `panel` sitúa en ellas los casos de `/cases`). Sin monitor, con varias etiquetas o con más de 12 clases, `samples.available` es falso y `reason` dice por qué |
| `GET /api/runs/{run_id}/training` | `TrainingView`: `curves` (épocas y, si la tabla de épocas tiene una columna `lr`, el LR de cada una; las pérdidas, las métricas de validación y el test salen de `RunDetail`), `pace` (segundos, muestras/s y espera del DataLoader por época; por lote si hay eventos `batch`; cifras y el diagnóstico de `diagnose_data_wait`) y `system` (una serie por GPU y del anfitrión de los eventos `system`, resumen por GPU y energía). Cada parte trae `available` y `needs`, la frase de la opción que la produce (la misma que `View.needs` de Streamlit) |
| `GET /api/runs/{run_id}/log?lines=` | `RunLog`: las últimas `lines` líneas (5000 por omisión, 1-20000), `total_lines`, `first_line`, `truncated`, el tamaño, y hasta 5 líneas con anomalías de todo el log (`EXPLODE`, `VANISH`, `DEAD`, `OOM`...) con su recuento. Un pase en streaming con una cola acotada; por encima de `PARAVIT_WEB_MAX_BYTES` no se lee y `note` lo dice |

Las series del sistema se adelgazan a 600 puntos por serie (`thinned`) y las de lote a 1500; el
resumen y la energía usan todas las muestras. La energía es la integral trapezoidal de la potencia
muestreada, no una medida. `RunDetail.live` (`epoch`, `epochs`, `batch`, `n_batches`) solo existe
mientras el run está `running`. La ruta del log sale del `RunInfo` ya descubierto, nunca de la URL.

### Informe de un run

La pestaña *Log* tiene un apartado *Report* que pide `paravit report` desde la web
(`src/api/report_routes.py`). Construirlo tarda y usa mucha memoria, así que nunca se hace dentro del
servidor: `src/jobs/reports.py` lo lanza como proceso aparte con la maquinaria de `runner`, en
`jobs/reports/<id>/`, de uno en uno (pedir otro mientras tanto da 409) y sin contar como trabajo que
ocupa la GPU. La salida es `jobs/reports/<id>/report.html`, nunca `logs/`; de cada run se conserva el
último. Sin datos de `--monitor` el informe sale sin las secciones de evaluación y de dinámica, y la
página lo dice; un run sin fichero de eventos no admite informe. Mientras se genera otro, y si falla, el
último que salió bien se puede seguir abriendo. Si el run ha avanzado desde entonces, la página avisa
(`outdated`: el tamaño de los eventos ya no es el mismo).

| Ruta | Qué hace |
|---|---|
| `GET /api/runs/{run_id}/report` | `RunReport`: `state` (`none`, `running`, `ready`, `failed`), `reason` (por qué no se puede), `inspected` (`yes`, `pending`, `no`), `file` (el que se puede abrir: fecha, tamaño y `outdated`) y motivo del fallo |
| `POST /api/runs/{run_id}/report` | Lo genera. Misma guardia que Launch (`X-Paravit-Action: report`, solo lectura, token) y cuerpo `{}`: ninguna ruta llega del cliente |
| `GET /api/runs/{run_id}/report/html` | El fichero, para abrirlo o, con `?download=1`, descargarlo |

El informe lleva plotly en línea, que la CSP de la web prohíbe. En vez de relajarla, esa respuesta lleva
la suya: `sandbox allow-scripts allow-downloads` sin `allow-same-origin`, `default-src 'none'` y `connect-src 'none'`.
La pestaña que lo abre tiene un origen opaco y no puede pedir nada: sus scripts dibujan las figuras pero
no alcanzan la API. Se prefirió a ofrecer solo la descarga porque mirar un informe no exige guardar un
fichero de varios MB, y la descarga (`Content-Disposition: attachment`) sigue ahí. Comprobado en Chrome:
las figuras se dibujan sin violaciones y un `fetch` a `/api/runs` desde el informe queda bloqueado.

### Flujo en directo (consola)

Módulo `src/api/live_stream.py` (sin torch). Una sola ruta, de solo lectura:

| Ruta | Respuesta |
|---|---|
| `GET /api/runs/{run_id}/stream` | `text/event-stream` (Server-Sent Events). Sigue por posición en bytes el `events_*.jsonl` y el `train_*.log` del run y envía lo añadido desde la última lectura. Mensajes: `update` (`{"events": [...], "log": [{"n", "text", "anomaly"}]}`, con `"reset": true` si el fichero de eventos se sustituyó), `end` (`{"status"}`: `completed`, `early_stopped`, `failed`, `interrupted`, `stalled` o `unknown`) y un comentario `: ping` cada 15 s sin novedades |

- **Reanudable.** Cada `update` lleva `id: <bytes de eventos>.<bytes del log>.<línea siguiente>`; el
  navegador lo devuelve en `Last-Event-ID` al reconectar (o se pasa `?cursor=`) y el flujo sigue
  ahí, sin repetir ni perder nada. Si el `run_end` ya se envió antes del cursor, responde `end` al
  momento.
- **Primera conexión:** todo el fichero de eventos y los últimos 64 KB del log (desde una línea
  entera, con su número real). Más de 1 MB por fichero se envía en varios `update` seguidos, sin
  esperar entre ellos.
- **Solo líneas completas:** una línea a medio escribir espera a la siguiente lectura; de una línea
  de más de 1 MB se descarta el primer MB para que no detenga el flujo (el resto llega como una
  línea más); un fichero más corto que el cursor se ha sustituido y se vuelve a leer desde el
  principio (si es el de eventos, el `update` lleva `reset` y el cliente empieza sus eventos de
  nuevo).
- **Eventos aligerados:** los del bucle (`epoch_start`, `batch`, `epoch_end`, `early_stop`,
  `heartbeat`, `system`, `alert`, `run_end`) van enteros; `run_start` sin la configuración (con los
  dispositivos de `env.devices`) y los de inspección (`layers`, `histograms`, `xray`...) solo con
  tipo, momento y época: sus páginas los leen enteros.
- **Final:** tras el `run_end`, o si nada se ha escrito en `DEFAULT_STALLED_AFTER_S` (180 s; un run
  vivo escribe al menos el `heartbeat` cada 30 s), el servidor envía `end` y el cliente cierra. Sin
  `run_end`, el estado es el que da la página Run si es final (los runs que solo tienen log: 103 de
  los 271 del repositorio el 19/12/2026); si no, `stalled` para un run con eventos que se cortó y
  `unknown` para uno solo con log. La lectura y el parseo van en un hilo aparte
  (`run_in_threadpool`): un fichero de eventos grande no frena al resto de la API. A
  los 30 min el servidor cierra la conexión y el navegador reconecta con su id (ninguna conexión
  queda abierta indefinidamente). Lee los ficheros una vez por segundo y deja de leer en cuanto
  el cliente se va.

### Lo que está en curso (página *Active*)

Módulo `src/api/live_board.py` (sin torch), ruta en `src/api/launch_routes.py`. No lanza ni para
nada (también responde con `--read-only`); como `GET /api/jobs`, puede anotar en `jobs/<id>/job.json`
el run de un trabajo recién lanzado:

| Ruta | Respuesta |
|---|---|
| `GET /api/live` | `LiveBoard`: `active` (runs `running` o `waiting` con un evento de los últimos 180 s, y `stalled` cuyo último evento tiene menos de un día), `ended` (runs con `run_end` en las últimas `RECENT_HOURS` = 12 h, como mucho 10), `jobs` (trabajos de la web sin run: arrancando o terminados antes de su primer evento) y `now` |

- Cada run lleva su fila de Runs y lo que necesita la vista de conjunto: época y batch en curso,
  fin previsto, mejor valor y época, img/s del último evento `batch` (si no, de la última época;
  por proceso en `ddp`, `fsdp` y `heterogeneous`), la última muestra `system` de cada GPU, el
  número de alertas por nivel con la última, y el trabajo de la web que lo lanzó.
- **Entrenando pide un evento reciente**, no solo un fichero reciente: el estado de la web mira la
  fecha del fichero, y una copia de logs que no la conserva (`cp`, `scp` sin `-p`) haría pasar por
  vivo a un run muerto (y luego avisaría de que se quedó en silencio). Un run demasiado grande para
  leerlo se coloca por la fecha y la cola de su fichero (`run_state`). Los runs sin eventos
  (`--trace off`) salen mientras escriben su log, pero no pasan a terminados ni dan avisos: sin
  `run_end` no se sabe cuándo acabaron.
- **Coste:** antes de leer nada descarta, con un `stat`, los runs cuyos eventos y log no se han
  tocado en el último día (unos 0,15 s con los 271 runs del repositorio al releer el registro). Los
  que quedan salen de `RunStore` como en la página Runs: mientras un run escribe, cada consulta
  vuelve a plegar su fichero de eventos entero (unos 0,1 s por cada 10 MB; el mayor del repositorio
  tiene 9,3 MB). Si llegan runs con ficheros mucho mayores, el siguiente paso es un lector
  incremental por fichero en `RunStore`.
- **Una consulta, no un flujo por run:** la página y la cabecera piden la misma consulta
  (`["live"]`) cada 5 s mientras algo entrena y cada 15 s si no, también con la pestaña en segundo
  plano (`refetchIntervalInBackground`). El navegador limita las conexiones por origen, así que
  abrir un SSE por run no escalaría.
- **Avisos del navegador** (`useLiveNotices`, montado en `Layout`): comparando una respuesta con la
  anterior, avisa cuando un run termina (con su estado y mejor valor), falla, se detiene a mano, se
  queda en silencio o lanza una alerta crítica nueva, y cuando un trabajo de la web falla (o se
  detiene: código de salida negativo) antes de entrenar. Los
  activa el lector con un botón (el navegador pide permiso; la elección se guarda en
  `localStorage`), solo funcionan con una pestaña de la web abierta y no repiten lo que ya había
  pasado al abrirla. Clicar un aviso abre el run o el trabajo.
- La cabecera muestra junto a *Active* cuántos runs entrenan (más los trabajos arrancando), y el
  bloque *Running now* de Runs enlaza a la página.

### Seguir un clúster remoto (`paravit sync`)

Los entrenamientos de VERODE (Slurm) escriben sus logs en el clúster. `paravit sync` los copia a
`logs/<env del perfil>/` (para `verode`, `logs/verode/`) con su fecha original; como están en
`logs/`, la página *Active* ya los muestra en directo, con su consola. Módulos `src/remote/sync.py` y
`src/remote/state.py` (sin torch).

**Seguridad.** La web no guarda ni pide contraseñas ni abre conexiones SSH: no llama a nada de esto.
`paravit sync` solo reutiliza una conexión que abre el autor (`BatchMode=yes`: nunca pregunta una
contraseña; `ControlMaster=no`: nunca abre una maestra; `ConnectTimeout` corto) y, si no está abierta,
falla limpiamente y lo deja en el estado. El usuario y el host nunca están en el repositorio: vienen de
`--host` / `PARAVIT_SYNC_HOST` y las opciones de SSH de `--ssh-option` (repetible) /
`PARAVIT_SYNC_SSH_OPTS`. Del perfil de máquina (`configs/machines/verode.yaml`, sección `remote:`) sale
solo lo no personal: `logs_dirs` (rutas relativas al home remoto, sin `..`) y `queue_cmd` (opcional).

```bash
# 1) En otra terminal, la conexión maestra (pide la contraseña una vez; déjenla abierta)
ssh -M -N -o ControlPath=$HOME/.ssh/cm-verode usuario@host-verode
# 2) Comprobarla (sin contraseña)
ssh -O check -o ControlPath=$HOME/.ssh/cm-verode usuario@host-verode
# 3) Sincronizar cada 30 s (sin --every, una sola pasada)
paravit sync --machine verode --host usuario@host-verode \
    --ssh-option "-o ControlPath=$HOME/.ssh/cm-verode" --every 30
```

Alternativa: un alias en `~/.ssh/config` (`Host verode` con `ControlPath`, y `ControlMaster auto` si
quieren que la primera sesión la abra) y `paravit sync --machine verode --host verode`.

**Qué copia.** En remoto, `find <dir> -type f -mmin -N` de `train_*.log`, `events_*.jsonl`
(o su `.gz`; no se vuelve a traer el que ya está comprimido aquí),
`run_*.json` y `*.csv` (N = `--since-hours`, 24 por defecto; sin checkpoints), y `rsync -a --no-links
--update --files-from=- --protect-args`: conserva la fecha, copia solo lo que cambió, no pisa un
fichero local más nuevo, no sigue enlaces simbólicos y no usa nunca `--delete` (lo que se borre en el
clúster se queda aquí). El `find` por ssh lleva las rutas con `shlex.quote` (y la tilde sin comillas,
para que el remoto la expanda); a rsync se le pasa la ruta sin comillas y sin el `~/` inicial (con
`--protect-args` rsync no deja que el remoto la interprete, y su directorio de trabajo ya es el home).
Un código 24 de rsync (ficheros que desaparecen entre el listado y la copia) cuenta como éxito.

**Estado para la web**, `jobs/remote/<perfil>.json` (`jobs/` está ignorado; escritura atómica;
`runner.list_jobs` ignora la carpeta porque no tiene forma de id de trabajo):

```json
{"name": "verode", "env": "verode", "last_try": 1766250000.0, "last_ok": 1766250000.0, "ok": true,
 "error": null, "error_code": null, "files_copied": 3, "bytes": 20480, "runs": ["20122026_100000"],
 "clock_offset_s": -42, "queue_at": 1766250001.0,
 "queue": [{"id": "4711", "name": "vit_base", "state": "RUNNING", "elapsed": "0:12:03", "where": "nodo01"}]}
```

`error` es un texto corto sin host ni usuario (`error_code`: `no_connection`, `timeout`,
`remote_failed`, `rsync_failed`, `no_rsync`); un fallo conserva el último `last_ok` y la última cola.
`queue` es `null` si el perfil no tiene `queue_cmd` o no se pudo leer (no hace fallar la sincronización).

**En la web.** `GET /api/live` añade `remotes` (solo lee esos ficheros, no toca la red). La página
*Active* muestra la sección *Remote clusters / Clústeres remotos* si hay alguno: hace cuánto fue la
última sincronización buena, el aviso con el comando para relanzarla si el último intento falló o
pasaron más de 5 minutos, y la cola de Slurm. Los runs sincronizados salen en *Training* con su `env`
(`verode`).

**Desfase de reloj.** Los eventos y las fechas de fichero de un run remoto llevan la hora del clúster
(`rsync -a` conserva el mtime), y "entrenando" exige un evento de menos de 180 s. Cada pasada mide
`date +%s` remoto frente al local (`clock_offset_s`). Para los runs de ese `env`, `/api/live` decide el
estado con la hora del clúster (hora local + desfase): sin `run_end`, un último evento de menos de
180 s es `running` (o `waiting`) y uno más viejo, `stalled`, sea cual sea el estado que calculó
`RunStore` con el reloj local. Los tiempos que devuelve (inicio, último evento, fin, muestra de GPU) se
pasan a la hora de este equipo, así que *Elapsed* y *Last event* de la página son correctos. Los runs
locales no cambian.

### Endpoints de la pestaña Errors

Módulos `src/api/error_*.py` y `errors.py`: rutas (`error_routes`), carga (`error_data`), vistas (`errors`,
`error_scores`, `error_samples`, `error_csv`) y respuestas (`error_schemas`). Sin cuentas propias (reutilizan `src/analysis/`
e `inspector_*`, sin torch). Todas las rutas cuelgan de `/api/runs/{run_id}/errors` y
aceptan `source=val|test` y `epoch` (solo para `val`; el id nunca construye rutas: la época se busca
entre los ficheros existentes y el fichero de test sale del registro, dentro de `logs/`). Una vista sin
datos responde 200 con `available: false` y la frase en `reason`; un parámetro inválido, 400.

| Ruta | Respuesta |
|---|---|
| `` (raíz) | Resumen: fuentes, épocas inspeccionadas, mejor época, `n` del subconjunto, del conjunto completo y del test, umbral grabado y las ocho vistas con su `needs` |
| `/confusion?data=full\|subset&threshold=` | Matriz (multiclase y ordinal), 2x2 (binario) o coactivación con los pares de mayor *lift* (multilabel); recuentos TP/FP/FN/TN por clase |
| `/per-class` | Precisión, recall y F1 por clase y su tendencia por época |
| `/curves?n_boot=&per_class_ci=` | ROC y PR por clase y agregadas, barrido del umbral, intervalos bootstrap y evolución |
| `/calibration?bins=` | ECE, MCE, Brier, pendiente, intercepto, ECE adaptativo, por clase y evolución |
| `/operating-point?cls=&criterion=` | Punto de operación de una clase (umbral fijo, grabado, sensibilidad objetivo o Youden), prevalencia propia y cortes ordinales |
| `/subgroups?variable=&bins=&min_size=` | Métricas por grupo (`groups.npz`), huecos entre grupos e intervalos |
| `/samples`, `/samples/{pos}` | Página filtrable (clase real y predicha, TP/FP/FN, acierto, cambio entre épocas, orden) y detalle con la trayectoria de probabilidades |
| `/samples/{pos}/image?layer=tissue\|cam&size=` | JPEG de la miniatura o del Grad-CAM de la muestra `pos` (se valida contra el tamaño del monitor; 32-512 px) |

El umbral es común a las vistas (`?thr=`), por omisión el grabado redondeado a dos decimales y
acotado a 0,05-0,95; multiclase no tiene umbral (argmax). Cada respuesta dice la época, la fuente y
los datos (`data`) con que se calculó. Ojo: *Per class* de Streamlit lee el CSV `perclass_metrics`,
escrito con umbral 0,5; aquí se usa el grabado, y con `thr=0.50` coincide con el CSV.

### Probar una imagen

La página *Errors* del run acaba en el apartado *Try an image*: se sube una imagen y el checkpoint del run
la clasifica. Va en *Errors* y no en *Inside the model* porque mira la respuesta del modelo sobre una
imagen concreta, como la vista de muestras, mientras que *Inside* enseña lo que la red hace por dentro
con lo grabado durante el entrenamiento. No depende de los datos de validación: basta el checkpoint.

| Ruta | Qué hace |
|---|---|
| `GET /api/runs/{run_id}/classify` | `ClassifyInfo`: `reason` (vacío si se puede), `weights` (`best.pt`, `last.pt` o, con `checkpoint.keep: all`, el `checkpoint_epoch_NNN.pt` más reciente), `expects` (qué imagen espera el modelo), `medical`, `max_bytes` y `samples` (por qué no se pueden explicar las muestras del monitor; vacío si se puede) |
| `POST /api/runs/{run_id}/classify` | El cuerpo es la imagen (`Content-Type: image/png`, `image/jpeg`, `image/tiff` o `image/bmp`). Devuelve `Classification`: clase o clases predichas, probabilidad de cada una, grado esperado y umbral si proceden |
| `POST /api/runs/{run_id}/errors/samples/{pos}/explain` | La muestra `pos` del monitor, clasificada y explicada (`Classification` con `explanation`). Sin cuerpo útil (`{}`) y con la misma guardia, `X-Paravit-Action: classify` |
| `GET /api/runs/{run_id}/inspection` | `RunInspection`: qué le falta al run (`missing`: `everything`, `blocks`, `start` —solo cómo era antes de entrenar— o `nothing`), si se puede sacar de sus pesos (`possible`), cómo va el último intento (`state`, `share`, `error`) y qué se añadió después (`added`) |
| `POST /api/runs/{run_id}/inspection` | Lo calcula en un proceso aparte ([qué comprueba](inspeccion.md#completar-un-run-ya-terminado-paravit-inspect)). Misma guardia (`X-Paravit-Action: inspect`) y cuerpo `{}`; 409 si la GPU está ocupada, si ya lo tiene o si no hay pesos |

- Junto al selector se dice qué imagen espera el modelo, sacada de la ficha del dataset y de `data.*` del
  run (número y tamaño de las teselas del mosaico en PANDA, lado de la imagen en MedMNIST): con otra entrada
  la respuesta cambia sin ningún aviso. También se dice que el modelo responde siempre con sus clases, aunque
  la imagen no sea de su dominio. En las tareas binarias el negativo es una respuesta más («no <clase>»).
- `paravit predict` aplica la orientación EXIF de la foto, como el navegador en la vista previa; los
  lectores de los datasets no cambian. El proceso se lanza con prioridad baja (`nice`).
- La web no importa torch: `src/api/classify.py` lanza `scripts/predict.py` como proceso aparte (argv, sin
  shell), siempre con `--device cpu` y sin GPU visible, de uno en uno (409) y con un máximo de 180 s (504).
- La config es la que guardó el manifiesto del run y el checkpoint, el de su carpeta
  (`<checkpoint.dir>/<dataset>/<modo>/<modelo>/<sello>/`), siempre dentro de `checkpoints/` (se comprueba la
  ruta sin resolver enlaces, así que una carpeta de `checkpoints/` puede estar en otro disco). Ninguna ruta
  llega del cliente. El apartado sale desactivado, con el motivo, si no hay manifiesto, si el dataset no
  admite imágenes sueltas (BigEarthNet), si no hay checkpoint bajo `checkpoints/` o en solo lectura. Los
  `checkpoint_epoch_*.pt` sueltos de los runs antiguos, sin carpeta propia, no se usan: no se sabe de qué
  run son.
- La subida pasa por la misma guardia que el resto de rutas que escriben (cabecera
  `X-Paravit-Action: classify`, origen, token y solo lectura), cambiando solo el tipo de contenido. El tope de
  20 MB es de esta ruta; las demás siguen en 64 KB. Se comprueba con PIL que es un formato admitido y que no
  pasa de 50 millones de píxeles; después se decodifica entera, y una imagen cortada da 422. Los JPEG
  con varias imágenes de los móviles (MPO) valen como JPEG. La imagen y la config van a una carpeta temporal
  0700 que se borra siempre.
- **Ver en qué se apoya la respuesta** (`POST …/classify?explain=true`, que añade `explanation` a la
  `Classification`): el mismo proceso con `--explain` tapa la imagen por partes, y la vista previa se colorea
  con lo que cambia la clase elegida. Es un botón aparte porque en la CPU tarda de unos segundos a minuto y medio; si
  el mapa no cabe en 90 s, `reason` lo dice y la clasificación se ve igual. El texto dice si el mapa pasa su
  comprobación ([`explicar.md`](explicar.md)).
- **Dónde cae en la nube** (`?place=true`, que añade `place`): *Cómo aprende* → *Una imagen propia* usa la misma ruta. El
  proceso guarda con `--vectors` el vector de la imagen, y la API la compara con las que sigue el monitor
  ([`diseno_nube.md`](diseno_nube.md#5-una-imagen-propia)).
- **Las muestras del monitor** (*Samples*) se explican con el mismo proceso, candado y tiempos. `predict.py` vuelve a leer la
  imagen de la validación y comprueba con la etiqueta y la miniatura de `monitor_set.npz` que es la misma. El manifiesto
  no guarda las carpetas de los datos (`<data_root:panda>`): las pone el perfil de la máquina
  (`for_this_machine`, `src/run_manifest.py`), y una partición propia (`data.splits`) se busca por su nombre en la
  carpeta del dataset: si no está ahí, el botón no sale y se dice qué fichero hay que poner. El mapa va sobre la miniatura, como una capa más junto a Grad-CAM, y la página recuerda el de
  cada muestra mientras está abierta.
- La vista previa es una URL de objeto local (`img-src` admite `blob:` por ello). Con muchas clases se ven
  las 10 más probables. La página dice que es una predicción sobre una imagen suelta, no una evaluación, y
  en los datasets médicos, que no sirve para diagnosticar (en los de Hugging Face, de los que no se sabe, «si son médicas»).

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

### Endpoints de la página Predictor

| Ruta | Respuesta |
|---|---|
| `GET /api/predictor/options` | `PredictorOptions`: modelos de la tabla y los ya perfilados, GPU de `GPU_TABLE` (con su ajuste de throughput), estrategias, precisiones, discos, resoluciones, presets de dataset, valores por omisión y límites |
| `GET /api/predictor/estimate?model=&gpu=&strategy=&n_gpus=&precision=&batch=&img_size=&train=&val=&epochs=...` | `PredictionView`: frase, tiempo por época (entrenamiento + validación) y total, memoria por GPU y si cabe, energía, cuello de botella, tablas de fórmulas (tiempo, memoria, energía), supuestos y el error del predictor en esa GPU (`trust`) |
| `GET /api/predictor/quality?...` | `QualityView`: F1 esperado (prior empírico), curva y error del predictor por GPU |
| `GET /api/predictor/recommend?model=&gpu=&n_gpus=&train=...&hours=` | `RecommendView`: batch, estrategia y precisión para una red, unas GPU y un tiempo, con las épocas que caben (y las que cabrían si cada época tardase más, según el error mediano en esa GPU) y los batches comparados. La regla está en `src/recommend.py` |
| `GET /api/predictor/scaling?...` | `PredictorScalingView`: 1, 2, 4 y 8 GPUs (aceleración, eficiencia, cuello de botella, memoria y energía) y coste en la nube |
| `GET /api/predictor/benchmarks` y `/benchmarks/{id}?epochs=` | Informes de `paravit benchmark` de `logs/` y su lectura (rendimiento por lote, memoria, precisión, DDP, coste) |
| `GET /api/predictor/runs` | `RunPredictions`: cada run de `logs/` predicho con la configuración que registró (manifiesto primero, luego el log), con su error |
| `GET /api/runs/{id}/prediction` | `PredictionSetup`: el formulario de un run (o por qué no se puede), para el enlace "Predict this configuration" |
| `GET /api/runs/{id}/estimate` | `RunLiveEstimate`: la respuesta del predictor para la configuración que registró el run, sin sus medidas (tiempo por época, imágenes por segundo de un proceso sin el límite de disco, con la sincronización y la burbuja, y la capacidad de cómputo de una GPU, pico de memoria en GB decimales como `max_memory_allocated`, energía y cuello de botella), o por qué no la hay. Es lo que compara la consola con lo que mide el run; un run que aún entrena también la tiene |

Todos los parámetros se validan con listas blancas o rangos (422 si no). El nombre de una GPU tal
como lo registra un run (`Tesla V100-PCIE-32GB`) se resuelve a su entrada de la tabla. La API sigue
sin importar torch: un modelo que no está en la tabla o una resolución distinta se perfilan en un
proceso hijo (`python -m src.api.profile_worker`, uno a la vez, con tiempo límite) y el perfil se
guarda en memoria y en `~/.cache/paravit/web_profiles.json`. Los errores de los 186 runs se calculan
en un hilo de fondo (`RunEngine`, unos 2 min en frío) y las respuestas llevan `done`/`total`/`running`
para que la página los muestre mientras avanzan. Las tablas de fórmulas salen de
`src/views/predictor_tables.py`.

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
pnpm build && pnpm test:e2e                  # en Chrome, sobre una copia temporal de logs/
pnpm typecheck && pnpm lint
pnpm build                                   # frontend/dist, lo que sirve `paravit web`
pnpm gen:api                                 # tras tocar los esquemas o las rutas
```

El CI (`.github/workflows/ci.yml`, job `frontend`) ejecuta instalación congelada, typecheck, lint,
tests y build. El job `browser` abre la web construida en Chrome (`frontend/e2e/`): todas las páginas en
escritorio y móvil, sin errores de consola ni desplazamiento lateral, y los recorridos que escriben.
`e2e/server.py` la sirve sobre una copia temporal de los `logs/` que están en git, nunca sobre los reales.

## 5b. Sistema visual

Dirección del 23/12/2026, elegida por el autor a partir de dos referencias: **Steep** para el tema claro
y **Linear** para el oscuro. Sustituye a Mesa (22/12) y a Lámina (15/12), que le seguían pareciendo
hechas con IA. Es una sola estructura con dos aspectos: las páginas, pestañas y apartados son los
mismos. Los valores viven en `frontend/src/index.css` y los bloques de interfaz en
`frontend/src/components/ui/primitives.tsx`.

- **Reglas que han salido de los comentarios del autor:** sin iconos ni puntos de estado, ni emojis; el
  estado se escribe con palabras y solo cuando no es el normal. Textos cuidados, no coloquiales. Lo que
  se lanza está en *Lanzar*. En modo solo lectura no desaparece nada: se ve desactivado y dice por qué.
- **Armazón** (`components/Layout.tsx`): barra lateral con las páginas, la búsqueda y las preferencias;
  por debajo de 1024 px pasa a barra superior. El contenido va centrado, con el mismo ancho máximo
  en todas las páginas (`.page-w`).
- **Tarjeta o página:** una tarjeta rellena (`.panel`, `.plate`) es para gráficas, formularios y cosas
  que se eligen (un dataset, una red, un run que se compara). Las tablas y el texto van sobre la
  página, separados por reglas. Una tarjeta dentro de otra pierde el marco.
- **Claro:** página blanca, tarjetas gris claro de 24 px de radio sin borde, botones redondos y azul para la
  métrica de validación. **Oscuro:** casi negro, tarjetas de 12 px con un filete, botones de 6 px,
  violeta para los datos y azul solo en la acción principal. Tema e idioma se eligen con `SlideSwitch`.
- **Letra:** títulos con remates (`.display`: Georgia o la equivalente del sistema) en los dos temas; el
  resto y todas las cifras, en Inter si está instalada y, si no, en Archivo variable, auto-alojada (CSP
  `font-src 'self'`). Cifras
  tabulares; monoespaciada solo para comandos y código. Sin etiquetas en mayúsculas ni flechas.
- **Texto:** títulos con sustantivos, nunca en pregunta. La explicación de una página o sección se abre
  al pulsar su título, que lleva un subrayado de puntos: ese subrayado significa siempre "se abre aquí
  mismo". Los hallazgos sacados de los datos sí se ven.
- **Cabecera de página** (`PageHead`): título, un dato y los controles a la derecha. `Segmented` tiene dos
  aspectos: `tabs` para elegir qué se ve y botones unidos para cambiar cómo se ve.
- **Accesibilidad:** lo que se pulsa mide al menos 24 px; el foco se ve; el contraste se comprueba con
  tests en los dos temas.
- **Lista de runs, *En curso* y *Comparar*** comparten piezas: la foto del dataset
  (`components/dataset/DatasetPicture`), la curva de validación de cada run (`components/runs/Curve`, de
  `RunRow.curve`: como mucho 40 puntos más el mejor) y la cifra grande. En *Comparar*, la curva de cada
  run elegido lleva el color que tiene en las gráficas; los que se promedian por semilla lo comparten.
- **Gráficas** (`lib/charts.ts`, `lib/insideCharts.ts`, `lib/errorCharts.ts`): rejilla casi
  invisible, punto de la mejor época con su valor y sombreado donde sube la pérdida (solo si el
  veredicto lo dice: `lossShadeFrom`). Rampa azul para magnitudes y divergente para cambios; las
  matrices en HTML usan `lib/heat.ts`. Canvas no lee variables CSS, así que `LIGHT` y `DARK` repiten
  los tokens y `charts.test.ts` comprueba que coinciden con `index.css` y los contrastes (4,5:1 en
  texto, 3:1 en curvas) en los dos temas. Cada gráfica lleva su alternativa en tabla y su CSV.
- **Numeración**: bloques y cabezas se cuentan desde uno en toda la web (`blockName`,
  `namedBlocks`); la ruta del módulo (`blocks.11.attn.qkv`) solo aparece como identificador.
- **Página Run**: `/runs/:id` es el *Overview* y `/runs/:id/inside` es *Inside the model*, con una
  subbarra (título, estado y pestañas). El *Overview* tiene cabecera, banda de cifras (`KpiStrip`,
  con "delta desde la época 1", `lib/overview.ts`), *Case by case*, *How it learned* (con el enlace a
  la reproducción), *Inside the model*, *Grade by grade* / *Class by class* y *Run details*. *Inside
  the model* solo aparece con `has_layers` y mapa `act_rms`: un mapa de calor bloque × época y, al
  lado de cada bloque, una barra con su recorrido (máximo menos mínimo del RMS de activación a lo largo de las
  épocas, en valores crudos y lineales, normalizado al mayor del run; en escala logarítmica los
  bloques de RMS pequeño parecerían moverse tanto como los grandes); el mapa de calor usa el mismo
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
- **Inside, tres secciones** (`pages/RunInside.tsx`, `SECTIONS`): *Cómo aprende* (`cloud`, `sheets`, `relief`), *Cómo funciona* (`net`, `tour`,
  `depth`, `xray`) y *Diagnóstico* (`answers`, `bench`). `?mode=` guarda la vista; se entra por la nube si la hay y, si no, por las
  respuestas. Un `?tab=` antiguo abre `bench`. *Diagnóstico* (`components/inside/DiagnosisView`,
  `GET /runs/{id}/diagnosis` en `src/api/diagnosis.py`) está en [diagnostico.md](diagnostico.md).
- **Inside, recorrido y banco de trabajo** (`components/inside/InsideTour`,
  `InsideBench`, `NetworkFigure`; lógica en `lib/insideTour.ts`): `?mode=tour` abre el
  recorrido y `?mode=bench` el banco. La figura sale de
  `/architecture` (`table` con `has_spec`, leída por posición de columna porque el servidor traduce
  los nombres) y de los mapas de `/layer-study` con una fila por bloque (`blocks.N`, Swin
  `layers.N.blocks.M`, ResNet `layerN.M`); el color usa el rango de todo el run para que signifique
  lo mismo en cada época. Pasos: entrada (rejilla de patches si la forma es N x D con N cuadrado),
  `act_rms` (lectura del pico: el bloque que más se alejó de su primera época), `step_norm` (frase
  del LLRD), `attn_entropy` (cabezas del bloque más estrecho en la última muestra de `/attention`),
  Grad-CAM (`/cases`, `/cases/{k}/evolution`) y avisos (`/alerts`). El paso activo lo decide un
  `IntersectionObserver` en la banda central de la ventana. El banco guarda `metric`, `epoch` y
  `block` (base 1) en la URL; la ficha del bloque pide `/attention?sample=` de la última muestra de
  esa época.
- **Inside: Cómo aprende** (`components/inside/Cloud3D`; `lib/cloud3d/`; `GET /runs/{id}/cloud` en
  `src/api/cloud.py`): la entrada de Inside si `RunDetail.has_cloud`. Todo en [diseno_nube.md](diseno_nube.md). Con las mismas
  imágenes, `?mode=sheets` (`Sheets3D`, `/runs/{id}/sheets`, si `has_sheets`; [diseno_laminas.md](diseno_laminas.md)) y `?mode=relief`
  (`Relief3D`, `/runs/{id}/relief`; [diseno_relieve.md](diseno_relieve.md)). Lo común, en `components/inside/film.tsx` y `src/api/followed.py`.
- **Inside: Dónde se decide** (`components/inside/DepthView`; `lib/depth.ts`; `GET /runs/{id}/depth` en
  `src/api/depth.py`): `?mode=depth`, si `RunDetail.has_depth`. Todo en [diseno_bloques.md](diseno_bloques.md).
- **Inside: Red en 3D** (`components/inside/Net3D`, `NetPanels`; motor en `lib/net3d/`; API en
  `src/api/flow.py`): `?mode=net`, si `RunDetail.has_flow`. Todo en
  [diseno_red3d.md](diseno_red3d.md), §4 y §6.
- **Inside: X-ray** (`components/inside/XrayView`, `XraySamplePanel`, `XrayStepPanel`, `XrayParts`;
  lógica en `lib/xray.ts`; API en `src/api/xray.py`): en *Cómo funciona* (`?mode=xray`), solo
  si `RunDetail.has_xray`. Rutas: `GET /runs/{id}/xray` (índice: épocas con muestra y con paso,
  muestras con miniatura PNG en data URI y clase real, bloques, rejilla, cabezas, filas de atención,
  reloj), `/xray/sample?epoch=&sample=` (mapas `[bloque][fila][col]`, clase predicha y probabilidades
  de `epoch_<EEE>.npz`), `/xray/attention?epoch=&sample=&block=&head=` (bajo demanda) y
  `/xray/step?epoch=` (módulos, histogramas, tiempos; `measured_ms` = forward de cada bloque
  (`block_fwd_ms`, medido alrededor del bloque entero) + forward de los módulos hoja fuera de los
  bloques + backward de cada bloque, y `outside_ms` = `step_ms - measured_ms`: optimizador, pérdida,
  backward fuera de los bloques y coste de los hooks; `leaf_fwd_ms` es lo que suman los módulos hoja
  de cada bloque, menos que su forward porque la atención q·k, el softmax y las sumas residuales corren
  entre ellos). Un `.npz` ilegible o incoherente no tumba el índice: esa época se omite con una nota
  (`notes`). Épocas, muestra,
  bloque o cabeza inexistentes dan 404; un `.npz` sin las claves del contrato, 400. Los valores se
  redondean a tres cifras significativas y `token_change` es `null` donde el bloque cambia la forma
  de su entrada (se dice "no comparable"). Estado en la URL: `epoch`, `block` y `head` (desde 1), `sample` (desde 0, como
  en la API), `query` (posición de la consulta guardada, desde 0), `layer`
  (`token_norm|token_change|attn|rollout`), `stepEpoch` y `order` (`depth|time`). Al volver al banco
  se conservan `epoch` y `block`, que comparten, y se quitan los demás. Las claves de la atención de
  una consulta se suman en `key_grid` (kh × kw celdas de h/kh × w/kw patches): el mapa y su texto lo
  dicen. La cabecera dice la clase real y la predicha con la probabilidad de cada clase predicha
  (multietiqueta), y distingue "sin probabilidades guardadas" de "ninguna clase supera el umbral"; la
  lectura de la atención da el % que va a los tokens de prefijo (`attn_prefix`). El mapa se dibuja en un `<canvas>` de una celda por píxel ampliado con
  `image-rendering: pixelated`; por omisión la escala es común a todos los bloques en los mapas de tokens y propia en la atención;
  si la energía media crece más de seis veces entre bloques (Swin), también empieza con la propia. Clic en la imagen (o el selector "Query
  patch", accesible con teclado) pide la fila de atención de la consulta guardada más cercana.
- **Inside: Embeddings, Dynamics y Grad-CAM over time** (`components/inside/EmbeddingsView`,
  `DynamicsView`, `CamEvolutionView`; opciones y lógica en `lib/monitorCharts.ts`): dispersiones
  ECharts en `ChartCard` (tabla y CSV), con colores del sistema y el símbolo que cambia al pasar de
  seis clases. Sin datos, cada vista dice la `reason` del servidor (qué opción del entrenamiento la
  produce). La región *hard* se explica como candidata a etiqueta errónea; las miniaturas de la
  lista usan `errors/samples/{pos}/image`, y la tira del Grad-CAM, `/cases/{k}/image?layer=cam`.
- **Training: reproducción** (`?view=replay`; `components/training/Replay*`, lógica en
  `lib/replay.ts`, API en `src/api/replay.py`): el entrenamiento resumido en unos 24 s. Un solo
  reloj (`ReplayClock`) mueve las figuras, así que no se pueden desfasar: las curvas, que se dibujan
  hasta la época actual; la matriz de confusión con una marca por muestra del monitor, que viaja de
  celda cuando el modelo cambia de respuesta (las que no cambian no se mueven: `slotsByEpoch`); la
  muestra elegida, con la probabilidad de su clase en cada época; el Grad-CAM de los cuatro casos que
  más cambiaron; y una estadística por capa de la entrada a la salida (`/layer-study`). La frase de
  cada época sale de los datos (`epochSentence`). Entre dos épocas solo se interpola la posición en
  pantalla; las cifras y textos son siempre de la última época alcanzada. No arranca sola, se maneja
  con el teclado (deslizador nativo) y con "reducir movimiento" salta de época en época. Los
  fotogramas se pintan en un `canvas` y en el DOM sin pasar por React. La idea viene de la
  reproducción de `tvis`; el código es propio.
- **Nombres legibles**: `lib/names.ts` (modelo timm a "ViT-B/16", dataset a "PANDA"), con respaldo al
  id; el backend no tiene nombres visibles. *Run details* (`lib/details.ts`) resume los ajustes que
  existan (no inventa filas), `RunDetail.devices` (GPU visibles del rank 0) y `gpus_used` (las usadas) aportan el hardware y `git_commit`/`git_dirty` la versión del código (fila "Code" de la ficha; "with uncommitted changes" solo si el run lo registró).
- **Página Run, cinco pestañas previstas** (subbarra): *Overview*, *Training*, *Errors* (fase 3b), *Inside the model* y *Log*. **Training** (`/runs/:id/training`, "How did training go?")
  tiene un solo segmentado (`?view=curves|replay|pace|system`); las vistas sin datos pasan al
  final atenuadas (`muted`) y, al elegirlas, una frase dice la opción que las produce. Cada gráfica
  va en un `ChartCard` (la gráfica, "Show as a table" y un icono de descarga del CSV, que genera
  el fichero en el cliente, `lib/download.ts`). *Curves*: pérdidas, todas las métricas `val_*`
  (la principal en el acento y con el punto de la mejor época; a partir de la cuarta, punteadas),
  línea discontinua del test y línea fina en la mejor época de cada gráfica. *Pace*: cifras, el
  diagnóstico de espera del DataLoader y barras por época o líneas por lote. *System*: cifras,
  tabla por GPU y una gráfica por magnitud (una línea por GPU) y por la máquina. **Log**
  (`/runs/:id/log`): tabla completa de ajustes con filtro, el comando y el log con filtro de texto
  (se quedan las líneas que coinciden, con el texto marcado), aviso de anomalías, descarga de lo
  que se ve y, si el servidor solo envió la cola, el aviso y un botón para cargar hasta 20 000
  líneas.
- **Console** (`/runs/:id/console`, `pages/RunConsole.tsx`; lógica pura en `lib/console.ts`, el
  `EventSource` en `lib/consoleStream.ts`): el run según ocurre, del flujo `/stream`. *Progress*:
  época y batch, transcurrido, tiempo restante (época media × lo que falta, descontando la parte
  hecha de la época en curso; sin ninguna época terminada, el ritmo de la actual), mejor valor de
  la métrica de selección y su época y barras del run y de la época. Dice si la conexión está en directo, reintentando, cerrada o rechazada
  por el servidor (un error HTTP: no se inventa un final), y avisa si el run lleva más de 75 s sin
  escribir nada. Un run sin eventos lo dice en vez de quedarse esperando. *Training signals*
  (`components/console/LiveCharts.tsx`, datos en `lib/consoleCharts.ts`): con los eventos `batch`
  (`--layers batch-monitor`), pérdida del batch y media de la época, learning rate, muestras por
  segundo y tiempo del paso apilado con la espera del DataLoader, sobre la época fraccionaria
  (`epoch − 1 + batch / n_batches`) y con las mismas gráficas que la pestaña Training; sin ellos,
  la pérdida de entrenamiento y validación por época y el aviso de la opción. *En qué se va el paso*
  (`StepBreakdown`, funciones puras `stepSplit`/`stepPartsMs` en `lib/consoleCharts.ts`): con las
  claves `prep/fwd/bwd/opt/other_time_s` del evento `batch` ([desglose](eventos.md)), una barra con
  la mediana de los últimos 50 batches (espera de datos, preparación, *forward*, *backward*,
  optimizador y otros, en % y ms; los porcentajes reparten la suma de las medianas) y, debajo, cada
  batch apilado en ms. Con más de un proceso la etiqueta del *backward* dice "+ sincronización de
  gradientes". Un run sin desglose (anterior, heterogéneo, varias GPU en model-parallel o `--trace deep` con `batch-table`) conserva solo la gráfica de espera y paso y lo avisa. La
  API (`PaceBatches` en `/training`) expone las mismas cinco series, `None` en un run antiguo. *GPUs*: la muestra
  actual de cada GPU (solo mientras sigue vivo) y su historia de uso, memoria, potencia y
  temperatura, con las gráficas y tablas de la vista System. Cada serie guarda como mucho 3000
  puntos: al pasar, se queda uno de cada dos y de los nuevos uno de cada `stride`, así que todo el
  run sigue dibujado con la misma densidad. *Predicted and measured*: `/estimate` frente a lo
  medido, con las reglas de la comparación con runs reales: tiempo por época (mediana sin la
  primera época), imágenes por segundo de entrenamiento por proceso (mediana de
  `epoch_end.train.samples_per_s` sin la primera; antes de acabar una época, mediana de los 50
  eventos de batch más recientes) frente a su parte de la época entre el tiempo de cómputo más el de
  sincronización del predictor (por GPU en paralelismo de datos; el proceso único con el modelo
  repartido, burbuja incluida) y pico de memoria (máximo de `gpu_peak_alloc_mb`, MiB, pasado a GB
  decimales; con el modelo repartido es la GPU más llena y el predictor da la media por etapa, y la
  consola lo avisa). Avisa cuando el predictor toma la
  época como limitada por el disco (un fichero por imagen: si están en la caché de memoria del
  sistema, su tiempo por época es una cota superior; los datasets cargados en memoria no tienen
  ese suelo), cuando el run guarda inspección (su coste entra en lo medido) y,
  con varias GPU, que lo medido es del proceso 0. *Timeline*: lo más reciente arriba, con filtros
  (épocas, alertas, registros de inspección); cada época con su métrica, pérdida de validación,
  duración y si es la mejor. *Live log*: sobre la placa oscura, sigue el final salvo que se suba;
  *Pause* congela la vista y cuenta las líneas que llegan debajo; filtro de anomalías. Guarda las
  últimas 5000 líneas y 2000 elementos de la línea de tiempo. Un run terminado muestra lo mismo
  con su historia completa y el final del log.
- **Refresco en directo** (`lib/live.ts`): mientras `run.state === "running"` todas las consultas
  de la página de un run (Overview, Training, Inside the model, Log) usan `refetchInterval` de 5 s
  (`useLiveMs`, que comparte la consulta `["run", id]` y no añade peticiones); al terminar el run
  el último refresco trae los datos finales y se apaga solo. TanStack no refresca en pestañas en
  segundo plano. La subbarra dice la época y el lote actuales (`RunDetail.live`). El log sigue el final del texto mientras el
  lector no suba.
- **Mapa capa x tiempo**: con más de 60 columnas (una por captura del monitor, ~700 en un run
  largo) las celdas van contiguas, sin borde, para que no se lea como un código de barras. Vive en
  *Inside the model* (pestaña "Layer x time"), junto a "Layer x epoch" (una columna por época).
  La línea de la mejor época se dibuja con `markLine` (filete `rule-strong`, etiqueta "best").
- **Nivel de los problemas del veredicto** (`problem_levels` en `RunDetail.verdict`, calculado en
  `analysis/verdict.py`): se escribe con una palabra. La lista de runs muestra solo el primero, o el
  motivo del fallo, y el texto completo en `title`.
- **Contraste**: todos los tokens de texto, `ink-3` incluido, llegan a 4,5:1 sobre `page`,
  `surface` y `surface-2` en los dos temas (lo comprueba `charts.test.ts`).
- **Peso**: ECharts ya se importaba por módulos (`echarts/core` con los gráficos, componentes y
  renderer usados) y pesa ~600 kB por sí mismo; se carga bajo demanda (`EChart.tsx` hace `lazy` de
  `EChartCanvas.tsx`), de modo que la página Runs y el trozo de Run no lo descargan (el trozo de
  Run pasa de 610 a 32 kB; ECharts queda en su propio trozo de ~597 kB).
- **Compare** (`pages/Compare.tsx`, `components/compare/`, `lib/compare*.ts`): cabecera con el
  veredicto, los datasets en tarjetas (`DatasetStrip`), los runs elegidos en tarjetas y su lista
  buscable (`RunPicker`), semillas promediadas o no y referencia, una sección "What changed" (`DiffSection`, `lib/compareDiff.ts`) con solo la configuración y el entorno que difieren y un contador de los iguales (los registrados por un solo run y las rutas van en bloques plegados; "default" frente a "not recorded"), y secciones como las del Overview. Los runs se nombran con
  `lib/names.ts`; la frase usa los nombres sin las partes comunes. Doce colores de
  serie (`COMPARE_LIGHT`/`COMPARE_DARK`, 3:1 comprobado en `compareCharts.test.ts`) y la leyenda va
  como texto fuera del gráfico. Cada gráfica lleva su tabla y un botón de CSV que se genera en el
  cliente (`ChartPanel`). En Runs, casillas para elegir (un dataset, hasta 12) y botón "Compare".
  *Imagen a imagen* (`DuelSection`, `Duel3D`, `lib/duel.ts`) sale si algún run elegido tiene monitor: [diseno_frente.md](diseno_frente.md).
- **Tablas**: cabecera fija de 32 px sobre `surface-2`, filas de 36 px, reglas de 1 px y, en
  estrecho, columnas secundarias ocultas o desplazamiento horizontal dentro del panel (`TH`/`TD`).
- **Responsive**: la barra superior se envuelve en estrecho; las rejillas de dos columnas
  usan `minmax(0, 1fr)` para que una gráfica no desborde la página a 400 px.

## 5c. Portada

`/` abre con una portada (`components/landing/`, geometría pura en `lib/cover.ts`): el nombre en
grande, con la letra de los títulos, y imágenes de los datasets que giran a su alrededor en un anillo en 3D.
Al pasar por delante se separan en trozos, que es lo que un ViT hace con cada imagen; al alejarse se
juntan, se difuminan y pasan por detrás del nombre. Debajo va qué hace la
herramienta y, seguida, la lista de runs con su menú: es la misma página que `/runs`, a la que se
entra directamente con ese enlace y desde el menú. La marca del menú vuelve a la portada.

- Un gesto de scroll (rueda o teclas) lleva a la parada siguiente, con animación y ocupando la pantalla:
  portada, presentación y runs (`lib/coverStops.ts`, `components/landing/useStops.ts`). Dentro de la
  lista el scroll es libre. En pantallas táctiles lo hace el navegador con `scroll-snap`.
- Se dibuja con three.js (`lib/coverScene.ts`, se descarga aparte) y solo mientras se ve. Se inclina un
  poco con el ratón. Se puede parar, y arranca parada si el sistema pide menos movimiento
  (`prefers-reduced-motion`). Sin WebGL queda el nombre solo.
- El anillo sale del tamaño de la pantalla y del nombre (`lib/cover.ts`): ninguna imagen tapa el nombre
  por delante (`lib/cover.test.ts` lo comprueba en ocho tamaños).
- `public/landing/pictures.webp`: dieciséis imágenes de 192 px en una tira, sacadas de los ejemplos por clase
  de la API. BigEarthNet v2.0 (CDLA-Permissive-1.0), clases 0, 5, 6, 7, 10, 12, 14, 15, 16, 17 y 18;
  PathMNIST 4, 6 y 8, ChestMNIST 11 y RetinaMNIST 2 (MedMNIST v2, CC BY 4.0). La atribución está al pie de la
  descripción. De PANDA no hay ninguna: sus imágenes no van en el repositorio.
- La carpeta no puede llamarse `cover/`: `.gitignore` la excluye (informes de cobertura) y Tailwind
  no lee lo ignorado.

## 5d. Explorar, descargar, medir y comprobar

- **Explorar** (`src/explore/`, `src/api/explore.py`): en *Dataset* y *Modelos*, estantes con lo que aún
  no se ha probado (redes de timm y datasets de MedMNIST) y por qué se recomienda cada uno, además del
  buscador. `GET /api/explore/models`, `/explore/models/search` y `/explore/datasets`.
- **Familias de timm** (`GET /api/explore/models/families`; `family` en `/explore/models/search`): la frase de cada una
  está en `src/explore/families.py` y su dibujo, en `timm_shapes.json`
  ([cómo se lee](modelos/README.md#explorar-y-descargar-redes-de-timm)).
- **Datasets de Hugging Face** (`src/explore/hub.py`, `src/api/explore_hub.py`):
  `GET /api/explore/hub/{search,dataset,samples,picture,training}`. Usa el buscador y el visor públicos, sin cuenta.
  - Privacidad: solo sale de la máquina el texto buscado, al pulsar *Buscar* o un tema, y el nombre de los
    datasets que se enseñan (tarjetas y el que se abre). Ni token ni cabeceras propias.
  - Las fotos las pide la API y las sirve reducidas y vueltas a codificar; solo sigue enlaces de Hugging Face. El
    navegador no habla con otro origen (la CSP no cambia).
  - Las respuestas se guardan 15 minutos en memoria: la API del buscador admite 500 peticiones cada 5 minutos.
  - `fit` dice si sirve para clasificar: tiene clases, hay que elegir la columna, no se reconocen, no hay imágenes o vienen varias por fila, pide
    cuenta o el visor no lo tiene preparado. Los marcados como no aptos para todos los públicos no se enseñan.
- **Entrenar con uno de Hugging Face** (`src/explore/hub_fetch.py`, [formato y particiones](datasets/huggingface.md)):
  `training` dice si se puede traer, por qué no y cómo va la descarga (`kind: hub`). Su página enseña `origin`.
- **Descargar** (`src/jobs/downloads.py`): `POST /api/downloads` y `/downloads/{id}/stop`, como proceso
  aparte y con la misma protección que Lanzar. En la terminal, `paravit download`.
- **Comprobar un run** (`src/runs/run_check.py`, `GET /api/runs/{id}/check`): lo medido en el
  entrenamiento frente a su predicción y a un benchmark de la misma configuración.

**Lanzar un benchmark** (`src/jobs/benchmarks.py`, `POST /api/benchmarks`) está en *Lanzar*, pestaña *Benchmark* (`/launch?view=benchmark`; con
`&measure=<run>` se rellena con la configuración de un run). *Predictor > Benchmarks* enseña los
informes y enlaza a ella; al terminar, el informe nuevo se abre ahí.

## 6. Paridad con Streamlit y plan por fases

> Petición del autor (05/12/2026): mantener la estética H pero con **todo** lo que hacía la web de
> la entrega (y la de Streamlit de después), más lo nuevo que tenga sentido; "una herramienta
> potente pero intuitiva". Paridad significa que cada pregunta que respondía una página de
> Streamlit se contesta igual de bien en la nueva. **Alcanzada el 23/12/2026:** con el visto bueno del
> autor se borraron el panel (`src/web/app.py`, `tabs/`, `ui/`), sus pruebas y su dependencia. Su código
> está en la etiqueta `v1.16.1`; `paravit dashboard` abre ahora la web.

### Navegación

Barra lateral (superior por debajo de 1024 px) con siete destinos, los cinco de Streamlit (**Runs**, **Compare**, **Launch**,
**Predictor** y **Dataset**), **Active** (lo que está en curso, con avisos del navegador) y
**Models**. La página de un run tiene su subbarra con cinco pestañas, cada una con
una pregunta:

| Pestaña | Ruta | Pregunta |
|---|---|---|
| Overview | `/runs/:id` | ¿Qué tal salió y por qué? (ya hecha) |
| Console | `/runs/:id/console` | ¿Por dónde va ahora? Progreso, gráficas por batch y de GPU, predicho frente a medido, línea de tiempo y log en directo |
| Training | `/runs/:id/training` | ¿Cómo fue el entrenamiento? Curvas, reproducción, ritmo, sistema |
| Errors | `/runs/:id/errors` | ¿Dónde y cómo se equivoca? |
| Inside the model | `/runs/:id/inside` | ¿Qué pasa dentro de la red? (hecha) |
| Log | `/runs/:id/log` | Ajustes completos y log crudo |

Cada pestaña con varias vistas usa **un solo** control segmentado (nunca pestañas dentro de
pestañas); las vistas sin datos van al final, atenuadas, y al elegirlas dicen en una frase qué
opción del entrenamiento las produce (como `View.needs` en Streamlit). El estado de la vista
(pestaña, vista, época, fuente val/test, runs comparados) vive en la URL, para que todo se pueda
enlazar.

### Reglas de navegación

Las páginas nuevas las siguen para que la web sea cómoda, no solo bonita (auditoría con Playwright
en 1366x768 y 1440x900, 12/12/2026; lógica pura en `frontend/src/lib/scroll.ts` y `sticky.ts`).

- **Lo fijo (*sticky*) cuelga de `--sticky-top`.** La barra principal (`Layout.tsx`) y la cabecera
  del run (`Run.tsx`) se miden con `useStickyHeight` y publican `--nav-h` y `--run-bar-h`; la barra
  "En esta página" suma `--section-bar-h`. Todo lo demás que sea fijo (cabeceras de tabla, paneles
  laterales) usa `top-[var(--sticky-top)]` o `top-[calc(var(--sticky-top)+var(--sticky-gap))]`,
  nunca un `top` en píxeles. `[id]` ya lleva `scroll-margin-top`. Bajo `sm` las barras no son
  fijas y no ocupan nada.
- **Un elemento fijo nunca es más alto que el hueco visible** (`100vh - --sticky-top`). Si su
  contenido es largo, se pliega lo secundario con `Fold`, y `useFitsSticky` lo suelta de lo fijo si
  aun así no cabe (Launch).
- **Un solo scroll.** Nada de `max-h-* overflow-auto` para contenido corto o mediano: se muestra
  entero, o con `ShowAllButton` (tablas) o `Fold`. Solo se permite una caja con scroll propio en las
  listas de verdad largas (el visor del log y la lista de runs de Compare). Una tabla larga va en la
  página (su `Panel` con `overflow-clip`, que redondea sin crear caja de scroll) y con la cabecera
  fija; no la metan en un `overflow-auto`, que anularía el `sticky`.
- **Posición del scroll** (`useScrollRestoration`, en el layout): ruta nueva (cambia `pathname`) va
  arriba o a su `#ancla`; atrás y adelante restauran la posición guardada de ese `location.key`,
  reintentando mientras la página no sea lo bastante alta y hasta unos 2 s o hasta que el lector
  haga scroll; el cambio de solo la query (`?epoch=`, `?sample=`, filtros) no mueve nada, salvo el
  cambio de modo (`MODE_PARAMS`, hoy `mode`). El navegador no compite (`history.scrollRestoration =
  "manual"`). Las páginas no llaman a `window.scrollTo`; el scroll nunca es suave a la fuerza.
- **Páginas largas (más de unas 2,5 pantallas):** `SectionNav` ("En esta página") con anclas reales
  (`#seccion`, compartibles) y la sección activa resaltada. Hoy en Overview y Dataset. No se pone en
  el recorrido de Inside (la figura fija y "Paso n de N" ya orientan, y la barra le quitaría sitio
  a la figura) ni en Predictor (una vista cada vez tras el formulario, ya con su control).
- **Densidad:** el título de página mide 26-32 px y el de sección 21-26 px; el contenido útil tiene
  que verse en la primera pantalla de 1366x768, y la cabecera de un run no repite lo que ya dice
  su barra.

### Inventario

Estado: hecho, pendiente o nuevo (no existía en Streamlit).

| Streamlit | Qué hace | Web v2 | Estado |
|---|---|---|---|
| Runs: en curso | Runs activos con progreso y veredicto | Runs, bloque superior | hecho (época de las planificadas, tiempo y estimación; refresco cada 5 s) |
| Runs: mejor resultado por dataset | Mejor test de cada dataset | Runs, bloque superior | hecho, con la mejor validación (`GET /api/runs/best`); Streamlit usa el test |
| Runs: tabla y filtros | Todos los runs con veredicto | Runs | hecho |
| Run: selector buscable | Saltar a cualquier run | Paleta de órdenes (Ctrl+K) | hecho (nuevo) |
| Run: resumen y veredicto | Estado, veredicto, cuatro cifras, comparación con el resto | Overview | hecho (la comparación, como puesto entre los runs del dataset) |
| Run: refresco en directo | Recarga cada 5 s mientras entrena | Todas las pestañas del run | hecho (fase 3a) |
| Selector de idioma | Español o inglés en toda la interfaz ([`docs/web_idiomas.md`](web_idiomas.md)) | Barra lateral, junto al tema | hecho, también en las frases del servidor (nuevo) |
| Progress: Curves | Todas las métricas por época, LR, línea de test | Training | hecho (fase 3a) |
| Progress: Pace | Segundos por época, rendimiento por lote | Training | hecho (fase 3a) |
| Progress: System | GPU (uso, memoria, potencia) en el tiempo | Training | hecho (fase 3a) |
| Errors: Confusion | Matriz (cuentas o normalizada), grupos; sin monitor, desde el CSV | Errors | hecho (3b) |
| Errors: Per class | Precisión, recall y F1 por clase; sin monitor, desde el CSV | Errors | hecho (3b) |
| Errors: ROC and PR | Curvas, barrido del umbral, intervalos de confianza | Errors | hecho (3b) |
| Errors: Calibration | Diagrama de fiabilidad, ECE, pendiente, evolución | Errors | hecho (3b) |
| Errors: Clinical | Punto de operación (sensibilidad/especificidad) | Errors | hecho (3b) |
| Errors: Subgroups | Métricas por proveedor u otro grupo | Errors | hecho (3b) |
| Errors: Misclassified | Peores errores con miniatura, clic en la matriz | Errors | hecho (3b) |
| Errors: Samples | Explorar muestras y su predicción | Errors | hecho (3b) |
| Errors: fuente val/test | Monitor de validación o `eval --save-predictions` | Errors | hecho (3b) |
| Inside: Architecture | Figura coloreada, lectura de una muestra | Inside | hecho |
| Inside: Layers | Mapas de calor y histogramas | Inside | hecho |
| Inside: Grad-CAM | Atención por muestra y su evolución | Inside (pestaña *Grad-CAM over time*, y Overview) | hecho (tira de hasta 8 épocas por caso del panel) |
| Inside en directo | Mapas por capa, alertas y pila de bloques que crecen mientras el run entrena | Inside, refresco en vivo | hecho (fase 3a, nuevo) |
| Launch → Run en directo | Al lanzar, abrir el run y seguirlo (curvas, capas, sistema) sin recargar | Launch y Run | hecho (fase 5) |
| Inside: Embeddings | Proyección 2D de los embeddings | Inside | hecho (PCA o UMAP, color por clase real, predicha o acierto, selector de época) |
| Inside: Dynamics | Mapa de datos: confianza frente a variabilidad | Inside | hecho (regiones, muestras de una región con miniatura y cambios entre épocas) |
| Details: ajustes y log | Tabla de ajustes, log con filtro | Log | hecho (fase 3a) |
| Launch | Formulario, estimación, comprobaciones, lanzar, seguir y parar trabajos | Launch | hecho (fase 5) |
| Compare: resumen | Tabla de valores finales, ocultar columnas iguales | Compare | hecho (fase 4) |
| Compare: métricas y superposición | Curvas superpuestas, diferencia frente a un run de referencia | Compare | hecho (fase 4) |
| Compare: speedup y energía | Aceleración y eficiencia DDP, energía por run | Compare | hecho (fase 4) |
| Compare: por clase | Mapa de calor por clase entre runs | Compare | hecho (fase 4) |
| Compare: semillas | Media ± desviación de runs que solo difieren en la semilla | Compare | hecho (fase 4) |
| Predictor: Formulas | Respuesta para una configuración y su desglose | Predictor | hecho (fase 6a) |
| Predictor: Quality | Error del predictor frente a medidas | Predictor | hecho (fase 6a) |
| Predictor: Scaling and cost | Escalado con GPUs y coste | Predictor | hecho (fase 6a) |
| Predictor: Benchmark | Informes de `paravit benchmark` | Predictor | hecho (fase 6a) |
| Predictor: estudio de convergencia | Barrido de *learning rate* y entrenamiento corto de `--convergence-study` | Predictor, *Benchmark* | hecho: las dos curvas medidas. No se enseña el F1 final (extrapolado de unas decenas de pasos). El batch sugerido, solo en los informes con la columna `n_images`: en los anteriores al 24/12/2026 sale 8 por un fallo de cálculo |
| Predictor: Against real runs | Predicción frente a runs reales | Predictor | hecho (fase 6a) |
| Dataset | Historia del dataset, distribución de clases, ejemplos | Dataset | hecho (fase 6b) |
| Modelos | No existe en Streamlit: catálogo de redes y ficha de cada una | Modelos | hecho (15/12/2026) |
| Dataset: importar runs | Traer artefactos de Kaggle u otra máquina | Runs | hecho (*Importar runs*) |
| — | Seleccionar runs en la tabla y abrirlos en Compare | Runs | nuevo; hecho (fase 4) |
| — | Descargar los datos de cada gráfica (CSV) | Todas | nuevo; hecho en Training |
| — | Enlace "Predict this configuration" desde un run y enlaces a los runs reales de una configuración | Run y Predictor | nuevo; hecho (fase 6a) |
| — | Atajos de teclado (Ctrl+K, cambiar de pestaña) | Todas | nuevo; Ctrl+K hecho (las pestañas del run salen en la paleta), sin atajos de una tecla |

### Fases

Hechas: 1 (Runs + Run + Layers) y 2 (*Inside the model*), y el diseño H con el *Overview*.

3. **Run completo**: pestañas Training y Log y refresco en directo de todas las pestañas (también
   capa por capa en *Inside the model* mientras entrena), hecho en la fase 3a (PR #351); Errors (con fuente val/test), hecho en la fase 3b;
   la paridad de Inside (Grad-CAM por muestra, Embeddings, Dynamics) está hecha.
4. **Compare**, con selección desde la tabla de Runs: hecho en la fase 4 (PR #352).
5. **Launch**, hecho en la fase 5 (sección «Rutas que escriben»; la API deja de ser solo de lectura: `POST` solo desde 127.0.0.1 y con cabecera
   propia contra CSRF; los procesos los lanza `src/jobs/`, igual que la CLI).
6. **Predictor** (hecho en la fase 6a) y **Dataset** (hecho en la fase 6b, solo lectura).
7. **Paleta de órdenes** y bloque superior de Runs: hechos (ver más abajo).
8. **Retirar Streamlit**: hecho (23/12/2026).

### Bloque superior de Runs y paleta de órdenes

- **En curso:** los runs con estado `running` de `/api/runs` (época hecha de las planificadas,
  `duration_s` como tiempo transcurrido y, tras la primera época, estimación lineal del total).
  La consulta de Runs se repite cada 5 s mientras haya alguno; sin ninguno no se dibuja el bloque.
- **Tarjetas de dataset** (`components/runs/DatasetCards.tsx`): foto real, mejor resultado y un gráfico
  con cada run como un punto, por orden de fecha, y la línea del mejor hasta entonces. Al pulsar una se
  filtra la lista. La foto sale de `/api/datasets/{name}/classes/{k}/image` y falta si los datos no
  están en la máquina.
- **Lista por días:** ordenada por fecha, los runs van bajo el día en que empezaron. Cada fila dibuja su
  validación por época (`RunRow.curve`, en su propia escala; un punto si solo hubo una época). Un run
  largo se reduce a unas 40 épocas, siempre con la primera, la última y la mejor.
- **Un estado por run:** `RunStore` guarda los eventos leídos de cada run en su última versión, no una
  copia por cada escritura, y solo de los 16 últimos que se han abierto. *En curso*, que consulta cada
  pocos segundos todos los recientes, usa `RunStore.latest`: el final de cada run (última época, lote y
  muestra, y las alertas), que ocupa poco y se guarda para todos.
- **Notas** (`src/run_notes.py`, `src/api/note_routes.py`): `POST /api/runs/{id}/note` guarda el texto y las
  etiquetas de un run, con la misma guardia que el resto de rutas que escriben, y `RunRow` los lleva en
  `user_note` y `tags` (`note` es el aviso de la propia web).
  - **Dónde:** un solo fichero, `logs/run_notes.json`, con la ruta del log como clave. Es el único dato de la
    web que no se puede recalcular: escritura atómica, versión anterior en `run_notes.json.bak`, y un
    fichero dañado o de otro formato no se pisa (409). Tampoco si falta y queda la copia. Mientras no se puede
    leer, la lista y el run lo dicen (`GET /api/notes`) en vez de parecer que no hay notas. Un candado sobre
    la carpeta evita que dos procesos se pisen. No está en `.gitignore`: subirlo es decisión del autor.
  - **Dos pestañas:** cada cambio lleva la nota sobre la que se hizo (`seen`); si ya no es esa, 412 y se
    enseña la que hay antes de sustituirla. Si el log se mueve de carpeta, la nota lo sigue por su nombre.
  - **Filtros:** los de la lista son los de la dirección (`?q=&dataset=&state=&tag=`), sin copia aparte.
  - **Qué cambió:** `GET /api/runs/{id}/changes` compara la configuración con el último run anterior del
    mismo dataset y modelo (si no hay, del mismo dataset), con el mismo cálculo que *Comparar*. Deja fuera
    las rutas y el commit. Incluye lo elegido en la línea de comandos que no está en la configuración:
    traza, `micro_batches` y `split_block`. Si un run no registró su modelo o sus ajustes, lo dice en
    lugar de darlos por iguales.
- **Comparaciones guardadas** (`src/saved_comparisons.py`, `src/api/comparison_routes.py`): en *Comparar* se
  guarda con un nombre la selección que se está viendo y después se abre, se renombra o se borra (con
  confirmación). Lo que se guarda es la cadena de consulta de la página, nunca una dirección: solo
  `dataset`, `runs`, `ref`, `agg` y `base`, con los runs obligatorios y como mucho 2000 caracteres.
  - **Rutas:** `GET /api/comparisons` (la más nueva primero, y por qué no se pueden leer si es el caso),
    `POST /api/comparisons` (crear), `POST /api/comparisons/{id}` (renombrar, con el nombre que se había
    leído en `seen`) y `DELETE /api/comparisons/{id}?seen=`: renombrar y
    borrar responden 412 si el nombre ya no es el que se veía. Las que escriben llevan la guardia común
    (`X-Paravit-Action: comparison`) y los mismos códigos de error que las notas; en solo lectura se ven,
    y los botones salen desactivados con el motivo.
  - **Fichero:** `logs/comparisons.json`, hasta 200, tratado como las notas (`src/user_file.py`, común a los
    dos): escritura atómica, candado sobre la carpeta, copia en `comparisons.json.bak` y un fichero dañado,
    o ausente con copia, no se pisa.
  - **Runs que no se encuentran:** el enlace se abre igual sin ellos y *Comparar* dice sus identificadores.
    Antes busca el run por su sello de fecha, por si su identificador ganó o perdió el sufijo de una copia, y
    lo usa si solo hay uno. Vale para cualquier enlace, no solo para las guardadas.
- **Importar runs** (`src/run_import.py`, `src/api/import_routes.py`): `POST /api/runs/import` recibe un zip
  como cuerpo (hasta 2 GB, con su propio límite y la guardia de las demás rutas que escriben) y copia a
  `logs/` los ficheros que escribe un run; el resto del zip se ignora. `paravit import <zip o carpeta>`
  hace lo mismo desde el terminal.
  - **Dónde va cada run:** a la ruta que tenía bajo `logs/`; si el zip no la trae, a
    `logs/imported/` según el dataset, el modo y el modelo de su manifiesto. Si no se puede saber, se dice y no se copia.
  - **Nada se sobrescribe:** lo que ya está se cuenta como repetido si es igual y se nombra si es distinto.
    El log se copia el último, así un run a medio copiar no sale en la lista. Si el log difiere del que hay, no
    se copia nada de ese run; si el run ya está en otra carpeta, no entra dos veces.
- **Puesto del run** (`GET /api/runs/{id}/standing`): el resumen dice en qué puesto queda entre los runs de su
  dataset, con la misma regla que *Mejor resultado*. Los que no compiten no lo enseñan.
- **Espacio en disco** (`src/log_storage.py`, `paravit compact`): lo que ocupa `logs/` son los datos de
  inspección, no los resultados. Al terminar cada entrenamiento se compactan los runs que llevan un día
  quietos, sin perder un byte. En el PC del autor, con 277 runs, de 1,76 a 1,07 GB.
  - **Eventos** a `events_*.jsonl.gz`: solo de runs con `run_end` (sin él puede ser la copia a medias de un
    run remoto), y el original se quita después de releer el comprimido y comprobar que da lo mismo.
  - **Ficheros idénticos** de `inspect_*/` (las miniaturas del monitor se repiten en cada run del mismo
    dataset): una sola copia en disco con enlaces duros. Borrar un run no afecta a los demás. Al copiar
    `logs/` a otro disco se separan (`rsync -H` los conserva) y la siguiente pasada los vuelve a juntar.
  - **Lo que queda** son sobre todo los *embeddings* por época (unos 600 MB): son casi incompresibles (un
    5 %). Los entrenamientos nuevos los conservan solo en algunas épocas (`monitor.embeddings_every`,
    [`inspeccion.md`](inspeccion.md)); con esa regla, los de esos mismos runs habrían ocupado unos 220 MB.
    Los que ya están guardados no se tocan.
- **Índice de runs** (`src/api/index_store.py`): lo calculado de cada run terminado (su resumen en los dos
  idiomas y lo que mide del coste de inspeccionar) se guarda en `~/.cache/paravit/runs_index.sqlite3`. Al
  arrancar, `RunStore.warm()` recorre los runs en segundo plano y solo lee los que el índice no tiene: con
  277 runs, de 12 a 1,3 s hasta tener la lista.
  - **Es una copia, no un almacén:** la fuente es `logs/`. Se puede borrar en cualquier momento.
  - **Cuándo se rehace:** cada entrada lleva el nombre, la fecha y el tamaño de los ficheros del run, el
    límite de lectura (`PARAVIT_WEB_MAX_BYTES`) y una huella del código que la calculó (`CODE`). Si algo
    cambia, se vuelve a leer; no hay número de versión que subir a mano. Un módulo nuevo que intervenga en el cálculo debe entrar en `CODE`; lo vigila un test.
  - **Qué no se guarda:** los runs sin terminar, porque su estado depende de la hora.
  - **Si falla:** un fichero dañado se borra y se rehace; uno bloqueado o sin permiso se ignora. La web
    funciona igual, solo que más despacio.
  - Solo lo usa `paravit web`: los tests y `create_app` sin `index` trabajan en memoria.
- **Mejor por dataset:** `GET /api/runs/best` (`src/api/best.py`) toma las filas de la tabla, así que la
  cifra es la de la columna "Best val" cuando el run eligió su mejor época con la métrica principal.
  Cada dataset tiene una **métrica principal fija** en su ficha (`DatasetCard.primary_metric`, sin
  torch y fuera de `DatasetSpec`: la selección de la mejor época, `select_metric`, no cambia): QWK en
  PANDA y los externos de próstata, F1 macro en BigEarthNet y AUC en MedMNIST (la del benchmark
  oficial). Compiten todos los runs terminados que la registraron, con el mejor valor de validación
  de esa métrica en sus épocas (`RunStore.ranking_rows` lo lee del CSV por época, o de los eventos
  si no hay CSV) aunque el run eligiera su mejor época con otra. Los que no la registraron quedan
  fuera y la tarjeta lo dice ("Best of 4 runs, 1 without AUC"). El test que acompaña a la cifra es
  el de la misma época si el run lo evaluó; si no, ninguno. Un dataset sin métrica en la ficha
  conserva la regla anterior (la métrica que más runs usan; si empatan, la del más reciente). Lo mismo
  si ningún run del dataset registró la métrica de su ficha: no desaparece del bloque, se compara por la
  más usada, la respuesta lleva `primary=false` y `missing_metric` (la que faltaba) y la tarjeta lo
  dice ("No run records AUC; compared by F1"). Las
  respuestas llevan `primary` y `n_without_metric`. Streamlit ordena por el test; aquí se pidió la
  validación y el test del ganador se muestra al lado si existe.
- **Nombres:** la tabla, el bloque y la paleta usan `lib/names.ts` (ViT-B/16, PANDA, BreastMNIST) con
  el id real en el `title`. El filtro de la tabla acepta id y nombre; el selector de dataset sigue
  filtrando por id.
- **Paleta:** `Ctrl+K`/`Cmd+K` o el botón *Buscar* de la barra lateral. Grupos fijos (este run, páginas, acciones,
  runs); sin texto salen las páginas, las acciones y los cinco runs más recientes. Coincidencia
  propia (`lib/palette.ts`, sin dependencias): todas las palabras deben aparecer, sin mayúsculas ni
  acentos; subcadena mejor que letras sueltas en orden, y estas solo para palabras de tres o más
  letras y poco separadas. Combobox con `aria-activedescendant`, foco atrapado entre el campo y el botón de
  cerrar, Escape o clic fuera cierran y el foco vuelve a donde estaba. Dataset y Models están (la página y,
  al escribir, cada dataset o red en su grupo; sin texto solo sale la página), y también Launch y sus benchmarks.

### Página Dataset (fase 6b)

Rutas `/datasets` (índice) y `/datasets/:name`; API en `src/api/datasets.py` (lógica),
`dataset_routes.py` (solo `GET`) y `dataset_schemas.py`.

- **Índice:** un panel por dataset del registro (clases, tarea, tamaños, métrica del mejor
  resultado, nº de runs y mejor resultado, igual que `/api/runs/best`).
- **Página:** titular de una línea, tarjetas de tamaños, distribución de clases, ejemplos, mejores
  runs (los 8 primeros por la métrica principal del dataset; mismas cifras que `/api/runs/best`, con
  enlaces a Compare y a `/runs?dataset=`) y ficha (tarea, métrica, pérdida, hospitales, entrada,
  licencia, fuente, perfil de máquina y carpeta).
- **Qué run compensa:** acierto en validación frente a duración, una máquina a la vez (`runs.worth`, `src/analysis/worth.py`): la
  frontera de los que ningún otro iguala en menos tiempo y el más rápido que se queda cerca del mejor. Solo runs que acabaron solos.
- **Copias entre particiones:** cuántas muestras de cada partición están repetidas y cuántas tienen una copia en
  train, leído de `src/explore/copies.json` ([cómo se buscan](datasets/copias.md)). Sin búsqueda hecha, la
  sección no sale.
- **Antes de entrenar:** el dataset en 3D visto por una red preentrenada, si se ha pedido; se pide ahí mismo
  ([qué dice y cuánto acierta](diseno_mapa.md)). Es lo único de la página que escribe, y solo en `jobs/maps/`.
- **De dónde sale cada cifra:** las clases, la tarea y los canales, del registro (un proceso hijo,
  `profile_worker catalog`, con caché en disco ligada a la fecha de `src/data/*.py`: la API sigue sin
  torch); licencia, fuente y tamaños de referencia, de `src/data/cards.py`; los tamaños y las cuentas
  por clase, **de los ficheros de esta máquina** cuando están (`metadata.parquet`, `splits.csv`, `.npz`;
  rutas de `data_roots` de los perfiles) y, si no, del monitor de un run (`inspect_*`, solo la
  validación) o, para BigEarthNet, de las cifras aproximadas de Streamlit. La página lo dice en un
  recuadro antes de la gráfica (`distribution.source`: `metadata`, `run`, `reference`, `none`).
  Las clases ordenadas (ISUP) se dibujan en su orden; las demás, por tamaño.
- **Ejemplos:** un JPEG pequeño por clase (192 a 384 px) en
  `GET /api/datasets/{name}/classes/{k}/image`: el nombre solo se busca en el registro, `k` es un
  entero que se compara con el número de entradas, y el fichero sale de los CSV o parquet del
  dataset, nunca de la petición. Caché en memoria y `Cache-Control: private, max-age=300` (única
  ruta de `/api` que no es `no-store`). Sin los datos, la frase de qué falta y en qué clave de
  `data_roots` se fija.
- **Paridad con Streamlit:** la galería de BigEarthNet (un parche distinto por clase, etiquetas
  extra y cuenta con porcentaje), las cifras de partición, la mezcla de clases de validación de un
  run y las miniaturas del monitor (como fuente de la distribución) están. No están, a propósito, los
  «modelos de datos» ni la importación de runs (escribe en `logs/`: se diseñará aparte).

### Página Modelos

Rutas `/models` (catálogo, `?order=params|gflops`) y `/models/:name` (`name` es el `model.name`; la
etiqueta de los pesos se ignora). API en `src/api/model_catalog.py` (lógica), `model_routes.py` (solo
`GET`) y `model_schemas.py`.

- **Una ficha por arquitectura**, no por pesos: los runs de `convnext_tiny` y `convnext_tiny.fb_in22k`
  cuentan en la misma, y un run sin etiqueta usó los pesos por omisión de timm. Los runs antiguos que
  no registraron la red se cuentan aparte.
- **Silueta** (`components/model/Silhouette`): una columna por bloque, la rejilla hacia arriba y los
  canales hacia abajo, en escala de duplicaciones y con los mismos límites en todas las redes. Un ViT
  es una banda; una red jerárquica, una escalera.
- **Qué ve cada bloque** (`SeenFigure`): el rectángulo de la imagen del que depende la posición central
  tras cada bloque. Se mide con el gradiente de esa posición en la red real, no se calcula con una
  fórmula. Las vías que llevan un resumen de toda la imagen por los canales (atención entre canales de
  XCiT, squeeze-excite) se cortan para medirlo y la página lo dice. Es el alcance posible, no cuánto
  pesa cada píxel (eso lo enseñan la atención y Grad-CAM de un run).
- **De dónde sale cada cifra:** textos, familia y artículos, de `src/models/cards.py`; parámetros,
  GFLOPs, activaciones, etapas y alcance, de `src/models/sheets.json`, que escribe
  `scripts/build_model_sheets.py` (la API sigue sin torch); la velocidad y la memoria, del predictor,
  con la velocidad medida al lado si existe para la misma configuración; las velocidades a 512 px, de
  los CSV de `docs/research/datos/`; los resultados, de las mismas filas que Dataset y Runs.
- **Comparar resultados entre redes** solo orienta: los runs difieren en resolución, épocas e
  intentos, y la página lo dice.
- `tests/unit/test_model_cards.py` construye cada red (en `meta`) y comprueba que las cifras
  versionadas son las suyas; si falla tras subir timm, se regenera el JSON y se revisa el cambio.

### Predictor: cómo se comprueba con los runs

Las velocidades del predictor salen de benchmarks (`docs/performance_model.md`, §8), no de los runs con los
que se compara; hasta la 1.18.0 había una excepción, el ViT-B en fp32 en la T4, que fijaba el MFU.
El tiempo de época que se predice y se
compara incluye la validación; el medido es la mediana de las épocas sin la primera. Los runs de
máquinas distintas no se promedian: el error se lee por GPU, y "All GPUs, mixed" lo dice.

### Página Espacio

`/disk` responde a qué ocupa cada run y qué se puede liberar (`src/disk_usage.py`, sin torch ni web;
`src/api/disk.py`).

- **Qué cuenta:** los bloques reales (`st_blocks * 512`) de los ficheros de `logs/` y `checkpoints/`, sin las
  carpetas. Cada inodo cuenta una vez en los totales; en un run, lo que otro también tiene (enlaces duros de
  `paravit compact`) se dice aparte. De `checkpoints/` solo se siguen los enlaces simbólicos del primer nivel
  (`local` y `runs` apuntan a otro disco) y se da el espacio libre de cada sistema de ficheros.
- **Carpeta de checkpoints de un run:** `<checkpoint.dir>/[<dataset>/]<modo>/<modelo>/<sello>/`, con el
  `checkpoint.dir` del manifiesto solo si, relativo o absoluto, queda dentro de `checkpoints/`, y si no
  `checkpoints/<env>`. Lo que no se puede atribuir sale aparte como «Sin run identificado» (pueden ser runs
  antiguos sin carpeta por sello o carpetas renombradas) y no se borra desde aquí.
- **Run a medias:** la fila dice el estado y el diálogo avisa si no llegó a las épocas previstas (también
  un run parado por `max_hours`, que figura como terminado) o no terminó bien.
- **API:** `GET /api/disk` (se mide en cada petición: 0.35 s con 277 runs y 72 GB) y `GET /api/disk/compact`
  (`paravit compact` en seco, sin escribir).
- **Borrar** (`POST /api/disk/checkpoints/delete`, guardia común con `X-Paravit-Action: disk-delete`): solo los
  `.pt` regulares de la carpeta de un run, uno a uno, sin papelera. El cuerpo lleva el id del run y la lista de
  ficheros y tamaños que se vio; la ruta sale del run, nunca del cliente, y si la lista ya no coincide
  responde 409. También 409 si el run está en marcha (o su proceso sigue vivo), si él o sus checkpoints se
  escribieron hace menos de una hora, si más de un run puede haber escrito en la carpeta (sin elegir dueño)
  o si no se puede leer el estado de su trabajo. Si un fichero no se puede borrar, la respuesta dice cuáles
  se borraron y cuáles quedan. Nunca se toca `logs/`, ni los enlaces, ni otros ficheros (un `.pt.tmp` de una
  escritura cortada se enseña, pero se queda), ni se borran carpetas.

## Datos mostrados: reglas que conviene recordar

- **Duración:** `run_end.total_time_s` si el run tiene eventos (reloj de pared, evaluación incluida); si no, la suma de las épocas de su tabla. Es la misma regla en la tabla, la cabecera y el veredicto.
- **Estado:** `early_stopped` solo si hizo menos épocas que las planificadas; con todas hechas es `completed` aunque la paciencia se agotara en la última.
- **Ordenar por Best val / Test** agrupa por métrica (QWK, AUC y F1 no se comparan) y lo avisa sobre la tabla.
- **Posición en el mapa capa x tiempo:** `(epoca - 1) + (batch - 1) / n`; una captura nunca cae en la época siguiente.
