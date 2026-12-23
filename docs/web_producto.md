# La web como producto: útil, por preguntas y con lanzamiento de entrenamientos

> Diseño del 30/11/2026, a partir de la petición del autor ("que no vomite datos; que sea una
> herramienta con uso; que se pueda lanzar un entrenamiento desde la web y seguirlo en directo, sin
> quitar la línea de comandos") y de la investigación
> [`research/frontend_stack.md`](research/frontend_stack.md). Estado de cada fase en
> [`roadmap.md`](roadmap.md).
>
> **Actualización (01/12/2026):** el autor pidió una web más profesional y se abre una **web v2**
> (FastAPI + React) en paralelo, que reutiliza esta lógica: [`web_v2.md`](web_v2.md). Esa es
> la única interfaz desde el 23/12/2026: el panel de Streamlit que describe este documento se retiró
> (su código, en la etiqueta `v1.16.1`).

## 1. Diagnóstico

La web enseña casi todo lo que el proyecto registra, pero no ayuda a decidir:

- **Está organizada por tipo de dato, no por pregunta.** Siete páginas (Overview, Live, Inspector,
  Run results, Compare, Cost model, Dataset) y 14 subvistas en el Inspector. Quien quiere saber "¿va
  bien mi entrenamiento?" tiene que saber en qué pestaña mirar y leer gráficas para deducirlo.
- **Un mismo run vive en tres sitios.** Live (en directo), Inspector (análisis) y Run results
  (curvas y tablas finales) muestran partes del mismo run con selectores distintos.
- **Todo pesa lo mismo.** Ninguna página empieza por una conclusión; todas empiezan por gráficas.
- **Vacíos sin salida.** Muchas secciones dicen "no hay datos" sin explicar qué opción los genera
  ni ofrecer el paso siguiente.
- **No se puede actuar.** Para entrenar hay que ir al terminal, escribir el comando y volver.

El problema es de **estructura de la información**, no de librería gráfica. Cambiar de framework
sin cambiar la estructura daría el mismo resultado con otro aspecto.

## 2. Decisiones

1. **Seguimos en Streamlit (1.67)**, con sus piezas nativas (`st.navigation`, `st.dialog`,
   `st.status`, `st.fragment(run_every=…)`, tema en TOML) y sin componentes de terceros como base
   visual. Se retira `streamlit-option-menu` (sin versiones desde 2024). Motivos, alternativas
   (FastAPI con React, NiceGUI, Reflex, Dash) y cuándo reconsiderarlo: `frontend_stack.md` §5.
2. **El lanzador es una biblioteca sin Streamlit** (`src/jobs/`): hardware, validación, estimación,
   lanzamiento, estado y parada. La web y la CLI la usan igual; si algún día se cambia de interfaz,
   el lanzador no se reescribe.
3. **Cambia el invariante "el terminal hace, la web mira".** Pasa a ser: *la web nunca entrena en
   su propio proceso ni importa torch; lanza el mismo comando que la CLI como proceso aparte, que
   sobrevive a la web, y lo sigue leyendo `logs/`.* Lo que se conserva es lo importante: la web no
   tiene estado de entrenamiento propio y todo lanzamiento web es reproducible con el comando que
   muestra.
4. **La web escucha solo en 127.0.0.1.** Un panel que lanza procesos es una puerta de ejecución de
   código (como Jupyter o el Jobs API de Ray, CVE-2023-48022). Para usarla en VERODE, túnel SSH.
5. **Primero la conclusión, el detalle a demanda, dos niveles como máximo** (Nielsen, revelado
   progresivo). Cada pantalla abre con una frase que responde a su pregunta.

## 3. Nueva estructura

| Página | Pregunta que responde | Abre con | Sustituye a |
|---|---|---|---|
| **Runs** | ¿Qué está pasando y qué ha salido? | Runs en marcha (progreso, ETA, salud) y tabla de runs con su veredicto y su métrica | Overview |
| **Run** (al elegir uno) | ¿Va bien? ¿Qué tal ha salido? ¿Dónde falla? | Veredicto de una línea y cuatro cifras (métrica, mejor época, tiempo, energía) | Live, Inspector y Run results |
| **Lanzar** | ¿Qué puedo entrenar aquí y cuánto costará? | Hardware detectado y comprobaciones | Nuevo |
| **Comparar** | ¿Cuál es mejor y es una diferencia real? | Frase con el ganador, la diferencia y si es significativa | Compare |
| **Predictor** | ¿Cuánto tardará, cuánta memoria, cuánta energía? | La estimación para la configuración elegida, con su error típico | Cost model |
| **Dataset** (secundaria) | ¿Qué datos hay? | Recuento de clases y ejemplos | Dataset |

La página **Run** tiene un único selector y cinco secciones, en este orden:

1. **Resumen**: veredicto, cifras clave frente al mejor run del mismo dataset, problemas detectados
   (las alertas, agrupadas y traducidas a una frase con su época), y botón *Parar* si está en marcha.
2. **Progreso**: curvas de pérdida y métrica (en directo si el run está en marcha), ritmo y ETA.
3. **Errores del modelo**: confusión, clases y subgrupos peor resueltos, calibración, umbral clínico.
4. **Dentro del modelo**: arquitectura, capas, Grad-CAM, embeddings, dinámica de gradientes.
5. **Detalles**: configuración, comando para reproducirlo, sistema (GPU, memoria, potencia), log.

Cada sección enseña sus dos o tres gráficas importantes y deja el resto en un desplegable. Si falta
el dato, dice qué opción lo genera y ofrece **Relanzar con esa opción** (que abre *Lanzar* con el
formulario ya relleno).

### Veredicto

`src/analysis/verdict.py` (puro, sin Streamlit) resume un run en una frase y un estado:

| Estado | Cuándo | Ejemplo de frase |
|---|---|---|
| En marcha, mejora | la métrica de validación ha mejorado en las últimas épocas | "Época 7 de 15. QWK de validación 0,71, mejora en las 3 últimas épocas. Termina hacia las 18:40." |
| En marcha, estancado | sin mejora en `k` épocas | "Época 12 de 15. Sin mejora desde la época 8 (QWK 0,79)." |
| En marcha, con problemas | alerta grave reciente | "Época 11 de 15. La pérdida de validación sube desde la época 9 mientras la de entrenamiento baja: sobreajuste." |
| Parado (sin latido) | no escribe en `STALLED` minutos | "Sin noticias desde las 14:02 (hace 25 min)." |
| Terminado | `run_end` | "Terminado en 32 min. Mejor QWK de validación 0,83 en la época 13; test 0,82." |
| Falló | `run_end` con error o proceso muerto sin `run_end` | "Falló en la época 3: CUDA out of memory." |

## 4. Lanzamiento

### Flujo en la web

1. **Máquina**: GPU detectadas (modelo, memoria total y ocupada, procesos), perfil de máquina activo y
   datasets disponibles según sus rutas. Si no hay GPU, solo se ofrece la estimación.
2. **Qué entrenar**: dataset (config), modelo, estrategia y GPU, épocas, lote, precisión, semilla.
   Opciones de registro con presets: *Básico* (métricas y energía), *Completo* (todo lo que usa la
   web) y *Personalizado*.
3. **Estimación** (se actualiza al cambiar el formulario): tiempo por época y total, memoria por GPU
   frente a la libre, energía, con el error típico del predictor en esa GPU y si está calibrado en
   ella o extrapolado.
4. **Comprobaciones**: dataset presente, GPU libres, cabe en memoria, no hay otro run en esas GPU.
   Cada una con su estado y su causa.
5. **Confirmar**: el comando exacto (el mismo que daría `paravit train --dry-run`) y un botón. Tras
   lanzar, la web abre la página **Run** de ese entrenamiento, que se actualiza sola.

### Biblioteca `src/jobs/`

- `hardware.py`: GPU y memoria con `nvidia-smi --query-gpu` (sin crear contexto CUDA; si no hay
  `nvidia-smi`, lista vacía).
- `spec.py`: `JobSpec` con lista blanca por campo (config dentro de `configs/`, estrategia
  registrada, modelo con nombre válido, enteros con rango, precisión y opciones de un conjunto
  cerrado, `--set` solo con claves permitidas). `JobSpec.command()` llama a `build_train_cmd`.
- `runner.py`: `launch(spec)` con `subprocess.Popen(argv, start_new_session=True)` (sin shell),
  `CUDA_VISIBLE_DEVICES` según las GPU elegidas, salida a fichero y un manifiesto
  `jobs/<id>.json` (comando, PID, GPU, hora, versión del código, sello del run cuando aparece su
  log). `status(id)` combina el PID con el `events_*.jsonl` del run. `stop(id)` envía SIGTERM al
  grupo y, si no responde, SIGKILL.
- CLI: `paravit jobs list | status <id> | stop <id>` y `paravit train … --detach` (lanza con la
  misma biblioteca y vuelve).
- Sin cola en la primera versión: si las GPU están ocupadas, no se lanza. La cola llegó después
  (`jobs/queue/` y un trabajador que lanza cuando no hay ningún job en marcha; `train --queue`,
  `paravit jobs queue` y la sección «Queue» de Launch; diseño en [`web_v2.md`](web_v2.md)), igual
  que «relanzar con cambios» desde un run o un job.
- Clúster y Kaggle: la web muestra el comando `srun`/`sbatch` y sigue los logs sincronizados; no
  lanza fuera de la máquina en la que corre.

> **Web v2 (fase 5).** La página Launch de la web v2 sigue este diseño (lanza con `src/jobs/` como
> proceso aparte) y su seguridad está en [`web_v2.md`](web_v2.md), sección «Rutas que escriben».

## 5. Fases

| Fase | Contenido | Hecho cuando |
|---|---|---|
| A | `src/jobs/` + `paravit jobs` + `--detach`, con tests en CPU (procesos falsos) | `pytest` en verde; lanzar y parar un `vit_tiny` desde la CLI |
| B | `src/analysis/verdict.py` con tests | Frases correctas en runs reales de `logs/` |
| C | Navegación nativa, página **Runs** con veredicto y runs en marcha; servidor en 127.0.0.1 | Revisión visual |
| D | Página **Run** unificada (resumen, progreso, errores, dentro, detalles) | Live, Inspector y Run results retirados del primer nivel |
| E | Página **Lanzar** | Entrenamiento corto lanzado, seguido y parado desde la web |
| F | **Comparar** y **Predictor** con frase inicial | Revisión visual del autor y versión |

A y B son independientes y van en paralelo; C-F se apoyan en ellas.
