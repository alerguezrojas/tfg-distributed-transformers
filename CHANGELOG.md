# Changelog

Cambios notables del proyecto. Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/).

## [Unreleased]

### Añadido

- Trabajo relacionado sobre preentrenar con imágenes médicas o genéricas, frente a lo medido con HistoEncoder en PANDA
  ([`docs/research/preentrenamiento_medico_o_generico.md`](docs/research/preentrenamiento_medico_o_generico.md)).

## [1.22.0] - 2026-12-28

### Añadido

- **La web en otro equipo** ([`docs/portatil.md`](docs/portatil.md)): `./paravit share` en el que tiene los datos y
  `./paravit receive <dirección> <código>` en el otro copian por la red local, o con un `.zip`, lo que no está en GitHub (vistas en
  3D, imágenes, mapas). Solo trae lo que falta y comprueba cada fichero.
- **`./paravit web`**: abre la web en un clon recién hecho sin instalar nada antes. Monta un entorno pequeño sin PyTorch, trae la
  interfaz construida de esa versión (ya no hacen falta Node ni pnpm) y abre el navegador, también el de Windows desde WSL.
- `paravit web --check` pide a la web todo lo que enseña y dice qué falla.

### Cambiado

- Sin PyTorch, la web enseña lo mismo: las redes que usa ya vienen medidas. Lo que sí lo necesita (entrenar, medir, probar una
  imagen, hacer un mapa) lo dice en su sitio.

### Corregido

- En un clon, los benchmarks salían en cualquier orden, porque iban por la fecha del fichero; ahora, por la suya.

## [1.21.0] - 2026-12-28

### Añadido

- **Bloque a bloque** (*Dentro del modelo* → *Cómo aprende*): la red como láminas en 3D, una por bloque, con las imágenes de
  validación en cada una. Enseña en qué bloques se separan las clases y cuáles apenas cambia el entrenamiento
  ([`docs/diseno_laminas.md`](docs/diseno_laminas.md)).
- **Relieve de errores** (al lado de la anterior): las imágenes en un mapa, a la altura de su error. Separa las zonas que la red
  no distingue de los fallos sueltos, que suelen ser casos raros o etiquetas dudosas
  ([`docs/diseno_relieve.md`](docs/diseno_relieve.md)).
- **Una imagen propia en la nube** (*Cómo aprende* → *Nube*): dice entre cuáles la pone la red y avisa si no se parece a nada
  de lo que conoce, por muy segura que sea la respuesta ([`docs/diseno_nube.md`](docs/diseno_nube.md#5-una-imagen-propia)).
- **Imagen a imagen** (*Comparar*): dos runs ante las mismas imágenes de validación. Dice quién acierta cada una, si la
  diferencia puede ser casualidad, si juntar los dos mejora al mejor y si la ventaja va por tipos de imagen
  ([`docs/diseno_frente.md`](docs/diseno_frente.md)).
- **Antes de entrenar** (página de cada dataset, y `paravit map <dataset>`): las imágenes en 3D como las ve una red preentrenada.
  Dice qué clases van a costar, qué imágenes conviene mirar, si test se parece a val y qué acierto se tiene ya sin entrenar ([`docs/diseno_mapa.md`](docs/diseno_mapa.md)).
- **Qué run compensa** (página de cada dataset, en *Mejores runs*): lo que alcanzó cada run frente a lo que tardó, máquina a
  máquina, y cuál se queda cerca del mejor en mucho menos tiempo.
- **Completar un run ya terminado con los pesos que guardó**: `paravit inspect <id>`, o el botón *Calcularlo* en *Dentro
  del modelo* y en *Errores*. En unos segundos añade la nube de imágenes, los errores y dónde se decide cada respuesta a
  los runs entrenados sin `--monitor`, y lo último a los anteriores a la 1.20.0. Es de una sola época y antes de guardar
  comprueba que los pesos dan los resultados del run
  ([`docs/inspeccion.md`](docs/inspeccion.md#completar-un-run-ya-terminado-paravit-inspect)).

### Cambiado

- La nube de *Cómo aprende* no enseña el reproductor cuando solo hay una época.
- Durante un entrenamiento, la nube y el relieve ya no dan un salto ni pierden la cámara al llegar cada época: solo se mueve lo
  que la red ha aprendido.
- Los entrenamientos nuevos con `--monitor` guardan también cómo es la red antes de entrenar, y la nube empieza ahí.

### Corregido

- *Probar una imagen* fallaba en los runs entrenados con datasets de Hugging Face.
- `paravit inspect` fallaba con «Too many open files» en los datasets con muchas imágenes de validación.

## [1.20.0] - 2026-12-24

### Añadido

- **Cómo aprende** (*Dentro del modelo*, en los runs con `--monitor`): las imágenes de validación como una nube en 3D
  que se mueve durante el entrenamiento. Dice cuántos vecinos de cada imagen son de su clase, qué clases se mezclan y
  qué imágenes están entre las de otras. Al pulsar un punto se ve su foto y su camino
  ([`docs/diseno_nube.md`](docs/diseno_nube.md)).
- **Diagnóstico** (*Dentro del modelo*): preguntas concretas con su respuesta, qué hacer y dónde mirarlo. Si le faltó
  entrenar, si memoriza, si fue estable, qué clase falla, si trabaja toda la red, si espera por los datos y si aguanta en
  test. Lo que el run no guardó se dice aparte ([`docs/diagnostico.md`](docs/diagnostico.md)).
- **Dónde se decide** (*Dentro del modelo* → *Cómo funciona*): en qué bloque de la red queda decidida la respuesta de cada
  imagen, qué clases necesitan llegar hasta el final y si sobran bloques. En las redes que no son ViT, en cuáles se ordenan
  las imágenes. Solo en los entrenamientos nuevos con `--monitor` ([`docs/diseno_bloques.md`](docs/diseno_bloques.md)).
- **Buscar datasets en Hugging Face** (*Dataset* → *Explorar*): por texto o por tema, con sus fotos. Al abrir uno se ve
  si tiene clases para entrenar, cuántas imágenes hay de cada una, su tamaño y su licencia, sin descargarlo ni tener
  cuenta.
- **Entrenar con un dataset de Hugging Face** sin escribir código: *Descargar* lo deja listo, con su config, y su página
  dice de dónde sale y qué conviene saber antes de creerse sus métricas. Si su autor no publica validación o test, se
  sacan de train; si repiten demasiadas imágenes de train, se rehacen sin repetidas. En el terminal,
  `paravit download hub <autor>/<nombre>` ([`docs/datasets/huggingface.md`](docs/datasets/huggingface.md)).
- **El catálogo de timm por familias** (*Modelos* → *Explorar*): 93 familias con una frase, sus descargas, su mejor
  acierto y un dibujo de la red bloque a bloque (rejilla y atención), medido al construirla. Se filtran por si tienen
  atención y al pulsar una se ven sus redes ([cómo se lee](docs/modelos/README.md#explorar-y-descargar-redes-de-timm)).

### Cambiado

- *Dentro del modelo* tiene tres pestañas en vez de cinco: *Cómo aprende*, *Cómo funciona* (la red en 3D, paso a paso y la
  radiografía) y *Diagnóstico* (las respuestas y, detrás, las medidas capa a capa). Los enlaces antiguos siguen valiendo.
- **Tema e idioma** se eligen con dos interruptores deslizantes en el menú: claro, el del sistema u oscuro, e inglés o
  español. En el móvil caben en una línea con el buscador.
- En oscuro, los botones principales son azules y no amarillos.
- La CI deja de estar en rojo por CVE-2026-137940 de Pillow: está en `ImageMath`, que el proyecto no usa, y no tiene
  versión corregida. Cualquier otro aviso la sigue bloqueando.

## [1.19.0] - 2026-12-24

### Añadido

- **En qué se apoya la respuesta, en las muestras del monitor** (*Errores* → *Muestras*): un botón en cada muestra tapa
  la imagen por partes y colorea las que sostienen la respuesta, para ver por qué el modelo se equivoca. Vale también
  para datasets que no se leen de un fichero suelto. En el terminal, `scripts/predict.py --monitor-set --sample`
  ([`docs/explicar.md`](docs/explicar.md)).
- **Rango probable del tiempo también en fp32** (*Predictor*, *Lanzar*, `paravit estimate`): entre 0,84 y 1,19 veces lo
  predicho, con 28 configuraciones ya entrenadas.

### Cambiado

- **El tiempo en precisión completa (fp32) se predice mucho mejor.** Antes solo contaba los FLOPs: EfficientNet-B0
  tardaba 6 veces lo predicho y ConvNeXt casi 4. Ahora usa los tres términos, como AMP, y el error medio frente a
  entrenamientos reales es del 11 %. ConvNeXt es la excepción: en fp32 tarda hasta 3 veces lo predicho, y la web lo
  avisa ([`docs/performance_model.md`](docs/performance_model.md), §8 y §11).
- *Lanzar* enseña el error típico del predictor medido con los runs reales de cada GPU y
  precisión (en la V100 en fp32, donde no los hay, con sus benchmarks).
- *Predictor → ¿Acierta?* ya no separa calibración y validación: ningún run fija las velocidades del predictor.
- Donde la web enseña un mapa de Grad-CAM dice que es orientativo: según la red, puede no señalar lo que el modelo usa.
- Capturas del README y de la guía de uso con esta versión, y la guía al día con el rango, las muestras y *Espacio*.

### Corregido

- *Probar una imagen* fallaba en los runs lanzados con `--model` cuya configuración guardada nombra otra red (13 de
  PANDA): se usa la red que se entrenó.
- **Red en 3D:** los rótulos de las piezas ya no se pisan en ventanas estrechas ni en el móvil. El que no cabe pierde
  la segunda línea o baja, y si falta sitio cede el título del bloque. El nombre de la clase se corta con puntos
  suspensivos en vez de salirse.

## [1.18.0] - 2026-12-24

### Añadido

- **En qué se apoya una respuesta** (`paravit explain`, y un botón en *Probar una imagen*): tapa la imagen por
  partes, vuelve a preguntar al modelo y colorea las que sostienen cada clase. Cada mapa dice si señala algo de
  verdad. Se usa oclusión y no Grad-CAM, que en los ViT de DermaMNIST señala peor que un disco en el centro de la
  imagen ([`docs/explicar.md`](docs/explicar.md), `scripts/explanation_fidelity_study.py`).
- **Rango probable del tiempo** en *Predictor*, *Lanzar* y `paravit estimate`: además de la cifra, entre qué valores
  quedará según lo que el predictor se desvió en 70 configuraciones parecidas ya entrenadas, y cuánto acierta con lo
  que no ha visto. Solo en precisión mixta y con las GPU ya medidas (3060 Ti, T4 y V100); en el resto dice que no lo hay
  ([`docs/performance_model.md`](docs/performance_model.md), §11).

## [1.17.0] - 2026-12-24

### Corregido

- El batch que sugiere `paravit benchmark --convergence-study` salía siempre 8: usaba cuánto varía la norma
  del gradiente, no el gradiente, y lo medía con la red sin entrenar. Ahora aplica la fórmula de McCandlish et
  al. (2018) tras el mini-entrenamiento, con unas 1024 imágenes, y si no bastan dice que no se puede estimar.
  Los informes anteriores conservan el valor antiguo (su CSV no tiene la columna `n_images`), y la web solo
  enseña el de los nuevos (*Predictor*, pestaña *Benchmark*).
- El *learning rate* que sugiere `--convergence-study` dependía del azar: medía la loss con un batch distinto en
  cada paso, y tomaba por buena la recuperación de un pico. Ahora la mide siempre sobre las mismas imágenes
  (64 o más) y solo hasta que se dispara. Con ViT-Ti en DermaMNIST pasa de variar entre 0,0000001 y 0,00048
  (3 semillas) a quedar entre 0,0000013 y 0,000038 (14 semillas nuevas con batch 8 y otras 14 con batch 32).
- `--convergence-study` medía una red con pesos aleatorios aunque la configuración pidiera preentrenados, y por
  tanto el *learning rate* que sugería era para otra red. Ahora usa los de la configuración, y el informe y la
  web dicen cuáles.
- La web medía dos veces el mismo modelo si dos páginas lo pedían a la vez (unos 9 s cada una, en fila): la
  segunda aprovecha ahora la medida de la primera.
- `paravit predict` aplica la orientación EXIF de las fotos: antes el modelo las veía giradas respecto a
  como las enseña cualquier visor. El entrenamiento no cambia.
- Un entrenamiento repartido con gloo (CPU, o GPU distintas) podía acabar con el código de error de un
  proceso abortado ("terminate called without an active exception") con todo ya entrenado y guardado: un
  hilo de gloo seguía soltando tensores mientras Python se cerraba. Es lo que hacía fallar de vez en cuando
  las pruebas de FSDP en GitHub (#457). El cierre está en `src/training/process_group.py`.

### Añadido

- **Alertas de colapso**: con `--monitor` se avisa cuando la atención de un bloque se vuelve uniforme
  (`attention_uniform`) o sus tokens quedan casi iguales (`rank_collapse`), y con `--xray` cuando una capa
  tiene casi todas las neuronas apagadas (`units_off`). Umbrales sacados de runs reales
  ([`docs/inspeccion.md`](docs/inspeccion.md#de-dónde-salen-los-umbrales-de-colapso-24122026)).
- **Copias entre particiones** (`paravit copies`, y en la página de cada dataset): cuántas muestras de test
  tienen en train la misma imagen o casi. En PANDA son 89 de 1590 y el QWK apenas cambia al quitarlas; en
  BreastMNIST, 58 de 156 ([`docs/datasets/copias.md`](docs/datasets/copias.md)).
- **Espacio en disco en la web** (página *Espacio*, `/disk`): qué ocupa cada run en logs y checkpoints,
  cuánto no tiene run identificado y cuánto queda libre. Desde ella se borran los checkpoints de un run terminado,
  con confirmación: ya no se podrá reanudar, evaluar ni predecir con él, y no hay papelera
  ([`docs/web_v2.md`](docs/web_v2.md), "Página Espacio").
- **Probar una imagen desde la web**: en la página *Errors* de un run se sube una imagen y su checkpoint la
  clasifica en CPU con `scripts/predict.py`, con la probabilidad de cada clase y diciendo qué imagen espera
  el modelo
  ([`docs/web_v2.md`](docs/web_v2.md), "Probar una imagen").
- **Comparaciones guardadas**: en *Comparar* se puede guardar la selección con un nombre, y abrirla,
  renombrarla o borrarla después. Se guardan en `logs/comparisons.json`, con la misma protección que las
  notas. Un enlace con runs que no se encuentran dice cuáles son
  ([`docs/web_v2.md`](docs/web_v2.md), "Comparaciones guardadas").
- **Barridos**: el mismo entrenamiento varias veces cambiando un solo ajuste, encolado de una vez desde
  *Lanzar* o con `paravit train --queue --sweep training.lr=0.0001,0.0003`. *En curso* enseña qué obtuvo cada
  valor y los abre en *Comparar*; con semillas da la media y la desviación
  ([`docs/web_v2.md`](docs/web_v2.md), "Barridos").
- **Informe de un run desde la web**: la pestaña *Log* genera el informe HTML de `paravit report` en un
  proceso aparte y deja abrirlo (aislado, sin acceso a la API) o descargarlo
  ([`docs/web_v2.md`](docs/web_v2.md), "Informe de un run").
- **Notas y etiquetas en los runs**: en el resumen de cada run se puede escribir una nota y ponerle
  etiquetas; salen en la lista de runs, que se filtra y se busca por ellas. Se guardan en
  `logs/run_notes.json`, con copia de la versión anterior y sin tocar los ficheros del run
  ([`docs/web_v2.md`](docs/web_v2.md), "Notas"). Al salir de la página con una nota sin guardar, la web
  pregunta antes de perderla.
- **Predictor > Elegir ajustes** (`src/recommend.py`): a partir de la red, las GPU, el dataset y las horas
  disponibles, la web propone cuántas GPU, batch, estrategia y precisión, con las épocas que caben y la
  comparación de batches (hasta 64 por GPU). Solo compara velocidad y memoria, no calidad.
- **Qué cambió respecto al run anterior**: el resumen de un run enseña los ajustes que difieren del último
  run anterior del mismo modelo y dataset.
- **Comparar** y "qué cambió" incluyen la traza y, en los runs repartidos entre GPU, `micro_batches` y
  `split_block`, que se eligen en la línea de comandos y no estaban en la configuración.
- La lista de runs guarda sus filtros en la dirección de la página: siguen al volver de un run y se pueden
  guardar en favoritos.
- **Importar runs desde la web**: *Runs → Importar runs* recibe un zip con los `logs/` de otra máquina (el de
  Kaggle, por ejemplo) y pone cada run en su carpeta sin sobrescribir nada; `paravit import` hace lo mismo
  desde el terminal con un zip o una carpeta.
- *Predictor → Benchmark* enseña el **entrenamiento corto de prueba** de los informes hechos con
  `--convergence-study`: la loss al subir el *learning rate* y la loss por paso.
- El resumen de un run dice **en qué puesto queda** entre los de su dataset.
- *Entrenamiento → Ritmo* dibuja la loss y el *learning rate* por batch también en los runs anteriores al
  flujo de eventos, desde su `batch_metrics_*.csv` (48 runs en `logs/`).
- **Índice de runs en SQLite** (`src/api/index_store.py`): la web guarda lo ya calculado de cada run
  terminado y arranca con la lista hecha. En el PC del autor, con 277 runs, de 12 a 1,3 s hasta tener la
  lista. Los logs siguen siendo la única fuente: el índice está en `~/.cache/paravit/`, se puede borrar y
  se rehace solo si cambian los ficheros de un run o el código que lo calcula
  ([`docs/web_v2.md`](docs/web_v2.md), "Índice de runs").
- **`paravit compact`** (`src/log_storage.py`): los runs terminados ocupan menos sin perder un byte. Sus
  eventos se comprimen (`events_*.jsonl.gz`) y los ficheros de inspección repetidos de un run a otro se
  guardan una sola vez. Se hace solo al terminar cada entrenamiento, con los runs que llevan un día quietos.
  En el PC del autor, de 1,76 a 1,07 GB ([`docs/web_v2.md`](docs/web_v2.md), "Espacio en disco").

### Cambiado

- Los tres ficheros más grandes del código, divididos sin cambiar lo que hacen (el esquema de la API y la ayuda
  de la CLI son idénticos): `src/api/schemas.py` en un `*_schemas.py` por página, `src/api/errors.py` en
  `error_*.py` y `src/cli.py` en `cli_*.py` y `src/commands.py`.
- **Pruebas en un navegador real** (`frontend/e2e/`, `pnpm test:e2e`, trabajo `browser` de la CI): cada página
  en Chrome, en escritorio y móvil, sin errores ni desplazamiento lateral, y los recorridos que escriben
  (notas, comparaciones, borrar checkpoints) sobre una copia temporal de `logs/`. Dependencia nueva, solo de
  desarrollo: `@playwright/test`.
- `src/web` desaparece: con el panel retirado solo quedaba lógica común. Leer e interpretar los runs está en
  `src/runs/`, lo que enseñan las páginas en `src/views/` y las rutas y datos de los datasets en
  `src/explore/`. `tests/unit/test_layers.py` comprueba que ninguna capa importa las de encima.
- El monitor conserva los *embeddings* de la primera época, una de cada cinco, la mejor y la última, en
  lugar de todas (`monitor.embeddings_every`; `1` = como antes). Eran lo que más ocupaba en `logs/`; el
  resto de datos por época no cambia ([`docs/inspeccion.md`](docs/inspeccion.md)).
- La web guarda en memoria los eventos de los 16 últimos runs abiertos y no los de todos: recién
  arrancada ocupa unos 150 MB, y unos 420 MB la primera vez, cuando tiene que leerlo todo.

### Eliminado

- **El panel de Streamlit** (`src/web/app.py`, `src/web/tabs/`, `src/web/ui/`), una vez que la web responde a
  todo lo que respondía él, y la dependencia `streamlit`. `paravit dashboard` abre ahora la web, y
  quien necesite el panel lo tiene en la etiqueta `v1.16.1`.

## [1.16.1] - 2026-12-23

Solo documentación.

### Cambiado

- [`docs/arquitectura.md`](docs/arquitectura.md) describe la web actual (API y frontend) y deja el panel de
  Streamlit como panel clásico.
- [`docs/web_v2.md`](docs/web_v2.md), [`docs/web_idiomas.md`](docs/web_idiomas.md),
  [`docs/web_producto.md`](docs/web_producto.md) y el roadmap, sin frases anteriores a la barra lateral ni
  tareas ya hechas.

## [1.16.0] - 2026-12-23

La web cambia de aspecto, gana portada y permite explorar, descargar, medir y comprobar sin salir de
ella; se añaden la consola en directo, la red en 3D, la cola de trabajos y tres decoradores.

### Cambiado

- **Web v2, sistema visual nuevo** ([`docs/web_v2.md`](docs/web_v2.md), "Sistema visual"), elegido por el
  autor: claro al estilo de Steep y oscuro al de Linear, con la misma estructura. Sin iconos ni puntos
  de estado, contenido centrado a un mismo ancho, ayuda que se abre desde el título y botones de al menos
  24 px. Las páginas, pestañas y apartados se conservan, sin los que se repetían.
- **Comparar** elige el dataset con tarjetas y enseña cada run elegido con su curva, en el color que tiene
  en las gráficas. **En curso** enseña cada entrenamiento con su foto, su curva y su cifra, y los trabajos
  por lo que entrenan en lugar de por su identificador.
- Los submodelos de MatViT dicen su ancho ("MatViT-S/16 FFN 25 %"); antes salían todos con el mismo nombre.
- **Respuestas comprimidas** y ficheros de la aplicación guardados por el navegador: la lista de runs
  pasa de 173 a 24 kB.

### Corregido

- **La web gastaba cada vez más memoria con un entrenamiento en marcha**: guardaba una copia de los eventos
  por cada escritura del run (unos 27 MB cada una en un run largo). Ahora guarda una por run.
- La tabla de runs se salía de la pantalla entre 1280 y 1430 px de ancho.
- **Curvas de un run**: una métrica que el run no midió (el QWK sin clases ordenadas) salía en la
  leyenda y en la tabla sin ningún valor; ya no aparece.
- La leyenda de ROC, PR y de la pérdida en la consola ya no pisa el nombre del eje.

### Añadido

- **Explorar y descargar** ([`docs/web_v2.md`](docs/web_v2.md), 5d): en *Dataset* y *Modelos*,
  recomendaciones de redes de timm y datasets de MedMNIST aún sin probar, con el motivo de cada una,
  buscador y descarga desde la web o con `paravit download`.
- **Cada run frente a su predicción y a un benchmark** de la misma configuración, en la página del run.
- **Evaluación de una base de datos y del alojamiento de la web**
  ([`docs/research/web_datos_y_despliegue.md`](docs/research/web_datos_y_despliegue.md)): se recomienda
  un índice en SQLite sobre los logs y, para enseñarla, una copia de solo lectura.
- **Portada de la web** ([`docs/web_v2.md`](docs/web_v2.md), 5c): el nombre en grande con imágenes de los
  datasets girando a su alrededor en 3D, qué hace la herramienta y, debajo, la lista de runs.
- **Lista de runs con más vida**: los datasets en tarjetas con foto, su mejor resultado y la historia de
  sus runs, que además filtran la lista; la validación de cada run dibujada en su fila; y los runs
  agrupados por días. La primera carga ya no espera a leer todos los registros.
- **Lanzar un benchmark desde *Lanzar***, en su propia pestaña (antes, dentro de *Predictor*, donde
  quedan los informes). El formulario se ve también en modo solo lectura.
- **La red en 3D en la web** ([`docs/diseno_red3d.md`](docs/diseno_red3d.md), §6). Modo nuevo en
  *Dentro del modelo*: la figura de la arquitectura, de la imagen a la respuesta y con un bloque abierto,
  rellena con lo que la red calculó para una imagen. Un recorrido de nueve pasos explica cada pieza y da
  lo que se midió en ella; se ve cambiar durante el entrenamiento, se puede seguir una neurona y ver de
  cada bloque todas sus matrices a escala, con el valor de cada cuadro y la cuenta de la que sale. Todos
  los valores son los guardados por el run. La ficha de los ViT del catálogo enseña el mismo bloque sin
  valores. Usa three.js (MIT), que solo se descarga al abrirla.
- **Captura de la red en movimiento** ([`docs/diseno_red3d.md`](docs/diseno_red3d.md)), base de la
  vista en 3D de la web. Con `--xray`, un ViT guarda cada pocos batches qué hace una imagen dentro de
  él: a dónde mira el token de clase con cada cabeza, la activación de todas las neuronas y la
  respuesta; y, antes de entrenar y en la última época, todas las matrices de una imagen bloque a
  bloque. Rutas `/api/runs/{id}/flow`, `/flow/frame`, `/flow/neuron` y `/flow/tensors`. No cambia el
  entrenamiento (AUC de validación idéntico con y sin ella) y cuesta un 1,7 % de la época en ViT-Ti y
  un 1,4 % en ViT-B en la 3060 Ti, con tope configurable (`monitor.xray.flow_share`).
- **Tres decoradores nuevos** ([`docs/arquitectura.md`](docs/arquitectura.md),
  [`docs/guia_de_uso.md`](docs/guia_de_uso.md), "Media de pesos y presupuesto"), apagados por
  defecto. `EMADecorator` (`training.ema_decay`): valida y guarda la media móvil de los pesos sin
  cambiar el entrenamiento, con `--resume` exacto; en `single`, `ddp` (también con ZeRO-1),
  `heterogeneous`, `model_parallel` y `pipeline`. `BudgetDecorator` (`training.max_hours`,
  `training.max_energy_wh`): termina el run entre épocas antes de pasar de un tiempo o una energía
  (sesiones de Kaggle, `--time` de Slurm), con el motivo en el log, en el evento `early_stop`
  (`reason`) y en la consola de la web. `@retry`: reintenta fallos pasajeros de red o de disco
  compartido; lo usan la escritura de checkpoints y la descarga de MedMNIST. Las tres claves de
  config están en las opciones avanzadas de Launch.
- **Desglose del paso de entrenamiento en directo** ([`docs/eventos.md`](docs/eventos.md),
  "Desglose del paso"; [`docs/web_v2.md`](docs/web_v2.md)). Cada evento `batch` lleva cinco claves
  más que suman `step_time_s`: preparación (copia a la GPU, mixup), *forward*, *backward* (en DDP,
  con la sincronización de gradientes que no se solapa), optimizador y otros. En CUDA se miden con
  eventos de la GPU sin sincronizar; solo con hooks de batch (monitor de batches o `--monitor`), y
  no con varias GPU en un proceso. La consola en directo lo muestra en el panel "En qué se va el
  paso": reparto mediano y área apilada por batch. Comprobado en la 3060 Ti (ViT-S, DermaMNIST,
  AMP): forward 61 ms, backward 148 ms, optimizador 7 ms y preparación 7 ms de 224 ms; el coste de
  medir no se nota (224,0 frente a 223,7 ms por paso). Los números del test *golden* no cambian.
- **`paravit sync`: seguir desde la web los runs de un clúster** ([`docs/web_v2.md`](docs/web_v2.md),
  [`cluster/README.md`](cluster/README.md)). Trae por `ssh` + `rsync` solo los logs recientes del
  remoto (sección `remote:` del perfil de máquina, `configs/machines/verode.yaml`), reutilizando la
  conexión SSH que abre el autor: nunca pide ni guarda contraseñas, nunca borra (`--update`,
  `--no-links`, sin `--delete`) y el usuario y el host van por la línea de comandos o el entorno,
  no en el repo. Escribe un estado en `jobs/remote/<perfil>.json` (última sincronización, errores,
  desfase de reloj y cola de Slurm) que la página *Active* muestra en "Clústeres remotos"; los runs
  remotos aparecen en directo con la hora corregida por el desfase. Probado con un `rsync` real y
  un `ssh` simulado y, el 21/12, contra VERODE (solo lectura): 122 ficheros de las últimas 72 h en
  1,1 s, sin cambios en lo versionado, y la segunda pasada no copia nada. Queda verlo con un trabajo
  en marcha: el clúster estaba vacío.
- **Cola de trabajos y "relanzar con cambios"** ([`docs/web_v2.md`](docs/web_v2.md),
  [`docs/guia_de_uso.md`](docs/guia_de_uso.md)). En Launch, "Añadir a la cola" (y
  `paravit train --queue`, `paravit jobs queue`): un trabajador aparte (instancia única con
  `flock`) lanza las entradas de una en una cuando no hay ningún trabajo en marcha ni la GPU está
  ocupada, revalida cada entrada antes de lanzarla y nunca lanza dos veces la misma; se puede
  pausar, reordenar y quitar. "Relanzar con cambios", en un run o un trabajo, abre el formulario
  relleno desde su `job.json` o su manifiesto (`GET /api/launch/prefill`), dice lo que no se pudo
  trasladar y marca lo que se cambia. Probado en la web real: tres entrenamientos encolados
  lanzados en orden sin solaparse y el trabajador cerrado al vaciarse la cola.
- **Página *Active* (*En curso*) en la web v2, con avisos del navegador**
  ([`docs/web_v2.md`](docs/web_v2.md), "Lo que está en curso"). Una vista de todo lo que se está
  ejecutando: cada run con su barra (por batches si hay monitor de batch), tiempo transcurrido, fin
  previsto, mejor valor, img/s, último evento, alertas y la última muestra de cada GPU; los trabajos
  de la web que aún no tienen run y los runs que terminaron en las últimas 12 h. Ruta
  `GET /api/live`, que descarta por fecha los runs viejos antes de leerlos y solo cuenta como
  entrenando un run con eventos recientes (una copia de logs con fechas nuevas no pasa por viva). Con los avisos
  activados, el navegador avisa cuando un run termina, falla, se queda en silencio o lanza una
  alerta crítica, y cuando un trabajo falla antes de entrenar, desde cualquier página de la web
  abierta. La cabecera cuenta los runs que entrenan. Comprobado con un entrenamiento real (ViT-S,
  DermaMNIST): cifras contrastadas con los eventos y aviso de fin recibido.

### Cambiado

- **El predictor ya no pone suelo de disco a un dataset cargado en memoria**
  ([`docs/performance_model.md`](docs/performance_model.md), §2 "Dataset en memoria"). La ficha del
  dataset dice si se carga entero en memoria (`DatasetCard.in_memory`, MedMNIST); entonces la
  estimación de cada run usa el disco `ram` (`DISK_RIO["ram"] = inf`) y la época es cómputo más
  sincronización. Antes, MedMNIST recibía el suelo de SSD de BigEarthNet (130 img/s) y casi todos
  sus runs salían limitados por el disco. Validación fuera de muestra con los 82 runs de MedMNIST
  de `logs/` (3060 Ti, V100 y T4): error mediano del tiempo por época 366 % → 18,5 % (V100 8,5 %,
  3060 Ti 19 %, corto en redes pequeñas); los 148 runs de otros datasets no cambian. El disco `ram`
  aparece también en el formulario del predictor (rellenado desde el run), en `paravit estimate
  --disk ram` y en el menú.

- **Memoria en AMP con los bytes guardados bajo autocast** (`src/performance_model.py`,
  `src/model_profile.py`, [`docs/performance_model.md`](docs/performance_model.md) §3.1, «Bajo
  autocast»). `saved_activation_gb(..., amp=True)` cuenta lo que autograd guarda con la pasada
  hacia delante dentro del autocast de CPU, con la política fp32 de CUDA emulada (LayerNorm,
  softmax y demás pasan a fp32, como en la GPU) y sin las copias en 2 B de los pesos;
  `ModelSpec.saved_amp_gb_per_img` lo lleva al predictor: en AMP el pico es
  `16·P + 1,02 · saved_amp · lote`, con una sola `K` para todas las familias (antes, fp32 × 0,52 y
  × 0,64 para Swin). Calibración (109 puntos): error medio 3,7 → 1,2 %, máximo 10,0 → 5,0 %. Fuera de
  muestra en una GPU (47 configuraciones, `docs/research/datos/memoria_autocast_validacion.csv`):
  12,1 → 3,7 % (entrenamientos reales de MatViT, ViT-S y XCiT: 13,6 → 3,2 %), casi siempre corto y
  más en las redes pequeñas (ViT-Ti de −2,5 a −11,8 %). Con DDP en 2 × T4 empeora (5,7 → 7,3 %, corto con
  las dos fórmulas). Si la atención no puede ir por el *kernel* flash en CPU (maxvit), la medida se
  rechaza y sigue la fórmula anterior. `vram_terms` da el desglose que usan la CLI y la web (que
  ahora descuenta también ZeRO-1); `sheets.json` lleva `saved_amp_gb` para la página Modelos y la
  caché de perfiles de la web v2 pasa a la versión 3. Estudio en `scripts/memory_autocast_study.py`.

### Añadido

- **Consola en directo de un run en la web v2** (pestaña *Console*, `/runs/:id/console`;
  [`docs/web_v2.md`](docs/web_v2.md), "Flujo en directo"). Nueva ruta de solo lectura
  `GET /api/runs/{id}/stream` (Server-Sent Events, `src/api/live_stream.py`): sigue por posición
  en bytes el fichero de eventos y el log del run y envía cada segundo lo añadido, sin repetir ni
  perder nada al reconectar (`Last-Event-ID`), y cierra cuando el run termina o deja de escribir.
  La página muestra la época y el batch en curso, el tiempo transcurrido y el restante, el mejor
  valor de la métrica de selección, barras de progreso y la GPU; una línea de tiempo filtrable
  (épocas con su métrica, alertas, registros de inspección, parada y final) y el log a medida que
  se escribe, con pausa y filtro de anomalías. Probada con dos entrenamientos reales en la 3060 Ti
  (cifras contrastadas con el fichero de eventos).
- **Gráficas en directo, GPU y predicho frente a medido en la consola** (secciones *Training
  signals*, *GPUs* y *Predicted and measured*). Con el monitor de batches, la pérdida del batch y
  la media de la época, el learning rate, las muestras por segundo y el tiempo del paso frente a la
  espera del DataLoader se dibujan según llegan (sin él, la pérdida por época); la historia de uso,
  memoria, potencia y temperatura de cada GPU, con las mismas gráficas, tablas y CSV que la pestaña
  Training. Cada serie se limita a 3000 puntos sin perder el principio del run. Nueva ruta de solo
  lectura `GET /api/runs/{id}/estimate` (`RunLiveEstimate`): lo que dice el predictor para la
  configuración registrada del run, también mientras entrena. La consola lo pone junto a lo medido
  con las reglas de la comparación con runs reales: tiempo por época, imágenes por segundo por
  proceso (cómputo más sincronización y burbuja del predictor, sin el límite de disco) y pico de
  memoria (`max_memory_allocated`), con avisos cuando el predictor toma la época como limitada por
  el disco, cuando el run guarda inspección, con varias GPU o con el modelo repartido. Probado con un
  entrenamiento real de ViT-S en DermaMNIST en la 3060 Ti: imágenes por segundo −3,1 %, memoria
  −1,9 %; el tiempo por época sale +365 % porque el predictor aplica el límite de disco a un dataset
  que está en memoria (pendiente, ver el roadmap).

### Corregido

- **La radiografía del paso perdía memoria de la GPU** (`src/training/xray.py`): cada época
  inspeccionada dejaba retenida la entrada de todos los bloques (222 MB por época en ViT-Ti con lote
  128), por un ciclo entre un tensor y su propio *hook* que Python no puede liberar. Un run largo con
  `--xray` podía acabar sin memoria. Además, la muestra de la radiografía funciona ahora con los
  bloques repartidos entre GPU (`model_parallel`, `pipeline`).
- **La cola de trabajos esperaba para siempre en un PC con pantalla**: daba por ocupada una GPU con
  500 MB en uso y el escritorio ya gasta más (645 MB en la 3060 Ti). Sin procesos de cómputo, el
  límite sube a 2000 MB; la página Launch y las comprobaciones previas usan la misma regla.
- **Un disco lleno al escribir `last.pt` abortaba el entrenamiento** en vez de avisar y seguir: el
  escritor de PyTorch lanza un `RuntimeError` y el bucle esperaba un `OSError`. `atomic_save` lo
  convierte (y reintenta dos veces antes de rendirse).

## [1.15.0] - 2026-12-19

Validación del coste fijo por kernel en dos GPU (no se adopta), puntos de control por sesión, el
tiempo por clase de operación medido en la GPU y el primer entrenamiento conjunto real de MatViT.

### Añadido

- **Validación limpia del coste fijo por kernel en dos GPU** ([`docs/performance_model.md`](docs/performance_model.md)
  §8): siete arquitecturas fijadas antes de medirlas (MLP-Mixer, DenseNet, Twins, MobileViTv2,
  FocalNet, EdgeNeXt y HRNet), medidas en la 3060 Ti y la V100 con lotes de 32 a 128, y los kernels
  contados también en la V100. El coste por kernel baja el error del 26,6 % al 16,6 % en la 3060 Ti y
  del 21,8 % al 18,1 % en la V100, pero la ganancia se pierde con lotes grandes y contar en la
  propia V100 no ayuda: **no se adopta** y `THROUGHPUT_FITS` no cambia. Lo que domina es coste por
  imagen que FLOPs y bytes guardados no ven. `scripts/fixed_cost_study.py` guarda ahora los kernels
  y los puntos nuevos por GPU (modo `collect`, recuentos incrementales) y separa el conjunto que
  eligió la forma del de validación; experimento en `cluster/experiments/kernels_validacion.sh`.
- **Puntos de control por sesión en el estudio del coste fijo** (`session_drift` en
  `scripts/fixed_cost_study.py`): redes de la calibración medidas de nuevo junto a las nuevas. El
  19/12 la 3060 Ti iba un 5,7 % más lenta que al calibrarla y la V100 igual (−0,3 %); descontado el
  desfase, las redes nuevas en la 3060 Ti dan un 20,9 % con `d/B` y un 12,4 % con kernels.
- **Tiempo por clase de operación** (`scripts/op_class_study.py`,
  [`docs/performance_model.md`](docs/performance_model.md) §8): el paso de entrenamiento medido en
  la GPU y repartido por clase (GEMM, convolución densa y agrupada, atención, normalización, paso del
  optimizador y resto) frente a su *roofline*, en la 3060 Ti y la V100. Cada clase rinde parecido en
  casi todas las redes; un FLOP de convolución cuesta unas dos veces uno de GEMM. Una forma con el
  *roofline* de cuatro grupos y `k·K/B`, congelada antes de medir siete redes nuevas, baja en media
  el error del 15,1 al 10,5 % (3060 Ti) y del 18,0 al 13,4 % (V100), pero con siete redes el
  intervalo de la ganancia incluye el cero y en la V100 la supera el término por kernel solo. Un
  indicio, sin adoptar.
- **Primer entrenamiento conjunto real de MatViT** (`scripts/matvit_joint_study.py`,
  [`docs/performance_model.md`](docs/performance_model.md) §10 y
  [estudio](docs/research/modelos_elasticos.md)): `matvit_small_patch16_224` y una red independiente
  por ancho del FFN en PathMNIST, 5 épocas, tres semillas en la 3060 Ti y en la V100
  (`cluster/experiments/v100_matvit.sh`). La época conjunta se predice a menos del 1 % a partir de
  las redes independientes medidas en su propio entrenamiento; desde cero, a −6 y +5 %. El predictor
  se queda un 10 % corto en la memoria del ancho completo y un 18-19 % en el más estrecho.
  Un entrenamiento da los cuatro anchos por la cuarta parte del tiempo y de la energía de entrenar
  los cuatro, con la misma calidad en dff/4, dff/2 y dff y 1,7-2,0 puntos menos de accuracy en dff/8.

### Dependencias

- Ocho paquetes al día (PR #426 de Dependabot): fastapi 0.168.1, uvicorn 0.58.0, transformers
  5.27.1, pyyaml 6.0.5, tifffile 2026.12.12, tqdm 4.70.2, nvidia-ml-py 13.620.70 y ruff 0.17.7.

## [1.14.0] - 2026-12-19

Estudios del predictor en la V100 (atención sin FlashAttention y tiempo bloque a bloque), un
candidato a coste fijo por kernel que baja el error fuera de muestra y el arreglo de la cabeza de
MobileNetV3.

### Añadido

- **Estudio de la atención sola por *backend*** (`scripts/attention_backend_study.py`): mide fwd+bwd
  de `scaled_dot_product_attention` con cada *backend* y longitud junto a un GEMM de referencia, y
  la atención con la forma de cada punto de calibración. Datos de la 3060 Ti y la V100 en
  `docs/research/datos/atencion_{sdpa,formas}_*.csv`.

- **Estudio bloque a bloque en la V100** ([`docs/performance_model.md`](docs/performance_model.md)
  §9, "En la V100"): los nueve runs con `--xray` de la 3060 Ti repetidos en VERODE
  (`cluster/experiments/v100_bloques.sh`) y su paso limpio de referencia
  (`docs/research/datos/{paso_limpio,tiempo_bloques,tiempo_bloques_resumen}_v100.csv`). Con la GPU
  cargada los bloques se predicen dentro del 10 %; el pesimismo de los ViT a 224 px está fuera de
  ellos: el coste fijo `d` (32 ms) se solapa con la GPU en vez de sumarse. En las configuraciones
  ligeras la CPU de ese nodo limita el paso y la radiografía lo alarga un 37-51 %.
- **DermaMNIST en el perfil de VERODE** (`configs/machines/verode.yaml`).
- **Estudio del coste fijo por kernel** (`scripts/fixed_cost_study.py`,
  [`docs/performance_model.md`](docs/performance_model.md) §8): sustituye el coste fijo único `d/B`
  por `k·S/B`, con `S` las operaciones o los kernels CUDA de un paso de cada red. Con los kernels
  medidos, el error con cinco arquitecturas nuevas (PVTv2, PoolFormer, RegNetY, CoAtNet y XCiT) baja
  del 20,9 % al 10,7 % (en PoolFormer y RegNetY, en parte por compensación de errores), y dejando
  fuera cada arquitectura gana 1-2 puntos en las tres GPU. Queda como candidato, sin cambiar el
  predictor. Nuevo `src.model_profile.op_count` (operaciones de un
  paso contadas en CPU) y `fit_with_step_cost`/`leave_one_group_out` en
  `src/analysis/throughput_model.py`. Datos en `docs/research/datos/{rasgos_arquitecturas,
  lanzamientos_cuda_3060ti,throughput_fuera_muestra_3060ti}.csv`.

### Cambiado

- **La hipótesis de FlashAttention en la V100, medida** ([`docs/performance_model.md`](docs/performance_model.md)
  §8). La V100 no tiene FlashAttention y su kernel de atención rinde de 5 a 9 veces menos que un
  GEMM, pero restarlo del ajuste no baja el error (13,5 → 13,3 % en la V100; en la 3060 Ti sube de
  9,0 a 10,4 %). El predictor no cambia. `tests/unit/test_attention_hypothesis.py` fija las cifras.

### Corregido

- **Cabeza de clasificación con redes que tienen capa previa a los logits** (`src/models/vit.py`):
  MobileNetV3 y otras redes de timm con `conv_head` devuelven `head_hidden_size` características sin
  su clasificador, no `num_features`; la cabeza se construía con la segunda y el primer forward
  fallaba (1280 frente a 960). `tests/unit/test_head_width.py`.

## [1.13.0] - 2026-12-18

Página Modelos en la web, resultados de HistoEncoder en PANDA a 512 y 1024 px, coste del
entrenamiento conjunto de un modelo elástico en el predictor y calibración de la V100 ampliada.

### Añadido

- **Página Modelos en la web** (`/models` y `/models/:id`, junto a Dataset): catálogo de 20 redes
  dibujadas a la misma escala (profundidad, rejilla, canales, parámetros, operaciones) y una ficha por
  red con qué parte de la imagen ha recibido el centro tras cada bloque, sus etapas, el coste según el
  predictor junto al medido, sus mejores resultados frente a las demás, los pesos y los artículos. Las
  cifras se miden en la red real con `scripts/build_model_sheets.py` ([`docs/web_v2.md`](docs/web_v2.md)).
- **HistoEncoder frente a ImageNet en PANDA**, tres semillas por grupo
  ([`docs/datasets/panda.md`](docs/datasets/panda.md)). A 512 px (RTX 3060 Ti), empate en QWK (0,817 y
  0,814). Con 36 teselas a 1024 px (V100 de VERODE, TTA × 8), 0,867 ± 0,012 frente a 0,862 ± 0,010,
  también sin diferencia significativa, y el AUC de ISUP ≥ 1 algo mejor en los dos casos. Por
  hospital, HistoEncoder gana +0,049 [+0,018; +0,078] de QWK en Karolinska y pierde −0,025
  [−0,051; +0,001] en Radboud, con el mismo signo a 512 px. XCiT-S iguala a ViT-B con la misma entrada
  en un tercio del tiempo por época (361 s frente a 1185 s). Logs en
  `logs/verode/panda/single/{histoencoder_prostate_s,xcit_small_12_p16_224.fb_in1k}/`.
- **Coste del entrenamiento conjunto de un modelo elástico**, medido en la 3060 Ti y la V100
  ([`docs/performance_model.md`](docs/performance_model.md) §10): se cumple `Σ p_i · t_i` en las dos.
  `predict_joint_training` suma ahora lo que cuesta en cada paso cada parámetro que el ancho no usa
  (`INACTIVE_PARAM_BYTES` = 108 bytes por parámetro, dividido por el ancho de banda de la GPU), calibrado
  en la 3060 Ti y validado en la V100 (0,120 ms por millón predichos frente a 0,140 medidos). Partiendo de
  los pasos medidos de las redes independientes, el paso conjunto se predice a menos del 1 % en las dos
  GPU (antes, entre un 2 y un 9 % corto); el error propio del predictor en cada red se suma aparte. El
  término va dentro del cómputo (se esconde tras una E/S lenta), la sincronización de DDP usa los
  parámetros de la red completa, y con estrategias, precisiones o ZeRO-1 sin medir se deja fuera y se
  avisa (`inactive_modelled`, `notes`). Datos en `docs/research/datos/costes_elasticos_v100.csv`.
- **El predictor con una arquitectura nueva, XCiT**: 28 % optimista, como con Swin-T (§8).
- **Calibración de la V100 ampliada** a 224 y 384 px (19 puntos nuevos de VERODE,
  `logs/verode/benchmark/throughput_v100_18122026.csv`): el ajuste anterior los predijo con un 16,5 %
  de error, casi siempre pesimista. Recalibrado con los 52 puntos (`THROUGHPUT_FITS`, d = 32 ms), igual
  con los entrenamientos reales (13 %). Queda documentado lo que no arregla: en la V100 el coste de la
  atención crece con la resolución más que los FLOPs, y Swin sigue optimista
  ([`docs/performance_model.md`](docs/performance_model.md) §8).

### Corregido

- **Web: Runs y Dataset ya no se salen de la pantalla en el móvil** (119 px de más). Un texto para
  lectores de pantalla (`sr-only`, con `position: absolute`) en la cabecera de una tabla ancha se
  colocaba respecto a la página y no a su caja con desplazamiento; ahora toda caja con scroll
  horizontal (`.overflow-x-auto`) contiene su contenido absoluto.

## [1.12.0] - 2026-12-15

Modelos elásticos (primera fase), HistoEncoder como backbone, web con sistema visual propio,
reproducción de entrenamientos y visor por capas, y documentación pública al día.

### Añadido

- **[`CONTRIBUTING.md`](CONTRIBUTING.md) y [`CITATION.cff`](CITATION.cff)**, y un test que
  comprueba que los enlaces internos de la documentación existen y que la cita lleva la versión del
  proyecto.
- **Modelos elásticos, primera fase (MatViT)**: `matvit_{tiny,small,base}_patch16_224`, un ViT de
  timm con el FFN anidado (dff/8, dff/4, dff/2, dff; pesos de timm y mismos nombres de parámetros).
  En `train()` sortea un ancho por paso, el mismo en todos los bloques y en todos los *ranks* de DDP,
  con un contador guardado en el checkpoint y sin tocar el estado aleatorio global; en `eval()`
  usa el ancho completo (`set_width` lo fija). Las redes pequeñas reales se registran como
  `matvit_*.ffn12`/`.ffn25`/`.ffn50` y `extract_submodel` las saca de un elástico. `model_parallel`,
  `pipeline` y `fsdp` lo rechazan con un error claro. Apartado en
  [`docs/modelos/README.md`](docs/modelos/README.md).
- **El perfilador y `paravit estimate` aceptan cualquier backbone registrado**
  (`histoencoder_prostate_s`, `matvit_small_patch16_224.ffn25`…), sin descargar pesos. Los números de
  los modelos de timm no cambian.
- **`eval.py --ffn-width`** (repetible o `all`): evalúa un checkpoint elástico a cada ancho del FFN y
  etiqueta los ficheros (`ffn25_test_preds_<sello>.npz`) para no pisar el test normal.
- **`predict_joint_training`** (`src/performance_model.py`): tiempo por época del entrenamiento
  conjunto de un modelo anidado, `Σ p_i · t_i`, y su memoria (la del modelo completo). **Hipótesis
  sin medir**, [§10](docs/performance_model.md#10-entrenamiento-conjunto-de-un-modelo-anidado-15-18122026).
- **`scripts/elastic_cost_study.py`**: mide paso de entrenamiento, VRAM y potencia de cada ancho
  (independiente, elástico fijo y elástico con reparto exacto de anchos) y los compara con el predictor
  en un CSV que se escribe fila a fila y se amplía entre tandas; calentamiento y medida con duración
  mínima y pasadas en orden alterno.
- `paravit eval --ffn-width`; `paravit benchmark` mide un elástico a ancho completo; el perfilador
  solo construye backbones registrados de timm (no I-JEPA ni `hf:`).
- **HistoEncoder como backbone registrado** (`histoencoder_prostate_s` y `_m`): el modelo de base
  de patología de próstata de Pohjonen et al. (J. Pathol. Inform. 2026; XCiT-S/16 y XCiT-M/16,
  DINO con 48 M de teselas, Apache-2.0). Arquitectura de timm sin dependencias extra; los pesos se
  descargan con `torch.hub`, se verifican por SHA-256 y se cargan con `strict=True`. Pooling
  `cls`/`mean`, LLRD, sonda lineal y `single`/`ddp`; `model_parallel` lo rechaza. Config
  `configs/train_panda_histoencoder.yaml` y apartado en [`docs/modelos/README.md`](docs/modelos/README.md).
  Pendiente: entrenarlo en PANDA y compararlo con el ViT de ImageNet.
- **Web v2, reproducción de un entrenamiento** (pestaña Training, *Replay*; `GET
  /api/runs/{id}/replay`): las curvas, las muestras del monitor moviéndose por la matriz de
  confusión, el Grad-CAM y el perfil por bloques, época a época y con un solo reloj. Detalle en
  [`docs/web_v2.md`](docs/web_v2.md).
- **Web v2, visor por capas**: la radiografía enseña la imagen junto al mapa, una tira con todos los
  bloques que se puede reproducir, el paso de entrenamiento dibujado a escala y una matriz módulo ×
  bloque con la medida que se elija.

### Cambiado

- **README y documentación para quien visita el repositorio**: README nuevo (qué es, uso, web,
  resultados con su fuente, origen y resumen en inglés), índice de [`docs/`](docs/README.md)
  agrupado por lo que se busca, guías de entrada al día (seis estrategias, `paravit web`, todos los
  comandos) y el manual del panel de Streamlit en su propio documento
  (`docs/panel_streamlit.md`).
- **Web v2, sistema visual "Lámina"**: tinta sobre blanco, filetes en lugar de cajas, Archivo en
  lugar de Geist y el color reservado para los datos. Desaparecen el violeta, las píldoras y la pila
  isométrica. Reglas en [`docs/web_v2.md`](docs/web_v2.md), "Sistema visual".
- **Web v2**: bloques y cabezas de atención se numeran desde uno en todas las páginas (antes unas
  empezaban en cero y otras en uno).

### Corregido

- **Web v2, cabeceras que tapaban filas**: en las tablas con desplazamiento horizontal (Comparar,
  Errores, Predictor, Radiografía…) la cabecera fija bajaba la altura de la barra principal y
  ocultaba las primeras filas; en Comparar podía esconder un run entero.
- **Test intermitente de DDP con ZeRO-1 y compresión** (`tests/integration/test_ddp_zero_comm_hook.py`):
  a veces un proceso abortaba con SIGABRT ("terminate called without an active exception") porque
  objetos de DDP y ZeRO con ciclos de referencias se destruían después de cerrar el grupo de
  procesos. Ahora se recolectan antes de `destroy_process_group`. Solo cambia el test.
- **Titular de Compare**: ya no compara tiempo ni energía entre máquinas distintas, entre un run con
  traza profunda y otro sin ella, ni con un run que no ha terminado.
- **Calibración en la web**: las barras ocupan su tramo de confianza (antes eran líneas finas).
- **Energía a partir de la potencia muestreada** (web v2, panel clásico e informe): los tramos sin
  muestras ya no cuentan. Cuando el proceso escribe un checkpoint en un disco lento, el muestreador se
  para más de un minuto y la integral unía los dos extremos con una rampa inventada: en el run
  `29112026_223539` daba 189.9 Wh y ahora 151.5 (el trainer midió 147.9 en las épocas). La web dice
  cuánto tiempo falta y corta ahí las curvas.
- **Web v2**: un `.npz` a medio escribir ya no da un error 500; el tono de la tabla de módulos no se
  satura por un solo módulo lento; y los ejes en español separan los miles como el resto de la página.
- **Grad-CAM del monitor en XCiT y CaiT** (también HistoEncoder): no se guardaba ningún mapa, porque
  se quitaba un token de clase que los bloques de parches de estas redes no llevan. Los runs ya
  hechos siguen sin mapas.
- **Dentro del modelo con redes sin especificación formal** (XCiT): la figura sitúa los bloques en su
  etapa, omite `Dropout` e `Identity` y usa filetes en lugar de cajas.
- **Los tests usan siempre la CPU**, también en una máquina con GPU (`tests/conftest.py`): antes
  competían con el entrenamiento en marcha.

## [1.11.0] - 2026-12-14

### Añadido

- **Memoria de ZeRO-1 en el predictor**: `paravit estimate --strategy ddp --zero1` (y `zero1=True`
  en `predict`, `optimizer_shards` en `estimate_vram_gb`, `fits_in_memory` y `max_batch`) reparte
  entre las GPU los 8 B por parámetro del estado de Adam: el pico por GPU baja `(1 − 1/N) · 8 B · P`.
  Es de primeros principios, sin constantes ajustadas, y acierta dentro del ±0,5 % en las cuatro
  medidas de 2 × T4 (ViT-B y ViT-L, fuera de muestra;
  [`docs/performance_model.md`](docs/performance_model.md) §3.2). La página Launch lee
  `distributed.zero_optimizer` de la config para la memoria. El tiempo de ZeRO-1 (+6-9 % medido en
  una sola máquina) no se modela y la validación del tiempo sigue excluyendo esos runs. Con otra
  estrategia distinta de `ddp`, `--zero1` se rechaza.
- **Kernel de Kaggle `kaggle/estrategias_t4`** (2 × T4, DermaMNIST descargado de Zenodo, AMP): ViT-B
  con el mismo lote global (64) y todas las estrategias (una T4, DDP, DDP + ZeRO-1, DDP con
  compresión fp16 y PowerSGD, FSDP2 como ZeRO-3 y ZeRO-2, pipeline), y ViT-L con 16-32 imágenes
  por GPU con DDP, ZeRO-1 y FSDP2 para ver cuáles se quedan sin memoria; `summary.csv` con tiempo
  por época, imágenes/s, memoria máxima de GPU, AUC y OOM ([`kaggle/README.md`](kaggle/README.md)).
- **Resultados de las estrategias en 2 × T4** ([`docs/estrategias_t4.md`](docs/estrategias_t4.md),
  datos en `docs/research/datos/estrategias_t4_kaggle.csv` y logs en `logs/kaggle/medmnist_derma/`):
  con ViT-B, DDP da 1,80× sobre una T4 y sigue siendo lo más rápido; ZeRO-1, ZeRO-2 y ZeRO-3 ahorran
  un 9, 13 y 20 % de memoria a cambio de un 5-9 % de tiempo; comprimir el gradiente no gana nada a
  4 GB/s (PowerSGD es un 8 % más lento); el pipeline con 4 micro-lotes da 1,63×, lo que predice la
  burbuja de GPipe (1,60×). Con ViT-L, FSDP ahorra 2,8 GB por GPU y empata con DDP a partir de lote
  48. El ahorro de ZeRO-1 coincide con `(1−1/N)·8 B·P` en los cuatro casos (±0,5 %); FSDP sigue sin
  modelarse. Ningún run se quedó sin memoria.

- **Estrategia `fsdp` (alias `fsdp2`)**: FSDP2 (`torch.distributed.fsdp.fully_shard`, torch >= 2.6;
  `src/training/fsdp_trainer.py`). Se lanza con `torchrun` como `ddp` (mismos loaders). El builder
  envuelve cada bloque del cuerpo (`xray.block_modules`) y después la raíz, **antes** de construir
  el optimizador LLRD (mismos grupos que con DDP). `fsdp.reshard_after_forward: true` (por omisión)
  es ZeRO-3; `false`, ZeRO-2. AMP fp16 con el `GradScaler` de siempre (con gradientes DTensor su
  `found_inf` es global: probado) y `clip_grad_norm_` da la norma global, que se lee como `float`
  en todos los ranks. `best.pt`/`last.pt` son `state_dict` completos y normales (se abren con
  `eval`/`predict`), reunidos en el rank 0 con `torch.distributed.checkpoint.state_dict`;
  `--resume` restaura también el optimizador. Con torch < 2.6 falla al arrancar diciendo la versión
  mínima y la encontrada (el mínimo realmente soportado es el de `pyproject`, torch >= 2.11). Los pesos iniciales y los buffers se difunden desde el rank 0 y `--resume` carga en CPU. `--monitor`, `--xray`, `--inspect` y `--trace deep` no están disponibles (leen pesos o
  hacen forwards solo en el rank 0). `paravit estimate --strategy fsdp` dice que aún no está
  modelado, sin inventar cifras. Config de ejemplo: `configs/train_fsdp_kaggle.yaml`.
- **Opciones de DDP: ZeRO-1 y compresión del gradiente** (`src/training/ddp_options.py`, solo con
  `--strategy ddp`). `distributed.zero_optimizer: true` envuelve el optimizador (grupos del LLRD
  incluidos) en `ZeroRedundancyOptimizer`: cada rank guarda solo su parte del estado de AdamW;
  `last.pt` y `best.pt` consolidan el estado completo en el rank 0 y `--resume` funciona.
  `distributed.comm_hook: none | fp16 | powersgd` (con `powersgd_rank`, por omisión 2, y
  `powersgd_warmup_steps`, por omisión 100) registra el hook de compresión en el all-reduce;
  `bf16` se rechaza (la T4 no lo soporta bien en NCCL). El validador rechaza estas claves con
  otra estrategia; la línea `Configuración:` añade `zero=1`, `comm_hook=...` solo si no son los
  valores por omisión, y la configuración completa ya queda en el manifiesto y en `run_start`.
  Los runs `ddp` con ZeRO o compresión no se mezclan con el DDP simple en las validaciones del
  predictor (se etiquetan por `zero=`/`comm_hook=` de la línea `Configuración:` y se dejan sin
  predicción). PowerSGD con AMP descarta su memoria si el resultado de un bucket no es finito (sin colectivas extra); el `update_ratio` del monitor de capas con ZeRO se calcula solo con los parámetros del rank; ZeRO coloca
  el modelo en el dispositivo antes de envolver el optimizador (en GPU consolidaba tensores CPU).
- **Memoria máxima de GPU por época:** `epoch_end.train` lleva `gpu_peak_alloc_mb` y
  `gpu_peak_reserved_mb` (y, en `model_parallel`/`pipeline`, las listas `*_per_device`); no
  aparecen en CPU ([`docs/eventos.md`](docs/eventos.md)). Campos opcionales: el esquema no cambia.
- **El modelo de tres términos, bloque a bloque** ([`docs/performance_model.md`](docs/performance_model.md), §9;
  idea 4.3 de la comparativa): `scripts/block_time_study.py` cruza los tiempos por bloque de la
  radiografía con `a·F + b·A` de cada bloque (`src.model_profile.block_costs`, análisis puro en
  `src/analysis/block_time.py`). En la RTX 3060 Ti a 224 px: la suma de los bloques de ViT y DeiT,
  entre −10 % y +7 %; el paso entero, con un 6 % de error medio en nueve configuraciones (cinco
  son puntos del propio ajuste, así que no es una validación fuera de muestra). Swin-T se queda
  corto un 30 % por igual en todas sus etapas, lo que apunta a un coste por bloque que ni FLOPs ni
  bytes guardados ven; ResNet-50 y ConvNeXt-T rinden menos en las etapas de mapas 7×7. Contra el paso
  limpio del benchmark, la radiografía no alarga el paso (−6 a +4 %). No cambia ninguna constante.
  Datos en `docs/research/datos/` (`tiempo_bloques_3060ti.csv`, `tiempo_bloques_resumen_3060ti.csv`,
  `paso_limpio_3060ti.csv`) y los ocho runs nuevos en `logs/`. `block_costs` cae al núcleo de
  atención por defecto si flash no está disponible y falla si un bloque no tiene FLOPs.

### Cambiado

- **Web v2: navegación cómoda** (`feat/web-navegacion`; reglas en
  [`docs/web_v2.md`](docs/web_v2.md), "Reglas de navegación"). La barra principal y la cabecera del
  run quedan fijas (*sticky*) y publican su altura como `--sticky-top`, que usan las cabeceras de
  tabla, los paneles fijos y el `scroll-margin-top` de las anclas; bajo `sm` no se fijan. Política
  de scroll en el layout (`useScrollRestoration`): ruta nueva arriba o en su `#ancla`, atrás y
  adelante restauran la posición guardada (esperando a que la página crezca, hasta 2 s o hasta que
  el lector haga scroll), y los cambios de la query que son estado de la vista no mueven nada (el
  cambio de modo de Inside sigue subiendo). Runs sin doble scroll: la tabla va en la página con la
  cabecera y los filtros fijos, y "Mejor por dataset" son fichas compactas plegables (se recuerda
  en `localStorage`). El panel "Before launching" de Launch ya cabe en pantalla (lo que pasó, el
  comando y el coste de registrar, plegados bajo el botón) y deja de ser fijo si no cabe. Sin cajas
  con scroll propio para contenido corto: tablas largas con "Mostrar todo". Visor del log con
  ajuste de línea (por omisión), buscador con anterior, siguiente y recuento, saltos al principio,
  al final y entre avisos o errores, y altura según la pantalla. Menos aire vertical (títulos y
  secciones más pequeños, sin el título duplicado de Overview) y barra "En esta página" con anclas
  en Overview y Dataset. El buscador del log marca las coincidencias sin quitar líneas; el filtro
  de antes es la casilla "Solo las líneas que coinciden".
- **ZeRO-1: una sola consolidación del optimizador por época.** `best.pt` y `last.pt` de la misma
  época comparten la reunión del estado en el rank 0 (el optimizador no avanza entre los dos
  guardados; la clave es una versión del estado que suben `train_epoch` y `load_checkpoint`, no el
  número de época, que se repite entre dos `fit`). En 2 × T4 esa reunión cuesta unos 35 s con ViT-B y 2 min con ViT-L y se hacía dos
  veces en cada época que mejora ([`docs/estrategias_t4.md`](docs/estrategias_t4.md), §4).

### Documentación

- La radiografía en `docs/arquitectura.md` (dónde se engancha la muestra y el paso) y en el mapa
  del código de `AGENTS.md`; el roadmap dice qué runs abrir para verla.

## [1.10.0] - 2026-12-08

### Añadido

- **Radiografía de un run: captura** ([`docs/diseno_radiografia.md`](docs/diseno_radiografia.md),
  `src/training/xray.py`). Con `--xray` o `monitor.xray.enabled` (implica el monitor), cada época
  inspeccionada deja `xray_<EEE>.npz` (una muestra del panel de Grad-CAM bloque a bloque: norma y
  cambio de cada token, atención por cabeza recalculada desde `qkv` imagen a imagen, *rollout* de
  Abnar y Zuidema y filas de atención por parche de consulta) y `step_<EEE>.npz` (un paso de
  entrenamiento módulo a módulo: estadísticos, histograma, neuronas apagadas, RMS de gradiente,
  pesos y tiempos medidos con `torch.cuda.Event`, por módulo y por bloque), más el evento `xray`.
  No cambia el entrenamiento (test de pesos idénticos), no usa números aleatorios y un fallo la
  desactiva con un aviso. `--xray` también en `paravit train`, `--detach` y `JobSpec.xray`. La web
  llega en otro PR.
  Tras la revisión: con `--resume` los ficheros usan la época notificada, `--xray` implica
  `monitor.enabled` en la configuración efectiva (las alertas por batch siguen activas), con
  micro-lotes se mide el primero, el paso evita los batches del monitor de arquitectura, `units_off`
  decide el eje de canales por módulo (ConvNeXt), la atención se calcula en float32 sin autocast y
  los eventos se leen tras una sincronización explícita. `step_<EEE>.npz` añade `overhead_ms`, el
  coste de la propia medida dentro de `step_ms`; la API lo expone (y `outside_ms` ya lo descuenta) y
  la web lo separa del tiempo fuera de los módulos.
- **Modo *X-ray* (Radiografía) en *Inside the model*** ([`docs/web_v2.md`](docs/web_v2.md),
  [`docs/diseno_radiografia.md`](docs/diseno_radiografia.md)): API y web de la radiografía de un run.
  Cuatro rutas sin torch (`/xray`, `/xray/sample`, `/xray/attention`, `/xray/step`) que leen los
  `xray_*.npz` y `step_*.npz` con NumPy (validación de época, muestra, bloque y cabeza con 404 claros,
  floats a tres cifras significativas, caché por versión del fichero) y `has_xray` en el detalle del
  run. La página añade el tercer modo (`?mode=xray`, con `epoch`, `sample`, `block`, `head`, `layer`):
  una imagen bloque a bloque con mapa de energía de tokens, reescritura por bloque, atención por
  cabeza o rollout (escala fija a lo largo de los bloques), reproducción solo al pulsar y respetando
  *reduced motion*, rejilla de cabezas y adónde mira un patch; y un paso módulo a módulo con tiempo de
  forward y backward por bloque, el tiempo fuera de los módulos, la pila plegable con histogramas y la
  ficha de cada módulo, diciendo siempre qué reloj se usó. Fixture sintético del contrato en
  `tests/fixtures/make_xray_run.py`.
- **Sobrecoste medido de la radiografía** ([`docs/inspeccion.md`](docs/inspeccion.md), inventario):
  en la RTX 3060 Ti con DermaMNIST, `--xray` sobre `--monitor` alarga la época un 0,5 % en ViT-Ti
  (fp32, lote 128) y un 0,2 % en ViT-B/16 (AMP, lote 32), lo mismo que tarda la captura al final de
  la época (0,07 s y 0,12 s); unos 0,5 MB o 2 MB por época en disco y la misma AUC con y sin ella.
  Datos en `docs/research/datos/sobrecoste_radiografia.csv` y los ocho runs en `logs/`.
- **`paravit health RUN [--json]`** ([`docs/guia_de_uso.md`](docs/guia_de_uso.md)): informe de salud de
  un run en texto llano o JSON estable, pensado para la terminal, el clúster por SSH y agentes de
  código. Da el estado (terminado, en curso, sin actividad o fallido), el veredicto, la mejor época y
  la métrica principal del dataset y las alertas agrupadas por código (recuento y primera época), cada
  una con el dato que la prueba (valor frente a umbral) y dónde verla (página de la web y comando
  `jq` sobre el evento). Código de salida 0 correcto, 1 si no encuentra el run, 3 si lanzó una alerta
  `critical` y 4 si falló (el 2 queda para los errores de uso de Typer). No reimplementa reglas (usa `RunStore`, el veredicto y los eventos `alert`) y no importa
  torch. Sin eventos no hay alertas y lo dice. Idea 4.1 de la comparativa con tvis y Deepkit.
- **Coste medido del monitor y del modo deep en Launch** ([`docs/web_v2.md`](docs/web_v2.md)): con el
  monitor o `--trace deep` activos, "Antes de lanzar" muestra lo **medido** en runs anteriores del
  mismo modelo (si no, de su familia; si no, de otros modelos, y lo dice): los segundos de una captura
  del monitor frente a la duración de la época y cuántas veces más dura una época con el modo deep que
  en runs iguales sin él (mismo batch, imágenes, resolución y monitor; sin pareja así, no hay cifra), con enlaces a los runs de donde sale. Junto a ello, la medida controlada de
  `docs/inspeccion.md` (+9 % el monitor, ×3,0 el modo deep). Sin runs comparables, lo dice: nunca una
  predicción. Lógica pura en `src/analysis/inspection_cost.py`; `POST /api/launch/check` devuelve el
  campo nuevo `overhead`. Idea 4.6 de la comparativa.

- **`git_dirty` en el run** (idea 4.4 de la [comparativa](docs/research/comparativa_tvis_deepkit.md)):
  `env.git_dirty` del `run_start` y del manifiesto dice si había cambios sin commitear en el código
  (`src`, `scripts`, `configs`, `paravit.py`, `pyproject.toml`, `uv.lock`, `frontend/src`) al empezar:
  `git --no-optional-locks status --porcelain --untracked-files=no`, *timeout* de 5 s, solo rank 0;
  `null` sin git; no aparece en los runs antiguos, sin cambiar la versión del esquema. La API lo
  expone en `RunDetail` (`git_commit`, `git_dirty`) y la ficha del run muestra "Code" con el commit y
  "with uncommitted changes" solo si el run lo dice.
- **Compare: qué cambió** (idea 4.2, web v2): sección con solo lo que difiere entre los runs
  comparados, en configuración (manifiesto aplanado a claves `a.b.c`, o la línea `Configuración:` en
  los runs antiguos) y entorno (GPU, número de GPU, Python, torch, timm, commit y `git_dirty`). Los
  valores iguales se ocultan con un contador y se pueden ver. Distingue "default" (clave ausente en
  una configuración completa, de un manifiesto `training` o `events`: el run usó el valor por
  defecto del código; `data.name` se rellena con el dataset por defecto del código, `src.machine.DEFAULT_DATASET`, igual al del registro) de "not
  recorded" (el run no guardó el dato, p. ej. un manifiesto reconstruido del log); los ajustes que
  registró un solo run no cuentan como iguales y las rutas (dependen del equipo) van en un grupo
  plegado. Lógica pura en `src/analysis/config_diff.py`, `CompareView.diff` en la API.
- **Comparativa con tvis y Deepkit** ([`docs/research/comparativa_tvis_deepkit.md`](docs/research/comparativa_tvis_deepkit.md)):
  qué es cada proyecto (licencia y estado comprobados en su código), tabla por capacidades, en qué se
  diferencia ParaViT-Lab, ideas priorizadas como inspiración (sin reutilizar código) y las descartadas.

### Cambiado

- **Radiografía más legible** (`frontend/`, vista `?mode=xray`). Selector de escala de color
  ("Escala común a todos los bloques" / "Escala de este mapa", ambas lineales; parámetro `scale` de
  la URL): la atención empieza con la escala de su propio mapa (de su mínimo a su máximo) y los
  mapas de tokens con la común; el *rollout* siempre con la suya y sin selector. La leyenda dice
  siempre el rango pintado. Las miniaturas de cabezas comparten la escala del máximo del bloque
  (se muestran solo en "Atención de una cabeza" o con un patch elegido). Las notas de la rejilla
  salen solo cuando aplican, y el porcentaje de atención al prefijo ya no se redondea a "0 %"
  (`<0.1%`, o un decimal por debajo del 1 %).

### Corregido

- **Dos fallos intermitentes de la CI con causa real.** (1) Al terminar un entrenamiento
  distribuido, `launch.py` destruía el grupo de procesos sin esperar a los demás ranks; con gloo,
  destruirlo mientras otro rank aún tiene trabajo en curso puede abortar el proceso ("terminate
  called without an active exception", visto en `test_grad_accum_ddp`). Ahora hay un `barrier`
  antes, también en ese test. (2) `jobs.runner.status` podía ver un job terminado (`exit.json` se
  escribe justo antes de salir) sin recoger su proceso, que quedaba en el registro hasta la
  siguiente consulta; ahora espera hasta 0,5 s a que termine. Test determinista de la carrera.
- **Runs "en curso" en un clon recién hecho:** un run que solo tiene log contaba como en curso si
  su log se había modificado en los últimos 3 minutos, y clonar o copiar el repositorio da a todos
  los logs una fecha nueva. Si el log ya dice `Entrenamiento completado`, el run está terminado
  (`finished_log_state` en `src/web/run_status.py`).
- **Hallazgos menores de la auditoría de la web v2** (#348). (1) *Hardware*: `RunDetail.devices` son
  las GPU visibles del rank 0, no las usadas; el detalle añade `gpus_used` (world size, `single` = 1,
  mismo criterio que `gpu_count`) y la fila *Hardware* lo dice cuando no cuadra ("1 used of the
  visible 2 × Tesla T4") o no se puede saber ("(visible GPUs)"); el batch por GPU usa también
  `gpus_used`. (2) El test del run deep real (que se salta sin `events_*.jsonl`) tiene ahora un
  equivalente sintético que corre en la CI. (3) *Veredicto*: la época que cita el texto y el sombreado de la pérdida
  (`loss_rise_from`) ya no son "época de la alerta menos el umbral" a secas, sino la que sigue al
  último valor dentro del 5 % del mínimo (el ruido de `val_loss` en PANDA es del 3-7 %), si es
  anterior, buscando solo desde la alerta de overfitting anterior; así el sombreado empieza donde
  la pérdida deja el mínimo (ViT-B del 29/11: de la época 9 a la 6). El nivel (serious o info)
  sigue contando desde el umbral: ningún run cambia de nivel. Cambian 12 de los 186 runs. Además,
  `gpu_count` reconoce la carpeta `ddp_hetero` (1 GPU) y el batch por GPU solo se reparte en `ddp`.
- **Benchmark con cabezas auxiliares (#324):** `BenchmarkChecker` construye la tarea con la config
  completa (`make_task(config)`) y el modelo con `head_outputs`, como `eval.py`, y los objetivos
  sintéticos de `MultiClassTask.random_targets` añaden una columna one-hot por cada cabeza auxiliar.
  Antes, con `data.aux_gleason` el estudio de convergencia fallaba por forma de la pérdida.

## [1.9.0] - 2026-12-08

### Añadido

- **Dentro del modelo, recorrido y banco de trabajo** (web v2, [`docs/web_v2.md`](docs/web_v2.md)):
  la pestaña abre en un recorrido guiado. La red real del run (leída de la tabla de arquitectura,
  por posición de columna para que valga en los dos idiomas) queda fija en un panel oscuro y seis
  pasos con scroll iluminan la parte que explican con lo que midió el monitor: rejilla real de
  patches sobre una imagen, escala de activaciones con el bloque que más se alejó y su pico, tamaño
  del paso frente al LLRD, entropía de atención por cabeza, Grad-CAM de la primera época frente a la
  elegida y avisos por época. Los pasos sin datos no aparecen. El banco de trabajo enlaza métrica,
  época y bloque (en la URL, enlazable): columna de la red con una línea por bloque a su escala,
  ficha del bloque con todas sus medidas frente a la época 1 y sus cabezas, rejilla bloque x época
  que se puede pulsar y avisos de la época; debajo siguen todas las vistas. `?tab=` abre el banco.
  Lógica pura en `lib/insideTour.ts`; animación solo con `motion-safe` (respeta *reduced motion*).
- **Paridad de *Inside the model* con Streamlit en la web v2** ([`docs/web_v2.md`](docs/web_v2.md)):
  tres pestañas nuevas. *Embeddings* (`GET /api/runs/{id}/embeddings?epoch=&method=pca|umap`):
  dispersión 2D con la misma proyección que Streamlit, color por clase real, predicha o acierto,
  selector de época y aviso de que cada época usa sus propios ejes; UMAP cae a PCA (y lo dice) si
  `umap-learn` no está. *Dynamics* (`GET /api/runs/{id}/dynamics`): cartografía de datos de
  Swayamdipta et al. (2020) con confianza, variabilidad, fracción de épocas acertadas y región por
  muestra, recuentos, lista de muestras de una región con miniatura (las "hard" explicadas como
  candidatas a etiqueta errónea) y barras de cambios entre épocas; con menos de dos épocas dice qué
  hace falta. *Grad-CAM over time* (`GET /api/runs/{id}/cases/{k}/evolution`): tira de hasta ocho
  épocas del caso elegido, cada mapa con la clase que explica. Lógica en `src/api/monitor_views.py`
  (reutiliza `src/analysis` y `src/web/inspector_data.py`, sin torch) y `lib/monitorCharts.ts`.

### Cambiado

- **Dependencias del frontend:** `minimatch` 11.0.10 (PR #371, actualización de seguridad de
  Dependabot, que entró en `main` y se trae a `develop`). `AGENTS.md` anota que estos PR se abren
  contra `main` y hay que cambiarles la base.
- **Métrica principal fija por dataset en la web v2:** `DatasetCard.primary_metric` en
  `src/data/cards.py` (QWK en PANDA, SICAPv2 y Arvaniti; F1 macro en BigEarthNet; AUC en MedMNIST),
  sin tocar `DatasetSpec` ni la selección de la mejor época. "Mejor por dataset"
  (`GET /api/runs/best`) y los mejores runs de la página Dataset comparan todos los runs terminados
  que registraron esa métrica con su mejor valor de validación, aunque el run eligiera su mejor época
  con otra; el test solo se muestra si es el de esa misma época. Los runs que no la registraron
  quedan fuera y se cuentan (`n_without_metric`). Las respuestas dicen cuál es la métrica y que es la
  principal (`primary`); las tarjetas y la página Dataset la nombran. Sin métrica en la ficha se
  mantiene la regla de la más usada, que también se aplica si ningún run del dataset registró la
  métrica de su ficha (`primary=false`, `missing_metric`, y la web lo indica).

## [1.8.0] - 2026-12-06

### Añadido

- **Página Dataset de la web v2** (fase 6b, solo lectura; [`docs/web_v2.md`](docs/web_v2.md)): índice
  `/datasets` con un panel por dataset registrado (también los que no tienen runs o datos en la
  máquina) y página `/datasets/:name` con titular, ficha (tarea, métrica, pérdida, hospitales,
  entrada, licencia, fuente, si está en esta máquina), distribución de clases por partición con su
  procedencia siempre dicha (contada en los ficheros locales, del monitor de un run o cifras de
  referencia aproximadas) y lectura del desequilibrio, un ejemplo por clase (JPEG pequeño servido
  por `GET /api/datasets/{name}/classes/{k}/image`, con validación estricta del nombre y del
  índice) y los mejores runs con enlaces a Compare y a Runs filtrado (`/runs?dataset=`). Entra en
  la barra superior y en la paleta Ctrl+K (páginas y cada dataset). API: `GET /api/datasets`,
  `GET /api/datasets/{name}`; el registro lo lee un proceso hijo (`profile_worker catalog`) para
  que la API siga sin importar torch. La importación de runs queda fuera (escribe en `logs/`).
- `src/data/cards.py` (licencia, fuente y tamaños de referencia de cada dataset, sin torch),
  `src/web/dataset_local.py` (recuentos y ejemplos desde los ficheros de la máquina),
  `class_gallery_index` (parte pura de la galería de Streamlit, que la sigue usando igual),
  `data_paths.dataset_location` y la entrada `data_roots.medmnist` también para `medmnist_*`.
- **Página Launch de la web v2** ([`docs/web_v2.md`](docs/web_v2.md), «Rutas que escriben»): formulario
  por pasos (qué entrenar, dónde con tarjetas de GPU, cómo, qué registrar), columna «Antes de
  lanzar» con estimación del predictor, checks del preflight y comando copiable, vista del job en
  directo (`/launch/jobs/<id>`, cola de la salida, enlace al run, parar con confirmación) y lista
  de jobs recientes. API nueva: `GET /api/launch/options`, `POST /api/launch/check`,
  `POST /api/launch`, `GET /api/jobs[/{id}]` y `POST /api/jobs/{id}/stop`; primeras rutas que
  escriben, con una guardia común (cabecera propia, `Content-Type` JSON, `Origin`,
  `Sec-Fetch-Site`, idempotencia, revalidación en el servidor). `paravit web --read-only` impide
  lanzar y parar; un token de escritura (cookie que pone el enlace que imprime `paravit web`;
  `--no-token` lo quita) protege frente a otros usuarios de la máquina; límite real del cuerpo (413). Tests de cada rechazo (`test_api_launch.py`) y del frontend.

- **Web v2: bloque superior de Runs y paleta de órdenes (Ctrl+K)** ([`docs/web_v2.md`](docs/web_v2.md)).
  Antes de la tabla, "En curso" (runs `running` con su época de las planificadas, el tiempo
  transcurrido y una estimación lineal del total, con enlace al run en directo; la lista se refresca
  cada 5 s mientras haya alguno y el bloque desaparece si no hay) y "Mejor por dataset" (mayor
  `best_val` de la métrica del dataset, con modelo, fecha y enlaces al run y a Compare). Nuevo
  `GET /api/runs/best` (`src/api/best.py`, puro, sobre las filas de la tabla: la misma cifra que la
  columna "Best val"; compiten los runs terminados de la métrica más usada del dataset). La tabla
  muestra el modelo y el dataset con nombre legible (`lib/names.ts`, el id en el `title`) y el filtro
  busca por id y por nombre. La paleta (`Ctrl+K`, `Cmd+K` en Mac y botón en la barra superior) busca
  runs (modelo, dataset, fecha, id), páginas, pestañas del run actual y acciones (comparar el run,
  cambiar de idioma o de tema), con coincidencia difusa propia (`lib/palette.ts`), teclado completo,
  foco atrapado y `role="dialog"`; respeta `prefers-reduced-motion`. Textos en inglés y español.

- **Idiomas de la web v2, parte 2 (servidor)** ([`docs/web_idiomas.md`](docs/web_idiomas.md)): la API
  responde en el idioma de la cabecera `X-Paravit-Lang` (`en` por omisión, `es`). Nuevo
  `src/i18n.py` (`ContextVar`, `tr()`, formatos con espacio fino en los miles y "20 %") y
  middleware en `src/api/app.py`. Se traducen veredictos, resúmenes de run, notas, alertas, estados,
  motivos de "no disponible", Compare (`CompareColumn.label`), Predictor (filas de fórmulas, notas,
  errores de parámetros), mapas de capas, lectura de Errors y 404. Las cachés de texto incluyen el
  idioma. `VerdictOut.loss_rise_from` da la época desde la que sube la pérdida de validación y
  `lossShadeFrom` deja de leerla de la frase. Corregido el texto del mapa por épocas (decía rojo y
  azul; la paleta es violeta y naranja). Prueba de barrido en español (`test_api_lang.py`).

- **Investigación de visualización del modelo por dentro**
  ([`docs/research/visualizacion_modelo.md`](docs/research/visualizacion_modelo.md)): referencias
  (LLM Visualization, Transformer Explainer, Netron, Distill, AttentionViz) y webs de producto con
  scroll, librerías de animación y gráficos con peso medido y prueba de la CSP actual, y cinco
  ideas ordenadas para *Inside the model* con los datos reales que usan.
- **Idiomas de la web v2, parte 1 (frontend)** ([`docs/web_idiomas.md`](docs/web_idiomas.md)): selector
  "English" / "Español" en la barra superior, junto al del tema; el idioma se guarda en
  `localStorage` (`paravit-lang`), `?lang=es` lo fuerza y `<html lang>` lo sigue. Todos los textos
  del cliente (Runs, Run con sus cinco pestañas, Compare y Predictor: títulos, ejes, leyendas,
  tablas, `aria-label` y mensajes de error) salen de `frontend/src/i18n/` (`en.ts` fuente, `es.ts`
  con el mismo tipo, 1066 claves). `lib/format.ts` da el formato de números (punto decimal y
  espacio fino en los miles en español). El cliente manda `X-Paravit-Lang` en cada petición y
  cambiar de idioma invalida las consultas. Tests de claves, parámetros, formato, selector y de
  cada página en español sin textos sin traducir. Las frases que construye el servidor siguen en
  inglés hasta la parte 2.
- **Pestaña Errors de la página Run de la web v2** (fase 3b de [`docs/web_v2.md`](docs/web_v2.md)),
  "Where and how does it go wrong?": ocho vistas en un segmentado (Confusion, Per class, ROC and PR,
  Calibration, Operating point, Subgroups, Misclassified, Samples; las que no tienen datos van al
  final, atenuadas, con la frase que dice qué las produce), selector de época y de fuente
  validación/test, todo en la URL. Cada vista dice con qué época, fuente, datos y umbral se calculó,
  se adapta a la tarea (ordinal, multiclase, binaria, multilabel) y trae tabla y CSV por gráfica. API
  nueva `src/api/errors.py` bajo `/api/runs/{id}/errors` (miniaturas de cualquier muestra del
  monitor sin tomar rutas de la URL). Cifras comprobadas contra los datos crudos y los CSV de
  Streamlit en PANDA, MedMNIST (con test) y BigEarthNet. Los runs sin monitor que guardaron los CSV
  de `--layers confusion` (muchos de la entrega) muestran Confusion y Per class desde esos CSV, con
  la matriz en porcentaje de la clase real y una línea que dice de dónde sale y con qué regla de
  decisión; el F1 coincide exactamente con el CSV en PathMNIST, ChestMNIST y BigEarthNet.
- **Página Predictor de la web v2** (fase 6a del plan de [`docs/web_v2.md`](docs/web_v2.md)):
  `/predictor` responde al instante para una configuración (modelo, GPU, estrategia, nº de GPUs,
  precisión, lote, resolución, dataset y épocas): tiempo por época y total, memoria por GPU y si
  cabe, energía, desglose de las fórmulas y el error que ha tenido el predictor en esa GPU. Un solo
  control segmentado con las vistas Formulas, Quality (calibración *in-sample* frente a validación
  *out-of-sample*), Scaling and cost, Benchmark y Against real runs; todo el estado vive en la URL.
  Un run gana el enlace "Predict this configuration" (abre el Predictor con su configuración) y el
  Predictor enlaza a los runs reales con esa configuración. API nueva: `GET /api/predictor/{options,
  estimate,quality,scaling,benchmarks,runs}` y `GET /api/runs/{id}/prediction`
  (`src/api/predictor.py`, `predictor_routes.py`). La API sigue sin torch: los modelos fuera de la
  tabla se perfilan en un proceso hijo y se guardan en caché. La lógica común con Streamlit sale a
  `src/web/predictor_tables.py` y `src/web/run_prediction.py` sin cambiar lo que muestra Streamlit.
- **Página Compare de la web v2** (fase 4 del plan de [`docs/web_v2.md`](docs/web_v2.md)): un dataset
  cada vez y hasta 12 runs; veredicto de una frase, tabla de valores finales con el mejor de cada
  columna y "Hide identical columns" activado, métricas en la mejor época con diferencia frente a un
  run de referencia, curvas superpuestas (banda de una desviación para las semillas agregadas),
  speedup y eficiencia (con la predicción del benchmark y el escalado), energía y F1 por clase. La
  selección entera viaja en la URL (`/compare?runs=a,b&dataset=…&ref=…&agg=0&base=…`); Runs gana
  casillas y un botón "Compare", y "Compare" entra en la barra superior. Cada gráfica trae su tabla
  y un botón para bajar sus datos en CSV. API nueva: `GET /api/compare` y `GET /api/compare/speedup`
  (`src/api/compare.py`; los ids se validan contra el registro). La lógica se comparte con
  Streamlit: sale de la pestaña a módulos puros `src/web/compare_summary.py`,
  `compare_speedup.py` y `compare_perclass.py` (y los helpers del *bootstrap* a
  `compare_headline.py`), sin cambiar lo que muestra Streamlit.
- **Web v2: pestañas Training y Log de la página Run y refresco en directo** (fase 3a,
  [`docs/web_v2.md`](docs/web_v2.md)). *Training* (`/runs/:id/training`, "How did training go?"):
  un segmentado con *Curves* (pérdidas, todas las métricas de validación con la mejor época
  marcada, línea del test y LR si la tabla de épocas lo tiene), *Pace* (segundos y muestras por
  segundo por época y por lote, espera del DataLoader con su diagnóstico) y *System* (GPU,
  memoria, potencia y temperatura, y la máquina, de los eventos `system`); las vistas sin datos
  van al final atenuadas con la opción que las produce, y cada gráfica trae su tabla y un botón
  CSV que se genera en el navegador. *Log* (`/runs/:id/log`): todos los ajustes con filtro, el
  comando y el log con filtro de texto, líneas con anomalías y descarga. Con el run en marcha todas
  las pestañas se refrescan cada 5 s (`refetchInterval`, que se apaga al terminar) y la subbarra
  muestra "Live" con la época y el lote. API: `GET /api/runs/{id}/training`,
  `GET /api/runs/{id}/log?lines=` (cola de 5000 líneas como máximo, respeta
  `PARAVIT_WEB_MAX_BYTES`) y `RunDetail.live`; las respuestas de `/api/` llevan `Cache-Control:
  no-store`. Corrige que el resumen de un run se cacheaba solo por mtime (ahora también por
  tamaño). `src/web/log_anomalies.py` comparte con Streamlit qué líneas son anomalías. Tests de
  pytest (incluido uno que hace crecer los eventos entre dos llamadas) y de Vitest.

- **API de la web v2 para la página Run rediseñada** ([`docs/web_v2.md`](docs/web_v2.md)):
  `RunDetail.val_metrics` (todas las métricas `val_*` por época, la principal primero),
  `GET /api/runs/{id}/classes` (matriz de confusión, recall por clase, exactitud y `within_one`
  de la validación completa), `GET /api/runs/{id}/cases` (casos del panel de Grad-CAM con su
  predicción) y `GET /api/runs/{id}/cases/{k}/image` (imagen original o miniatura, con el mapa
  de Grad-CAM superpuesto con una LUT magma en NumPy). Resolver de imágenes de PANDA en
  `src/web/case_images.py` (orden de validación igual al de `PandaDataset`: por `image_id`).

- **Web v2: Overview completa del diseño H** (`frontend/`): banda de cifras con la mejora desde la
  época 1 (métrica principal; *within one grade* y *exact grade* si las clases son ordinales,
  *Accuracy* si no; AUC si no es la principal), sección *Case by case* (visor de los casos del panel
  de Grad-CAM con capa Tissue / Where it looks, probabilidades por clase y cuadrícula de miniaturas;
  abre el fallo más dudoso), *Grade by grade* / *Class by class* (ejemplo, recall y soporte por clase,
  matriz de confusión con texto calculado), pestaña de AUC en *How it learned* y nombres legibles
  ("ViT-B/16 on PANDA", `lib/names.ts`). *Run details* pasa a un resumen legible con los ajustes
  completos en un desplegable. API: `RunDetail.devices` (GPU del manifiesto, `env.devices`) y `val_metrics` desde los eventos `epoch_end` en los runs sin CSV (`--trace deep`); la banda se completa hasta 4 cifras con Precision, Recall, etc. Las
  secciones sin datos (sin monitor, multietiqueta) no se muestran. Tests de Vitest de la lógica pura
  y de las secciones, y de pytest para `devices`.

### Cambiado

- `own_origin` (guardia de las rutas que escriben) toma el esquema de la propia conexión en vez
  de un `http://` fijo: mismo resultado en 127.0.0.1 y sin el aviso S5332 de SonarCloud.
- La paleta Ctrl+K de la web v2 incluye la página Launch.
- Barra superior de la web v2 más compacta: el idioma se muestra como EN/ES y el tema con iconos
  (nombre completo en `aria-label`), para que quepa en una línea a 1360 px; los runs antiguos sin
  modelo registrado dicen "Model not recorded" en vez del nombre del dataset.
- **Web v2: sistema visual "H"** (aprobado el 04/12/2026, [`docs/web_v2.md`](docs/web_v2.md)): Geist
  auto-alojada en lugar de IBM Plex, tokens claros y oscuros nuevos, superficies redondeadas,
  controles en píldora y barra superior en lugar de la lateral. La página Run se divide en
  *Overview* (`/runs/:id`: cabecera, banda de cifras, curvas con punto de la mejor época y
  sombreado de la pérdida, bloque oscuro con la pila isométrica y el mapa de calor del RMS de
  activación por bloque, detalles) e *Inside the model* (`/runs/:id/inside`). La página Runs usa el
  mismo sistema. Tests de Vitest para el recorrido por bloque, el sombreado y las rutas.

### Seguridad

- **Web v2: refuerzos de la auditoría de la API** (incidencia #336, [`docs/web_v2.md`](docs/web_v2.md)):
  cabeceras `Content-Security-Policy` (con el hash del script de tema calculado de
  `frontend/dist/index.html` al arrancar), `X-Content-Type-Options`, `Referrer-Policy` y
  `X-Frame-Options` en todas las respuestas; comprobado en Chrome sin violaciones en Runs y en
  Run. Se quitan `/docs` y `/redoc` (Swagger desde un CDN sin SRI); `/openapi.json` se mantiene.
- Tope de tamaño al leer `events_*.jsonl` y `train_*.log` (`src/web/size_limit.py`, 1 GB, cambiable
  con `PARAVIT_WEB_MAX_BYTES`): el run se marca como demasiado grande para la web, también en
  Streamlit, en vez de leerse entero.

### Corregido

- `paravit estimate`: el titular da el tiempo por época y el total con entrenamiento más
  validación (desglosados), igual que la energía y la página Launch; antes el tiempo era solo de
  entrenamiento (#362). La tabla de la fórmula maestra pasa a llamarse "Train time / epoch".
- Un spec de arquitectura mal formado en los eventos ya no da un 500 en
  `/api/runs/{id}/architecture`: se degrada a `svg=null` con una nota.
- Dos runs con el mismo sello `DDMMYYYY_HHMMSS` en carpetas distintas ya no se pisan:
  `discover_runs` empareja los artefactos dentro de la carpeta de cada `train_*.log` y les da un
  `run_id` con sufijo de carpeta (`DDMMYYYY_HHMMSS-a1b2`); la tabla de runs lo avisa.

## [1.7.0] - 2026-12-03

### Añadido

- `docs/research/skills_terceros.md`: revisión de seguridad de once skills de terceros para Claude Code
  (diseño y seguridad), con la decisión de cuáles se usan y cómo.
- `docs/research/panda_soluciones_y_datasets.md`: ingredientes de las soluciones ganadoras de PANDA
  con fuentes abiertas (diapositivas de PND, documento del 2.º), qué es comparable con el test
  oculto de Kaggle, plan priorizado con costes y datasets externos de próstata (PAR, SICAPv2,
  Arvaniti, TCGA-PRAD, AGGC) con su descarga.
- Estudio por capas de los ocho runs de PANDA con monitor (`docs/estudio_capas.md`): módulo puro
  `src/analysis/layer_study.py` (series capa × tiempo, mapas capa × época, perfiles por
  profundidad, comprobación del LLRD con el tamaño real del paso y lecturas de rango y atención) y
  `scripts/layer_study.py` (tabla `docs/research/datos/estudio_capas.csv` y cuatro figuras). El
  paso sigue al LLRD al 92-96 % en ViT, no hubo colapso y las medidas por capa no adelantan el
  sobreajuste respecto a las curvas.
- **Web v2, fase 2** (*Inside the model* en la página Run, [`docs/web_v2.md`](docs/web_v2.md)):
  mapa capa × época de cada estadística (valores o cambio frente a la época 1), comprobación del
  LLRD (solo ViT, con la razón cuando no aplica), lecturas, figura formal de la arquitectura
  coloreada por métrica con deslizador de captura, entropía de atención por cabeza, histogramas de
  pesos y gradientes por época y alertas con el resumen agrupado del veredicto. Endpoints
  `layer-study`, `architecture` (SVG de `arch_figure`), `attention`, `histograms` y `alerts`;
  `layer_study.llrd_profile`; la pestaña se enlaza con `?tab=` y el tema con `?theme=`. Cierra el
  mapa capa × época de `docs/estudio_capas.md`.
- Inventario de las opciones de inspección por capa con su sobrecoste medido en la 3060 Ti
  (`docs/inspeccion.md`, datos en `docs/research/datos/sobrecoste_inspeccion.csv`): `--trace deep`
  triplica el tiempo de entrenamiento, `--monitor` añade un 9 % y `--layers hooks` un 8 %.
- **Web v2, fase 1** ([`docs/web_v2.md`](docs/web_v2.md)): API FastAPI en `src/api/` (solo lectura
  de `logs/`, sin torch, solo 127.0.0.1) con `GET /api/runs`, `/api/runs/{id}` y
  `/api/runs/{id}/layers`, que reutiliza la lógica de `src/web/`; frontend en `frontend/` (Vite,
  React 19, TypeScript estricto, TanStack Query, Tailwind 4, ECharts) con las páginas Runs y Run,
  esta con mapas de calor capa × tiempo de las estadísticas de pesos y activaciones; comando
  `paravit web`; job `frontend` en el CI. La web Streamlit se mantiene hasta la paridad.
- `docs/research/modelos_elasticos.md`: estudio de modelos elásticos y anidados (MatFormer, Flextron,
  AmoebaLLM, FlexRank y equivalentes para ViT), su encaje con el `Trainer` y el predictor y un
  experimento mínimo publicable (reunión del 01/12/2026).

### Corregido

- **Auditoría de datos de la web v2** (rama `fix/web-datos`; los datos se recalcularon desde los
  ficheros crudos de `logs/`): los BigEarthNet antiguos ya no dicen "17/17" (el plan sale de
  `Iniciando entrenamiento — N epochs` y de `[Early stopping]`); el estado de un run sin eventos
  es `early_stopped` si hizo menos épocas que las planificadas y `completed` si las hizo todas
  (también con `run_end` en `early_stopped`); la página del run rotula la métrica que usan la
  tabla y el veredicto (no un F1 como AUC); la fila *Tokens* de ViT cuenta `cls_token` y
  `pos_embed` y la tabla cuadra con el total (los runs ya grabados muestran la diferencia); el
  mapa capa x tiempo no llama "época 16" a la última captura de la 15; las escalas log rotulan
  los valores reales; `weight_norm` va en log; histogramas con eje de conteos log; sin filas
  vacías en el mapa capa x época (se avisa de cuáles); mapa de entropía capa x tiempo también en
  Swin; ordenar por *Best val* o *Test* agrupa por métrica y lo avisa; veredicto: sin "early
  stopped" con 15/15, sin problemas contradictorios (la divergencia de la loss es informativa si
  la métrica de selección mejoró después), "mejora" exige un mejor estrictamente posterior al
  inicio de la subida, rangos de épocas ("from epoch 1 to 6") y "similar size" solo hasta 10x.
  Menores: tooltip "geometric mean", "R² 0.997", sin "-0.00", sin prefijo `backbone.`, ridge con
  las épocas dibujadas, lecturas que dicen de dónde sale cada número, duración documentada.

### Cambiado

- **Rediseño visual de la web v2** ([`docs/web_v2.md`](docs/web_v2.md), sección "Sistema visual"):
  tokens claro y oscuro, IBM Plex auto-alojada, barra lateral, tablas densas, estado con punto o
  icono, gráficas con la paleta validada (serie, rampa azul y divergente) y figura de la
  arquitectura según el tema (`?theme=`). Alertas y Arquitectura de *Inside the model* adaptadas al
  sistema; una gráfica ya no desborda la página a 400 px. Segunda pasada: el mapa capa x tiempo
  pasa a *Inside the model* (pestaña "Layer x time") y con muchas columnas no lleva bordes entre
  celdas; la columna "Notes" de Runs sustituye a "Verdict" (primer problema con su icono, con
  puntos suspensivos); la API da el nivel de cada problema (`problem_levels`, `note` y
  `note_level`) y el icono de aviso queda para los graves; línea de la mejor época en las curvas;
  `ink-3` con contraste 4,5:1; ECharts se carga bajo demanda (trozo de Run de 610 a 32 kB). Test que compara los tokens de
  `index.css` con las paletas de `charts.ts`.
- Se retira de momento `CONTRIBUTING.md` (normas para colaboradores y ramas `tfg/<nombre>`) y la
  sección "Colaborar" del README: la forma de trabajar entre varias personas se decidirá con el
  profesor que la coordine. Las normas de ramas y commits siguen en `AGENTS.md`.
- La alerta de sobreajuste ya no marca el run como problema si la métrica de selección sigue
  mejorando después de que suba la pérdida de validación: el veredicto la cuenta como informativa
  y el mensaje de la alerta lo dice. Sale del estudio por capas, donde en PANDA el QWK mejora
  6-9 épocas después del mínimo de la pérdida.
- `load_epoch_frame` pasa de `src/web/ui/helpers.py` a `src/web/log_parser.py` y
  `run_summary.snapshot` es público, para que la API reutilice ambos sin Streamlit.

## [1.6.0] - 2026-11-30

### Añadido

- Página **Launch** de la web (fase E de `docs/web_producto.md`): GPU detectadas con su memoria y
  procesos, formulario (config, modelo, estrategia, GPU, épocas, lote, precisión, semilla, registro
  Basic/Full/Custom y opciones `--set` permitidas), estimación en vivo con el error típico del
  predictor en esa GPU, comprobaciones previas, comando exacto copiable, lanzamiento con
  confirmación y lista de jobs con estado, enlace al run, salida y parada. La lógica pura está en
  `src/web/launch_form.py`; la web sigue sin importar torch y todo pasa por `JobSpec.validate()`.
- Web, fase F del diseño de `docs/web_producto.md`: **Compare** abre con una frase (quién es
  mejor en la métrica principal, en test si todos tienen `eval` y si no en validación, por cuánto,
  si la diferencia es real con el *bootstrap* emparejado de `src/analysis/compare.py` y
  `compare_verdict` cuando hay `test_preds_*.npz`, y el coste en energía y tiempo) y una tabla de
  valores finales con el mejor de cada columna resaltado y sin las columnas de ajustes idénticas.
  **Predictor** abre con la respuesta para la configuración elegida (tiempo por época y total,
  memoria por GPU, energía y error típico) y el historial del predictor en esa GPU; el resto va
  detrás de un control segmentado (*Formulas*, *Quality*, *Scaling and cost*, *Benchmark*,
  *Against real runs*). Lógica pura en `src/web/compare_headline.py`,
  `src/web/predictor_summary.py` y `src/web/confusion_reading.py`.


- Veredicto de un run (`src/analysis/verdict.py`, puro, y adaptadores en `src/web/verdict_adapters.py`):
  `verdict(RunSnapshot, now)` resume un run en un estado (`RUNNING_IMPROVING`, `RUNNING_PLATEAU`,
  `RUNNING_PROBLEM`, `STALLED`, `FINISHED`, `FAILED`, `NO_DATA`), un tono para el color, una frase en
  inglés, los problemas (alertas agrupadas por tipo), la mejor época y el ETA. Distingue alertas
  graves de informativas (el ruido de `update_ratio_out_of_range` no convierte un run en problema).
  Fase B del rediseño de la web; las páginas aún no lo usan. Incluye `compare_verdict`.


- Lanzador de entrenamientos en segundo plano (30/11/2026), fase A del diseño de la web de producto.
  Biblioteca `src/jobs/` sin Streamlit ni torch: `JobSpec` con validación por lista blanca por campo
  (config dentro de `configs/`, estrategia, modelo, rangos, conjuntos cerrados, `--set` solo con
  claves permitidas) y `command()` que construye el argv con `build_train_cmd` (sin shell); `launch`,
  `status`, `stop`, `list_jobs` y `attach_run` (el job vive en `jobs/<id>/` con `job.json`,
  `output.log` y `exit.json`, escrito por un envoltorio, así el estado final no depende de quien
  lanzó); `gpus()` con `nvidia-smi` (sin crear contexto CUDA) y `preflight` (config, dataset según
  el perfil de máquina, GPU libres y sin otro job encima). CLI: `paravit train --detach [--gpus 0,1]`
  y `paravit jobs list|status|stop|log`. Sin `--detach` el comportamiento no cambia. `jobs/` va en
  `.gitignore`. El proceso se identifica por `boot_id` y hora de inicio (no por el PID solo); el job
  inyecta `PARAVIT_JOB_ID`, que el manifiesto y el `run_start` del run registran como `job_id`
  (solo si existe la variable) para enlazar job y run; `stop` alcanza también a los workers de DDP;
  `--gpus` fija además `CUDA_DEVICE_ORDER=PCI_BUS_ID` y vale también sin `--detach`.
- PANDA con 36 tiles a resolución completa, 1536 px (29/11/2026, V100, semilla 42, TTA): ConvNeXt-T
  0,854, EfficientNet-B0 0,831 y SwinV2-T 0,849 de QWK de test. Las CNN se ponen al nivel de los
  transformers (ConvNeXt-T sube de 0,796 con 16 tiles a 512 px), SwinV2-T no gana frente a 768 o
  1024 px. El conjunto elegido en validación con los runs nuevos da 0,878-0,880 en test y no mejora
  al de tres modelos (0,887; −0,010 [−0,025; +0,006]). Logs en `logs/verode/panda/single/`.
- Seis runs de PANDA con el monitor de arquitectura (29-30/11/2026, V100, 16 tiles a 512 px): ViT-B,
  Swin-T, SwinV2-T, ConvNeXt-T, ResNet-50 y EfficientNet-B0, para ver la figura formal de cada red
  con datos reales en la vista Architecture. QWK de test en línea con los runs sin monitor.
- Diagrama formal de arquitectura (29/11/2026): `src/models/arch_spec.py` extrae del modelo real
  (ViT/DeiT/BEiT, Swin y SwinV2, ConvNeXt, ResNet, EfficientNet) su descripción con los números
  instanciados y las formas de salida medidas, y `src/web/arch_figure.py` la dibuja en SVG como
  la figura del artículo de cada familia (Dosovitskiy 2021, Liu 2021 y 2022, He 2016, Tan y Le 2019),
  con el detalle del bloque y, en modo en vivo, color por métrica y una franja de celdas por
  bloque. El evento `architecture` lleva la clave `spec` (sin *forward* propio). La vista
  Architecture del Inspector sustituye la "serpiente" de cajas por la figura y la tabla por etapas;
  los runs antiguos muestran la tabla genérica. Nuevo comando `paravit arch`
  y catálogo de figuras en `docs/modelos/figuras/`.
- Resultado de la cabeza auxiliar de Gleason (29/11/2026): tres semillas de ViT-B y SwinV2-T con
  16 tiles a 512 px en Kaggle; no mejora el QWK de test (0,824 y 0,806 frente a 0,822 y 0,820 sin
  ella). Logs en `logs/kaggle/panda/ddp/` y detalle en `docs/datasets/panda.md`.
- Validación externa con los modelos de 36 tiles (29/11/2026): ViT-B 768 px, ViT-B 1024 px, Swin-T
  1024 px y su conjunto (semilla 42, TTA × 8) en SICAPv2 (QWK del conjunto 0,916) y Arvaniti (0,476
  en blanco, 0,627 con relleno repetido; TMA 80 con cada patólogo). Mejoran de forma significativa al
  Swin-T de 16 tiles en Arvaniti. Detalle en `docs/datasets/sicapv2.md` y `arvaniti.md`.
- Visualizador de arquitectura, rango efectivo (29/11/2026): `ArchitectureMonitor` emite `eff_rank` y
  `eff_rank_frac` (exp de la entropía de los valores singulares de la salida centrada, tokens x
  canales, de la primera imagen; Roy y Vetterli, 2007) en bloques y etapas, para detectar el
  *rank collapse* (Dong et al., 2021). La vista lo ofrece como métrica (escala 0-1) y la lectura
  automática avisa por debajo de 0,05 (`RANK_COLLAPSE`). Coste en ViT-B a 224 en CPU: ~50 ms por
  batch capturado. Los pesos tras entrenar no cambian.
- Validación externa de los modelos de PANDA (29/11/2026): datasets `sicapv2` y `arvaniti_tma`
  (`src/data/sicapv2.py`, `arvaniti.py`, `external_prostate.py`), con el lector y la tarea ordinal de
  PANDA (`external_spec`), partición solo `test` y las opciones `data.grade_column` (segundo
  patólogo) y `data.splits` relativo a `data.root`. `scripts/prepare_sicapv2.py` y
  `prepare_arvaniti.py` construyen mosaicos de 36 (o 16) tiles de 256 px a la escala física de PANDA
  (~1,88 µm/px) y el CSV de etiquetas con el ISUP derivado del Gleason (portaobjetos en SICAPv2,
  máscaras en Arvaniti). Configs `eval_sicapv2.yaml` y `eval_arvaniti.yaml`, fichas
  `docs/datasets/sicapv2.md` y `arvaniti.md` y 37 tests. Primera comprobación con un Swin-T de
  PANDA de 16 tiles: QWK 0,862 en SICAPv2 y 0,347 en Arvaniti. `prepare_arvaniti.py --fill repeat`
  rellena el mosaico con copias D4 de los tiles del cilindro (QWK 0,419 en Arvaniti y 0,310 en el
  TMA 80) y la ficha da el techo entre patólogos (QWK 0,658 en el TMA 80; 0,71 en el artículo).
- PANDA, cabeza auxiliar de Gleason opt-in (`data.aux_gleason: true`, `training.aux_weight`, 0,5 por
  defecto): el Dataset añade al objetivo el patrón primario y el secundario (4 clases cada uno), el
  modelo tiene 6 + 8 salidas y la `Task` suma `aux_weight` x la CE de cada patrón a la pérdida ISUP
  (`AuxHeadsLoss`). Probabilidades, métricas, umbral, predicciones guardadas, `eval` y `predict` solo ven
  el ISUP; con la opción desactivada nada cambia. Config `configs/train_panda_36_gleason.yaml`.
  Sin resultados todavía (`docs/datasets/panda.md`).
- PANDA, tres semillas a 1024 px y conjunto de tres modelos (28-29/11/2026, V100): ViT-B con 36
  tiles a 1024 px da 0,857 ± 0,008 con TTA (+0,005 frente a 768 px, no significativo; AUC +0,008,
  sí); SwinV2-T a 1024 px, 0,855. El conjunto elegido en validación ViT-B 768 + ViT-B 1024 + Swin-T
  1024 da QWK 0,887, 0,883 y 0,879 con tres semillas (+0,013 a +0,019 sobre el par anterior) y
  0,891 con las nueve redes (`docs/datasets/panda.md`). Cola de 36 tiles a 1536 px en marcha
  (`cluster/experiments/v100_panda36_1536.sh`; lote 8 con acumulación, que a 1536 px el de 16 no
  cabe en 32 GB).
- Predictor, baselines del throughput (`src/analysis/baselines.py`, `scripts/predictor_baselines.py`):
  solo FLOPs, roofline (pico y con eficiencia común), lineal en parámetros y regresión libre (con y sin hoja
  técnica) frente
  al modelo de tres términos, con los protocolos modelo fuera y GPU fuera sobre las 36 medidas de
  3060 Ti, T4 y V100. Ningún baseline supera a los tres términos (error medio 15 % con el modelo
  fuera, donde la regresión libre empata por ser la misma regresión, y 27 % con la GPU fuera,
  frente a 170-191 % de solo FLOPs); con la GPU fuera, la 3060 Ti la sigue de cerca la regresión
  libre con las variables normalizadas por la hoja (27 % frente a 25 %). Con π común gana
  ligeramente esa regresión en la 3060 Ti (18 % frente a 19 %). Tabla y lectura en `docs/performance_model.md`.
- Investigación `docs/research/herramientas_comparables.md` (29/11/2026): herramientas de visualización de
  la arquitectura en vivo y estadísticas por capa (propuesta de grafo por familia, métricas por nodo y
  presupuesto de sobrecarga < 2 %), herramientas de estimación de coste 2023-2026 y 11 mejoras
  priorizadas.
- **Arquitectura en vivo** (Inspector → *Architecture*): el modelo dibujado como un diagrama de
  nodos (embedding, bloques o etapas, norma, cabeza) con sus partes (atención y MLP de un bloque
  ViT, bloques de una etapa Swin, convoluciones de un bloque ResNet), coloreado por el RMS de las
  activaciones, el de su gradiente, la actualización residual, la entropía de la atención por
  cabeza o las estadísticas de pesos de `layers`; con deslizador para volver atrás en el tiempo,
  mapa nodos × tiempo y una lectura automática (gradiente que se desvanece, bloques inactivos,
  colapso de la atención). Eventos nuevos `architecture` y `activations` del
  `ArchitectureMonitor` (`monitor.architecture`, activo con el monitor), que no cambia el
  entrenamiento y hace la copia a CPU fuera del tiempo medido (`docs/inspeccion.md`).
- PANDA, confirmación (27-28/11/2026, 5 entrenamientos más en la V100): con 36 tiles a 768 px,
  ViT-B y SwinV2-T suben el QWK +0,028 y +0,024 (significativos) frente a sus tres semillas de 16
  tiles; el conjunto de dos modelos repetido con runs independientes da 0,870 y 0,860 (0,869 el
  elegido en validación), al nivel del conjunto anterior de 8 modelos en QWK y mejor en exactitud
  y AUC. ViT-B con 36 tiles a 1024 px: 0,864 con TTA (una semilla). Colas:
  `cluster/experiments/v100_panda36_{confirmacion,1024}.sh`.
- PANDA en la V100 (26-27/11/2026, 12 entrenamientos): con más tejido sube el AUC de ISUP ≥ 1 en
  todas las variantes, pero el QWK solo con 36 tiles a 1024 px (0,845 ± 0,007 con TTA, +0,018
  [+0,002; +0,035] frente a 16 tiles). Un conjunto de dos modelos elegido en validación (ViT-B con
  36 tiles a 768 px y Swin-T con 36 tiles a 1024 px, con TTA) da QWK 0,869 en test, la cifra más
  alta del proyecto, aunque frente al conjunto anterior (0,858) la diferencia de QWK no es
  significativa (sí la de exactitud y AUC) y ViT-B tiene una sola semilla: se está repitiendo con
  runs independientes (`docs/datasets/panda.md`). Logs en `logs/verode/panda/single/`; colas y
  vigilante en `cluster/experiments/v100_panda36_{cola,confirmacion}.sh` y `cluster/vigia_verode.sh`.
- `eval --tta {1,2,4,8}`: aumento en test con volteos y giros de 90° (`src/training/tta.py`), para
  imágenes sin orientación. En PANDA con Swin-T: QWK +0,006 (no significativo), AUC +0,004
  (significativo) y menos variación entre semillas (`docs/datasets/panda.md`).
- Medidas en la V100 de VERODE (26/11/2026): barrido de throughput con las campañas de la T4
  (`cluster/benchmark/throughput_sweep.py`, que reutiliza `run_campaigns` del kernel; 79 medidas)
  y ocho entrenamientos reales de PANDA a 512 px (`cluster/experiments/v100_panda.sh`). Logs en
  `logs/verode/benchmark/throughput_v100_26112026.csv` y `logs/verode/panda/single/`.
- PANDA: mosaicos de 36 tiles (`configs/train_panda_36.yaml`, Swin-T a 768 px) y
  `scripts/panda_tissue_coverage.py`, que mide el tejido que deja fuera un mosaico pequeño: con
  16 tiles queda fuera el 38 % del que cabe en 36 (el 91 % de las biopsias tiene más de 16 tiles
  con tejido). Experimento en la V100: `cluster/experiments/v100_panda36.sh`.
- `data.mosaics` relativo se toma dentro de `data.root` (antes, del directorio de trabajo), para
  que la config no dependa de la máquina.

### Cambiado

- Web, fases C y D del diseño de `docs/web_producto.md`: la navegación pasa a `st.navigation`
  (arriba) con seis páginas, **Runs** (con botón *Launch a run*), **Run**, **Launch**, **Compare**, **Predictor** (antes *Cost model*) y
  **Dataset**, y se retira la dependencia `streamlit-option-menu` (`pyproject.toml` y `uv.lock`). **Runs** sustituye al Overview: runs en marcha con veredicto, barra de
  épocas y botón *Open*, el mejor test de cada dataset en una línea y una tabla de runs
  (selección de fila abre el run) con estado, métrica, test, duración y veredicto, con filtros
  (dataset, entorno, modelo, estrategia, búsqueda) que se recuerdan al cambiar de página. **Run**
  sustituye a Live, Inspector y Run results: selector con búsqueda, resumen siempre visible
  (veredicto, cuatro cifras, alertas, comparación con el mejor run del dataset, refresco con
  `st.fragment(run_every=…)` mientras entrena) y una fila de pestañas, *Progress*, *Errors*,
  *Inside the model* y *Details*, con un control segmentado de vistas (las vistas sin datos al
  final y una frase con la opción que las genera). Se quitan de la web los filtros y el selector
  de la barra lateral, el banner de alertas (`ui/alert_banner.py`) y los paneles agregados del
  Overview. Los enlaces `?run=…&tab=…` anteriores siguen funcionando. Los veredictos de los runs
  se cachean por (ruta, mtime). Nuevos módulos puros `run_summary.py`, `runs_table.py` y
  `run_details.py`.
- Diseño de la web como producto (30/11/2026, `docs/web_producto.md`, investigación en
  `docs/research/frontend_stack.md`): estructura por preguntas, veredicto por run, lanzamiento de
  entrenamientos desde la web con `src/jobs/`. El invariante "el terminal hace, la web mira" pasa
  a "la web no entrena en su proceso" (`AGENTS.md`) y el panel escucha solo en 127.0.0.1
  (`.streamlit/config.toml`, con test). Cola `cluster/experiments/v100_web_completo.sh` con runs que
  registran todas las opciones, para que cada sección de la web tenga datos.
- Rediseño profesional de la web (29/11/2026), tomando como referencia W&B, Neptune, ClearML, Aim,
  Primer y Carbon (guía en `docs/research/frontend_referencias.md`). Tema nativo de Streamlit
  (`[theme.light]` y `[theme.dark]` en `.streamlit/config.toml`) que sustituye la capa CSS manual del
  modo oscuro (el modo sigue al sistema); CSS propio mínimo y único en `src/web/ui/theme.py`. Colores
  con significado: train, val y test fijos en todas las gráficas, `run_color(run_id)` estable para
  los runs de las vistas de comparación, paleta categórica coincidente con el TOML (test) y estado
  del run (`run_status.py`) como punto de color y texto en todas las páginas. Gráficas: eje de
  épocas entero, métricas acotadas en [0, 1] sin pasar de 1, marcadores en series cortas. Barra
  lateral de ~300 px con filtros en un desplegable que da el recuento de runs. Compare sustituye el
  radar por una tabla de métricas (mejor valor en negrita, diferencias frente a una referencia) y un
  gráfico de puntos, y añade *Hide identical columns* a los ajustes. Alertas con título y una línea de
  detalle. Textos de la interfaz sin emojis, "·", ";" ni "—", y los párrafos explicativos movidos a
  `help=` o reducidos a una línea. La sección *Estimate/Benchmark* pasa a *Cost model* (las claves de
  `?tab=` no cambian). Las etiquetas de run separan las marcas con comas en lugar de "·".


- Sin emojis en la web ni en la documentación (29/11/2026): la lectura automática del diagrama de
  arquitectura marca cada hallazgo con una etiqueta de texto en color (OK, Note, Warning) en vez de
  iconos, y las marcas de verificación y aviso de `docs/` y `configs/` pasan a texto. `docs/historial_tfg.md` no se toca.

- Predictor, memoria con los bytes guardados medidos (`estimate_vram_gb`): cuando el modelo tiene
  `saved_gb_per_img`, pico = 16·P (+2·P con AMP) + K · saved · lote, con K = 0,99 en fp32, 0,52 en
  AMP y 0,64 en AMP para Swin (sin término constante: el ajuste da pico de `max_memory_allocated`).
  Calibrado con 150 medidas de 3060 Ti, T4 y V100 a 224-512 px (`memoria_bytes_guardados.csv`;
  error medio 3,9 % en AMP y 2,3 % en fp32, antes 45 % y 24 %) y validado fuera de la muestra con la
  sonda de 1536 px de la V100 (dos puntos con pico: ConvNeXt-T −9 %, EfficientNet-B0 +1,5 %, antes
  −64 % y −90 %; SwinV2-T no cabe) y con los 10 OOM medidos de la 3060 Ti en fp32 (9 bien
  clasificados, antes 2). También lo usan los modelos de `MODEL_TABLE`: cambia su VRAM (p. ej. resnet50
  fp32 lote 96 en la T4: 8,61 GB frente a 8,64 medidos, antes 10,61) pero no el tiempo ni la
  energía; se actualizan las cifras fijadas de `test_model_profile.py` y `test_performance_model.py`.
  `paravit estimate` y la web dicen de dónde sale la memoria. Gradient checkpointing queda
  pendiente (tres puntos, sin validación posible). Coste conocido: vit_large con lote 32 en la T4
  (cabe, 13,78 GB) se predice OOM por 0,1 %. Sonda en `cluster/benchmark/probe_memoria.py`. Sección 3.1 de `docs/performance_model.md`.
- Predictor, validación con 12 runs largos en la V100: potencia de entrenamiento 191 W medidos
  frente a 181 W predichos y 22 % de error en el tiempo a 768-1024 px, siempre por debajo; la
  potencia de evaluación depende del modelo (0,58-0,69 los ligeros, 0,86-0,93 Swin-T y ViT-B) y se
  queda en 0,65 (`docs/performance_model.md` §8).
- Predictor: ajuste de tres términos propio de la V100 (`THROUGHPUT_FITS`, d = 34 ms por paso).
  Sin calibrar, el traslado por hoja técnica dio un 19 % de error en el barrido a 512 px; con
  entrenamientos reales, el 13 % tanto calibrado como sin calibrar (frente al 30 % de solo
  FLOPs). Detalle en `docs/performance_model.md` §8.
- Predictor: potencia de entrenamiento de la V100 de 103 W a 181 W (mediana de los ocho
  entrenamientos; la energía de las predicciones en V100 salía un 45 % baja).
- `cluster/README.md`: medidas del predictor en VERODE y dos trampas de su Slurm (`--gres` no
  vale; `--cpus-per-task` sin `-n 1` lanza varias copias del mismo comando).

### Corregido

- Revisión previa a la versión (30/11/2026): la web cargaba torch al arrancar porque
  `arch_figure.py` importaba `fmt_shape` de `src/models/arch_spec.py`; ahora vive en
  `src/models/arch_format.py`, sin torch, y el test recorre todos los módulos de `src/web/`. La
  energía de evaluación usa la fracción de potencia medida de cada GPU (0,65 en la V100) también en
  la tabla del *Predictor*, en la comparación con el benchmark y en `TimeEstimator`
  (`eval_power_fraction_for`). `arch_spec` ya no compara floats con `==` y el docstring del monitor
  de arquitectura dice que el rango efectivo sincroniza la GPU en el batch armado.
- La traza deep (`--trace deep` o `--inspect`) no escribía `epoch_metrics_<ts>.csv`, así que la
  web leía esos runs del log, sin QWK ni AUC de validación (Compare caía en el F1). Ahora la
  escribe igual que la traza simple (`_write_epoch_csv`, con test).
- Web, *Run → Errors → Confusion*: en las tareas de una sola etiqueta (PANDA, MedMNIST) se
  mostraba la vista de multietiqueta (pares con *lift*, «Left class present, right class also
  predicted»). Ahora muestra la matriz de confusión con el porcentaje por fila y las muestras de
  cada celda, la diagonal destacada y una frase con la lectura («Most errors are between adjacent
  grades: ISUP 2 predicted as ISUP 1 (18 % of ISUP 2)»; en ordinal, también el porcentaje de
  errores a un grado). Multietiqueta sigue igual.
- Web, resumen de *Run*: la frase de comparación decía «The best PANDA run on test so far» con solo
  dos runs evaluados en `logs/`. Ahora dice de cuántos habla («Best test QWK among the 2 PANDA runs
  evaluated here (0.021 above the next).») y señala los empates.

- `--fn energy` con `--inspect batch-table` (traza deep con bucle propio) no medía la energía del
  entrenamiento, solo la de la evaluación, y la web dejaba la energía vacía. Ahora se mide
  también ese bucle, con el mismo nombre `Trainer.train_epoch` que lee la web (con test).
- Veredicto de un run: los problemas se cuentan por importancia (el sobreajuste antes que los
  picos de gradiente), los picos de gradiente son informativos si el run recorta el
  gradiente (`training.grad_clip`; el ViT-B de PANDA mostraba "Gradient explosion (101
  times)" como primer problema), y "improving over the last 3 epochs" solo se dice si hay
  épocas anteriores con las que comparar.
- `eval --output` y `--save-predictions` sin ruta dejaban el fichero en la raíz de `logs/`
  cuando el checkpoint estaba fuera de `checkpoints/` (entrenado con `--set checkpoint.dir=...`),
  y la web no lo asociaba al run. Ahora se busca la carpeta del run por su sello
  (`find_run_dir` en `src/analysis/io.py`, con tests).
- El cierre del entrenamiento con traza deep decía «mejor Val F1» aunque la métrica de selección
  fuera AUC o QWK; ahora usa la misma etiqueta que la traza simple (con test).

### Seguridad

- Lanzador de jobs (SonarCloud, 30/11/2026): el envoltorio (`src/jobs/wrap.py`) ya no recibe nada
  por argumentos. El lanzador lo arranca con la carpeta del job como directorio de trabajo; el
  envoltorio comprueba que lo es (nombre con forma de id y `job.json` dentro) y ejecuta, desde la
  raíz del repositorio, el comando que el lanzador guardó en ese `job.json`. `scripts/predictor_baselines.py --csv` recibe
  solo un nombre de fichero y escribe en `docs/research/datos/`.
- Privacidad de los logs (29/11/2026), tras una auditoría (sin credenciales en el historial; no se
  reescribe): `run_*.json` y `events_*.jsonl` ya no llevan rutas personales ni el nombre de la
  máquina. `anonymize_paths` (`src/run_manifest.py`, pura) deja `<data_root:NOMBRE>/resto` bajo un
  `data_roots` de los perfiles y `<abs>/nombre` en el resto de rutas absolutas personales; `env.host`
  guarda la etiqueta `output.env` y el `command` se anonimiza igual. La línea `Configuración:` de los
  `.log` no lleva rutas y no se toca. `scripts/anonymize_logs.py` (idempotente, `--dry-run`,
  `--root NOMBRE=RUTA`) limpió los 71 `run_*.json` ya commiteados.
- Las configs de experimento ya no llevan rutas de datos: las pone el perfil de máquina
  (`apply_profile` rellena lo que falta aunque la config sea de esa máquina) y los perfiles aceptan
  `~` y `$VAR` (`verode.yaml` usa `~/datasets/...`). Docs sin usuario ni nodo de login del clúster,
  clave SSH sin contraseña sustituida por una deploy key, clonado sin token (repo público),
  licencia CDLA-Permissive-1.0 de BigEarthNet con su atribución, `vigia_verode.sh` sin rutas
  absolutas, `.gitignore` con credenciales y job de gitleaks sobre todo el historial en CI.
- Tras la revisión: `parse_profile` expande `~` y `$VAR` (`$USER` cae al usuario actual) y falla con
  un mensaje claro si queda una variable sin definir o la ruta no es absoluta, así que la web y
  los scripts leen ya valores expandidos (`local.yaml` usa `/media/$USER/SSD/...`). Un
  `data.metadata` suelto (`metadata.parquet`) se resuelve junto al padre de `data.root` o dentro
  (`resolve_metadata`, en `prepare_config`), también con `--data-root`/`--set data.root=`, con error
  explícito si no está. `panda_oof.py` carga la config con `prepare_config` (`--machine`, `--set`).
  Los argumentos de la línea de comandos se anonimizan uno a uno antes de entrecomillarlos (rutas
  con espacios o paréntesis) y lo que cuelga del `$HOME` queda como `~/resto`. Los manifiestos ya
  anonimizados como `<abs>/...` no se pueden recuperar y se dejan como están.

## [1.5.0] - 2026-11-26

### Añadido

- Web (C2, estimación multi-dataset): *Estimate vs Benchmark vs Run* alimenta el predictor con el
  manifiesto del run (`run_<ts>.json`, y la línea `Configuración:` para lo que falte): modelo,
  resolución, canales, clases, tamaños de train y val, lote, precisión, estrategia, GPU y nombre
  de la GPU (`src/web/run_estimate.py`, puro, con tests). Ficha del modelo con
  `resolve_model_spec` (con AMP, modelo de tres términos). Nueva tabla con el tiempo por época
  predicho (train + val) frente al medido (mediana sin la primera época), el error, el origen del
  throughput y las notas del predictor. Si el run no registra la GPU (u otro dato) no se
  supone: no hay estimación y la tabla dice qué falta. La comparación de calidad (prior de F1)
  solo existe para BigEarthNet; el benchmark (a 224 px) no se compara con runs a otra resolución.
  La pestaña funciona sin informes de benchmark. *Estimate* permite elegir la resolución también
  con los modelos de la tabla y sustituye los porcentajes de error fijos por una remisión a
  `docs/performance_model.md` (§4 y §8). Corrige el caso de PANDA a 512 px, que se estimaba con
  los FLOPs de 224.
- Estrategia `pipeline` (GPipe): el ViT se parte en dos GPU como en `model_parallel`, pero cada
  lote pasa en `--micro-batches m` micro-lotes (por defecto 4), de modo que la etapa 0 procesa el
  micro-lote siguiente mientras la etapa 1 procesa el actual. La actualización es la misma que con
  el lote entero; tests en CPU de logits y gradientes idénticos con 1 a 8 micro-lotes. Viene con
  `scripts/train_pipeline.py`, `paravit train --strategy pipeline` y la línea `Configuración:` con
  `micro_batches=`. Con 1 micro-lote, `model_parallel` no cambia (mismo test de caracterización).
- Predictor: estrategia `pipeline` con la burbuja de GPipe (`(m+p−1)/(m·p)`, throughput al tamaño
  del micro-lote), en la CLI y la web (calibrado después en 2 × T4: ver *Cambiado*).
- Medida del pipeline en 2 × T4 (Kaggle, ViT-B a 512 px, lote 16): ×1,38, ×1,56 y ×1,64 frente a
  una T4 con 2, 4 y 8 micro-lotes, con el mismo QWK; el modelo partido sin solapamiento, ×1,07 (el
  límite de 70 W frena a una T4 sola). Antes de calibrarlo, el predictor acertaba el tiempo con
  +6 a +11 % y la potencia con −3 a −5 %. Logs en `logs/kaggle/panda/{single,model_parallel,pipeline}/` y
  detalle en `docs/datasets/panda.md`. El lote `pipeline_micro1` (micro-lotes de una
  imagen) sirvió después para validar la calibración.
- Estudio del entrenamiento elástico, propuesto por el tutor en la reunión del 24/11
  (`docs/research/entrenamiento_elastico.md`): estado del arte, qué permite ya `torchrun` y tres
  pasos para el proyecto.

### Cambiado

- Pipeline calibrado en 2 × T4: el coste fijo por paso (`d`) se cobra una vez por paso más 3,4 ms
  por cada micro-lote extra (`PIPELINE_MICRO_BATCH_COST_S`), en lugar de cobrar `d` a cada
  micro-lote; y la potencia por GPU de las estrategias que parten el modelo crece en línea recta
  con la fracción del paso en que trabaja cada GPU (`SPLIT_POWER_BASE`, `SPLIT_POWER_SLOPE`;
  `MODEL_PARALLEL_POWER_FRACTION` pasa de 0,83 a 0,86). Ajuste con los runs de lote 16 (m = 1, 2,
  4, 8) y validación con el lote `pipeline_micro1` (micro-lotes de una imagen), que no se usó
  para ajustar: tiempo −5 y −3 % (antes +19 %), potencia +0,2 y −2 %. El predictor limita m al
  tamaño del lote, como la implementación.
- Predictor: la memoria por GPU de las estrategias que parten el modelo (`model_parallel`,
  `pipeline`) reparte pesos, optimizador y activaciones entre las etapas. Antes ponía el modelo
  entero en una GPU y marcaba falta de memoria justo donde la estrategia hace falta: vit_large con
  lote 48 en fp32 entrenó en 2 × T4 y el predictor decía 17,9 GB (no cabe); ahora, 9,3 GB y cabe.
- Predictor: el cuello de botella (`compute`/`io`/`sync`) compara el tiempo de cálculo de reloj
  tal cual; antes lo dividía otra vez por el número de GPU y marcaba `io` donde mandaba el cálculo
  (con la nota de "I/O floor" incluida).
- Predictor: el ajuste de la T4 (`THROUGHPUT_FITS`) pasa a ser conjunto con un barrido de lotes
  8-64 a 224 px medido en Kaggle (33 medidas): el coste fijo por paso deja de ser un supuesto
  (24 → 20 ms). El ajuste anterior predijo esas 20 medidas nuevas con un 13 % de error antes de
  incorporarlas (validación fuera de muestra). Frente a los entrenamientos reales de PANDA en
  2 × T4, el error medio queda en el 15 %. Datos en `logs/kaggle/benchmark/throughput_t4_24112026.csv`;
  el estudio ajusta ya las dos GPU (`batch_section`).
- Calidad (SonarCloud): constantes para los literales repetidos en `src/cli.py`, `src/doctor.py`,
  `src/data/medmnist.py`, `src/performance_model.py`, la web y el estudio del predictor.

## [1.4.0] - 2026-11-24

### Añadido

- Predictor: el throughput de entrenamiento con AMP (`amp`) sale del modelo
  de tres términos (`t = a·F + b·A + d/B`: cómputo, tráfico de memoria medido en CPU y coste fijo
  por paso) en lugar de solo los FLOPs. Coeficientes medidos en la RTX 3060 Ti y la T4
  (`THROUGHPUT_FITS`) y transferidos por hoja técnica al resto (`GpuSpec.mem_bw_gbs`, con nota de
  no calibrado); `ModelSpec.saved_gb_per_img` (tabla a 224 px; perfilado a la resolución pedida);
  `Prediction.train_ips_per_gpu` y `throughput_model`, mostrados en la CLI y la web. Validado con
  el tiempo por época de entrenamientos reales de PANDA (con datos, validación y DDP; el ajuste se
  hizo con lotes sintéticos de los mismos modelos y GPU): error medio del 20 % al 8 % en la 3060 Ti
  (8 modelos) y del 47 % al 17 % en 2 × T4 (7 modelos). fp32 y bf16 no cambian. Nueva sección del estudio (`scripts/predictor_architecture_study.py`) que lo reproduce.

- Ejecución en clúster (fase 4): `paravit train --launcher slurm` construye, dentro de un trabajo
  de Slurm, un `torchrun` con rendezvous `c10d` en el primer nodo de `SLURM_JOB_NODELIST` (el
  mismo comando en todos los nodos, sin `--node_rank` ni `--master_addr`); `src/slurm.py` (puro,
  recibe el entorno como dict) trae el intérprete de listas compactas (`verode[16,21]`,
  `n[01-03],m5`) y usa `scontrol show hostnames` si existe. Error claro fuera de Slurm o con
  estrategias que no son torchrun; sin `--launcher` el comando no cambia. Plantillas
  `cluster/slurm/{single,ddp_multinode}.sbatch` (válidas también con `srun` mientras `sbatch` falle
  en VERODE), definición Apptainer con PyTorch cu118 (`cluster/apptainer/paravit.def`, sin
  construir aún) y guía [`cluster/README.md`](cluster/README.md).

- Web (fase 3): selector de runs con búsqueda y filtros (entorno, dataset, modelo, estrategia) y
  un desplegable con búsqueda en lugar de un botón por run; enlaces directos `?run=<sello>&tab=<sección>`
  (la URL se actualiza al navegar); tabla *Test results by dataset* en el Overview (mejor test por
  dataset con su métrica principal); lógica pura en `src/web/run_select.py` y rutas de datos desde
  los perfiles de máquina en `src/web/data_paths.py`. El título pasa a ser «ParaViT-Lab», el
  indicador *GPU time* multiplica por las GPU del run (y avisa si no se conocen) y la comparación
  estimación-benchmark-real usa colores seguros para daltonismo (`theme.CB_*`).

- `training.grad_accum_steps: k` (acumulación de gradientes, por defecto 1) y
  `training.grad_checkpointing: true` (*activation checkpointing* del backbone, por defecto
  false). La acumulación vive en `Trainer.train_epoch` (paso del optimizador cada `k` lotes,
  pérdida dividida entre el tamaño real del grupo, `no_sync()` en DDP salvo en el último
  micro-lote, `unscale_`/recorte/`step`/`update` solo al cerrar el grupo); el último grupo
  incompleto también da su paso y el scheduler sigue avanzando por época. El heterogéneo y
  `--trace deep` (batch-table) no la admiten y lo dicen. El checkpointing pasa por
  `TimmClassifier.set_grad_checkpointing()` (timm y `hf:`), con error claro si el backbone no lo
  tiene y con paralelismo de modelo. La línea `Configuración:` gana `accum=` y `ckpt=` solo si
  están activas. `paravit benchmark` aplica ambas opciones de la config. Medido en la 3060 Ti
  (Swin-T a 512 px, AMP): checkpointing 6,73 → 2,27 GB a −24 % de velocidad (lote 48 cabe, 56 no);
  acumulación 2×8 frente a 16: 3,71 frente a 6,73 GB a −4 % ([guía](docs/guia_de_uso.md)).
- Perfiles de máquina (`configs/machines/{local,verode,kaggle,example}.yaml`, `src/machine.py`):
  rutas de datos por dataset (`data_roots`), `checkpoint_dir`, `output.env` y `num_workers` fuera de
  las configs de experimento. Se eligen con `--machine`, `PARAVIT_MACHINE` o el nombre del host
  (`--machine none` los desactiva); sin perfil, las configs se usan tal cual. Aplicados en un solo
  sitio (`prepare_config`) por los cuatro `train_*.py`, `eval.py`, `predict.py` y `benchmark.py`
  y por `paravit train/eval/predict/benchmark`.
- `--set clave.sub=valor` (repetible, valor YAML, `1e-4` se lee como float, también dentro de listas; entre comillas sigue siendo texto) en los mismos puntos
  de entrada, aplicado después del perfil.
- `paravit doctor` (`src/doctor.py`): Python, torch y CUDA, GPUs (y si están en la tabla del
  predictor), AVX2, perfil activo y, con `--config`, rutas y espacio libre para checkpoints; tabla
  OK / WARN / FAIL y código de salida 1 si hay FAIL. Solo lee el estado de la GPU.
- `scripts/measure_allreduce.py`: ancho de banda de all-reduce (NCCL) entre las GPU de la máquina,
  con la convención de nccl-tests (algbw y busbw), para medir la β del predictor. El kernel de
  Kaggle `panda_train` lo ejecuta antes de entrenar y admite ahora una estrategia por experimento
  (`ddp` o `single`), para comparar estrategias en el mismo hardware (lote `strategies_512`).
- `paravit predict` (`scripts/predict.py`): clasifica imágenes sueltas o carpetas con un checkpoint
  o un conjunto (probabilidades promediadas) sin pasar por el bucle de entrenamiento. La ficha del
  dataset aporta el lector de imágenes (`DatasetSpec.image_reader`, nuevo y opcional; PANDA y
  MedMNIST lo tienen, BigEarthNet no y falla con un error claro) y se aplica la misma
  transformación de evaluación que en test. Salida: tabla con clase, probabilidad máxima y, en
  tareas ordinales, grado esperado; `--out` guarda un CSV con todas las probabilidades; en
  multietiqueta, las clases por encima del umbral del checkpoint. Las imágenes de 16 bits se
  reescalan a 0-255 en lugar de saturarse (`src/data/image_io.py`) y la config se lee tal cual
  (`src/config_io.py`).
- Estudio del predictor con arquitecturas distintas de ViT: `saved_activation_gb` en
  `src/model_profile.py` (GB que autograd guarda por imagen, medidos en CPU),
  `src/analysis/throughput_model.py` (modelo de dos términos FLOPs + memoria, validación cruzada
  y transferencia entre GPUs) y `scripts/predictor_architecture_study.py`, que reproduce el
  estudio de `docs/performance_model.md` (sección 8) desde los datos versionados.
- Kernel de Kaggle `benchmark_t4`: `paravit benchmark` con lotes sintéticos de las 13 arquitecturas
  de la criba de PANDA (512 px, AMP) en una T4, para validar el predictor fuera de muestra en una
  GPU distinta de la de calibración, sin que la carga de datos de Kaggle (4 CPU) interfiera.
- `paravit select-ensemble` (`scripts/select_ensemble.py`, `src/analysis/ensemble.py`): elige un
  conjunto de runs **solo con validación** (`val_preds.npz`) y lo evalúa una vez en test
  (`test_preds.npz`). Métodos `per-group` (mejor run de cada grupo y k de máxima validación) y
  `greedy` (Caruana et al. 2004, con repetición); tabla de candidatos, traza de la selección,
  métricas del conjunto y, con `--reference`, diferencia con IC 95 % por *bootstrap* emparejado.
  Solo multiclase. Los grupos (p. ej. arquitecturas) se dan con `--group 'swin_t*=swin_t'`.
- `paravit compare-preds` (`scripts/compare_predictions.py`, `src/analysis/compare.py`): compara
  dos grupos de runs (p. ej. tres semillas de una variante frente a tres de la base) desde sus
  `test_preds.npz`. Métricas por run (QWK, exactitud, ±1 grado, AUC de «clase ≥ 1», métrica por
  subgrupo), media ± desviación, conjunto y *bootstrap* emparejado (mismos índices para todos los
  runs) de la media, del conjunto y de cada pareja; con `--markdown`, tablas para `docs/`.
  Reproduce las cifras de `docs/datasets/panda.md` (limpieza de etiquetas). Solo multiclase.

### Cambiado

- Predictor: la sincronización de DDP es ahora un all-reduce en anillo (`2(n−1)/n · 4P/β` por
  paso, `allreduce_time`) con el ancho de banda medido cuando lo hay (`GpuSpec.allreduce_busbw_gbs`:
  T4 de Kaggle, 4,05 GB/s; `scripts/measure_allreduce.py`) y, si no, el nominal de
  `INTERCONNECT_BW` reducido a la mitad (con 2 GPU deja igual la predicción de las GPU sin medida,
  y con más el término crece hasta 1,5-1,75× el anterior; la predicción lleva una nota). Antes era `8P/β` con los 16 GB/s de PCIe. El speedup de DDP en 2 × T4
  (BigEarthNet, vit_base fp32) pasa de 1,95× a 1,91× (real 1,96×); el paralelismo de modelo y el
  heterogéneo conservan su término anterior.

- Web: sin rutas del autor en `home.py`, `dataset.py` ni `helpers.py` (perfiles de máquina y mensaje
  claro si no hay dataset local); las confusiones y la matriz de *Run results* toman las clases del
  manifiesto del run y solo agrupan por ecosistema en BigEarthNet. Eliminados `model_explorer.py`
  (importaba torch y timm) y `system_monitor.py`, que no usaba la web.

- **Un solo lanzador para las cuatro estrategias** (fase 2 de la auditoría, A6 y A7). El flujo de
  `scripts/train_single_gpu.py`, `train_ddp.py`, `train_heterogeneous_ddp.py` y
  `train_model_parallel.py` (~150 líneas duplicadas y divergentes en cada uno) vive ahora en
  `src/training/launch.py` (`build_parser`, `main`), y lo propio de cada estrategia en un
  `StrategySpec` registrado en `src/training/strategies.py` (como `DatasetSpec` para los datasets):
  modo de lanzamiento (proceso normal o `torchrun`), grupo de procesos y dispositivo, `DataLoader`,
  `with_*` del builder, texto de la línea `Configuración:` y opciones propias. Los scripts son
  envoltorios de 5 líneas con su docstring de uso; nombres, rutas y opciones previas no cambian, ni
  los valores por defecto de `--config` (siguen siendo uno por estrategia). La línea
  `Configuración:` de cada estrategia sale con el mismo texto de antes (test de instantánea que
  ejecuta los cuatro lanzadores reales en CPU). Añadir una estrategia pasa a tocar su `Trainer`, un
  `with_*` en el builder y su `StrategySpec`.
- Nombre canónico de las estrategias: `single`, `ddp`, `heterogeneous` y `model_parallel` (el de
  las carpetas de logs y de `estimate`); `model-parallel`, `heterogeneous_ddp`, `hetero`, `mp` y
  `single_gpu` son alias (`get_strategy`). `paravit train --strategy` acepta ambos y la CLI y el
  menú leen la lista del registro (`STRATEGIES`, que ahora contiene `model_parallel`).
- Las cuatro estrategias aceptan ya las mismas opciones: `--batch-size`, `--resume` e `--inspect`
  llegan a las que no las tenían (`--resume` a DDP, heterogéneo y model-parallel: cada rank
  carga el mismo `last.pt`; `--inspect` a DDP y heterogéneo, solo en el rank 0). Lo que una estrategia no puede
  cumplir da un error claro en vez de ignorarse: `--precision` y `--batch-size` en heterogéneo (su
  bucle es fp32 y el lote va por rank en `distributed.ranks`) e `--inspect` en model-parallel.
  `paravit train` gana `--batch-size`, `--resume` e `--inspect`, avisa si descarta `--precision` en
  heterogeneous y el menú ofrece la precisión también en ddp y model-parallel.
- Un lanzador distribuido sin `torchrun` (sin `RANK`/`WORLD_SIZE`) da un mensaje que lo explica en
  vez de un `KeyError`. `--model` actualiza también `model.name` de la config antes de validarla en
  todas las estrategias (antes solo en model-parallel): un YAML con `hf:...` y `pooling: cls`
  lanzado con `--model <timm>` ahora falla con un error claro en vez de ignorar el pooling, y en heterogéneo los reporteros de métricas
  quedan en el rank 0, como en DDP.

### Corregido

- Calidad y seguridad (avisos de SonarCloud y CodeQL en `main`):
  - la web solo importa carpetas bajo el home o los discos montados (`safe_import_folder`), para
    cerrar el *path injection* de CodeQL;
  - `scripts/export_kaggle_subset.py` toma las rutas del perfil de máquina y no de argumentos
    (S8707), y escribe en `<metadata_dir>/kaggle_subset_<n_train>_<n_val>/`;
  - un test comprobaba NaN con `loss == loss` (ahora `math.isnan`);
  - otro tenía un `assert` dentro de un `try` que lo silenciaba.

- Fuga de memoria al medir las activaciones de un modelo (`model_profile.saved_activation_gb`):
  el gancho de autograd devolvía el propio tensor, lo que crea un ciclo tensor ↔ `grad_fn` que
  nunca se libera, y cada modelo perfilado dejaba en memoria todas sus activaciones (0,5-1 GB a
  512 px). El estudio de arquitecturas del predictor llegaba a 9,7 GB y contribuyó a que
  `systemd-oomd` cerrara la sesión de escritorio; ahora no pasa de 2,9 GB, con los mismos valores.

- DDP en varios nodos: `DDPTrainer` envolvía el modelo con `device_ids=[rank]` (el rank global), de
  modo que con una GPU por nodo (VERODE) el rank 1 pedía `cuda:1`. Ahora usa el índice del
  dispositivo del modelo (`ddp_device_ids`), también en el entrenador heterogéneo. Se quita el
  comentario de `scripts/train_ddp.py` que sugería compartir GPU entre ranks (NCCL no lo admite).
- Resultados de test por run: la web y `paravit runs` asociaban todos los `test_*.csv` de la carpeta
  a cada run (cuatro runs de `medmnist_breast` mostraban el mismo F1 de test). Ahora cada run recibe
  solo su `test_<sello>.csv` (o `eval_<sello>.csv`); los demás quedan «sin asignar»
  (`RunInfo.unassigned_test_csv_paths`) y no se atribuyen a ningún run.
  Si la carpeta tiene un solo run, los CSV sin sello (p. ej. `test_best_epoch007.csv` del run de
  BigEarthNet del TFG) se le asignan. `scripts/eval.py --output` sin ruta escribe
  `<split>_<sello>.csv` en la carpeta de logs del run (como `--save-predictions` sin ruta); el
  runbook de VERODE lo usa.
- El entrenamiento heterogéneo elige la GPU con `local_rank % device_count`, como DDP, y su línea
  `Configuración:` dice la pérdida que entrena de verdad (`bce` o `bce+pos_weight`).
- `paravit runs` mostraba «Best Val F1» también en PANDA: ahora usa la métrica principal del run
  (QWK en PANDA, AUC en MedMNIST, F1 en el resto), con su nombre en una columna, y el valor de
  test de esa métrica.
- `scripts/eval.py` guarda el QWK en el CSV de test (clave nueva `qwk=` en la fila `# aggregate`,
  solo en tareas ordinales) y `src/results_summary.py` lo agrega; además lee la semilla del
  manifiesto `run_<sello>.json` cuando el log no la trae.
- La línea `Configuración:` de DDP, heterogéneo y paralelismo de modelo escribe ahora `seed=` y
  `loss=` con el mismo formato que la de `single` (claves nuevas; los parsers de la web no cambian).
  La etiqueta de la pérdida sale de `loss_log_label` (`src/training/losses.py`).
- `gpu_spec()` ya no casa por subcadena: «NVIDIA GeForce RTX 3060» (12 GB) devolvía la RTX 3060 Ti
  (8 GB). Ahora exige coincidencia exacta tras normalizar o un alias explícito (`_GPU_ALIASES`:
  variantes `Tesla V100-PCIE-32GB`, `A100-SXM4-40GB`…); una GPU que no está en la tabla da `None` y
  `paravit estimate` lo dice. Los nombres reales de T4, V100, 3060 Ti, 3090, 4090, A100, P100 y H100
  resuelven igual que antes; `RTX 3060`, `RTX 3090 Ti` o `A100` a secas dejan de resolver.
- `tests/unit/test_system_sampler.py` ya no falla si `CUDA_VISIBLE_DEVICES` está definida (Slurm,
  Kaggle).
- `.gitignore`: `logs/**/events_*.jsonl` y `logs/**/test_preds_*.npz` se ignoran de forma explícita
  (no se versionaban ni estaban ignorados); el manifiesto `run_<sello>.json` sigue versionándose.
- Documentación al día con el código: `infraestructura.md` (flujo de ramas en vez de
  `git push origin main`, 7 secciones de la web), `arquitectura.md` (secciones de la web, sin
  «Import», límite de 12 runs en Compare), `guia_de_uso.md` (subcomandos `predict`,
  `compare-preds` y `select-ensemble`; sin vista en español inexistente), `primeros_pasos.md`
  (`eval` con `--data-root`), `configs/README.md` (registro con «ustedes») y `AGENTS.md` (comandos
  y módulos nuevos). En `src/cli.py` solo textos de ayuda: ejemplo de `eval`, secciones de
  `dashboard` y alcance de `--precision`.
- `paravit benchmark` ya no supone BigEarthNet con otros datasets: los tamaños de split salen del
  dataset de la config (`data.name`; PANDA lee `splits.csv`, MedMNIST el `.npz`) o de
  `--train-size`/`--val-size`, y si no se pueden leer falla con un mensaje en vez de usar los de
  BigEarthNet; el perfil de I/O (`*.tif`, «Patches encontrados») y el prior empírico de F1 solo
  se muestran con BigEarthNet (con otro dataset, una línea «Sin prior calibrado»); la cabecera
  nombra el dataset. Se comprueba además que el benchmark usa `model.img_size`.
- Con `--model` distinto al de la YAML, el manifiesto del run (`config.model.name`) y los
  checkpoints ya reflejan el modelo efectivo: los checkpoints guardan `model_name` y
  `scripts/eval.py` lo usa si no se pasa `--model` (error claro si lo contradice o si un conjunto
  mezcla modelos; los checkpoints antiguos siguen cargando con la config).
- LLRD (`training.llrd_decay`) con cualquier modelo de timm: Swin (que figuraba como compatible
  pero no tiene `.blocks` y fallaba), ConvNeXt, EfficientNet, ResNet, DeiT-III, EVA… Los modelos
  que no son ViT se reparten en bloques con su propio `group_matcher()` (el mismo reparto que
  `--layer-decay` en timm), y su decay se reparte como si tuvieran 12 bloques: de la cabeza a la
  entrada cae lo mismo que en un ViT-S/B, sea cual sea la profundidad (5 grupos en MaxViT-T, 37
  en ConvNeXt-S). Antes, las CNN se entrenaban sin LLRD aunque la config lo pidiera: para
  reproducir los runs de ResNet-50 del TFG hay que poner `llrd_decay: 0.0` (como en
  `configs/models/resnet50.yaml`). El camino de los ViT no cambia (test *golden* intacto) salvo
  el *weight decay* de los *layer-scale* 1-D (ViT con `init_values`, DINOv2), que ahora no llevan.
- LLRD: CaiT y XCiT dejaban fuera del optimizador sus bloques de atención de clase (el "resto"
  se calculaba por nombre); ahora se comprueba que cada parámetro entrenable está en un solo
  grupo. Los parámetros 1-D (BatchNorm, layer-scale) ya no llevan *weight decay*, como en timm,
  y hay un aviso si algún grupo empieza por debajo de `lr_min` (el coseno le subiría la tasa).
- Test de Grad-CAM con backbone congelado: semilla fija (fallaba de vez en cuando).

### Experimentos

- Throughput en fp32 en la RTX 3060 Ti (24/11/2026, `docs/research/datos/throughput_fp32_3060ti.csv`):
  lo que acelera AMP frente a fp32 depende de la arquitectura, el lote y la resolución (×1,0 a
  ×3,4), no es un π fijo por GPU. A 512 px en fp32, 8 de 10 modelos no caben en 8 GB.

- PANDA, una T4 frente a dos en la misma máquina de Kaggle (24/11/2026): con la segunda T4, ViT-S
  acelera ×1,35 y Swin-T ×1,71, sin cambio de QWK (0,782-0,801 y 0,820-0,830). Con dos GPU manda la
  decodificación en CPU (4 vCPU al 100 %); el control con 2 procesos de carga por GPU es más lento
  (164 frente a 144 s/época), lo que descarta la contención. All-reduce medido entre las dos T4:
  4,05 GB/s (`docs/research/datos/allreduce_t4_kaggle.csv`). Logs en `logs/kaggle/panda/`.

- Predictor, otras resoluciones (23/11/2026): el modelo de dos términos calibrado a 512 px predice
  384 px con un 10 % de error; a 224 px hace falta un coste fijo por paso (d ≈ 20-30 ms), con el
  que el error baja del 43 % al 15 % (`fit_with_overhead`; `performance_model.md`, sección 8).
- PANDA, más semillas (23/11/2026): ViT-B 0,822 ± 0,003, Swin-T 0,821 ± 0,011, SwinV2-T
  0,820 ± 0,017, Swin-T con pérdida ordinal 0,827 ± 0,014 (+0,006, no significativo); el
  conjunto de 6 arquitecturas repetido con runs independientes da 0,852 y 0,846 de QWK de test
  (+0,017-0,023 sobre el mejor conjunto de una sola arquitectura).
- Predictor: con 13 arquitecturas medidas a 512 px (RTX 3060 Ti y T4), el tiempo no sigue a los
  FLOPs (error medio en validación cruzada 193 %); con un segundo término de memoria de
  activaciones baja al 10 %, y el coste relativo de las arquitecturas se transfiere a la T4
  desde las hojas técnicas con un 11 % de error (82 % con solo FLOPs), más un factor común de 1,49
  de causa sin identificar. El −40 % de ViT-S a 512 px en Kaggle no es la GPU (la T4 lo haría en
  ~77 s); la hipótesis es contención de CPU, pendiente de un experimento de control.
- PANDA, modelos grandes en Kaggle (2 × T4, semilla 42): SwinV2-T 0,835, ViT-B 0,823,
  ConvNeXt-S 0,811, MaxViT-T 0,806 y EfficientNet-B3 0,775 de QWK de test; ninguno supera a Swin-T
  de forma significativa, ni las variantes de Swin-T con pesos in22k o 25 épocas.
- PANDA, conjuntos de arquitecturas distintas elegidos solo en validación (predicciones de
  validación de los 21 runs): el mejor run de cada arquitectura, los 8 primeros, da **QWK de test
  0,858**, +0,029 [+0,013; +0,047] sobre el conjunto de tres semillas de Swin-T. Es el mejor
  resultado de PANDA en el proyecto.
- PANDA, criba de modelos a 512 px con la receta de la base (una semilla; los dos mejores, con
  tres): **Swin-T mejora el QWK de test de forma significativa**, 0,821 ± 0,011 frente a
  0,794 ± 0,012 del ViT-S (+0,027 [+0,008; +0,046]), con mejor exactitud (+0,058) y AUC de cáncer
  sí o no (+0,017). ConvNeXt-T (+0,002 con tres semillas), DeiT-III-S, EVA-02-S, EfficientNet-B0
  y EfficientNetV2-S empatan con la base; ResNet-50 queda por debajo (−0,075). Detalle en
  `docs/datasets/panda.md`; logs en `logs/local/panda/single/<modelo>/`.

## [1.3.0] - 2026-11-21

### Añadido

- Evaluación de un conjunto de checkpoints (*ensemble*): `scripts/eval.py` y `paravit eval` aceptan
  `--checkpoint` repetido y promedian las probabilidades de los modelos (cargados de uno en uno)
  antes de calcular métricas, umbral e informes. Con un solo checkpoint, nada cambia. Con
  conjunto, `--save-predictions` exige ruta explícita. Función pura `average_probabilities`.
- Limpieza de etiquetas fuera de pliegue (`src/data/label_noise.py`, `scripts/panda_oof.py`): crea
  pliegues de train estratificados, junta las predicciones fuera de pliegue y deja fuera de train las
  biopsias que se alejan de su etiqueta (val y test intactos). La web distingue los runs con otra
  partición (`data.splits`).
- OUSM contra etiquetas ruidosas (`training.ousm_k`, Xue et al. 2019): cada lote de entrenamiento
  ignora sus k muestras de mayor pérdida, con cualquier pérdida (CE, CE + EMD, BCE, focal). Solo
  actúa al entrenar, así que la `val_loss` sigue siendo comparable. Viene con
  `configs/train_panda_ousm.yaml` y con la etiqueta `OUSM k` en la web.

### Corregido

- `scripts/eval.py` y `paravit eval` aceptan `--data-root` (con la misma semántica que en
  entrenamiento: solo sustituye `data.root`), reutilizando `src/training/config_overrides.py`.
- `PandaDataset` ya no provoca el aviso de NumPy por array no escribible: copia el array que
  entrega PIL antes de pasarlo a `torch`. Los valores del Dataset no cambian.

### Dependencias

- 17 paquetes al día (PR #213 de Dependabot): numpy 2.5.5, pandas 3.1.1, plotly 7.1.0, matplotlib
  3.11.2, pyarrow 26, timm 1.0.31, transformers 5.23, typer 0.29, tqdm 4.70, tensorboard 2.21,
  pytest 9.2, ruff 0.17.5 y otros. Validado con la suite completa, una época de PANDA en GPU con
  el entorno viejo y el nuevo (mismas métricas y tiempo) y un recorrido de la web con `AppTest`.

### Experimentos

- PANDA con limpieza de etiquetas fuera de pliegue (5 pliegues, umbral de 1,5 grados, 11,7 % de
  train fuera), tres semillas a 512 px: QWK de test 0,779 ± 0,012 frente a 0,794 ± 0,012 de la
  base (*bootstrap* −0,015 [−0,032; +0,000]; conjunto de tres, −0,038). Empeora: quita uno de cada
  cinco ejemplos de los grados 3-5. Logs en `logs/local/panda/single/` y análisis en
  `docs/datasets/panda.md`.
- PANDA con OUSM (k = 2 de 16), tres semillas a 512 px: QWK de test 0,793 ± 0,006 frente a
  0,794 ± 0,012 de la base (*bootstrap* −0,001 [−0,014; +0,013]). No ayuda. Logs en
  `logs/local/panda/single/` y análisis en `docs/datasets/panda.md`.
- PANDA, tres semillas de la base a 1.024 px en Kaggle (2 × T4, DDP) frente a las tres locales a
  512 px. El QWK de test no mejora de forma significativa (0,804 ± 0,017 frente a 0,794 ± 0,012;
  *bootstrap* +0,010 [−0,010; +0,030]). Sí mejoran la exactitud (+0,030) y el AUC de ISUP ≥ 1
  (+0,014). Se sigue a 512 px. Logs en `logs/kaggle/panda/ddp/` y análisis en
  `docs/datasets/panda.md`.

## [1.2.1] - 2026-11-21

### Seguridad

- setuptools 81 → 84.2.1 (cierra GHSA-xmj3-9gf7-h52w y GHSA-h35f-9h28-mq5c / PYSEC-2026-3447): la
  auditoría de la CI ya no ignora ningún aviso. Comprobado con torch 2.15, tensorboard 2.20 y la
  suite. `uv.lock` recoge la versión 1.2.0 del proyecto.

## [1.2.0] - 2026-11-20

### Añadido
- PANDA a 1024 px en Kaggle (2 × T4, DDP): control a 512 px igual que en local (0,801 frente a
  0,794 ± 0,012) y base a 1024 px con QWK 0,821 en test, el mejor run hasta ahora (una semilla; la
  ordinal a 1024 da 0,806). Logs en `logs/kaggle/panda/`, tablas en `docs/datasets/panda.md` y
  contraste del predictor en `docs/performance_model.md` (subestima el tiempo en T4: −40 % a 512,
  −16 % a 1024).
- Kernel de entrenamiento de Kaggle por lotes (`BATCHES`/`BATCH` en `kaggle/panda_train/run.py`);
  lote `seeds_1024` con las semillas 43 y 44 de la base a 1024 px.
- `--seed` y `--data-root` en `paravit train` y en todos los scripts de entrenamiento (DDP,
  heterogéneo y paralelismo de modelo; antes solo en el de una GPU), con la sobrescritura de la
  config en un único sitio (`src/training/config_overrides.py`). El menú los ofrece en las opciones
  avanzadas.
- Incorporación de colaboradores: `CONTRIBUTING.md` (ramas protegidas, ramas largas `tfg/<nombre>`,
  commits, definición de hecho, pre-commit, revisión y releases), `docs/primeros_pasos.md` (guía
  paso a paso con un primer entrenamiento en BreastMNIST, mapa del código, protocolo de
  comparación de modelos y licencias), plantillas de incidencias (fallo y propuesta; las
  vulnerabilidades van al aviso privado) y sección «Colaborar» en el README. La plantilla de PR
  añade tests, credenciales y licencias.
- Entrenamiento en Kaggle (2 × T4): kernels en `kaggle/` para generar los mosaicos de PANDA desde
  los datos de la competición y para entrenar con DDP y evaluar en test una lista de experimentos
  (`timings.csv` para contrastar el predictor). La partición se comprueba por md5 contra la local.
  `scripts/kaggle_push.sh` rellena el usuario de Kaggle al lanzar, para no publicarlo en el repo.
- Backbones que no son de timm: `BackboneSpec` y registro por nombre (`src/models/backbones.py`),
  adaptador genérico `hf:<repo>` de Hugging Face `transformers` (pooling `model.pooling`, media de
  tokens por defecto) e I-JEPA ViT-H/14 (`ijepa_vith14_1k`, `ijepa_vith14_22k`, licencia CC BY-NC 4.0
  con aviso al construirlo). Los nombres que no están en el registro siguen siendo timm, sin
  cambios. `transformers` es opcional (`uv sync --extra hf`).
- `model.freeze_backbone: true` (sonda lineal): solo se entrena la cabeza; el validador comprueba
  también `model.pooling` y rechaza los backbones no timm con paralelismo de modelo.
- Guía [docs/modelos/README.md](docs/modelos/README.md): cómo añadir un modelo, sonda lineal frente
  a ajuste fino, protocolo de comparación y licencias. Un nombre mal escrito (ni timm ni registrado)
  da un error que lista los backbones registrados. Probado con `transformers` 5.12 real (modelo
  I-JEPA diminuto desde config; el test se salta si no está instalado).
- Adaptador `hf:`: sin *pooler* ni `mask_token` entrenable (DDP fallaba por parámetros sin
  gradiente), la media excluye `[CLS]` y *register tokens*, `eval.py` y el benchmark respetan
  `model.pooling`, y Grad-CAM funciona con `freeze_backbone`. La línea `Configuración:` añade
  `freeze_backbone=` y `backbone=`; la validación del predictor ignora las sondas lineales.

- La web conoce el dataset y la métrica de cada run. Cada entrenamiento escribe un manifiesto
  `run_<ts>.json` (lo de `run_start` más el comando; unos KB, se versiona) por el mismo observador
  que los eventos, y `scripts/backfill_run_manifests.py` lo genera para los runs viejos (de sus
  eventos o de la línea `Configuración:`; se ejecutó sobre `logs/`). El evento `run_start` gana
  `ordinal`. Un lector común (`src/web/run_meta.py`) saca dataset, tarea, métrica principal,
  pérdida, semilla, hospital, color y resolución del manifiesto, de los eventos o del log.
- Etiquetas de run que distinguen semilla, pérdida, hospital, color y resolución
  (`… vit_small [amp] · ce_emd · seed 43 · train: karolinska · color 0.2 · 512px`), con los
  segundos si dos runs coincidirían; la barra lateral las muestra enteras.
- Overview, Run results y Compare usan la métrica principal de cada run (QWK en PANDA, AUC en
  MedMNIST, F1 en BigEarthNet), con su curva (incluida `val_qwk`) y la pérdida real en los títulos.
  Los indicadores del Overview son por dataset. Los paneles de BigEarthNet solo salen para este
  dataset; los demás tienen una vista genérica (tarea, clases, tamaños, hospitales, distribución de
  clases y miniaturas del panel del monitor, si el run guardó `inspect_*`).
- *Compare* agrupa los runs que solo difieren en la semilla: media ± desviación en la tabla y curvas
  con banda; trabaja con un dataset cada vez, hasta 12 runs, con columnas de semilla, hospital,
  color y resolución.

### Corregido
- Calidad (SonarCloud, PR a `main`): la línea de comando del manifiesto se compone con una función
  propia de presentación (`command_line`, nunca se ejecuta) en vez de `shlex.join`, que el análisis
  marcaba como inyección de comandos; la media de tiempos de *Compare* detecta NaN con `math.isnan`
  y no con `s == s`; `manifest_from_log` baja de complejidad.
- **`--seed` en DDP cambia también el orden de los datos**: el `DistributedSampler` (y el del
  heterogéneo) barajaba siempre con la semilla 0, así que las repeticiones con otra semilla solo
  cambiaban la inicialización y los aumentos. Ahora usan `training.seed`, igual en todas las
  ranks (`sampler_seed`). Afecta a la comparación entre semillas de los runs DDP anteriores.
- El manifiesto `run_<ts>.json` sanea los valores como los eventos (un NaN o una fecha en el YAML
  ya no impiden escribirlo) y no deja un `.tmp` en `logs/` si la escritura falla. La ayuda de
  `--data-root` aclara que solo cambia `data.root`.
- **Checkpoints DDP y de paralelismo de modelo cargables en `eval.py`**: `Trainer` guardaba el
  `state_dict` del envoltorio (prefijos `module.` de DDP y `base.` de `ModelParallelViT`), así que
  `scripts/eval.py` no cargaba esos checkpoints (falló en los tres runs de Kaggle del 20/11). Ahora
  se guardan los pesos del clasificador suelto y la carga (evaluación y reanudación) acepta los
  checkpoints antiguos con prefijo. El kernel de Kaggle copia solo los logs que escribe.
- `--epochs 1` ya no falla con los configs que traen `warmup_epochs: 1`: si `--epochs` deja
  `epochs <= warmup_epochs`, se baja `warmup_epochs` a `epochs - 1` (mínimo 0) y se avisa por el log.
  Un YAML con esa combinación sigue fallando en el validador.
- Documentación desfasada: el recuento de pruebas del README y de la guía de uso (411 → más de 1.200),
  el tiempo de la batería en `AGENTS.md` (~10 s → ~1,5 min) y la ruta de los logs en el mapa del código
  (lleva el dataset).
- «Fastest epoch» del Overview marcaba 0,0 min porque mezclaba datasets (MedMNIST tarda ~1,4 s por
  época): ahora es del dataset en curso y se muestra en segundos si dura menos de un minuto.
- Los soportes por clase de BigEarthNet ya no se aplican a runs de otro dataset (Per-class) y la
  descripción de Confusions deja de decir «19 clases» fuera de BigEarthNet. La vista *Live* nombra
  el QWK.

### Seguridad
- torch 2.11 → 2.15 (torchvision 0.29, CUDA 13.2), que corrige CVE-2025-3000. Validado en la
  RTX 3060 Ti local: suite completa en verde (golden incluido) y PANDA a 512 px con el mismo
  tiempo por época (~82 s) y el mismo QWK que 2.11 dentro del ruido. Verode sigue con su torch
  2.7.1+cu118 instalado aparte (ver `docs/infraestructura.md`). La auditoría ya no ignora el aviso.
- Dependencias con vulnerabilidades conocidas actualizadas en `uv.lock` (pillow 13, tornado,
  starlette, urllib3, jupyter-server, jupyterlab, mistune, filelock y otras; streamlit sube a
  1.67 porque lo exige pillow 13). torch se queda en 2.11 hasta validar 2.13 en las GPU.
- El job `audit` de la CI pasa a bloquear: cero avisos salvo cuatro aceptados con su motivo en
  `ci.yml` (torch.jit, que no se usa, y dos de setuptools al construir paquetes).

## [1.1.0] - 2026-11-20

Primera versión posterior al TFG: soporte multi-dataset (fichas `DatasetSpec` y tareas), MedMNIST,
PANDA con clases ordenadas y QWK, observabilidad del entrenamiento (flujo de eventos, vista *Live*,
monitor de predicciones e *Inspector* en la web), evaluación clínica en test y perfilado automático
de modelos de timm en el predictor.

### Añadido
- El Inspector de la web lee las predicciones de test: si el run tiene `test_preds_<ts>.npz`,
  ofrece la fuente «Test (eval)» junto a «Validation (monitor)» en Curves, Clinical, Calibration y
  Subgroups; en tareas ordinales, Clinical muestra la tabla de cortes «grado ≥ k». `eval
  --save-predictions` sin ruta (`--save-predictions-auto` en `paravit.py eval`) guarda ese fichero
  en la carpeta de logs del run con su sello, deducido del checkpoint con la estructura del
  *builder* (`checkpoint.dir` y `output.env`; carpeta con sello o `checkpoint_epoch_*.pt` antiguos, con
  aviso si es ambiguo) o el de la evaluación si no se puede. El `.npz` guarda `threshold_source` y la
  web avisa si el umbral se eligió sobre el propio test. La web solo abre ficheros dentro de `logs/` y carga el `.npz` con `allow_pickle=False`.
- Seguridad y calidad del repositorio: `SECURITY.md` (aviso privado de GitHub, alcance y reglas),
  Dependabot semanal agrupado (`uv` y `github-actions`, hacia `develop`), análisis CodeQL de Python
  (`.github/workflows/codeql.yml`), `permissions: contents: read` y `concurrency` en CI, job
  `audit` con `pip-audit` sobre `uv export` (informativo por ahora: el lock tiene avisos en
  dependencias de desarrollo) y hook de gitleaks en `pre-commit`. Historial escaneado: sin secretos.
- PANDA, mejoras y generalización entre hospitales (18-19/11/2026, 14 runs): con tres semillas,
  base 0,794 ± 0,012 y pérdida ordinal 0,802 ± 0,009 de QWK en test, sin mejora clara (con una
  sola semilla parecía +0,025); el color tampoco mejora. Cortes clínicos (ISUP ≥ 1 y ≥ 2) y
  entrenamiento en un hospital evaluado en el otro (QWK 0,81 → 0,55 y 0,75 → 0,37; ni la ordinal
  ni el color evitan la caída). Runs en `logs/local/panda/` y tablas en `docs/datasets/panda.md`.
- Pérdida ordinal `ce_emd` para clases ordenadas (`DatasetSpec.ordinal`): entropía cruzada +
  `training.emd_weight` × EMD al cuadrado entre la distribución predicha y la real (Hou et al.
  2017), compatible con mixup y suavizado; misma cabeza y predicción. Config
  `configs/train_panda_ordinal.yaml`. El builder pasa a `build_criterion` la tarea de la ficha
  (antes la reconstruía por nombre y perdía `ordinal`).
- Evaluación en test más clínica: `eval --save-predictions RUTA.npz` guarda probabilidades,
  objetivos, umbral, clases, tarea y variables de grupo por muestra (`save_predictions` /
  `load_predictions` en `src/analysis/io.py`); si el dataset expone `groups()` imprime n, exactitud,
  F1, AUC (y QWK) por grupo, y en tareas ordinales una tabla de cortes «grado ≥ k» con sensibilidad,
  especificidad, VPP, VPN y AUC (`src/analysis/clinical.py`). Las líneas anteriores de `eval.py` no
  cambian (las secciones nuevas van después).
- PANDA: `data.color_jitter` (aumentos de color solo en train, `ColorJitter` con hue = s/4;
  0 = desactivado, idéntico a antes), `data.providers` (filtra la partición por centro y split,
  para entrenar en un hospital y evaluar en el otro; `class_counts` lo respeta) y las configs
  `train_panda_color.yaml`, `train_panda_radboud.yaml` y `train_panda_karolinska.yaml`.
- El `PredictionMonitor` escribe `groups.npz` cuando el dataset de validación expone `groups()`
  (también envuelto en `Subset`), alineado con `monitor_set.npz`: la vista *Subgroups* ya tiene
  datos en PANDA (variable `data_provider`).
- Revisión sobre medición clínica del cáncer de próstata (`docs/research/medicion_clinica_prostata.md`):
  grado Gleason/ISUP, variabilidad entre patólogos, métricas de los modelos de IA con cifras publicadas y
  lista de requisitos para un dataset clínico nuevo.
- PANDA, línea base (02/11/2026): mosaicos del dataset completo y primer entrenamiento a 512 px
  (ViT-S, RTX 3060 Ti): QWK 0,781 en test, 0,745/0,760 por centro. Run y tabla en
  `docs/datasets/panda.md`.
- Dataset PANDA (`panda`, multiclase ordinal ISUP 0-5, QWK, 512 px): ficha y lector (`src/data/panda.py`), mosaicos de
  tiles con más tejido (`src/data/wsi.py`, puro NumPy), `scripts/prepare_panda.py` (idempotente,
  paralelo, tolerante a TIFF ilegibles, `--make-splits`), partición 70/15/15 estratificada por
  centro y grado (semilla 42, por biopsia), `configs/train_panda.yaml`, ficha
  `docs/datasets/panda.md` y dependencias `tifffile` e `imagecodecs`. El Dataset expone
  `data_provider` para el futuro `groups.npz`. La ficha declara clases ordenadas (QWK y
  `select_by: qwk`) y el config entrena a 512 px (`model.img_size`). La partición ordena cada
  estrato por una huella `sha256(semilla:id)`, estable si se quitan unas pocas biopsias.
- Clases ordenadas: `DatasetSpec.ordinal` (solo multiclase) añade el kappa cuadrático ponderado
  (`metrics.quadratic_weighted_kappa`, `qwk`) a las métricas de la tarea, la columna `val_qwk` del
  CSV por época (NaN en los demás datasets), `select_by: qwk` y la línea `QWK` de `eval.py`. La
  tarea sigue llamándose `multiclass` aguas abajo (inspección, web).
- `model.img_size`: el *backbone* de timm se construye para otro lado de entrada (p. ej. 512 px
  para los mosaicos de PANDA) en las cuatro estrategias y en `eval.py`; los resúmenes de torchinfo
  usan ese tamaño (`input_size`), igual que el benchmark (modelo y lotes sintéticos). Con CNNs la
  clave se ignora al construir (aceptan cualquier tamaño). Sin la clave, el comportamiento no cambia.
- Selección del mejor checkpoint: una métrica indefinida (NaN) en la primera época ya no deja el run
  sin checkpoint, y un mejor valor negativo (QWK por debajo del azar) se informa en los eventos en
  vez de salir como *n/a*.
- Revisión bibliográfica del dataset PANDA (`docs/research/panda.md`): formato, licencia, métrica,
  soluciones ganadoras, ViT, problemas conocidos e implicaciones para el proyecto.
- Roadmap: el dataset del tutor es PANDA (biopsias de próstata, grado ISUP); estado de la
  descarga, primer prototipo de mosaicos y decisiones pendientes.
- Diagrama genérico del patrón Factory (`docs/diagramas/multidataset/factory.puml`), junto a los
  de Strategy y Registry.
- Alertas (`src/training/alerts.py`): reglas puras y un `AlertMonitor` que escribe eventos `alert`
  (`level` warning/critical, `code`, `message`, `epoch`, `batch`, `value`, `threshold`, `group`)
  para `nan_loss`, `loss_divergence`, `overfitting`, `grad_explosion`,
  `update_ratio_out_of_range`, `dataloader_bound`, `gpu_memory_high`, `gpu_temp_high` y
  `throughput_drop`. Una vez por (código, grupo) y se re-arma al desaparecer la condición;
  umbrales en `monitor.alerts` (validados), activas por defecto con el flujo de eventos. No
  fuerzan cálculo por batch ni alteran el entrenamiento (test de invariancia). `JsonlEventSink`
  gana `subscribe` para observar los eventos que otros productores emiten. Contrato en
  `docs/inspeccion.md`.
- Alertas: `grad_explosion` también sobre la norma total del gradiente antes del recorte
  (`Trainer.last_grad_norm`, solo con *batch hooks*; los tres bucles), ignora los pasos que el
  `GradScaler` salta, y el par (código, grupo) solo se da por emitido tras escribir el evento.
- Histogramas de gradientes por grupo de capas (gradientes del último batch de cada época) en el
  evento `histograms`, que ahora lleva `kind: "weights" | "gradients"`.
- `pytest.ini`: `tmp_path_retention_policy = failed` y `tmp_path_retention_count = 1`, para que
  los directorios temporales de los tests (con checkpoints) no llenen `/tmp`.
- Web, Inspector: vistas clínicas. **Curves** con intervalos de confianza *bootstrap* (macro y por
  clase; 200/1000/2000 remuestras, semilla fija, cacheados); nueva vista **Clinical** (umbral
  manual, óptimo de validación, sensibilidad objetivo o Youden; sensibilidad, especificidad, VPP,
  VPN, F1 y 2×2 con IC, prevalencia editable, ROC con el punto); **Calibration** con pendiente,
  intercepto, ECE adaptativa y por clase; **Subgroups** (solo con el `groups.npz` opcional,
  documentado en `docs/inspeccion.md`, `load_groups` en `src/analysis/io.py`); **Alerts** y banner
  de alertas en Inspector y Live a partir de los eventos `alert` (con `group`); selector
  pesos/gradientes en **Layers** (`histograms.kind`). Helpers en `src/web/inspector_stats.py`.
- `paravit report <run>` (`src/reporting/`): informe HTML autocontenido de un run (un solo
  fichero, plotly.js una vez, imágenes en base64) con resumen y entorno, curvas de entrenamiento,
  rendimiento y GPU, alertas, evaluación con IC95 *bootstrap* (semilla anotada), ROC/PR, calibración
  (pendiente e intercepto), puntos de operación, peores errores, Grad-CAM, dinámica y lista
  TRIPOD+AI con cada ítem documentado, parcial o pendiente. `<run>` es un `events_*.jsonl`, la
  carpeta del run o un sello. Degrada indicando qué flag activar. `report_*.html` se ignora en git.
- Estadística para publicación en `src/analysis/` (solo NumPy): intervalos de confianza
  *bootstrap* (`bootstrap_ci`, `metrics_with_ci` con AUC, AP, F1, sensibilidad, especificidad,
  exactitud, ECE y Brier; ruta vectorizada), pendiente e intercepto de calibración, ECE por clase
  y ECE adaptativo, punto de operación clínico (sensibilidad objetivo, Youden, VPP/VPN por
  prevalencia) y métricas por subgrupo con brecha máx-mín. No cambia ninguna función existente.
  Descrito en `docs/inspeccion.md` y `docs/arquitectura.md`.
- `docs/research/inventario_herramientas_observabilidad.md`: inventario funcionalidad a
  funcionalidad de 14 herramientas de observabilidad, matriz comparativa, requisitos de imagen
  médica y lista priorizada; la segunda ola de la fase 4 sale de ahí.
- Web: página **Inspector** (system, performance, predictions, errors, curves, calibration,
  dynamics, embeddings, explain, layers) para analizar un run en vivo y a posteriori a partir de
  `events_*.jsonl` e `inspect_<ts>/`. `EventsFollower` reconoce `system`, `layers`, `histograms`,
  `monitor_start` e `inspection` (acotados en memoria). Helpers puros en
  `src/web/inspector_data.py`; fixture `tests/fixtures/make_inspector_run.py`.
- Muestreo de sistema (`src/training/system_sampler.py`): un `TrainingListener` que, mientras el
  run está vivo, añade al flujo de eventos un evento `system` cada `monitor.system_interval_s`
  segundos (5 por defecto; 0 lo desactiva) con, por GPU visible, uso, memoria, potencia,
  temperatura y reloj SM (NVML) y, del equipo y del proceso, CPU y RAM (`psutil`). Respeta
  `CUDA_VISIBLE_DEVICES`; sin NVML o sin GPU emite `gpus: []`; los errores se avisan una vez y
  nunca detienen el entrenamiento. Lo cablea el builder en rank 0 junto al `JsonlEventSink`. Las
  GPU se identifican por UUID (NVML y CUDA numeran distinto), de modo que `index` es `cuda:N`;
  cada entrada lleva `uuid`. La medida de energía (`_PowerSampler`) usa el mismo criterio.
- Rendimiento por batch (`src/training/throughput.py`, `StepTimer`): espera del DataLoader y tiempo
  de paso con `time.perf_counter()` (sin `cuda.synchronize`). Los *batch hooks* reciben
  `data_time_s`, `step_time_s` y `samples_per_s`, y el resultado de `train_epoch` añade
  `samples_per_s` y `data_wait_frac`, que salen en `epoch_end.train`. Lo usan los tres bucles
  (`Trainer`, heterogéneo y `--trace deep`); el CSV de épocas no cambia de columnas.
- Paquete `src/analysis/` (solo NumPy, sin torch ni Streamlit) para analizar los datos de
  inspección en la web: curvas ROC/PR por clase con macro y micro, barrido de umbral (misma
  definición de F1 que `training/metrics.py`), calibración (ECE, MCE, Brier, diagrama de
  fiabilidad), matriz de confusión con índices por celda, cartografía de datos, *flips* entre
  épocas, peores errores, proyección 2D (PCA; UMAP opcional) y lector del directorio
  `inspect_<ts>/`. Generador de fixtures sintéticos que cumplen el contrato
  (`tests/fixtures/make_inspect_fixture.py`). Descrito en `docs/arquitectura.md`.
- Monitor de predicciones (`--monitor` en los scripts y en `paravit train`, o `monitor.enabled`):
  en cada época guarda en `inspect_<ts>/` las probabilidades, la pérdida por imagen, los
  *embeddings* y Grad-CAM (ViT y CNN) de un subconjunto fijo de validación con miniaturas, y las
  probabilidades de toda la validación; `LayerStatsMonitor` registra normas de gradiente y peso,
  ratio de actualización e histogramas por grupo de capas. No altera el entrenamiento (test de
  pesos idénticos). Coste en DermaMNIST (512 muestras, 16 mapas): ~0,6 s por época, fuera del
  tiempo medido.
- Contrato de la inspección del entrenamiento (`docs/inspeccion.md`): eventos de sistema,
  rendimiento por batch, monitor de predicciones por muestra, Grad-CAM y capas; sección `monitor:`
  validada en la config; `JsonlEventSink.emit()` para otros productores del flujo; los datos de
  inspección (`logs/**/inspect_*/`) no se versionan.
- Fuentes PlantUML de los diagramas del diseño multi-dataset en `docs/diagramas/multidataset/`.
- Flujo de eventos de cada run (`events_<ts>.jsonl`, esquema v1 en `docs/eventos.md`): inicio
  con configuración y huella del entorno (host, versiones, commit, GPUs), épocas, batches (con
  el monitor de batches), parada temprana y fin, también si el entrenamiento falla. Lo escribe
  rank 0 con *flush* por línea, para seguir el run en vivo; un hilo aparte escribe un `heartbeat`
  cada 30 s, y un error de escritura nunca detiene el entrenamiento. `EpochController` admite observadores
  (`TrainingListener`, `add_listener`); el bucle y sus resultados no cambian.
- Tests de `LayerHooksDecorator`, de los metric reporters y de `batch-table` + `batch-monitor`.
- Auditoría de observabilidad (`docs/roadmap.md`) y revisión del sector en
  `docs/research/observabilidad_entrenamiento.md`: seguimiento en vivo, formato de eventos e
  interpretabilidad de ViT en imagen médica. Esquema v1 del flujo de eventos en `docs/eventos.md`.
- Web: pestaña **Live** para seguir un entrenamiento en curso. Lee de forma incremental (por
  desplazamiento de bytes) el flujo `logs/<env>/…/events_<sello>.jsonl` (esquema v1: `run_start`,
  `epoch_start`, `batch`, `epoch_end`, `early_stop`, `run_end`) y muestra estado (running,
  completed, early_stopped, failed, interrupted, stalled), progreso y ETA, KPIs, curvas por época, loss por
  batch y la config y el entorno del run. Se refresca con `st.fragment(run_every=…)`, con
  interruptor Live/Pause e intervalo de 2/5/10/30 s; la web sigue siendo solo de lectura. Lector
  puro en `src/web/events_reader.py`; `RunInfo.events_path` asocia el JSONL al run por el sello.
- MedMNIST con 3 semillas: media ± desviación en test (`docs/datasets/medmnist.md`). `--seed` en
  `train_single_gpu.py` (se escribe en el log) y `scripts/summarize_runs.py` para agregar los
  resultados de test de runs repetidos.
- Perfilado automático de modelos (`src/model_profile.py`): `paravit estimate` y la pestaña
  *Estimate* de la web funcionan con cualquier modelo de timm, no solo con los seis de la
  tabla. Parámetros y FLOPs se miden con `torch.utils.flop_counter` en el dispositivo `meta`
  (sin pesos ni GPU; con CPU como respaldo) y coinciden con la tabla a ≤3,6 %. La memoria de
  activaciones se estima por regla y se marca como no calibrada. Nuevas opciones del CLI:
  `--in-chans`, `--num-classes` e `--img-size`.
  La búsqueda en la tabla es exacta (`wide_resnet50_2` ya no se confunde con `resnet50`), un
  modelo de la tabla con otro `in_chans`/`img_size` se perfila, y los modelos perfilados avisan
  de que la MFU (tiempo y energía) no está calibrada para su arquitectura y de que la confianza
  de la calidad esperada es baja.
- `docs/research/estado_del_arte_prediccion.md`: revisión del trabajo relacionado sobre predicción del
  rendimiento del entrenamiento (Paleo, Habitat, Daydream, DS-Analyzer, NeuSight…) y posibles contribuciones.
- Web: curva de AUC de validación en *Run results → Curves* (con la mejor época marcada) y
  *Best Val AUC* en las métricas y en el veredicto, solo para runs cuyo `epoch_metrics_*.csv`
  trae `val_auc`; los runs anteriores se ven igual que antes. En *Compare*, `val_auc` se puede
  superponer y la tabla resumen muestra *Best Val AUC* si algún run seleccionado lo tiene.
- Web: filtro por dataset en el selector de runs de la barra lateral (solo aparece cuando hay
  runs de más de un dataset).
- Test de humo de la web con `streamlit.testing` (AppTest): renderiza las cinco secciones con un
  run de BigEarthNet y otro de MedMNIST como run activo.
- Arnés de trabajo con IA versionado (`docs/flujo_ia.md`): agentes de proyecto con modelo por
  rol (`.claude/agents/`), skills (`/estado`, `/cerrar-bloque`, `/revisar-pr`, `/nuevo-dataset`),
  hooks (estado del proyecto al abrir sesión, ruff al editar Python, bloqueo de commits con
  atribución de IA) y permisos de proyecto (`.claude/settings.json`).
- Sección "Estado actual" en `docs/roadmap.md` para retomar el proyecto desde cualquier sitio.
- ruff como dependencia de desarrollo (`[tool.ruff]`: solo errores reales), lint en CI,
  `.pre-commit-config.yaml` y plantilla de PR con checklist.
- `training.select_by: auc`: elige el checkpoint y el early stopping por el AUC de validación
  (sin umbral), útil cuando las clases son tan raras que el F1 a 0,5 se queda en cero. El AUC de
  validación se calcula en cada época y se escribe como `val_auc` en `epoch_metrics_*.csv`.
- El checkpoint guarda el umbral óptimo elegido en validación (`metrics.optimal_threshold`).
- MedMNIST: cuatro datasets médicos (`medmnist_breast`, `medmnist_derma`, `medmnist_path`,
  `medmnist_chest`) que cubren las tareas binaria, multiclase y multi-etiqueta, con 1 o 3
  canales. Incluye script de descarga con verificación MD5 y configs locales.
- AUC macro (ROC) en `eval.py`, definido como en el evaluador de MedMNIST.
- Los runs de datasets distintos de BigEarthNet se guardan en `logs/{env}/<dataset>/...` (la
  ruta de BigEarthNet no cambia) y la línea `Configuración:` del log incluye `dataset=`.
- Soporte multi-dataset: ficha de dataset (`DatasetSpec`) y registro por nombre; el config
  elige el dataset con `data.name` (por defecto `bigearthnet`, sin cambios para los configs
  existentes). Guía para añadir datasets en `docs/datasets/README.md`.
- Tareas `multilabel`, `binary` y `multiclass` (`src/training/tasks.py`): pérdida, suavizado,
  predicciones, métricas y búsqueda de umbral según el tipo de problema.
- El modelo acepta un número de canales de entrada distinto de 3 (`in_chans`).
- Tests de caracterización que fijan los números exactos del entrenamiento y test de punta a
  punta con un dataset multiclase de un canal y otro binario.
- `AGENTS.md`, `docs/roadmap.md` y este `CHANGELOG.md`.

### Cambiado
- Checkpoints por run (20/11/2026): cada run guarda en su carpeta
  `checkpoints/.../<modelo>/<DDMMYYYY_HHMMSS>/` y por defecto solo conserva `best.pt` y `last.pt`
  (antes, un `checkpoint_epoch_NNN.pt` por época mejorada, todos los runs del modelo mezclados; llenó
  el disco el 19/11/2026). Evita mezclar runs y deja dos ficheros por run (~0,5 GB con ViT-S), pero
  los runs se acumulan y hay que limpiar los viejos a mano. Nueva clave `checkpoint.keep` (`best_last` | `all`, validada) y escritura
  atómica. `eval`, `--resume` y el menú entienden ficheros antiguos, `best.pt`/`last.pt` y carpetas
  de run (`resolve_checkpoint`). `last.pt` guarda la época global, el `GradScaler`, la mejor métrica y
  la paciencia, y `--resume` los restaura; si falla su escritura se avisa y se sigue. Mismas reglas en las cuatro estrategias (DDP: solo rank 0).
- `.gitignore`: `checkpoints/runs` y `checkpoints/local` (copias de checkpoints y predicciones de
  test por run; en el equipo local son enlaces al SSD).
- Web: se eliminan `DashboardContext.refresh_interval` (nadie lo usaba) y los comentarios
  engañosos sobre un refresco en vivo que no existía.
- `eval.py` aplica a test el umbral elegido en **validación** (el del checkpoint, o ajustado sobre
  val en checkpoints antiguos); antes lo ajustaba sobre el propio test, lo que inflaba el "F1 con
  umbral óptimo". `--threshold-from test` mantiene el comportamiento anterior. El CSV de test
  indica `threshold_source` y la web lo muestra.
- AUC por rangos vectorizado (de ~32 s a ~0,2 s a escala de BigEarthNet).
- Trainers (single, DDP, heterogéneo, model-parallel), deep tracing, `eval.py`, benchmark y
  estudio de convergencia dejan de asumir BigEarthNet. Para BigEarthNet los resultados son
  idénticos: verificado en GPU (vit_tiny, subset, semilla fija) con single, DDP, paralelismo de
  modelo y heterogéneo GPU+CPU, comparando todos los CSV y el log contra el código anterior.
- `model.num_classes` pasa a ser opcional: sale de la ficha del dataset; si se indica, debe
  coincidir. El validador comprueba la pérdida y `pos_weight` según la tarea.
- `src/data/dataset.py` pasa a `src/data/bigearthnet.py`; `BigEarthModel` pasa a
  `TimmClassifier` (se mantienen los alias antiguos).
- Las métricas de validación se calculan en un único sitio (`Trainer._evaluate`), que DDP
  reutiliza; antes estaban duplicadas.
- `eval.py` usa la misma búsqueda de umbral que el entrenamiento: en caso de empate prefiere 0,5
  (antes elegía el umbral más bajo). En tareas sin umbral no escribe `f1_opt`/`threshold`.
- Cambios mínimos de comportamiento, documentados:
  - el trainer heterogéneo predice con `> 0.5` como los demás (antes `>= 0.5`); solo difiere si
    un logit es exactamente 0;
  - `pos_weight` se aplica también con los alias de la pérdida (`bcewithlogits`), que antes lo
    ignoraban sin avisar.
- El validador rechaza `select_by: f1_optimal` en tareas sin umbral y nombres de dataset en
  mayúsculas.

### Corregido
- Importación de runs en la web: la comprobación de que el destino queda dentro de `logs/` usaba
  un prefijo de texto (aceptaba `logs_evil/` vía enlace simbólico); ahora usa `is_relative_to`.
- La línea `Configuración:` del log muestra la pérdida real de la tarea cuando el YAML no define `training.loss`
  (`ce` en multiclase, antes `bce`), con el helper `configured_loss_name`.
- `PrecisionRecallReporter` imprime también `qwk` (datasets ordinales) y `auc` por época; el parser de la web ignora
  esas líneas.
- `--trace deep` con `batch-table` ya alimenta a `--layers batch-monitor`: el bucle propio de
  `DeepTracingDecorator` no llamaba a los batch hooks del `Trainer` y `batch_metrics_*.csv`
  quedaba solo con la cabecera. Llama a los hooks con el mismo diccionario que
  `Trainer.train_epoch`; ningún cálculo cambia (los tests de caracterización siguen igual).
- Docstrings que afirmaban que `plot` y `confusion` guardan PNGs (`scripts/train_single_gpu.py`,
  `ConfusionMatrixDecorator`, `PlottingDecorator`): `plot` solo acumula el histórico en memoria y
  `confusion` escribe `perclass_metrics_*.csv` y `confusion_matrix_*.csv`.
- `LayerHooksDecorator` escribe en el logger `trainer` si tiene handlers (como los decoradores
  `@fn`) y en stdout si no; el texto es el mismo.
- `psutil` declarado en las dependencias (lo importan `src/web/system_monitor.py` y las sondas del
  benchmark; solo llegaba de forma transitiva vía `ipykernel`).
- El hook guardián de commits solo examina el mensaje del `git commit`: antes bloqueaba
  comandos que mencionaban "Co-Authored-By" en otro sitio (por ejemplo, el cuerpo de un PR).
- Web: `use_container_width` (obsoleto en Streamlit) pasa a `width="stretch"`; la columna
  "Best epoch" usa un solo tipo y ya no provoca trazas de Arrow en Compare y Details.
- Imports sin usar eliminados en `src/` y `tests/` (ruff F401/F541).
- El builder no pasaba la pérdida configurada al trainer heterogéneo, así que `pos_weight` se
  ignoraba en esa estrategia. Ningún run usó `pos_weight` en heterogéneo.
- `model.dropout` del config no llegaba al modelo: todos los entrenamientos usaban 0.1, también
  los configs "v3" que pedían 0.3. Los resultados del TFG llevan una nota con la corrección.
- El resumen de torchinfo (`--inspect model-summary`) y el análisis del benchmark asumían 3
  canales de entrada; ahora los leen del modelo.
- Documentación para agentes estandarizada: `CLAUDE.md` mínimo que importa `AGENTS.md`; el
  antiguo `CLAUDE.md` (1300 líneas) se reparte en `docs/` (`arquitectura.md`,
  `infraestructura.md`, `resultados_tfg.md`, `historial_tfg.md`, `datasets/`), con un índice en
  `docs/README.md`. Corregidas varias referencias obsoletas (PNGs que ya no se generan,
  `feasibility` → `benchmark`).

## [v1.0-tfg] - 2026-07-12

Versión entregada como Trabajo de Fin de Grado (ULL, julio de 2026). Entre otras cosas incluye:

- Entrenamiento de ViT sobre BigEarthNet-S2 con una arquitectura de decoradores (Decorator +
  Template Method) común a cuatro estrategias: single-GPU, DDP, paralelismo de modelo y DDP
  heterogéneo GPU+CPU.
- Predictor analítico de tiempo, memoria, energía y coste (`paravit estimate`) y benchmark empírico
  (`paravit benchmark`).
- CLI `paravit` y dashboard Streamlit.
- Estudio de escalado en Kaggle 2×T4 y VERODE; mejor modelo con F1 macro de 0,620 en test.

El detalle completo está en [`docs/historial_tfg.md`](docs/historial_tfg.md) y los resultados
en [`docs/resultados_tfg.md`](docs/resultados_tfg.md).

[Unreleased]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.22.0...HEAD
[1.22.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.21.0...v1.22.0
[1.21.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.20.0...v1.21.0
[1.20.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.19.0...v1.20.0
[1.19.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.18.0...v1.19.0
[1.18.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.17.0...v1.18.0
[1.17.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.16.1...v1.17.0
[1.16.1]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.16.0...v1.16.1
[1.16.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.15.0...v1.16.0
[1.15.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.14.0...v1.15.0
[1.14.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.13.0...v1.14.0
[1.13.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.12.0...v1.13.0
[1.12.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.11.0...v1.12.0
[1.11.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.10.0...v1.11.0
[1.10.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.9.0...v1.10.0
[1.9.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.8.0...v1.9.0
[1.8.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/alerguezrojas/tfg-distributed-transformers/compare/v1.0-tfg...v1.1.0
[v1.0-tfg]: https://github.com/alerguezrojas/tfg-distributed-transformers/releases/tag/v1.0-tfg
