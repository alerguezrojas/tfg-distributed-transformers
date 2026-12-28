# Roadmap posterior al TFG

> Plan de trabajo desde octubre de 2026, acordado tras la reunión con el tutor. Se avanza sin
> prisa, una fase cada vez. Objetivo a medio plazo: una **publicación** sobre la predicción del
> rendimiento del entrenamiento distribuido.

## Estado actual

> Actualizado el 28/12/2026. Se reescribe al cerrar cada bloque de trabajo (ver
> `CLAUDE.md`, "Continuidad entre sesiones"); el hook de inicio de sesión de Claude Code lo muestra.

**Prioridad (20/12/2026, decisión del autor):** evolucionar y mejorar la herramienta; el
artículo se retoma más adelante. Las líneas del predictor (puntos 2 a 4) quedan en espera salvo
que sirvan a la herramienta.

**Dónde estamos:** publicada la **1.22.0** (28/12/2026): la web en otro equipo, con todos los datos y sin PyTorch, con
`./paravit share` y `./paravit receive` ([`portatil.md`](portatil.md)). Antes, el mismo día, la 1.21.0: vistas en 3D para antes, durante y después de entrenar (*Antes de entrenar*,
*Bloque a bloque*, *Relieve de errores*), comparar dos runs imagen a imagen, *Qué run compensa* y completar runs ya terminados.
Para verla: `./paravit web` (antes, `pnpm build` en `frontend/` si cambió el código de la interfaz).

**Siguiente (28/12/2026, tras probar la web en un portátil con WSL): que vaya rápida sin ayuda.** Los datos se copiaron bien y
`./paravit web --check` pasó entero, pero abrirla fue lento. En este orden:

- [ ] `./paravit web` usa `.venv` si existe. En el portátil era un entorno completo antiguo: *Errores* y *Dentro del modelo* arrancan
  ahí PyTorch para leer el catálogo de datasets (`ProfileStore.catalog`) y se quedaban cargando. Con `.venv-web` la nube
  abrió bien. Sin GPU debería preferirse el pequeño, o leer antes el catálogo de `known_profiles.json`.
- [ ] Limitar los hilos de OpenBLAS en la web (`OPENBLAS_NUM_THREADS=1`), sin que lo hereden los entrenamientos que lanza. Con un
  solo núcleo, *Comparar* pasa de 11,7 a 1,9 s y *Relieve de errores* de 11,3 a 1,2 s.
- [ ] Precargar las vistas de los runs recientes al arrancar: lo lento es la primera visita (365 vistas en 43 s con un núcleo).
- [ ] *Relieve de errores* se quedó colgado en el portátil. Causa sin confirmar: en el equipo principal no se reproduce, ni con el
  navegador seis veces más lento.
- [ ] `.gitignore` reincluye `logs/**/*.log`, y eso manda sobre `.git/info/exclude`: si un run copiado con `receive` se sube después,
  `git pull` se niega.

**Hecho en la 1.21.0 (25 y 26/12/2026):**

- [x] Completar los runs ya terminados con los pesos que guardaron: `paravit inspect` y el botón *Calcularlo* ([`inspeccion.md`](inspeccion.md#completar-un-run-ya-terminado-paravit-inspect)). Completados los 89 runs del autor que conservaban pesos (los datos están solo en su máquina: `inspect_*/` no se versiona).
- [x] *Cómo aprende* → *Bloque a bloque*: la red como láminas en 3D, qué bloques separan las clases y cuáles cambia el entrenamiento ([`diseno_laminas.md`](diseno_laminas.md)).
- [x] *Cómo aprende* → *Relieve de errores*: qué zonas no aprende la red y qué fallos están sueltos ([`diseno_relieve.md`](diseno_relieve.md)).
- [x] *Cómo aprende* → *Nube* → *Una imagen propia*: entre cuáles cae y si se parece a algo conocido ([`diseno_nube.md`](diseno_nube.md#5-una-imagen-propia)). Solo en la nube: para las láminas habría que guardar los ejes de cada bloque.
- [x] *Comparar* → *Imagen a imagen*: dos runs ante las mismas imágenes, si la diferencia es casualidad y si conviene juntarlos ([`diseno_frente.md`](diseno_frente.md)).
- [x] Las vistas en 3D, en directo: la nube y el relieve siguen el entrenamiento sin saltos entre épocas.
- [x] El monitor guarda cómo es la red antes de entrenar (`start.npz`), y `paravit inspect` lo añade a los runs antiguos.
- [x] *Antes de entrenar*, en la página de cada dataset y con `paravit map`: qué clases costarán, qué imágenes mirar y si test se parece a val ([`diseno_mapa.md`](diseno_mapa.md)).
- [x] *Qué run compensa*, en la página de cada dataset: acierto frente a tiempo, máquina a máquina. En dos ejes, no en tres: en los runs
  guardados la energía va casi a la par del tiempo (correlación de 0,96 a 0,997, salvo en DermaMNIST, 0,68).

**En curso (28/12/2026): más vistas en 3D de *Dentro del modelo*.** Han de servir para cualquier dataset y red, no solo los
médicos: las hechas están probadas con EuroSAT (ViT y ConvNeXt), BigEarthNet y PANDA. Siguientes, en este orden:

- [ ] Coste de la red en 3D: parámetros, tiempo y memoria de cada bloque, medidos frente a predichos.
- [ ] Varias GPU: cálculo, comunicación y espera (necesita VERODE o Kaggle).

Descartada la atención apilada sobre la imagen: repite lo que ya enseñan *La red en 3D* y *Atención*.

En la máquina del autor, `paravit inspect` ha vuelto a pasar por los 89 runs con pesos: todos tienen láminas. La foto de antes de
entrenar solo la pueden tener 74: los otros 15 (12 de MatViT y 3 de HistoEncoder) no parten de pesos de timm.

**Hecho en la 1.20.0 (24/12/2026, a petición del autor):**

- [x] *Dentro del modelo* → *Cómo aprende*: las imágenes como nube en 3D ([`diseno_nube.md`](diseno_nube.md)).
- [x] Explorar datasets conectado al buscador de Hugging Face: buscar y ver (licencia, tamaño, clases, imágenes).
- [x] Descargar los de Hugging Face que tengan imagen y clase, y entrenar con ellos ([`huggingface.md`](datasets/huggingface.md)).
- [x] Explorar modelos: el catálogo de timm a la vista por familias, cada una con el dibujo de su arquitectura.
- [x] *Dentro del modelo* con menos pestañas: *Cómo aprende*, *Cómo funciona* y *Diagnóstico* ([`diagnostico.md`](diagnostico.md)).
- [x] En qué bloque se decide la respuesta: *Cómo funciona* → *Dónde se decide* ([`diseno_bloques.md`](diseno_bloques.md)).

**Para retomar (23/12/2026), en este orden:**

0. **La web: aspecto nuevo, hecho** ([`web_v2.md`](web_v2.md), 5b a 5d). El autor eligió las referencias
   (Steep en claro, Linear en oscuro) y ha ido aprobando por partes: portada con las imágenes en órbita,
   avance de pantalla en pantalla, lista de runs con tarjetas y curvas; el mismo estilo está ya en
   *Comparar* y *En curso*. También explorar y descargar, benchmarks desde *Lanzar*, cada run frente a
   su predicción y su benchmark, y la red en 3D como figura de la arquitectura
   ([`diseno_red3d.md`](diseno_red3d.md)).
   **Hecho en la 1.17.0:** el **índice en SQLite** ([`web_v2.md`](web_v2.md), "Índice de
   runs"): con 277 runs, la web tiene la lista en 1,3 s en vez de 12. También **los logs ocupan menos**
   (`paravit compact`, "Espacio en disco"): eventos comprimidos y ficheros repetidos guardados una vez, sin
   perder datos y de forma automática al terminar cada entrenamiento; de 1,76 a 1,07 GB. Y **notas y
   etiquetas** en los runs, con lo que cambió respecto al anterior y los filtros de la lista en la dirección.
   Los entrenamientos nuevos guardan **menos *embeddings*** (`monitor.embeddings_every`): alrededor de un
   tercio de lo que ocupaban.
   **Hecho el 23/12 (en `develop`, sin publicar; el autor pidió trabajar en las doce propuestas):** barridos
   (#465), *Elegir ajustes* en el predictor (#466), probar una imagen (#470), comparaciones guardadas (#468),
   informe desde la web (#463), aviso con una nota sin guardar (#462), página *Espacio* con borrado de
   checkpoints (#469), importar runs y puesto del run (#467), estudio de convergencia (#471), panel de
   Streamlit retirado (#472, su código queda en la etiqueta `v1.16.1`), fallos intermitentes de las pruebas
   de FSDP (#464 y #473, cierran #457) y `src/web` repartido en `src/runs`, `src/views` y `src/explore`.
   También las pruebas en un navegador real (`frontend/e2e/`, trabajo `browser` de la CI).
   Y los ficheros más grandes divididos: `schemas.py` en `*_schemas.py`, `errors.py` en `error_*.py` y `cli.py`
   en `cli_*.py` y `commands.py`. Con eso están las doce, publicadas en la 1.17.0.
   **Corregido (24/12):** el batch que sugiere `--convergence-study`, que salía siempre 8; ahora usa la fórmula
   del artículo tras el mini-entrenamiento. *Predictor > Benchmark* lo enseña en los informes nuevos.
   El mismo estudio usaba pesos aleatorios y un *learning rate* sugerido con mucho ruido: corregidos los dos.
   **Copias entre particiones (24/12):** 89 de las 1590 biopsias de test de PANDA tienen un corte casi igual en
   train; los modelos las aciertan más, pero el QWK solo baja 0,002 de media al quitarlas
   ([`copias.md`](datasets/copias.md)). **Decisión del autor:** si las próximas particiones deben agruparlas.
   **Alertas de colapso (24/12):** un entrenamiento con `--monitor` avisa si la atención o los tokens de un bloque
   colapsan, y con `--xray` si una capa queda con casi todas las neuronas apagadas. Ningún aviso en los 53 runs
   guardados; en cinco de los seis colapsos provocados, desde el batch 51; en Swin no se detecta ([`inspeccion.md`](inspeccion.md)).
   **Explicar una respuesta (24/12, en la 1.18.0):** `paravit explain` y un botón en *Probar una imagen*
   enseñan qué partes sostienen la respuesta y comprueban si el mapa señala algo ([`explicar.md`](explicar.md)).
   **Explicar las muestras del monitor (24/12, en la 1.19.0):** el mismo mapa en *Errores* → *Muestras*, y un aviso donde
   se enseña Grad-CAM.
   **Rango probable del tiempo (24/12, en la 1.18.0):** el predictor dice entre qué valores quedará el
   tiempo (×0,92 a ×1,39 en precisión mixta y con las GPU ya medidas), comprobado con redes y datasets dejados fuera
   ([`performance_model.md`](performance_model.md), §11).
   **Predicción en fp32 (24/12, en la 1.19.0):** los tres términos también en precisión completa, con 28 entrenamientos
   nuevos para comprobarlo (11 % de error; antes, hasta 6 veces) y su propio rango. ConvNeXt en fp32 tarda más de lo
   predicho: se avisa ([`performance_model.md`](performance_model.md), §8).
   **Siguiente:** con acceso a VERODE o Kaggle, el diagnóstico multi-GPU.
   **Falta** regenerar `docs/class_diagram.svg` desde el `.puml` (hace falta PlantUML).
   **Falta que el autor diga:** qué le sigue sin convencer (también de la red en 3D y de *Comparar* y
   *En curso*, que no ha visto); si se quedan los dos temas; si quiere incluir una letra propia para los
   títulos (paquete nuevo: pedir permiso); y para qué quiere alojar la web (uso propio, enseñarla o las
   dos cosas; preguntar al tutor por un servidor de la Universidad).
   **CI:** `audit` acepta desde el 24/12 un solo aviso, CVE-2026-137940 de Pillow (división en `ImageMath`,
   que el proyecto no usa); Pillow 13.0.0 es la última y no hay versión corregida. Al actualizar Pillow,
   quitar `--ignore-vuln` de `.github/workflows/ci.yml`.
1. **Seguir un entrenamiento en directo: hecho** (19 a 21/12, a petición del autor;
   [`web_v2.md`](web_v2.md), "Flujo en directo" y "Lo que está en curso"): consola con gráficas por batch,
   GPU y predicho frente a medido, desglose del paso, *En curso* con la cola y avisos del navegador,
   `paravit sync` para VERODE y "relanzar con cambios". De paso, el predictor dejó de aplicar el límite de
   disco a los datasets en memoria (en 82 runs de MedMNIST, error mediano por época de 366 a 18,5 %).
   **Siguiente:** ver `paravit sync` con un trabajo de Slurm en marcha; el 21/12 se probó contra VERODE en
   solo lectura, con la cola vacía.
   **Hecho (21/12, a petición del autor):** decoradores nuevos: media móvil de los pesos
   (`training.ema_decay`), presupuesto de tiempo o energía (`training.max_hours`,
   `training.max_energy_wh`) y `@retry` ([guía](guia_de_uso.md#media-de-pesos-y-presupuesto)).
   **Medido en la 3060 Ti** (ViT-Ti, DermaMNIST, 5 épocas, 3 semillas, `ema_decay: 0.99`): el
   entrenamiento es idéntico, no se nota en el tiempo por época y suma 22 MB, pero **no mejora**:
   mejor AUC −0,0007, −0,0008 y +0,0004. **Falta** probarla en runs largos con sobreajuste.
2. **Coste por imagen en el predictor: un indicio** (19/12, §8, "Tiempo por clase de
   operación"). Medido en la GPU, casi todas las clases de operación rinden parecido respecto a su
   *roofline* en todas las redes, y lo que cambia es la mezcla: un FLOP de convolución cuesta unas
   dos veces uno de GEMM. La forma congelada (*roofline* de cuatro grupos de clases + `k·K/B`) baja
   en media el error con siete redes nuevas (15,1 → 10,5 % en la 3060 Ti, 18,0 → 13,4 % en la V100),
   pero el intervalo del 90 % de la ganancia incluye el cero en las dos GPU y en la V100 la supera
   `a·F + b·A + k·K/B` (11,9 %). **Siguiente:** más arquitecturas de validación (siete dan
   intervalos muy anchos), rasgos sin GPU (*roofline* por clase y kernels) y validación contra el
   benchmark que calibra `THROUGHPUT_FITS`, con puntos de control en la misma sesión.
3. **Primer entrenamiento conjunto real de MatViT: hecho** (19/12, §10 "Con datos" y
   [estudio](research/modelos_elasticos.md#resultado-del-experimento-mínimo-19122026)). Tres
   semillas en la 3060 Ti y la V100 en PathMNIST. La época conjunta se predice a menos del 1 % desde
   las redes independientes medidas; desde cero, a −6 y +5 %, porque el predictor exagera lo que
   cuesta ensanchar el FFN. La memoria, que se quedaba un 10 % corta (18-19 % en el ancho más
   estrecho), sale ahora entre −2 y −5 % (punto 4). Un entrenamiento da los cuatro anchos por la cuarta parte
   del coste de entrenar los cuatro, con la misma calidad salvo dff/8 (−1,7 a −2,0 puntos de accuracy).
   **Siguiente, si se sigue esta línea:** la T4 (sin medir), más pasos o la regla *sandwich* para
   el ancho pequeño, y un dataset menos fácil que PathMNIST.
4. **Memoria en AMP con los bytes guardados bajo autocast: hecho** (19/12, PR #437, §3.1 "Bajo autocast").
   `K = 0,52` era la misma fracción de los bytes fp32 para todas las redes; contándolos bajo el
   autocast de CPU, con la política fp32 de CUDA emulada, sale una sola `K = 1,02` para todas las
   familias, Swin incluida. Calibración: 3,7 → 1,2 % de error medio (máximo 10,0 → 5,0 %). Fuera de
   muestra en una GPU (47 configuraciones): 12,1 → 3,7 %, casi siempre corto y más en redes pequeñas
   (ViT-Ti, que no está en la calibración, de −2,5 a −11,8 %). **Con DDP empeora** (8 configuraciones de
   Kaggle, 5,7 → 7,3 %, cortas con las dos fórmulas). **Siguiente:** modelar lo que DDP añade al
   pico, con medidas de un paso en una máquina, y añadir redes pequeñas a la calibración.
5. **Explicación de cada página de la web para el tutor:** escrita el 24/12 (4 páginas, en la carpeta de
   reuniones del autor), pendiente de que el autor la revise. El apartado de HistoEncoder por hospital se decide cuando se retome el artículo.
6. El resto de líneas abiertas (FSDP con `N=4`, `--trace deep` con la radiografía,
   Grad-CAM multietiqueta) sigue en "Siguiente", más abajo.

**Estado de VERODE (19/12, tarde):** sin trabajos en cola; los del 18 y el 19/12 terminaron y sus
datos están en el repo (los de MatViT, en `logs/verode/medmnist_path/`). PathMNIST está en
`~/datasets/medmnist/pathmnist.npz` (MD5 comprobado). El worktree `~/paravit-bloques` (de `~/paravit-dic`) está en `develop` sin cambios
locales; sus logs sin versionar se apartaron a
`~/paravit_runs/{bloques_18122026,kernels_19122026,matvit_19122026}_sin_versionar` (copias de lo
que ya está en el repo) y una tanda descartada en FP32 a `~/paravit_runs/fp32_19122026`. `~/paravit-dic` conserva los
logs originales de HistoEncoder sin versionar y no se le hace checkout encima. DermaMNIST está en
`~/datasets/medmnist/dermamnist.npz`. Scripts y salidas de Slurm en `~/paravit_runs/`.

**En curso (18/12/2026), a petición del autor:**

- **HistoEncoder en PANDA, terminado** (backbone registrado, PR #404). Tres semillas frente a la
  misma red (XCiT-S/16) con pesos de ImageNet, a 512 px en la 3060 Ti y con 36 tiles a 1024 px en la
  V100 de VERODE ([`datasets/panda.md`](datasets/panda.md)). **No mejora el QWK global** (a 1024 px
  con TTA, 0,867 ± 0,012 frente a 0,862 ± 0,010) y sube algo el AUC de ISUP ≥ 1. **Depende del
  hospital:** +0,049 [+0,018; +0,078] de QWK en Karolinska y −0,025 [−0,051; +0,001] en Radboud, con el
  mismo signo a 512 px. **XCiT-S iguala a ViT-B a 1024 px en un tercio del tiempo** (361 s por época
  frente a 1185 s). Comparando biopsias del mismo grado, la diferencia sigue: es efecto
  del hospital, no de que Karolinska tenga más grados bajos. **Pendiente del autor:** si merece un
  apartado en el artículo (transferencia desigual de un modelo de base entre centros).
- **Predictor con XCiT** (fuera de muestra), medido con la GPU libre: 28 % optimista en velocidad,
  igual que con Swin-T, y 10 % corto en memoria ([`performance_model.md`](performance_model.md) §8;
  un 5,0 % desde el 19/12, con los bytes guardados bajo autocast).
- **Calibración de la V100 ampliada** (18/12): 19 puntos a 224 y 384 px que faltaban. El ajuste
  anterior los predijo con un 16,5 % de error, casi siempre pesimista; recalibrado, igual con los
  entrenamientos reales (13 %). ViT-B a 224 px sigue un 25 % pesimista.
- **Hipótesis de FlashAttention en la V100, comprobada y descartada como causa** (18/12,
  `scripts/attention_backend_study.py`, §8). En sm70 PyTorch usa el kernel `efficient`, que rinde de
  5 a 9 veces menos que un GEMM (en la 3060 Ti, `flash`, de 1,7 a 2,7). Restar la atención medida
  quita la tendencia con la resolución, pero no baja el error (13,5 → 13,3 % en la V100; 9,0 → 10,4 %
  en la 3060 Ti). No se añade el término.
- **Estudio bloque a bloque en la V100** (18/12, §9 "En la V100"). Con la GPU cargada los bloques se
  predicen dentro del 10 % (error de forma 1-2 %). El pesimismo de los ViT a 224 px está fuera de
  los bloques: el coste fijo `d` (32 ms) se suma, pero con la GPU ocupada se solapa con ella (quedan
  7-17 ms fuera de los bloques). Con lotes pequeños manda la CPU (suelo de 42-49 ms por paso), y
  la radiografía alarga esos pasos un 37-51 %. De aquí sale el estudio del coste fijo por kernel
  (entrada siguiente).
- **Coste fijo por kernel, probado y no adoptado** (18-19/12, §8). Se probó a sustituir el coste
  fijo único `d/B` por un coste por kernel CUDA de cada red (`k·kernels/B`). Con las cinco redes que
  eligieron la forma bajaba del 20,9 % al 10,7 %, en parte por compensación de errores. La
  **validación limpia** del 19/12, con siete arquitecturas fijadas antes de medirlas, da una mejora
  menor: del 26,6 % al 16,6 % en la 3060 Ti y del 21,8 % al 18,1 % en la V100, que se pierde con
  lotes grandes (con 128, 1,3 puntos). Contar los kernels en la propia V100 no ayuda. **Decisión:
  `THROUGHPUT_FITS` no cambia**; lo que domina es coste por imagen que F y A no ven ("Para
  retomar", punto 1). La forma `max` con un `d` por red sigue sin probarse.
- **Modelos elásticos, coste del entrenamiento conjunto en el predictor** (MatViT, PR #407; término
  nuevo el 18/12). Medido en la 3060 Ti y validado en la V100 ([`performance_model.md`](performance_model.md)
  §10): el paso conjunto es la media de los pasos de cada ancho, más lo que cuesta en cada paso cada
  parámetro que el ancho no usa (108 bytes por parámetro entre el ancho de banda; 126 medidos en la V100).
  Con ese término, `predict_joint_training` acierta el paso conjunto a menos del 1 % en las dos GPU.
  **Siguiente paso:** el primer entrenamiento conjunto real, con datos.
- **Web v2** (PR #408): sistema visual "Lámina", reproducción de un entrenamiento y visor por capas
  rehecho ([`web_v2.md`](web_v2.md)). Al autor le gusta cómo va quedando (15/12). Arreglado que la
  cabecera de las tablas con desplazamiento tapara filas (PR #410).
- **Página Modelos en la web** (a petición del autor, 15/12): catálogo de 20 redes a la misma escala y
  ficha de cada una, con qué parte de la imagen ve cada bloque medida en la red real
  ([`web_v2.md`](web_v2.md), "Página Modelos").
- **README y documentación pública** al día: README, `CONTRIBUTING.md`, `CITATION.cff`, índice por
  lectores y guías de entrada (PR #411).

**Publicado en la 1.16.0 (23/12/2026):** consola en directo, *En curso* con avisos, `paravit sync`, cola de
trabajos, decoradores EMA, presupuesto y reintentos, red en 3D, aspecto nuevo de la web con portada,
explorar y descargar, benchmarks desde la web, y memoria en AMP con los bytes bajo autocast.

**Publicado en la 1.15.0 (19/12/2026):** la validación del coste fijo por kernel en dos GPU (no se
adopta), los puntos de control por sesión, el tiempo por clase de operación y el primer
entrenamiento conjunto real de MatViT.

**Publicado en la 1.14.0 (19/12/2026):** la hipótesis de FlashAttention en la V100 medida y
descartada, el estudio bloque a bloque en la V100, el candidato a coste fijo por kernel (sin
adoptar) y el arreglo de la cabeza de MobileNetV3.

**Publicado en la 1.13.0 (18/12/2026):** página Modelos, HistoEncoder en PANDA (512 y 1024 px),
pesos inactivos de los modelos elásticos en el predictor, calibración de la V100 ampliada y la web
sin desbordes en el móvil.

**Publicado en la 1.12.0 (15/12/2026):** MatViT, HistoEncoder como backbone, web "Lámina" y la
documentación pública. Los experimentos de arriba siguen en marcha y no forman parte de la versión.

**Publicado en la 1.11.0 (14/12/2026).** Informe para la reunión con el tutor del 15/12 en la
carpeta de reuniones del autor (fuera del repo).

**Informe para la reunión con el tutor del 22/12/2026** en la misma carpeta: HistoEncoder, MatViT,
predictor y herramienta, con las decisiones pendientes.


- **Web v2, navegación cómoda** (PR #396). A petición del autor ("que la
  web sea cómoda de usar"): barras fijas con `--sticky-top`, restauración del scroll al volver,
  Runs sin doble scroll, panel de Launch que cabe, sin cajas con scroll para lo corto, visor del
  log con ajuste de línea, búsqueda y saltos, menos aire arriba y "En esta página" en Overview y
  Dataset. Reglas para las páginas futuras en [`web_v2.md`](web_v2.md), "Reglas de navegación".

**Publicado en la 1.10.0 (08/12/2026).** A raíz de la comparativa con `tvis` y
`deepkit-ml` que pidió el tutor ([`research/comparativa_tvis_deepkit.md`](research/comparativa_tvis_deepkit.md),
PR #377), y por elección del autor (la vista por capas de tvis, ligada al modo deep):
- **Radiografía de un run** ([`diseno_radiografia.md`](diseno_radiografia.md)): captura con
  `--xray` (`src/training/xray.py`, PR #384), API y modo *X-ray* de "Dentro del modelo" (PR #385) y
  legibilidad de los mapas (PR #387). Auditada contra los `.npz` de un ViT-B real
  (`logs/local/medmnist_derma/single/vit_base_patch16_224/`, runs del 08/12): las cifras de la web
  cuadran con los ficheros. Sobrecoste medido: +0,5 % (ViT-Ti) y +0,2 % (ViT-B) sobre `--monitor`,
  misma AUC ([`inspeccion.md`](inspeccion.md), PR #386). El paso guarda aparte el coste de la propia
  medida (`overhead_ms`): en ViT-B, de 251 ms, 157 son módulos, 67 la medida y 27 el optimizador.
- Ideas 4.1 (`paravit health`), 4.2 y 4.4 (diferencias de configuración y entorno en Compare,
  `git_dirty`) y 4.6 (coste medido en Launch) de la comparativa; #348 y #324 cerradas; dos fallos
  intermitentes de la CI con causa real arreglados (PR #383).

**Hecho el 12-14/12 (1.11.0): más técnicas de varias GPU** para el artículo, a
petición del autor. ZeRO-1 y compresión del gradiente en DDP (fp16, PowerSGD con guardián para
AMP), con la memoria máxima de GPU por época en `epoch_end` (PR #395), y FSDP2 como estrategia
nueva `fsdp` (ZeRO-3 o ZeRO-2; sin monitores ni traza deep, PR #397). Las revisó el agente revisor:
encontró y se arreglaron fallos que los tests en CPU no veían (ZeRO consolidaba tensores CPU por
NCCL, PowerSGD con AMP se quedaba en NaN, pesos iniciales distintos por rank en FSDP, `--trace
deep` colgaba FSDP). Humo en la GPU local (1 proceso, AMP) de todas. **Medidas en 2 × T4** con el
kernel `kaggle/estrategias_t4` (PR #399, 12/12; [`estrategias_t4.md`](estrategias_t4.md)): DDP
1,80× y lo más rápido; ZeRO-1/2/3 ahorran un 9/13/20 % de memoria por un 5-9 % de tiempo; la
compresión no gana a 4 GB/s; el pipeline da 1,63× (predicho 1,60×); con ViT-L, FSDP ahorra 2,8 GB
por GPU y empata con DDP desde lote 48. Hallazgo: con ZeRO-1 guardar el checkpoint cuesta 35 s
(ViT-B) a 2 min (ViT-L) y se hacía dos veces por época; desde el PR #400, una sola vez.
**Hecho el 14/12 (PR #401):** el término de memoria de ZeRO-1 en el predictor
(`paravit estimate --zero1`, `optimizer_shards`; validado: ±0,5 % en los cuatro casos;
[`performance_model.md`](performance_model.md) §3.2); el tiempo de ZeRO-1 no se modela.
**Siguiente en esta línea:** medidas de FSDP con `N=4` u otra máquina antes de modelarlo.

**Siguiente.**
- **Hecho el 12/12 (1.11.0):** idea 4.3, el modelo de tres términos bloque a bloque
  en la RTX 3060 Ti ([`performance_model.md`](performance_model.md) §9). A 224 px, la suma
  de los bloques de ViT y DeiT entre −10 % y +7 % y el paso entero con un 6 % de error medio (en
  parte dentro de muestra: cinco de las nueve configuraciones son puntos del ajuste). Swin-T se
  queda corto un 30 % por igual en todas sus etapas, por un coste por bloque que ni FLOPs ni bytes
  guardados ven; la radiografía no alarga el paso frente al benchmark limpio (−6 a +4 %).
  Siguiente: repetirlo en la T4 (Kaggle) y medir qué parte de un bloque de Swin se va en las
  operaciones sin FLOPs antes de proponer un término nuevo. **Repetido en la V100 el 18/12** (§9,
  "En la V100"): ver "Estado actual".
- Con los resultados de Kaggle: documentar la comparación de estrategias y decidir qué términos
  necesita el predictor (memoria repartida de ZeRO/FSDP, tráfico de PowerSGD).
- Que `--trace deep` use la radiografía en vez de sus *hooks* en todos los batches (diseño, §6).
- La importación de runs desde la página Dataset (escribe en `logs/`: necesita su propio diseño de
  seguridad). Hueco pendiente: la evolución del Grad-CAM no cubre tareas multietiqueta ni binarias
  (mismo alcance que `/cases`).
- Para ver la web al retomar: `uv sync`, `cd frontend && pnpm install --frozen-lockfile && pnpm build` y `uv run paravit.py web`
  (puerto 8600; imprime el enlace con el token para lanzar). En el PC del autor corría como unidad
  transitoria de systemd, que no sobrevive al reinicio. La radiografía se ve en "Dentro del modelo",
  modo *X-ray*, de los runs de ViT-B en DermaMNIST `08122026_215626` (3 épocas) y `08122026_220712`
  (con el coste de la medida aparte); sus `.npz` no se versionan, así que en otra máquina hay que
  entrenar con `--xray`.

**Publicado en la 1.9.0 (08/12/2026; cerrado el 06/12, después de la 1.8.0).**
- **Dentro del modelo, rediseño** (decidido por delegación del autor: las dos maquetas). La pestaña
  abre en un **recorrido** (I1): la red real del run, leída de su tabla de arquitectura, queda fija
  en un panel oscuro y seis pasos con scroll la van iluminando con lo que midió el monitor (de la
  imagen a los tokens con la rejilla real de patches, escala de activaciones con el bloque que más
  se alejó y su pico, tamaño del paso frente al LLRD, entropía de atención por cabeza, Grad-CAM de la
  primera época frente a la elegida en un caso y avisos por época). Los pasos sin datos en el run no
  aparecen. El **banco de trabajo** (I2) enlaza métrica, época y bloque (en la URL): columna de la red
  con una línea pequeña por bloque, ficha del bloque con todas sus medidas frente a la época 1 y sus
  cabezas, rejilla bloque x época que se puede pulsar y avisos de esa época; debajo, todas las vistas
  del estudio. Los enlaces antiguos con `?tab=` abren el banco en esa vista. Comprobado en Chrome
  con el ViT-B de PANDA del 29/11 en inglés y español, claro y oscuro, y a 400 px.
- **Métrica principal por dataset** (PR #372): `primary_metric` en la ficha (`src/data/cards.py`):
  QWK en PANDA, SICAPv2 y Arvaniti; F1 macro en BigEarthNet; AUC en MedMNIST. "Mejor por dataset"
  compara el mejor valor de esa métrica aunque el run eligiera su época con otra; si ningún run la
  registró, vuelve a la más usada y lo dice.

**Cerrado el 05-06/12/2026 (versión 1.8.0, publicada en `main` el 06/12/2026; cierra #336).**
- **Web v2 casi en paridad con Streamlit:** pestañas Training y Log con refresco en directo
  (PR #351), Errors con ocho vistas (PR #353), Compare (PR #352), Predictor (PR #354), bloque
  superior de Runs con "En curso" y "Mejor por dataset", nombres legibles y paleta Ctrl+K (PR #360).
- **Launch** (PR #361): formulario por pasos con estimación del predictor, comprobaciones y comando
  exacto; vista de job en directo con enlace al run y botón Parar. Es la primera ruta que escribe:
  cabecera propia sin CORS, `Origin` contra `Host`, `Sec-Fetch-Site`, límite real del cuerpo,
  idempotencia, `JobSpec` por lista blanca y **token de escritura** al estilo Jupyter (`paravit web`
  imprime el enlace; sin él solo se puede mirar). `--read-only` y `--no-token`. Revisado por el
  agente revisor; tabla de amenazas en [`web_v2.md`](web_v2.md). Decisiones tomadas: "GPU ocupada"
  es aviso con confirmación y "otro job en esas GPU" es error; las claves de idempotencia viven en
  memoria.
- **Página Dataset** (PR #364): índice y página por dataset con distribución de clases (con su
  procedencia), ejemplos y mejores runs, solo lectura. Cifras comprobadas contra los ficheros reales
  (parquet de BigEarthNet, `splits.csv` de PANDA/SICAPv2/Arvaniti, `.npz` de MedMNIST). Barra
  superior compacta (EN/ES e iconos de tema) para que quepa en una línea a 1360 px.
- **Idiomas** (PRs #356, #358, #359): selector English/Español; criterio y glosario en
  [`web_idiomas.md`](web_idiomas.md) (términos científicos en inglés donde la comunidad los usa así).
  El servidor responde en el idioma de la cabecera `X-Paravit-Lang` (`src/i18n.py`, fuera de
  `src/web` para que el predictor no dependa de la web); Streamlit y la CLI siguen igual en inglés
  (comprobado: salidas idénticas en 54 000 configuraciones del predictor y 40 000 veredictos).
- **`paravit estimate`** (PR #369, cierra #362): el titular da el tiempo con validación, como la
  energía. **SonarCloud** vuelve a la A en seguridad (PR #368) y Launch entra en la paleta Ctrl+K
  (PR #367).

**Cerrado el 04/12/2026 (también en la 1.8.0).**
- **Refuerzos de seguridad de la API de la web v2** (PR #341; incidencia #336, cerrada con la
  1.8.0; entradas en `CHANGELOG.md`): CSP con el hash
  del script inline calculado con un parser de HTML, cabeceras `nosniff`, `Referrer-Policy` y
  `X-Frame-Options`, sin `/docs` ni `/redoc` (se mantiene `/openapi.json`), degradación ante
  especificaciones de arquitectura mal formadas, tope de 1 GB por fichero leído
  (`PARAVIT_WEB_MAX_BYTES`, también en las lecturas de log de Streamlit) e ids únicos cuando dos
  runs comparten sello (sufijo derivado de la carpeta y etiqueta desambiguada).
- **Diseño "H" de la web v2, aprobado por el autor el 04/12/2026.** En un lienzo de diseño privado
  (fuera del repo) se probaron ocho direcciones para la página Run con datos reales del run de ViT-B
  en VERODE del 29/11 (QWK 0,828): A-C rechazadas ("huelen a IA"); gustaron D (estilo Apple), F y G,
  y se fundieron en **H**. Secciones de H: cabecera con titular; banda de cifras con la mejora desde
  la época 1; visor de los 16 casos de validación del panel de Grad-CAM (etiqueta, predicción,
  probabilidades por clase y capa tejido/atención); curvas en una ventana con pestañas y la nota del
  sobreajuste informativo; bloque oscuro *Inside the model* (pila isométrica de bloques + mapa de
  calor de `act_rms`); grado a grado (biopsia de ejemplo y recall por clase + matriz de confusión);
  detalles del run.
  - **Frontend (PR #346, mergeado):** sistema visual H en toda la web v2 (Geist autoalojada, tokens
    claros y oscuros, barra superior en vez de lateral); Run dividida en Overview (`/runs/:id`) e
    Inside the model (`/runs/:id/inside`) con cabecera, banda de cifras, curvas con pestañas, bloque
    oscuro y detalles.
  - **API (PR #345):** `RunDetail.val_metrics`, `/classes` (confusión, recall, exactitud,
    `within_one` y primera época), `/cases` y `/cases/{k}/image?layer=tissue|cam` (mosaico original
    de PANDA si está en la máquina y cuadra con el run; si no, la miniatura del monitor; Grad-CAM con
    LUT magma en NumPy). Revisado por el agente revisor y con sus hallazgos aplicados. Comprobado con
    el run del 29/11: época 14, exactitud 0,6755 y `within_one` 0,9033; caso 0 = `00a7fb88…`
    (Gleason 4+3).
- **Hallazgo de datos.** Ese run de ViT-B se entrenó con los mosaicos de 16 teselas
  (`mosaics_l1_16x256`, valor por defecto de `data.mosaics`), no con los de 36. Los ids de validación
  del monitor se emparejan con `train.csv` unido a `splits.csv`, filtrado por `split == "val"` (y
  `data.providers.val`) y **ordenado por `image_id`** (el orden de `PandaDataset`).

**Versión 1.7.0 (03/12/2026), en `main`.** Recoge lo hecho desde la 1.6.0 (detalle en `CHANGELOG.md`):
- **Web v2** (FastAPI + React, [web_v2.md](web_v2.md); `paravit web`, puerto 8600): páginas Runs y
  Run con *Inside the model* (mapas capa × época y capa × tiempo, comprobación del LLRD, figura
  formal de la arquitectura, atención, histogramas y alertas), rediseño visual con sistema propio
  (el autor dijo que la primera versión "olía a IA"; PR #337) y **auditoría de datos**: un revisor
  recalculó desde `logs/` lo que muestra la web, 15 fallos corregidos y reverificados (PR #338).
  Streamlit sigue hasta la paridad.
- **Estudio por capas** ([estudio_capas.md](estudio_capas.md)): el paso real sigue al LLRD al
  92-96 % en ViT; el ajuste fino cambia poco el interior y sobre todo arriba; sin colapso; las
  medidas por capa no adelantan el sobreajuste. La alerta de sobreajuste es informativa si la
  métrica de selección sigue mejorando. Inventario del modo deep: `--trace deep` triplica el
  tiempo, `--monitor` +9 %, `--layers hooks` +8 % ([inspeccion.md](inspeccion.md)).
- **Modelos elásticos** que propuso el tutor (MatFormer, Flextron, AmoebaLLM, FlexRank;
  [estudio](research/modelos_elasticos.md)): encajan MatViT y HydraViT; experimento mínimo
  propuesto, pendiente de que el tutor lo confirme. **Primera fase implementada** (rama
  `feat/modelos-elasticos`): backbone `matvit_*` con FFN anidado y sus submodelos independientes,
  perfilador de backbones registrados, `eval --ffn-width`, `predict_joint_training` y
  `scripts/elastic_cost_study.py`. Medido en la 3060 Ti y la V100 (§10 de `performance_model.md`) y
  entrenado en PathMNIST con tres semillas (19/12); falta la T4.
- **PANDA frente al concurso** ([estudio](research/panda_soluciones_y_datasets.md), PR #294): el
  hueco honesto con los ganadores ronda 0,01-0,03 de QWK; el 0,94 de Kaggle no es comparable.
- **Skills de terceros** ([revisión](research/skills_terceros.md)): ninguna se instala; las guías
  de Impeccable y Trail of Bits se usan como texto revisado. Auditoría de seguridad de la API sin
  bloqueantes; refuerzos aplicados (cabeceras CSP, sin `/docs`, tope de tamaño, sellos duplicados;
  incidencia #336).
- Retirada de momento la guía para colaboradores (`CONTRIBUTING.md`): la forma de trabajar entre
  varias personas la coordinarán el tutor y otros profesores.

**Privacidad (29/11/2026).** Auditoría sin secretos en el historial. Hacia delante: manifiestos y
eventos sin rutas personales ni hostname, logs ya commiteados limpiados (`scripts/anonymize_logs.py`),
configs sin rutas (las pone el perfil de máquina), docs sin usuario del clúster y gitleaks en CI sobre
todo el historial. Pendiente (decisión del autor): el `hosts` de `local.yaml` y las rutas de ese perfil
siguen siendo las de su PC.

**Memoria del predictor (29/11/2026).** La sonda de 1536 px en la V100 mostró que la memoria por
regla de FLOPs se quedaba 3-10 veces corta en CNN y a alta resolución. Ahora el pico sale de los
bytes guardados medidos (`performance_model.md` §3.1): error medio 4 % en las 150 medidas de
calibración y 5 % en la validación de 1536 px (dos puntos con pico; SwinV2-T no cabe, como en la medida) y
9 de 10 OOM bien clasificados en la 3060 Ti. Pendiente:
gradient checkpointing (la sonda da tres puntos, pocos para ajustarlo y validarlo).

**Reunión del 24/11:** el tutor propone mirar el entrenamiento elástico y se ocupa de lo del
dataset y de conseguir más máquinas. El estudio
([`research/entrenamiento_elastico.md`](research/entrenamiento_elastico.md)) propone tres pasos:
reanudar a mitad de época con `--max-restarts`, predecir el coste de los reinicios y elegir cuántas
GPU usar, y elasticidad real con lote global fijo.

**VERODE operativo de nuevo (26/11/2026; PR #285).** Con la VPN, la
V100 de `verode21` (el único nodo vivo) sirve para dos cosas:
- **Predictor en una tercera GPU:** barrido sintético (79 medidas) y ocho entrenamientos reales de
  PANDA. Sin calibrar, 19 % de error en el barrido a 512 px; con entrenamientos reales, 13 %
  calibrado o no (30 % con solo FLOPs). La potencia de la V100 pasa de 103 a 181 W (medida).
- **PANDA con más tejido:** con 16 tiles el mosaico deja fuera el 38 % del tejido (el 91 % de las
  biopsias tiene más de 16 tiles con tejido). Mosaicos de 36 y 64 tiles generados en el SSD local
  y copiados a VERODE (`~/datasets/panda/`); resultados en el párrafo siguiente.

**Resultados de la noche del 26 al 27/11 (VERODE, 12 entrenamientos sin fallos; `docs/datasets/panda.md`,
"Mosaicos más grandes").** Ver más tejido (36 o 64 tiles) sube el AUC de cáncer sí o no en todas
las variantes, pero el QWK solo cuando además cada tile se ve con más detalle: **Swin-T con 36
tiles a 1024 px, 0,845 ± 0,007 con TTA, +0,018 [+0,002; +0,035]** frente a 16 tiles. La TTA × 8
(`eval --tta 8`, PR #286) suma algo y estabiliza las semillas. **Un conjunto de dos modelos
elegido en validación (ViT-B con 36 tiles a 768 px + Swin-T con 36 tiles a 1024 px, con TTA) da
QWK 0,869 en test**, la cifra más alta del proyecto (antes 0,858 con 8 modelos; la diferencia de
QWK no es significativa, la de exactitud y AUC sí, y ViT-B tiene una sola semilla). Los mismos runs
validan la potencia de la V100 (191 W frente a 181 W) y dan un 22 % de error de tiempo a
768-1024 px.

**Confirmación (27-28/11, 5 entrenamientos sin fallos).** Con 36 tiles, ViT-B y SwinV2-T suben el
QWK +0,028 y +0,024 (significativos) frente a 16 tiles; el conjunto de dos modelos repetido con runs
independientes da 0,870 y 0,860, al nivel del de 8 modelos en QWK y mejor en exactitud y AUC.
ViT-B con 36 tiles a 1024 px, 0,864 con TTA (una semilla).

**29/11/2026.**
- **PANDA, conjunto de tres modelos:** ViT-B con 36 tiles a 1024 px y tres semillas da 0,857 ± 0,008
  (+0,005 frente a 768 px, no significativo; AUC sí). El conjunto elegido en validación ViT-B 768 +
  ViT-B 1024 + Swin-T 1024 (TTA) da **QWK 0,887 / 0,883 / 0,879** con tres semillas, +0,013 a
  +0,019 sobre el par anterior; con las nueve redes, 0,891. El hueco honesto con los ganadores del
  concurso es de unas 0,02-0,04 (su test tenía etiquetas de expertos;
  [estudio](research/panda_soluciones_y_datasets.md), PR #294).
- **Predictor:** comparación con modelos de referencia (PR #292): el de tres términos no pierde con
  ninguno (15 % con el modelo fuera, 27 % con la GPU fuera). Hueco nuevo: la **memoria** a alta
  resolución en CNN (ConvNeXt-T y EfficientNet-B0 a 1536 px: 22,4 y 15,9 GiB medidos frente a 8,7 y
  1,7 GB estimados).
- **Web:** el diagrama de *Architecture* es ahora la figura formal de cada familia, con los números
  leídos del modelo real (ViT, Swin/SwinV2, ConvNeXt, ResNet, EfficientNet; PR #305), `paravit arch`
  y catálogo en `docs/modelos/figuras/`.
  Antes, vista *Architecture* del Inspector (PR #296): el modelo como diagrama coloreado en vivo
  por activaciones, gradientes, actualización residual, entropía de la atención y rango efectivo
  (detector de *rank collapse*, Dong et al. 2021); ninguna
  herramienta revisada lo hace ([estudio](research/herramientas_comparables.md), PR #293).
- **Web:** rediseño profesional (PR #306): tema nativo claro y oscuro, colores fijos por split y por
  run, estados con punto de color, nombres de run cortos, barra lateral de 300 px, Compare sin radar
  y textos sobrios sin emojis ni separadores decorativos ([guía](research/frontend_referencias.md)).
  Pendiente de la revisión visual del autor.
- **PANDA, cabeza auxiliar de Gleason** (opt-in, PR #295): entrenada con tres semillas de ViT-B y SwinV2-T a 512 px (29/11/2026), no mejora (0,824 y 0,806 frente a 0,822 y 0,820 sin ella).

**Validación externa (29/11/2026, PRs #300 y #304):** SICAPv2 y Arvaniti preparados en el SSD
(`mosaics_36x256` y `mosaics_16x256`) y probados con un Swin-T de 16 tiles (QWK 0,862 y 0,347).
Con los tres modelos de 36 tiles de la semilla 42 y su conjunto (elegido en PANDA): SICAPv2 0,916;
Arvaniti 0,476 (blanco) y 0,627 (relleno repetido), significativamente mejor que el de 16 tiles en
todos los casos; en el TMA 80, 0,529 y 0,385 con cada patólogo frente a un techo entre patólogos
de 0,658. Falta repetirlo con otras semillas.

**36 tiles a 1536 px (29/11/2026, VERODE, terminado; `docs/datasets/panda.md`).** ConvNeXt-T
0,854, EfficientNet-B0 0,831 y SwinV2-T 0,849 de QWK de test con TTA (semilla 42). Las CNN se
ponen al nivel de los transformers (ConvNeXt-T sube de 0,796 con 16 tiles a 512 px); SwinV2-T no
gana frente a 768 o 1024 px y tarda unas 5 h por run. El conjunto elegido en validación con los
runs nuevos da 0,878-0,880 en test y **no mejora** al de tres modelos (0,887; −0,010, no
significativo). Decisión: no repetir semillas a 1536 px; el conjunto de referencia sigue siendo
ViT-B 768 + ViT-B 1024 + Swin-T 1024.

**Runs con el monitor de arquitectura (29-30/11/2026, VERODE, terminados).** ViT-B, Swin-T,
SwinV2-T, ConvNeXt-T, ResNet-50 y EfficientNet-B0 con `--monitor` (16 tiles a 512 px, semilla 42),
QWK de test en línea con los runs sin monitor. Logs en `logs/verode/panda/single/`; los
`events_*.jsonl` e `inspect_*/` (no se commitean) están en la copia local y en
`~/paravit_diag/logs/verode/` de VERODE. Sirven para ver la figura formal en vivo en la web.

**Web v2 (01/12/2026, fases 1 y 2 hechas; [`web_v2.md`](web_v2.md)).** A petición del autor, una web
nueva (FastAPI + React) en paralelo a Streamlit, que se mantiene hasta la paridad. Fase 1 (PR de
`feature/web-v2-fase1`): API `src/api/`, `paravit web`, páginas Runs y Run con mapas de calor por
capa y job de CI del frontend. Fase 2 (`feature/web-v2-fase2`): *Inside the model* en la página
Run (mapa capa × época, comprobación del LLRD, lecturas, figura de la arquitectura coloreada,
atención por cabeza, histogramas y alertas). Siguientes fases: Compare, Launch con SSE, Predictor
y Dataset, y retirar Streamlit.

**La web como producto (30/11/2026, hecha; [`web_producto.md`](web_producto.md)).** El autor la
veía más profesional pero difícil de interpretar ("vomita datos") y pidió lanzar entrenamientos
desde ella sin quitar la CLI. Investigación en `research/frontend_stack.md`: se sigue en Streamlit y
se ataca la estructura. Hecho en un día, por fases y con agentes en paralelo (PRs #311-#321):
lanzador `src/jobs/` con `paravit train --detach` y `paravit jobs` (dos revisiones independientes:
PID reutilizado y asociación job-run corregidos); veredicto de una frase por run
(`src/analysis/verdict.py`); navegación nativa con seis páginas por pregunta (Runs, Run, Launch,
Compare, Predictor, Dataset; Live, Inspector y Run results se funden en Run); Launch con hardware,
estimación, comprobaciones y lanzamiento; Compare y Predictor abren con su conclusión; matriz de
confusión con lectura para tareas de una etiqueta. El invariante pasa a "la web no entrena en su
proceso" y el servidor escucha solo en 127.0.0.1. **Probado de extremo a extremo**: un MedMNIST
lanzado desde el navegador (estimado 5 min, real 4) se siguió en Runs y Run hasta el final. Al
usarla salieron y se corrigieron: test de `eval` sin carpeta con checkpoints fuera de
`checkpoints/`, energía y `epoch_metrics` ausentes con la traza deep, y avisos de gradiente
recortado tomados por problemas.

**Runs con todas las opciones para la web (30/11/2026, terminados).** VERODE (cola
`cluster/experiments/v100_web_completo.sh`): Swin-T y ViT-S en PANDA (QWK de test 0,833 y 0,812;
diferencia no significativa), ViT-S en BigEarthNet demo (F1 de test 0,478 sobre el test completo:
modelo de 8 épocas con 6.500 imágenes, solo para llenar la web) y benchmark con estudio de
convergencia. Local: MedMNIST derma, breast y chest (AUC de test 0,934, 0,894 y 0,772) y el run
lanzado desde la web. Logs en `logs/` (los `events_*`, `inspect_*` y `test_preds_*` no se
commitean). VERODE queda sin trabajos.

**Siguiente:** el diseño H de la Overview está completo y en `develop` (PR #347: visor de casos
con Grad-CAM, grado a grado, deltas desde la época 1, nombres legibles y detalles). La auditoría de
datos del revisor (05/12/2026) recalculó desde `logs/` la banda, la confusión, los casos, las
imágenes, el Grad-CAM, *Inside the model* y los detalles en PANDA, BigEarthNet y DermaMNIST, y
recorrió los 186 runs sin errores; se corrigieron la entrada de MedMNIST, el tiempo por época, el
batch por GPU en DDP, la Accuracy en multietiqueta y el texto del visor. Los hallazgos menores de la
incidencia #348 se corrigen en `fix/web-auditoria-348`. Pendiente: la opinión del autor sobre la web (`paravit web`, puerto 8600). Después: web v2 fase 4 (Launch; Compare hecha el 05/12, PR de `feat/web-compare`); de la línea por capas,
el número de parámetros por grupo en los eventos `layers`, activaciones muertas por neurona en el
monitor y un colapso provocado para calibrar los umbrales; primer paso de los modelos elásticos
(coste de los submodelos de un ViT sin entrenar); validación externa de las semillas 43 y 44; modelo
de tres términos para fp32; término de I/O.
Pendiente del autor o del tutor: confirmar el experimento mínimo de modelos elásticos; cómo se
colaborará en el repositorio (lo coordina otro profesor); el dataset nuevo y las máquinas. De la auditoría de privacidad, tres decisiones del autor: sustituir la
clave SSH sin contraseña de VERODE (acceso a toda la cuenta de GitHub) por una *deploy key* de un
solo repo y activar `enforce_admins` en `main`; usar el correo `noreply` de GitHub en los commits;
revocar el `GH_TOKEN` antiguo de los Secrets de Kaggle si sigue existiendo.

**Último bloque (23/11/2026, noche):** fase 3 de la web (primer bloque) y fase 4 de clúster
(Slurm + Apptainer), el predictor de tres términos integrado y validado con entrenamientos reales,
y una fuga de memoria del perfilado corregida (PRs #259-#263, todos en `develop`). El detalle está
en "Avance del plan", más abajo. El lote `strategies_512` de Kaggle ya está analizado (una T4 frente a dos). Pendiente del
autor: la VPN de VERODE, para probar el clúster y validar el predictor en una tercera GPU.

**Fase 0 de la auditoría (23/11/2026): errores corregidos** (PR a `develop`). DDP con el índice del
dispositivo y no con el rank global (multinodo), `test_<sello>.csv` atribuido a su run y no a toda
la carpeta, `paravit runs` con la métrica principal del run, QWK y semilla en los resúmenes de
semillas (la línea `Configuración:` de DDP lleva ya `seed=` y `loss=`), `gpu_spec()` sin coincidencia
por subcadena, test del muestreador independiente de `CUDA_VISIBLE_DEVICES` y reglas de `.gitignore`
para `events_*.jsonl` y `test_preds_*.npz`. Siguiente: fase 1 (entorno y perfiles de máquina).

**Criba de modelos en PANDA (22/11/2026): Swin-T mejora a la base.** Con la misma receta que el
ViT-S a 512 px (el LLRD ya funciona con cualquier modelo de timm, PR #234) se probaron siete
modelos con una semilla en la GPU local. Solo Swin-T (`swin_tiny_patch4_window7_224`) se sale:
con tres semillas, **QWK de test 0,821 ± 0,011 frente a 0,794 ± 0,012, +0,027 [+0,008; +0,046]**,
la primera mejora significativa del QWK en el proyecto; también la exactitud (+0,058) y el AUC de
cáncer sí o no (+0,017). Un Swin-T rinde como el conjunto de tres ViT-S (0,819), con un 60 % más
de tiempo por run (38 min). ConvNeXt-T, que parecía mejorar con la semilla 42, queda igual con tres
(+0,002); DeiT-III-S, EVA-02-S, EfficientNet-B0 y EfficientNetV2-S empatan con la base y ResNet-50
queda por debajo (−0,075). Swin-T pasa a ser el modelo de referencia. Tablas en
[datasets/panda.md](datasets/panda.md#criba-de-modelos-22112026).

**Modelos grandes y conjuntos de arquitecturas (23/11/2026): QWK de test 0,858.** En Kaggle
(2 × T4), SwinV2-T (0,835), ViT-B (0,823) y ConvNeXt-S (0,811) superan a la base con la semilla 42,
pero ninguno a Swin-T; tampoco las variantes de Swin-T (pesos in22k, 25 épocas). Lo que sí sube es
**mezclar arquitecturas**: con los miembros elegidos solo en validación (el mejor run de cada
arquitectura, los 8 primeros), el conjunto da **0,858 en test**, +0,029 [+0,013; +0,047] sobre el
conjunto de tres semillas de Swin-T (0,829), y dos arquitecturas (Swin-T + SwinV2-T) ya dan 0,852.
Para elegir sin mirar el test se guardaron las predicciones de validación de los 21 runs.

**PANDA a 1.024 px en Kaggle (20-21/11/2026), pregunta cerrada:** con tres semillas por
resolución (1.024 px en 2 × T4 con DDP; 512 px en local), el QWK de test pasa de 0,794 ± 0,012 a
0,804 ± 0,017, una diferencia de **+0,010 [−0,010; +0,030] que no es significativa**. El 0,821 de
la primera semilla fue suerte. Sí mejoran de forma significativa la exactitud (+0,030
[+0,013; +0,048]) y el AUC de cáncer sí o no (+0,014 [+0,006; +0,022]). El conjunto de las tres
semillas da 0,815-0,819 a las dos resoluciones. A 1.024 px cada época cuesta 4,5 veces más, así
que **el QWK no está limitado por la resolución** y se sigue a 512 px. El control a 512 px en
Kaggle (0,801) confirma que Kaggle y la máquina local son comparables. El predictor subestima el
tiempo en T4 (−40 % a 512, −16 % a 1.024), porque las T4 trabajan limitadas por potencia (reloj
mediano 960 MHz frente a 1.590). Tablas en
[datasets/panda.md](datasets/panda.md#tres-semillas-a-1024-px-21112026) y
[performance_model.md](performance_model.md). Por el camino se corrigieron dos fallos de DDP: los
checkpoints guardaban el prefijo `module.` (PR #214) y `--seed` no cambiaba el orden de los datos
(PR #216).

**Web multi-dataset (20/11/2026):** el panel conoce el dataset y la métrica de cada run (QWK en
PANDA, AUC en MedMNIST, F1 en BigEarthNet), con etiquetas que distinguen semilla, pérdida, hospital,
color y resolución, paneles de dataset solo para el dataset en curso y *Compare* con agregación por
semilla (media ± desviación y banda). Cada run escribe un manifiesto `run_<ts>.json` (se versiona,
a diferencia de los eventos) y `scripts/backfill_run_manifests.py` lo genera para los viejos
([esquema](eventos.md#manifiesto-del-run-run_ddmmyyyy_hhmmssjson)). Los manifiestos de los runs
anteriores están en `logs/`; los de PANDA salen de sus eventos y los demás, de la línea
`Configuración:`.

**Reunión con el tutor (20/10/2026):** se le presentaron la etiqueta `v1.0-tfg`, el diseño
multi-dataset, MedMNIST y el trabajo con agentes de IA. **El tutor enviará el dataset médico
concreto** en el que centrar el trabajo; hasta entonces, MedMNIST sirve de banco de pruebas y el
diseño debe seguir admitiendo datasets nuevos sin tocar el entrenamiento. Pidió además **analizar
con más detalle la inferencia en las trazas**, para ver en tiempo real las decisiones del modelo
durante el entrenamiento, posiblemente desde la web. Auditoría y plan en "Auditoría de
observabilidad (25/10/2026)" y en la fase 4.

**Dataset del tutor (02/11/2026): PANDA** (*Prostate cANcer graDe Assessment*, Kaggle 2020;
Radboud y Karolinska): 10.616 biopsias de próstata (WSI `.tiff` de tres niveles, 1×/4×/16×,
~25-33 k px de alto a ~0,45-0,49 µm/px) con grado ISUP 0-5 y el hospital de origen. Licencia
CC BY-NC-SA 4.0. Karolinska concentra los grados bajos y Radboud los altos, y tiñen distinto:
riesgo de que el modelo aprenda el centro (comprobarlo con *Subgroups*). Descarga en
`/ruta/a/datasets/panda/` (zip de 193 GB; `uvx --with six kaggle competitions download
-c prostate-cancer-grade-assessment`, token en `~/.kaggle/access_token`). Primer prototipo de
preparación: mosaico de los 16 tiles de 256 px con más tejido del nivel 4× (1024 px, 80-90 % de
tejido, <1 s por biopsia). Se presenta al tutor el 03/11/2026.

**Decisión (02/11/2026, el autor la delega):** primero **mosaico + multiclase con QWK** a 512 px
(no toca el entrenamiento; es el enfoque de los ganadores de Kaggle). Después, pérdida ordinal; MIL
queda como mejora si el mosaico se queda corto; los modelos de base de patología (UNI,
CTransPath) se descartan porque apenas entrenan el ViT. Se usan las 10.616 biopsias; la limpieza
de etiquetas ruidosas, más adelante. Detalle en [research/panda.md](research/panda.md).

**Reunión con el tutor del 20/11/2026:** informe con las mejoras de PANDA, medidas clínicas,
generalización entre hospitales, Grad-CAM y lista de lo que pedir del dataset del médico (fuera
del repo, en la carpeta de reuniones del autor).

**Reunión con el tutor del 24/11/2026:** informe de seguimiento (conjunto de seis modelos con
kappa 0,85, predictor de tres términos integrado, herramienta y clúster; fuera del repo, en la
carpeta de reuniones del autor). Salió bien. El tutor propone estudiar el **entrenamiento
elástico** (*elastic training*: seguir entrenando cuando cambian los recursos) como línea para el
proyecto, y está gestionando el dataset del contacto médico y el acceso a más máquinas.

**Hecho:**
- **Versión 1.3.0 en `main` (21/11/2026):** OUSM, limpieza de etiquetas fuera de pliegue,
  conjunto de checkpoints en `eval` y 17 dependencias al día (numpy 2.5, pandas 3.1, plotly 7,
  timm 1.0.31…; PR #213). Las dependencias se validaron con la suite completa (también con los
  avisos de deprecación como errores), una época de PANDA en GPU con el entorno viejo y el nuevo
  (Val QWK 0,7177 frente a 0,7176, mismo tiempo) y un recorrido de la web con `AppTest` (6 páginas
  y 13 vistas del Inspector, sin excepciones e idénticas en los dos entornos).
- **Versiones 1.1.0 y 1.2.0 en `main` (20/11/2026)**, con etiqueta y release. La 1.1.0 llevó
  PANDA, la medición clínica, la inspección del entrenamiento y la seguridad del repositorio
  (secret scanning, Dependabot, CodeQL, gitleaks, ramas protegidas). La 1.2.0 lleva las
  dependencias sin vulnerabilidades y torch 2.15, los checkpoints por run (`best.pt`/`last.pt`,
  escritura atómica; los DDP y de paralelismo de modelo ya cargan en `eval.py`), el registro de
  backbones no timm (`hf:`, I-JEPA, sonda lineal), la guía para colaboradores, la web
  multi-dataset, `--seed`/`--data-root` en todos los scripts y los kernels de Kaggle con los
  primeros runs de PANDA a 1.024 px.
- **El Inspector lee las predicciones de test (20/11/2026):** `eval --save-predictions` sin ruta
  guarda `test_preds_<ts>.npz` en la carpeta de logs del run (sello deducido del checkpoint) y la
  web ofrece la fuente «Test (eval)» en Curves, Clinical (con cortes «grado ≥ k»), Calibration y
  Subgroups. Solo se abren ficheros de `logs/`.
- **PANDA, mejoras y generalización (18-19/11/2026, PRs #186-#189):**
  - **Con tres semillas, ni la pérdida ordinal `ce_emd` ni los aumentos de color mejoran el QWK
    de forma clara a 512 px.** Base 0,794 ± 0,012 y ordinal 0,802 ± 0,009 en test (ordinal −
    base por semilla: +0,025, +0,005 y −0,005). Con una sola semilla la ordinal parecía mejorar
    (intervalo *bootstrap* del test sin el 0): ese intervalo no recoge la variación del
    entrenamiento, así que desde ahora se compara con tres semillas. El color (una semilla) no
    mejora y multiplica por 2,5 el tiempo por época (el `ColorJitter` va en CPU).
  - Cortes clínicos (media de 3 semillas, ordinal): ISUP ≥ 1, sensibilidad 0,90 / especificidad
    0,83 / AUC 0,95; ISUP ≥ 2, 0,81 / 0,90 / 0,93. La ordinal sube la especificidad de ISUP ≥ 1
    (0,78 → 0,83).
  - Entrenado en un solo hospital, el QWK cae en el otro: Radboud 0,81 → Karolinska 0,55;
    Karolinska 0,75 → Radboud 0,37. Ni la ordinal ni el color lo evitan (una semilla). La
    literatura ve la misma caída. Tablas en [datasets/panda.md](datasets/panda.md).
  - Código: `data.color_jitter` y `data.providers` en PANDA, `groups.npz` del monitor (vista
    *Subgroups*), `eval --save-predictions` con tablas por grupo y cortes «grado ≥ k»
    (`src/analysis/clinical.py`), y la revisión de medición clínica con la lista para un dataset
    clínico ([research/medicion_clinica_prostata.md](research/medicion_clinica_prostata.md)).
  - Infraestructura local: `/home` (59 GB) se llenó con los checkpoints. `checkpoints/local` y
    `checkpoints/runs` son ahora enlaces al SSD (ignorados por git), y los entrenamientos largos se
    lanzan como servicio de usuario con `nice`.
- **PANDA, línea base (02/11/2026):** dataset descargado y descomprimido (412 GB en el SSD), mosaicos
  de las 10.616 biopsias (0 errores, 8 GB) y partición 7.433/1.593/1.590. ViT-S a 512 px en la
  RTX 3060 Ti local (82 s/época, parada en la época 14): **QWK 0,781 en test** (0,814 en
  validación), exactitud 0,609, 88 % a un grado o menos; por centro, 0,745 (Karolinska) y 0,760
  (Radboud). Sobreajusta desde la época 5. Detalle en [datasets/panda.md](datasets/panda.md).
  PR #184: la línea `Configuración:` dice la pérdida real de la tarea y el log muestra `qwk`/`auc`
  por época.
- PANDA (PRs #179-#182, revisados por el agente revisor): estado del arte
  (`docs/research/panda.md`), script de mosaicos, partición fija 70/15/15 estable por huella,
  ficha `panda` ordinal, config a 512 px con `select_by: qwk`. Núcleo: `DatasetSpec.ordinal` + QWK
  (`val_qwk`) y `model.img_size` (cuatro estrategias, `eval.py`, benchmark).
- Fases 1 (higiene) y 2 (abstracción de dataset y tarea, verificada en GPU con las cuatro
  estrategias).
- Fase 3, primer bloque: MedMNIST (cuatro datasets médicos) con **3 semillas**. DermaMNIST y
  PathMNIST superan a todas las referencias oficiales; BreastMNIST y ChestMNIST, dentro del rango.
  AUC en validación y test, selección por AUC, umbral elegido en validación, `--seed` y
  `scripts/summarize_runs.py`.
- Predictor: perfilado automático de cualquier modelo de timm (fase 5, primer punto), revisado
  por el agente revisor y corregido.
- Web: AUC de validación y filtro por dataset. Estado del arte sobre predicción del rendimiento
  y sobre observabilidad (`docs/research/`).
- Fase 4, primer bloque (observabilidad): **flujo de eventos** `events_*.jsonl` en cada run
  ([esquema](eventos.md); observadores del bucle, *heartbeat*, nunca detiene el entrenamiento) y
  pestaña **Live** de la web, que sigue el run en tiempo real. Verificado con un entrenamiento real
  en GPU seguido desde el navegador. PRs #160-#163.
- Fase 4, segundo bloque: **inspección profesional del entrenamiento** (PRs #164-#175), con el
  [inventario del sector](research/inventario_herramientas_observabilidad.md) como referencia:
  - Terminal: monitor de predicciones (`--monitor`: subconjunto fijo de validación por época con
    probabilidades, pérdida por imagen, *embeddings* y Grad-CAM), estadísticas por capa
    (gradientes, pesos, ratio de actualización, histogramas), métricas de sistema (GPU/CPU/RAM),
    rendimiento por batch (espera del DataLoader, muestras/s) y **alertas** (NaN, divergencia,
    sobreajuste, gradientes, cuello de I/O, GPU al límite). Nada de esto cambia el entrenamiento
    (tests de pesos idénticos) y todo queda fuera del tiempo medido.
  - Análisis (`src/analysis/`, NumPy): curvas ROC/PR, calibración completa (ECE, pendiente,
    intercepto), IC *bootstrap*, punto de operación clínico, subgrupos, cartografía y proyecciones.
  - Web: página **Inspector** con 13 vistas (System, Performance, Predictions, Errors, Curves,
    Clinical, Calibration, Subgroups, Dynamics, Embeddings, Explain, Layers, Alerts), en vivo y a
    posteriori. `paravit report` genera un **informe HTML** autocontenido con la lista TRIPOD+AI.
  - Verificado con entrenamientos reales en GPU (DermaMNIST) recorriendo cada vista en el navegador.
- Arnés de trabajo con IA (agentes, skills, hooks, permisos, lint en CI y pre-commit).
- Corregidos los fallos de `model.dropout` (todos los runs del TFG usaron 0.1) y del heterogéneo
  con `pos_weight`.
- Limpieza de trazas (deuda de la auditoría): docstrings de `plot`/`confusion` al día,
  `LayerHooksDecorator` al logger, tests de los metric reporters, `psutil` declarado y
  `--trace deep` con `batch-table` ya alimenta a `batch-monitor`.

**OUSM (21/11/2026):** con tres semillas a 512 px (k = 2 de 16), el QWK de test queda en
0,793 ± 0,006 frente a 0,794 ± 0,012 de la base (−0,001 [−0,014; +0,013]): **no ayuda**. Sube algo
Karolinska y baja Radboud, el hospital ruidoso, lo que sugiere que descarta biopsias difíciles de
verdad y no solo mal etiquetadas. Detalle en
[datasets/panda.md](datasets/panda.md#etiquetas-ruidosas-ousm-21112026). Balance de PANDA hasta
ahora: ni la resolución, ni la pérdida ordinal, ni los aumentos de color, ni OUSM mueven el QWK
medio (≈ 0,79-0,80). Lo único que lo sube es **promediar tres semillas (0,819)**.

**Limpieza de etiquetas fuera de pliegue (21/11/2026), pregunta cerrada:** cinco modelos en
validación cruzada sobre train marcan el 11,7 % de las biopsias (umbral de 1,5 grados fijado de
antemano), pero uno de cada cinco ejemplos de los grados 3-5. Con tres semillas sobre el train
limpio, el QWK de test baja a 0,779 ± 0,012 (−0,015 [−0,032; +0,000]; el conjunto de tres,
−0,038 [−0,060; −0,017]) y cae sobre todo Radboud. Con un modelo de QWK ≈ 0,78, la discrepancia
fuera de pliegue mide los errores del modelo en los grados altos más que el ruido de las
etiquetas. **Se cierra la línea de etiquetas ruidosas** (ni OUSM ni la limpieza ayudan). Detalle
en [datasets/panda.md](datasets/panda.md#limpieza-de-etiquetas-fuera-de-pliegue-21112026).

**Conjunto de checkpoints en `eval` (21/11/2026):** `--checkpoint` repetido promedia las
probabilidades de varios modelos (cargados de uno en uno). Con las tres semillas base reproduce el
QWK de test de 0,819 (0,8193, exactitud 0,674).

**Confirmación con semillas (23/11/2026).** Con tres semillas, ViT-B (0,822 ± 0,003), Swin-T
(0,821) y SwinV2-T (0,820) superan a la base (0,794) por igual; la pérdida ordinal con Swin-T da
0,827 ± 0,014 (+0,006, no significativo, igual que con ViT-S). El conjunto de 6 arquitecturas
repetido con runs de semillas que no intervinieron en su elección da 0,852 y 0,846 (+0,017-0,023
sobre el mejor conjunto de una arquitectura): la ganancia de mezclar arquitecturas se confirma.
Detalle en [datasets/panda.md](datasets/panda.md#confirmación-con-más-semillas-23112026).

**Predictor y arquitecturas (23/11/2026).** El tiempo de entrenamiento de arquitecturas que no
son ViT no sigue a los FLOPs: con 13 arquitecturas medidas con lotes sintéticos a 512 px (RTX 3060
Ti y una T4 de Kaggle), un modelo de dos términos (FLOPs + GB de activaciones que guarda autograd,
medidos en CPU) baja el error en validación cruzada de 193 % a 10 % y predice el coste relativo de
las arquitecturas en la T4, sin reajustar, con un 11 % (82 % con solo FLOPs). En la T4 queda un
factor común de 1,49 de causa sin identificar (sobre todo en el término de memoria) y la familia
Swin se escapa (+24-42 %). El −40 % de ViT-S a 512 px en Kaggle no es la GPU; la hipótesis es
contención de CPU, pendiente de un control con `num_workers=2`. Es estudio, no predictor todavía:
[performance_model.md, sección 8](performance_model.md#8-arquitecturas-distintas-de-vit-flops-frente-a-flops--memoria-23112026).
El benchmark ya usa los tamaños de partición del dataset de la config (PR #246).

**En curso (23/11/2026):** en Kaggle, el lote `seeds_512` (versión 5 del kernel): semillas 43 y 44
de SwinV2-T y ViT-B, para confirmarlos y repetir el conjunto con runs que no intervinieron en la
elección, y Swin-T con DDP en 2 × T4, el mismo run que el local en una GPU (comparación de
estrategias). Predicciones de validación y test en `checkpoints/runs/panda_m_*/` (local) y en
`/ruta/a/kaggle-out/panda_models_512/results/` (Kaggle). Las colas locales están en
`~/experimentos_paravit/cola_*.sh`. VERODE no es accesible sin la VPN de la ULL.

**Plan de profesionalización (23/11/2026, a petición del autor).** El autor pidió más estrategias
distribuidas consolidadas, un predictor más completo y una arquitectura, una usabilidad y una web
preparadas para trabajar en otras máquinas. Hay dos informes de base:
[research/auditoria_arquitectura_usabilidad.md](research/auditoria_arquitectura_usabilidad.md)
(hallazgos con evidencia y plan por fases) y
[research/estrategias_distribuidas.md](research/estrategias_distribuidas.md) (qué estrategias,
en qué orden y qué términos necesita el predictor). Orden: fase 0, errores (DDP multinodo con el
rank global, resultados de test atribuidos por carpeta, QWK y semilla en los resúmenes, búsqueda
de GPU); fase 1, entorno y perfiles de máquina (`paravit doctor`, torch por CUDA); fase 2, un solo
lanzador con un registro de estrategias; fase 3, web; fase 4, clúster (Slurm, Apptainer); fase 5,
estrategias nuevas (pipeline con micro-lotes, acumulación de gradientes y *activation
checkpointing*, FSDP2, ZeRO-1; ZeRO-1, la compresión del gradiente de DDP y FSDP2 ya están implementados, falta medirlos en Kaggle), cada una con su término en el predictor y validada en Kaggle.
Antes de modelarlas hay que medir el ancho de banda real entre las dos T4.

**Avance del plan (23/11/2026):**
- **Fase 0, hecha** (PRs #250-#252): DDP multinodo con el índice de la GPU local, resultados de test
  emparejados por sello (con respaldo para carpetas de un solo run), `paravit runs` con la métrica
  principal, QWK y semilla en los resúmenes, `seed=`/`loss=` en la línea `Configuración:` de todas
  las estrategias, búsqueda exacta de GPU, documentación al día, `.gitignore` de eventos.
- **Fase 1, en parte** (PR #254): `paravit doctor`, perfiles de máquina (`configs/machines/`,
  `--machine`, `PARAVIT_MACHINE` o el nombre del host; una config de la propia máquina no cambia) y
  `--set clave=valor`. Pendiente: torch por variante de CUDA (A2; cuidado: el `uv` local reescribe
  el lock) y el paquete instalable (A8).
- **Fase 2, hecha** (PR #257): lanzador único (`src/training/launch.py`) con registro de estrategias
  (`src/training/strategies.py`); los cuatro `scripts/train_*.py` son envoltorios; todas las
  estrategias aceptan las opciones comunes (`--resume`, `--inspect`, `--batch-size`…). Comprobado
  en GPU: mismos logs y métricas que antes con las cuatro estrategias.
- **Fase 3, primer bloque, hecho** (PR #260): web con selector de runs con búsqueda y filtros,
  enlaces directos (`?run=<sello>&tab=<sección>`), tabla de test por dataset, rutas de datos desde
  los perfiles de máquina, clases desde el manifiesto del run, título ParaViT-Lab, colores aptos
  para daltonismo y *GPU time* por número de GPU. Pendiente: C2 (estimación frente a medida con el
  manifiesto del run y el predictor nuevo) y vista de conjuntos.
- **Fase 4, hecha salvo probarla en el clúster** (PR #261): `paravit train --launcher slurm`
  (rendezvous `c10d` en el primer nodo, el mismo comando en todos), plantillas
  `cluster/slurm/*.sbatch` (también con `srun`) y receta Apptainer cu118 **sin construir**
  (`cluster/README.md`). Falta probarlo en VERODE, que necesita la VPN.
- **Fase 5, empezada:** acumulación de gradientes y *activation checkpointing* (PR #259).
- **Predictor de tres términos integrado** (PR #263): con AMP, el throughput sale de cómputo +
  tráfico de memoria + coste fijo por paso (`THROUGHPUT_FITS` para la 3060 Ti y la T4, el resto
  por hoja técnica). La 3060 Ti se recalibró con un barrido de lotes que mide el coste fijo
  (18 ms). Con entrenamientos reales de PANDA, el error medio del tiempo por época baja del 20 %
  al 8 % (3060 Ti) y del 47 % al 17 % (2 × T4). Revisión independiente hecha. Detalle en
  [performance_model.md §8](performance_model.md).
- **Fuga de memoria corregida** (PR #262): perfilar modelos retenía sus activaciones (hasta 9,7 GB)
  y contribuyó a que `systemd-oomd` cerrara la sesión de escritorio el 23/11. En esta máquina
  (15 GB) los tests se ejecutan con `systemd-run --user --scope -p MemoryMax=5G` y nunca dos
  baterías a la vez.
- **Una T4 frente a dos (24/11/2026):** con la segunda T4, ViT-S acelera ×1,35 y Swin-T ×1,71, sin
  cambio de QWK. Con dos GPU manda la decodificación en CPU de Kaggle (4 vCPU al 100 %); el control
  con 2 procesos de carga es más lento, así que no es contención. All-reduce medido: 4,05 GB/s
  (el predictor supone 16). Detalle en
  [datasets/panda.md](datasets/panda.md#una-t4-frente-a-dos-en-la-misma-máquina-23-24112026).
  Siguiente: término de comunicación del predictor con la fórmula en anillo y el β medido,
  throughput en fp32, pipeline con micro-lotes (fase 5) y C2 de la web.

**Siguiente paso recomendado:** (1) **Adaptación a otro hospital:** ajustar con pocas biopsias
del otro centro y medir cuántas hacen falta (lo que habrá que hacer con el dataset del médico);
normalización de tinción (Macenko). (2) Con Swin-T como referencia: ver si los modelos grandes de
Kaggle (SwinV2-T sobre todo) suben más, y llevar Swin-T a las estrategias de distribución (DDP en
2 × T4 frente a una GPU, y el tiempo medido frente al del predictor). Después, MIL con atención
sobre los tiles si el mosaico se queda corto. (3) Grad-CAM frente a las máscaras de PANDA. (4) Predictor: el tiempo en T4 (limitación
por potencia, lotes pequeños por GPU).

Técnicos: aumentos de color en GPU y el Grad-CAM del monitor sin memoria a 1.024 px en la T4 (es
un aviso, no detiene el run). Pendientes de la fase 4: `paravit explain` con la prueba
de cordura de Grad-CAM.

**Decisiones pendientes del autor o del tutor:**
- Dataset del contacto médico del tutor (24/11: el tutor está en contacto): qué se puede pedir
  y cuándo (lista en [research/medicion_clinica_prostata.md](research/medicion_clinica_prostata.md)).
- Pedir la preparación y los resultados del TFG previo que usó PANDA (referencia para compararse).
- Si se acepta `pytorch-grad-cam` (MIT) como dependencia para los mapas de explicación.
- Elegir el enfoque de la contribución entre los tres de
  [`docs/research/estado_del_arte_prediccion.md`](research/estado_del_arte_prediccion.md).
- Reevaluar el checkpoint v4 del TFG en Verode con el umbral de validación (fue 0,40).
- Máquinas nuevas a las que dará acceso el tutor (24/11: las está gestionando).
- Entrenamiento elástico (propuesta del tutor, 24/11): decidir si entra como línea de trabajo
  tras el estudio de `docs/research/entrenamiento_elastico.md`.
- En cada clon nuevo, instalar el pre-commit una vez (ya instalado en el equipo local):
  `uvx pre-commit install --hook-type pre-commit --hook-type commit-msg`.

## Diagnóstico de partida (auditoría del 17/10/2026)

La base de software es sólida: decoradores, cuatro estrategias, CLI, web y tests. Los dos puntos
débiles de cara a publicar son:

1. **Todo asume BigEarthNet:** el dataset, la tarea (multi-etiqueta), las métricas, el benchmark y
   el predictor.
2. **El predictor está calibrado con pocos puntos:** casi todo sale de vit_base en una T4, en una
   sola sesión y con una repetición por configuración.

Las dos líneas se refuerzan entre sí: cada dataset tiene un **perfil de I/O distinto** (tamaño,
formato, decodificación), y el I/O es justo donde el predictor falla más (+130 % en vit_tiny).

### Acoplamiento a BigEarthNet

| Sitio | Qué asume |
|---|---|
| `src/data/dataset.py` (ahora `bigearthnet.py`) | 19 clases CORINE, TIFF por banda (rasterio), `/10000`, normalización ImageNet, rotaciones de 90° |
| `src/models/vit.py` | 3 canales de entrada (no pasa `in_chans`) |
| `src/training/trainer.py`, `metrics.py` | Multi-etiqueta fijo: `sigmoid > 0.5`, F1 macro, búsqueda de umbral |
| `src/training/losses.py`, `decorators/confusion.py`, `scripts/eval.py` | Importan o duplican la lista de clases |
| `src/benchmark/benchmarker.py`, `checker.py` | Etiquetas sintéticas de 19 clases a 224² |
| `src/performance_model.py` | `N_FULL_TRAIN`, proporción val/train de 0,51, prior de calidad anclado a BigEarthNet |
| `src/web/` | ~35 referencias a nombres o grupos de clases |

### Limitaciones del predictor (`src/performance_model.py`)

1. **Una sola MFU (0,17)**, calibrada con vit_base en T4 y aplicada a toda GPU y modelo (de ahí el
   −24 % en ResNet50 y el +18 % en vit_large). *(Resuelto en precisión mixta el 23/11/2026: modelo de tres
   términos, cómputo + tráfico de memoria + coste fijo por paso, con coeficientes medidos en la
   3060 Ti y la T4 y transferidos por hoja técnica al resto; fp32, desde el 24/12/2026.)*
2. **Tabla cerrada de 6 modelos:** con cualquier otro, `predict()` devuelve `None`. *(Resuelto en la
   fase 5: perfilado automático; las activaciones siguen sin calibrar fuera de la tabla.)*
3. **`r_io` en img/s de BigEarthNet:** mezcla disco, decodificación y transforms, y no modela
   `num_workers` ni la caché de RAM.
4. **Sincronización simplificada:** `8P/β` por batch, sin solapamiento con el backward, sin factor
   de ring all-reduce, sin latencia y sin multinodo.
5. **Constantes ad hoc** calibradas con un solo run (heterogéneo `/50` y `×2.0`, MP `×0.25`,
   NFS φ=1,3; la potencia MP, 0,83 con un run, pasó el 24/11/2026 a un ajuste con 4 runs y 2 de validación).
6. **Solo estimaciones puntuales**, sin intervalos de incertidumbre.
7. **El prior de calidad (F1)** no se transfiere a otros datasets.

## Auditoría de observabilidad (25/10/2026)

Petición del tutor: ver con detalle qué decide el modelo durante el entrenamiento, en tiempo real
y desde la web. Inventario del código y revisión del sector en
[`research/observabilidad_entrenamiento.md`](research/observabilidad_entrenamiento.md).

**Diagnóstico:**

1. **No se guarda nada por muestra.** Las predicciones de validación se reducen a métricas
   globales, por clase y a la matriz de confusión; `eval.py` tampoco guarda predicciones por
   imagen. No hay forma de ver *qué* imágenes falla el modelo ni con qué confianza.
2. **No hay inferencia fuera del entrenamiento.** No existe un comando para clasificar imágenes
   sueltas ni para explicar una predicción (Grad-CAM, *attention rollout*).
3. **Todo es texto y CSV, sin formato estructurado.** La web reconstruye cada run con
   expresiones regulares sobre el log; las claves en español son un contrato frágil.
4. **La web no es "en vivo".** Lee los ficheros al interactuar o cuando caduca la caché (30-60 s);
   `refresh_interval` está definido pero nadie lo usa, y el monitor del sistema se retiró.
5. **Deuda menor:** docstrings que prometen PNG que no se generan, `LayerHooksDecorator` que solo
   imprime por consola, decoradores sin tests, `tensorboard` declarado y sin uso (se mantiene para un futuro exportador), y `psutil`
   usado y sin declarar.

**Decisión de diseño:** un único **flujo de eventos** (`events_*.jsonl`, solo rank 0, una línea
por evento y versionado) como fuente estructurada de cada run. Sirve a la vez para la vista en
vivo, para el análisis por muestra (eventos de panel) y para las medidas de la fase 4
(espera del DataLoader, potencia por GPU). Convive con los logs actuales, que siguen siendo el
contrato con la web existente. Los exportadores a TensorBoard o MLflow, si llegan, serán otros
consumidores del mismo flujo. W&B y ClearML se descartan por licencia e infraestructura.

**Orden:** (1) flujo de eventos y vista *Live*; (2) panel fijo de validación, predicciones por
muestra en test, calibración (ECE) y ROC/PR, con su pestaña en la web; (3) `paravit predict`;
(4) `paravit explain` con Grad-CAM fuera del bucle medido (los mapas se generan en el terminal y
la web solo los muestra). Lo que dependa del tipo de problema se resuelve en la `Task`, de modo
que funcione con cualquier dataset, incluido el que envíe el tutor.

## Fases

### Fase 1 — Higiene (en curso)
- [x] Etiqueta `v1.0-tfg` + GitHub Release.
- [x] Ramas locales mergeadas eliminadas; borrado automático de ramas al mergear activado en GitHub.
- [x] Ramas remotas ya mergeadas eliminadas (solo quedan `main` y `develop`).
- [x] `AGENTS.md` + `CLAUDE.md` mínimo + `CHANGELOG.md`; el antiguo `CLAUDE.md` repartido en `docs/`.
- [x] Checkpoints por run (20/11/2026): carpeta con sello de tiempo, `best.pt` + `last.pt` (`checkpoint.keep`), escritura atómica.
- [ ] (Opcional) Integración con Zenodo para tener un DOI de cada release.
- [x] Privacidad de logs, configs y docs (29/11/2026; ver «Estado actual»).
- [x] Seguridad del repo: `SECURITY.md`, Dependabot, CodeQL, auditoría de dependencias en CI y gitleaks en pre-commit (PR pendiente de merge: el lock tiene ~250 avisos en dependencias, a resolver con Dependabot).

### Fase 2 — Abstracción dataset/tarea (hecha, 17/10/2026)
- [x] `DatasetSpec` (clases, canales, tarea, lector, transforms) + registro elegible con `data.name`.
- [x] `Task` (multi-etiqueta / multiclase / binaria): define la pérdida, la activación, las
      métricas y si hay búsqueda de umbral.
- [x] BigEarthNet como primera implementación, con **tests de caracterización** y comparación
      en GPU de las cuatro estrategias con resultados idénticos.
- [x] Quitar las listas de clases duplicadas (eval, confusion, web) y leerlas de la ficha.
- [x] `in_chans` configurable en el modelo (las 12 bandas necesitan además un lector multibanda).
- [x] Corregido: `model.dropout` del YAML no se aplicaba (la cabeza usaba siempre 0.1).
- [x] Corregido: el builder no pasaba la pérdida configurada al trainer heterogéneo (`pos_weight` se perdía).
- [ ] La web (galería y estadísticas del dataset) sigue siendo específica de BigEarthNet.
- [x] El benchmark ya no toma de BigEarthNet los tamaños de split (salen del dataset de la config
      o de `--train-size/--val-size`), ni el perfil de I/O `*.tif` ni el prior de F1 (solo con
      BigEarthNet). Pendiente: un perfil de I/O propio de cada dataset, junto con el modelo de
      I/O de la fase 5.

### Fase 3 — Nuevos datasets (en curso)
- [x] MedMNIST: BreastMNIST (binaria, cáncer de mama), DermaMNIST (multiclase, melanoma),
      PathMNIST (multiclase, cáncer colorrectal) y ChestMNIST (multi-etiqueta); descarga con MD5,
      configs y comparación con las referencias oficiales ([ficha](datasets/medmnist.md)).
- [x] AUC macro en la evaluación de test (métrica principal en imagen médica).
- [x] El umbral óptimo se elige en **validación** (se guarda en el checkpoint) y `eval.py` lo
      aplica a test; antes lo buscaba sobre el propio test (el 0,631 del TFG está aclarado en el
      README; reevaluar el checkpoint v4 en Verode con el umbral de validación, que fue 0,40).
- [x] `select_by: auc` y AUC de validación en cada época (`val_auc` en el CSV); los configs de
      MedMNIST lo usan.
- [x] Repeticiones (3 semillas) y AUC en validación para MedMNIST: Derma y Path superan a todas las
      referencias oficiales; Breast y Chest, dentro del rango ([ficha](datasets/medmnist.md)).
- [ ] **PANDA** (dataset del tutor, 02/11/2026): preparación offline a mosaicos, partición propia,
      ficha, config, métrica QWK y subgrupos por centro.
  - [x] Preparación a mosaicos, partición 70/15/15, ficha y config (`docs/datasets/panda.md`).
  - [x] `model.img_size` para timm (entrada de 512) y métrica QWK (`ordinal=True`, `select_by: qwk`).
  - [x] Mosaicos y `splits.csv` del dataset completo y línea base a 512 px (QWK 0,781 en test).
  - [x] `groups.npz` con `data_provider` (vista *Subgroups*) y pérdida ordinal (sin mejora clara con 3 semillas).
  - [x] Aumentos de color y entrenamiento por hospital (generalización entre centros).
  - [x] Cabeza auxiliar de Gleason opt-in (`data.aux_gleason`, `training.aux_weight`; sin resultados).
  - [x] Cabeza de Gleason con tres semillas (ViT-B y SwinV2-T, 16 tiles a 512 px, 29/11/2026): no mejora.
  - [x] El benchmark (estudio de convergencia) admite las cabezas auxiliares (#324).
  - [ ] (Baja prioridad) La cabeza de Gleason con 36 tiles.
  - [x] Tres semillas de base y ordinal; ordinal y color entrenando en un solo hospital.
  - [x] Herramienta de comparación estadística de grupos de runs (`paravit compare-preds`, `docs/guia_de_uso.md`): media ± std, conjunto y *bootstrap* emparejado desde `test_preds.npz`.
  - [x] Selección de conjuntos en validación (`paravit select-ensemble`, `docs/guia_de_uso.md`): `per-group` y `greedy`, una sola evaluación en test.
  - [x] Más resolución: 1.024 px en Kaggle con tres semillas (21/11/2026). No mejora el QWK de
    forma significativa.
  - [x] Etiquetas ruidosas con OUSM (21/11/2026): no mejora el QWK.
  - [x] Limpieza de etiquetas fuera de pliegue (21/11/2026): empeora el QWK (−0,015).
  - [x] Validación externa: SICAPv2 y Arvaniti/TMA de Zúrich con mosaicos a la escala de PANDA y
    `eval.py` (29/11/2026; [sicapv2](datasets/sicapv2.md), [arvaniti](datasets/arvaniti.md)). Primera cifra con un
    Swin-T de 16 tiles: QWK 0,862 y 0,347.
  - [x] Validación externa con los modelos de 36 tiles y el conjunto de tres, semilla 42 (29/11/2026):
    SICAPv2 0,916; Arvaniti 0,627 con relleno repetido.
  - [ ] Validación externa de las semillas 43 y 44.
  - [x] Criba de modelos a 512 px (22/11/2026): Swin-T mejora el QWK de forma significativa
    (0,821 ± 0,011, tres semillas); ConvNeXt-T, DeiT-III, EVA-02 y EfficientNet empatan.
  - [x] Modelos grandes en Kaggle (ViT-B, ConvNeXt-S, SwinV2-T, EfficientNet-B3, MaxViT-T):
    ninguno supera a Swin-T (23/11/2026).
  - [x] Conjunto de arquitecturas elegido en validación: QWK de test 0,858 (23/11/2026).
  - [x] Semillas 43 y 44 de SwinV2-T, ViT-B, EVA-02-S y Swin-T ordinal; conjunto repetido con ellas (23/11/2026).
  - [ ] Adaptación a otro hospital y normalización de tinción.
- [ ] Siguiente dataset médico grande: NIH ChestX-ray14 a resolución completa o PatchCamelyon.
- [ ] NIH ChestX-ray14 (multi-etiqueta, 14 clases, PNG grandes: I/O dominado por la decodificación).
- [ ] Un dataset de cáncer: PatchCamelyon (binaria, HDF5, parches de 96²) o ISIC (multiclase).
- [ ] Una ficha por dataset en `docs/datasets/`.

### Modelos no timm (JEPA)
- [x] Registro de backbones (`BackboneSpec`), adaptador `hf:` de `transformers`, I-JEPA ViT-H/14 y
      sonda lineal (`model.freeze_backbone`); guía en [modelos/README.md](modelos/README.md).
- [ ] Entrenar y comparar JEPA frente a un ViT supervisado en PANDA (alumno nuevo; protocolo en la guía).
- [x] HistoEncoder (XCiT, patología de próstata) registrado; pendiente entrenarlo en PANDA.
- [ ] Normalización propia del backbone (hoy solo se avisa si difiere de ImageNet).

### Fase 4 — Instrumentación, observabilidad e inferencia
- [x] Flujo de eventos `events_*.jsonl` (esquema v1 en [eventos.md](eventos.md)): inicio con
      configuración y huella del entorno, épocas, batches, parada temprana y fin (también si falla).
- [x] Web: pestaña *Live* que sigue un run en curso con lectura incremental del flujo.
- [x] Web: rediseño profesional (tema nativo, paleta y estados coherentes, textos sobrios).
- [x] Web, fase B del rediseño: módulo puro del veredicto de un run (`src/analysis/verdict.py`).
- [x] Web, fases C y D del rediseño: navegación nativa (`st.navigation`, arriba), página *Runs*
      (runs en marcha, mejor test por dataset, filtros y tabla con el veredicto de cada run) y
      página *Run* única (resumen y cuatro pestañas) que sustituye a Live, Inspector y Run results.
- [x] Web, fase F: *Compare* y *Predictor* abren con la conclusión (quién es mejor y si la
      diferencia es real con el *bootstrap* emparejado; la respuesta para la configuración con el
      error típico del predictor), la matriz de confusión de las tareas de una etiqueta con su
      lectura, y la frase de comparación de *Run* dice de cuántos runs habla. Pendiente: la
      revisión visual del autor.
- [x] Web, fase E: página *Launch* (máquina, formulario, estimación, comprobaciones, comando,
      lanzar y seguir los jobs). Pendiente: probar un entrenamiento corto lanzado, seguido y parado
      desde el navegador en una GPU libre.
- [x] Limpieza de la deuda de las trazas (docstrings, `LayerHooksDecorator`, *batch hooks* con
      `batch-table`, dependencias).
- [x] Muestreo de sistema (evento `system`: GPU por NVML, CPU y RAM) y rendimiento por batch
      (`data_time_s`, `step_time_s`, `samples_per_s`, `data_wait_frac`) en el flujo de eventos
      ([inspeccion.md](inspeccion.md)).
- [x] Panel fijo de validación: probabilidades, pérdida, *embeddings* y Grad-CAM de un
      subconjunto fijo de validación en cada época (`--monitor`, `inspect_<ts>/`).
- [x] Análisis de la inspección en CPU: paquete puro `src/analysis/` (curvas, umbrales,
      calibración, confusión, cartografía, flips, peores errores, proyección 2D y lector de
      `inspect_<ts>/`); la web los muestra en la página *Inspector*.
- [x] Predicciones por muestra en test (`eval.py --save-predictions`) con métricas por grupo y
      cortes clínicos; calibración, curvas ROC/PR y peores errores ya los da el Inspector.
- [x] Que la web lea las predicciones de test (`test_preds_<ts>.npz`) además del panel de validación:
      selector «Validation / Test» en el Inspector (Curves, Clinical con cortes «grado ≥ k»,
      Calibration y Subgroups).
- [x] `paravit predict`: clasificar imágenes sueltas o una carpeta con un checkpoint (o un conjunto),
      con la transformación de evaluación de la ficha del dataset (`DatasetSpec.image_reader`).
- [x] `paravit explain`: qué partes de una imagen sostienen la respuesta, en el terminal y en *Probar una
      imagen*. Con oclusión y no con Grad-CAM, que en los ViT de DermaMNIST señala peor que un disco central
      ([`explicar.md`](explicar.md)).
- Segunda ola, según el [inventario del sector](research/inventario_herramientas_observabilidad.md)
  (lo que ninguna herramienta general trae y la imagen médica exige):
  - [x] Intervalos de confianza *bootstrap*, calibración completa (pendiente, intercepto, ECE por
        clase), punto de operación clínico (sensibilidad objetivo, Youden, VPP/VPN) y métricas
        por subgrupo: cálculo en `src/analysis/` y vistas *Curves*, *Clinical*, *Calibration* y
        *Subgroups* del Inspector (lee el `groups.npz` que escribe el monitor; en PANDA, el
        hospital).
  - [x] Alertas en el flujo de eventos (pérdida NaN/infinita, divergencia, sobreajuste, gradientes
        fuera de rango, cuello de I/O, GPU al límite, caída de throughput): evento `alert`
        (`src/training/alerts.py`); lado web hecho (banner en Live e Inspector, vista
        *Alerts*).
  - [x] Histogramas de gradientes (evento `histograms` con `kind`; la web los muestra).
  - [x] Arquitectura en vivo (29/11/2026): diagrama del modelo coloreado por activaciones,
        gradientes, actualización residual y entropía de la atención (ViT y Swin), con lectura
        automática; eventos `architecture`/`activations` (Inspector → *Architecture*). Ninguna
        herramienta del [estudio](research/herramientas_comparables.md) lo hace en vivo.
  - [x] Rango efectivo de las representaciones y alerta de colapso de la atención (24/12/2026).
  - [x] Prueba de cordura de Grad-CAM (aleatorizar pesos, Adebayo et al. 2018): la pasa, pero no basta
        ([`explicar.md`](explicar.md), `scripts/explanation_fidelity_study.py`).
  - [x] Informe exportable de un run (HTML) con la lista TRIPOD+AI: `paravit report`;
        falta CLAIM y los subgrupos (dependen de los metadatos del dataset del tutor).
  - [x] Agregación por semilla en la comparación de runs (media y banda): *Compare* agrupa los
        runs que solo difieren en la semilla (`src/runs/seed_agg.py`).
  - [ ] Métricas por *rank* en DDP (rezagados; cómputo frente a comunicación).
  - [x] Duplicados y fuga entre particiones: `paravit copies` y página del dataset (24/12,
        [copias.md](datasets/copias.md)). Falta BigEarthNet.
  - [ ] Perfil puntual con `torch.profiler` (traza Perfetto) y exportador opcional a TensorBoard.
- [ ] Esquema estándar de cada medida: huella de hardware y software, configuración, throughput
      estable, pico de VRAM, potencia y **espera del DataLoader** (nuevos eventos del flujo).
- [ ] Script de barrido con sondas cortas (N pasos en régimen estable) para muchas configuraciones.
- [x] Entorno portable para HPC (contenedor Apptainer) y plantillas Slurm multinodo (PR #261;
      la imagen está sin construir y falta probarlo en VERODE).

### Línea: activaciones por capa y modo deep (propuesta del autor, 30/11/2026)

Sacar partido a lo que ya mide el modo deep (`--trace deep`, `--inspect`, `LayerHooksDecorator` y el
monitor de arquitectura con `act_rms`, `grad_rms`, `rel_update`, `eff_rank` y entropía de la
atención por bloque, [inspeccion.md](inspeccion.md)) y convertirlo en análisis con conclusiones.
Primero se trabaja con los runs que ya tienen monitor (seis de PANDA del 29-30/11 y los del 30/11).

- [x] Inventario del modo deep: qué mide cada opción, qué se solapa, qué se guarda y cuánto cuesta
      (01/12, `inspeccion.md`: `--trace deep` triplica el tiempo, `--monitor` +9 %, `--layers
      hooks` +8 %; su fracción de neuronas muertas no informa en ViT).
- [x] Dinámica por capa a lo largo del entrenamiento: mapa capa × época de cada estadística en la
      web (página *Run*), con su lectura (01/12, web v2 fase 2: valores o cambio frente a la época 1,
      comprobación del LLRD y lecturas).
- [x] Comparar arquitecturas (ViT, Swin, ConvNeXt) con los runs de PANDA: qué bloques cambian y
      cuándo, y si el LLRD hace lo que se espera (01/12, [estudio_capas.md](estudio_capas.md): el
      paso sigue al LLRD al 92-96 % en ViT; el ajuste fino cambia poco y sobre todo arriba).
      Falta comparar resoluciones.
- [x] Alerta de colapso (24/12/2026): atención que se vuelve uniforme y rango efectivo < 2, con
      umbrales sacados de runs reales ([inspeccion.md](inspeccion.md)). La entropía cercana a cero no
      sirve de señal: en los colapsos provocados aparece suelta.
- [ ] Activaciones muertas o saturadas por capa (fracción de valores casi nulos tras GELU/ReLU).
      La medida por neurona ya se captura en la radiografía (`units_off`: unidades que no pasan
      de 0 en ningún token, tras cada activación) y avisa por encima del 95 % (`units_off`,
      24/12/2026). Falta la saturación.
- [x] **Radiografía de un run** (08/12/2026, PR #380, #384, #385, #387;
      [diseno_radiografia.md](diseno_radiografia.md)): con `--xray`, cuatro imágenes bloque a
      bloque (energía y cambio de cada token, atención por cabeza y *rollout*) y un paso real
      módulo a módulo (distribución de la salida, gradiente, tiempo por bloque y hoja con eventos
      CUDA y el coste de la propia medida aparte). Modo *X-ray* de "Dentro del modelo" en la web v2.
      Cuesta +0,2-0,5 % sobre `--monitor` ([inspeccion.md](inspeccion.md)). Es el sucesor
      muestreado del modo deep; que `--trace deep` la use es el siguiente paso (diseño, §6).
- [x] Ver si algo de lo anterior anticipa un problema (sobreajuste, meseta) antes que las curvas de
      validación; si no, decirlo (01/12: no en los 8 runs de PANDA; el gradiente por bloque sigue a
      la pérdida de entrenamiento. Hallazgo lateral: la alerta de sobreajuste salta mientras el QWK
      sigue mejorando).

### Fase 5 — Predictor v2 (caja gris)
- [x] FLOPs y parámetros automáticos para cualquier modelo de timm (`torch.utils.flop_counter`):
      `src/model_profile.py`; la memoria de activaciones de estos modelos se estima por regla
      (sin calibrar). Detalle en [performance_model.md §7](performance_model.md).
- [ ] Modelo de I/O separado: almacenamiento (bytes/s), decodificación en CPU × workers y caché.
- [ ] Comunicación: ring all-reduce, latencia, solapamiento y multinodo.
- [ ] Calibración por microbenchmarks en la máquina destino.
- [x] Intervalos de incertidumbre del tiempo en AMP y fp32 (24/12/2026; `performance_model.md`, §11). Faltan la
      energía y las estrategias que reparten la red.
- [ ] Validación con calibración y validación separadas (dejando fuera GPU, modelo o dataset) y baselines (lineal, Amdahl, roofline).
  - [x] Estudio de arquitecturas: FLOPs frente a FLOPs + memoria de activaciones, validado en otra
    GPU (T4) y con modelos fuera de la calibración (23/11/2026; `performance_model.md`, sección 8).
  - [x] Integrar el término de memoria en `performance_model.py`: ancho de banda en `GPU_TABLE`,
    coeficientes por GPU y coste fijo por paso medido con barrido de lotes (PR #263, solo AMP).
  - [x] Memoria con los bytes guardados medidos (29/11/2026): pico = estáticos + K·saved·lote,
    calibrada con 150 medidas a 224-512 px y validada con la sonda de 1536 px de la V100
    (`performance_model.md` §3.1). Pendiente: gradient checkpointing (sin datos para validarlo).
  - [ ] Pasar las capacidades de `GPU_TABLE` (32/16/8 GB nominales) a las medidas (V100 34,08 GB,
    T4 15,64, 3060 Ti 8,2): la frontera «cabe / no cabe» depende de ello (otro PR).
  - [x] El modelo de tres términos en fp32 (24/12/2026; `performance_model.md`, §8).
  - [ ] Tercera GPU para validar sin ajustarla (V100 de VERODE) y el factor común de la T4 (reloj
    sostenido).
  - [x] ¿Contención de CPU en Kaggle? Descartada (24/11/2026): con `num_workers=2` la época es más
    lenta; con 2 × T4 manda la decodificación en CPU (4 vCPU al 100 %). Falta el término de CPU
    en el modelo de I/O (casilla de arriba).
  - [x] Baselines con modelo fuera y GPU fuera (29/11/2026): solo FLOPs, roofline (pico y con η),
    lineal en parámetros y regresión libre frente a los tres términos; ningún baseline los supera
    (con el modelo fuera la regresión libre empata: es la misma regresión) y dejando una GPU fuera
    dan 27 % frente a 37-191 %. Faltan Amdahl (escalado
    multi-GPU) y dejar un dataset fuera (`performance_model.md`, "Comparación con modelos de
    referencia").

### Fase 6 — Campaña en máquinas nuevas y publicación
- [ ] Barridos con ≥3 repeticiones por configuración.
- [ ] Revisión del trabajo relacionado (Paleo, Daydream, Habitat…).
- [ ] Dataset de medidas y herramienta publicados con DOI.

### Ideas aparcadas
FSDP/ZeRO · pipeline 1F1B (GPipe ya está, PR #276) · GPUs heterogéneas en
el predictor · formato de lectura rápida (LMDB/WebDataset) · focal loss a escala en VERODE.
