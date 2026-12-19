# Modelos elásticos y anidados (MatFormer, Flextron, AmoebaLLM, FlexRank) y su encaje en ParaViT-Lab

> Revisión pedida en la reunión con el tutor del 01/12/2026 («de cara a los modelos»). Fecha de la
> consulta: 01/12/2026. Las fichas de arXiv, de los congresos y de los repositorios se han abierto
> una a una; en MatFormer y Flextron se ha leído además el texto del PDF. Las cifras son **las que
> dan los autores**; lo que es interpretación nuestra va bajo «Interpretación» y lo que no se pudo
> comprobar, como *no verificado* (resumen en el apartado 6). Complementa a
> [`entrenamiento_elastico.md`](entrenamiento_elastico.md), que trata la elasticidad de *recursos*.

## 1. Qué es un modelo elástico y en qué se diferencia del entrenamiento elástico

**Modelo elástico (o anidado).** Una sola red, entrenada una vez, de la que se **extraen submodelos
más pequeños sin volver a entrenar**. Los submodelos comparten pesos con el grande: el pequeño es un
prefijo (los primeros *k* canales, cabezas, capas o componentes de rango) del grande, como las
muñecas matrioska. Se elige uno según la restricción de despliegue (latencia, memoria, GPU libre).

**Entrenamiento elástico** (documento anterior): cambia el **número de recursos** (GPU, nodos)
mientras el trabajo corre. La red es siempre la misma.

| | Entrenamiento elástico | Modelo elástico |
|---|---|---|
| Qué cambia | número de GPU durante el entrenamiento | tamaño de la red en el despliegue |
| Cuándo se decide | mientras entrena (fallo, planificador) | al extraer el submodelo, tras entrenar |
| Qué se reentrena | nada: se reanuda de un checkpoint | nada: el submodelo ya viene entrenado |
| Coste que se predice | tiempo/memoria/energía de **un** run con *n* GPU | coste de **cada** submodelo y del entrenamiento conjunto |

**Interpretación.** Los dos ejes son ortogonales y se combinan en la pregunta «dada la GPU que
tengo ahora, ¿qué submodelo puedo entrenar o servir?». El predictor ya contesta la mitad (qué
cabe y cuánto tarda un modelo en una GPU, `fits_in_memory`, `max_batch`); con submodelos
contesta además *cuál* de la familia elegir, que es una decisión que hoy no existe en el proyecto.

## 2. Fichas

### 2.1 MatFormer

- **Referencia.** Devvrit, S. Kudugunta, A. Kusupati, T. Dettmers, K. Chen, I. Dhillon, Y. Tsvetkov,
  H. Hajishirzi, S. Kakade, A. Farhadi, P. Jain. *MatFormer: Nested Transformer for Elastic
  Inference.* arXiv:2310.07707 (oct. 2023; v2, dic. 2024); la ficha de arXiv indica NeurIPS 2024.
  <https://arxiv.org/abs/2310.07707>
- **Qué hace elástico.** El **ancho del FFN** (neuronas ocultas). Cada bloque FFN contiene *g* = 4
  bloques anidados con razones {0,5, 1, 2, 4} (tamaños dff/8, dff/4, dff/2, dff).
- **Cómo se entrena.** Fuente dice: «para cada paso se muestrea al azar una granularidad *i* y se
  entrena para ella con el optimizador habitual», con pérdida `L(M_i(x), y)`; la distribución es
  uniforme en casi todos los experimentos y ajustar las probabilidades puede reforzar unos
  submodelos a costa de otros. El texto contrapone esto a DynaBERT, que optimiza todas las
  granularidades a la vez (media de pérdidas). No usa destilación.
- **Cómo se elige el submodelo.** **Mix'n'Match**: además de las *g* granularidades entrenadas, se
  combinan granularidades distintas por capa sin reentrenar. Heurística recomendada (fuente):
  aumentar la granularidad capa a capa con la pendiente mínima, p. ej. `[M, M, M, M, L, L, L]`.
  En MatViT, los autores localizan los modelos de la curva precisión-cómputo «con una inferencia
  rápida sobre validación» y reconocen que falta una asignación óptima de presupuesto por capa.
- **Resultados (autores).** MatLM de 850 M: submodelos de 582 M a 850 M con mejor pérdida de
  validación que modelos independientes; el tiempo de entrenamiento equivale al de entrenar por
  separado las 4 granularidades. En MatViT: B/16 iguala a los modelos independientes; en L/16, hasta
  +0,35 % de precisión a igual coste de inferencia en ImageNet-1K; con Mix'n'Match, un submodelo de
  50 M supera en 0,8 % al mayor modelo base de ≤ 50 M; en recuperación de imágenes, MatViT-L/16
  reduce un 40 % el cómputo con menos de 0,5 % de pérdida. Las precisiones absolutas están en
  figuras que no se pudieron leer: *no verificado*.
- **Visión.** Sí: **MatViT-B/16** (ImageNet-1K con AugReg) y **MatViT-L/16** (preentrenado en
  ImageNet-21K y ajustado en 1K), con la receta de la librería Scenic (JAX).
- **Código y licencia.** El artículo promete abrir el código de MatLM. Repositorio
  [`devvrit/matformer`](https://github.com/devvrit/matformer): reproducción de **MatLM**, licencia
  **Apache-2.0**; la página no menciona MatViT, así que **no hay código de MatViT verificado**.
  El enlace «MatFormer-OLMo» que se probó dio 404 (no existe con ese nombre).

### 2.2 Flextron

- **Referencia.** R. Cai, S. Muralidharan, G. Heinrich, H. Yin, Z. Wang, J. Kautz, P. Molchanov.
  *Flextron: Many-in-One Flexible Large Language Model.* ICML 2024 (PMLR 235, pp. 5298-5311);
  arXiv:2406.10260. <https://proceedings.mlr.press/v235/cai24e.html> ·
  <https://arxiv.org/abs/2406.10260>
- **Qué hace elástico.** Neuronas ocultas del **MLP** y **cabezas de atención**, ordenadas por
  importancia. No hace elástico el *embedding*.
- **Cómo se entrena.** Convierte un LLM ya entrenado (GPT-3, Llama-2) en elástico con un
  entrenamiento posterior. En cada paso se muestrean 3 submodelos aleatorios más el completo y se
  acumulan sus gradientes en una actualización. Pérdida: entropía cruzada de los submodelos más un
  término de latencia con multiplicador de Lagrange, que solo penaliza si se supera el objetivo.
  Los routers se entrenan con ayuda de un **modelo sustituto** (MLP de dos capas que predice la
  pérdida de lenguaje a partir de las salidas del router y luego se descarta).
- **Cómo se elige el submodelo.** Con **routers aprendidos** condicionados por la latencia objetivo
  (*Flextron-Static*) y, en la variante *Adaptive*, también por el estado oculto de cada token
  (enrutado por entrada). La latencia se midió con TensorRT-LLM en una A100 de 80 GB.
- **Resultados (autores).** Con 89,9 mil millones de tokens para la adaptación elástica (más
  1.049 M para los routers y 2.620 M de ajuste conjunto en Llama-2) dicen usar el 7,63 % de los
  tokens del preentrenamiento original y superar a modelos entrenados de extremo a extremo y a
  otras redes elásticas (incluido MatFormer, en pérdida de validación frente a latencia).
  Flextron-Llama2-7B a 0,5×: 61,8 % de media frente a 69,2 % del completo (3,4 B frente a 6,5 B de
  parámetros no embebidos).
- **Visión.** El artículo es de lenguaje; no se encontró aplicación a visión: *no verificado*.
- **Código.** No hay enlace en la ficha de arXiv, en PMLR ni en la página del proyecto
  (<https://cairuisi.github.io/Flextron>) según la búsqueda: **no se encontró código publicado**
  (*no verificado*, puede existir sin enlazar). Licencia: no aplicable.

### 2.3 AmoebaLLM

- **Referencia.** Y. Fu, Z. Yu, J. Li, J. Qian, Y. Zhang, X. Yuan, D. Shi, R. Yakunin, Y. Lin.
  *AmoebaLLM: Constructing Any-Shape Large Language Models for Efficient and Instant Deployment.*
  NeurIPS 2024; arXiv:2411.10606. <https://arxiv.org/abs/2411.10606> ·
  <https://neurips.cc/virtual/2024/poster/95934>. Autores y orden comprobados en la ficha de arXiv
  («Accepted at NeurIPS 2024»).
- **Qué hace elástico.** **Profundidad** (de 20 a 32 bloques) y **anchura** (proporciones
  {1, 7/8, 3/4, 5/8, 1/2}) sobre LLaMA-2 7B y Vicuna 7B v1.5.
- **Cómo se entrena.** Ajuste fino de **una sola vez** (50 K muestras de Alpaca, 10 K iteraciones,
  unas 40 h en una A5000). Tres piezas: (1) selección de subredes que conserva el conocimiento
  (programación dinámica para la profundidad; para la anchura, la métrica de importancia de FLAP);
  (2) **SMoL**, una mezcla de 5 LoRA de los que se activan 2 según la *forma* de la subred, para
  reducir conflictos de gradiente; (3) **destilación *in-place*** con equilibrado de la magnitud
  de la pérdida: la subred mayor usa las etiquetas y las demás destilan de ella. En cada iteración
  se muestrean 4 subredes (mayor, menor y 2 aleatorias).
- **Cómo se elige el submodelo.** Búsqueda en rejilla gruesa y luego fina con 40 muestras de MMLU
  como calibración; con la forma elegida, los LoRA se funden en los pesos y no queda sobrecoste.
- **Resultados (autores).** Con 80 % de retención en LLaMA-2 7B: 40,70 de MMLU y 62,29 de media
  frente a 40,21 y 60,98 de FLAP; con 50 %: 30,60 frente a 27,67 de FLAP. Limitación reconocida:
  al ser ajuste eficiente en parámetros, la relación precisión-eficiencia tiene techo.
- **Visión.** No: solo lenguaje.
- **Código y licencia.** [`GATECH-EIC/AmoebaLLM`](https://github.com/GATECH-EIC/AmoebaLLM),
  licencia **MIT**.

### 2.4 FlexRank

- **Referencia.** R. Zaccone, S. Laskaridis, M. Ciccone, S. Horváth. *FlexRank: Nested Low-Rank
  Knowledge Decomposition for Adaptive Model Deployment.* ICML 2026 (spotlight); arXiv:2602.02680
  (v1 feb. 2026, v3 jun. 2026). <https://arxiv.org/abs/2602.02680>
- **Qué hace elástico.** El **rango**: cada capa lineal del modelo preentrenado se factoriza por
  SVD (con calibración sobre activaciones, «DataSVD») y un submodelo usa los primeros rangos de
  cada capa. No toca capas ni cabezas.
- **Cómo se entrena.** Tres fases: (1) descomposición por capa; (2) búsqueda de las configuraciones
  de rango por presupuesto con **programación dinámica** (supone errores aditivos entre capas);
  (3) **consolidación por destilación** del modelo base original hacia submodelos muestreados
  según unos coeficientes. Parte de un modelo ya preentrenado.
- **Cómo se elige el submodelo.** Regla por presupuesto de parámetros: el perfil de rango activo
  sale de la ordenación global de importancia (no hay router).
- **Resultados (autores).** Modelos: GPT-2, Llama-3.2 (1B, 3B) y Llama-3.1-8B, y **ViT de DINOv3**
  (de ViT-L/16 a ViT-7B/16) en clasificación de ImageNet-1K. En ImageNet-1K, con hasta un 70 % de
  parámetros podados la precisión queda dentro de un 5 % del modelo completo. Declaran 5 B tokens
  de entrenamiento frente a los 839 B de LayerSkip; en otro punto del texto aparece 55 B, así que
  la cifra no es consistente en lo leído (*no verificado* cuál rige). Solo se leyeron los
  primeros ~100 000 caracteres del HTML (164 000): el apéndice de hardware no se vio.
- **Visión.** Sí, directamente: es el único de los cuatro cuya evaluación incluye ViT.
- **Código y licencia.** [`RickZack/FlexRank`](https://github.com/RickZack/FlexRank), licencia
  **MIT**; paquetes `flexrank` y `flextrain` (Hugging Face, Hydra, Accelerate), presets de ViT y el
  script `scripts/flexrank_cv.sh` con ImageNet-1K. La página no menciona timm: *no verificado*.

### 2.5 Equivalentes para ViT y trabajos relacionados

Todas las fichas se abrieron en arXiv (o en la página del congreso, donde se indica).

| Trabajo | Qué hace elástico | Entrena | Notas verificadas |
|---|---|---|---|
| **HydraViT** (J. Haberer, A. Hojjat, O. Landsiedel) NeurIPS 2024, arXiv:2409.17978 | Dimensión del *embedding* y **nº de cabezas** (3 a 12, hasta 10 subredes) de un ViT | Una subred muestreada por iteración, pérdida simple (tipo *dropout*) | Sobre **timm**, DeiT-tiny, ImageNet-1K, sin destilación; hasta +5 pp de precisión a igual GMACs y +7 pp a igual throughput frente a sus bases; **MIT**, [`ds-kiel/HydraViT`](https://github.com/ds-kiel/HydraViT) |
| **SortedNet** (M. Valipour et al.), arXiv:2309.00255 (2023, v3 2024) | Submodelos anidados «ordenados» de cualquier dimensión (LLaMA, BERT, ResNet, MobileNet) | Muestreo aleatorio de submodelos + acumulación de gradientes | Dicen entrenar 160 submodelos y conservar ≥ 96 % del rendimiento; sin venue en la ficha; sin código enlazado |
| **Matryoshka Representation Learning** (A. Kusupati et al.), arXiv:2205.13147 (2022; v4 2024) | La **dimensión del vector de salida** (prefijos del *embedding*) | Pérdida sumada sobre prefijos | Compatible con ViT y ResNet; hasta 14× menos tamaño de *embedding* a igual precisión en ImageNet-1K; código [`RAIVNLab/MRL`](https://github.com/RAIVNLab/MRL); venue no indicado en la ficha |
| **Slimmable Neural Networks** (J. Yu et al.), ICLR 2019, arXiv:1812.08928 | Ancho de CNN con anchos prefijados | Todos los anchos juntos | Antecedente; [`JiahuiYu/slimmable_networks`](https://github.com/JiahuiYu/slimmable_networks) |
| **Once-for-All** (H. Cai et al.), ICLR 2020, arXiv:1908.09791 | Profundidad, ancho, núcleo y resolución (CNN) | Progresivo, muestreo de subredes | Antecedente de la búsqueda sobre el *supernet*; [`mit-han-lab/once-for-all`](https://github.com/mit-han-lab/once-for-all) |
| **DynaBERT** (L. Hou et al.), NeurIPS 2020 (spotlight), arXiv:2004.04037 | Ancho y profundidad de BERT | Todas las configuraciones a la vez | Es el contrapunto que cita MatFormer |

**Interpretación.** Para un ViT de timm los candidatos reales son **MatViT** (ancho del FFN),
**HydraViT** (cabezas y *embedding*, ya sobre timm) y **FlexRank** (rango, parte de un modelo ya
preentrenado). Flextron y AmoebaLLM son de lenguaje y su aportación útil aquí es metodológica
(routers por latencia, destilación *in-place*, LoRA por forma).

## 3. Encaje en ParaViT-Lab

### 3.1 Qué hace falta para entrenar un ViT anidado con el `Trainer` actual

Lo que se ha leído del código: el bucle es `EpochController.fit()`; `Trainer.train_epoch` hace
`logits = self.model(train_images)` y `loss = self.criterion(logits, train_labels)` con una sola
pasada por paso; `BackboneSpec` (`src/models/backbones.py`) permite registrar un backbone cuya
`build(cfg)` devuelve un módulo `(B,C,H,W) → (B,D)` con `num_features`, con `source="timm"`.

**Propuesta (interpretación).** El esquema de MatFormer y HydraViT (**un submodelo muestreado por
paso**) encaja sin tocar el bucle, porque la «elasticidad» vive dentro del modelo:

1. **Backbone nuevo registrado** (p. ej. `matvit_base_patch16_224`): un módulo que crea el
   `vit_base_patch16_224` de timm (con pesos preentrenados) y sustituye el `forward` de cada
   `block.mlp`. En timm 1.0.31 (el del `.venv` del repo) `Mlp` es `fc1 → act → drop → norm → fc2`;
   el FFN anidado usa `F.linear` con los primeros *h* pesos de `fc1` y las primeras *h* columnas de
   `fc2`. El módulo expone `set_granularity(i)` y `num_features`, y registra `llrd_layout()` si se
   quiere LLRD (el contrato está documentado en `backbones.py`).
2. **Muestreo de la granularidad en `forward` cuando `self.training`**, con un generador sembrado
   por `(seed, paso)` para que **todos los *ranks* de DDP elijan lo mismo** en cada paso (si cada
   rank eligiera una distinta, el gradiente de los pesos no usados diferiría entre procesos y DDP
   fallaría o promediaría mal). En evaluación la granularidad es la fijada por configuración.
3. **Evaluar todas las granularidades al final de cada época** es comportamiento transversal: va
   como **decorador/aspecto** (o `TrainingListener`) que recorre las *g* granularidades sobre el
   conjunto de validación y registra una métrica por tamaño, no como `if` en `Trainer`. Sería el
   punto en el que el formato de logs (contrato con la web) necesitaría claves nuevas, sin
   cambiar las existentes.
4. **Otros puntos a tocar**: `TimmClassifier.VIT_PATTERNS` reconoce «vit_»/«deit_»/«swin_» por el
   prefijo del nombre (`is_vit`, usado por `ModelParallelViT`), así que un nombre registrado
   distinto quedaría fuera; `src/model_profile.py::_build` crea el modelo con `timm.create_model`,
   por lo que hay que enseñarle a perfilar un submodelo extraído (instanciar un `vit` timm con el
   `mlp_ratio` reducido y copiar los pesos prefijo). `tests/integration/test_behaviour_golden.py`
   no se ve afectado mientras el backbone nuevo no cambie el camino de los modelos existentes.

El esquema «varias pasadas por paso» de AmoebaLLM (mayor + menor + 2 aleatorios con destilación)
**sí exigiría** cambiar el paso de entrenamiento (varios *forward/backward* y una pérdida con
varios términos); por la regla de invariantes habría que hacerlo como un decorador del paso o una
pérdida compuesta. Se deja para una segunda fase.

Para **FlexRank** (rango) la mecánica es distinta: la factorización y la búsqueda son un paso
previo (script aparte, sin tocar el bucle) y la fase de destilación necesita modelo profesor y
alumno a la vez (más memoria): no se recomienda como primer paso en 8 GB.

### 3.2 Qué aporta el predictor

El predictor de `src/performance_model.py` es puro y admite `predict(..., model=ModelSpec)`, donde
el `ModelSpec` sale de `params_m`, `gflops_fwd` y `saved_gb_per_img` (medidos por
`src/model_profile.py`). Cada submodelo es **otro `ModelSpec`**, así que se puede predecir antes de
extraerlo y entrenarlo:

1. **Coste de servir/entrenar cada submodelo.** Tiempo (`train_throughput`, de tres términos con
   AMP), memoria (`estimate_vram_gb`) y energía (potencia media × tiempo; `estimate_power` es una
   constante por GPU, independiente del modelo) para cada granularidad y cada GPU, y con ello la
   **tabla «qué submodelo cabe y a qué ritmo en cada máquina»**. Es la unión con el entrenamiento
   elástico del apartado 1.
2. **Coste del entrenamiento conjunto** (interpretación, a validar):
   - *Tiempo por paso*: con muestreo uniforme de *g* granularidades, `E[t] = (1/g) · Σ t_i`; con
     probabilidades `p_i`, `Σ p_i · t_i`. Cada `t_i` sale del predictor.
   - *Memoria*: los pesos, gradientes y optimizador son los del **modelo completo**
     (`BYTES_PER_PARAM_GRAD_OPT · params`), y las activaciones del paso más caro son las de la
     granularidad mayor; es decir, `estimate_vram_gb(spec_completo, lote)`. Por tanto el pico de
     memoria no baja por entrenar submodelos.
   - *Comparación con entrenar *g* modelos por separado*: si el conjunto necesita `E_c` épocas y
     cada independiente `E_s`, el conjunto sale más barato cuando `E_c < g · E_s` (con `t` medio
     igual a la media aritmética). Datos de los autores: MatFormer dice que su entrenamiento cuesta
     lo mismo que entrenar las 4 granularidades por separado; HydraViT dice que una sola ejecución
     necesita «al menos 300 épocas menos» que entrenar los tres DeiT, pero usa 300 a 800 épocas
     para 10 subredes. La pregunta que el predictor puede responder es cuánto cuesta cada plan en
     tiempo y energía.
3. **Elección de submodelo por restricción**: dado un presupuesto (tiempo por época, memoria,
   energía) y una GPU, devolver la mayor granularidad que lo cumple. Es la versión «de coste» del
   router de Flextron: aquí el router es el predictor y la regla es analítica y auditable.

**Un cálculo de orden de magnitud (interpretación, no medido).** Con `d` = 768, cada bloque de
ViT-B tiene unos `4d²` ≈ 2,36 M parámetros de atención y `2·d·h` de FFN (h = 3072 → 4,72 M).
Con las razones de MatFormer {0,5, 1, 2, 4}·`d` (h = 384, 768, 1536, 3072), contando 12 bloques y
~0,8 M del resto (86 M del modelo completo menos 12 bloques), salen del orden de 36, 43, 57 y 86 M
de parámetros. Es coherente con el «submodelo de 50 M» que citan los autores, pero hay que medirlo
con `model_profile` (sesgos, normalizaciones y cabeza no están contados).

### 3.3 Qué medidas reales validarían el predictor

Por la regla del proyecto (separar calibración de validación) y porque el estudio de arquitecturas del predictor
(`docs/performance_model.md` §8) ya muestra que «solo FLOPs» falla fuera del ViT-B (−42 % en
ViT-B/16 a 512 px frente a −17 % con dos términos), **no se debe dar por buena** una predicción de
submodelo sin medirla:

| Medida | Qué valida | Dónde |
|---|---|---|
| Throughput de entrenamiento y de inferencia de cada granularidad con lotes sintéticos (`paravit benchmark`) | `t_i` del predictor; ¿el FFN reducido sigue la forma `a·F + b·A`? | 3060 Ti (calibración), T4 y V100 (validación fuera de muestra) |
| Pico de VRAM (`max_memory_allocated`) del entrenamiento conjunto y de cada submodelo extraído | Que el conjunto cuesta la memoria del modelo completo y el submodelo extraído la suya | 3060 Ti y T4 |
| Tiempo y energía de una época de entrenamiento conjunto frente a la media `Σ p_i t_i` | Que el coste conjunto es la media ponderada | Una GPU de cada tipo |
| Potencia media por granularidad (`potencia media` de los logs) | Si la potencia de un submodelo pequeño es menor que la del grande (el predictor supone constante) | 3060 Ti, T4, V100 |
| Calidad (AUC/QWK/F1) de cada granularidad frente a un modelo independiente del mismo tamaño | Que el conjunto no pierde precisión | Datasets del apartado 4 |

## 4. Pasos propuestos, por valor y esfuerzo

Hardware: RTX 3060 Ti de 8 GB (local), 2 × T4 de 16 GB (Kaggle) y V100 de 32 GB (VERODE).

| # | Paso | Valor | Esfuerzo | Hardware |
|---|---|---|---|---|
| 1 | **Tabla de coste de submodelos sin entrenar**: extraer submodelos del FFN (y de las cabezas) de un `vit_base`/`vit_small` timm preentrenado, perfilarlos (`params`, `gflops`, `saved_gb`), medir su throughput y su VRAM y comparar con el predictor. No necesita entrenar nada y valida ya la parte de predicción | Alto | Bajo (un script y tests; sin tocar el bucle) | 3060 Ti + T4 + V100 |
| 2 | **Backbone `matvit_*` registrado** (apartado 3.1) y entrenamiento conjunto de `vit_tiny`/`vit_small` en **PathMNIST** (28 px reescalado a 224, 90 k imágenes, baja carga) y DermaMNIST (uso no comercial: `CC BY-NC 4.0`) | Alto | Medio | 3060 Ti |
| 3 | **Decorador de evaluación por granularidad** y claves nuevas de log (con tests y sin romper el contrato de la web) | Medio | Medio | CPU para tests |
| 4 | **Predicción del coste conjunto** (`Σ p_i t_i`, VRAM del completo, energía) y su validación fuera de muestra | Alto (es la contribución) | Medio | 3060 Ti → T4 y V100 |
| 5 | **Escalar a `vit_base` sobre PANDA** (512 px, AMP; más duro, ya caro sin elasticidad) o BigEarthNet. Para PANDA a 1024 px solo cabe en Kaggle | Medio | Alto | T4 (Kaggle) |
| 6 | **FlexRank** sobre un ViT ya entrenado del proyecto (rango) como segunda familia de submodelos, comparada con MatViT a igual coste predicho | Medio | Alto (destilación con profesor y alumno) | V100 |

### Experimento mínimo publicable

**Pregunta.** ¿Puede el predictor analítico anticipar, con error acotado y fuera de muestra, el
tiempo, la memoria y la energía de cada submodelo de un ViT anidado y del entrenamiento conjunto, y
con ello elegir el submodelo adecuado para cada GPU?

**Diseño.**
1. Entrenar un MatViT sobre `vit_small_patch16_224` (4 granularidades de FFN, muestreo uniforme)
   en PathMNIST, con una semilla por GPU como mínimo y un modelo independiente por granularidad
   como referencia (mismo presupuesto de épocas para ambos y para el conjunto, ×*g* si procede).
2. Medir, **solo en la 3060 Ti**, throughput, VRAM y potencia de cada granularidad y de la época
   conjunta: eso calibra (in-sample).
3. Predecir lo mismo para **T4 y V100** con las constantes ya calibradas del predictor
   (`THROUGHPUT_FITS`) y comparar con lo medido allí: eso valida (out-of-sample).
4. Publicar el error por granularidad y GPU, la comparación conjunto frente a *g* independientes
   en tiempo, energía y calidad, y la regla «mayor granularidad que cabe y cumple el presupuesto».

**Lo que sería novedoso (interpretación).** Los trabajos del apartado 2 miden latencia o FLOPs en
una máquina concreta y eligen con rejilla, router o regla; no se ha encontrado en lo consultado un
estudio que **prediga** tiempo, memoria y energía de la familia de submodelos entre GPU distintas
antes de entrenar. Esto no está comprobado como ausencia en la literatura: *no verificado*; hay
que buscarlo con más profundidad antes de afirmarlo en un artículo.

### Resultado del experimento mínimo (19/12/2026)

Hecho con tres semillas (42, 43, 44) en la RTX 3060 Ti y en la V100: PathMNIST a 224 px, AMP, lote
128, 5 épocas, pesos preentrenados de `vit_small_patch16_224`, el conjunto y una red independiente
por ancho con las mismas épocas. El coste (tiempo, memoria, energía y su predicción) está en
[`performance_model.md` §10](../performance_model.md#con-datos-primer-entrenamiento-conjunto-real-19122026);
aquí, la calidad. Accuracy y AUC macro en test (%), media de las tres semillas en la 3060 Ti, y la
diferencia conjunto − independiente con su rango entre semillas en cada GPU:

| Ancho | Independiente: acc / AUC | Conjunto: acc / AUC | Diferencia de acc, 3060 Ti | Diferencia de acc, V100 | Diferencia de AUC (las dos GPU) |
|---|---|---|---|---|---|
| dff/8 | 86,83 / 98,70 | 84,82 / 98,08 | −2,01 [−3,60; −1,17] | −1,68 [−2,56; −1,23] | −0,62 y −0,58 (todas las semillas < 0) |
| dff/4 | 87,71 / 98,57 | 88,25 / 98,76 | +0,54 [−0,29; +1,20] | +0,65 [+0,19; +1,13] | +0,19 y +0,20 (todas > 0) |
| dff/2 | 91,35 / 99,29 | 91,41 / 99,26 | +0,07 [−0,31; +0,39] | −0,11 [−0,52; +0,52] | −0,03 y −0,02 |
| dff | 94,56 / 99,59 | 94,69 / 99,65 | +0,14 [−0,34; +0,60] | −0,04 [−0,26; +0,13] | +0,06 y +0,06 |

- **Un solo entrenamiento da los cuatro modelos** con la calidad de los independientes en dff/4,
  dff/2 y dff, por la cuarta parte del tiempo y de la energía de entrenar los cuatro (§10).
- **El ancho más pequeño pierde algo**: 1,7-2,0 puntos de accuracy y 0,6 de AUC, con las tres
  semillas del mismo signo en las dos GPU. En el conjunto cada ancho recibe una cuarta parte de los
  pasos, y dff/8 es el que más se aleja de los pesos preentrenados del ancho completo
  (*interpretación*: no se ha probado a darle más pasos ni la regla *sandwich* de las redes
  *slimmable*).
- **La misma semilla en las dos GPU da casi lo mismo** (por ejemplo, `.ffn12` con la semilla 43:
  87,4 y 87,3 %): son tres réplicas, no seis. Y el orden de anchos del conjunto es el mismo en las
  tres (la semilla del sorteo es la del modelo, 0), así que la variación entre semillas no incluye
  el orden. Con tres semillas solo se puede decir que las
  diferencias de dff/2 y dff están dentro de la variación entre semillas, no que sean cero.
- **Límites.** Un dataset fácil (la AUC pasa del 98 % en todos los anchos), un tamaño (ViT-S), 5
  épocas y muestreo uniforme. MatFormer y HydraViT entrenan mucho más; esto no compara con ellos.
- **Predicción para otra GPU.** El paso 3 del diseño se hizo con la V100: el conjunto a partir de las
  redes independientes medidas allí se predice a menos del 1 %, y desde cero, a +5,0 %. La T4 queda
  sin medir.

## 5. Riesgos y límites

- **Pesos preentrenados.** Un ViT de timm no se entrenó con FFN anidados: recortar el FFN sin
  ajustar degrada. MatFormer, HydraViT y FlexRank entrenan o destilan después del recorte
  (HydraViT arranca de un DeiT-tiny preentrenado); hay que ajustar con el conjunto, no solo extraer.
- **Convergencia.** El entrenamiento conjunto no es gratis en épocas (HydraViT: 300 a 800).
- **Memoria en 8 GB.** El pico es el del modelo completo; `vit_base` con AMP queda justo, de ahí
  empezar por `vit_tiny`/`vit_small`.
- **Datasets.** MedMNIST a 28 px reescalado a 224 no es representativo de PANDA o BigEarthNet para
  la calidad, aunque sí sirve para el coste (el coste del ViT no depende del contenido).
- **Energía.** `estimate_power` es constante por GPU; con submodelos pequeños puede sobrestimar.
- **Licencias.** Código MIT (AmoebaLLM, FlexRank, HydraViT) y Apache-2.0 (MatFormer-LM) permiten
  usarlo y adaptarlo; los pesos preentrenados de timm se rigen por su propia licencia.

## 6. Qué no se pudo comprobar

- Código de **MatViT** (no hay repositorio verificado) y de **Flextron** (ninguno enlazado).
- Precisiones absolutas de MatViT en ImageNet (están en figuras).
- Venue de SortedNet, MRL y FlexRank más allá de lo
  indicado en las fichas; la cifra de tokens de entrenamiento de FlexRank (5 B o 55 B).
- Aplicación de Flextron o AmoebaLLM a visión: no se encontró; no equivale a que no exista.
- Hardware y apéndices de FlexRank; uso de timm en su repositorio.
- Que no exista un trabajo previo que prediga el coste de familias de submodelos.

## 7. Referencias

1. Devvrit, S. Kudugunta, A. Kusupati, T. Dettmers, K. Chen, I. Dhillon, Y. Tsvetkov, H. Hajishirzi,
   S. Kakade, A. Farhadi, P. Jain. *MatFormer: Nested Transformer for Elastic Inference.* NeurIPS
   2024 (según la ficha); arXiv:2310.07707. <https://arxiv.org/abs/2310.07707> · código MatLM:
   <https://github.com/devvrit/matformer> (Apache-2.0).
2. R. Cai, S. Muralidharan, G. Heinrich, H. Yin, Z. Wang, J. Kautz, P. Molchanov. *Flextron:
   Many-in-One Flexible Large Language Model.* ICML 2024, PMLR 235:5298-5311; arXiv:2406.10260.
   <https://proceedings.mlr.press/v235/cai24e.html>
3. Y. Fu, Z. Yu, J. Li, J. Qian, Y. Zhang, X. Yuan, D. Shi, R. Yakunin, Y. Lin. *AmoebaLLM: Constructing Any-Shape Large Language Models for Efficient and Instant
   Deployment.* NeurIPS 2024; arXiv:2411.10606. <https://arxiv.org/abs/2411.10606> · código:
   <https://github.com/GATECH-EIC/AmoebaLLM> (MIT).
4. R. Zaccone, S. Laskaridis, M. Ciccone, S. Horváth. *FlexRank: Nested Low-Rank Knowledge
   Decomposition for Adaptive Model Deployment.* ICML 2026; arXiv:2602.02680.
   <https://arxiv.org/abs/2602.02680> · código: <https://github.com/RickZack/FlexRank> (MIT).
5. J. Haberer, A. Hojjat, O. Landsiedel. *HydraViT: Stacking Heads for a Scalable ViT.* NeurIPS
   2024; arXiv:2409.17978. <https://arxiv.org/abs/2409.17978> · código:
   <https://github.com/ds-kiel/HydraViT> (MIT).
6. M. Valipour, M. Rezagholizadeh, H. Rajabzadeh, P. Kavehzadeh, M. Tahaei, B. Chen, A. Ghodsi.
   *SortedNet: A Scalable and Generalized Framework for Training Modular Deep Neural Networks.*
   arXiv:2309.00255 (2023). <https://arxiv.org/abs/2309.00255>
7. A. Kusupati, G. Bhatt, A. Rege, M. Wallingford, A. Sinha, V. Ramanujan, W. Howard-Snyder,
   K. Chen, S. Kakade, P. Jain, A. Farhadi. *Matryoshka Representation Learning.* arXiv:2205.13147
   (2022; v4 2024). <https://arxiv.org/abs/2205.13147> · <https://github.com/RAIVNLab/MRL>
8. J. Yu, L. Yang, N. Xu, J. Yang, T. Huang. *Slimmable Neural Networks.* ICLR 2019;
   arXiv:1812.08928. <https://arxiv.org/abs/1812.08928>
9. H. Cai, C. Gan, T. Wang, Z. Zhang, S. Han. *Once-for-All: Train One Network and Specialize it
   for Efficient Deployment.* ICLR 2020; arXiv:1908.09791. <https://arxiv.org/abs/1908.09791>
10. L. Hou, Z. Huang, L. Shang, X. Jiang, X. Chen, Q. Liu. *DynaBERT: Dynamic BERT with Adaptive
    Width and Depth.* NeurIPS 2020; arXiv:2004.04037. <https://arxiv.org/abs/2004.04037>
