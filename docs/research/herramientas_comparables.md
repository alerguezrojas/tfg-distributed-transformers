# Herramientas comparables: diagrama del modelo en vivo y estimación de coste distribuido

> Revisión de dos encargos del autor para la fase de publicación del [roadmap](../roadmap.md):
> (1) un diagrama interactivo del modelo en la web de Streamlit que muestre, mientras entrena, qué
> hace cada parte (bloques de atención, MLP, etc.); (2) herramientas de entrenamiento distribuido y
> de estimación de coste que el proyecto podría imitar. Fecha de la revisión: 29/11/2026. Cada
> referencia se ha comprobado contra la página oficial, el repositorio, PyPI, Crossref o arXiv; las
> versiones y fechas de paquetes son las de PyPI o de la API de GitHub de ese día. Las cifras de
> precisión son **las que dan los propios autores**, con su configuración. Lo que dicen los
> **autores o la documentación** se distingue de la **interpretación** de esta revisión, marcada
> *(interpretación)*. Lo que no se ha podido comprobar figura como *no verificado*.

## 0. Qué ya está cubierto y qué hay ya en el proyecto

No se repite aquí lo siguiente; se enlaza:

- **Seguimiento de experimentos y estadísticas de gradientes por capa**: `wandb.watch`
  (histogramas de gradientes y parámetros, `log_freq=1000`), TensorBoard (`add_histogram`,
  `add_graph`), Aim *Distributions* y `grad_norm` de Lightning están en
  [`inventario_herramientas_observabilidad.md`](inventario_herramientas_observabilidad.md) (§1.1, §1.2,
  §1.5, §1.9 y fila 10 de la lista priorizada). Captum y Grad-CAM, en esa misma nota y en
  [`observabilidad_entrenamiento.md`](observabilidad_entrenamiento.md) §3.
- **La trampa de `fused_attn` en timm** ya tiene nota en `observabilidad_entrenamiento.md` §3.4; aquí
  solo se matiza (§1.5) y se aplica al diseño.
- **Predictores de rendimiento**: Paleo, Habitat, Daydream, dPRO, Pollux, ASTRA-sim, Calculon, vTrain,
  NeuSight, DNNMem, VeritasEst, Carbontracker, Zeus (el artículo) y del Rey et al. están en
  [`estado_del_arte_prediccion.md`](estado_del_arte_prediccion.md). Aquí solo se añade lo nuevo y se
  completa Calculon (§2.2).
- **Lo que ya existe en el código** (según `docs/inspeccion.md` y `src/training/monitor.py`): eventos
  `layers` (norma de gradiente, norma de pesos y ratio actualización/peso **por grupo de capas**) e
  `histograms` (pesos y gradientes), alertas `grad_explosion` y `update_ratio_out_of_range`, Grad-CAM
  y `LayerHooksDecorator` (activaciones medias de capas `Linear`). Falta lo que ve este informe:
  estadísticas **de activaciones y de atención**, el **grafo** del modelo y su **vista en la web**.

---

## 1. Bloque 1: ver la arquitectura trabajando durante el entrenamiento

### 1.1 Herramientas

*En vivo* = muestra datos mientras el entrenamiento corre; *post-hoc* = se mira después o sobre un
modelo guardado. La columna de coste dice lo que consta en la fuente; si no consta, se indica.

| Herramienta | Qué muestra | Vivo / post-hoc | Cómo obtiene los datos | Sobrecarga | Licencia · versión (fecha) |
|---|---|---|---|---|---|
| **Netron** | Grafo del modelo con atributos y pesos | Post-hoc (visor de ficheros) | Lee el fichero del modelo: ONNX, PyTorch, `torch.export`, Safetensors y otros (README) | Ninguna sobre el entrenamiento *(interpretación: no se ejecuta con él)* | MIT · 9.3.8 (27/11/2026) |
| **TensorBoard Graph / Histograms** | Grafo (`add_graph`) y distribución de un tensor por paso (`add_histogram`) | Histogramas, vivos; grafo, una vez | `add_graph` traza el modelo con `torch.jit.trace` y una entrada de ejemplo; `add_histogram` recibe el tensor | Grafo: un trazado. Histogramas: no documentada; depende de qué y cuándo se registre | Apache 2.0 · 2.21.0 (29/06/2026, según `observabilidad_entrenamiento.md`) |
| **torchview** | Módulos, funciones y formas de tensores como grafo | Post-hoc | Ejecuta un `forward` con entrada de ejemplo (`device='meta'` opcional, sin memoria); se apoya en `__torch_function__` | Un `forward` | MIT · último commit 26/02/2026 |
| **torchviz** | Grafo de autograd (`make_dot`); con `show_saved` lo que se guarda para el backward | Post-hoc | Recorre el grafo de autograd desde el tensor de salida | Un `forward` con gradientes | MIT en GitHub, BSD en los metadatos de PyPI (0.0.3, 02/12/2024): comprobar antes de depender |
| **Zetane Viewer** | Arquitectura más mapas de características, pesos y tensores por capa | Casi vivo: botón de refresco y API Python | ONNX o `.ztn` (generado con scripts de Keras/PyTorch del repo) | No documentada | **Sin licencia declarada** en GitHub; último commit 08/08/2022 (sin mantenimiento aparente) |
| **TensorSpace.js** | Modelo 3D navegable en el navegador | Post-hoc | Modelo TensorFlow/Keras/TF.js convertido con `tensorspacejs`; el README no menciona PyTorch | Ninguna sobre el entrenamiento | Apache 2.0 · último commit 05/12/2022 |
| **Transformer Explainer** (Polo Club, Georgia Tech) | Un GPT-2 que corre en el navegador sobre el texto del usuario: atención, MLP, temperatura | Vivo, pero de **inferencia**, no de entrenamiento | Modelo ejecutado en el cliente; los datos salen del propio modelo | Ninguna sobre un entrenamiento (es didáctica) | MIT · artículo CHI 2026 (arXiv 2408.04619 v2, 10/08/2026) |
| **LLM Visualization** (Brendan Bycroft, `bbycroft.net/llm`) | Recorrido 3D de un modelo tipo GPT (la página cita nano-GPT, GPT-2 y GPT-3) | Post-hoc, didáctica | *No verificado*: la página no lo explica | Ninguna | Repositorio `bbycroft/llm-viz`: MIT, último commit 10/08/2026 |
| **BertViz** | Vistas *head*, *model* y *neuron* de la atención | Post-hoc (cuaderno) | Modelos de Hugging Face con `output_attentions=True`; *neuron view* solo con sus copias de BERT, GPT-2 y RoBERTa. El README no menciona ViT | Una pasada con atención materializada | Apache 2.0 · 1.4.1 (01/06/2025) |
| **nnsight / NDIF** | Acceso, lectura y edición de activaciones y gradientes en cualquier capa | Durante la pasada (intervención), no panel | `with model.trace(...)`: sus operaciones se ejecutan **intercaladas con el `forward` real** (README); local sobre cualquier modelo PyTorch, según su web | No documentada | MIT · 0.8.4 (23/11/2026); preprint arXiv 2407.14561 |
| **TransformerLens** | Caché y edición de activaciones por *hook points* en LLM tipo GPT | Durante la pasada | `run_with_cache` y *hooks*; el README solo habla de modelos de lenguaje | No documentada | MIT · 4.4.1 (25/11/2026) |
| **Ecco** | Atribución, activaciones de las FFN con NMF, *logit lens* | Post-hoc (cuaderno) | Captum y *hooks* sobre modelos de lenguaje de Hugging Face | No documentada | BSD-3-Clause · el README lo llama "alpha release of a research project"; último commit 15/08/2024 |
| **CNN Explainer** | Una CNN pequeña (Tiny VGG) con capas, activaciones y operaciones animadas | Vivo en el navegador, de inferencia | Se ejecuta en el cliente; *no verificado* qué librería usa | Ninguna sobre un entrenamiento | MIT · TVCG 2020 (DOI 10.1109/TVCG.2020.3030418); último commit 14/10/2023 |
| **WeightWatcher** | Espectro de los pesos por capa: exponente `alpha` de la cola, `log_spectral_norm`, `stable_rank` | Post-hoc, sin datos | Descomposición en valores singulares de las capas `Linear`/`Conv`; no necesita datos de entrenamiento ni de prueba. ViT no figura de forma explícita | SVD por capa en cada llamada: coste propio *(interpretación)*; no documentado | Apache 2.0 · 0.7.7 en PyPI (21/02/2026) |
| **W&B `watch`** · **Aim** | Histogramas de gradientes y parámetros por capa | Vivos | *Hooks* de gradiente; detalle en el inventario | Frecuencia por defecto 1000 batches (W&B) | Cliente MIT (0.31.0) · Apache 2.0 (3.29.1, 08/05/2025; sin versión nueva desde entonces) |
| **TensorFlow Playground** | Red pequeña cuyos pesos y salidas se ven mientras se ajustan hiperparámetros | *No verificado* qué parte es en vivo (el resumen no lo dice) | "Direct manipulation" en el navegador (Smilkov et al., arXiv 1708.03788) | — | — |
| **Visual analytics de ViT** (Li et al., PacificVis 2023) | Importancia de cabezas, fuerza de atención y patrones por cabeza | Post-hoc | Análisis sobre un ViT ya entrenado | — | Artículo; código *no verificado* |

Los números de versión son los de PyPI, salvo Netron (GitHub, 27/11/2026). Los proyectos de código
abierto del bloque están vivos salvo Zetane, TensorSpace.js, Ecco y CNN Explainer, cuyo último
commit es de 2022 a 2024.

**Hallazgo principal** *(interpretación, a partir de lo consultado)*: ninguna de estas herramientas
pinta **el diagrama del modelo coloreado con estadísticas del propio entrenamiento y a la vez en
vivo**. Los visores de grafo (Netron, torchview, torchviz, TensorBoard) dibujan estructura sin
estadísticas; los trackers (W&B, Aim, TensorBoard) dan estadísticas **por capa en gráficas**, sin
mapa del modelo; las demostraciones didácticas (Transformer Explainer, CNN Explainer, LLM
Visualization) animan un modelo **en inferencia**, no uno que cambia durante el entrenamiento; y las
bibliotecas de interpretabilidad (nnsight, TransformerLens, Ecco) se centran en LLM. Una búsqueda
dirigida de un panel en vivo de entropía de atención por cabeza en ViT no devolvió ninguna
herramienta mantenida, solo artículos que calculan la métrica. Es una ausencia **no demostrada** (una
búsqueda breve), pero indica que el diagrama pedido sería poco común y que hay que construirlo.

### 1.2 Lecciones de diseño *(interpretación)*

1. **Separar estructura y estadísticas.** El grafo no cambia durante el entrenamiento: se emite
   una vez. Las estadísticas se emiten por muestreo y se pintan sobre el grafo. Es lo que hace
   TensorBoard (grafo una vez, escalares e histogramas por paso).
2. **Obtener el grafo de la jerarquía de módulos, no de un trazado.** torchview y TensorBoard
   necesitan ejecutar o trazar el modelo; el trazado fija las ramas de una ejecución concreta. La
   jerarquía de `named_modules` de timm es estable por familia y no ejecuta nada.
3. **Una vista de matriz además del diagrama.** Un ViT-B tiene 12 bloques y un ViT-L, 24: un
   diagrama con cada bloque expandido no cabe. La matriz *bloque × métrica* (mapa de calor) lo lee
   de un vistazo y el diagrama sirve para orientarse y detallar un bloque.
4. **Nada de visualización dentro del bucle medido.** Las didácticas (Transformer Explainer) pueden
   permitirse el coste porque no entrenan; aquí el proyecto predice tiempo y memoria, y el
   monitor no debe falsearlos (§1.4).

### 1.3 Estadísticas por capa útiles para diagnosticar

Lo que figura en la columna "Fuente" es lo que **dice la fuente**; la lectura práctica es
*(interpretación)*. "Ya existe" se refiere a los eventos `layers` e `histograms` actuales.

| Estadística | Qué diagnostica | Fuente verificada | Estado en ParaViT-Lab |
|---|---|---|---|
| **Pérdida en el primer paso** | Inicialización o etiquetas rotas: con softmax debe ser −log(1/n_clases) | Karpathy, "A Recipe for Training Neural Networks" (25/04/2019) | No consta como alerta |
| **Norma del gradiente (total y por capa)** | Explosión o desvanecimiento; picos antes de divergir | Lightning `grad_norm`; Wortsman et al. 2023 estudian cómo escalan las normas de activaciones y gradientes y las usan para predecir algunas inestabilidades | Ya existe (`grad_norm`, `grad_explosion`) |
| **Ratio actualización/peso** | Tasa de aprendizaje demasiado baja o alta | cs231n: "A rough heuristic is that this ratio should be somewhere around 1e-3"; por debajo, tasa baja; por encima, alta | Ya existe; las alertas usan [1e-7, 1e-1], mucho más ancho que 1e-3 (decisión del proyecto, no de la fuente) |
| **Distribución de activaciones por capa** | Saturación, ceros, mala inicialización | cs231n recomienda histogramas de activaciones y gradientes de todas las capas | Parcial: hay histogramas de pesos y gradientes; no de activaciones |
| **Entropía de la atención** | Colapso: atención muy concentrada, que acompaña a convergencia lenta, pérdida oscilante y divergencia | Zhai et al., ICML 2023: `Ent(A_i) = −Σ_j A_ij log A_ij`, promediada sobre filas; la monitorizan promediada sobre posiciones, cabezas y ejemplos y la ligan a la estabilidad. Su Figura 2: bajar 10× la temperatura de los logits durante el *warmup* de un ViT hunde la entropía del primer bloque y sube la nitidez (*sharpness*) | **No existe**; es la novedad de la propuesta |
| **Crecimiento de los logits de atención** | Antecedente de la inestabilidad en ViT grandes | Wortsman et al. 2023 reproducen a pequeña escala el "crecimiento de los logits de atención" (que citan de Dehghani et al., ViT-22B) y la divergencia de los logits de salida | No existe |
| **Colapso de rango de los tokens** | Representaciones que se vuelven iguales entre sí con la profundidad | Dong et al. 2021: la atención sola pierde rango de forma doblemente exponencial; las conexiones residuales y los MLP lo evitan. Noci et al. 2022: el colapso en la inicialización anula gradientes de Q y K | No existe |
| **Rango efectivo** | Medida continua del colapso dimensional | Roy y Vetterli (EUSIPCO 2007): exponencial de la entropía de Shannon de los valores singulares normalizados. RankMe (Garrido et al., ICML 2023) lo usa para evaluar *embeddings* en aprendizaje autosupervisado. Aplicarlo a las activaciones de cada bloque durante el entrenamiento es *interpretación* | No existe |
| **Neuronas muertas** | ReLU que dan siempre cero | Lu et al. 2019 (arXiv): una red ReLU profunda puede "morir" con probabilidad creciente con la profundidad. En GELU/SiLU (ViT, ConvNeXt, EfficientNet) no hay cero exacto: usar "fracción de unidades con |activación| < ε en todo el lote" es *interpretación* | No existe |
| **Espectro de los pesos** | Calidad de las capas sin datos | WeightWatcher y Martin y Mahoney (arXiv 1810.01075) | Posible post-hoc sobre `best.pt`; no en vivo |

**Un matiz sobre las fuentes**: el texto de Karpathy **no** menciona normas de gradiente ni el ratio
actualización/peso (solo pide inspeccionar activaciones "con artefactos extraños" y los pesos de
la primera capa). El 1e-3 procede de cs231n. Dong et al. y Noci et al. figuran en arXiv; el
*venue* de cada uno (ICML 2021 y NeurIPS 2022, respectivamente) **no se ha podido confirmar** en
las páginas consultadas.

### 1.4 Propuesta para ParaViT-Lab *(interpretación)*

**Contrato de datos.** Dos eventos nuevos en el flujo `events_*.jsonl` (el terminal escribe, la web
lee; invariante "el terminal hace, la web mira"):

- `arch_graph`, **una vez** al empezar: `family`, nodos (`id`, `type`, ruta del módulo, parámetros,
  forma de salida, FLOPs hacia delante) y aristas (`seq` o `residual`). El `id` de cada nodo usa el
  **mismo nombre de grupo** que los eventos `layers`, para unir ambos en la web sin tabla de
  correspondencia.
- `arch_stats`, por muestreo: `step`, `epoch`, `tier` y, por nodo, las estadísticas de la tabla de
  abajo, más `seconds` (lo que costó la muestra), igual que hace `inspection`.

**Grafo por familia.** Se construye a partir de `named_modules` con un adaptador por familia, no
con un trazado; los nombres de clase son los de timm que se leyeron en su código.

| Familia | Nodos | Particularidad |
|---|---|---|
| **ViT** (`VisionTransformer`) | `embed` (parches, `cls`, posición) → `block_0 … block_{L-1}` → `norm` → `head`. Cada bloque se expande en `norm1 → attn (H cabezas) → suma → norm2 → mlp (fc1 → act → fc2) → suma` | Flujo residual como arista continua con arcos de salto; vista colapsada de L celdas y vista expandida de un bloque |
| **Swin jerárquico** (`SwinTransformer`) | `patch_embed` → 4 `SwinTransformerStage`; cada etapa tiene un `PatchMerging` (desde la segunda) y bloques con `WindowAttention` que alternan desplazamiento 0 y media ventana → `norm` → `head` | Etiquetar cada etapa con su resolución y dimensión (se reducen y crecen por etapa); la atención es **por ventana**, así que su entropía se normaliza por `ln(tokens de la ventana)`, no por `ln(N)` |
| **CNN** (ResNet, ConvNeXt, EfficientNet) | `stem` → etapas → bloques (convoluciones, normalización, activación, suma residual) → agrupación global → `fc` | Sin atención: solo activaciones, gradientes y actualización; el grafo se toma del nivel de etapas y bloques |
| **Otros** (`hf:`, modelo paralelo) | Árbol de módulos hasta profundidad fija, sin etiquetas especiales | Degradación elegante: sin adaptador se dibuja el árbol y se pinta solo lo que se calcula por grupo |

**Métricas por nodo.**

| Nodo | Estadísticas | Cómo se obtienen |
|---|---|---|
| Todos | norma de gradiente, norma de pesos, ratio actualización/peso | Ya existen (`layers`); se reutilizan |
| Salida de cada bloque o etapa | RMS y máximo absoluto de la activación; fracción de unidades casi nulas (en la salida de `fc1`/activación del MLP) | *Forward hook* con reducción en GPU |
| `attn` (ViT, Swin) | Entropía media y por cabeza (normalizada a [0, 1]), y máximo del logit antes del softmax | Pasada de **sonda** (ver abajo) |
| Flujo residual | Rango efectivo de los tokens (SVD de una matriz N×D por imagen de la sonda) | Pasada de sonda |
| Cabeza | Pérdida y confianza media del panel fijo | Ya existen (`panel`) |

**Frecuencia y presupuesto de sobrecarga < 2 %.** No hay medida propia todavía; lo siguiente es un
diseño con una regla de control, no un resultado. La idea es que el monitor **mida su propio
coste** (con eventos CUDA, igual que `seconds` en `inspection`) y fije el intervalo para no pasar
del 2 %: si una muestra cuesta `c_s` y un paso medio `t_p`, el intervalo mínimo es `K ≥ 50 · c_s / t_p`.

| Nivel | Qué | Intervalo de partida | Coste esperado *(interpretación)* |
|---|---|---|---|
| T0 | Pérdida, norma global del gradiente (el valor que ya devuelve `clip_grad_norm_`), tiempo de paso | Cada paso | Casi nulo |
| T1 | `layers` por grupo (ya existe) | `log_batch_every` (ya configurable) | Ya implementado |
| T2 | Estadísticas de activación por bloque | Cada ~200-500 pasos | Una reducción por bloque; acumular en un tensor de GPU y **un solo** `.cpu()` por muestra (una sincronización) |
| T3 | Sonda de atención y rango (8-16 imágenes fijas) | Cada ~1000 pasos o cada época, con tope por el presupuesto | Una pasada pequeña: es el nivel caro |

Los intervalos son puntos de partida a calibrar, no cifras medidas. **Criterio de aceptación**:
ejecuciones emparejadas con el monitor apagado y encendido (misma semilla, mismo hardware, ≥ 5
repeticiones, mediana del paso tras el *warmup*) con la sobrecarga y su intervalo en el informe. Dos
consecuencias para el predictor: los runs con el monitor encendido **no deben usarse para
calibrar** `MFU` ni `r_c`, o hay que descontar la sobrecarga medida; y en DDP las normas del
gradiente salen exactas de rank 0 (el gradiente ya está promediado) mientras que las activaciones
solo reflejan el lote local de ese rank *(interpretación a partir de la semántica de DDP)*.

### 1.5 La trampa de `fused_attn` (verificada en el código de timm)

Lo que dice el código: `Attention.__init__` fija `self.fused_attn = use_fused_attn()` una vez; en
`forward`, si es verdadero se llama a `F.scaled_dot_product_attention` y **no existe** el tensor
`attn`; en caso contrario se calcula `attn = (q @ kᵀ).softmax(-1)`, se aplica `attn_drop` y se
multiplica por `v`. `attn` es una variable local: no se guarda ni se devuelve. Con la rama fusionada
activa, ni siquiera se llama a `attn_drop`, así que un *hook* sobre él **no se dispara**.
`TIMM_FUSED_ATTN` vale 1 por defecto (0 = apagada; 2 = también la experimental). **Swin** usa
`use_fused_attn(experimental=True)` en `WindowAttention`, con el comentario "not tested for
prime-time yet": con el valor por defecto (1) su atención **sí se materializa**.

Tres salidas para medir la entropía, de menor a mayor invasión *(interpretación; hay que probarlas)*:

1. **Hook sobre `attn.qkv` y recálculo en la sonda.** En la pasada de sonda, el *hook* recibe `qkv`,
   se toman solo las 8-16 primeras imágenes y se recalcula `softmax(q kᵀ / √d)` por capa y cabeza
   (para ViT-B con N = 197 y H = 12, unos 15 MB por capa en fp32 con 8 imágenes). No toca el
   entrenamiento. Hay que replicar lo que haga el módulo entre `qkv` y la atención (`q_norm`/`k_norm`,
   RoPE en `AttentionRope`; en Swin, el sesgo de posición relativa y la máscara de ventana).
2. **Apagar `fused_attn` solo durante la sonda.** Como el atributo se lee en `forward`, en modo
   *eager* bastaría con ponerlo a `False` en cada módulo `Attention` y restaurarlo después. Esto
   **matiza** la frase de `observabilidad_entrenamiento.md` §3.4 ("apagarla antes de crear el
   modelo"), que sigue siendo lo seguro con `torch.compile` o TorchScript (donde es `Final`). Falta
   un test que lo confirme con la versión de timm del proyecto (1.0.31 en PyPI el 03/11/2026).
3. **Instancia aparte** con `TIMM_FUSED_ATTN=0`, como ya recomienda §3.4: la más segura y la más cara
   en memoria.

Registrar en cada run si `fused_attn` estaba activo es parte del diseño: cambia tiempo y memoria,
y por tanto el valor de `MFU` que ajusta el predictor.

### 1.6 Cómo pintarlo en Streamlit *(interpretación)*

- **`st.graphviz_chart`** acepta una cadena DOT, se renderiza en el navegador (d3-graphviz y Graphviz
  WASM) y **no documenta interacción** (ni clic en nodos); no sigue el tema, así que hay que fijar
  colores en el propio grafo. Sirve para el diagrama estático coloreado por una métrica.
- **`st.plotly_chart(..., on_select="rerun")`** devuelve los puntos seleccionados; Plotly ya es
  dependencia (`plotly>=6.7.0`). Sirve para la **matriz bloque × métrica** y para elegir un
  bloque que se expande al lado. La propia documentación recomienda otras opciones para gráficos 2D
  nuevos, pero Plotly encaja con el código existente.
- **Directo**: `st.fragment(run_every=...)` con lectura incremental, ya descrito en
  `observabilidad_entrenamiento.md` §2.2.
- Un componente propio con D3 o Cytoscape daría más interacción, pero es una pieza nueva a mantener;
  no se recomienda hasta que lo anterior se quede corto.

---

## 2. Bloque 2: entrenamiento distribuido y estimación de coste

### 2.1 Medir y estimar con lo que ya trae PyTorch y el ecosistema

| Herramienta | Qué predice o mide | Cómo valida (según sus autores o su documentación) | Idea para ParaViT-Lab |
|---|---|---|---|
| **Accelerate `estimate-memory`** (Apache 2.0, 1.16.0, 16/11/2026) | Memoria para **cargar** un modelo de timm o transformers y una columna "Training using Adam" | Carga el modelo en `meta`; da como ejemplo `bert-base-cased` (413,18 MB estimados frente a 413,68 MB medidos) y dice que acierta "within a few %" **para cargar**, no para entrenar | Es la baseline más sencilla que un revisor pedirá frente a nuestra fórmula `16P + activaciones`; la tabla para ResNet-50 en fp32 da 4 × el tamaño del modelo (390,78 MB), sin activaciones |
| **`torch.utils.flop_counter.FlopCounterMode`** (PyTorch 2.15, 28/10/2026) | FLOPs teóricos con `TorchDispatchMode`: `mm`, `addmm`, `bmm`, `baddbmm`, convolución y su *backward*, y atención fusionada (`sdpa_flop`, incluido el backward), por módulo con `depth` | Fórmulas por forma de tensor (2·m·n·k en matmul). Aviso del código: no modela atención causal. *No verificado*: soporte de tensores `meta` | Sustituye el recuento manual de `gflops_fwd` (tabla curada en `performance_model.py`) por una medida **por modelo**, incluida la atención que no se materializa |
| **DeepSpeed Flops Profiler** (Apache 2.0, 0.20.2, 28/11/2026) | Parámetros, MACs, FLOPs y latencia **por módulo**, con resumen agregado por profundidad; el backward se estima como 2 × forward | Perfil por GPU; sin cifra de error en la página | Su "agregado por profundidad" es el modelo del desglose por nodo de §1.4; el backward como 2 × forward coincide con nuestro `TRAIN_FLOPS_FACTOR = 3` (forward + backward = 3 × forward) |
| **`torch.distributed._tools`** (`MemTracker`, `FSDPMemTracker`) | Pico de memoria y memoria por módulo, categorizada, con `TorchDispatchMode` | Solo se confirmó que existen en el código fuente de PyTorch 2.6; **espacio de nombres privado** (`_tools`). `RuntimeEstimator`: *no verificado* | Referencia para una medida de memoria por módulo en CPU; no depender de una API privada sin test de versión |
| **Zeus (biblioteca)** (Apache 2.0, 0.17.0, 15/11/2026) | Mide tiempo y energía por ventana, también CPU y DRAM; optimizadores de límite de potencia, de *batch* y de frecuencia | Artículo NSDI 2023: mejora la eficiencia energética del entrenamiento un 15,3-75,8 % | Medir energía **por ventana** (época, validación, carga) en lugar de un total por run; usarla como baseline de medida frente a `_PowerSampler` (NVML cada 100 ms) |
| **CodeCarbon** (MIT, 3.3.3, 22/11/2026) | Energía y CO2 de CPU, GPU y RAM | Su metodología lee la GPU por NVML (lectura directa); en CPU usa RAPL y, sin él, un TDP estimado (85 W si no se detecta el modelo; TDP × 0,5 en modo constante); la RAM se estima por módulos DIMM (5 W cada uno en x86). **La propia página dice que esas constantes no tienen fuente en el código.** Intervalo por defecto: 15 s | Baseline que los revisores conocen, pero un contraejemplo: si no hay contador de hardware, el resultado es una constante. Reportar la fuente de cada vatio (medido o estimado) es una buena práctica |

### 2.2 Simuladores y modelos de rendimiento (2023-2026) que faltaban

| Trabajo | Qué predice | Cómo valida (autores) | Idea para ParaViT-Lab |
|---|---|---|---|
| **Calculon** (Isaev et al., SC 2023, DOI 10.1145/3581784.3607102; repo Apache 2.0) | Tiempo y memoria de LLM bajo combinaciones de paralelismo | El repositorio trae un comando de validación (`llm-validation`) contra las ejecuciones de Megatron en Selene del artículo de paralelismo de secuencia. **La cifra de error no está en el resumen consultado**; un preprint posterior que lo extiende (arXiv 2506.15006) habla de ±10 %, de segunda mano: *no verificado* en la fuente original | Un comando de validación **dentro del repositorio** que reproduzca la tabla del artículo; para ParaViT-Lab sería un único comando (por ejemplo `paravit validate-predictor`) que repita la validación del predictor con las medidas guardadas |
| **Proteus** (Duan et al., arXiv 2306.02267, 2023; *preprint* en la página) | *Throughput* de entrenamiento distribuido con estrategias complejas | Error medio del 3,0 % en tres configuraciones de hardware, y hasta un 133,8 % menos error que el estado del arte (cifras del resumen) | Un árbol unificado de estrategia (*Strategy Tree*) compilado a un grafo de ejecución: ParaViT-Lab tiene un `StrategySpec` por estrategia; unirlas en una descripción común facilitaría predecir combinaciones |
| **DistSim** (Lu et al., CF 2023, DOI 10.1145/3587135.3592200; arXiv 2306.08423) | Tiempo de lote y actividad por dispositivo en entrenamiento híbrido | Error < 4 % en tiempo de lote y < 5 % en actividad por dispositivo; **perfila eventos en solo dos nodos** | El mismo esquema que nuestro "calibrar con pocas medidas y extrapolar a n GPUs": exponerlo como protocolo explícito (calibrar en 1-2 GPU, predecir n) |
| **vTrain** (Bang et al., MICRO 2024; repo MIT) | Tiempo y coste de LLM con perfilado de operadores | MAPE 8,37 % (8 A100) y 14,73 % (512 A100) (ya en `estado_del_arte_prediccion.md`) | Solo se añade el repositorio de código abierto (VIA-Research/vTrain, MIT, último commit 27/05/2025) como baseline posible |
| **LLMCompass** (Zhang et al., ISCA 2024, DOI 10.1109/ISCA59077.2024.00082; repo BSD-3-Clause) | Rendimiento y coste de **hardware** para **inferencia** de LLM | Error medio del 10,9 % en operadores contra hardware real (versión publicada; el preprint decía 10,4 % y 4,1 % en inferencia) | Útil como idea (modelo de operador por tamaño y GPU), no como baseline: es de inferencia |
| **Echo** (Feng et al., arXiv 2412.12487, dic. 2024; *preprint*) | Tiempo de paso a gran escala (trazado en un solo dispositivo) | Error medio del 8 % con GPT-175B en 96 GPU H800; el resumen no da validación a 1 K GPU (esa cifra es el alcance del trazado) | Modelar la **interferencia** al solapar cómputo y comunicación en la misma GPU: es el término de solapamiento (`γ` de Pollux) que a nuestro predictor le falta |
| **Lumos** (Liang et al., MLSys 2025, arXiv 2504.09307) | Tiempo de ejecución de LLM a partir de trazas existentes y de nuevas configuraciones | Error medio del 3,3 % al reproducir la ejecución, hasta 512 H100 con variantes de GPT-3 | Una traza de `torch.profiler` de un paso, en 2×T4, daría el desglose real cómputo / NCCL / espera de datos con el que validar cada término |
| **Maya** (Yarlagadda et al., arXiv 2503.20191, v2 15/11/2025; *preprint*) | Rendimiento sin ejecutar en el hardware destino, interceptando llamadas CUDA y NCCL (`LD_PRELOAD`) sin tocar el código | Error < 5 % en varios modelos y estrategias (resumen) | Confirma la línea "no ejecutar nada en la máquina destino"; no es replicable aquí (necesita emular CUDA) |
| **xMem** (Shi, Pezaros, Elkhatib, arXiv 2510.21048, oct. 2025; *preprint*) | Pico de memoria de GPU **solo con CPU**, con el asignador incluido | 25 modelos (CNN y Transformers), 5209 ejecuciones: reduce el error relativo mediano un 91 % y la probabilidad de fallo en umbrales seguros de OOM un 75 % | Su protocolo (muchos modelos y repeticiones, probabilidad de OOM) es el listón para la validación de memoria; comparar con nuestro `+0,6 GB` fijo |
| **Yousefzadeh-Asl-Miandoab et al.** (arXiv 2602.17817 v3, 27/04/2026; *preprint*) | Evalúa tres tipos de estimador de memoria de GPU: analítico (Horus), *FakeTensor* de PyTorch y uno aprendido | Concluyen que los analíticos generalizan poco y no reflejan bien el ahorro de las optimizaciones de memoria; el resumen no da cifras | Es una crítica directa a los modelos analíticos: la validación de memoria debe incluir **arquitecturas no vistas** y optimizaciones activadas (AMP, checkpointing) |

### 2.3 Marcos de entrenamiento: qué miden y qué copiar

| Marco | Qué ofrece | Idea para ParaViT-Lab |
|---|---|---|
| **torchtitan** (Liang et al., arXiv 2410.06511, v3 jun. 2025; BSD-3-Clause; v0.2.0 en oct. 2025) | Entrenamiento 3D nativo de PyTorch; registra pérdida, memoria, *throughput*, TFLOPs y **MFU**, con TensorBoard o W&B | Publicar el MFU de cada run como métrica **estándar** (nuestra `MFU = 0,17` se compara así con la literatura). *No verificado*: cómo calcula el MFU |
| **Lightning Fabric** (Apache 2.0; Lightning 2.6.6, 10/09/2026) | Estrategias DDP, FSDP y DeepSpeed sin imponer bucle; el resto de utilidades (`measure_flops`, `ThroughputMonitor`) *no se verificó* en esta consulta | Su diseño "cada función es opcional" es el mismo que los decoradores del proyecto; no aporta un predictor |
| **Composer** (MosaicML) | Microlote `auto`: "selecciona el mayor que cabe" | **Repositorio archivado**: la API de GitHub lo marca como archivado (último commit 29/04/2026); no depender de él. Idea: que el predictor **elija** el microlote antes de arrancar, en lugar de reintentar tras un OOM (`retry_on_cuda_oom` actual) |

---

## 3. Mejoras priorizadas para ParaViT-Lab

Esfuerzo: **S** (≤ 1-2 días), **M** (varios días), **L** (una semana o más o infraestructura).
Valor para publicar: **Alto** (lo pedirá un revisor o refuerza la tesis), **Medio**, **Bajo**.

| # | Mejora | Esf. | Valor | Ficheros que tocaría |
|---|---|---|---|---|
| 1 | **Validar la memoria frente a baselines y a arquitecturas no vistas**: Accelerate `estimate-memory`, y si hay código, xMem o VeritasEst; reportar error en T4 y V100 con y sin AMP | M | Alto | `src/performance_model.py`, `scripts/`, `tests/unit`, `docs/performance_model.md` |
| 2 | **Energía por ventana (época, validación) y comparación con Zeus, CodeCarbon y extrapolación tipo Carbontracker**; registrar si cada vatio es medido o estimado | M | Alto | `src/training/fn_decorators.py` (`_PowerSampler`), `scripts/`, `docs/research/estado_del_arte_prediccion.md` |
| 3 | **Protocolo "calibrar en 1-2 GPU, predecir n y otras arquitecturas"**, con intervalos de incertidumbre (DistSim; conclusión de Yousefzadeh-Asl-Miandoab) | M | Alto | `src/benchmark/`, `src/performance_model.py`, `docs/performance_model.md` |
| 4 | **FLOPs por modelo con `FlopCounterMode`** como contraste de `src/model_profile.py` y de la tabla `gflops_fwd` (atención fusionada incluida; probar con CPU antes de depender de `meta`) | S | Medio-alto | `src/model_profile.py`, `src/performance_model.py`, `tests/unit` |
| 5 | **Registrar en cada run**: MFU medido, memoria pico, versión de torch y timm, y si `fused_attn` está activo | S | Medio-alto | `src/training/events.py`, línea `Configuración:` (con los parsers de `src/web/`), `docs/eventos.md` |
| 6 | **Medir la sobrecarga del monitor** (runs emparejados con y sin `monitor.layers`) y excluir los runs con monitor de la calibración | S | Medio | `src/training/monitor.py`, `src/benchmark/`, `docs/inspeccion.md` |
| 7 | **El predictor elige el microlote** antes de arrancar (en vez de reintentar tras un OOM) y se valida frente a `retry_on_cuda_oom` | M | Medio-alto | `src/performance_model.py`, `src/training/launch.py`, `src/training/fn_decorators.py` |
| 8 | **Traza de un paso con `torch.profiler` en 2×T4** para validar por separado cómputo, NCCL y espera de datos (Lumos, Echo, dPRO) | L | Alto | `src/benchmark/probes.py`, `scripts/`, `docs/performance_model.md` |
| 9 | **Eventos `arch_graph` y `arch_stats` + pestaña "Architecture"** (matriz bloque × métrica, diagrama DOT, directo con `st.fragment`) | L | Medio (producto; apoya la tesis de observabilidad) | `src/training/monitor.py`, `src/training/decorators/layer_hooks.py`, `src/training/events.py`, `docs/eventos.md`, `src/web/tabs/inspector/architecture.py` (nuevo) |
| 10 | **Entropía de atención y rango efectivo en una sonda** (hook sobre `qkv`, 8-16 imágenes) y alerta `attention_entropy_collapse`; estudiar si predice divergencias en ViT sobre PANDA | M | Medio (con un experimento, puede ser aportación propia) | `src/training/monitor.py`, `src/training/alerts.py`, `src/analysis/`, `tests/unit` |
| 11 | **Actualizar la tabla de trabajo relacionado** con Proteus, DistSim, Echo, Lumos, Maya, xMem y torchtitan, y la validación de Calculon (§2.2) | S | Medio | `docs/research/estado_del_arte_prediccion.md` |

**Por qué este orden** *(interpretación)*: 1-3 son lo que más pesa en el artículo (precisión de la
memoria, la energía y la validación fuera de muestra, donde la crítica a los modelos analíticos es
más fuerte). 4-7 son baratos y quitan constantes manuales o reproducibilidad frágil. 8 es lo que
explicaría el error residual del término de sincronización. 9 y 10 responden al encargo de la web y
a un posible aporte propio, pero **no** deben adelantarse a las medidas de coste ni falsearlas (de
ahí el #6 antes que ellas).

## 4. Lo que no se ha podido verificar

- **LLM Visualization**: la página (`bbycroft.net/llm`) no dio autor ni datos; el autor y la licencia
  proceden del repositorio `bbycroft/llm-viz`; no se verificó cómo obtiene los datos.
- **Netron, torchview, torchviz, Zetane, TensorSpace.js, Ecco, nnsight y TransformerLens**: la
  sobrecarga sobre un entrenamiento no consta en lo leído (salvo la de las herramientas que no se
  ejecutan con él). Zetane no declara licencia en GitHub; torchviz tiene licencia distinta en
  GitHub y en PyPI.
- **CNN Explainer**: qué librería ejecuta la red en el navegador no consta en el README.
- **TensorFlow Playground**: el resumen de arXiv no dice que sea en vivo; el venue no se confirmó.
- **Venues** de Dong et al. (ICML 2021), Noci et al. (NeurIPS 2022), Wortsman et al. (¿ICLR 2024?),
  Lu et al. (¿*Neural Networks*?) y Martin y Mahoney (¿JMLR 2021?): en arXiv solo consta el
  preprint; no se han puesto como publicados.
- **Calculon**: la cifra de error de validación (±10 % según un preprint posterior) no está
  confirmada en el artículo de SC 2023; `estado_del_arte_prediccion.md` sigue con su "no verificado" y aquí no se resuelve.
- **`torch.utils.flop_counter` con `meta`**, **`RuntimeEstimator`**, **`ZeusMonitor`** por nombre,
  **`measure_flops` y `ThroughputMonitor`** de Lightning y el cálculo del MFU de torchtitan.
- **LLMCompass**: el DOI y las cifras proceden de una búsqueda y de la copia del artículo en un
  curso de Cambridge; no se abrió la página del editor.
- **Todos los costes de §1.4** son diseño, no medidas; no se ha ejecutado nada en GPU.
- **Una ausencia** (no haber encontrado un panel en vivo de entropía de atención) no es una
  demostración.

## 5. Referencias

Consultadas el 29/11/2026. Las versiones son las de PyPI o GitHub de esa fecha.

**Bloque 1: herramientas**

1. Netron. <https://github.com/lutzroeder/netron> (MIT; v9.3.8, 27/11/2026).
2. TensorBoard y `torch.utils.tensorboard` (`add_graph`, `add_histogram`). <https://docs.pytorch.org/docs/2.15/tensorboard.html>
3. torchview. <https://github.com/mert-kurttutan/torchview> (MIT).
4. torchviz. <https://github.com/szagoruyko/pytorchviz> (MIT en GitHub; PyPI 0.0.3).
5. Zetane Viewer. <https://github.com/zetane/viewer>
6. TensorSpace.js. <https://github.com/tensorspace-team/tensorspace> (Apache 2.0).
7. A. Cho, G. C. Kim, A. Karpekov, S. Lee, A. Helbling, B. Hoover, Z. J. Wang, M. Kahng, D. H. Chau. *Transformer Explainer: Learning LLM Transformers with Interactive Visual Explanation and Experimentation.* CHI 2026 (versión extendida del póster de IEEE VIS 2024). <https://arxiv.org/abs/2408.04619> · código <https://github.com/poloclub/transformer-explainer> (MIT).
8. LLM Visualization. <https://bbycroft.net/llm> · código <https://github.com/bbycroft/llm-viz> (MIT).
9. J. Vig. *A Multiscale Visualization of Attention in the Transformer Model.* ACL 2019 (demostraciones), pp. 37-42. <https://doi.org/10.18653/v1/P19-3007> · <https://github.com/jessevig/bertviz>
10. J. Fiotto-Kaufman et al. *NNsight and NDIF: Democratizing Access to Foundation Model Internals.* arXiv, 2024 (preprint). <https://arxiv.org/abs/2407.14561> · <https://github.com/ndif-team/nnsight> · <https://nnsight.net/>
11. TransformerLens. <https://github.com/TransformerLensOrg/TransformerLens> (MIT).
12. J. Alammar. *Ecco: An Open Source Library for the Explainability of Transformer Language Models.* ACL (demostraciones), 2021. <https://github.com/jalammar/ecco>
13. Z. J. Wang et al. *CNN Explainer: Learning Convolutional Neural Networks with Interactive Visualization.* IEEE TVCG, 2020. <https://doi.org/10.1109/TVCG.2020.3030418> · <https://arxiv.org/abs/2004.15004>
14. WeightWatcher. <https://github.com/CalculatedContent/WeightWatcher> · C. H. Martin, M. W. Mahoney. *Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning.* <https://arxiv.org/abs/1810.01075>
15. D. Smilkov, S. Carter, D. Sculley, F. B. Viégas, M. Wattenberg. *Direct-Manipulation Visualization of Deep Networks.* arXiv, 2017. <https://arxiv.org/abs/1708.03788>
16. Y. Li et al. *How Does Attention Work in Vision Transformers? A Visual Analytics Attempt.* PacificVis 2023. <https://arxiv.org/abs/2303.13731>
17. W&B y Aim: ver `inventario_herramientas_observabilidad.md` (fuentes allí). Aim: <https://github.com/aimhubio/aim/releases>

**Bloque 1: estadísticas y diseño**

18. A. Karpathy. *A Recipe for Training Neural Networks.* 25/04/2019. <https://karpathy.github.io/2019/04/25/recipe/>
19. CS231n, *Neural Networks Part 3: Learning and Evaluation* (ratio pesos:actualizaciones ~1e-3; histogramas por capa). <https://cs231n.github.io/neural-networks-3/>
20. S. Zhai, T. Likhomanenko, E. Littwin, D. Busbridge, J. Ramapuram, Y. Zhang, J. Gu, J. Susskind. *Stabilizing Transformer Training by Preventing Attention Entropy Collapse.* ICML 2023, PMLR, pp. 40770-40803. <https://arxiv.org/abs/2303.06296>
21. M. Wortsman et al. *Small-scale proxies for large-scale Transformer training instabilities.* arXiv 2309.14322 (preprint). <https://arxiv.org/abs/2309.14322>
22. M. Dehghani et al. *Scaling Vision Transformers to 22 Billion Parameters.* arXiv 2302.05442 (preprint). <https://arxiv.org/abs/2302.05442>
23. Y. Dong, J.-B. Cordonnier, A. Loukas. *Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth.* arXiv 2103.03404. <https://arxiv.org/abs/2103.03404>
24. L. Noci et al. *Signal Propagation in Transformers: Theoretical Perspectives and the Role of Rank Collapse.* arXiv 2206.03126. <https://arxiv.org/abs/2206.03126>
25. L. Lu, Y. Shin, Y. Su, G. E. Karniadakis. *Dying ReLU and Initialization: Theory and Numerical Examples.* arXiv 1903.06733. <https://arxiv.org/abs/1903.06733>
26. O. Roy, M. Vetterli. *The effective rank: A measure of effective dimensionality.* EUSIPCO 2007, pp. 606-610. <https://infoscience.epfl.ch/record/110188>
27. Q. Garrido, R. Balestriero, L. Najman, Y. LeCun. *RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank.* ICML 2023 (PMLR 202). <https://proceedings.mlr.press/v202/garrido23a.html> · <https://arxiv.org/abs/2210.02885>
28. timm: [`attention.py`](https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/attention.py), [`config.py`](https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/config.py), [`swin_transformer.py`](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/swin_transformer.py) (rama `main`, 29/11/2026; timm 1.0.31).
29. Streamlit: [`st.graphviz_chart`](https://docs.streamlit.io/develop/api-reference/charts/st.graphviz_chart), [`st.plotly_chart`](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart).

**Bloque 2**

30. Accelerate, *Model memory estimator.* <https://huggingface.co/docs/accelerate/main/en/usage_guides/model_size_estimator>
31. `torch.utils.flop_counter.FlopCounterMode`. <https://docs.pytorch.org/docs/2.15/generated/torch.utils.flop_counter.FlopCounterMode.html> · código <https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py>
32. DeepSpeed, *Flops Profiler.* <https://www.deepspeed.ai/tutorials/flops-profiler/>
33. PyTorch, `torch/distributed/_tools/mem_tracker.py` (espacio privado). <https://github.com/pytorch/pytorch/tree/main/torch/distributed/_tools>
34. J. You, J.-W. Chung, M. Chowdhury. *Zeus: Understanding and Optimizing GPU Energy Consumption of DNN Training.* NSDI 2023, pp. 119-139. <https://www.usenix.org/conference/nsdi23/presentation/you> · biblioteca <https://ml.energy/zeus/> · <https://github.com/ml-energy/zeus>
35. CodeCarbon, *Methodology.* <https://docs.codecarbon.io/latest/explanation/methodology/> · <https://github.com/mlco2/codecarbon> (MIT).
36. M. Isaev, N. McDonald, L. Dennison, R. Vuduc. *Calculon.* SC 2023. <https://doi.org/10.1145/3581784.3607102> · <https://github.com/calculon-ai/calculon> (Apache 2.0).
37. J. Duan et al. *Proteus: Simulating the Performance of Distributed DNN Training.* arXiv 2306.02267 (2023, preprint). <https://arxiv.org/abs/2306.02267>
38. G. Lu et al. *DistSim: A performance model of large-scale hybrid distributed DNN training.* CF 2023. <https://doi.org/10.1145/3587135.3592200> · <https://arxiv.org/abs/2306.08423>
39. H. Zhang, A. Ning, R. B. Prabhakar, D. Wentzlaff. *LLMCompass: Enabling Efficient Hardware Design for Large Language Model Inference.* ISCA 2024. <https://doi.org/10.1109/ISCA59077.2024.00082> · <https://arxiv.org/abs/2312.03134> · <https://github.com/PrincetonUniversity/LLMCompass>
40. Y. Feng et al. *Echo: Simulating Distributed Training At Scale.* arXiv 2412.12487 (preprint). <https://arxiv.org/abs/2412.12487>
41. M. Liang, H. T. Kassa, W. Fu, B. Coutinho, L. Feng, C. Delimitrou. *Lumos: Efficient Performance Modeling and Estimation for Large-scale LLM Training.* MLSys 2025. <https://arxiv.org/abs/2504.09307>
42. S. Yarlagadda et al. *Maya: Optimizing Deep Learning Training Workloads using GPU Runtime Emulation.* arXiv 2503.20191 (v2, 15/11/2025, preprint). <https://arxiv.org/abs/2503.20191>
43. J. Shi, D. Pezaros, Y. Elkhatib. *xMem: A CPU-Based Approach for Accurate Estimation of GPU Memory in Deep Learning Training Workloads.* arXiv 2510.21048 (preprint). <https://arxiv.org/abs/2510.21048>
44. E. Yousefzadeh-Asl-Miandoab, R. Karimzadeh, D. Yorulmaz, B. Ibragimov, P. Tözün. *GPU Memory and Utilization Estimation for Training-Aware Resource Management: Opportunities and Limitations.* arXiv 2602.17817 (v3, 27/04/2026, preprint). <https://arxiv.org/abs/2602.17817>
45. W. Liang et al. *TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training.* arXiv 2410.06511 (v3, jun. 2025). <https://arxiv.org/abs/2410.06511> · <https://github.com/pytorch/torchtitan>
46. Lightning Fabric. <https://lightning.ai/docs/fabric/stable/>
47. Composer (MosaicML). <https://github.com/mosaicml/composer> (Apache 2.0; archivado).
48. vTrain, repositorio. <https://github.com/VIA-Research/vTrain> (MIT).
