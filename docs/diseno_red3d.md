# La red en 3D: qué hace una imagen dentro del modelo mientras se entrena

> Diseño del 22/12/2026, a petición del autor: ver la red neuronal por dentro, cómo se encienden las
> neuronas por donde pasa la imagen y cómo cambia eso durante el entrenamiento, lo más fiel posible
> a la realidad. Es el **contrato** entre la captura (`src/training/flow.py`), la API
> (`src/api/flow.py`) y la web. Amplía la [radiografía](diseno_radiografia.md) y se activa con ella
> (`--xray`).

## 1. De dónde sale la idea

Se miraron ocho herramientas. Se toman ideas de interacción; el código es propio.

| Herramienta | Licencia | Qué se toma |
|---|---|---|
| [LLM Visualization](https://github.com/bbycroft/llm-viz) (B. Bycroft), también dentro de [LLM Matrix Lab](https://llmmatrixlab.com/es/llm-visualization/) | MIT | Cada matriz dibujada a escala con un cuadro por número, y el recorrido por pasos |
| [TensorFlow Playground](https://github.com/tensorflow/playground) | Apache-2.0 | Ver cambiar la red mientras entrena |
| [TensorSpace](https://github.com/tensorspace-team/tensorspace), [nn_vis](https://github.com/aharley/nn_vis) (A. Harley) | Apache-2.0, MIT | Las capas como planos que se encienden |
| [CNN Explainer](https://github.com/poloclub/cnn-explainer), [Transformer Explainer](https://github.com/poloclub/transformer-explainer) | MIT | Señalar un valor y ver de qué cuenta sale |

Todas enseñan un modelo de ejemplo ya entrenado, o uno de juguete. Aquí la red es la del run y se ve
aprender.

## 2. Principios

- **Nada inventado.** Todo valor dibujado es un número que el modelo calculó. Lo que no se guardó se
  dibuja como un contorno vacío con su tamaño real, y se dice.
- **Todas las neuronas.** Un ViT-Ti tiene 9 216 (12 bloques de 768) y un ViT-B, 36 864: caben.
- **Observar no cambia el entrenamiento.** Forwards aparte, en modo evaluación y sin gradiente, que
  no gastan números aleatorios y devuelven cada módulo a *su* modo. Un test comprueba que los pesos
  salen idénticos.
- **Nunca para el entrenamiento** (un error lo desactiva con un aviso) y **el coste tiene tope**.

## 3. Qué se guarda

### 3.1 Fotos: `flow_<SSSSSS>.npz`

Una por cada pocos pasos (`SSSSSS` = batches ya hechos en esta sesión; 0 es antes de entrenar. Con
acumulación de gradiente, los pesos cambian cada varios). `S` imágenes (las primeras del panel de Grad-CAM), `B` bloques, `H` cabezas, `N`
tokens (con los de prefijo), `U` neuronas del MLP, `C` clases.

| Clave | Forma | Significado |
|---|---|---|
| `step`, `epoch`, `batch` | `()` | Cuándo. `batch` es 0 antes de entrenar |
| `positions` | `(S,)` | Posición de cada imagen en `monitor_set.npz` |
| `attn` | `(S, B, H, N)` float16 | Atención del token de clase a cada token |
| `units` | `(S, B, U)` float16 | Lo que recibe `fc2`: la activación de **cada** neurona en el token de clase |
| `write` | `(B, U)` float32 | Norma de la columna de `fc2` (con *layer scale*): `abs(units) × write` es el tamaño exacto de lo que la neurona suma al token |
| `probs` | `(S, C)` float32 | La respuesta (sigmoide o softmax, según la tarea) |
| `grid`, `n_prefix`, `has_cls`, `heads`, `dim`, `params` | | Tamaños de la red |

Sin token de clase (`has_cls` falso) la fila es la media de los parches, y la web lo dice.

### 3.2 Matrices: `tensors_<SSSSSS>.npz`

Todas las matrices por las que pasa la **primera** imagen, sin resumir. Claves `bNN.<nombre>`:

`x` → `ln1` → `q`, `k`, `v` → `attn` `(H, N, N)` → `attn_out` → `mid` (= `x + attn_out`) → `ln2` →
`hidden` `(N, U)` → `mlp_out`; la salida del bloque es la `x` del siguiente (`out` en el último).
Las demás son `(N, D)`. Con los pesos: `w_qkv`, `w_proj`, `w_fc1`, `w_fc2` (salida × entrada). Un test
comprueba que cumplen las ecuaciones del bloque.

Solo se conservan **la primera (antes de entrenar) y la última**: ocupan 26 MB cada una en ViT-Ti
(con los pesos) y 59 MB en ViT-B (sin ellos). Van sin comprimir porque el ruido de un float16 apenas se comprime y así la API lee un
bloque sin descomprimir el resto.

### 3.3 Cadencia y límites (`monitor.xray`)

| Clave | Por omisión | |
|---|---|---|
| `flow` | `true` | Fotos y matrices (con la radiografía activa) |
| `flow_every` | 10 | Batches entre fotos. Además, siempre en 0, 1, 2, 4, 8, 16 y al final de cada época inspeccionada |
| `flow_max` | 120 | Al pasarse se dobla el intervalo y se borran las que sobran: un run largo queda muestreado por igual |
| `flow_share` | 0,03 | Si las fotos ya llevan más de esta parte del tiempo del run, se saltan las periódicas |
| `tensors` | `true` | Las matrices |
| `tensors_max_mb` | 160 | No se guardan si una captura pesaría más (la atención crece con el cuadrado de los parches) |
| `weights_max_params` | 30 000 000 | Los pesos solo se guardan hasta este tamaño (ViT-Ti y ViT-S sí; ViT-B no) |

Evento `flow` por época en `events_*.jsonl`: `epoch`, `step`, `snapshots` (cuántas), `files` (las dos
últimas) y `seconds` (lo que costaron).

### 3.4 Qué redes

Las ViT con el bloque estándar de timm (ViT, DeiT, DeiT III…), también repartidas entre GPU con
`model_parallel` o `pipeline`. En BEiT (suma un sesgo de posición a la atención), Swin, ConvNeXt y ResNet no hay
token de clase ni el mismo bloque: la captura no se activa y la web enseña su figura de siempre.

### 3.5 Qué pesos se ven

Siempre los que se están entrenando. La captura de fin de época se toma en su último batch, antes de
la validación, porque con EMA (`training.ema_decay`) la validación usa los pesos promediados. El
tiempo de las fotos cuenta en el tiempo de la época, pero no en los `img/s`.

## 4. API

- `GET /api/runs/{id}/flow`: tamaños, imágenes, fotos con su respuesta, pasos con matrices y la escala
  de brillo de cada bloque (percentil 99,7 de todo el run: el brillo se puede comparar entre pasos).
- `GET /api/runs/{id}/flow/frame?step=&sample=`: atención y neuronas de una imagen en un paso.
- `GET /api/runs/{id}/flow/neuron?sample=&block=&neuron=`: una neurona en todos los pasos.
- `GET /api/runs/{id}/flow/tensors?step=&block=`: las matrices de un bloque. Con `tokens=true`, solo
  los tokens que entran (`x`) y los que salen (`out`).

Los valores viajan en base64 tal como se guardaron (float16; `write`, float32). Un valor no finito (una
red que diverge) es `null` en las respuestas y no cuenta para la escala. Un fichero dañado se avisa en
`notes` y no oculta los demás.

## 5. Coste medido

Medido el 22/12/2026 en la RTX 3060 Ti del PC del autor con DermaMNIST a 224 px, con los `seconds`
del evento `flow` (el tiempo que el propio código pasa capturando y escribiendo):

| Red | Precisión, lote | Fotos por época | Coste por época | De la época | Disco |
|---|---|---|---|---|---|
| ViT-Ti/16 | fp32, 128 | 5 o 6 | 0,23 a 0,33 s de 14,0 a 15,4 s | 1,7 % (mediana; máximo 2,2 %) | 0,15 MB por foto, 2 × 26 MB de matrices |
| ViT-B/16 | amp, 32 | 17 | 0,66 s de 49,1 s | 1,4 % | 0,6 MB por foto, 2 × 59 MB de matrices |

El entrenamiento no cambia: con la misma semilla, el AUC de validación con y sin captura coincide en
los seis decimales del registro en las cuatro épocas comparadas. Runs en
`logs/local/medmnist_derma/single/`: ViT-Ti `22122026_195256` (coste), `_193120` y `_193224` (con y sin
captura) y ViT-B `22122026_193833`.

## 6. La vista

En *Dentro del modelo*, *Cómo funciona* → **En 3D**, solo si el run tiene fotos. Se dibuja con
[three.js](https://github.com/mrdoob/three.js) (MIT), en un fichero aparte que solo se descarga al
abrirla.

- **Red entera** (`lib/net3d/figure.ts`, dónde va cada pieza; `network.ts`, el dibujo). Es la figura
  del artículo original de ViT con los valores del run. Arriba, el modelo en orden: imagen, parches,
  tokens, los bloques uno tras otro, el token de clase y la respuesta. Abajo, el bloque que se elija,
  abierto: tokens que entran, norma, cada cabeza de atención, dónde mira el token de clase, primera
  suma, norma, **todas** las neuronas y segunda suma. La línea clara es el camino residual.
- **El camino de la imagen.** Un recorrido de nueve paradas por esa figura (`stop=1…9`). Cada una
  acerca la cámara a su pieza, dice en palabras llanas qué hace y añade lo que se midió ahí para esa
  imagen y ese bloque: qué parte de la atención va al 10 % de parches más mirados y cuál es el primero,
  cuántas neuronas están activas o qué clase gana.
- «Ver el entrenamiento» pasa por todas las fotos sin mover la cámara. Al pulsar una cabeza se ve solo
  esa; al pulsar una neurona se la sigue durante todo el run; al pulsar un bloque se abre.
- **Lo que no se guardó se dibuja vacío y se dice**: los tokens solo existen para la primera imagen, en
  los pasos con matrices.
- **Un bloque por dentro** (`lib/net3d/block.ts`). Cada matriz con un cuadro por número y todas a la
  misma escala; los pesos, encima de la matriz que producen. Al señalar un cuadro salen su valor
  guardado, de qué cuenta sale y las filas y columnas que intervienen. `A × V` no se guarda: se calcula
  en el navegador con las dos matrices que sí.
- **Lo que no es literal**: el color, que satura en el percentil 99,7 del bloque (99,5 de la matriz en
  los tokens y en la vista de bloque), y las líneas, que solo son los 14 parches más mirados y las 14
  neuronas que más escriben. El token de clase del final es el que sale del último bloque, antes de la
  última normalización, que no se guarda.
- En la ficha de cada ViT del catálogo, la misma figura **sin valores** (`ModelView.block`): los tamaños
  salen de la red real con `scripts/build_model_sheets.py`.

Código: `lib/net3d/` no conoce React (`viewer.ts` es la puerta de entrada) y
`components/inside/Net3D.tsx` pide los datos y guarda el estado en la URL: `step`, `sample`, `stop`,
`block`, `head`, `op` (con él se ven las matrices del bloque; 0, todas) y `at`. La entrada de *Dentro del
modelo* es la [nube de imágenes](diseno_nube.md); esta vista, `?mode=net`.
