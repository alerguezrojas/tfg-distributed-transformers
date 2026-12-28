# Bloque a bloque: la red como láminas

> Diseño del 26/12/2026, a petición del autor: vistas en 3D que sirvan para cualquier entrenamiento. En *Dentro del modelo* →
> *Cómo aprende* → *Bloque a bloque*, en los runs con `--monitor`.

## 1. Qué contesta

- **En qué bloques se separan las clases.** La [nube](diseno_nube.md) solo enseña la salida de la red.
- **Qué bloques cambia el entrenamiento y cuáles deja como venían.** Si los primeros apenas cambian, congelarlos es una opción
  que probar: se ahorra su *backward*. Es una pista y se comprueba entrenando.

## 2. Qué se ve

- **Una lámina por bloque**, de la entrada a la salida, con las mismas 512 imágenes de validación en cada una.
- **Una línea por clase**, que une su centro de lámina en lámina. Donde las líneas se abren, el bloque separa las clases. Solo
  la tienen las clases con tres imágenes o más.
- **La luz de cada lámina** es cuánto ha cambiado ese bloque desde antes de entrenar.
- **La tabla** da las dos cifras de cada bloque. Al pulsar uno se ve su lámina de frente.
- El reproductor, los colores y seguir una imagen son los de la nube. La primera posición es **antes de entrenar**.

## 3. Cómo se calcula (`src/analysis/sheets.py`)

- **Vector de cada imagen en un bloque:** la media de sus patches a la salida del bloque, como en
  [*Dónde se decide*](diseno_bloques.md).
- **El plano** es propio de cada bloque y época: las dos direcciones en las que más se diferencian ahí las imágenes, a la misma
  escala media. Así se puede guardar en cada época sin guardar los vectores, que serían decenas de MB. A cambio, **las
  distancias valen dentro de una lámina, no de una a otra**.
- **Cada plano se gira, sin deformarlo,** hacia el del mismo bloque en la época anterior y, con la mitad de peso, hacia el
  del bloque siguiente. Una época nueva no mueve las anteriores.
- **Vecinos de su clase:** la medida de la nube, con el vector completo y no con el dibujo.
- **Cambio:** 1 − CKA lineal ([Kornblith et al., 2019](https://arxiv.org/abs/1905.00414)) entre el orden de las imágenes en esa
  época y el de antes de entrenar. No depende del giro ni de la escala. Por debajo del 10 % la página lo da por casi nulo.

Lo que cambian los **pesos** no sirve para esto: refleja sobre todo el *learning rate* de cada bloque, que crece hacia la
salida (LLRD). El CKA mide lo que sale del bloque.

## 4. Qué se ha visto

| Run (última época) | Vecinos de su clase en el último bloque, antes → después | Azar | Bloques que cambian menos del 10 % |
|---|---|---|---|
| EuroSAT, ViT-S (`26122026_102848`) | 68 % → 96 % | 10 % | los 8 primeros de 12 |
| EuroSAT, ConvNeXt-T (`26122026_103249`) | 66 % → 98 % | 10 % | los 12 primeros de 18 |
| PANDA, ViT-S (`24122026_172525`) | 23 % → 39 % | 17 % | los 7 primeros de 12 |
| BigEarthNet, ViT-S (`24122026_170159`), etiquetas en común | 35 % → 44 % | 17 % | los 8 primeros de 12 |

- Antes de entrenar, los bloques del medio ordenan mejor que el último (en EuroSAT con ViT-S, 77 % en el 6 y 68 % en el 12):
  los últimos vienen hechos para las clases de ImageNet. Son los que el entrenamiento cambia.
- En PANDA, la red preentrenada no ordena mejor con la profundidad (24 % en el primero y 23 % en el último). Eso lo pone el
  entrenamiento.

Son cuatro runs de pocas épocas y con LLRD, que frena a los primeros bloques a propósito: no prueban que congelarlos no cueste
acierto.

## 5. Datos, API y límites

- En `epoch_<EEE>.npz`: `depth_plane`, `depth_kept`, `depth_near` y `depth_same`, **en todas las épocas** (ocupan poco). En
  `start.npz`, lo mismo de la red antes de su primer paso ([formato](inspeccion.md#directorio-de-inspección)).
- El coste está medido junto al de la lectura por bloques ([*Dónde se decide*, §3](diseno_bloques.md#3-datos)): 0,26 s por época.
- `GET /api/runs/{id}/sheets` (`src/api/sheets.py`): hasta 40 épocas y 24 bloques, repartidos por igual, siempre con el primero y
  el último. La vista se ofrece si `RunDetail.has_sheets`.
- Web: `components/inside/Sheets3D.tsx` y `lib/sheets3d/`. Lo común a las tres vistas está en `components/inside/film.tsx`. Estado
  en la URL: `epoch`, `pos`, `by`, `only` y `layer`.
- En los runs anteriores al 26/12/2026 hace falta [`paravit inspect`](inspeccion.md#completar-un-run-ya-terminado-paravit-inspect):
  da una sola época y la de antes de entrenar, si los pesos preentrenados están en la máquina.
- Sin foto de antes de entrenar no se sabe cuánto ha cambiado cada bloque, y la página lo dice.
- Vale para las redes de las que el monitor sabe leer los bloques (ViT, Swin, ConvNeXt, ResNet, EfficientNet…). Las
  excepciones, en [*Dónde se decide*](diseno_bloques.md#límites).
