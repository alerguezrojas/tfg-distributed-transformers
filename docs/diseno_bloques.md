# Dónde se decide: qué sabe la red tras cada bloque

> Diseño del 24/12/2026. En *Dentro del modelo* → *Cómo funciona* → *Dónde se decide*, en los runs con `--monitor`
> entrenados desde la 1.20.0. Los anteriores no guardaron estos datos.

## 1. Qué contesta

- **En qué bloque queda decidida cada respuesta:** a partir de cuál la red ya daría la respuesta final y no la cambia.
- **Qué imágenes y qué clases necesitan toda la red**, y cuáles se resuelven pronto.
- **Si sobran bloques.** Cuando casi todo está decidido mucho antes del final, puede bastar una red menos profunda. Es una
  pista: se comprueba entrenándola.

## 2. Cómo se mide

Al final de cada época inspeccionada, en la misma pasada que da las predicciones del monitor (512 imágenes de validación):

1. **La respuesta leída antes de tiempo.** La salida de cada bloque pasa por la normalización, la agregación y la capa
   lineal finales de la propia red, como si los bloques siguientes no existieran. Es la técnica conocida como *logit
   lens*; en ViT la estudian Vilas et al. ([2023](https://arxiv.org/abs/2310.18969)).
2. **El orden de las imágenes.** De las 10 más parecidas a cada una, cuántas son de su clase, con la media de sus patches a
   la salida del bloque. Es la misma medida que la [nube](diseno_nube.md), que usa el vector que entra en la cabeza: en una
   red que clasifica con el token de clase, la cifra del último bloque no tiene por qué coincidir con la de la nube.

Una imagen queda **decidida en un bloque** si ahí ya sale la respuesta final y ningún bloque posterior la cambia. Con varias
etiquetas por imagen tienen que estar todas. Coincidir un momento por casualidad no cuenta.

### Por qué las dos

La capa final solo aprendió a leer el último bloque. Que lea mal uno intermedio no significa que ahí no haya información
([Belrose et al., 2023](https://arxiv.org/abs/2303.08112)). En estos tres runs, los vecinos mejoran poco a poco desde el
principio y la respuesta leída aparece de golpe en la segunda mitad:

| Run (mejor época) | Aciertos leídos tras el bloque 6 / 9 / 12 | Vecinos de su clase tras 1 / 6 / 12 |
|---|---|---|
| PathMNIST, ViT-S (`19122026_150823`) | 10 % / 46 % / 99 % | 59 % / 78 % / 95 % |
| DermaMNIST, ViT-B (`24122026_165629`) | 20 % / 48 % / 74 % | 24 % / 31 % / 40 % |
| PANDA, ViT-S (`24122026_172525`) | 16 % / 25 % / 54 % | 24 % / 28 % / 39 % |

(Leídos con sus pesos guardados, 512 imágenes de validación.)

### Lo que se decide tarde falla más

En un ViT-S entrenado con DermaMNIST (época 6, 512 imágenes), las que quedan decididas en el bloque 7 fallan el 7 %; en el 9, el 32 %; en el 11, el
45 %, y en el último, el 54 %. Es un solo run: sirve para saber qué imágenes mirar primero, no como medida de confianza.

### Límites

- La respuesta leída solo existe si todos los bloques tienen el ancho que lee la cabeza: ViT, DeiT, EVA, Mixer y parecidas. En
  Swin, ConvNeXt, ResNet o EfficientNet, y en las que añaden el token de clase al final (CaiT, XCiT), solo salen los vecinos.
  Los bloques de CaiT que solo devuelven ese token no se cuentan.
- Los vecinos necesitan saber dónde están los canales de cada bloque, y se deduce de que la imagen es cuadrada. Si no lo es, o
  si la red devuelve otra cosa (TNT), no se guardan.
- El monitor comprueba que leer el último bloque da las predicciones reales. Si no, no guarda la lectura.
- Una imagen puede salir decidida muy pronto porque la respuesta por omisión de la red coincide con la final. Por eso la
  página enseña también los aciertos de cada bloque.

## 3. Datos

En `epoch_<EEE>.npz` ([formato](inspeccion.md)): `depth_blocks`, `depth_probs` y `depth_near`. `depth_probs` se conserva en las
mismas épocas que los *embeddings* (`monitor.embeddings_every`) y el resto, en todas; se quitan con `monitor.depth: false`. De la
misma lectura salen las láminas de [*Bloque a bloque*](diseno_laminas.md). A un run ya terminado se le pueden añadir con sus
pesos, en una sola época ([cómo](inspeccion.md#completar-un-run-ya-terminado-paravit-inspect)). No se guardan los vecinos con
más de 2 000 imágenes ni la lectura con más de 4 millones de valores (bloques × imágenes × clases).

**Coste** (ViT-S en DermaMNIST, RTX 3060 Ti, AMP, tres épocas, 26/12/2026), con las láminas incluidas: la captura de cada época
pasa de 0,57 a 0,83 s, con épocas de 14 s. El fichero de una época pasa de 381 a 480 KB si conserva los datos pesados y de 25 a
52 KB si no, y `start.npz` ocupa 390 KB. La AUC de validación es la misma con y sin la lectura en las tres épocas. Eso es con
las 512 imágenes de siempre. El tiempo crece con el cuadrado de las imágenes y con los bloques: con el máximo de 2 000, una red
de 24 bloques y ancho 1 024 necesita unos 13 s de CPU por época.

## 4. Código

- `src/training/depth.py`: `DepthReader`, un *hook* por bloque mientras el monitor predice. Un fallo ahí no detiene nada: avisa
  una vez y deja de leer.
- `src/analysis/depth.py` (puro): el bloque de cada imagen y las curvas.
- `src/api/depth.py`: `GET /api/runs/{id}/depth`; la vista solo se ofrece si `RunDetail.has_depth`.
- `frontend/src/components/inside/DepthView.tsx` y `lib/depth.ts`. Estado en la URL: `epoch` y `layer`.
