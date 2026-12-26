# Cómo aprende: las imágenes como una nube que se mueve

> Diseño del 24/12/2026, a petición del autor: ver el entrenamiento en 3D de una forma que sirva para algo.
> Es la entrada de *Dentro del modelo* en los runs con `--monitor`. Con las mismas imágenes hay otras dos vistas:
> [bloque a bloque](diseno_laminas.md) y [relieve de errores](diseno_relieve.md).

## 1. Por qué no basta con la red en 3D

La [red en 3D](diseno_red3d.md) enseña qué hace un ViT con una imagen. Como película del entrenamiento dice
poco: los modelos parten de pesos preentrenados y su atención apenas cambia. En los dos runs con fotos de
principio a fin (DermaMNIST, ViT-Ti `22122026_195256` y ViT-B `22122026_193833`, cuatro imágenes cada uno),
la correlación entre el mapa de atención de antes y el de después, con la media de las cabezas y de las cuatro
imágenes, va de 0,93 a 1,00 y de 0,86 a 1,00 según el bloque. Cabeza a cabeza cambia algo más en los últimos
(en el último de ViT-B baja a 0,58 de media; en uno de ViT-Ti, a 0,84), que sigue siendo poco para una película.

Lo que sí cambia es cómo ordena el modelo las imágenes. Cada una es un vector (la entrada de la última capa
lineal) y el monitor ya lo guarda para 512 imágenes fijas de validación. Vale para cualquier red.

## 2. Qué se ve

- **Un punto por imagen.** Cuanto más se parecen dos para el modelo, más cerca están. «Ver el
  entrenamiento» las lleva de una época a la siguiente.
- **Color:** clase real, predicha o acierto. Si las clases son grados de una escala (PANDA), los colores van de
  un extremo al otro. Al pulsar una fila de la leyenda se destacan sus imágenes. Con varias etiquetas por
  imagen (BigEarthNet) se ve una clase cada vez.
- **Seguir una imagen:** al pulsarla salen su foto, su clase, la predicha y su camino por las épocas, con un
  enlace a su ficha en *Errores* → *Muestras*.
- **Vecinos de su clase:** la cifra que resume la nube (§3), con su curva y su valor al azar.
- **Clases que más se mezclan:** las que tienen más vecinos de otra de los que habría al azar, por la diferencia.
  Sin restar el azar, en un dataset desequilibrado la clase grande saldría mezclada con todas.
- **Entre imágenes de otras clases:** las que tienen como mucho un vecino de la suya, primero las más constantes.
  Pueden ser casos difíciles, etiquetas dudosas o clases con pocas imágenes: es una lista para mirar, no un
  veredicto. En las primeras épocas salen muchas.

## 3. Cómo se calcula (`src/analysis/cloud.py`)

- **Ejes comunes.** Los tres componentes principales de la **última** época, los mismos para todas; cada época
  se centra en su media. Así un punto se puede seguir. Estos ejes favorecen a la última época por
  construcción: que las primeras se vean más mezcladas no prueba nada por sí solo.
- **La prueba es la cifra de los vecinos**, que se mide con el vector completo y no con el dibujo: de las 10
  imágenes más cercanas a cada una, qué parte es de su clase, promediada por clases. Con varias etiquetas, las
  que comparten entre las que suman (Jaccard), promediado por imágenes. El valor al azar sale de las mismas
  imágenes.
- El panel dice qué parte de las diferencias recogen los tres ejes en cada época.

| Run | Primera época | Última | Al azar |
|---|---|---|---|
| PANDA, HistoEncoder-S (`15122026_161225`) | 35 % | 62 % | 17 % |
| PANDA, XCiT-S (`16122026_013502`) | 30 % | 59 % | 17 % |
| DermaMNIST, ViT-Ti (`22122026_195256`) | 27 % | 37 % | 14 % |
| BreastMNIST, ViT-Ti (`30112026_144429`) | 56 % | 76 % | 49 % |
| BigEarthNet, ViT-S (`30112026_182719`), etiquetas en común | 37 % | 47 % | 17 % |

En PANDA, las clases que más se mezclan son grados contiguos (ISUP 4 con 3, 2 con 1).

## 4. Datos, API y límites

- Usa los *embeddings* de `epoch_<EEE>.npz` ([formato](inspeccion.md)); no se guarda nada nuevo. Con
  `monitor.embeddings_every: 5` (por omisión) la nube tiene la primera época, una de cada cinco, la mejor y la
  última; con `1`, todas.
- `GET /api/runs/{id}/cloud` (`src/api/cloud.py`): por época, posiciones y vecinos (float32 en base64), clase
  predicha, acierto y clases mezcladas. Hasta 60 épocas y 2 000 imágenes, repartidas por igual. Una época con
  valores no finitos se deja fuera y se dice.
- Web: `components/inside/Cloud3D.tsx`, `components/inside/film.tsx` (lo común a las tres vistas: reproductor, leyenda, imagen
  seguida) y `lib/cloud3d/` (`data.ts`, sin three.js; `scene.ts`, el dibujo, sobre el `Stage` de la red en 3D). Estado en la URL: `epoch`, `pos`, `by` y `only`.
- La nube empieza **antes de entrenar** en los runs desde el 26/12/2026 (`start.npz`). En los anteriores empieza en la época 1,
  ya entrenada; `paravit inspect` puede añadir la foto de antes si los pesos preentrenados están en la máquina. La tabla del §3 es
  de runs sin ella.
