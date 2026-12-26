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

**Durante el entrenamiento** la nube crece con cada época. Los ejes salen de la última, así que cada época nueva los cambia, y la
nube entera daba un salto: en una prueba con EuroSAT, los puntos se movían entre 0,8 y 1,6 veces el radio de la nube, casi todo
por el cambio de ejes. La página la gira (o la refleja) para dejarla lo más parecida posible a la que estaba en pantalla
(Procrustes ortogonal, `lib/cloud3d/turn.ts`), y lo que queda, de 0,3 a 0,1, es lo que aprendió la red. El giro no cambia las
distancias. El relieve de errores hace lo mismo con su mapa.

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

## 5. Una imagen propia

Se elige una imagen cualquiera y aparece en la nube, unida a sus 10 más parecidas. Contesta a dos preguntas: entre cuáles la pone
la red y **si se parece a algo que conoce**. La segunda hace falta porque una red responde siempre con una de sus clases, y a veces
muy segura: la de EuroSAT (imágenes de satélite) dice que una foto de piel es «SeaLake» con un 80 %.

- **Cómo se mide.** La distancia media a sus 10 más cercanas, con el vector completo, frente a la de cada imagen seguida a las
  suyas ([Sun et al., 2022](https://arxiv.org/abs/2204.06507)). Si es mayor que la del 99 % de ellas, sale el aviso.
- **Solo en la época de los pesos** que guardó el run. La página va a esa época. Con el run en marcha, cada época nueva cambia los
  ejes de la nube: el punto se quita y hay que volver a colocarla.
- **No se guarda** nada de la imagen, que se clasifica en la CPU como en
  [*Probar una imagen*](web_v2.md#probar-una-imagen) (unos 4 s con ViT-S).

**Probado el 26/12/2026** con dos redes entrenadas en EuroSAT y 512 imágenes seguidas. Parte de las imágenes con aviso:

| Imágenes | ViT-S | ConvNeXt-T |
|---|---|---|
| EuroSAT, que la red no había visto | 1 % | 1 % |
| Piel (DermaMNIST) | 100 % | 99 % |
| Retina (RetinaMNIST) | 100 % | 100 % |
| Radiografías (ChestMNIST) | 100 % | 100 % |
| Tejido (PathMNIST) | 91 % | 67 % |
| Ruido | 100 % | 90 % |
| Un color liso | 74 % | 0 % |

**Que no salga el aviso no prueba nada**: con ConvNeXt no sale nunca ante un color liso. La página lo dice. Y que salga no
prueba que la respuesta esté mal: también salta con imágenes del mismo tipo tomadas o procesadas de otra forma (en una prueba
orientativa con 48 recortes de satélite de otra fuente, en cerca de la mitad). Con menos de 100 imágenes seguidas salta más a menudo sin motivo: con 50, en una de cada 50.

![Una foto de piel en la nube de una red entrenada con imágenes de satélite](img/web/imagen_propia.png)

Código: `newcomer` en `src/analysis/cloud.py`, `place_image` en `src/api/cloud.py` (`POST /api/runs/{id}/classify?place=true`),
`scripts/predict.py --vectors` y `components/inside/OwnImage.tsx`.
