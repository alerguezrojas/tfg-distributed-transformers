# Antes de entrenar: el mapa de un dataset

> Diseño del 26/12/2026. Está en la página de cada dataset y sirve para cualquiera del registro que tenga imágenes de
> entrenamiento, también los traídos de Hugging Face. Es la misma idea que [*Cómo aprende*](diseno_nube.md), con una red que
> todavía no se ha entrenado con esas imágenes.

## 1. Para qué

Entrenar cuesta horas. Una red de timm ya descargada, tal como viene, coloca las imágenes en menos de un minuto (14 s
DermaMNIST y 50 s PANDA en una RTX 3060 Ti; casi 3 minutos EuroSAT sin GPU), y con eso se sabe antes de empezar:

- **qué clases van a costar** y con cuál se mezclan;
- **qué imágenes conviene mirar**: etiquetas que pueden estar mal o casos difíciles;
- **si test se parece a val**, es decir, si la cifra de validación dirá algo de la de test;
- **qué acierto se tiene ya sin entrenar**: un entrenamiento que acaba por debajo todavía no mejora a copiar las vecinas (les
  pasa a varios runs cortos de DermaMNIST que sí estaban aprendiendo).

## 2. Qué se ve

- **Un punto por imagen**, con hasta 4 000 de train, 1 000 de val y 1 000 de test repartidas por igual. Color por clase, por
  partición o por cuántas vecinas son de su clase.
- **Una imagen elegida:** su foto, su etiqueta, su partición y su posición en ella (para encontrarla en el dataset), unida a sus
  10 más parecidas de train.
- **Acierto sin entrenar:** el de responder la clase que más hay entre las 10 vecinas, y al lado el de responder siempre la clase
  más común. Con varias etiquetas por imagen, cuántas comparten con sus vecinas frente al azar, solo en las que tienen alguna.
- **Clases más difíciles**, **imágenes que conviene mirar** y **si test se parece a val**.

## 3. Cómo se calcula (`src/analysis/dataset_map.py`)

De cada imagen se toma el vector que da la red antes de su última capa y se buscan sus 10 más parecidas **de train** (coseno, con
el vector entero y no con el dibujo). Una imagen de train no se cuenta a sí misma.

- **Clase difícil:** pocas vecinas de sus imágenes de val son de la clase (de test, si no hay val). La otra que se nombra es la que
  más hay, aunque sea la grande. Es con la que más se confunde después en 14 de 24 clases; la que más sobresale del azar lo es en
  11, y decir siempre la mayor, en 9. Una clase con menos de 5 imágenes miradas no sale, y la página lo dice.
- **Con varias etiquetas por imagen** cuentan las que se comparten. Dos imágenes sin ninguna cuentan como iguales en el dibujo (la
  leyenda lo dice), pero no en la cifra: en ChestMNIST, más de la mitad no tiene ninguna. No hay clases difíciles ni imágenes que mirar.
- **Imagen que mirar:** sus 10 vecinas son de *una misma* clase, y no la suya. Las más cercanas a ellas van primero.
- **Test distinto de val:** qué parte de test está más lejos de train que el 95 % de val. Si son iguales sale en torno al 5 %. Se
  avisa cuando pasa de tres desviaciones, contando con el azar de la muestra: con dos particiones iguales, simuladas, avisa sin
  motivo en 5 de cada 1 000 casos con 1 000 imágenes por partición, y en 23 con las 78 y 156 de BreastMNIST. Con tan pocas imágenes, que
  no avise tampoco prueba que sean iguales: la página dice que no se aprecia diferencia.

## 4. Cuánto acierta

`scripts/dataset_map_study.py`, con la ViT-S de siempre (`vit_small_patch16_224.augreg_in21k_ft_in1k`), frente a los runs ya
entrenados que guardaron sus respuestas (sin contar dos veces los repetidos que responden igual). Parte de las veces que esos runs **fallan** una imagen de val, según las vecinas que tenía
antes de entrenar:

| Dataset | Runs | Ninguna de su clase | Algunas | Todas | Lo que se mezcla antes y se confunde después |
|---|---|---|---|---|---|
| DermaMNIST | 37 | 87 % (52 imágenes) | 31 % | 0,4 % | 0,91 |
| PathMNIST | 15 | 17 % (16) | 3 % | 0 % | 0,70 |
| EuroSAT | 2 | 15 % (10) | 1 % | 0 % | 0,39 |
| PANDA | 63 | 60 % (98) | 32 % | (2 imágenes) | 0,64 |

Entre paréntesis, cuántas de las 1 000 imágenes miradas de val: en PathMNIST y EuroSAT son muy pocas. La última columna es la
correlación de rangos entre pares de clases. En EuroSAT los dos runs fallan menos del 1 %: casi no hay
confusiones que anticipar.

**Etiquetas malas.** Cambiando al azar el 3 % de las de train, qué parte de las imágenes señaladas eran de las cambiadas y cuántas
de las cambiadas encuentra:

| Dataset | Acierto sin entrenar | De las señaladas, cambiadas | De las cambiadas, encontradas |
|---|---|---|---|
| EuroSAT | 91 % | 88 % | 38 % |
| PathMNIST | 88 % | 82 % | 29 % |
| DermaMNIST | 73 % | 64 % | 24 % |
| RetinaMNIST | 52 % | 33 % | 7 % |
| BreastMNIST | 78 % | 30 % | 7 % |
| PANDA | 41 % | 10 % | 0 % |

Señala pocas y no las encuentra todas. Donde la red preentrenada apenas distingue las clases (PANDA) o hay pocas imágenes, la
lista sale casi vacía o con casos difíciles: es para mirar, no un veredicto. Pedir 9 de 10 vecinas encuentra más (39 % en
DermaMNIST), pero más de la mitad de las señaladas estarían bien.

**Test frente a val.** De los ocho datasets de la máquina, solo avisa en PathMNIST (10 % de test más lejos que casi todo val; en
los demás, entre el 5 y el 8 %). Es el único cuyo test se sabe que viene de otro centro, y allí la accuracy
[baja de 0,98 a 0,925](datasets/medmnist.md).

**No sirve para elegir la red.** Entre las redes entrenadas con DermaMNIST, el acierto sin entrenar va del 70 al 74 % y ordena
regular los resultados finales (correlación de rangos de 0,67), así que la página no compara redes.

## 5. Datos, API y límites

- `paravit map <dataset>` (`scripts/map_dataset.py`), o el botón *Mirar el dataset*. No entrena ni descarga nada y solo lee el
  dataset. Usa la GPU si está libre; la web no lo lanza si hay otro trabajo en ella.
- Se guarda el último de cada dataset en `jobs/maps/saved/<dataset>.npz` (entre 1 y 20 MB, con las miniaturas, para poder
  verlo sin las imágenes). Se puede borrar y volver a hacer. Si cambia el dataset, la página lo dice.
- `GET /api/datasets/{name}/map` (qué hay y si se puede hacer), `…/map/points`, `…/map/images/{i}` y `POST …/map`, con la
  guardia de Launch (`src/api/dataset_map.py`, `src/api/map_routes.py`, `src/jobs/maps.py`).
- Web: `components/dataset/BeforeTraining.tsx` y `Map3D.tsx`, sobre la escena de la nube (`lib/cloud3d/`). Estado en la URL:
  `map`, `only` e `image`.
- Las fotos salen con los colores de la imagen (se deshace la normalización de cada canal): sirven para juzgar una etiqueta.
- La red ve las imágenes a su tamaño de entrada (224 en casi todas): en PANDA, el mosaico entero reducido.
- Lee las particiones que da la configuración por omisión del dataset; otras, con `--set data.splits=…`.
- Las copias entre particiones se buscan aparte ([cómo](datasets/copias.md)).
