# En qué se apoya una respuesta (`paravit explain`)

Enseña qué partes de una imagen sostienen la respuesta del modelo. Se usa desde la web (*Errors* →
*Probar una imagen* → «Ver en qué se apoya la respuesta») o desde el terminal:

```bash
uv run paravit.py explain imagen.png --checkpoint checkpoints/local/.../best.pt \
    --config configs/medmnist_derma_local.yaml --out mapas/
```

En la web también se puede pedir para cada **muestra del monitor** (*Errores* → *Muestras* → abrir una), que es donde
están los fallos del modelo. En el terminal:

```bash
uv run python scripts/predict.py --config configs/train_panda.yaml --checkpoint checkpoints/.../best.pt \
    --monitor-set logs/.../inspect_RUN --sample 12 --explain mapas/
```

La imagen se lee otra vez de la validación, así que el dataset tiene que estar en esta máquina, y se comprueba con la
etiqueta y la miniatura guardadas que es la misma: si la partición ha cambiado, da un error en vez de explicar otra. De
una muestra no se guarda la imagen coloreada, solo `explain.json`. Responden los pesos guardados (`best.pt`), que
pueden ser de otra época que la que enseña la página; por eso su respuesta se dice aparte.

En `mapas/` quedan una imagen coloreada por cada entrada y `explain.json`, con lo que cambia cada clase
al tapar cada parte.

## Cómo funciona

1. La imagen se divide en 7 × 7 partes. En los mosaicos (PANDA), cada parte es una tesela o un cuarto de
   tesela, para no mezclar dos trozos de tejido.
2. Se tapa cada parte con el color medio de la imagen y se vuelve a preguntar al modelo (oclusión; Zeiler y
   Fergus, 2014).
3. Lo que baja la probabilidad de la clase es lo que esa parte la sostenía. Naranja: baja al taparla.
   Azul: sube.

Vale para cualquier red, sin tocar su interior, y una sola pasada por las partes da el mapa de todas las
clases.

## La comprobación

Un mapa siempre tiene una parte más intensa, aunque el modelo no mire a ningún sitio en concreto. Por eso
cada mapa lleva una prueba: se tapa a la vez el 20 % que más influye y, aparte, la misma forma en otros cuatro
sitios.

- **La respuesta se apoya en esas partes** si la probabilidad baja al menos 5 puntos y al menos el doble que
  al tapar los otros sitios.
- En otro caso se dice que **ninguna parte destaca**, y el mapa no debe interpretarse.

Si el mapa pasa la prueba usa toda la escala de color, aunque cada parte por sí sola cambie poco: con una
respuesta al 100 %, tapar una parte mueve décimas y taparlas juntas, decenas de puntos. Si no la pasa, el
color completo se reserva a cambios de 10 puntos o más, para que un mapa que no señala nada no lo parezca.

## Por qué no Grad-CAM

El monitor guarda mapas Grad-CAM (`--monitor`) porque cuestan muy poco durante el entrenamiento. Antes de usarlos
para explicar una respuesta se midió si señalan lo que el modelo usa: cuánto baja la probabilidad al tapar el 20 %
de la imagen que marca cada mapa. La referencia es un **disco en el centro**, que no mira ni la imagen ni la red: un
mapa que no lo supera no aporta nada.

Puntos que baja la probabilidad y, entre paréntesis, imágenes en que baja más que al tapar la misma forma en otro
sitio:

| Dataset | Red | Grad-CAM | HiResCAM | Oclusión | Disco central |
|---|---|---|---|---|---|
| DermaMNIST | ViT-Ti | 6,9 (67 %) | 4,7 (46 %) | 15,8 (92 %) | 11,4 (62 %) |
| DermaMNIST | ViT-S | 6,7 (56 %) | 4,3 (48 %) | 21,4 (94 %) | 10,5 (62 %) |
| DermaMNIST | DeiT3-S | 10,9 (60 %) | 14,5 (73 %) | 19,9 (96 %) | 14,5 (69 %) |
| DermaMNIST | Swin-T | 12,5 (83 %) | 12,5 (75 %) | 16,8 (100 %) | 12,1 (69 %) |
| DermaMNIST | ConvNeXt-T | 19,5 (94 %) | 19,9 (88 %) | 20,8 (96 %) | 13,9 (75 %) |
| DermaMNIST | ResNet50 | 4,8 (65 %) | 4,6 (56 %) | 12,2 (90 %) | 3,0 (58 %) |
| PathMNIST | ViT-S | 13,7 (56 %) | 19,8 (69 %) | 33,0 (92 %) | 2,6 (19 %) |
| PANDA | ViT-S | 26,6 (83 %) | 27,3 (92 %) | 33,8 (96 %) | 0,3 (46 %) |
| PANDA | Swin-T | 25,5 (96 %) | 24,9 (96 %) | 38,3 (96 %) | 9,6 (54 %) |
| PANDA | XCiT-S | 44,1 (79 %) | −0,8 (12 %) | 61,3 (100 %) | 8,5 (17 %) |

- **La oclusión es la que más baja la probabilidad en todos**, siempre por encima del disco. Parte de esa ventaja
  es de esperar, porque el mapa se hace tapando y se mide tapando; lo que demuestra es que un barrido de 7 × 7 basta
  para encontrar lo que influye. En ConvNeXt, Grad-CAM se le acerca mucho.
- **Grad-CAM depende de la red y del dataset.** En los tres ViT de DermaMNIST (ViT-Ti, ViT-S y DeiT3-S) señala peor
  que el disco, y en Swin-T, igual. Lo supera en ConvNeXt, ResNet50, PathMNIST y PANDA. En DermaMNIST la lesión suele
  estar en el centro, y por eso el disco acierta tanto.
- **HiResCAM** (Draelos y Carin, 2020) no lo arregla: tampoco supera al disco en ViT-Ti y ViT-S de DermaMNIST, y en
  XCiT no señala nada.
- **Prueba de cordura** (Adebayo et al., 2018): al barajar los pesos de la red, los tres métodos dan mapas que no se
  parecen a los originales (correlación de rangos entre −0,12 y 0,23). Dependen de lo
  aprendido, pero pasar esta prueba no basta para que señalen el sitio correcto. En ResNet50 los pesos barajados dan
  mapas planos en dos de los tres métodos y no se puede calcular.

Son 48 imágenes de validación por modelo (24 en PANDA), así que cada porcentaje tiene un margen de unos 14
puntos (20 en PANDA). Datos en
[`fidelidad_mapas.csv`](research/datos/fidelidad_mapas.csv); se repite con
`scripts/explanation_fidelity_study.py`.

**En la práctica:** los mapas Grad-CAM de la vista de muestras sirven para ver cómo cambia la atención del modelo
entre épocas; para saber en qué se apoya una respuesta, se usa la oclusión. La web lo dice donde enseña un Grad-CAM.

## Límites

- Dice qué usa el modelo, no si hace bien en usarlo ni si la zona es la lesión. No sirve para diagnosticar.
- Si el modelo decide con algo repartido por toda la imagen (el color, la textura) o repetido en varios
  sitios, tapar una parte cambia poco y ninguna destaca.
- El trozo tapado es un cuadrado liso que el modelo no ha visto al entrenar, y parte del cambio puede deberse
  a eso. La comparación con la misma forma en otro sitio descuenta ese efecto.
- La comprobación se hace solo con la clase más probable. En las tareas binarias, si la respuesta es «no», se
  explica el «no». En las multietiqueta, si ninguna clase supera el umbral, se dice y se explica la más probable.
- Un solo checkpoint: no explica conjuntos.

## Cuánto tarda

Con 7 × 7 partes son 55 pasadas de la red (70 en un mosaico de 16 teselas, con 8 × 8). En la CPU del PC del proyecto, unas 50 pasadas: 1 s con ViT-Ti a 224 px, 8 s con ViT-S a
512, 27 s con ViT-B a 512 y 160 s con ViT-B a 1024. La web usa siempre la CPU y se da un máximo de 90 s: si el mapa
fino no cabe usa uno más grueso (5 × 5 o 4 × 4) y, si tampoco, lo dice. En el terminal no hay límite, usa la GPU si la
hay y `--grid` elige las partes.

## Referencias

- Zeiler y Fergus (2014), *Visualizing and Understanding Convolutional Networks*, ECCV.
- Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV.
- Adebayo et al. (2018), *Sanity Checks for Saliency Maps*, NeurIPS.
- Draelos y Carin (2020), *Use HiResCAM instead of Grad-CAM for faithful explanations of convolutional neural
  networks*, arXiv:2011.08891.
