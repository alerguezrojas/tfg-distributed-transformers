# En qué se apoya una respuesta (`paravit explain`)

Enseña qué partes de una imagen sostienen la respuesta del modelo. Se usa desde la web (*Errors* →
*Probar una imagen* → «Ver en qué se apoya la respuesta») o desde el terminal:

```bash
uv run paravit.py explain imagen.png --checkpoint checkpoints/local/.../best.pt \
    --config configs/medmnist_derma_local.yaml --out mapas/
```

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
que marca cada mapa, frente a tapar la misma forma en otro sitio, y en qué parte de las imágenes gana el
mapa. Un mapa sin información ganaría en torno a la mitad de las veces.

Puntos que baja la probabilidad: lo que marca el mapa / la misma forma en otro sitio (imágenes en que gana el mapa).

| Dataset | Red | Grad-CAM | HiResCAM | Oclusión |
|---|---|---|---|---|
| DermaMNIST | ViT-Ti | 6,9 / 3,4 (60 %) | 4,7 / 3,5 (40 %) | 15,8 / 2,4 (92 %) |
| DermaMNIST | ViT-S | 6,7 / 3,8 (54 %) | 4,3 / 4,7 (33 %) | 21,4 / 2,3 (96 %) |
| DermaMNIST | DeiT3-S | 10,9 / 6,9 (69 %) | 14,5 / 8,1 (71 %) | 19,9 / 3,9 (94 %) |
| DermaMNIST | Swin-T | 12,5 / 2,1 (75 %) | 12,5 / 1,9 (79 %) | 16,8 / 1,1 (100 %) |
| DermaMNIST | ConvNeXt-T | 19,5 / −1,0 (94 %) | 19,9 / −0,8 (90 %) | 20,8 / −0,3 (94 %) |
| DermaMNIST | ResNet50 | 4,8 / 0,2 (62 %) | 4,6 / 0,6 (67 %) | 12,2 / 1,0 (83 %) |
| PathMNIST | ViT-S | 13,7 / 11,1 (54 %) | 19,8 / 11,6 (69 %) | 33,0 / 8,2 (92 %) |
| PANDA | ViT-S | 26,6 / 7,5 (88 %) | 27,3 / 7,8 (92 %) | 33,8 / 4,6 (100 %) |
| PANDA | Swin-T | 25,5 / 4,4 (96 %) | 24,9 / 5,4 (96 %) | 38,3 / 5,2 (96 %) |
| PANDA | XCiT-S | 44,1 / 15,5 (79 %) | −0,8 / 13,8 (17 %) | 61,3 / 9,2 (100 %) |

- **La oclusión gana en todos los modelos.** Parte de esa ventaja es de esperar, porque el mapa se hace
  tapando y se mide tapando; lo que demuestra es que un barrido de 7 × 7 basta para encontrar lo que influye.
- **Grad-CAM depende de la red y del dataset.** Va bien en ConvNeXt, en Swin y en los modelos de PANDA; en los
  ViT-Ti y ViT-S de DermaMNIST y PathMNIST acierta poco más que al azar. HiResCAM (Draelos y Carin, 2020) no lo
  arregla: gana en unas redes y pierde en otras, y en XCiT señala lo contrario.
- **Prueba de cordura** (Adebayo et al., 2018): al barajar los pesos de la red, los mapas de los tres métodos
  dejan de parecerse a los originales (correlación de rangos entre −0,12 y 0,23). Es decir, dependen de lo
  aprendido, pero pasar esta prueba no basta para que señalen el sitio correcto. En ResNet50 los pesos barajados dan mapas planos y no se puede
  calcular en dos de los tres métodos.

Son 48 imágenes de validación por modelo (24 en PANDA), así que cada porcentaje tiene un margen de unos 14
puntos (20 en PANDA). Datos en
[`fidelidad_mapas.csv`](research/datos/fidelidad_mapas.csv); se repite con
`scripts/explanation_fidelity_study.py`.

**En la práctica:** los mapas Grad-CAM de la vista de muestras sirven para ver cómo cambia la atención del modelo
entre épocas; para saber en qué se apoya una respuesta, se usa la oclusión.

## Límites

- Dice qué usa el modelo, no si hace bien en usarlo ni si la zona es la lesión. No sirve para diagnosticar.
- Si el modelo decide con algo repartido por toda la imagen (el color, la textura) o repetido en varios
  sitios, tapar una parte cambia poco y ninguna destaca.
- El trozo tapado es un cuadrado liso que el modelo no ha visto al entrenar, y parte del cambio puede deberse
  a eso. La comparación con la misma forma en otro sitio descuenta ese efecto.
- La comprobación se hace solo con la clase predicha. En las tareas binarias, si la respuesta es «no», se
  explica el «no».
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
