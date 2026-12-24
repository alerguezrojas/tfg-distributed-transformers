# Copias entre particiones

Si una imagen de test tiene una copia en train, acertarla es en parte memoria, y la métrica de test sale
mejor de lo debido. `paravit copies <dataset>` busca esas copias en los datos de esta máquina (CPU, sin
GPU), y la página de cada dataset enseña el resultado, que se guarda con `--save` en
[`src/explore/copies.json`](../../src/explore/copies.json).

```bash
uv run paravit.py copies medmnist_breast      # segundos
uv run paravit.py copies panda --save         # unos 3 minutos: lee las 10 616 biopsias enteras
```

## Resultados (24/12/2026)

| Dataset | Test | Con copia en train | Val con copia en train |
|---|---|---|---|
| PANDA | 1590 | 89 (5,6 %) | 97 (6,1 %) |
| BreastMNIST | 156 | 58 (37,2 %) | 30 (38,5 %) |
| DermaMNIST | 2005 | 28 (1,4 %) | 17 (1,7 %) |
| RetinaMNIST | 400 | 1 | 0 |
| ChestMNIST | 22 433 | 1 | 2 |
| PathMNIST | 7180 | 0 | 0 |

Son **mínimos**: la búsqueda solo ve la misma imagen o una toma casi igual.

**DermaMNIST tiene mucha más fuga que la de la tabla.** HAM10000 trae varias fotos de cada lesión, y la partición de
MedMNIST no las agrupa. Abhishek et al. (2025), con el identificador de lesión, encuentran 886 imágenes (641
lesiones) compartidas entre train y test, y 440 (332 lesiones) entre train y validación. Publican particiones
corregidas (DermaMNIST-C y DermaMNIST-E).

**ChestMNIST** tiene 206 grupos de copias, casi todos dentro de la misma partición.

**PANDA.** Todas las parejas claras son de Radboud y tienen la misma orientación: parecen cortes contiguos
de la misma biopsia. `train.csv` no trae el paciente, y por eso la partición, que es por biopsia, los separa.

## Cuánto cambia la métrica

Con las predicciones de test guardadas, sin reentrenar:

| | Todas | Sin las copias | Acierto en las copias | Acierto esperable |
|---|---|---|---|---|
| PANDA (media de 20 runs), QWK | 0,825 | 0,824 | 76,5 % | 66,5 % |
| BreastMNIST (1 run), AUC | 0,894 | 0,875 | 91,4 % | 81,6 % |
| DermaMNIST (1 run), AUC | 0,934 | 0,934 | 89,3 % | 76,3 % |

- **Acierto esperable:** en PANDA, el de las demás biopsias de Radboud con la misma mezcla de grados; en
  los otros dos, el del resto del test, sin igualar la mezcla de clases.
- **PANDA:** los modelos aciertan más las biopsias con copia, pero son 89 de 1590 y el QWK cambia entre −0,007 y
  +0,002 según el run. Las comparaciones entre modelos de [`panda.md`](panda.md) no dependen de ellas. La
  validación externa (SICAPv2 y Arvaniti) usa otras muestras.
- **DermaMNIST:** que el AUC no cambie no dice que la fuga sea inocua: siguen dentro las demás fotos de las mismas
  lesiones.
- **BreastMNIST:** la bajada queda dentro de lo que cambia el AUC al quitar otras 58 imágenes al azar
  (0,849 a 0,935). Con un test tan pequeño y más de un tercio repetido, sus cifras sirven de poco.

## Cómo se decide que es una copia

1. **Imágenes idénticas**, byte a byte: siempre.
2. **Casi idénticas:** se compara el detalle fino (el gris menos su media local), que no depende del brillo ni
   del color. Un umbral fijo no sirve, porque dos retinas distintas ya se parecen alrededor de un 0,9 por el encuadre. Se
   exige que la más parecida destaque frente a la décima (el cociente de Lowe, 2004).

| Regla | Similitud mínima | Cociente máximo | Diferencia media por píxel |
|---|---|---|---|
| MedMNIST (28 px) | 0,8 | 0,3 | 15 niveles |
| PANDA (biopsia recortada al tejido, 64 px) | 0,5 | 0,6 | no se mira: cambia la tinción |

**De dónde salen los umbrales.** En PANDA, del grado, que la búsqueda no usa: con un cociente por debajo de 0,6
coincide en casi el 100 % de las parejas, frente al 17 % que saldría por azar en Radboud; entre 0,7 y 0,8 baja al
80 %. En MedMNIST, de mirar parejas de cada tramo: en BreastMNIST
ninguna con similitud mayor que 0,8 tiene un cociente entre 0,3 y 1.

## Límites

- Es una cuenta prudente: en PANDA hay más parejas probables por encima del corte.
- En MedMNIST, a 28 px, no se distingue una copia de dos tomas seguidas del mismo paciente. Para la fuga da
  igual; para hablar de «repetidas», no.
- No ve otras fotos de la misma lesión o del mismo paciente si cambian de encuadre (DermaMNIST, arriba).
- Los grupos se encadenan: si A se parece a B y B a C, las tres cuentan juntas, aunque A y C se parezcan menos.
- Con once o más casi iguales (no idénticas) el décimo vecino también es copia, y el grupo no se detecta.
- No busca imágenes giradas. En PANDA se probó con las ocho orientaciones y no salió ninguna.
- BigEarthNet no está cubierto, y SICAPv2 y Arvaniti solo tienen test.

Abhishek, K., Jain, A. y Hamarneh, G. (2025). *Investigating the Quality of DermaMNIST and Fitzpatrick17k
Dermatological Image Datasets*. Scientific Data. [doi:10.1038/s41597-025-04382-5](https://doi.org/10.1038/s41597-025-04382-5)

Lowe, D. G. (2004). *Distinctive Image Features from Scale-Invariant Keypoints*. International Journal of
Computer Vision, 60(2), 91-110.
