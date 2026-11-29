# SICAPv2 (validación externa de PANDA)

Parches de histología de próstata de 155 portaobjetos con el **Gleason primario y secundario de
cada portaobjetos**. No se entrena con él: sirve para medir cómo generalizan a otro centro, otro
escáner y otras etiquetas los modelos entrenados en [PANDA](panda.md). Tarea y clases idénticas a
las de PANDA (multiclase ordinal, ISUP 0-5, 3 canales).

> Silva-Rodríguez, J., Colomer, A., Sales, M. A., Molina, R., Naranjo, V. *Going deeper through the
> Gleason scoring scale: An automatic end-to-end system for histology prostate grading and
> cribriform pattern detection*. Computer Methods and Programs in Biomedicine 195, 105637 (2020).
> <https://doi.org/10.1016/j.cmpb.2020.105637>. Datos: <https://data.mendeley.com/datasets/9xxm58dvs3>.

**Licencia:** CC BY 4.0 (citar el artículo). A diferencia de PANDA (CC BY-NC-SA), no restringe el
uso comercial.

## Formato original

`SICAPv2/images/` (18.783 JPG de 512 × 512 px), `masks/` (PNG: 0 no canceroso, 1 GG3, 2 GG4, 3 GG5),
`partition/` (particiones por paciente, Train/Test y 4 pliegues de validación) y `wsi_labels.xlsx`
(`slide_id`, `patient_id`, `Gleason_primary`, `Gleason_secondary`). Verificado sobre los ficheros
descargados (29/11/2026): 155 portaobjetos con parches y 95 pacientes distintos en `wsi_labels.xlsx`
(otras fuentes hablan de 182 WSI); 36 portaobjetos con Gleason 0+0 (benignos). Los parches son de
las regiones anotadas con más del 20 % de tejido, a "10X" y con un 50 % de solape; el nombre
(`<slide>_Block_Region_<r>_<y>_<x>_xini_<X>_yini_<Y>`) da la posición del parche en el portaobjetos,
con `xini`/`yini` en píxeles del escaneo a 40x (el salto entre parches contiguos es 1.024 = 256 px
a 10x).

## Escala física

| | µm/px | Fuente |
|---|---|---|
| PANDA, nivel 0 | ~0,49 (Radboud) y ~0,45 (Karolinska) | etiqueta `XResolution` de dos TIFF reales ([research/panda.md](../research/panda.md)) |
| PANDA, nivel 1 (el de los mosaicos) | **~1,88** (4 × 0,47) | derivado; un tile de 256 px abarca ~0,48 mm |
| SICAPv2, parches "10X" | **~0,92** (4 × 0,23) | derivado: escáner Ventana iScan Coreo a 40x, 0,23 µm/px según la ficha del fabricante; el parche es la reducción ×4 |

**No verificado:** el artículo de SICAPv2 no se pudo abrir y la página de Mendeley no da el tamaño
de píxel; el 0,23 µm/px es el dato del fabricante para el escáner (citado por terceros) y el ×4 sale
de decir "10X" y de las coordenadas a 40x. Si el valor real fuese 0,25 µm/px, el factor cambiaría un
8 %. El factor de reescalado es **0,49**: un parche de 512 px pasa a ~251 px, casi exactamente un
tile de PANDA.

## Preparación

```bash
uv run python scripts/prepare_sicapv2.py --root /media/alejandro/SSD/datasets/sicapv2 --workers 4
```

Por cada portaobjetos se **recompone el lienzo** pegando sus parches en su posición (los huecos de
los parches no publicados quedan blancos, como el cristal), se reescala a la escala de PANDA y se
aplica `src.data.wsi.make_mosaic`: los 36 tiles de 256 px con más tejido (los más oscuros) en una
rejilla 6 × 6 de 1536 px, JPEG calidad 95; el modelo los reescala con `data.image_size` (768 en
`configs/eval_sicapv2.yaml`). `--n-tiles 16` genera mosaicos 4 × 4 de 1024 px para los modelos de
16 tiles (`mosaics_16x256/`). Idempotente; 155 mosaicos en 30 s.

Salidas en `<root>`: `mosaics_36x256/<slide>.jpg`, `train.csv` (`image_id`, `data_provider` =
`sicapv2`, `isup_grade`, `gleason_score` y además `patient_id` y `partition`, la partición oficial
Train/Test del portaobjetos) y `splits.csv` con todos en `test`.

**ISUP desde el Gleason:** 0+0 = 0; suma ≤ 6 = 1; 3+4 = 2; 4+3 = 3; suma 8 (4+4, 3+5, 5+3) = 4;
suma ≥ 9 = 5 (`gleason_to_isup`). Distribución de los 155 mosaicos: ISUP 0: 36 · 1: 14 · 2: 22 ·
3: 23 · 4: 18 · 5: 42. Tejido medio del mosaico: 53 % (36 tiles) y 72 % (16 tiles).

## Lector y configuración

`src/data/sicapv2.py` registra `sicapv2` con el lector de PANDA (`external_spec`): mismas clases,
mismo reescalado y normalización. Claves de `data:`: `root` (con `train.csv` y `splits.csv`),
`mosaics` (`mosaics_36x256`), `splits`, `image_size`. Ruta por perfil de máquina
(`data_roots.sicapv2` en `configs/machines/local.yaml`).

```bash
uv run python scripts/eval.py --checkpoint <run de PANDA>/best.pt --config configs/eval_sicapv2.yaml \
    --split test --tta 8 --save-predictions logs/local/sicapv2/preds.npz
```

## Limitaciones

- **Son regiones, no la biopsia entera:** los parches cubren las zonas anotadas con tejido y el
  Gleason es el del portaobjetos. El mosaico de 36 tiles ve solo parte de lo que vio el patólogo.
- Las etiquetas son de portaobjetos (puede haber varias biopsias), no de biopsia como en PANDA, y
  hay varios portaobjetos por paciente (95 pacientes): no son 155 casos independientes.
- Un único centro: mide la generalización a otro escáner y otra tinción, no la variabilidad entre
  centros.
- La escala es derivada (arriba) y los parches traen un fondo azulado y bordes que PANDA no tiene.
- 155 muestras: los intervalos de confianza son anchos.

## Resultados propios (29/11/2026)

Swin-T de PANDA (16 tiles a 512 px, pérdida ordinal, semilla 44, run `23112026_153627`; QWK 0,809
en el test de PANDA sin TTA), TTA × 8, mosaicos 4 × 4 (`mosaics_16x256`, `--set data.mosaics=
mosaics_16x256 --set data.image_size=512 --set model.img_size=512`). Los 155 portaobjetos:

| QWK | Exactitud | AUC macro | AUC ISUP ≥ 1 | AUC ISUP ≥ 2 | AUC ISUP ≥ 4 |
|---|---|---|---|---|---|
| **0,862** | 0,574 | 0,856 | 0,999 | 0,938 | 0,928 |

Predicciones (fuera del repo, en el SSD local):
`/media/alejandro/SSD/paravit-checkpoints/external/sicapv2/swin_t16_blank_all.npz`.

Una sola semilla y un solo modelo: es una primera comprobación del *pipeline*, no una cifra para
publicar. Los grados intermedios (2-4) son los peor clasificados (F1 0,16-0,32).

## Modelos de 36 tiles y conjunto de tres (29/11/2026)

Los tres modelos del conjunto de PANDA de la semilla 42 (ViT-B a 768 px, ViT-B a 1024 px y Swin-T a
1024 px, todos con 36 tiles de 256 px; ver [panda.md](panda.md)), TTA × 8, mosaicos `mosaics_36x256`.
El conjunto (media de probabilidades) se eligió en la validación de PANDA, no aquí.

| Modelo | QWK | Exactitud | ±1 grado | AUC ISUP ≥ 1 |
|---|---|---|---|---|
| Swin-T, 16 tiles a 512 px (referencia anterior) | 0,862 | 0,574 | 0,877 | 0,999 |
| ViT-B, 36 tiles a 768 px | 0,873 | 0,561 | 0,910 | 0,998 |
| ViT-B, 36 tiles a 1024 px | 0,850 | 0,619 | 0,929 | 0,990 |
| Swin-T, 36 tiles a 1024 px | 0,869 | 0,632 | 0,910 | 0,998 |
| **Conjunto de los tres** | **0,916** | **0,665** | **0,942** | 0,997 |

El conjunto mejora en 0,054 al Swin-T de 16 tiles (bootstrap pareado, 95 %: −0,004 a 0,114) y en
0,047 al Swin-T de 36 tiles (−0,009 a 0,117): con 155 portaobjetos los intervalos rozan el cero, así
que la mejora es probable pero no está demostrada. Una semilla por modelo.

Predicciones (fuera del repo, en el disco de checkpoints):
`external/sicapv2/{vitb36_s42,vitb36_1024_s42,swin36_1024_s42}_blank_all.npz`.
