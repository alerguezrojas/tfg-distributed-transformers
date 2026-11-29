# Arvaniti / TMA de Zúrich (validación externa de PANDA)

Cilindros (*spots*) de cinco *tissue microarrays* (TMA) de próstata teñidos con H&E, con máscaras
de patrón de Gleason a nivel de píxel. No se entrena con él: valida los modelos entrenados en
[PANDA](panda.md) con otro centro, otro escáner y otras etiquetas. Misma tarea que PANDA
(ISUP 0-5, 3 canales).

> Arvaniti, E., Fricker, K. S., Moret, M., et al. *Automated Gleason grading of prostate cancer
> tissue microarrays via deep learning*. Scientific Reports 8, 12054 (2018).
> <https://doi.org/10.1038/s41598-018-30535-1>. Datos: Harvard Dataverse,
> <https://doi.org/10.7910/DVN/OCYCMP>.

**Licencia:** CC0 1.0 (dominio público).

## Formato original

12 carpetas `ZT<tma>_<n>_<A|B|C>/` con 886 JPG de **3100 × 3100 px**, `Gleason_masks_train/` (641
máscaras PNG de los TMA 76, 111, 199 y 204), `Gleason_masks_test_pathologist1/` y `..._pathologist2/`
(245 máscaras cada una, del TMA 80, anotadas por dos uropatólogos). Los tar traen además ficheros
`._mask_*` de macOS (4 + 2 + 2) que no son máscaras; el script lee cada máscara por el nombre exacto
del cilindro, así que nunca los toca. Descarga: `download.sh` junto a los
datos (15 ficheros, 2,6 GB). Las 886 imágenes tienen máscara. El artículo usa los TMA 111, 199 y 204
para entrenar, el 76 para validar y el 80 (245 pacientes) para test.

Las máscaras son PNG con paleta (índices 0-4). Leída la paleta de los ficheros: 0 = verde
(benigno), 1 = azul (GP3), 2 = amarillo (GP4), 3 = rojo (GP5) y 4 = blanco (fuera del tejido
anotado), coherente con la leyenda de la Figura 1 del artículo (azul GP3, amarillo GP4, rojo GP5).
El artículo no da los índices: la correspondencia es lectura nuestra de la paleta.

## Escala física

Los TMA se digitalizaron "a 40x (0,23 µm por píxel)" con un Hamamatsu NanoZoomer-XR y "la resolución
original de cada cilindro era 3100 × 3100 píxeles" (Arvaniti et al. 2018): cada cilindro mide unos
0,71 mm. PANDA nivel 1 son ~1,88 µm/px ([sicapv2.md](sicapv2.md#escala-física)), así que el factor
es 0,23 / 1,88 = **0,122**: el cilindro queda en **~379 px**, 1,5 tiles de 256 px por lado.

## Preparación y decisión de diseño

```bash
uv run python scripts/prepare_arvaniti.py --root /media/alejandro/SSD/datasets/arvaniti_tma --workers 4
```

**Un cilindro = una biopsia.** Es lo más parecido a PANDA: ambos son un cilindro de tejido. Cada
cilindro se reescala a la escala de PANDA y pasa por `make_mosaic` (los tiles de 256 px con más
tejido); como solo tiene ~4 tiles (2 × 2 con relleno blanco), el resto del mosaico de 36 queda en
blanco, que es lo que hace PANDA con las biopsias de menos de 36 tiles. Las alternativas (agrandar
el cilindro hasta llenar 1536 px, o mosaicos de 4 tiles) rompen la escala física que el modelo vio.
Consecuencia: el mosaico tiene solo un 6 % de tejido (13 % con 16 tiles) frente al 77 % de PANDA,
una distribución muy distinta de la de entrenamiento. `--n-tiles 16` genera mosaicos 4 × 4 para los
modelos de 16 tiles (`mosaics_16x256/`). 886 mosaicos en 1 min.

**Gleason desde las máscaras** (`mask_to_gleason`, `src/data/external_prostate.py`):
- Cáncer si GP3+GP4+GP5 ≥ 1 % del área de tejido (índices ≠ 4); si no, benigno (ISUP 0). Umbral
  nuestro, sin referencia: evita que unos píxeles sueltos conviertan un benigno en 3+3.
- Patrón primario = el de más área (a igualdad, el mayor); secundario = el siguiente si tiene ≥ 5 %
  del área de cáncer y, si no, el primario otra vez (3+3, 4+4). El terciario se ignora. Es una
  **elección nuestra, inspirada en la regla del 5 % del ISUP 2014 pero distinta de la regla de
  biopsia** (que cuenta cualquier cantidad de un patrón *más alto* como secundario y, con tres
  patrones, toma el primario y el más alto; el 5 % solo se aplica al patrón más bajo). Con esa
  regla de biopsia cambiaría el ISUP de 10 de los 886 cilindros (1 con tres patrones), medido con
  las etiquetas del patólogo 1 (una cifra aproximada: mi implementación de la regla puede diferir
  de otras en los casos límite).
- ISUP con la tabla estándar (`gleason_to_isup`): benigno = 0; ≤ 6 = 1; 3+4 = 2; 4+3 = 3; suma 8 = 4;
  ≥ 9 = 5. El artículo da un Gleason 6-10 por cilindro como suma de los dos patrones dominantes,
  pero no sus umbrales; los nuestros pueden diferir.

Salidas en `<root>`: `mosaics_36x256/`, `train.csv` (`image_id`, `data_provider` = TMA y bloque,
`isup_grade`, `gleason_score`, `cohort` train/val/test del artículo, `isup_grade_p2` y
`gleason_score_p2`), `splits.csv` (todo `test`) y `splits_tma80.csv` (solo el TMA 80 como `test`).
**Dos patólogos:** en el TMA 80, `isup_grade` es el patólogo 1 y `isup_grade_p2` el 2;
`data.grade_column: isup_grade_p2` evalúa contra el segundo (en los cilindros sin segundo patólogo
cae al primero).

| | n | ISUP 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|
| Todos (patólogo 1 en el TMA 80) | 886 | 115 | 278 | 84 | 50 | 221 | 138 |
| TMA 80, patólogo 1 | 245 | 12 | 80 | 27 | 21 | 87 | 18 |
| TMA 80, patólogo 2 | 245 | 10 | 30 | 29 | 52 | 85 | 39 |

Los dos patólogos difieren bastante (más 3+3 el primero, más 4+3 el segundo), el desacuerdo que
cita el artículo (kappa cuadrático 0,71 entre ellos).

## Lector y configuración

`src/data/arvaniti.py` registra `arvaniti_tma` con el lector de PANDA (`external_spec`). Claves:
`root`, `mosaics`, `splits` (un nombre relativo se busca en `root`), `grade_column`, `image_size`.
Ruta por perfil de máquina (`data_roots.arvaniti_tma`). Config: `configs/eval_arvaniti.yaml`.

```bash
uv run python scripts/eval.py --checkpoint <run de PANDA>/best.pt --config configs/eval_arvaniti.yaml \
    --split test --tta 8 --save-predictions logs/local/arvaniti_tma/preds.npz
```

## Limitaciones

- **Son cilindros de TMA, no biopsias de aguja**: tejido de ~0,7 mm con muy pocos tiles, así que el
  modelo ve un mosaico casi vacío, distinto del de PANDA. Valida tinción y gradación, no el flujo
  completo.
- El Gleason por cilindro sale de nuestras reglas sobre las máscaras; no hay ISUP oficial.
- Un solo centro (Zúrich) y varios cilindros por paciente.
- `data_provider` (TMA y bloque) permite ver la variación entre TMA con la vista *Subgroups*.
- Los patólogos discrepan: el QWK entre ellos es 0,658 con nuestras reglas (ISUP) y 0,71 en el artículo (Gleason de 6
categorías; ver "Techo de referencia").

## Resultados propios (29/11/2026)

Mismo modelo que en [sicapv2.md](sicapv2.md#resultados-propios-29112026) (Swin-T, 16 tiles a
512 px, TTA × 8, mosaicos 4 × 4):

| Conjunto | n | QWK | Exactitud | AUC macro | AUC ISUP ≥ 1 |
|---|---|---|---|---|---|
| Todos los cilindros | 886 | 0,347 | 0,418 | 0,782 | 0,943 |
| TMA 80, patólogo 1 | 245 | 0,218 | 0,327 | 0,730 | 0,895 |
| TMA 80, patólogo 2 | 245 | 0,132 | 0,208 | 0,668 | 0,877 |

La detección de cáncer sí o no se conserva (AUC 0,88-0,94) pero la gradación cae mucho; el modelo
casi nunca acierta ISUP 2 y 3 (F1 0). Falta separar cuánto se debe al mosaico casi vacío, cuánto a la
tinción y cuánto al ruido de las etiquetas. Una sola semilla y sin ajuste: no es una cifra para
publicar.

## Techo de referencia: acuerdo entre patólogos

En el TMA 80 (245 cilindros con los dos patólogos), con las mismas reglas de máscaras e ISUP:
**QWK 0,658, exactitud 0,437, ±1 grado 0,751**; acuerdan en cáncer sí o no en el 99,2 %. Es decir,
0,66 es un techo razonable de QWK contra un patólogo en este conjunto, y la exactitud entre
expertos es solo del 44 %.

Cifras del artículo (Arvaniti et al. 2018, PMC6089889): kappa cuadrático **por cilindro, sobre el
Gleason de 6 categorías (benigno, 6, 7, 8, 9, 10)** en el TMA 80: su modelo 0,75 con el patólogo 1
y 0,71 con el 2; **0,71 entre los dos patólogos**. Por parche (benigno, GP3, GP4, GP5): modelo 0,55
y 0,49, patólogos entre sí 0,67. Esas categorías no son los ISUP (el 7 junta 3+4 y 4+3), así que
nuestro 0,658 y su 0,71 no son idénticos; además su modelo se entrenó con estos mismos TMA.

## Experimento: relleno con copias del propio cilindro (29/11/2026)

**Hipótesis (sobre el desajuste de formato, no una corrección elegida mirando el test):** el modelo
de PANDA ve mosaicos con ~77 % de tejido y aquí el 94 % es blanco. `--fill repeat` rellena los
huecos con copias de los tiles con tejido del propio cilindro, transformadas por el grupo D4 (giros
de 90° y volteos, orden fijo y sin azar), sin reescalar (`mosaics_16x256_repeat/`, 50 % de tejido).
Se informan las dos variantes; no se ha ajustado nada más.

Mismo Swin-T de 16 tiles, TTA × 8, una semilla:

| Conjunto | Relleno | QWK | Exactitud | AUC ISUP ≥ 1 |
|---|---|---|---|---|
| Todos (886) | blanco | 0,347 | 0,418 | 0,943 |
| Todos (886) | repetido | **0,419** | **0,499** | 0,931 |
| TMA 80, patólogo 1 | blanco | 0,218 | 0,327 | 0,895 |
| TMA 80, patólogo 1 | repetido | **0,310** | **0,441** | 0,918 |
| TMA 80, patólogo 2 | blanco | 0,132 | 0,208 | 0,877 |
| TMA 80, patólogo 2 | repetido | **0,172** | **0,229** | 0,907 |

El relleno mejora QWK y exactitud en los tres casos (el AUC de cáncer, en el TMA 80), así que parte
de la caída era el formato del mosaico; aun así, sigue lejos del techo de 0,66. Una semilla, un
modelo y 245 cilindros en el TMA 80: no se ha medido la significación. Copiar tiles no añade
información (repite tejido del mismo cilindro).

Predicciones de todas estas evaluaciones (fuera del repo, en el SSD local):
`/media/alejandro/SSD/paravit-checkpoints/external/arvaniti_tma/swin_t16_{blank,repeat}_{all_p1,tma80_p1,tma80_p2}.npz`
(Swin-T `23112026_153627`, TTA × 8; se repitieron para guardarlas y son las que dan las cifras de
arriba).

## Modelos de 36 tiles y conjunto de tres (29/11/2026)

Los mismos tres modelos que en [sicapv2.md](sicapv2.md#modelos-de-36-tiles-y-conjunto-de-tres-29112026)
(ViT-B 768 px, ViT-B 1024 px y Swin-T 1024 px, 36 tiles, semilla 42; conjunto elegido en la
validación de PANDA), TTA × 8, mosaicos de 36 tiles en blanco (`mosaics_36x256`) y repetidos
(`mosaics_36x256_repeat`). QWK:

| Conjunto | Relleno | Swin-T 16 (ref.) | ViT-B 768 | ViT-B 1024 | Swin-T 1024 | Conjunto |
|---|---|---|---|---|---|---|
| Todos (886) | blanco | 0,347 | 0,473 | 0,358 | 0,542 | 0,476 |
| Todos (886) | repetido | 0,419 | 0,474 | 0,625 | 0,690 | 0,627 |
| TMA 80, patólogo 1 | blanco | 0,218 | 0,401 | 0,303 | 0,433 | 0,390 |
| TMA 80, patólogo 1 | repetido | 0,310 | 0,380 | 0,622 | 0,560 | 0,529 |
| TMA 80, patólogo 2 | blanco | 0,132 | 0,233 | 0,188 | 0,265 | 0,230 |
| TMA 80, patólogo 2 | repetido | 0,172 | 0,284 | 0,444 | 0,471 | 0,385 |

Lectura:

- **Los modelos de 36 tiles generalizan bastante mejor que el de 16.** El conjunto supera al Swin-T
  de 16 tiles en los seis casos, con intervalos de bootstrap pareado que no tocan el cero (por
  ejemplo, todos los cilindros con relleno: +0,209, de 0,150 a 0,268; TMA 80 patólogo 2 con relleno:
  +0,213, de 0,119 a 0,301).
- **El relleno repetido vuelve a ayudar**, y mucho más a los modelos de 1024 px (ViT-B 1024: de
  0,358 a 0,625 en todos los cilindros), que son los que más sufren con un mosaico casi vacío.
- **Aquí el conjunto no es el mejor**: el ViT-B de 768 px apenas mejora con el relleno y arrastra la
  media; el Swin-T de 1024 px solo queda por encima (0,690 frente a 0,627 en todos los cilindros con
  relleno; bootstrap −0,063, de −0,110 a −0,017 para el conjunto). Elegir ahora el Swin-T por este
  resultado sería ajustar al test externo: la cifra honesta es la del conjunto elegido en PANDA.
- **Frente al techo entre patólogos (0,658 en el TMA 80):** el conjunto con relleno da 0,529 con el
  patólogo 1 y 0,385 con el 2. El acuerdo con el patólogo 2 es sistemáticamente menor, como ya
  pasaba con el modelo de 16 tiles; ese patólogo gradúa más alto (más 4+3; ver la tabla de
  distribución de grados).
- AUC de cáncer sí o no del conjunto en el TMA 80: 0,94-0,96.

Una semilla por modelo. Predicciones (fuera del repo, en el disco de checkpoints):
`external/arvaniti_tma/<run>_{blank,repeat}_{all,tma80_p1,tma80_p2}.npz`.
