# PANDA (biopsias de próstata)

*Prostate cANcer graDe Assessment*: 10 616 biopsias de próstata teñidas con H&E, escaneadas como
imágenes de lámina completa (WSI), con el **grado ISUP 0-5** de cada una, el hospital de origen
(`radboud` o `karolinska`) y la puntuación de Gleason. Es el dataset del tutor para el trabajo de
continuación. Tarea **multiclase** de 6 clases (`ISUP 0` … `ISUP 5`), 3 canales.

> Bulten, W., Kartasalo, K., Chen, P.-H. C., et al. *Artificial intelligence for diagnosis and
> Gleason grading of prostate cancer: the PANDA challenge*. Nature Medicine 28, 154-163 (2022).
> <https://doi.org/10.1038/s41591-021-01620-2>. Competición de Kaggle:
> <https://www.kaggle.com/c/prostate-cancer-grade-assessment>.

**Licencia:** CC BY-NC-SA 4.0 (solo uso no comercial; las obras derivadas se comparten con la
misma licencia). Revisión bibliográfica completa en [../research/panda.md](../research/panda.md).

## Formato original

`train.csv` (`image_id`, `data_provider`, `isup_grade`, `gleason_score`), `train_images/<id>.tiff`
y `train_label_masks/<id>_mask.tiff`. Cada TIFF es piramidal con tres niveles (reducción 1, 4 y
16), de unos 25-33 k px de alto en el nivel 0. El conjunto de test de Kaggle está oculto, así que
la partición es propia. El zip pesa 193 GB.

## Descarga

```bash
# Token de Kaggle en ~/.kaggle/access_token
uvx --with six kaggle competitions download -c prostate-cancer-grade-assessment -p /ruta/a/datasets/panda
```

## Preparación (offline)

Una WSI no cabe en un ViT. Se reduce a **un mosaico por biopsia**: nivel 1 (4× reducido), cortado
en tiles de 256 px, se conservan los 16 con más tejido (los de menor suma de píxeles, es decir,
menos blanco) y se pegan en un mosaico 4×4 de 1024 px. Si la imagen tiene menos de 16 tiles se
completa con tiles blancos.

```bash
uv run python scripts/prepare_panda.py --root /ruta/a/datasets/panda --workers 8 --make-splits
```

- Sale `<root>/mosaics_l1_16x256/<image_id>.jpg` (JPEG calidad 95 sin submuestreo de color: ocupa
  unos 0,7 MB por mosaico frente a 2,0 MB en PNG, ~8 GB en total frente a ~21 GB).
- Es idempotente (salta los mosaicos ya hechos), paralelo (`--workers`) y tolerante a fallos: los
  TIFF ilegibles o ausentes se anotan en `<out>/errors.csv` y el proceso sigue.
- Parámetros: `--level 1 --tile 256 --n-tiles 16` (`n-tiles` debe ser un cuadrado perfecto).
- Medido sobre dos biopsias de muestra: 0,2 s por biopsia, con un 79-90 % de tejido en el mosaico.
- Dataset completo (02/11/2026, 16 núcleos, `--workers 8`): 10.616 mosaicos, 0 errores, 8 GB,
  0,38 s por biopsia y 77 % de tejido de media. `splits.csv`: 7.433 / 1.593 / 1.590.
- La lógica (relleno, tiles, selección por tejido, montaje) está en `src/data/wsi.py`, sin torch.

## Partición

`--make-splits` escribe `<root>/splits.csv` (`image_id`, `split`): **70/15/15 estratificada por
(centro, grado ISUP)**, semilla 42, determinista y independiente del orden de las filas. Deja
fuera los ids de `errors.csv`. Dentro de cada estrato las biopsias se ordenan por una huella
(`sha256` de la semilla y el id) y se corta: el sitio de cada biopsia no depende de las demás, así
que quitar unas pocas (TIFF ilegibles) solo mueve las que quedan junto a un corte, en vez de
rebarajar todo el estrato. Aun así, **un modelo se evalúa con el mismo `splits.csv` con el que se
entrenó**. `train.csv` **no trae identificador de paciente**, así que la
partición es **por biopsia**: si un paciente aportó varias, pueden caer en train y test a la vez
y el resultado saldría algo inflado. Es una limitación conocida del dataset público.

**Copias (24/12/2026):** 89 de las 1590 biopsias de test tienen en train un corte casi igual, probablemente de la
misma biopsia. Quitarlas cambia el QWK en 0,002 de media ([`copias.md`](copias.md)).

## Lector y configuración

`src/data/panda.py` registra `panda`. El Dataset carga el mosaico y lo **reescala a
`data.image_size`** (512 por defecto) y devuelve la imagen normalizada y un objetivo *one-hot*
`(6,)`. En entrenamiento aplica giros horizontales y verticales y rotaciones de 90° (la
histología no tiene orientación). Claves de `data:`: `root` (obligatoria, con `train.csv`),
y opcionales `mosaics`, `splits`, `image_size`, `color_jitter` y `providers` (abajo). Config de ejemplo: `configs/train_panda.yaml`.

La ficha declara las clases **ordenadas** (`ordinal=True`): las métricas incluyen el kappa
cuadrático ponderado (columna `val_qwk`) y el config elige el checkpoint con `select_by: qwk`.
`model.img_size` debe coincidir con `data.image_size` (512 en el config); si no, timm falla en el
primer lote.

**Subgrupos por centro:** el Dataset expone `data_provider` (y `groups()`) por muestra. Con
`--monitor`, el monitor escribe `groups.npz` ([inspeccion.md](../inspeccion.md)) alineado con el
subconjunto monitorizado, y la vista *Subgroups* mide si el modelo rinde distinto en cada centro.

**Aumentos de color (`data.color_jitter`):** la tinción H&E varía entre hospitales y escáneres
(Tellez et al., 2019). Con `color_jitter: s` (número ≥ 0; 0 = desactivado, por defecto), el split
`train` aplica `ColorJitter(brillo=s, contraste=s, saturación=s, matiz=s/4)` sobre el tensor en
[0, 1], antes de normalizar; val y test no cambian. Con 0 el resultado es idéntico al anterior.
Config: `configs/train_panda_color.yaml` (`color_jitter: 0.2`). Como la fábrica de transformaciones
solo recibe el split, `_build` reconstruye ahí la cadena de train con la intensidad del config.

**Generalización entre centros (`data.providers`):** diccionario opcional con claves
`train`/`val`/`test` y, de valor, una lista de centros (`karolinska`, `radboud`). Filtra la
partición de `splits.csv` (no la rehace); un split sin clave usa todos los centros, y
`class_counts` (y por tanto `pos_weight: auto`) respeta el filtro. Un nombre de centro o de split
desconocido da un error claro. Experimento: entrenar en un hospital y evaluar en el otro, con
`configs/train_panda_radboud.yaml` (train/val Radboud, test Karolinska) y
`configs/train_panda_karolinska.yaml` (al revés); la caída de QWK respecto al test mixto mide la
sensibilidad al centro.

### Cabeza auxiliar de Gleason (`data.aux_gleason`)

Opción desactivada por defecto, tomada de las soluciones punteras del concurso (una segunda
pérdida sobre el patrón de Gleason; `docs/research/panda_soluciones_y_datasets.md`). `train.csv`
trae `gleason_score` (`3+4`, `4+3`, `negative`…, el patrón dominante y el segundo); con
`data.aux_gleason: true` el modelo aprende también esos dos patrones:

- **Codificación** (`encode_gleason`): cada patrón es una de 4 clases, `0` sin cáncer, `1` patrón 3,
  `2` patrón 4 y `3` patrón 5. `0+0` y `negative` (la grafía de Radboud) dan `(0, 0)`; cualquier otro
  valor (patrones 1-2, texto raro) es un `ValueError`, no una etiqueta inventada. Los 11 valores
  reales del fichero están cubiertos.
- **Objetivo y modelo:** el objetivo de cada muestra pasa a `[ISUP (6) | primario (4) | secundario (4)]`
  y la cabeza del modelo tiene 6 + 8 salidas (`spec.head_outputs`). `PandaDataset.targets` sigue
  siendo solo el ISUP, que es lo que leen las herramientas de inspección.
- **Pérdida:** `loss_ISUP + aux_weight · (CE primario + CE secundario)`, con `training.aux_weight`
  (0,5 por defecto) y `loss_ISUP` la que elija `training.loss` (`ce` o `ce_emd`). Se aplica a
  `MultiClassTask(aux_sizes=…)`, sin tocar el `Trainer`; funciona con mixup y OUSM, y el suavizado de
  etiquetas solo afecta a la parte ISUP.
- **Solo ISUP fuera de la pérdida:** probabilidades, objetivos duros, métricas (QWK incluido), umbral,
  predicciones guardadas, TTA, `eval`, `predict` y la web usan solo las 6 primeras columnas
  (`Task.main_logits` / `main_targets`).
- **`eval` y `predict`:** un checkpoint entrenado con la opción necesita la misma `data.aux_gleason`
  al cargarlo (si no, los pesos de la cabeza no encajan y el error lo dice).

Config: `configs/train_panda_36_gleason.yaml` (la de 36 tiles con la opción activa). No disponible
en el modo heterogéneo (rechaza cualquier tarea multiclase).

**Resultado (29/11/2026): no mejora.** Tres semillas de ViT-B/16 y de SwinV2-T con 16 tiles a
512 px en Kaggle (2 × T4, DDP, `configs/train_panda.yaml` con `data.aux_gleason: true` y el peso
auxiliar por defecto; lote `gleason_aux_512` de `kaggle/panda_train/run.py`), comparadas con los
mismos modelos sin la cabeza ("Confirmación con más semillas"). QWK de test, sin TTA:

| Modelo | Semilla 42 | Semilla 43 | Semilla 44 | Media ± desv. | Sin cabeza (media) |
|---|---|---|---|---|---|
| ViT-B/16 | 0,839 | 0,809 | 0,823 | 0,824 ± 0,015 | 0,822 ± 0,003 |
| SwinV2-T | 0,804 | 0,787 | 0,827 | 0,806 ± 0,020 | 0,820 ± 0,017 |

ViT-B queda igual (+0,002) y SwinV2-T algo por debajo (−0,014), las dos diferencias dentro de la
variación entre semillas. La señal del patrón de Gleason ya está en la etiqueta ISUP que se
aprende; con 16 tiles el modelo no saca provecho de supervisarla por separado. No se ha probado con
36 tiles (`train_panda_36_gleason.yaml`): con este resultado, no es prioritario. Logs:
`logs/kaggle/panda/ddp/{vit_base_patch16_224.augreg2_in21k_ft_in1k,swinv2_tiny_window8_256}/train_29112026_*`.

## Línea base (02/11/2026)

Primer entrenamiento, sin ajustes: `configs/train_panda.yaml` (ViT-S/16 preentrenado, 512 px,
batch 16, lr 0,0001, semilla 42, `select_by: qwk`) con `--precision amp --monitor` en la RTX 3060 Ti
local. 82 s por época; parada temprana en la época 14 (paciencia 5). Run:
`logs/local/panda/single/vit_small_patch16_224/*_02112026_214728`.

| Partición | QWK | Exactitud | F1 macro | AUC macro | ±1 grado |
|---|---|---|---|---|---|
| Validación (mejor época, la 9) | 0,814 | 0,613 | 0,585 | 0,888 | — |
| Test (checkpoint de la época 9) | **0,781** | 0,609 | 0,578 | 0,887 | 0,880 |
| Test, solo Karolinska (816) | 0,745 | 0,623 | — | — | — |
| Test, solo Radboud (774) | 0,760 | 0,594 | — | — | — |

- Los fallos se concentran en el grado vecino; el grado 5 se confunde con el 4 (31 %).
- El QWK de cada centro es menor que el global: parte del global puede venir de que los centros
  tienen distribuciones de grado distintas (sesgo de centro, ver Riesgos).
- La pérdida de validación sube desde la época 5 mientras el QWK se aplana en ~0,80: sobreajuste.
- Referencias: patólogos en hospitales externos 0,86-0,87 y ganadores de Kaggle 0,94
  ([research/panda.md](../research/panda.md)).
- El QWK por centro se calculó con un script temporal sobre el checkpoint; ahora lo da
  `eval.py` (tabla por grupo) y la vista *Subgroups* (`groups.npz`).

## Mejoras y generalización entre hospitales (18-19/11/2026)

Mismas condiciones que la línea base (ViT-S/16, 512 px, `--precision amp --monitor`, RTX 3060 Ti).
Cada run se evalúa en test con el checkpoint de su mejor época de validación y
`eval --save-predictions`; las tablas salen de esas predicciones (`src/analysis/clinical.py`).

**Conclusión (con tres semillas): ni la pérdida ordinal ni el color mejoran el QWK de forma
clara a 512 px.** Con una sola semilla la ordinal parecía mejorar +0,025 con un intervalo
*bootstrap* del test que excluía el 0. Ese intervalo solo recoge la variación del test, no la de
volver a entrenar, y al repetir la ventaja desapareció. Desde ahora cada comparación se hace con
tres semillas.

**Base frente a ordinal, tres semillas** (`training.seed` 42, 43 y 44; el resto, igual):

| Variante | Runs (semillas 42, 43, 44) | QWK test por semilla | Media ± desv. | Exactitud media | ±1 grado medio |
|---|---|---|---|---|---|
| Base (`train_panda.yaml`) | `02112026_214728`, `19112026_172712`, `19112026_181517` | 0,781 · 0,804 · 0,797 | 0,794 ± 0,012 | 0,636 | 0,884 |
| Ordinal (`train_panda_ordinal.yaml`) | `18112026_203820`, `19112026_175114`, `19112026_183927` | 0,807 · 0,809 · 0,792 | 0,802 ± 0,009 | 0,633 | 0,887 |

- Ordinal − base por semilla: +0,025, +0,005 y −0,005 (media +0,008). *Bootstrap* emparejado del
  test por semilla: [+0,003; +0,048], [−0,013; +0,022] y [−0,027; +0,017].
- La desviación entre semillas de la base (0,012) es del orden de la diferencia: a esta
  resolución el límite parece estar en la entrada (16 tiles reducidos a la mitad), no en la pérdida.
- Promediar las probabilidades de las tres semillas sube el QWK de la base de 0,794 (media) a 0,819.
  Se reproduce (0,8193, comprobado el 21/11/2026) con `paravit.py eval --config configs/train_panda.yaml --checkpoint <run 42>/best.pt
  --checkpoint <run 43>/best.pt --checkpoint <run 44>/best.pt --save-predictions RUTA.npz`
  (ver [`guia_de_uso.md`](../guia_de_uso.md)).

**Primera ronda, una semilla (42)** (la última columna es el *bootstrap* emparejado del test,
2000 remuestreos de biopsias):

| Modelo (config) | Run | Mejor época | QWK test | Exactitud | ±1 grado | AUC | Karolinska | Radboud | ΔQWK frente a la base [IC 95 %] |
|---|---|---|---|---|---|---|---|---|---|
| Base (`train_panda.yaml`) | `02112026_214728` | 9 | 0,781 | 0,609 | 0,880 | 0,887 | 0,745 | 0,760 | — |
| Ordinal (`train_panda_ordinal.yaml`) | `18112026_203820` | 13 | 0,807 | 0,644 | 0,886 | 0,892 | 0,774 | 0,784 | +0,025 [+0,003; +0,048] |
| Color (`train_panda_color.yaml`) | `18112026_215618` | 7 | 0,787 | 0,637 | 0,884 | 0,889 | 0,764 | 0,755 | +0,005 [−0,018; +0,031] |
| Ordinal + color (`train_panda_ordinal_color.yaml`) | `19112026_145034` | 15 | **0,812** | 0,654 | 0,889 | 0,896 | 0,764 | 0,802 | +0,031 [+0,007; +0,056] |

- Con una semilla, la ordinal y la ordinal + color parecían mejorar (intervalo sin el 0); las
  semillas 43 y 44 no lo confirman (tabla anterior).
- **El color no aporta nada medible**: frente a la ordinal sola, ordinal + color da +0,005
  [−0,017; +0,028]. Además, el `ColorJitter` (sobre todo el tono) va en CPU, a ~0,2 s por imagen
  de 512² y núcleo, y alarga la época de 82 s a ~200 s, aun con `num_workers: 14` (la máquina tiene
  8 núcleos físicos). Los dos runs con color se lanzaron con `num_workers: 14`; las configs
  se quedan en 4, como la base, para que cada variante cambie una sola cosa.
- En ordinal + color la mejor época es la última (15): podría ganar algo con más épocas.

**Cortes clínicos en test** (`eval.py`, tareas ordinales; sensibilidad y especificidad con la
clase predicha, AUC con la probabilidad acumulada de grado ≥ k). Media de las tres semillas:

| Variante (3 semillas) | ISUP ≥ 1 sens. | ISUP ≥ 1 espec. | ISUP ≥ 1 AUC | ISUP ≥ 2 sens. | ISUP ≥ 2 espec. | ISUP ≥ 2 AUC |
|---|---|---|---|---|---|---|
| Base | 0,913 | 0,781 | 0,941 | 0,824 | 0,889 | 0,930 |
| Ordinal | 0,902 | 0,828 | 0,945 | 0,810 | 0,904 | 0,931 |

La ordinal sube la especificidad de ISUP ≥ 1 (0,78 → 0,83) con casi la misma sensibilidad. Por
run, semilla 42:

| Modelo | ISUP ≥ 1 sens. | ISUP ≥ 1 espec. | ISUP ≥ 1 AUC | ISUP ≥ 2 sens. | ISUP ≥ 2 espec. | ISUP ≥ 2 AUC |
|---|---|---|---|---|---|---|
| Base | 0,924 | 0,718 | 0,938 | 0,849 | 0,856 | 0,927 |
| Ordinal | 0,908 | 0,841 | 0,950 | 0,847 | 0,875 | 0,935 |
| Color | 0,899 | 0,838 | 0,944 | 0,801 | 0,914 | 0,929 |
| Ordinal + color | 0,899 | 0,871 | 0,952 | 0,838 | 0,909 | 0,933 |

Referencia: Bulten et al. (2020), a resolución completa, AUC 0,99 (ISUP ≥ 1) y 0,98 (ISUP ≥ 2) en
su test ([research/medicion_clinica_prostata.md](../research/medicion_clinica_prostata.md)).

**Entrenar en un hospital y medir en el otro** (`data.providers`, una semilla, la 42; el test del
propio hospital se evalúa con un YAML que solo cambia `providers` de test; las variantes ordinal y
color son `train_panda_{radboud,karolinska}.yaml` con `loss: ce_emd` o `data.color_jitter: 0.2`):

| Entrenado con | Variante (run) | Train / val | QWK en su hospital | QWK en el otro |
|---|---|---|---|---|
| Radboud | Base (`19112026_154325`) | 3612 / 774 | 0,810 | 0,547 (Karolinska) |
| Radboud | Ordinal (`19112026_190023`) | 3612 / 774 | 0,813 | 0,479 |
| Radboud | Color (`19112026_192633`) | 3612 / 774 | 0,809 | 0,510 |
| Karolinska | Base (`19112026_155555`) | 3821 / 819 | 0,754 | 0,374 (Radboud) |
| Karolinska | Ordinal (`19112026_191255`) | 3821 / 819 | 0,740 | 0,381 |
| Karolinska | Color (`19112026_195324`) | 3821 / 819 | 0,759 | 0,451 |

- En su hospital rinden como el modelo base entrenado con los dos (0,760 y 0,745), con la mitad
  de datos. En el otro, el QWK cae 0,26 y 0,38 puntos.
- Ni la ordinal ni el color evitan la caída. El color ayuda de Karolinska a Radboud (+0,08) y
  empeora en el sentido contrario (−0,04); con una semilla no se separa del azar.
- La literatura ve lo mismo: Radboud → Karolinska 0,247 ± 0,138 (Gustafsson y Rantalainen, UNI +
  ABMIL) y 0,240-0,364 (Nishio et al. 2023) ([research/panda.md](../research/panda.md)).
- La caída mezcla tres causas que este experimento no separa: tinción y escáner, distribución de
  grados (Karolinska, bajos; Radboud, altos) y criterio de etiquetado de cada centro.
- Consecuencia para un dataset clínico nuevo: no basta con el modelo entrenado en PANDA; hay que
  ajustarlo con datos del hospital y medirlo por separado en ellos.

## Resolución 1024 px en Kaggle (20/11/2026)

**Pregunta:** ¿el límite a 512 px está en la entrada? Los mosaicos se generan a 1024 px y se
reducían a la mitad. A 1024 px ViT-S/16 ve 4096 *tokens* por biopsia y no cabe en la RTX 3060 Ti
con lote 16, así que se entrena en Kaggle (2 × T4, DDP, 8 por GPU = lote global 16, `amp`,
`--monitor`) con los kernels de [`kaggle/`](../../kaggle/README.md). Los mosaicos se regeneran en
Kaggle con la misma receta, y el kernel comprueba que el md5 de `splits.csv` coincide con el
local: misma partición. La evaluación en test se hizo en la GPU local con el `best.pt` de cada run
(en Kaggle falló por el prefijo `module.` de los checkpoints DDP, corregido en el PR #214).

| Run (`logs/kaggle/panda/ddp/`) | Variante | Mejor val | QWK test | Exact. | ±1 grado | Karolinska | Radboud | ISUP ≥ 1 sens. / espec. / AUC | ISUP ≥ 2 sens. / espec. / AUC | min/época |
|---|---|---|---|---|---|---|---|---|---|---|
| `20112026_163243` | Base, 512 px (control) | 0,805 | 0,801 | 0,636 | 0,886 | 0,755 | 0,786 | 0,895 / 0,836 / 0,942 | 0,761 / 0,944 / 0,926 | 2,4 |
| `20112026_171003` | Base, 1024 px | 0,803 | **0,821** | 0,667 | 0,896 | 0,762 | 0,821 | 0,925 / 0,834 / 0,956 | 0,856 / 0,885 / 0,936 | 11,0 |
| `20112026_200237` | Ordinal, 1024 px | 0,813 | 0,806 | 0,662 | 0,894 | 0,745 | 0,806 | 0,940 / 0,776 / 0,958 | 0,831 / 0,910 / 0,936 | 11,0 |

Semilla 42 en los tres. *Bootstrap* emparejado del test (2000 remuestreos):

- Control: Kaggle 512 − local 512 (semilla 42) = +0,019 [−0,005; +0,044]. El 0,801 cae dentro de
  las tres semillas locales (0,794 ± 0,012), así que **los runs de Kaggle se pueden comparar con
  los locales**.
- Base 1024 − base 512 (Kaggle) = +0,021 [−0,005; +0,048]. Frente a la media local, +0,027 (más de
  dos desviaciones entre semillas). Es prometedor, pero **con una semilla no basta** (la ordinal a
  512 enseñó que una semilla engaña).
- Ordinal 1024 − ordinal 512 (local, semilla 42) = −0,001 [−0,029; +0,027]: a 1024 la ordinal no
  gana nada.
- Por hospital, la base a 1024 sube sobre todo en Radboud (0,786 → 0,821), que tiene los grados
  altos, y la sensibilidad de ISUP ≥ 2 pasa de 0,76 a 0,86 con menos especificidad (0,94 → 0,89).
- El mejor valor de validación no ordena bien el test: la ordinal a 1024 es la mejor en
  validación (0,813) y la peor de las dos a 1024 en test.

Coste: a 1024 px cada época tarda ~11 min y un run de 15 épocas, ~2,9 h (frente a 37 min a 512).
La GPU 0 llega al 98 % de memoria, porque el Grad-CAM del monitor se queda sin memoria: es solo un
aviso, el run sigue y se guardan las predicciones.

### Tres semillas a 1024 px (21/11/2026)

Semillas 43 y 44 de la base a 1024 px (lote `seeds_1024` del kernel), lanzadas tras el PR #216.
Hasta ese arreglo, `DistributedSampler` barajaba siempre con la semilla 0, así que en DDP las
semillas solo cambiaban la inicialización y los aumentos, no el orden de los datos. La semilla 42
de la tabla anterior se entrenó así, lo que equivale a un orden de datos más; los runs a 512 px de
una GPU no se ven afectados. Esta vez la evaluación en test se hizo en Kaggle sin errores.

| Run (`logs/kaggle/panda/ddp/`) | Semilla | Mejor val | QWK test | Exact. | ±1 grado | Karolinska | Radboud | ISUP ≥ 1 sens. / espec. / AUC | ISUP ≥ 2 sens. / espec. / AUC |
|---|---|---|---|---|---|---|---|---|---|
| `20112026_171003` | 42 | 0,803 | 0,821 | 0,667 | 0,896 | 0,762 | 0,821 | 0,925 / 0,834 / 0,956 | 0,856 / 0,885 / 0,936 |
| `20112026_233503` | 43 | 0,804 | 0,787 | 0,665 | 0,889 | 0,732 | 0,785 | 0,916 / 0,820 / 0,956 | 0,834 / 0,886 / 0,927 |
| `21112026_024444` | 44 | 0,814 | 0,805 | 0,669 | 0,892 | 0,748 | 0,802 | 0,924 / 0,822 / 0,954 | 0,852 / 0,869 / 0,930 |

| Resolución (3 semillas) | QWK test | Karolinska | Radboud | Exact. | Conjunto de las 3 (QWK) |
|---|---|---|---|---|---|
| 512 px (local, una GPU) | 0,794 ± 0,012 | 0,743 ± 0,005 | 0,783 ± 0,020 | 0,636 | 0,819 |
| 1024 px (Kaggle, DDP) | 0,804 ± 0,017 | 0,747 ± 0,015 | 0,803 ± 0,018 | 0,667 | 0,815 |

*Bootstrap* emparejado del test (2000 remuestreos, el mismo índice para las seis semillas) sobre
la media de las tres semillas, 1024 − 512:

- **QWK: +0,010 [−0,010; +0,030].** No es significativo. Por semilla, la diferencia va de −0,017
  a +0,040: el 0,821 de la semilla 42 fue una semilla buena, no el efecto de la resolución.
- **Exactitud: +0,030 [+0,013; +0,048]** y **AUC de ISUP ≥ 1 (cáncer sí o no): +0,014
  [+0,006; +0,022].** Las dos son significativas. A 1024 px el modelo acierta más veces el grado
  exacto y separa mejor tejido sano de tumoral, pero el QWK, que pesa poco los errores de un
  grado, apenas lo recoge.
- Promediar las probabilidades de las tres semillas (conjunto) da 0,815-0,819 a las dos
  resoluciones (diferencia −0,004 [−0,029; +0,022]). Las semillas a 512 px se equivocan en casos
  más distintos entre sí y el conjunto compensa la menor resolución.

Las dos semillas nuevas se entrenaron en Kaggle con DDP y las de 512 px en local con una GPU.
Esa diferencia no explica el resultado: el control a 512 px en Kaggle (0,801, exactitud 0,636,
AUC 0,942) coincide con las semillas locales.

**Conclusión:** subir a 1024 px cuadruplica el coste (11 min por época frente a 2,4 en las T4) a
cambio de unos 3 puntos de exactitud y nada de QWK. La resolución no es el cuello de botella del
QWK. Lo siguiente con más margen es el ruido de etiquetas y la diferencia entre hospitales
(Karolinska sigue en 0,75 a las dos resoluciones). La literatura de PANDA apunta a lo mismo: los
mejores equipos limpiaron las etiquetas ruidosas (sobre todo las de Radboud) y usaron 36-64
mosaicos en lugar de 16 ([research/panda.md](../research/panda.md)).

## Etiquetas ruidosas: OUSM (21/11/2026)

**Pregunta:** si el límite está en las etiquetas (el grado ISUP tiene discrepancias conocidas
entre patólogos, sobre todo en Radboud), ¿ayuda ignorar en cada lote las muestras que el modelo no
consigue ajustar? Se prueba OUSM (`training.ousm_k`, Xue et al. 2019; lo usó el 6.º equipo de
PANDA, [research/panda.md](../research/panda.md)): `configs/train_panda_ousm.yaml`, la base a
512 px en la GPU local con k = 2 de cada lote de 16 (12,5 %). Tres semillas, con el mismo test.

| Run (`logs/local/panda/single/`) | Semilla | Mejor val | QWK test | Exact. | ±1 grado | Karolinska | Radboud | ISUP ≥ 1 sens. / espec. / AUC | ISUP ≥ 2 sens. / espec. / AUC |
|---|---|---|---|---|---|---|---|---|---|
| `21112026_061527` | 42 | 0,792 | 0,796 | 0,647 | 0,877 | 0,758 | 0,776 | 0,884 / 0,864 / 0,940 | 0,782 / 0,934 / 0,929 |
| `21112026_064000` | 43 | 0,813 | 0,787 | 0,630 | 0,884 | 0,747 | 0,765 | 0,876 / 0,861 / 0,940 | 0,786 / 0,911 / 0,929 |
| `21112026_070409` | 44 | 0,801 | 0,797 | 0,652 | 0,883 | 0,759 | 0,777 | 0,903 / 0,838 / 0,943 | 0,802 / 0,912 / 0,926 |

| 512 px, tres semillas | QWK test | Karolinska | Radboud | Conjunto de las 3 (QWK) |
|---|---|---|---|---|
| Base | 0,794 ± 0,012 | 0,743 ± 0,005 | 0,783 ± 0,020 | 0,819 |
| OUSM (k = 2) | 0,793 ± 0,006 | 0,755 ± 0,007 | 0,773 ± 0,006 | 0,809 |

*Bootstrap* emparejado (2000 remuestreos) de la media de las tres semillas, OUSM − base:

- **QWK −0,001 [−0,014; +0,013]**, exactitud +0,006 [−0,006; +0,019] y AUC de ISUP ≥ 1
  −0,000 [−0,005; +0,005]. Con k = 2, **OUSM no cambia el resultado**.
- Cambia el reparto. Karolinska sube un poco y Radboud baja, justo el hospital con más ruido y
  con los grados altos. Además, la especificidad de ISUP ≥ 1 sube (0,78 → 0,85) y la
  sensibilidad baja (0,91 → 0,89).
- Lectura (no comprobada): con mosaicos de 16 tiles, las biopsias de mayor pérdida no son solo
  las mal etiquetadas. También lo son las difíciles de verdad (grados altos, poco tumor en el
  mosaico), y descartarlas quita señal útil. Las semillas varían menos (± 0,006), pero con tres
  no se puede afirmar.

**Conclusión:** OUSM en su forma simple no ayuda aquí. Los equipos que ganaron con limpieza de
etiquetas usaron predicciones **fuera de pliegue** (validación cruzada): una muestra se marca como
ruidosa por un modelo que no la ha visto, no por la pérdida del lote en curso. Promediar tres
semillas sigue siendo la mejora más barata y fiable (0,819 frente a 0,794 de media).

## Limpieza de etiquetas fuera de pliegue (21/11/2026)

Es la receta del 1.er puesto ([research/panda.md](../research/panda.md)): cada biopsia de train la
juzga un modelo que no la ha visto. Con OUSM, en cambio, la decide la pérdida del lote en curso.
La lógica está en `src/data/label_noise.py` y el procedimiento, en `scripts/panda_oof.py`:

1. `folds` reparte train en 5 pliegues, estratificados por hospital y grado y fijos con una
   semilla. Por cada pliegue escribe una partición (`splits_fold<k>.csv`: el pliegue es `val`, el
   resto de train es `train`, y val y test originales pasan a `excluded`) y su config
   (`data.splits`).
2. Se entrena un modelo por pliegue (la base a 512 px, semilla 42) y se guardan sus predicciones
   sobre el pliegue apartado (`eval --split val --save-predictions`).
3. `clean` junta las predicciones fuera de pliegue (`oof.csv`) y marca las biopsias cuyo grado
   esperado (`Σ k·p_k`) se aleja de la etiqueta más de 1,5 grados. Escribe `splits_clean.csv`, con
   las marcadas como `excluded`: **validación y test no se tocan**, así que el resultado se compara
   con la base sobre el mismo test.

El umbral de 1,5 se fijó antes de ver ningún resultado. Hay dos sesgos conocidos, y los dos son pequeños:
- El checkpoint de cada pliegue se elige por su QWK en ese mismo pliegue, lo que acerca un poco
  las predicciones a las etiquetas. Las etiquetas no entran en los pesos, así que el efecto es
  conservador: se marcan algo menos biopsias, no más.
- El grado esperado tiende al centro de la escala, de modo que las etiquetas 0 y 5 pueden
  marcarse más. Por eso hay que mirar la tasa de marcadas por grado y por hospital que imprime
  `clean`.

Los ficheros viven en `/ruta/a/paravit-oof/` y la cola, en
`~/experimentos_paravit/cola_oof.sh`. Después se entrenan tres semillas con `train_clean.yaml` y
se comparan con las tres semillas base sobre el mismo test.

**Qué se marcó.** Los cinco modelos de pliegue tienen un QWK de 0,773-0,804 en su pliegue apartado
(0,781 sobre las 7.433 biopsias de train juntas, con una exactitud de 0,617): son tan buenos como
el modelo final, ni más ni menos. Con el umbral de 1,5 se marcan **873 biopsias (11,7 %)**, entre
el 11 % y el 12,5 % en cada pliegue. El reparto no es uniforme:

| Grado ISUP | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Karolinska | 3,3 % | 2,8 % | 10,9 % | 20,3 % | **33,8 %** | 26,1 % |
| Radboud | 15,4 % | 10,9 % | 9,7 % | 19,1 % | 14,5 % | 17,8 % |

En total se marca el 8,8 % de Karolinska y el 14,9 % de Radboud, el hospital con fama de ruidoso.
Pero se va **uno de cada cinco ejemplos de los grados 3-5** (de 870, 875 y 857 quedan 701, 683 y
690), frente a un 5-7 % de los grados 0-1. En el 42 % de las marcadas el modelo predice un grado
mayor que la etiqueta y en el 58 %, uno menor.

**Resultado en test** (QWK, mismo test que la base):

| Run | QWK | Exactitud | Karolinska | Radboud | AUC ISUP ≥ 1 |
|---|---|---|---|---|---|
| Limpio, semilla 42 | 0,787 | 0,630 | 0,765 | 0,750 | 0,940 |
| Limpio, semilla 43 | 0,784 | 0,638 | 0,727 | 0,777 | 0,932 |
| Limpio, semilla 44 | 0,765 | 0,609 | 0,731 | 0,730 | 0,932 |
| **Limpio, media** | **0,779 ± 0,012** | 0,626 | 0,741 ± 0,021 | 0,752 ± 0,024 | 0,935 |
| Base, media | 0,794 ± 0,012 | 0,636 | 0,743 ± 0,005 | 0,783 ± 0,020 | 0,941 |
| Conjunto limpio (3) | 0,782 | 0,645 | 0,729 | 0,766 | 0,943 |
| Conjunto base (3) | 0,819 | 0,674 | 0,772 | 0,810 | 0,949 |

*Bootstrap* emparejado (2.000 remuestreos del test) de limpio − base:

- media de las tres semillas: **−0,015 [−0,032; +0,000]** (el 97 % de los remuestreos dan una
  diferencia negativa);
- conjunto de tres: **−0,038 [−0,060; −0,017]**, significativo;
- por semilla: +0,005, −0,019 y −0,032;
- exactitud: −0,011 [−0,025; +0,004];
- AUC de ISUP ≥ 1: −0,006 [−0,012; −0,001].

**Conclusión: la limpieza empeora el resultado, sobre todo en Radboud (−0,031 de media).**
Karolinska queda igual. La especificidad del corte ISUP ≥ 1 sube (0,79-0,83 frente a
0,72-0,81), pero a costa de la sensibilidad y del QWK. La explicación más probable es que, con un
modelo de QWK ≈ 0,78 (el 8.º puesto de Kaggle llegó a 0,920 en el test privado), la discrepancia fuera de pliegue
mide sobre todo los **errores del modelo** en los grados altos, que son los difíciles, y no el
ruido de las etiquetas. Al quitar el 20 % de esos ejemplos, el modelo aprende peor justo lo que ya
le costaba. No se prueban otros umbrales: elegirlos mirando el test sería hacer trampa, y la señal
es clara. **Con esto se cierra la línea de etiquetas ruidosas:** ni OUSM ni la limpieza fuera de
pliegue ayudan con este modelo. El cuello de botella es el modelo, no las etiquetas. Lo único que
sube el QWK sigue siendo promediar semillas.

Los logs están en `logs/local/panda/single/vit_small_patch16_224/`: los cinco pliegues son
`train_21112026_{093959,095337,101332,103327,104931}` y los tres runs limpios,
`train_21112026_{110930,112826,115012}`. La web los distingue por la etiqueta
`splits splits_fold<k>` o `splits splits_clean`.

## Criba de modelos (22/11/2026)

**Pregunta:** con la receta de la base fija (`configs/train_panda.yaml`: 512 px, 15 épocas, lr
0,0001, LLRD 0,75, batch 16, AMP, `select_by: qwk`), ¿hay otra arquitectura que sume más que la
resolución o la limpieza de etiquetas? Desde el PR #234 el LLRD funciona con cualquier modelo de
timm (reparto normalizado a 12 bloques), así que todos se entrenan igual; solo cambia `--model`.
Primero una semilla (42) por modelo en la RTX 3060 Ti local; los que destacan pasan a tres. La
comparación es con `paravit compare-preds` sobre los `test_preds.npz` (*bootstrap* emparejado de
2.000 remuestreos).

| Modelo (timm) | Pesos | Parám. | Min/run | Mejor val | QWK test | Exact. | Karolinska | Radboud | QWK − base [IC 95 %] |
|---|---|---|---|---|---|---|---|---|---|
| ViT-S/16 (base) | in21k → in1k | 22,0 M | 24 | 0,814 | 0,781 | 0,609 | 0,745 | 0,760 | — |
| `swin_tiny_patch4_window7_224` | in1k | 27,5 M | 38 | 0,826 | **0,830** | 0,701 | 0,762 | 0,837 | **+0,048 [+0,021; +0,076]** |
| `convnext_tiny.fb_in22k` | in22k | 27,8 M | 26 | 0,794 | 0,798 | 0,628 | 0,772 | 0,770 | +0,017 [−0,010; +0,045] |
| `eva02_small_patch14_224.mim_in22k` | MIM in22k | 21,6 M | 39 | 0,826 | 0,787 | 0,654 | 0,758 | 0,757 | +0,006 [−0,022; +0,035] |
| `deit3_small_patch16_224.fb_in22k_ft_in1k` | in22k → in1k | 21,7 M | 20 | 0,790 | 0,787 | 0,614 | 0,755 | 0,765 | +0,005 [−0,019; +0,032] |
| `tf_efficientnetv2_s` | in21k → in1k | 20,2 M | 30 | 0,776 | 0,783 | 0,641 | 0,758 | 0,752 | +0,002 [−0,030; +0,032] |
| `efficientnet_b0` | in1k | 4,0 M | 17 | 0,778 | 0,781 | 0,625 | 0,762 | 0,746 | +0,000 [−0,027; +0,028] |
| `resnet50` | in1k | 23,5 M | 24 | 0,745 | 0,706 | 0,589 | 0,663 | 0,674 | −0,075 [−0,109; −0,042] |

Semilla 42; la diferencia es frente a la base con la misma semilla. Con una semilla el intervalo no
recoge la variación entre semillas (± 0,012 en la base), así que solo Swin-T y ResNet-50 se salen
claramente.

- **Swin-T** es el único que mejora de forma clara, y no por unos pesos mejores: es el único
  *transformer* de la criba preentrenado solo en ImageNet-1k. La ganancia viene casi toda de
  Radboud (0,760 → 0,837), el hospital con los grados altos.
- **EVA-02-S** iguala a Swin-T en validación (0,826) pero no en test (0,787): el criterio de parada
  se ajustó a la validación. Lo mismo, en menor medida, en la base (0,814 → 0,781).
- **Las CNN** no ganan al ViT-S. EfficientNet-B0 iguala a la base con 5 veces menos parámetros y
  en 17 minutos; ResNet-50 se queda claramente por debajo (con la receta de los ViT; en el TFG se
  entrenaba sin LLRD).

Los dos mejores, con tres semillas (42, 43 y 44):

| 512 px, tres semillas | QWK test | Exact. | ±1 grado | AUC ISUP ≥ 1 | Karolinska | Radboud | Conjunto de las 3 (QWK) |
|---|---|---|---|---|---|---|---|
| Base (ViT-S) | 0,794 ± 0,012 | 0,636 ± 0,025 | 0,884 ± 0,008 | 0,941 ± 0,003 | 0,743 ± 0,005 | 0,783 ± 0,020 | 0,819 |
| **Swin-T** | **0,821 ± 0,011** | 0,694 ± 0,006 | 0,903 ± 0,004 | 0,958 ± 0,001 | 0,769 ± 0,016 | 0,817 ± 0,018 | 0,829 |
| ConvNeXt-T | 0,796 ± 0,009 | 0,648 ± 0,017 | 0,881 ± 0,010 | 0,950 ± 0,003 | 0,767 ± 0,007 | 0,773 ± 0,019 | 0,805 |

QWK de test por semilla: Swin-T 0,830, 0,808 y 0,825; ConvNeXt-T 0,798, 0,787 y 0,804.

*Bootstrap* emparejado, Swin-T − base:

- media de las tres semillas: **QWK +0,027 [+0,008; +0,046]**, exactitud +0,058
  [+0,039; +0,077], ±1 grado +0,019 [+0,007; +0,031] y AUC de ISUP ≥ 1 +0,017 [+0,010; +0,024];
  todo significativo;
- conjunto de tres: QWK +0,010 [−0,014; +0,034], no significativo; exactitud +0,031
  [+0,008; +0,055] y AUC +0,011 [+0,004; +0,018], sí.

ConvNeXt-T − base: QWK +0,002 [−0,017; +0,020] de media y −0,014 [−0,038; +0,010] en conjunto;
**no mejora** (la semilla 42 tuvo suerte).

**Conclusión:** **Swin-T es la primera mejora significativa del QWK** de PANDA en este proyecto: un
solo modelo (0,821) rinde como el conjunto de tres ViT-S (0,819), con un 60 % más de tiempo por
run. La resolución (+0,010 a 1.024 px, no significativo, 4,5 veces más cara) y las etiquetas
ruidosas (OUSM, limpieza fuera de pliegue) no lo consiguieron. Hipótesis sin comprobar: la
atención por ventanas locales y la jerarquía de escalas de Swin encajan mejor con un mosaico de
16 *tiles* de 128 px que la atención global de un ViT con parches de 16 px. Swin-T pasa a ser el
modelo de referencia a 512 px para las siguientes pruebas. Los modelos que no caben en 8 GB a 512 px se
entrenaron en Kaggle (siguiente apartado).

Logs: `logs/local/panda/single/<modelo>/train_22112026_*` (Swin-T: `160932`, `182151` y
`190007`; ConvNeXt-T: `152254`, `193826` y `200621`).

### Modelos grandes en Kaggle y variantes de Swin-T (22-23/11/2026)

Los modelos que no caben en la GPU local a 512 px con batch 16 se entrenaron en Kaggle (2 × T4 con
DDP, 8 por GPU: el mismo batch global de 16 y la misma receta; el control a 512 px dio 0,801 en
Kaggle frente a 0,794 ± 0,012 en local). Semilla 42, frente a la base con la misma semilla:

| Modelo (timm) | Pesos | Parám. | Min/run (2 × T4) | Mejor val | QWK test | Exact. | Karolinska | Radboud | QWK − base [IC 95 %] |
|---|---|---|---|---|---|---|---|---|---|
| `swinv2_tiny_window8_256` | in1k | 27,6 M | 56 | 0,831 | **0,835** | 0,703 | 0,779 | 0,838 | **+0,054 [+0,027; +0,082]** |
| `vit_base_patch16_224.augreg2_in21k_ft_in1k` | in21k → in1k | 86,4 M | 53 | 0,810 | 0,823 | 0,669 | 0,800 | 0,803 | +0,042 [+0,015; +0,069] |
| `convnext_small.fb_in22k` | in22k | 49,5 M | 56 | 0,826 | 0,811 | 0,665 | 0,815 | 0,768 | +0,029 [+0,001; +0,057] |
| `maxvit_tiny_tf_512.in1k` | in1k | 30,5 M | 57 | 0,796 | 0,806 | 0,651 | 0,801 | 0,763 | +0,025 [−0,004; +0,055] |
| `efficientnet_b3` | in1k | 10,7 M | 45 | 0,775 | 0,775 | 0,613 | 0,714 | 0,767 | −0,007 [−0,035; +0,023] |

Frente a Swin-T con la misma semilla (0,830), ninguno es mejor de forma significativa: SwinV2-T
+0,006 [−0,016; +0,028], ViT-B −0,006 [−0,033; +0,021]. Los modelos mayores (ViT-B con 4 veces
los parámetros de ViT-S, ConvNeXt-S) mejoran a su versión pequeña, pero no a Swin-T.

Dos variantes de Swin-T en local (semilla 42), por si el modelo tenía margen (su mejor época fue
la 14 de 15 en dos de las tres semillas):

| Variante | Mejor val | QWK test | Exact. | QWK − Swin-T [IC 95 %] |
|---|---|---|---|---|
| Pesos ImageNet-22k (`.ms_in22k_ft_in1k`) | 0,830 | 0,814 | 0,684 | −0,016 [−0,038; +0,006] |
| 25 épocas en lugar de 15 | 0,841 | 0,829 | 0,708 | −0,000 [−0,017; +0,017] |

Ni más épocas ni pesos con más datos mejoran el test; las 25 épocas suben la validación, que es
justo la partición con la que se elige el checkpoint.

### Conjuntos de arquitecturas distintas (23/11/2026)

Promediar las probabilidades de tres semillas del mismo modelo sube el QWK (base 0,794 → 0,819;
Swin-T 0,821 → 0,829). Se prueba si **mezclar arquitecturas** sube más. Para no elegir los
miembros mirando el test, se guardaron las predicciones de **validación** de los 21 runs
(`paravit eval --split val --save-predictions`) y la elección se hace solo con ellas; el test se
mira una vez, al final.

Regla simple: el mejor run de cada arquitectura según la validación, y los *k* mejores; *k* se
elige también en validación, sobre las 13 arquitecturas (el máximo está en *k* = 8). *Bootstrap*
emparejado frente al conjunto de las tres semillas de Swin-T (QWK de test 0,829):

| *k* | Arquitectura que se añade | QWK val | QWK test | − Swin-T × 3 [IC 95 %] |
|---|---|---|---|---|
| 1 | Swin-T (25 épocas) | 0,841 | 0,829 | +0,000 [−0,018; +0,019] |
| 2 | SwinV2-T | 0,845 | 0,852 | +0,023 [+0,007; +0,039] |
| 3 | EVA-02-S | 0,853 | 0,845 | +0,016 [−0,003; +0,034] |
| 4 | ConvNeXt-S | 0,857 | 0,856 | +0,027 [+0,009; +0,046] |
| 5 | ViT-S | 0,858 | 0,851 | +0,022 [+0,004; +0,041] |
| 6 | ViT-B | 0,857 | 0,852 | +0,023 [+0,004; +0,042] |
| 7 | ConvNeXt-T | 0,859 | 0,856 | +0,027 [+0,010; +0,046] |
| **8** | **MaxViT-T** | **0,859** | **0,858** | **+0,029 [+0,013; +0,047]** |
| 9 | DeiT-III-S | 0,855 | 0,857 | +0,028 [+0,011; +0,046] |
| 10-13 | EfficientNet-B0, V2-S, B3, ResNet-50 | 0,850-0,854 | 0,847-0,852 | +0,018 a +0,023 |

- **El conjunto elegido en validación (*k* = 8) da 0,858 en test**, frente a 0,829 del conjunto
  de tres Swin-T y 0,819 del de tres ViT-S: es el mejor resultado de PANDA en el proyecto. La
  validación es casi plana entre *k* = 4 y 8 (0,857-0,859), y en ese tramo el test da
  0,851-0,858: la conclusión no depende de afinar *k*.
- **La ganancia viene de la diversidad, no del número de miembros:** dos arquitecturas (Swin-T y
  SwinV2-T) ya dan 0,852, más que tres semillas de Swin-T. Añadir los modelos flojos (las
  EfficientNet y ResNet-50) baja tanto la validación como el test.
- La selección voraz de Caruana et al. (2004) sobre la validación (añadir en cada paso el run que
  más sube el QWK de validación del conjunto) elige Swin-T de 25 épocas, ViT-S, Swin-T in22k y
  EVA-02-S: 0,844 en test (+0,015 [−0,003; +0,033] frente a Swin-T × 3). Ajusta más a la
  validación (0,866) y generaliza algo peor que la regla simple.
- Un conjunto elegido mirando el test (Swin-T, SwinV2-T y ViT-B, los tres mejores de test con la
  semilla 42) daba 0,851; con la elección en validación se evita ese sesgo, y la cifra no baja.
- Coste: el conjunto de *k* = 8 son unas 6 horas de entrenamiento (en local o en Kaggle) y ocho
  pasadas en inferencia; el de *k* = 2 (0,852), algo más de 1,5 horas.

Pendiente (en curso en Kaggle, lote `seeds_512`): semillas 43 y 44 de SwinV2-T y ViT-B, para
confirmarlos y repetir el conjunto con runs que no intervinieron en la elección, y Swin-T con DDP
en 2 × T4 para comparar estrategias con el mismo modelo.

Logs: `logs/kaggle/panda/ddp/<modelo>/train_22112026_*` y, de las variantes de Swin-T,
`logs/local/panda/single/swin_tiny_patch4_window7_224{,.ms_in22k_ft_in1k}/train_22112026_{212201,204325}`.

### Confirmación con más semillas (23/11/2026)

Semillas 43 y 44 de los modelos que entran en el conjunto, para confirmarlos y para repetir el
conjunto de arquitecturas con runs que **no** intervinieron en su elección. SwinV2-T y ViT-B en
Kaggle (2 × T4, DDP), EVA-02-S y Swin-T con pérdida ordinal en local; las predicciones de
validación de los runs de Kaggle se calcularon en local con `paravit eval --split val` (el
checkpoint ya guarda el modelo, PR #240).

| Modelo (QWK de test) | Semilla 42 | Semilla 43 | Semilla 44 | Media ± desv. | Conjunto de las 3 |
|---|---|---|---|---|---|
| ViT-S/16 (base) | 0,781 | 0,804 | 0,797 | 0,794 ± 0,012 | 0,819 |
| ViT-B/16 | 0,823 | 0,819 | 0,825 | 0,822 ± 0,003 | **0,835** |
| Swin-T | 0,830 | 0,808 | 0,825 | 0,821 ± 0,011 | 0,829 |
| Swin-T, pérdida ordinal (`ce_emd`) | 0,839 | 0,812 | 0,830 | **0,827 ± 0,014** | 0,834 |
| SwinV2-T | 0,835 | 0,824 | 0,802 | 0,820 ± 0,017 | 0,828 |
| ConvNeXt-T | 0,798 | 0,787 | 0,804 | 0,796 ± 0,009 | 0,805 |
| EVA-02-S | 0,787 | 0,779 | 0,805 | 0,790 ± 0,013 | 0,818 |

- **ViT-B, Swin-T y SwinV2-T** quedan igual de bien (0,820-0,822 de media) y por encima de la base
  (+0,026-0,028). ViT-B es el más estable entre semillas (± 0,003) y su conjunto de tres es el mejor
  de una sola arquitectura (0,835).
- **La pérdida ordinal con Swin-T**: +0,006 [−0,003; +0,014] frente a la entropía cruzada (media de
  las tres semillas), no significativo; el 0,839 de la semilla 42 fue en parte suerte. Es la misma
  señal pequeña que con ViT-S (+0,008, sección de mejoras): coherente, pero no demostrada.
- **EVA-02-S** es el que más se ajusta a la validación: 0,826-0,827 en validación frente a
  0,779-0,805 en test en las tres semillas.

**El conjunto de arquitecturas, repetido con runs independientes.** Los miembros se fijan antes
(las arquitecturas que eligió la validación con la semilla 42 y que tienen más semillas: Swin-T,
SwinV2-T, EVA-02-S, ViT-S, ViT-B y ConvNeXt-T) y se toma **un run de otra semilla de cada uno**,
que no intervino en la elección:

| Conjunto de 6 arquitecturas | QWK test | − Swin-T × 3 (0,829) [IC 95 %] |
|---|---|---|
| Runs de la semilla 43 | 0,852 | +0,023 [+0,005; +0,040] |
| Runs de la semilla 44 | 0,846 | +0,017 [−0,001; +0,035] |

El 0,858 del conjunto elegido con la semilla 42 era algo optimista, pero **la ganancia de mezclar
arquitecturas se mantiene con runs independientes: +0,017 a +0,023 sobre el mejor conjunto de una
sola arquitectura de las mismas características** (y +0,027-0,033 sobre el de la base). Es la mejora
más sólida del proyecto en PANDA.

**Swin-T con DDP en Kaggle** (2 × T4, 8 imágenes por GPU, semilla 42): QWK de test 0,820 en 47 min,
frente a 0,830 en 38 min en una RTX 3060 Ti. La diferencia de QWK está dentro de lo que varían las
semillas; la de tiempo mezcla dos GPU distintas, así que la comparación de estrategias se hace en el
mismo hardware (lote `strategies_512` del kernel: una T4 frente a dos).

Logs: `logs/kaggle/panda/ddp/{vit_base_patch16_224.augreg2_in21k_ft_in1k,swinv2_tiny_window8_256,swin_tiny_patch4_window7_224}/train_23112026_*`
y `logs/local/panda/single/{eva02_small_patch14_224.mim_in22k,swin_tiny_patch4_window7_224}/train_23112026_*`
(Swin-T ordinal: `121320`, `145713` y `153627`).

### Una T4 frente a dos en la misma máquina (23-24/11/2026)

Lote `strategies_512` del kernel de Kaggle: la misma receta (512 px, AMP, lote global 16, semilla
42) con **una** T4 (`single`) y con **dos** (`ddp`, 8 imágenes por GPU), en la misma máquina, más
la medida del ancho de banda de all-reduce entre las dos GPU (`scripts/measure_allreduce.py`).
Tiempo: mediana de `epoch_time_s` sin la primera época (incluye la validación). Uso de GPU y CPU:
mediana de las muestras de sistema de los eventos.

| Modelo | Estrategia | Procesos de carga | s/época | QWK test | GPU | CPU | Reloj GPU |
|---|---|---|---|---|---|---|---|
| ViT-S | 1 × T4 | 4 | 195 | 0,782 | 98 % | 72 % | 795 MHz |
| ViT-S | 2 × T4 (20/11) | 4 por GPU | 144 | 0,801 | 69-73 % | **100 %** | 1.275 MHz |
| ViT-S | 2 × T4 | 2 por GPU | 164 | 0,789 | 62-91 % | **100 %** | 1.000-1.100 MHz |
| Swin-T | 1 × T4 | 4 | 300 | 0,830 | 100 % | 52 % | 765 MHz |
| Swin-T | 2 × T4 (23/11) | 4 por GPU | 175 | 0,820 | — | — | — |

- **Aceleración con la segunda T4: ×1,35 en ViT-S y ×1,71 en Swin-T.** El QWK no cambia más de lo
  que varían las semillas (±0,01-0,02).
- **Con una T4 manda la GPU** (98-100 % de uso), que trabaja con el reloj a 765-795 MHz por el
  límite de 70 W (1.590 MHz nominales).
- **Con dos T4 manda la CPU:** las 4 vCPU de Kaggle están al 100 % decodificando los mosaicos JPEG
  de los dos procesos, y las GPU esperan (69-73 % de uso). Por eso ViT-S, que pide poco a la GPU,
  apenas acelera, y Swin-T, que pide más, acelera más.
- **La hipótesis de contención queda descartada:** con menos procesos de carga (2 por GPU en lugar
  de 4) la época es **más lenta** (164 s frente a 144 s), no más rápida. El límite es cuánto puede
  decodificar la CPU, no que los procesos se estorben. El run de 4 procesos llevaba además
  `--monitor`, que añade trabajo, y aun así fue más rápido.
- **All-reduce entre las dos T4: 4,05 GB/s** de ancho de banda de bus (mensajes de 64-512 MB; 3,3
  GB/s con 1 MB), cuatro veces menos que los 16 GB/s de PCIe que supone el predictor. Datos en
  [`research/datos/allreduce_t4_kaggle.csv`](../research/datos/allreduce_t4_kaggle.csv). Para
  ViT-S (22 M de parámetros, 88 MB de gradientes) son ~22 ms por paso.

Para el predictor: el tiempo de DDP en Kaggle a 512 px lo marca la decodificación en CPU (unas
40-56 imágenes por segundo con 4 vCPU), que el término de disco (`DISK_RIO`, calibrado con
BigEarthNet) no recoge; se puede pasar una medida con `rio_measured`. Es la línea "modelo de I/O
separado" de la fase 5 del roadmap.

Logs: `logs/kaggle/panda/single/{vit_small_patch16_224,swin_tiny_patch4_window7_224}/train_23112026_{201600,210702}`
y `logs/kaggle/panda/ddp/vit_small_patch16_224/train_23112026_222556` (2 procesos de carga).

### Pipeline (GPipe) en las dos T4 (24/11/2026)

Lote `pipeline_512` del kernel de Kaggle: ViT-B (`augreg2_in21k_ft_in1k`) a 512 px, AMP, lote
global 16, 3 épocas, semilla 42, en una sola máquina con dos T4. Se compara una T4 (`single`), el
modelo partido sin solapamiento (`model_parallel`) y el pipeline con 2, 4 y 8 micro-lotes. Tiempo:
mediana de `epoch_time_s` sin la primera época (incluye la validación). Potencia: la del
decorador `--fn energy` durante el entrenamiento, sumando las dos GPU (el run de una T4 llevaba
`--monitor` y no la midió). Uso y reloj: mediana de las muestras de sistema de los eventos.

| Estrategia | s/época | Aceleración | Ideal `m·p/(m+p−1)` | Potencia (2 GPU) | Uso GPU 0 / 1 | Reloj GPU 0 / 1 | QWK test |
|---|---|---|---|---|---|---|---|
| 1 × T4 | 462 | ×1,00 | — | — | 100 % | 720 MHz | 0,793 |
| Modelo partido | 430 | ×1,07 | ×1,00 | 110 W | 62 / 34 % | 975 / 1.268 MHz | 0,791 |
| Pipeline, m = 2 | 335 | ×1,38 | ×1,33 | 119 W | 74 / 52 % | 735 / 990 MHz | 0,780 |
| Pipeline, m = 4 | 296 | ×1,56 | ×1,60 | 125 W | 84 / 66 % | 780 / 990 MHz | 0,790 |
| Pipeline, m = 8 | 282 | ×1,64 | ×1,78 | 129 W | 88 / 74 % | 870 / 1.080 MHz | 0,787 |

- **El pipeline acelera: ×1,64 con 8 micro-lotes**, aunque la copia de activaciones entre las T4
  pase por la memoria del host (no hay P2P). El QWK no cambia más de lo que varían las semillas:
  el gradiente es el mismo que con el lote entero.
- **El modelo partido sin solapamiento ya gana un 7 % a una T4**, cuando la fórmula dice ×1. Con
  una T4 la GPU va al 100 % y el límite de 70 W le baja el reloj a 720 MHz; partida, cada GPU
  trabaja la mitad del tiempo, se queda por debajo del límite (43-53 W) y sube el reloj. Es un
  efecto del límite de potencia de la T4, no de la estrategia.
- **Las etapas no están equilibradas:** la GPU 0 va siempre más cargada que la 1 (88 % frente a
  74 % con m = 8), y eso explica parte de la distancia al ideal (×1,64 frente a ×1,78). La
  partición (`split_block=auto`, la mitad de los bloques en cada GPU) deja además en la GPU 0 la
  entrada del lote y el *patch embedding*; mover un bloque a la GPU 1 (`--split-block`) es una
  prueba pendiente, no medida.
- **Predictor.** Antes de estos runs se equivocaba en el tiempo por época un +6 a +11 % (más
  cuantos más micro-lotes) y en la potencia un −3 a −5 %: cobraba el coste fijo por paso (`d`,
  20 ms en la T4) a **cada micro-lote** e interpolaba la potencia sin medidas. Para separar las
  dos explicaciones posibles se lanzó el lote `pipeline_micro1`, con micro-lotes de **una
  imagen**:

  | Run | s/época | Potencia (2 GPU) | QWK test |
  |---|---|---|---|
  | Pipeline, m = 16, lote 16 | 287 | 132 W | 0,789 |
  | Pipeline, m = 8, lote 8 | 306 | 132 W | 0,793 |

  Con 16 micro-lotes la época es **más lenta** que con 8 (287 frente a 282 s): cada micro-lote
  tiene un coste propio, pero mucho menor que `d`. El predictor pasa a cobrar `d` una vez por
  paso más 3,4 ms por cada micro-lote extra, y la potencia por GPU crece en línea recta con la
  fracción del paso en que la GPU trabaja. Ambas cosas se ajustan con los runs de lote 16 (m = 1,
  2, 4, 8) y se comprueban con los dos de esta tabla, que no se usaron para ajustar: tiempo −5 y
  −3 % (antes +19 %), potencia +0,2 y −2 %. El valor del coste por micro-lote se ajusta sin
  estos dos runs, pero la idea de que exista salió de verlos. Detalle en
  [performance_model.md](../performance_model.md), §4.

Logs: `logs/kaggle/panda/{single,model_parallel,pipeline}/vit_base_patch16_224.augreg2_in21k_ft_in1k/`
(`train_24112026_153912`, `160621`, y `163008`, `164927`, `170648` para m = 2, 4, 8; `173602` y
`175336` para m = 16 con lote 16 y m = 8 con lote 8).

## Mosaicos más grandes: 36 tiles (26/11/2026)

**Pregunta:** ¿ve el modelo toda la biopsia? El mosaico base guarda los 16 tiles de 256 px con
más tejido; los equipos que mejor puntuaron en Kaggle usaron 36-64 tiles del mismo nivel
([research/panda.md](../research/panda.md)). Se generaron los mosaicos de 36 tiles (6×6 = 1536 px,
`prepare_panda.py --n-tiles 36`: 10 616 sin errores, 0,28 s por biopsia, 15 GB) y se midió cuánto
tejido deja fuera el de 16 (`scripts/panda_tissue_coverage.py`; los 16 tiles con más tejido del
mosaico de 36 son los del mosaico de 16):

| | Tiles con tejido (mediana) | Tejido que dejan fuera 16 tiles |
|---|---|---|
| Todas (10 616) | 36 (p25 28) | **38 %** de media |
| Karolinska | 36 | 41 % |
| Radboud | 33 | 34 % |
| Por grado ISUP (0-5) | 35-36 | 36-40 % |

- **El 91 % de las biopsias tiene más de 16 tiles con tejido** y la mediana llena los 36: el
  mosaico base no ve más de un tercio del tejido, sea cual sea el grado o el hospital.
- Podría explicar por qué 1024 px no subió el QWK (sección "Resolución 1024 px"): con los mismos 16 tiles
  se veía con más detalle el mismo tejido; la parte que falta no se miró. Los entrenamientos de
  abajo no lo confirman del todo: más tejido solo sube el QWK si además se ve con más detalle.
- El 72 % de las biopsias tiene 30 o más tiles con tejido: con 36 aún puede quedar tejido fuera
  (64 tiles de 192 px, la receta del 1.er puesto, ocupan la misma superficie con más grano).

**Dónde entrenarlo.** A 512 px y con AMP la V100 de VERODE rinde 2,2-3,1 veces lo que una T4
(barrido sintético del 26/11, [performance_model.md](../performance_model.md)), y las dos T4 de
Kaggle solo daban 1,35-1,7 veces una T4 porque sus 4 vCPU no daban abasto decodificando JPEG
(sección "Una T4 frente a dos"). Un mosaico de 36 tiles tiene 2,25 veces más píxeles: en Kaggle
mandaría todavía más la CPU, mientras que el nodo de VERODE tiene 40 núcleos, 270 GB de RAM,
32 GB de GPU y no corta a las 12 horas. **Se entrena en VERODE.** En la V100, con 8 procesos de
carga, solo la primera época (mosaicos leídos en frío del disco de red) va a ~62 img/s; con los
mosaicos ya en la caché de RAM, ViT-S entrena a ~113 img/s, lo mismo que en sintético. Con 36
tiles hay 2,25 veces más píxeles que decodificar y se usan 24 procesos.

**Experimento** (`configs/train_panda_36.yaml`, `cluster/experiments/v100_panda36.sh`): Swin-T,
el modelo de referencia, con 36 tiles reescalados a 768 px, para que cada tile quede a 128 px como
en la base y solo cambie cuánto tejido se ve. Tres semillas, más un control con 16 tiles a 512 px
en la misma V100; la comparación usa también las tres semillas locales de Swin-T con 16 tiles
(0,821 ± 0,011), porque el control de la V100 es una sola semilla.

**Resultados (26-27/11/2026).** Doce entrenamientos en la V100, todos con Swin-T salvo donde se dice,
tres semillas (42-44), 15 épocas como máximo, el mismo test; *bootstrap* emparejado de 2.000 remuestreos frente a los tres
Swin-T de 16 tiles (en la V100, el control de 16 tiles dio 0,821 con TTA × 8 0,831, frente a 0,830
y 0,828 del mismo run en local: las dos máquinas son comparables). Diferencia de QWK, media de las
tres semillas y con TTA × 8 en los dos grupos:

| Entrada | Tejido por tile | QWK | QWK con TTA × 8 | − 16 tiles [IC 95 %] | Exact. (TTA) | AUC ISUP ≥ 1 (TTA) | s/época (V100) |
|---|---|---|---|---|---|---|---|
| 16 tiles, 512 px (referencia) | 128 px | 0,821 ± 0,011 | 0,827 ± 0,004 | — | 0,701 | 0,962 | 106 |
| 36 tiles, 768 px | 128 px | 0,826 ± 0,024 | 0,833 ± 0,022 | +0,006 [−0,008; +0,022] | 0,696 | 0,971 | 212 |
| 64 tiles de 192 px, 768 px | 96 px | 0,823 ± 0,008 | 0,827 ± 0,011 | +0,001 [−0,016; +0,017] | 0,706 | 0,973 | 212 |
| **36 tiles, 1024 px** | **171 px** | **0,837 ± 0,011** | **0,845 ± 0,007** | **+0,018 [+0,002; +0,035]** | **0,726** | **0,977** | 374 |

QWK de test por semilla (sin TTA): 36 tiles a 768 px 0,849, 0,829 y 0,800; 64 tiles 0,829, 0,826
y 0,814; 36 tiles a 1024 px 0,844, 0,824 y 0,841.

- **Con Swin-T, ver más tejido mejora la detección de cáncer, no el grado.** Las tres variantes con
  más tiles suben el AUC de ISUP ≥ 1 de forma significativa (+0,009 a +0,015), pero con el mismo
  detalle por tile (768 px) el QWK no se mueve: 36 tiles a 768 px parecía mejorar con la semilla 42
  (0,849) y las otras dos semillas lo deshacen (0,829 y 0,800). Con ViT-B y SwinV2-T sí sube
  (apartado "Confirmación", abajo).
- **Más tejido y más detalle a la vez sí mejora el QWK:** 36 tiles a 1024 px (171 px por tile,
  frente a 128) da **+0,018 [+0,002; +0,035]** con TTA y +0,016 [−0,003; +0,034] sin ella, con la
  exactitud +0,025 y el AUC +0,015, todo frente a la misma referencia. Es la primera mejora de QWK
  que viene de la entrada: 1024 px con 16 tiles (sección "Resolución 1024 px") daba +0,010 sin
  significación, y 36 tiles sin más detalle, +0,006. Salvedad: de las seis comparaciones (tres
  variantes, con y sin TTA) es la única cuyo intervalo excluye el 0, y por poco (+0,002); el
  aumento de exactitud y AUC de la misma variante la respalda.
- 64 tiles de 192 px ocupan la misma superficie que 36 de 256 con un 7 % más de tejido, pero cada
  tile se ve a 96 px: no mejora a 36 tiles a 768 px.
- **Coste:** 36 tiles a 1024 px cuestan 3,5 veces la época de la base en la misma V100 (374 s
  frente a 106 s; ~1,6 h por run de 15 épocas). En Kaggle, con la CPU como límite, sería aún más.

**Otras arquitecturas con 36 tiles a 768 px** (la semilla 42 en esta tanda; las 43 y 44, en el
apartado "Confirmación"): ViT-B 0,841 y 0,851 (sin TTA y con TTA); SwinV2-T 0,848 y 0,849.

**Conjuntos, elegidos solo con la validación** (`scripts/select_ensemble.py`; el test se mira una
vez al final):

| Conjunto | Miembros | QWK val | QWK test | Exact. | AUC ISUP ≥ 1 |
|---|---|---|---|---|---|
| Mejor anterior (8 arquitecturas, 16 tiles, 23/11) | 8 | 0,859 | 0,858 | 0,728 | 0,968 |
| Por grupos, todos los runs (16, 36 y 64 tiles) | 14 | 0,868 | 0,863 | 0,755 | 0,976 |
| **Por grupos, solo runs nuevos, TTA × 8** | **2** (ViT-B 36 tiles a 768 px + Swin-T 36 tiles a 1024 px, semilla 42) | 0,876 | **0,869** | **0,762** | **0,978** |

- **El conjunto de dos modelos con TTA es el mejor resultado de PANDA en el proyecto: QWK 0,869.**
  Frente a los tres Swin-T de 16 tiles con TTA (0,836): +0,033 [+0,009; +0,057]. Frente al mejor
  conjunto anterior (8 modelos): **QWK +0,011 [−0,012; +0,032], no significativo**, pero exactitud
  +0,034 [+0,016; +0,054] y AUC +0,010 [+0,004; +0,015], los dos significativos, con cuatro veces
  menos modelos. Si se cambia el Swin-T de la semilla 42 por el de la 43 o la 44, el conjunto da
  0,865 o 0,874: no depende de esa semilla.
- El de 14 miembros (todos los runs, sin TTA) da 0,863: frente al anterior, QWK +0,005 [−0,005;
  +0,013], exactitud +0,026 y AUC +0,007 (estos dos, significativos).
- Salvedad: los dos miembros del conjunto pequeño son el mejor run de su grupo **en validación**, y
  ViT-B con 36 tiles solo tenía una semilla. Se repitió con runs independientes (apartado
  siguiente).

### Confirmación con más semillas (27-28/11/2026)

Cola `cluster/experiments/v100_panda36_confirmacion.sh` en la V100, sin fallos: semillas 43 y 44 de
ViT-B y SwinV2-T con 36 tiles a 768 px, y ViT-B con 36 tiles a 1024 px (semilla 42).

**36 tiles frente a 16 tiles en las otras arquitecturas** (tres semillas por grupo, sin TTA; las de
16 tiles son las de Kaggle, 2 × T4 con DDP y el mismo lote global, que el control del 20/11 mostró
comparable con la GPU local):

| Modelo | 16 tiles, 512 px | 36 tiles, 768 px | − 16 tiles [IC 95 %] | Exact. | AUC ISUP ≥ 1 |
|---|---|---|---|---|---|
| ViT-B | 0,822 ± 0,003 | **0,850 ± 0,009** | **+0,028 [+0,011; +0,046]** | +0,061 | +0,012 |
| SwinV2-T | 0,820 ± 0,017 | **0,844 ± 0,010** | **+0,024 [+0,007; +0,040]** | +0,014 | +0,012 |
| Swin-T (arriba) | 0,821 ± 0,011 | 0,826 ± 0,024 | +0,005 [−0,011; +0,022] | −0,009 | +0,007 |

QWK por semilla (42, 43, 44): ViT-B 0,841, 0,851 y 0,859 (con TTA 0,851, 0,855 y 0,851);
SwinV2-T 0,848, 0,852 y 0,833 (con TTA 0,849, 0,856 y 0,844). La exactitud y el AUC de ViT-B y
el AUC de SwinV2-T también suben de forma significativa.

- **En ViT-B y SwinV2-T, ver más tejido sí mejora el QWK, y mucho** (+0,024 a +0,028), sin cambiar
  el detalle por tile. Swin-T es la excepción: su resultado con 36 tiles a 768 px varía mucho
  entre semillas (0,800-0,849). La conclusión de arriba ("más tejido no basta") vale para Swin-T,
  no en general.
- Salvedad: los grupos de 16 tiles se entrenaron en Kaggle y los de 36 en la V100. Con Swin-T, la
  misma comparación en la misma V100 (control de 16 tiles: 0,821) no muestra diferencia de máquina.

**El conjunto de dos modelos con runs que no intervinieron en la elección** (las mismas dos
arquitecturas, ViT-B con 36 tiles a 768 px + Swin-T con 36 tiles a 1024 px, TTA × 8; *bootstrap*
emparejado del conjunto):

| Par | QWK test | − Swin-T × 3, 16 tiles, TTA (0,836) | − conjunto anterior de 8 (0,858) | Exact. − anterior | AUC − anterior |
|---|---|---|---|---|---|
| Semilla 42 (elegido en validación) | 0,869 | +0,033 [+0,009; +0,057] | +0,011 [−0,012; +0,032] | +0,034 | +0,010 |
| Semilla 43 | 0,870 | +0,034 [+0,012; +0,056] | +0,011 [−0,009; +0,031] | +0,031 | +0,012 |
| Semilla 44 | 0,860 | +0,024 [+0,004; +0,045] | +0,002 [−0,016; +0,020] | +0,028 | +0,012 |

- **Se confirma:** con runs independientes el par da 0,860-0,870, por encima del mejor conjunto de
  una sola arquitectura con 16 tiles (+0,024 a +0,034, significativo en los tres) y **al nivel del
  conjunto anterior de 8 modelos en QWK**, con mejor exactitud (+0,03) y AUC (+0,01) y una cuarta
  parte de los modelos. La diferencia de QWK con el conjunto de 8 no es significativa en ningún par.
- **ViT-B con 36 tiles a 1024 px** (semilla 42): 0,849 sin TTA y **0,864 con TTA**, el mejor modelo
  individual del proyecto. Una sola semilla: las 43 y 44 están en marcha (cola
  `cluster/experiments/v100_panda36_1024.sh`, desde el 28/11, con SwinV2-T a 1024 px).

**Conclusión.** Ver más biopsia es lo que más ha subido el resultado en PANDA: con 36 tiles, ViT-B y
SwinV2-T ganan +0,024-0,028 de QWK y Swin-T necesita además más detalle por tile (1024 px). Junto
con la TTA y un conjunto de dos arquitecturas distintas, el QWK de test queda en 0,860-0,870 con
runs independientes, frente a 0,794 de la línea base de noviembre.

Datos: predicciones en `/ruta/a/paravit-checkpoints/verode_runs/<run>/` (copia de
`~/paravit_runs/` de VERODE, donde quedan los checkpoints); logs en
`logs/verode/panda/single/{swin_tiny_patch4_window7_224,vit_base_patch16_224.augreg2_in21k_ft_in1k,swinv2_tiny_window8_256}/`
(`train_26112026_{203408,214254,222303,232857}`, `train_27112026_*` y `train_28112026_*`).

### Tres semillas a 1024 px y un conjunto de tres modelos (28-29/11/2026)

Cola `cluster/experiments/v100_panda36_1024.sh` en la V100 (28/11 18:38 → 29/11 10:07, sin
fallos): semillas 43 y 44 de ViT-B con 36 tiles a 1024 px y SwinV2-T con 36 tiles a 1024 px
(semilla 42). Todo con TTA × 8 y el mismo test.

**ViT-B: 1024 px frente a 768 px** (tres semillas por grupo, TTA):

| Grupo | Semillas 42 / 43 / 44 | QWK | Exact. | AUC ISUP ≥ 1 | Conjunto de las 3 semillas |
|---|---|---|---|---|---|
| ViT-B, 36 tiles, 1024 px | 0,864 / 0,858 / 0,848 | 0,857 ± 0,008 | 0,744 | 0,976 | 0,879 |
| ViT-B, 36 tiles, 768 px | 0,851 / 0,855 / 0,851 | 0,852 ± 0,002 | 0,734 | 0,967 | 0,871 |
| Diferencia [IC 95 %] | | +0,005 [−0,010; +0,020] | +0,010 [−0,004; +0,024] | **+0,008 [+0,004; +0,014]** | |

- **Más detalle por tile apenas mueve el QWK de ViT-B** (+0,005, no significativo), aunque sí el
  AUC de ISUP ≥ 1. El 0,864 de la semilla 42 era el mejor caso, no la media.
- **SwinV2-T a 1024 px** (una semilla): 0,847 sin TTA y 0,855 con TTA, frente a 0,849 ± 0,006 a
  768 px. Tampoco cambia mucho.

**Conjunto de tres modelos.** Con la elección por grupos (`scripts/select_ensemble.py --method
per-group`: el mejor run de cada grupo en validación, y se añaden grupos mientras sube el QWK de
validación), sobre los 16 runs de 36 tiles (ViT-B a 768 y 1024 px, Swin-T a 768 y 1024 px, SwinV2-T
a 768 y 1024 px), el conjunto elegido es **ViT-B a 768 px + ViT-B a 1024 px + Swin-T a 1024 px**
(QWK de validación 0,880; la selección voraz se queda en dos modelos con 0,879). Se repite con las
otras semillas, que no intervinieron en la elección (TTA, *bootstrap* emparejado del conjunto
frente al par anterior de la misma semilla):

| Semilla | Tres modelos | Par anterior (ViT-B 768 + Swin-T 1024) | Diferencia QWK [IC 95 %] | Exact. | AUC ISUP ≥ 1 |
|---|---|---|---|---|---|
| 42 (elegida) | **0,887** | 0,869 | **+0,018 [+0,001; +0,036]** | +0,011 | +0,005 |
| 43 | **0,883** | 0,870 | +0,013 [−0,003; +0,030] | **+0,016** | +0,002 |
| 44 | **0,879** | 0,860 | **+0,019 [+0,006; +0,031]** | **+0,019** | +0,003 |

- **El tercer modelo suma de forma consistente:** +0,013 a +0,019 de QWK en las tres semillas
  (significativo en dos), con mejor exactitud y AUC. El conjunto de tres queda en **0,879-0,887**.
- Promediando las nueve redes (los tres grupos con sus tres semillas) se llega a **0,891**
  (exactitud 0,785, AUC 0,984), +0,009 [−0,000; +0,020] sobre las seis del par. Es una cota de lo
  que dan más semillas, no una elección en validación.
- **Lo que no vale como comparación con el concurso:** el test de Kaggle tenía etiquetas de
  consenso de expertos y el nuestro tiene las mismas etiquetas ruidosas que el entrenamiento; los
  equipos punteros declaraban un QWK de validación cruzada de 0,86-0,90
  ([research/panda_soluciones_y_datasets.md](../research/panda_soluciones_y_datasets.md)).

Datos: predicciones en `/ruta/a/paravit-checkpoints/verode_runs/{vitb36_1024_s43,
vitb36_1024_s44,swinv2_36_1024_s42}/`; logs en
`logs/verode/panda/single/vit_base_patch16_224.augreg2_in21k_ft_in1k/train_{28112026_183905,29112026_011107}.log`
y `logs/verode/panda/single/swinv2_tiny_window8_256/train_29112026_074745.log`.

### 36 tiles a resolución completa: 1536 px (29/11/2026)

Cola `cluster/experiments/v100_panda36_1536.sh` en la V100 (29/11 05:00 → 22:34, sin fallos):
mosaicos de 36 tiles a su tamaño real (1536 px, sin reducir), como las soluciones punteras del
concurso, con ConvNeXt-T, EfficientNet-B0 y SwinV2-T (semilla 42). El lote de 16 no cabe en 32 GB:
lote 8 con dos pasos de acumulación (mismo lote efectivo) y, en SwinV2-T, *gradient checkpointing*.

| Modelo (semilla 42) | s/época | QWK val (TTA) | QWK test | QWK test (TTA) | Referencia |
|---|---|---|---|---|---|
| ConvNeXt-T | 605 | 0,863 | 0,851 | **0,854** | 16 tiles a 512 px: 0,796 ± 0,009 (sin TTA) |
| EfficientNet-B0 | 375 | 0,838 | 0,817 | 0,831 | 16 tiles a 512 px: 0,781 (sin TTA, una semilla) |
| SwinV2-T | 1.210 | 0,860 | 0,842 | 0,849 | 36 tiles: 0,849 ± 0,006 a 768 px, 0,855 a 1024 px (TTA) |

- **Las CNN ganan mucho con la biopsia a resolución completa:** ConvNeXt-T pasa de 0,796 a 0,851
  (sin TTA) y queda al nivel de los mejores transformers con 36 tiles. EfficientNet-B0, de 0,781 a
  0,817. Son una semilla y el salto mezcla dos cambios (36 tiles en vez de 16 y 1536 px en vez de
  512), así que no separa qué parte viene del tejido y qué parte del detalle.
- **SwinV2-T no gana nada con 1536 px** frente a 768 o 1024 px y cuesta 1.210 s por época (con
  *gradient checkpointing*), unas 5 h por run.

**Conjunto, elegido solo con la validación** (`scripts/select_ensemble.py`, TTA, sobre los 19 runs
de 36 tiles, los de 768, 1024 y 1536 px; *bootstrap* emparejado frente al conjunto de tres de la
semilla 42 del apartado anterior, 0,887):

| Selección | Miembros | QWK val | QWK test | Exact. | AUC ISUP ≥ 1 | QWK − 0,887 [IC 95 %] |
|---|---|---|---|---|---|---|
| Por grupos | ViT-B 768 + ConvNeXt-T 1536 + SwinV2-T 1536 | 0,888 | 0,878 | 0,767 | 0,985 | −0,010 [−0,025; +0,006] |
| Voraz (hasta 6) | los mismos + ViT-B 1024 (s43), SwinV2-T 1536 dos veces | 0,893 | 0,880 | 0,774 | 0,987 | −0,008 [−0,023; +0,008] |

- **No mejora al conjunto de tres de 768 y 1024 px.** La validación elige los runs nuevos (sube de
  0,880 a 0,888-0,893), pero en test el QWK baja un poco (no significativo) y solo el AUC de
  ISUP ≥ 1 sube (+0,003 y +0,004, significativo). Con 19 candidatos la elección empieza a ajustarse
  a la validación: el conjunto de referencia sigue siendo el de 0,879-0,887.
- **Conclusión:** a 1536 px las CNN se ponen al nivel de los transformers, lo que da diversidad
  de arquitecturas, pero el resultado en test no sube y cada run cuesta 2-5 h en la V100. No
  merece repetir semillas a esta resolución.
- El predictor se quedaba muy corto en memoria a esta resolución (estimó 8,7 GB para ConvNeXt-T y
  1,7 GB para EfficientNet-B0 a lote 8; la sonda en la V100 dio 22,4 y 15,9 GiB); de ahí salió el
  modelo de memoria por bytes guardados (`docs/performance_model.md` §3.1).

Datos: predicciones en `/ruta/a/paravit-checkpoints/verode_runs/{convnext36_1536_s42,
effb0_36_1536_s42,swinv2_36_1536_s42}/`; logs en `logs/verode/panda/single/` (ConvNeXt-T
`29112026_114300`, EfficientNet-B0 `29112026_145530`, SwinV2-T `29112026_164316`).

### Runs con el monitor de arquitectura (29-30/11/2026)

Para que la vista Architecture de la página Run muestre la figura formal de cada red con datos reales,
se entrenaron en la V100 seis redes con la config base (`train_panda.yaml`, 16 tiles a 512 px,
semilla 42, AMP) y `--monitor --trace simple --fn energy`: cada época guarda la actividad por
bloque y etapa (norma, rango efectivo, gradientes) en `events_*.jsonl` e `inspect_*/`.

| Modelo | s/época | QWK test | Misma red sin monitor (semilla 42, 16 tiles) | Sello |
|---|---|---|---|---|
| ViT-B | 194 | 0,826 | 0,822 ± 0,003 (tres semillas, Kaggle) | `29112026_223539` |
| SwinV2-T | 126 | 0,824 | 0,820 ± 0,017 (tres semillas, Kaggle) | `30112026_004311` |
| Swin-T | 111 | 0,821 | 0,830 (3060 Ti) | `30112026_000123` |
| ConvNeXt-T | 84 | 0,790 | 0,798 (3060 Ti) | `30112026_012855` |
| EfficientNet-B0 | 55 | 0,774 | 0,781 (3060 Ti) | `30112026_023926` |
| ResNet-50 | 104 | 0,694 | 0,706 (3060 Ti) | `30112026_020049` |

Los QWK quedan dentro de la variación entre semillas de los runs sin monitor y el orden de las
arquitecturas se mantiene. ConvNeXt-T paró en la época 14 por *early stopping*. Los logs, métricas y
manifiestos están en `logs/verode/panda/single/<modelo>/`. Los `events_*.jsonl` e `inspect_*/` no se
commitean (`.gitignore`); quedan en la copia local y en `~/paravit_diag/logs/verode/` de VERODE.

### HistoEncoder frente a ImageNet, a 512 px (15/12/2026)

¿Ayuda partir de un modelo preentrenado con próstata? Se compara
[HistoEncoder](../modelos/README.md#histoencoder-patología-de-próstata) con **la misma red**
(XCiT-S/16) con pesos de ImageNet. Mismas condiciones que la línea base: 16 teselas a 512 px, AMP, RTX
3060 Ti, tres semillas, sin TTA. HistoEncoder se preentrenó solo con biopsias de Helsinki y sus
autores usaron PANDA para evaluar ([arXiv:2411.11458](https://arxiv.org/abs/2411.11458)), así que no
ha visto nuestro test.

| Pesos iniciales | QWK test por semilla (42 / 43 / 44) | QWK | Exact. | AUC ISUP ≥ 1 | Conjunto de 3 (QWK) |
|---|---|---|---|---|---|
| HistoEncoder | 0,822 / 0,806 / 0,822 | 0,817 ± 0,010 | 0,662 ± 0,051 | 0,961 ± 0,000 | 0,839 |
| ImageNet | 0,823 / 0,803 / 0,816 | 0,814 ± 0,010 | 0,691 ± 0,009 | 0,953 ± 0,001 | 0,832 |
| Diferencia [IC 95 %] | | +0,002 [−0,015; +0,021] | **−0,029 [−0,045; −0,013]** | **+0,008 [+0,002; +0,014]** | +0,007 [−0,016; +0,030] |

- **En QWK empatan.** A esta resolución, el preentrenamiento con próstata no mejora la graduación.
- **Detecta algo mejor si hay cáncer:** el AUC de ISUP ≥ 1 sube en las tres semillas.
- **Acierta menos el grado exacto,** sobre todo por la semilla 43 (0,603 de exactitud), que paró en la
  época 9 y tuvo su mejor validación en la 4. Con una sola semilla tan distinta, esa diferencia hay que tomarla
  con cautela.
- Las dos quedan por encima del ViT-S de la línea base (0,794 ± 0,012), también con
  pesos de ImageNet: la mejora no viene de los pesos de próstata. Se comparan medias, sin *bootstrap*.

Runs: `logs/local/panda/single/histoencoder_prostate_s/` (`15122026_{160715,173258,185335}`) y
`logs/local/panda/single/xcit_small_12_p16_224.fb_in1k/` (`15122026_{165025,180028,193749}`).

### HistoEncoder frente a ImageNet, con 36 teselas a 1024 px (15-16/12/2026)

La misma comparación con la entrada que mejor funciona en PANDA: 36 teselas a 1024 px (171 px de
tejido por tesela), V100 de VERODE, AMP, tres semillas y la receta de los runs de Swin-T y ViT-B del
27-29/11 (`cluster/experiments/v100_histoencoder.sh`). Se evalúa sin TTA y con TTA × 8, como en las
evaluaciones finales. *Bootstrap* emparejado con `paravit compare-preds` (2000 remuestreos).

| Pesos iniciales (TTA × 8) | QWK test por semilla (42 / 43 / 44) | QWK | Exact. | AUC ISUP ≥ 1 | Conjunto de 3 (QWK) |
|---|---|---|---|---|---|
| HistoEncoder | 0,877 / 0,853 / 0,870 | 0,867 ± 0,012 | 0,769 ± 0,008 | 0,980 ± 0,001 | 0,879 |
| ImageNet | 0,853 / 0,860 / 0,872 | 0,862 ± 0,010 | 0,757 ± 0,003 | 0,975 ± 0,002 | 0,872 |
| Diferencia [IC 95 %] | | +0,005 [−0,012; +0,022] | +0,011 [−0,004; +0,026] | **+0,005 [+0,001; +0,009]** | +0,006 [−0,015; +0,028] |

Sin TTA la ventaja es mayor: QWK 0,864 ± 0,011 frente a 0,850 ± 0,009, +0,014 [−0,004; +0,032], y
en el conjunto de tres, **+0,023 [+0,002; +0,043]**. La TTA sube más al modelo de ImageNet
(+0,012) que a HistoEncoder (+0,003) y acerca a los dos.

**Por hospital la historia cambia.** El test mezcla dos centros (`data_provider`); con TTA × 8:

| Hospital | Biopsias | HistoEncoder | ImageNet | Diferencia de QWK [IC 95 %] | Diferencia de exactitud |
|---|---|---|---|---|---|
| Karolinska | 816 | 0,871 ± 0,009 | 0,822 ± 0,007 | **+0,049 [+0,018; +0,078]** | **+0,042 [+0,021; +0,061]** |
| Radboud | 774 | 0,836 ± 0,017 | 0,860 ± 0,016 | −0,025 [−0,051; +0,001] | −0,021 [−0,043; +0,001] |

A 512 px (sin TTA) el signo es el mismo, más débil: Karolinska +0,023 [−0,005; +0,052] y Radboud
−0,012 [−0,040; +0,016]. Son dos tandas de entrenamiento independientes, en máquinas distintas.

- **El preentrenamiento con próstata no mejora el QWK global**, ni a 512 ni a 1024 px. Lo que sí
  mejora en los dos experimentos es la detección de cáncer (AUC de ISUP ≥ 1, +0,005 a +0,008).
- **Ayuda mucho en un hospital y resta algo en el otro, y en el global se compensa.** En Karolinska
  gana casi 5 puntos de QWK, significativo; en Radboud pierde 2,5, en el límite.
- **Es efecto del hospital, no del grado.** Karolinska tiene más grados bajos (sección "Riesgos"),
  así que podría ser que HistoEncoder distinga mejor los grados bajos. No es así: comparando
  biopsias del mismo grado, en Karolinska acierta más en casi todos y en Radboud algo menos en todos
  (aciertos por grado, media de las tres semillas con TTA; IC 95 % por *bootstrap* de biopsias):

| ISUP | Karolinska (n) | HistoEncoder − ImageNet | Radboud (n) | HistoEncoder − ImageNet |
|---|---|---|---|---|
| 0 | 288 | **+0,059 [+0,032; +0,087]** | 145 | −0,005 [−0,039; +0,032] |
| 1 | 272 | +0,009 [−0,023; +0,039] | 128 | −0,023 [−0,081; +0,031] |
| 2 | 100 | **+0,087 [+0,020; +0,160]** | 102 | −0,029 [−0,098; +0,042] |
| 3 | 47 | **+0,106 [+0,014; +0,192]** | 138 | −0,048 [−0,104; +0,010] |
| 4 | 72 | −0,014 [−0,088; +0,060] | 115 | −0,003 [−0,058; +0,052] |
| 5 | 37 | +0,054 [−0,054; +0,162] | 146 | −0,018 [−0,064; +0,030] |

  Lo más probable es que las biopsias de Helsinki con las que se preentrenó HistoEncoder se
  parezcan más a las de Karolinska (laboratorios nórdicos; tinción y escáner). No está comprobado:
  sería confirmarlo con el color medio de las teselas de cada fuente. Para usar un modelo de base de
  patología, la lección es que su ventaja puede no trasladarse a otro hospital y que hay que
  evaluarla por centro, no solo en el global.
- **XCiT-S a 1024 px da el mismo QWK que ViT-B con un tercio del tiempo.** Frente a ViT-B con la
  misma entrada (TTA, tres semillas; sección "Tres semillas a 1024 px"):

| Red (TTA × 8) | Parámetros | s/época (V100) | QWK | Exact. | Conjunto de 3 (QWK) |
|---|---|---|---|---|---|
| ViT-B/16, ImageNet-21k | 86 M | 1185 | 0,857 ± 0,008 | 0,744 | 0,879 |
| XCiT-S/16, ImageNet | 26 M | 361 | 0,862 ± 0,010 | 0,757 | 0,872 |
| XCiT-S/16, HistoEncoder | 26 M | 361 | 0,867 ± 0,012 | 0,769 | 0,879 |

  Diferencias con ViT-B: XCiT de ImageNet +0,005 [−0,011; +0,021] de QWK; HistoEncoder +0,010
  [−0,007; +0,027] de QWK y **+0,025 [+0,009; +0,040] de exactitud**. La atención de XCiT entre
  canales crece de forma lineal con el número de *tokens* (4096 por mosaico a 1024 px), y la de ViT,
  de forma cuadrática: es la red más eficiente probada a esta resolución.
- HistoEncoder con la semilla 42 (0,877 con TTA) es el mejor modelo individual del proyecto, por
  delante de ViT-B con la misma semilla (0,864). La media de tres semillas es la cifra comparable.

Runs: `logs/verode/panda/single/histoencoder_prostate_s/` (`15122026_{161225,195717,234249}`) y
`logs/verode/panda/single/xcit_small_12_p16_224.fb_in1k/` (`15122026_180437`, `15122026_214955`,
`16122026_013502`). Predicciones con TTA en
`/ruta/a/paravit-checkpoints/verode_runs/{histo_s,xcit_in1k}_1024_s{42,43,44}/`.

### Aumento en test (TTA): giros y volteos (26/11/2026)

`eval --tta 8` promedia las probabilidades de las 8 simetrías del cuadrado (volteos y giros de
90°; `src/training/tta.py`). La histología no tiene orientación, así que el modelo debería dar lo
mismo en todas; promediar reduce el ruido de la predicción sin reentrenar. Probado con los tres
Swin-T de 16 tiles a 512 px (semillas 42-44), sobre el mismo test:

| | QWK test | Exact. | AUC ISUP ≥ 1 | Conjunto de 3 (QWK) |
|---|---|---|---|---|
| Sin TTA | 0,821 ± 0,011 | 0,694 | 0,958 | 0,829 |
| TTA × 8 | 0,827 ± 0,004 | 0,701 | 0,962 | 0,836 |

*Bootstrap* emparejado (media de las tres semillas): **QWK +0,006 [−0,005; +0,017]**, no
significativo; **AUC de ISUP ≥ 1 +0,004 [+0,002; +0,007]**, significativo, y en el conjunto,
+0,007 [−0,005; +0,020]. El signo es el mismo en las tres semillas salvo en QWK con la 42 (−0,001), y
**las semillas varían menos** (± 0,004 frente a ± 0,011). Cuesta 8 pasadas de inferencia y nada de
entrenamiento: se usa en las evaluaciones finales. No vale para imágenes con orientación
(radiografías, fotos), por eso es una opción y no el comportamiento por defecto.

## Riesgos

- **Sesgo de centro:** Karolinska concentra los grados bajos y Radboud los altos, y tiñen
  distinto. Un modelo puede acertar por el color y no por el patrón; hay que revisarlo con
  *Subgroups*. Confirmado (19/11/2026): entrenado en un solo hospital, el QWK cae 0,26-0,38 en
  el otro (ver la sección anterior).
- **Etiquetas ruidosas:** el grado ISUP de entrenamiento tiene discrepancias conocidas entre
  patólogos; ni el techo ni la comparación con la literatura son exactos.
- **Métrica:** la oficial es el kappa cuadrático ponderado (QWK). De momento se entrena como
  multiclase (entropía cruzada) y se mide el QWK; la pérdida ordinal `ce_emd`
  (`configs/train_panda_ordinal.yaml`) tiene en cuenta el orden de los grados.
