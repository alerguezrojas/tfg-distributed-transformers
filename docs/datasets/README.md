# Datasets

ParaViT-Lab no asume un dataset concreto: cada uno se describe con una **ficha**
(`DatasetSpec`, en `src/data/spec.py`) que se registra con un nombre. El config elige el
dataset con `data.name`; si no lo indica, se usa `bigearthnet`, así que los configs
anteriores siguen funcionando sin cambios.

| Nombre (`data.name`) | Tarea | Clases | Canales | Ficha |
|---|---|---|---|---|
| `bigearthnet` (por defecto) | multi-etiqueta | 19 | 3 | [bigearthnet.md](bigearthnet.md) |
| `medmnist_breast` | binaria | 1 | 1 | [medmnist.md](medmnist.md) |
| `medmnist_derma` | multiclase | 7 | 3 | [medmnist.md](medmnist.md) |
| `medmnist_path` | multiclase | 9 | 3 | [medmnist.md](medmnist.md) |
| `medmnist_chest` | multi-etiqueta | 14 | 1 | [medmnist.md](medmnist.md) |
| `medmnist_pneumonia` | binaria | 1 | 1 | [medmnist.md](medmnist.md) |
| `medmnist_retina` | multiclase, ordinal | 5 | 3 | [medmnist.md](medmnist.md) |
| `medmnist_blood` | multiclase | 8 | 3 | [medmnist.md](medmnist.md) |
| `medmnist_oct` | multiclase | 4 | 1 | [medmnist.md](medmnist.md) |
| `medmnist_tissue` | multiclase | 8 | 1 | [medmnist.md](medmnist.md) |
| `medmnist_organa` | multiclase | 11 | 1 | [medmnist.md](medmnist.md) |
| `medmnist_organc` | multiclase | 11 | 1 | [medmnist.md](medmnist.md) |
| `medmnist_organs` | multiclase | 11 | 1 | [medmnist.md](medmnist.md) |
| `panda` | multiclase | 6 | 3 | [panda.md](panda.md) |
| `hf_<autor>_<nombre>` (los que se traen de Hugging Face) | multiclase o multi-etiqueta | las suyas | 3 | [huggingface.md](huggingface.md) |
| `sicapv2` (solo evaluación) | multiclase | 6 | 3 | [sicapv2.md](sicapv2.md) |
| `arvaniti_tma` (solo evaluación) | multiclase | 6 | 3 | [arvaniti.md](arvaniti.md) |

`sicapv2` y `arvaniti_tma` son conjuntos de **validación externa** de los modelos de PANDA:
reutilizan su lector y su tarea (`external_spec` en `src/data/panda.py`), con una partición solo
`test` y mosaicos a la escala física de PANDA; no se entrenan.

Los subconjuntos de MedMNIST a 28 px se pueden descargar desde la web (*Dataset*, pestaña
*Explorar*) o con `uv run paravit.py download dataset <nombre>` ([detalle](medmnist.md#descarga)).
En esa pestaña también se buscan datasets de Hugging Face; los que traen la imagen y su clase se descargan y se entrena
con ellos sin escribir código ([cómo](huggingface.md)).

## Qué decide la ficha y qué decide la tarea

**La ficha del dataset** dice qué hay en los datos:
- los nombres de las clases, en el orden de las salidas del modelo;
- el número de canales de entrada;
- el tipo de tarea;
- las claves obligatorias del bloque `data:` del YAML;
- cómo se lee cada split y con qué transformaciones;
- opcionalmente, el recuento de positivos por clase, que habilita `pos_weight: auto`;
- opcionalmente, si las clases están ordenadas (`ordinal=True`, solo multiclase: un grado de
  cáncer). Añade el kappa cuadrático ponderado (`qwk`) a las métricas y permite `select_by: qwk`
  y la pérdida ordinal `ce_emd`.

**La ficha ligera** (`src/data/cards.py`, sin torch, solo para la presentación y la web) añade la
**métrica principal** (`primary_metric`: `qwk`, `auc` o `f1`), con la que la web compara los runs de
un dataset ("Mejor por dataset" y página Dataset). Es una por dataset, la del benchmark o el reto
(QWK en PANDA y los externos de próstata, F1 macro en BigEarthNet, AUC en MedMNIST) y no afecta
al entrenamiento: cada run sigue eligiendo su mejor época con `select_by`. Un dataset nuevo debe
fijarla en su ficha; sin ella la web usa la métrica más frecuente de sus runs. La ficha dice
también si el dataset **se carga entero en memoria** (`in_memory=True`, como los `.npz` de MedMNIST) o se lee de un solo
fichero de imágenes pequeñas (los `hf_*`):
entonces no se lee un fichero por imagen y el predictor no le pone el suelo de disco
([`performance_model.md`](../performance_model.md), "Dataset en memoria"). Un dataset que lee
una imagen del disco en cada `__getitem__` lo deja en `False`.

**La tarea** (`src/training/tasks.py`) dice cómo se aprende y se mide ese tipo de problema:

| Tarea | Ejemplo | Salida | Pérdida (`training.loss`) | Accuracy | Umbral óptimo |
|---|---|---|---|---|---|
| `multilabel` | BigEarthNet, radiografías de tórax | sigmoide por clase | `bce` (por defecto), `focal` | media por etiqueta | sí |
| `binary` | ¿hay tumor? | una sigmoide | `bce` (por defecto), `focal` | media por etiqueta | sí |
| `multiclass` | tipo de lesión de piel | softmax | `ce` (por defecto); con clases ordenadas, también `ce_emd` | acierto exacto | no |

Con clases ordenadas, `ce_emd` suma a la entropía cruzada la distancia EMD al cuadrado entre la
distribución predicha y la real (Hou et al., 2017): equivocarse por varios grados cuesta más que
por uno, como en el kappa cuadrático. Exactamente, para cada imagen,
`CE + w · Σ_k (F_pred(k) − F_real(k))²`, con `F` las distribuciones acumuladas y la suma sobre
las C clases sin normalizar (va de 0 a C−1); `w` es `training.emd_weight` (1,0 por defecto). La
salida y la predicción (la clase más probable) no cambian. La pérdida de `eval.py` y la del
monitor por imagen siguen siendo la entropía cruzada, así que la `val_loss` de un run `ce_emd`
no se compara con la de un run `ce` (el QWK, el F1 y la selección del checkpoint sí).

Contra las etiquetas ruidosas, cualquier pérdida admite **OUSM** (`training.ousm_k: k`; Xue et
al., 2019): en cada lote de entrenamiento se ignoran las `k` muestras con mayor pérdida, que
suelen ser las mal etiquetadas (es la versión simple, sin la re-ponderación de las muestras
difíciles que añade el artículo). Solo actúa al entrenar; la `val_loss` es la media de todas las
muestras, como sin OUSM; la pérdida de entrenamiento, en cambio, es la media sin las `k`
descartadas y queda por debajo de la de un run sin OUSM. El log lo indica con `ousm=k` en la línea
`Configuración:`. En DDP cada proceso descarta `k` de su parte del lote, y el trainer
heterogéneo no lo admite.

Las etiquetas viajan siempre como tensores `float` de forma `(N, C)`: multi-hot en
multi-etiqueta, one-hot en multiclase y `(N, 1)` en binaria. Así el mixup, los trainers y
los decoradores no necesitan saber qué tarea es.

Diagramas UML del diseño (antes y después, patrones y secuencia de un entrenamiento) en
[diagramas/multidataset/](../diagramas/multidataset/).

## Cómo añadir un dataset

1. **Crear `src/data/<nombre>.py`** con un `torch.utils.data.Dataset` que devuelva
   `(imagen, etiqueta)`: la imagen como tensor `(canales, H, W)` y la etiqueta como `float`
   de forma `(C,)`, en el formato de su tarea.
   **Recomendado:** exponer todas las etiquetas en un atributo `targets` de forma `(N, C)`
   (como `MedMNISTDataset`): así el monitor de predicciones (`--monitor`) elige un subconjunto
   de validación equilibrado por clase y las clases raras no quedan fuera de la inspección.
2. **Definir y registrar la ficha** al final del mismo fichero:

   ```python
   from src.data.registry import register_dataset
   from src.data.spec import DatasetSpec

   def _build(data_cfg: dict, split: str, transform):
       return MiDataset(data_cfg["root"], split=split, transform=transform)

   MI_DATASET = register_dataset(DatasetSpec(
       name="mi_dataset",
       description="Descripción corta",
       classes=("clase_a", "clase_b", "clase_c"),
       task="multiclass",
       in_channels=1,
       required_keys=("root",),
       build=_build,
       transforms=get_transforms,      # split -> transformaciones de ese split
   ))
   ```

3. **Añadir el módulo a `_BUILTIN_MODULES`** en `src/data/registry.py`.
4. **Escribir su ficha** en `docs/datasets/<nombre>.md` (origen, licencia, descarga,
   estructura, splits) y añadirla a la tabla de arriba.
5. **Crear un config** con `data.name: mi_dataset` y las claves de `required_keys`.
   `model.num_classes` es opcional: si se indica, el validador comprueba que coincide con
   la ficha.

No hace falta tocar el entrenamiento, las estrategias distribuidas ni los decoradores.
Con la ficha registrada, el dataset funciona también con el seguimiento en vivo, las pestañas de la página Run,
las alertas y `paravit report` ([inspeccion.md](../inspeccion.md)), que solo consultan la ficha y
la tarea. Si el dataset trae datos de los pacientes (sexo, edad, centro), conviene conservarlos:
el análisis por subgrupos los leerá de un `groups.npz` junto a las predicciones (formato en
[inspeccion.md](../inspeccion.md); falta que el monitor lo escriba).
El test `tests/integration/test_new_dataset_end_to_end.py` comprueba precisamente eso, con
un dataset multiclase de un canal y otro binario.

## Limitaciones actuales

- El **DDP heterogéneo** (GPU+CPU) normaliza una pérdida sigmoide elemento a elemento, así
  que solo admite tareas `multilabel` y `binary`.
- La pérdida **focal** y `pos_weight` existen solo para tareas sigmoide.
- Los runs de otros datasets se guardan en `logs/{env}/<dataset>/{mode}/{model}/` y la web los etiqueta con
  el nombre del dataset.
- El diseño cubre la **clasificación de imágenes 2D** (multi-etiqueta, multiclase y binaria).
  Una tarea de **segmentación o detección** cambia la forma de la salida (ya no es una fila
  `(C,)` por imagen) y exigiría ampliar la `Task` (pérdidas y métricas como Dice o IoU) y la
  cabeza del modelo; la ficha, el registro y el builder se mantendrían. Los **volúmenes 3D**
  (TAC, resonancia) necesitan cortes 2D o un modelo 3D. Más de 3 canales ya está admitido por
  el modelo (`in_channels`); solo falta el lector.
- En imagen médica, el lector debe respetar las **particiones por paciente** oficiales: si las
  imágenes de un paciente caen en train y test a la vez, los resultados salen inflados.
- El **predictor analítico** (`src/performance_model.py`) sigue calibrado con BigEarthNet
  (tamaños de split, rendimiento de lectura de TIFF, prior de calidad). Generalizarlo es la
  fase 5 del [roadmap](../roadmap.md).
