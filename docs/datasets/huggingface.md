# Datasets de Hugging Face (`hf_*`)

Un dataset de imágenes de [Hugging Face](https://huggingface.co/datasets) que traiga la imagen y su clase se puede
descargar y usar para entrenar sin escribir código. No hace falta cuenta.

- **Desde la web:** *Dataset* → *Explorar*, buscarlo, abrirlo y, abajo, *Entrenar con él* → *Descargar*. Al terminar,
  el botón abre *Lanzar* ya relleno.
- **Desde el terminal:** `uv run paravit.py download hub <autor>/<nombre>`. Si hay varias columnas que podrían ser la
  clase, se dice cuál: `marmal88/skin_cancer:dx`.

La descarga escribe también su config, `configs/hf_<autor>_<nombre>.local.yaml`, que git ignora. Con ella se entrena como
con cualquier otro:

```bash
uv run paravit.py train --strategy single --config configs/hf_falah_alzheimer_mri.local.yaml
```

## Qué se guarda

Hugging Face prepara cada dataset en ficheros Parquet. Se bajan de uno en uno, de una revisión fija, se comprueba su
suma y se convierten; el original no se conserva. Si se corta la conexión, sigue donde estaba; si se para la descarga,
la próxima empieza de nuevo. Queda una carpeta en
`data_roots.huggingface` del [perfil de máquina](../../configs/machines/example.yaml):

| Fichero | Contenido |
|---|---|
| `images.bin` | Las imágenes seguidas: JPEG con el lado corto de 256 px como mucho, o el fichero original si ya es pequeño |
| `index.npz` | Dónde empieza cada una, su clase y su partición |
| `meta.json` | Dataset, revisión, columna, clases, licencia, particiones y lo que conviene saber de ellas |

El nombre es `hf_<autor>_<nombre>`, con `__<columna>` al final si la columna no es la habitual. Para borrar uno basta con
borrar su carpeta y su config.

## Particiones

Se usan las del autor. Lo que no publica (validación, test o ambas) sale de train: una décima parte cada una, con
proporciones de clases parecidas y siempre las mismas imágenes. Una clase con muy pocas da al menos una a cada partición. Van juntas las que son el mismo fichero y, si el dataset lo
dice en una columna (`patient_id`, `lesion_id`…), las del mismo paciente o lesión.
Si esa columna tiene menos de diez grupos, o uno reúne más de la cuarta parte de las imágenes, no se puede y se avisa.

**Si las del autor no sirven para medir, se rehacen.** Cuando más del 10 % de su validación o de su test es el mismo
fichero que una imagen de train, se juntan todas, se quitan las repetidas y se sacan las particiones de nuevo. Le pasa,
por ejemplo, a `marmal88/skin_cancer`: 2 105 de sus 2 492 imágenes de validación están también en train.

La página del dataset lo cuenta en *Traído de Hugging Face*: qué se apartó, cuántas imágenes están repetidas, cuántas no
se pudieron leer, qué clases faltan en alguna partición y si hay licencia. Solo se detectan ficheros idénticos; una misma foto guardada con otra calidad no se
reconoce. Para eso está [`paravit copies`](copias.md), que de momento no lee estos datasets.

## Config

| Clave de `data` | Por omisión | Qué hace |
|---|---|---|
| `image_size` | 224 | Lado de la imagen que recibe la red. Se ajusta entera a un cuadrado, sin recortar. Por encima de 256 no hay más detalle: es lo que se guarda |
| `crop` | 1.0 | En entrenamiento, parte mínima de la imagen que se toma, al azar. La config generada pone 0.7 |
| `hflip` | false | En entrenamiento, voltear la mitad en horizontal. No vale si izquierda y derecha significan algo |

La métrica principal es el F1 macro. La tarea es multiclase, o multietiqueta si la columna es una lista de clases.

## Límites

- Solo los que el visor de Hugging Face puede abrir, sin cuenta ni permiso del autor.
- Si Hugging Face solo prepara la primera parte de un dataset muy grande, se baja esa parte y se avisa.
- Una clase numérica negativa (`-1`) cuenta como imagen sin clase.
- Cualquiera publica ahí: las clases, las particiones y la licencia son las que declara su autor.

## Cuánto tarda

El predictor no les pone el suelo de disco: son imágenes pequeñas en un solo fichero (de 1 300 a 1 900 por segundo con
4 procesos en el PC del autor). Comprobado en la RTX 3060 Ti el 24/12/2026, segunda época o posteriores, batch 64:

| Dataset | Red | Precisión | Predicho | Medido |
|---|---|---|---|---|
| `Falah/Alzheimer_MRI` | `vit_tiny_patch16_224` | fp32 | 9,5 s | 9,1 s |
| `Falah/Alzheimer_MRI` | `vit_tiny_patch16_224` | amp | 4,4 s | 5,3 s |
| `sasha/dog-food` | `vit_small_patch16_224` | amp | 3,8 s | 4,2 s |
| `Falah/Alzheimer_MRI` | `convnext_tiny` | amp | 12,2 s | 13,2 s |

Son épocas de pocos segundos: sirven para comprobar el orden de magnitud, no para afinar el modelo.

## Código

`src/data/hf_store.py` (la carpeta, sin torch), `src/data/hf_images.py` (ficha y lector), `src/explore/hub.py` (buscar y
mirar) y `src/explore/hub_fetch.py` (descargar, convertir y repartir).
