# Modelos

ParaViT-Lab no está atado a timm: el modelo se elige con `model.name` y se resuelve así
(`src/models/backbones.py`):

| `model.name` | Qué se construye |
|---|---|
| un nombre del **registro** (p. ej. `ijepa_vith14_1k`) | el `BackboneSpec` registrado con ese nombre |
| `hf:<repositorio>` (p. ej. `hf:facebook/dinov2-small`) | adaptador genérico de Hugging Face `transformers` (`AutoModel`) |
| cualquier otro (p. ej. `vit_base_patch16_224`) | un modelo de **timm**, igual que siempre |

Los configs que ya existen no cambian: todo lo que no está en el registro ni empieza por `hf:`
sigue siendo timm, con el mismo código, los mismos pesos y el mismo comportamiento.

| Nombre | Origen | Pooling | Licencia | Notas |
|---|---|---|---|---|
| cualquier ID de timm | timm | el del modelo | la del modelo | ViT, DeiT, Swin, ResNet, ConvNeXt… |
| `ijepa_vith14_1k` | `transformers` (`facebook/ijepa_vith14_1k`) | media de tokens | **CC BY-NC 4.0** | ViT-H/14, 224 px, ImageNet-1k |
| `ijepa_vith14_22k` | `transformers` (`facebook/ijepa_vith14_22k`) | media de tokens | **CC BY-NC 4.0** | ViT-H/14, 224 px, ImageNet-22k |
| `histoencoder_prostate_s` | `timm` (XCiT-S/16, pesos de HistoEncoder) | token de clase (`model.pooling: mean` lo cambia) | Apache-2.0 | 25,9 M, 384 de ancho, 224 px, DINO en teselas de próstata |
| `histoencoder_prostate_m` | `timm` (XCiT-M/16, pesos de HistoEncoder) | token de clase | Apache-2.0 | 83,9 M, 512 de ancho, 224 px |
| `matvit_{tiny,small,base}_patch16_224` | `timm` (ViT-Ti/S/B con el FFN anidado, pesos de timm) | token de clase | Apache-2.0 | modelo elástico: ver [MatViT](#matvit-ffn-anidado-modelo-elástico) |
| `matvit_*.ffn12`, `.ffn25`, `.ffn50` | `timm` (ViT con el FFN a 1/8, 1/4 y 1/2) | token de clase | Apache-2.0 | las redes pequeñas independientes del anterior |
| `hf:<repo>` | `transformers` | media de tokens (`model.pooling` lo cambia) | la del repositorio | cualquier ViT con `embeddings` y una lista de bloques (`encoder.layer`, `encoder.layers` o `layers`) |

## Cómo se usa cada tipo

**timm** (sin cambios): `model: {name: vit_small_patch16_224, pretrained: true}`.

**Backbone no timm**: requiere la dependencia opcional, que no se instala por defecto:

```bash
uv sync --extra hf        # o: pip install 'tfg-distributed-transformers[hf]'
```

```yaml
model:
  name: ijepa_vith14_1k      # o hf:facebook/ijepa_vith14_1k
  pretrained: true
  freeze_backbone: true      # sonda lineal (ver abajo)
  # pooling: mean            # 'mean' (por defecto) o 'cls'
```

Si falta `transformers`, el error lo dice y da el comando de instalación. Los tests generales no
la necesitan (usan un módulo falso); `tests/unit/test_backbones_transformers.py` prueba el
adaptador con la librería real (modelos diminutos creados desde su configuración, sin descargas)
y se salta si no está instalada.

**Descargas y seguridad.** Con `pretrained: true` se descargan los pesos del repositorio. Con
`pretrained: false` y `hf:` se sigue descargando el `config.json` (sin código ni pesos). El
proyecto nunca activa `trust_remote_code`: solo se cargan arquitecturas incluidas en
`transformers`.

**Pooling.** `mean` promedia solo los tokens de parche: excluye el `[CLS]` y los *register tokens*
(como el `avg` de timm), y en I-JEPA, que no los tiene, es la media de todos. `cls` toma el primer
token. El pooling no está en el `state_dict`: `eval.py` y el benchmark lo leen de `model.pooling`,
así que el config de evaluación debe ser el del entrenamiento.

**DDP.** El adaptador quita el *pooler* de los ViT y congela el `mask_token` de DINOv2, que la
pérdida nunca alcanza; sin eso DDP falla en la primera iteración por parámetros sin gradiente.
No hace falta `find_unused_parameters`.

## Explorar y descargar redes de timm

En la web, *Modelos* tiene la pestaña *Explorar*, con dos vistas y un buscador en todo el catálogo. Desde
la tarjeta de una red se descargan los pesos o se abre *Lanzar* con ella.

- **Todas las familias:** cada una con una frase, sus descargas, su mejor acierto en ImageNet y un dibujo.
- **Recomendadas:** estantes de redes que ningún run ha entrenado todavía y un mapa de acierto frente a tamaño.

**Cómo se lee el dibujo.** Es la red más descargada de la familia, con una columna por bloque, de la entrada a la
salida. La altura es la rejilla: en cuántas posiciones por lado divide la imagen (escala logarítmica). El color dice si
el bloque tiene atención entre posiciones. Un ViT es una banda plana, porque su rejilla no cambia; Swin y las
convolucionales bajan por escalones. La atención solo entre canales (*squeeze-excite*) no cuenta como atención.

```bash
uv run paravit.py download model <nombre_timm.con_su_etiqueta>   # p. ej. vit_base_patch16_224.augreg2_in21k_ft_in1k
```

- **Catálogo:** `src/explore/timm_catalog.json`, que prepara `scripts/build_explore_catalog.py` a
  partir de timm y de Hugging Face. Solo se descarga lo que está en él.
- **Dibujos:** `src/explore/timm_shapes.json`, que mide `scripts/build_timm_shapes.py` al construir cada red sin pesos.
  Hay que rehacerlo si cambia el catálogo. CrossViT y HRNet no tienen: sus ramas trabajan a la vez con rejillas distintas.
- **Recomendaciones:** reglas fijas (`src/explore/catalog.py`) sobre redes con licencia declarada y
  marcadas como comprobadas: se construyeron y procesaron una imagen de 224 px. Comprobada no
  significa entrenada ni validada en sus datos.
- **Descarga:** va a la caché de Hugging Face, comprueba antes el espacio libre y después el SHA-256.
- **Tamaño de entrada:** si la red solo admite un tamaño distinto de 224 px, *Lanzar* añade
  `model.img_size`.
- **Licencia:** cada red tiene la suya; algunas no permiten uso comercial.

## HistoEncoder (patología de próstata)

Modelo de base de Pohjonen et al., *HistoEncoder: A digital pathology foundation model for
prostate cancer*, Journal of Pathology Informatics 23 (2026) 100715,
[doi:10.1016/j.jpi.2026.100715](https://doi.org/10.1016/j.jpi.2026.100715) (preprint
[arXiv:2411.11458](https://arxiv.org/abs/2411.11458)); código y pesos en
[jopo666/HistoEncoder](https://github.com/jopo666/HistoEncoder), **Apache-2.0**. Es un XCiT
entrenado sin etiquetas (DINO) con 48 M de teselas de próstata a 20x, 10x y 5x. Se registran las
dos variantes que publican: `histoencoder_prostate_s` (`xcit_small_12_p16_224`) y
`histoencoder_prostate_m` (`xcit_medium_24_p16_224`).

```yaml
model:
  name: histoencoder_prostate_s    # config de ejemplo: configs/train_panda_histoencoder.yaml
  pretrained: true
  img_size: 512
```

- **No necesita dependencias extra:** la arquitectura es la de timm; solo se descargan los pesos.
- **Pesos y seguridad.** Con `pretrained: true` se bajan con `torch.hub` (a `~/.cache/torch/hub`)
  desde el Dropbox del repositorio original y se comprueba su **SHA-256**, fijado en
  `src/models/backbones.py` (calculado el 14/12/2026), al descargar y en cada construcción, antes
  de deserializar nada; si no coincide, error y se borra el fichero de la caché. Se cargan con
  `weights_only=True` y `load_state_dict(strict=True)`. (Con varios procesos de DDP todos
  verifican y descargan; no hay descarga solo en el rank 0.) Con
  `pretrained: false` no se descarga nada.
- **Pooling.** `cls` (por defecto) es el token de clase tras los bloques de atención de clase de
  XCiT; `mean` usa el `global_pool='avg'` de timm. Igual que en I-JEPA, no está en el
  `state_dict`: el config de `eval.py` debe ser el del entrenamiento.
- **Normalización.** HistoEncoder se entrenó normalizando con la media y la desviación de su
  propio dataset; aquí los transforms aplican la de ImageNet, como para el resto de modelos. Es
  una diferencia pequeña que el ajuste fino absorbe, pero conviene tenerla presente en la sonda
  lineal. No se avisa en el log porque la ficha declara la de ImageNet (los valores de HistoEncoder
  no se han verificado).
- **Resolución.** El XCiT genera la posición de forma sinusoidal y la proyecta con una
  convolución 1x1 (`pos_embed.token_projection`, con pesos, 64 a 384 canales) cuya forma no
  depende de la resolución: `model.img_size` (p. ej. 512 en PANDA) no cambia los pesos; el
  preentrenamiento fue a 224 px. Esa proyección entra en LLRD con `decay^1`.
- **LLRD.** Admitido: es un XCiT de timm, con `patch_embed` y `blocks`. Los bloques de atención de
  clase, la norma final y el token de clase van con el grupo de mayor tasa (`decay^1`), el
  embedding de parches con el menor.
- **Estrategias.** `single` y `ddp` funcionan (con `cls` todos los parámetros reciben gradiente, sin
  `find_unused_parameters`; con `mean`, `cls_token` y casi todos los bloques de atención de clase
  reciben gradiente exactamente cero —se calculan sin efecto y AdamW les aplica *weight decay*—,
  así que `cls` es lo recomendado); también `freeze_backbone` y `training.grad_checkpointing`.
  `model_parallel` y `pipeline` lo rechazan con un error claro. `fsdp` no se ha probado con él.
- **Inspección.** `--monitor` y `--xray` no se rompen, pero degradan con un aviso: no hay
  Grad-CAM y la radiografía de una muestra falla (los bloques de atención de clase del XCiT no
  tienen la forma de token que espera); el paso de entrenamiento sí se registra. La figura de
  `paravit arch` es la genérica (familia *other*).
- **Predictor.** `paravit estimate --model histoencoder_prostate_s` funciona: el perfilador
  (`src/model_profile.py`) también construye los backbones registrados, sin pesos (la misma red
  que `xcit_small_12_p16_224` y `xcit_medium_24_p16_224`).
- **Resultados en PANDA** (tres semillas, frente a la misma red con pesos de ImageNet;
  [tablas](../datasets/panda.md#histoencoder-frente-a-imagenet-con-36-teselas-a-1024-px-15-16122026)):
  mismo QWK global a 512 y a 1024 px, algo mejor en el AUC de ISUP ≥ 1, y un efecto que depende del
  hospital (+0,049 de QWK en Karolinska, −0,025 en Radboud a 1024 px). A 1024 px, XCiT-S da el QWK
  de ViT-B en un tercio del tiempo por época.

## MatViT (FFN anidado, modelo elástico)

Primera fase de los modelos elásticos ([estudio](../research/modelos_elasticos.md)): un ViT de timm
cuyo FFN (`fc1` → GELU → `fc2`) se puede usar con sus primeras `h` neuronas, `h` = dff/8, dff/4,
dff/2 o dff (`FFN_WIDTHS` en `src/models/elastic.py`, los de MatFormer). Un submodelo es el
**prefijo** de las neuronas del grande. Los parámetros llevan los nombres de timm: los pesos
preentrenados y los checkpoints de un `vit_*` cargan con `strict`.

- **`matvit_{tiny,small,base}_patch16_224`**: el ViT del mismo tamaño (mismos pesos preentrenados que
  `vit_*_patch16_224`) con el FFN elástico. En `train()` cada *forward* sortea **un** ancho,
  uniforme y el mismo en todos los bloques; en `eval()` usa el completo. El sorteo sale de
  `(semilla, nº de forwards de entrenamiento)`: los *ranks* de DDP eligen lo mismo en cada paso, el
  contador es un *buffer* (`backbone.elastic_step`, un checkpoint reanuda la secuencia) y no toca el
  estado aleatorio global. `model.backbone.set_width(w)` fija el ancho (y `None` lo suelta).
- **`matvit_*.ffn12`, `.ffn25`, `.ffn50`**: la red pequeña **real** (un ViT de timm con el
  `mlp_ratio` reducido) partiendo del prefijo de los pesos preentrenados. Sirven tal cual en
  `train`, `benchmark`, `estimate` y el perfilador; el ancho completo es el propio
  `vit_*_patch16_224`.
- **`extract_submodel(model.backbone, w)`** devuelve esa red pequeña con los pesos prefijo
  copiados de un elástico (ya entrenado): en `eval()` su salida coincide con la del elástico con
  `set_width(w)`.
- **Evaluar un checkpoint a cada ancho:** `scripts/eval.py --ffn-width all` (o `--ffn-width 0.25`,
  repetible) fija el ancho antes de evaluar, lo imprime y escribe los ficheros con la etiqueta
  (`ffn25_test_preds_<sello>.npz`, `ffn25_test_<sello>.csv`; con rutas explícitas, `<ruta>_ffn25.npz`)
  para no pisar el test normal. Con un modelo no elástico es un error.
- **Qué no hace.** `model_parallel`, `pipeline` y `fsdp` rechazan el elástico con un mensaje claro
  (su sorteo vive en el `forward` del backbone). Un ViT recortado sin reentrenar degrada: hay que
  ajustar el conjunto (MatFormer lo entrena con un ancho por paso). LLRD, `model.img_size`
  (interpolación de posiciones), `pooling`, `freeze_backbone` y `grad_checkpointing` funcionan como
  en el ViT normal.
- **Detalles que conviene saber.** Con acumulación de gradientes (`grad_accum_steps` > 1) se sortea
  un ancho **por micro-lote**, no por paso de optimizador. Con anchos < 1 el FFN usa `F.linear`
  sobre un prefijo de `fc1`/`fc2`, así que la radiografía (`--xray`) y los hooks por módulo no ven
  esas dos capas (sí el resto del bloque). `paravit benchmark` fija el ancho completo. Al evaluar
  con `--ffn-width` (también `paravit eval --ffn-width`) conviene `--threshold-from val`: el umbral
  guardado en el checkpoint se ajustó con el ancho sorteado/completo de la validación, no con el
  ancho que se evalúa.
- **Coste.** `paravit estimate --model matvit_small_patch16_224.ffn25` perfila la red pequeña; el
  coste del entrenamiento conjunto se predice con `predict_joint_training`
  ([§10 del modelo de rendimiento](../performance_model.md#10-entrenamiento-conjunto-de-un-modelo-anidado-15-18122026),
  medido en la 3060 Ti y la V100) y se mide con `scripts/elastic_cost_study.py` (lotes
  sintéticos) o con `scripts/matvit_joint_study.py` (entrenamientos reales).
- **Resultado en PathMNIST** (19/12/2026, `matvit_small_patch16_224`, 5 épocas, tres semillas en dos
  GPU; [detalle](../research/modelos_elasticos.md#resultado-del-experimento-mínimo-19122026)): un
  entrenamiento conjunto da los cuatro anchos con la calidad de las redes independientes en dff/4,
  dff/2 y dff, y 1,7-2,0 puntos menos de accuracy en dff/8, por la cuarta parte del tiempo y de la
  energía de entrenar las cuatro.

## Cómo añadir un modelo

1. **Escribir el codificador**: un `nn.Module` que reciba `(B, C, H, W)` y devuelva `(B, D)`, con
   el atributo `num_features = D`. Si quieren LLRD, que ofrezca `llrd_layout()` y devuelva
   `(parámetros del embedding, [parámetros de cada bloque], resto)` como listas de
   `(nombre, parámetro)` (ejemplo: `HFEncoder`).
2. **Registrar la ficha** en un módulo que se importe (p. ej. al final de `src/models/backbones.py`):

   ```python
   from src.models.backbones import BackboneSpec, register_backbone

   register_backbone(BackboneSpec(
       name="mi_modelo",
       source="transformers",            # 'timm' | 'transformers' | 'torch_hub'
       build=lambda cfg: MiEncoder(...), # cfg: pretrained, in_chans, img_size, pooling
       description="Qué es",
       pooling="mean", patch_size=16, default_img_size=224,
       mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
       llrd=False, license="Apache-2.0", non_commercial=False,
   ))
   ```

3. **Usarlo** con `model.name: mi_modelo` en el config. No hace falta tocar el entrenamiento,
   las estrategias ni los decoradores. (Para un repositorio de Hugging Face sin código propio
   basta `hf:<repo>`, sin registrar nada.)
4. **Probarlo** sin red: `tests/unit/test_backbones.py` simula el modelo con un módulo falso y
   `tests/unit/test_backbones_transformers.py` usa modelos diminutos de la librería real.

### Ficha en la web

La página **Modelos** enseña las redes que tienen ficha en `src/models/cards.py` (frase, familia y
artículos, en inglés y español). Un backbone registrado necesita la suya (lo comprueba un test). Tras
añadirla se miden sus cifras, en CPU y sin descargar pesos:

```bash
uv run python scripts/build_model_sheets.py mi_modelo     # escribe src/models/sheets.json
```

Una arquitectura nueva puede necesitar sus etapas en `stage_paths` y su forma de mezclar posiciones en
`mixer_of`, en el mismo script.

## Sonda lineal frente a ajuste fino

- **Ajuste fino** (por defecto): se entrena todo el modelo; con `training.llrd_decay > 0` las capas
  más profundas aprenden más despacio (LLRD).
- **Sonda lineal** (`model.freeze_backbone: true`): el codificador queda congelado (y en modo
  evaluación) y solo se entrena la cabeza `Dropout → Linear`. El optimizador recibe solo los
  parámetros con `requires_grad`, y `llrd_decay` no se aplica (el log lo avisa). Mide la calidad
  de las representaciones sin que el ajuste las tape, y es mucho más barata.

Para modelos de tipo JEPA, preentrenados sin etiquetas, la sonda lineal es la comparación
natural; el ajuste fino con LLRD es la segunda.

## Normalización de la entrada

Los transforms del dataset normalizan con la media y la desviación de ImageNet (RGB). Un
backbone que declare otras (`BackboneSpec.mean/std`) **no las recibe**: el log avisa de la
diferencia al construirlo. I-JEPA usa las de ImageNet, así que encaja. Si un modelo nuevo
necesita otras, hoy hay que ajustar los transforms del dataset; queda como mejora pendiente
para no tocar los datasets por un caso que todavía no existe.

## Limitaciones

- **Paralelismo de modelo**: solo para ViT de timm. Con un backbone registrado o `hf:` el validador
  da un error claro.
- **Canales**: los backbones de `transformers` esperan 3 canales (no sirven para datasets en
  escala de grises).
- **Resolución**: si la entrada no mide lo que el modelo espera, se interpolan los embeddings de
  posición (`interpolate_pos_encoding`); depende de que el modelo lo admita.
- **Logs y web**: la línea `Configuración:` añade `freeze_backbone=` y `backbone=` (origen). La
  validación del predictor deja fuera los runs con `freeze_backbone=true`: su coste no es el del
  ajuste completo que modela el predictor.
- **Predictor** (`paravit estimate`, `src/model_profile.py`): solo perfila modelos de timm. Para
  I-JEPA ViT-H/14 se puede estimar con el equivalente de timm `vit_huge_patch14_224`; para
  HistoEncoder, con `xcit_small_12_p16_224` / `xcit_medium_24_p16_224`.

## Licencias

Todos los pesos de I-JEPA son **CC BY-NC 4.0**: no se pueden usar con fines comerciales. Al
construir un modelo marcado como no comercial (`non_commercial=True`) el log lo avisa una vez.
Antes de registrar un modelo nuevo, comprueben la licencia de los **pesos** (a menudo distinta
de la del código) y anótenla en la ficha. Para los datasets, ver [datasets/](../datasets/README.md).

## Protocolo de comparación recomendado

Para que dos modelos se puedan comparar de forma justa (por ejemplo, JEPA frente a un ViT
supervisado en PANDA):

1. **Mismas particiones** (el `splits.csv` fijo) y mismos transforms.
2. **Tres semillas** por modelo y configuración; se compara la media ± desviación, no una sola
   ejecución (con una semilla, diferencias de ±0,02 de QWK son ruido).
3. **Métricas**: QWK en test como principal y los cortes clínicos ISUP ≥ 1 y ISUP ≥ 2
   (sensibilidad, especificidad y AUC, con `eval --save-predictions`).
4. **Sonda lineal y ajuste fino** de cada modelo, a igual resolución y número de épocas.
5. Anotar la **licencia** y el origen de los pesos junto a cada resultado.

## Arquitectura de cada modelo

`paravit arch --model <nombre>` (o la vista Run → Inside the model → Architecture) dibuja la red con la figura
formal de su familia y los números leídos del modelo real (ver
[`docs/inspeccion.md`](../inspeccion.md)). Figuras de los modelos que usa el proyecto (SVG,
generadas con `paravit arch --img-size 224`, 256 para SwinV2, y 1000 clases):

- [ViT-Ti/16](figuras/vit_tiny_patch16_224.svg): 12 bloques de dimensión 192 y 3 cabezas.
- [ViT-S/16](figuras/vit_small_patch16_224.svg): 12 bloques de dimensión 384 y 6 cabezas.
- [ViT-B/16](figuras/vit_base_patch16_224.svg): 12 bloques de dimensión 768 y 12 cabezas.
- [Swin-T](figuras/swin_tiny_patch4_window7_224.svg): cuatro etapas (2, 2, 6, 2 bloques) con
  ventana de 7 y bloques W-MSA y SW-MSA alternos.
- [SwinV2-T](figuras/swinv2_tiny_window8_256.svg): como Swin-T a 256 px, con ventana de 8,
  atención de coseno escalada y normalización posterior.
- [ConvNeXt-T](figuras/convnext_tiny.svg): stem de 4×4 y cuatro etapas (3, 3, 9, 3 bloques) con
  convolución en profundidad de 7×7.
- [ResNet-50](figuras/resnet50.svg): etapas conv2_x a conv5_x (3, 4, 6, 3 bloques Bottleneck).
- [EfficientNet-B0](figuras/efficientnet_b0.svg): tabla de nueve etapas de MBConv como en la
  Tabla 1 de Tan y Le (2019).

Para regenerarlas: `paravit arch --model <nombre> --img-size 224 --out docs/modelos/figuras/<nombre>.svg`.
