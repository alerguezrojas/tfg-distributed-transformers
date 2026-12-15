# Radiografía de un run: una muestra y un paso, capa a capa

> Diseño del 08/12/2026. Nace de la comparativa con tvis y Deepkit
> ([`research/comparativa_tvis_deepkit.md`](research/comparativa_tvis_deepkit.md), ideas 4.3, 4.5 y
> 4.7) y de la recomendación del inventario de [`inspeccion.md`](inspeccion.md) de que el modo deep
> muestree en vez de medir todos los batches. Es el **contrato** entre la captura (entrenamiento) y
> la web: los nombres y formas de los ficheros de este documento no se cambian sin actualizar las dos.

## 1. Qué problema resuelve

Hoy el interior del modelo se ve a dos escalas: el monitor resume cada bloque con unos pocos números
(RMS, entropía por cabeza, rango efectivo) y `--trace deep` mide cada módulo hoja en **todos** los
batches, triplica el tiempo (×3,0 medido) y solo deja texto en consola. Falta lo intermedio, que es
lo más visual y lo más útil para entender un run:

- **Una muestra por dentro.** Cómo cambia la representación de una imagen concreta bloque a bloque:
  qué parches concentran la energía, cuánto reescribe cada bloque cada parche y adónde mira cada
  cabeza de atención. La entropía dice *cuánto* se concentra una cabeza; el mapa dice *dónde*.
- **Un paso entero, módulo a módulo.** La distribución de activaciones y gradientes de cada módulo
  hoja y el **tiempo medido** de cada módulo y de cada bloque en un paso de entrenamiento real, sin
  pagar el ×3 del modo deep en todo el run. El tiempo por bloque, además, es el dato que falta para
  validar el predictor bloque a bloque (idea 4.3 de la comparativa).

Se llama **radiografía** porque se toma en momentos elegidos (unas pocas imágenes y un paso por
época inspeccionada), no de forma continua.

## 2. Principios (heredan los de `inspeccion.md`)

- **Observar no cambia el entrenamiento.** Sin números aleatorios, sin tocar tensores ni `.grad`;
  un test comprueba que los pesos tras entrenar son idénticos con y sin radiografía.
- **Nunca para el entrenamiento.** Cualquier error desactiva la radiografía con un aviso (una vez);
  el resto del monitor sigue.
- **Coste acotado y medido.** Fuera de los momentos de captura, los *hooks* vuelven en seguida. El
  coste real se mide (sección 7) antes de darlo por bueno; nada de estimaciones.
- **Solo rank 0**, como el resto del monitor. En paralelismo de modelo se capturan los bloques de
  cada parte con sus propios relojes (sección 4.3).
- **Lo aproximado se dice.** Cada fichero guarda cómo se midió (`timer`, `attn_query`, rejilla
  común) y la web lo muestra junto al dato.

## 3. Configuración

Sección nueva dentro de `monitor:` (necesita el monitor, como Grad-CAM):

```yaml
monitor:
  xray:
    enabled: false        # también con --xray en los scripts de entrenamiento
    samples: 4            # imágenes del panel de Grad-CAM que se siguen (las S primeras)
    attention_rows: 1     # de esas, cuántas guardan también adónde mira cada parche (pesa más)
    queries: 6            # rejilla k × k de parches de consulta para esas filas
    key_grid: 16          # las claves se agregan a lo sumo a key_grid × key_grid (suma de masa)
    step: true            # radiografía de un paso de entrenamiento por época inspeccionada
    step_batch: 10        # índice del batch capturado (evita el arranque del DataLoader)
    histogram_bins: 32
```

Se captura en las mismas épocas que el monitor de predicciones (`monitor.every`). `--xray` (o
`monitor.xray.enabled`) implica el monitor. `step_batch` cuenta desde 1; se acota al tamaño de la
época y, con acumulación de gradiente, se mueve al siguiente batch que cierra el grupo (el único que
ejecuta el optimizador). La muestra sale del panel de Grad-CAM: con `gradcam: 0` no hay muestra.

## 4. Qué se captura

### 4.1 La muestra (`xray_<EEE>.npz`, al final de la época)

Junto a la captura del monitor de predicciones, en su mismo contexto (modo `eval`, sin gradiente,
mismo *autocast* que la validación), un *forward* aparte con las `S` primeras imágenes del panel
(`monitor_set.npz`, clave `panel`). *Hooks* en la entrada y la salida de cada bloque (los mismos
nombres que el estudio por capas: ViT `blocks.N`, Swin `layers.I.blocks.J`, ResNet `layerI.J`) y,
en la `Attention` estándar de la familia ViT, en la proyección `qkv`, con el mismo recálculo del
*softmax* que ya usa la entropía (`q_norm`, `k_norm`, `scale` del módulo; `fused_attn` no
materializa la matriz).

| Clave | Forma y tipo | Significado |
|---|---|---|
| `positions` | `(S,)` int64 | Posiciones de las muestras en `monitor_set.npz` (miniatura, etiqueta y probabilidades salen de ahí y de `epoch_<EEE>.npz`) |
| `blocks` | `(B,)` str | Nombres de los bloques, en orden de profundidad, tal como los da el evento `architecture` (con el prefijo del clasificador: `backbone.blocks.N`, `backbone.layers.I.blocks.J`, `backbone.layerI.J`) |
| `grid` | `(2,)` int64 | Rejilla común `(h, w)` de los mapas: la de parches de la primera etapa |
| `token_norm` | `(S, B, h, w)` float16 | Norma L2 de cada token de parche a la salida del bloque (sin los de prefijo) |
| `token_change` | `(S, B, h, w)` float16 | `‖salida − entrada‖ / ‖entrada‖` por token: cuánto reescribe el bloque cada parche. NaN si el bloque cambia la forma de su entrada (primer bloque de cada etapa de ResNet) |
| `attn_cls` | `(S, B, H, h, w)` float16 | Atención de la consulta a cada parche, por cabeza (solo ViT estándar) |
| `attn_query` | `()` str | `cls` si hay token de clase (su fila); `mean` si no (media de las filas de parche) |
| `attn_prefix` | `(S, B, H)` float16 | Masa de atención que va a los tokens de prefijo (no está en los mapas) |
| `rollout` | `(S, h, w)` float16 | *Attention rollout* (Abnar y Zuidema, 2020) de la consulta: media de cabezas, más identidad, renormalizado y multiplicado bloque a bloque |
| `query_index` | `(G,)` int64 | Parches de consulta (rejilla `queries × queries` repartida de forma uniforme, índices en `h × w`) |
| `attn_rows` | `(R, B, H, G, kh, kw)` float16 | Adónde mira cada parche de consulta, para las `R = attention_rows` primeras muestras; claves agregadas por suma a `kh × kw ≤ key_grid`, con `kh` el mayor divisor de `h` que no supera `key_grid` (igual `kw` con `w`; si `h ≤ key_grid`, `kh = h`): cada celda reúne exactamente `h/kh × w/kw` claves. Solo claves de parche: la masa hacia los prefijos está en `attn_prefix` |
| `heads` | `()` int64 | Cabezas por bloque (`H`) |

Reglas:

- **Rejilla común.** En ViT todas las salidas tienen la misma rejilla. En Swin y CNN las etapas
  reducen la resolución: los mapas se llevan a la rejilla de la primera etapa repitiendo cada celda
  (vecino más próximo, sin inventar detalle) y la web lo indica.
- **Sin atención** en Swin (ventanas), CNN y atenciones no estándar: las claves `attn_*`, `rollout`
  y `query_index` no se escriben. La web muestra solo los mapas de tokens.
- **Tamaño.** ViT-B a 512 px (1024 parches, 12 × 12 cabezas), `S = 4`, `R = 1`: unos 1,2 MB de
  `attn_cls` y 2,7 MB de `attn_rows` por época antes de comprimir. El directorio de inspección no se
  versiona.

### 4.2 El paso (`step_<EEE>.npz`, en el batch `step_batch` de la época)

Un oyente nuevo, como `ArchitectureMonitor`: *hooks* en **todos los módulos hoja** (sin hijos),
siempre registrados pero que solo trabajan en el batch armado. Reducciones pequeñas en la GPU
durante el paso; la copia a CPU y la escritura, en el *batch hook*, fuera del tiempo del paso.

| Clave | Forma y tipo | Significado |
|---|---|---|
| `modules` | `(L,)` str | Nombre de cada módulo hoja (sin `Identity`), en orden de ejecución del *forward*; un módulo llamado varias veces en el *forward* sale una vez, con los datos de su primera llamada |
| `kinds` | `(L,)` str | Clase del módulo (`Linear`, `LayerNorm`, `GELU`, `Conv2d`...) |
| `blocks` | `(B,)` str | Nombres de los bloques (los mismos y en el mismo orden que `blocks` de 4.1); el fichero del paso se entiende sin el de la muestra |
| `block` | `(L,)` int64 | Índice del bloque en `blocks` (−1 fuera de los bloques) |
| `act` | `(L, 6)` float32 | Salida, sobre las 2 primeras imágenes: media, desviación, RMS, mínimo, máximo y fracción con \|x\| < 1e-6 |
| `act_hist` | `(L, bins)` int32 | Histograma de la salida en `[mínimo, máximo]` de cada módulo |
| `units_off` | `(L,)` float32 | En módulos de activación (ReLU, GELU, SiLU...): fracción de canales cuya salida no supera 0 en ningún token de esas imágenes (neurona apagada, la medida por neurona que pedía el inventario); NaN en el resto |
| `grad_rms` | `(L,)` float32 | RMS del gradiente que llega a la salida (dividido por la escala de AMP si ese *backward* la usó) |
| `w_rms`, `wgrad_rms` | `(L,)` float32 | RMS de los pesos y de su gradiente tras el *backward* (NaN sin parámetros) |
| `fwd_ms` | `(L,)` float32 | Tiempo del *forward* de cada módulo |
| `block_fwd_ms`, `block_bwd_ms` | `(B,)` float32 | Tiempo de *forward* y *backward* de cada bloque, sin el coste de las estadísticas que se calculan dentro de él (NaN si no se pudo medir, p. ej. el *backward* del primer bloque con el backbone congelado) |
| `step_ms` | `()` float32 | Tiempo del paso completo (*forward*, *backward* y optimizador), con el coste de la propia medida incluido |
| `overhead_ms` | `()` float32 | Coste de la propia medida: suma de los tramos que ocupan las estadísticas, el histograma y los *hooks* de gradiente (también los de módulos fuera de los bloques). `step_ms − medido − overhead_ms` es el tiempo real fuera de los módulos (optimizador, pérdida, *backward* fuera de los bloques, escalado). No incluye el coste de Python de los *hooks* antes de cada marca. Ausente en ficheros de capturas anteriores: la API da `null` |
| `timer` | `()` str | `cuda_event` o `cpu_wall` |
| `epoch`, `batch` | `()` int64 | Dónde se tomó (`epoch` es la que notifica el monitor, relativa a la sesión: con `--resume` coincide con la del fichero `epoch_<EEE>.npz`) |

### 4.3 Cómo se mide el tiempo

- **GPU:** `torch.cuda.Event(enable_timing=True)` antes y después de cada módulo; nada sincroniza
  durante el paso, los tiempos se leen en el *batch hook*. El *backward* de un bloque es el tiempo
  entre que el gradiente llega a su salida y llega a su entrada (*hooks* de tensor, que no cambian el
  gradiente). Los eventos miden tiempo de GPU; el coste de Python de los propios *hooks* puede
  aparecer como huecos entre módulos y se informa como la diferencia entre `step_ms` y la suma.
- **CPU:** `time.perf_counter` (`timer = cpu_wall`).
- En paralelismo de modelo, cada bloque se mide en su dispositivo. Con micro-lotes (`micro_batches > 1`,
  paralelismo de modelo o *pipeline*) cada módulo se ejecuta una vez por micro-lote: **los tiempos y
  los estadísticos son los del primer micro-lote** (de ahí, las `_STEP_SAMPLES` primeras imágenes de
  ese micro-lote); `step_ms` sí es el paso entero.
- Los eventos se leen tras una sincronización explícita al escribir el fichero, fuera del paso medido;
  un par de eventos ilegible (p. ej. de dispositivos distintos) da NaN con un aviso.
- Se evita capturar el mismo batch que el monitor de arquitectura (sus SVD y sincronizaciones
  inflarían los tiempos): el objetivo pasa al siguiente batch que no capture, dentro de la época; si
  no hay ninguno (p. ej. `log_batch_every: 1`), esa época no tiene paso. El `batch` guardado es el real.
- No se usa `register_full_backward_hook` (falla con operaciones *in place*, p. ej. `ReLU(inplace=True)`
  de ResNet).

### 4.4 Evento

Un evento `xray` por captura en `events_*.jsonl`: `epoch`, `files` (rutas relativas de los dos
ficheros que existan) y `seconds` (lo que tardó, para el coste de la inspección). Se documenta en
[`eventos.md`](eventos.md).

## 5. La web

Tercer modo de **Dentro del modelo**, junto a *Recorrido* y *Banco de trabajo*: **Radiografía**
(*X-ray*). Solo aparece si el run tiene ficheros `xray_*` o `step_*`. La API (sin torch, lee los
`.npz` con NumPy) expone:

- `GET /api/runs/{id}/xray`: índice (épocas con muestra y con paso, muestras con miniatura, clase
  real y predicha, bloques, rejilla, si hay atención y cómo se midió).
- `GET /api/runs/{id}/xray/sample?epoch=&sample=`: mapas de tokens, `attn_cls`, `rollout`, prefijo.
- `GET /api/runs/{id}/xray/attention?epoch=&sample=&block=&head=`: las filas de `attn_rows` de ese
  bloque y cabeza (bajo demanda; es lo que más pesa).
- `GET /api/runs/{id}/xray/step?epoch=`: la tabla de módulos, histogramas y tiempos.

Dos paneles, con la estética de la web (la figura en el panel oscuro, colores de `SLAB_HEX`):

1. **Una muestra, bloque a bloque.** La imagen y, al lado, el mapa del bloque elegido; debajo, una
   tira con el mapa de todos los bloques y su media, que sirve de deslizador de profundidad (bloque 1
   a B) y se puede reproducir paso a paso (solo al pulsar; respeta *reduced motion*). Capa del mapa:
   energía de los tokens, cuánto reescribe el bloque, atención de una cabeza o *rollout*. La escala
   de color es lineal y la leyenda dice siempre su rango: común a todos los bloques o la del propio
   mapa, a elección en energía, reescritura y atención. Por omisión, propia en la atención y común en
   las otras dos, salvo que la energía media crezca más de seis veces entre bloques (pasa en Swin:
   con la escala común los primeros bloques quedarían negros); el *rollout* y el mapa de un patch
   tienen siempre la suya. Con la atención o un patch elegido se ven las cabezas del bloque, todas en
   la escala del máximo del bloque. Clic en un parche de la imagen: adónde mira ese parche (la
   consulta guardada más cercana, marcada). Las notas sobre la rejilla solo salen cuando aplican.
   Encima, clase real, predicha y probabilidad.
2. **Un paso, módulo a módulo.** El paso dibujado a escala (forward fuera de los bloques, forward de
   cada bloque, backward de cada bloque, resto y coste de medir); una matriz módulo × bloque con la
   medida que se elija (tiempo, RMS de activación o gradiente, neuronas apagadas), cuyas celdas abren
   la ficha del módulo; y la lista completa con histogramas, por profundidad o por tiempo. Los
   tiempos van siempre en escala lineal. El tipo de reloj se dice siempre.

Textos en inglés y español según [`web_idiomas.md`](web_idiomas.md); términos como *rollout*,
*token* o *RMS* se quedan en inglés, y *head* es "cabeza" (el glosario traduce "attention head").

## 6. Relación con lo que ya existe

- **Monitor de arquitectura:** sigue igual (resumen de cada N batches que alimenta recorrido y banco).
  La radiografía no lo sustituye: da el detalle en momentos elegidos.
- **`--trace deep`:** no cambia en esta fase. Si la radiografía cumple, el siguiente paso es que el
  modo deep la use (muestrear en vez de medir cada batch) y retirar `--layers hooks`, como ya
  recomendaba el inventario.
- **Predictor:** `block_fwd_ms`/`block_bwd_ms` son medidas, no predicciones. Compararlas con el reparto
  por bloque del predictor es un estudio aparte, con su separación de calibración y validación.

## 7. Cómo se da por bueno

1. Tests en CPU: formas y tipos del contrato, atención recalculada igual a la materializada
   (`fused_attn = False`), *rollout* que suma 1, pesos idénticos con y sin radiografía, Swin y
   ResNet sin claves de atención, un fallo dentro de un *hook* que desactiva sin parar.
2. Un run real corto en la RTX 3060 Ti con y sin radiografía (mismo modelo, dos repeticiones):
   sobrecoste medido por época, añadido a la tabla del inventario de `inspeccion.md`.
3. Auditoría de la web contra los `.npz` crudos de ese run (cifras, escalas, orientación de los
   mapas sobre la imagen) antes de enseñarla.

## Referencias

- Abnar, S. y Zuidema, W. (2020). *Quantifying Attention Flow in Transformers*. ACL 2020.
  arXiv:2005.00928.
- Dosovitskiy, A. et al. (2021). *An Image is Worth 16x16 Words*. ICLR 2021 (mapas de atención por
  cabeza y distancia media de atención, Fig. 7).
