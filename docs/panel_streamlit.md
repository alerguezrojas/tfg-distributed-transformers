# Panel clásico (Streamlit)

Manual del panel original de ParaViT-Lab. La interfaz principal es ahora [la web](web_v2.md)
(`paravit web`); este panel se mantiene porque no necesita Node y permite importar runs.

```bash
uv run paravit.py dashboard    # → http://localhost:8501
```

La web lee `logs/` (no entrena en su propio proceso ni usa la GPU) y está organizada por
preguntas, con la navegación nativa de Streamlit arriba. Seis páginas: **Runs** (¿qué está
pasando y qué ha salido?: los runs en marcha, el mejor resultado en test de cada dataset y la tabla
de todos los runs con su veredicto), **Run** (un run, del veredicto al detalle, ver más abajo),
**Launch** (lanzar un entrenamiento, ver más abajo), **Compare** (hasta 12 runs de un mismo dataset: abre con una frase sobre quién es mejor y si la
diferencia es real, sigue la tabla de valores finales y detrás van las métricas en la mejor época
con diferencias frente a un run de referencia, la aceleración, la energía y las curvas
superpuestas), **Predictor** (abre con la respuesta para la configuración elegida y detrás, con un
control segmentado, las fórmulas, la calidad esperada, el escalado y el coste, los informes del
benchmark y la comparación con los runs) y **Dataset** (composición del
conjunto e importación de runs). Interfaz en inglés. El modo claro u oscuro sigue el del sistema o el
menú *Settings* de Streamlit (tema nativo en `.streamlit/config.toml`). Cada run tiene un color fijo
en todas las gráficas de comparación y train, val y test tienen un color fijo en toda la web; el
estado del run (Running, Finished, Failed, Stalled) se muestra como un punto de color con su nombre.

**Elegir un run y enlazarlo.** En *Runs*, una fila de filtros (dataset, entorno, modelo, estrategia
y un buscador de texto: cada palabra debe aparecer en la etiqueta, el modelo, el dataset, el entorno
o la estrategia) acota la tabla y da el recuento «N of M runs». La primera columna es legible
(modelo, precisión y fecha), y siguen el dataset, el estado (*Finished*, *Running*, *Failed*,
*Stalled*), la métrica principal de validación (la mejor), la de test si existe, la duración y una frase
que solo aparece si añade algo (el veredicto de un run en marcha, parado o fallido, o la parada temprana). Seleccionar una fila, o pulsar **Open** en un run en marcha, abre la página
*Run* de ese run. La página *Run* tiene su propio selector, con búsqueda, en la cabecera. Los
filtros se recuerdan al cambiar de página. La URL refleja el run activo: `/run?run=<sello>` (por
ejemplo `/run?run=17102026_110000`). Los enlaces de antes, `?run=<sello>&tab=<sección>`, siguen
funcionando: `overview` abre *Runs*; `live`, `inspector` y `run`, *Run*; `compare`, *Compare*;
`benchmark`, *Predictor*; `data`, *Dataset*; `launch`, *Launch*. Un enlace con un run o una sección que no existen cae
en los valores por defecto. Encima de la tabla, una línea por dataset da el mejor resultado en test
(con `paravit eval`) con la métrica principal de ese dataset, sin mezclar datasets. Los veredictos
se cachean por ruta y fecha de modificación de los ficheros del run, así que 180 runs solo cuestan
una lectura la primera vez.

**Predictor: la respuesta primero.** La página abre con una línea para la configuración que se
elige debajo (modelo, GPU, estrategia, precisión, dataset, lote y épocas), por ejemplo «vit_small on
2 x T4 (ddp): 4 min per epoch, 1 h 02 min for 15 epochs, 3.1 GB per GPU, 0.21 kWh. Typical error
15 %.», y una frase con el historial del predictor en esa GPU («Against 12 real runs on this GPU the
median time error is 13 %»). El error es la mediana del error absoluto del tiempo por época de los
runs reales de esa GPU (los que registran lo que el predictor necesita; se ignoran los de
*freeze_backbone*), y si no hay ninguno la frase lo dice. Si la configuración no cabe en memoria,
la línea empieza avisándolo. Debajo, un control segmentado con cinco vistas: *Formulas* (tiempo,
memoria y energía con las fórmulas y sus valores), *Quality* (calidad esperada, solo con prior),
*Scaling and cost* (escalado de 1 a 8 GPU y coste en la nube), *Benchmark* (un informe generado con
`paravit benchmark`, con una línea que resume sus cifras) y *Against real runs* (lo siguiente).
Solo se calcula la vista abierta.

**Estimación frente a medida.** En *Predictor → Against real runs*, el
predictor analítico recibe de cada run su propia configuración, leída de su manifiesto (o de la
línea `Configuración:`): modelo, resolución, canales, clases, tamaños de train y val, lote,
precisión, estrategia, número de GPU y nombre de la GPU. Así PANDA a 512 px se estima con los
FLOPs de 512 y no con los de 224. La tabla *Analytic estimate and measured epoch time* compara el
tiempo por época predicho (train + val) con el medido (mediana sin la primera época) y muestra el
error, el origen del throughput (tres términos con AMP, solo FLOPs en fp32) y las notas del
predictor. La GPU es la que dejó el run en su manifiesto (`env.devices`); si no la registra, se
usa el nombre del informe de benchmark del mismo modelo (y la nota lo dice) y, si tampoco hay, no
se estima y la tabla lo avisa: la web no supone una GPU. La comparación de calidad (prior de F1)
solo existe para BigEarthNet; en los demás datasets la web dice que no hay prior. El benchmark
(medido a 224 px) no se compara con runs a otra resolución, y la pestaña funciona sin informes de
benchmark. En *Estimate* la resolución también se elige con los modelos de la tabla (se perfila
al vuelo), y la precisión del predictor por hardware y régimen está en
[`performance_model.md`](performance_model.md) (§4 y §8).

**Rutas de los datos.** La web no lleva rutas fijas: busca BigEarthNet en los perfiles de
`configs/machines/` (el activo por `PARAVIT_MACHINE` o por el host, y luego los demás). Si no
encuentra el dataset en esta máquina, lo dice y muestra cifras incluidas en el código. Las clases
y los nombres de la página *Run* salen del manifiesto del run (que los escribe desde su `DatasetSpec`);
los grupos de ecosistema de las confusiones son solo de BigEarthNet.

**La web conoce el dataset y la métrica de cada run.** Los metadatos salen del manifiesto del run
(`run_*.json`), de los eventos o de la línea `Configuración:` del log, por ese orden
([detalle](eventos.md#manifiesto-del-run-run_ddmmyyyy_hhmmssjson)). Con ellos:

- **Etiqueta del run:** además de fecha, entorno, dataset, modelo y precisión, añade solo lo que
  no es el valor por defecto: `· ce_emd · seed 43 · train: karolinska · color 0.2 · 512px`
  (pérdida, semilla distinta de 42, hospital, aumentos de color, resolución distinta de 224). Así
  dos runs se distinguen en el selector, en las tablas y en *Compare*.
- **Métrica principal por run** (la de `select_by`; si falta, la del dataset): **QWK** en PANDA,
  **AUC** en MedMNIST y **F1** en BigEarthNet. Runs, Run y Compare usan su nombre y su valor,
  dibujan su curva (también `val_qwk`) y rotulan la pérdida real (BCE, CE, CE + EMD). La
  comparación con el mejor run del dataset (en el resumen de *Run*) y la línea de test por dataset
  de *Runs* nunca mezclan F1 con QWK. Si el CSV de un run antiguo no tiene la columna (p. ej.
  `val_auc`), se usa F1.
- **Paneles por dataset:** la página *Dataset* muestra solo los del dataset del run activo. BigEarthNet conserva los
  suyos (reparto, desequilibrio de clases, un parche por clase). Los demás tienen una vista
  genérica con lo que hay en `logs/`: tarea, clases (y si son ordenadas), tamaños de train y val
  del run, hospitales (`data.providers`), la distribución de clases de la validación y miniaturas
  del panel fijo del monitor (ambas salen de `inspect_<fecha>/`; si el run no lo tiene, la web lo
  dice y no inventa nada).
- **Compare abre con una frase** antes de cualquier gráfica: quién es mejor en la métrica
  principal, por cuánto y si la diferencia es real. Compara en test si todos los runs tienen
  `paravit eval` y, si no, en validación (y lo dice). Si el mejor y el segundo guardaron
  predicciones de test (`eval --save-predictions`, `test_preds_<sello>.npz` junto al log), usa el
  *bootstrap* emparejado de `src/analysis/compare.py` (QWK en tareas ordinales, exactitud en las
  demás; si son grupos de semillas, la media del grupo) y escribe «A beats B on test QWK by +0.021
  (95% CI +0.004 to +0.038)» o «No significant difference». Sin predicciones emparejadas no
  afirma significación: «No paired test predictions to tell whether the gap is real.» Con tres o
  más runs compara los dos mejores. Después añade el coste del mejor frente al segundo («it used
  half the energy and 12 % more time»). Los runs se nombran por lo que los distingue (se quita lo
  que tienen todos en común). Sigue la tabla de **valores finales** (validación, test, duración y
  energía) con el mejor de cada columna en verde y negrita y, con *Hide identical columns*
  (activo), solo los ajustes que difieren entre los runs; las columnas de resultado sin ningún valor
  se ocultan.
- **Compare** trabaja con un dataset cada vez (selector arriba) y **agrupa los runs que solo
  difieren en la semilla**: una fila por configuración con *media ± desviación típica muestral*
  de la métrica principal, la época del mejor valor, el valor final, el AUC y las épocas; las
  curvas por época se dibujan como media con una banda de ±1 desviación (con las épocas a las que
  llegan menos runs por parada temprana, cada punto promedia los runs que llegaron). El
  interruptor «Aggregate runs that differ only in the seed» las desactiva. Dos runs son «solo
  semilla distinta» si coinciden en dataset, modelo, estrategia, entorno, pérdida, hospitales,
  color, resolución, lote, lr, épocas y precisión; un run que no registra su semilla nunca se
  agrupa. La tabla pone la métrica justo después del nombre del run y añade columnas de semillas,
  hospitales, color y resolución; el radar usa las métricas que registraron los runs.

## Lanzar desde la web

La página **Launch** lanza un entrenamiento en la máquina donde corre la web (el panel escucha solo
en 127.0.0.1; para usarlo desde otro equipo, un túnel SSH). Usa el mismo comando que la CLI y
`src/jobs/`: el entrenamiento es un proceso aparte, así que cerrar el navegador no lo para. De
arriba abajo:

1. **Machine.** Las GPU que ve `nvidia-smi` (memoria usada y total, utilización, si hay procesos) y
   el perfil de máquina activo. Sin GPU solo se ofrece la estimación y el comando para copiarlo.
2. **What to train.** Config (las de `configs/` salvo `eval_*`, demo y test), modelo (uno frecuente o
   cualquier nombre de timm), estrategia, GPU, épocas, lote, precisión y semilla. Las estrategias que
   no caben en la máquina no aparecen y su motivo está en la ayuda del selector. Las GPU libres vienen
   preseleccionadas. El **registro** es *Basic* (solo la traza simple), *Full* (monitor, capas, fn e
   inspección, como el preset de `JobSpec`) o *Custom*. *Advanced options* admite las claves `--set`
   que permite `JobSpec` y, si el dataset no tiene runs previos, el número de imágenes para la
   estimación.
3. **Estimate.** Tiempo por época y total, memoria pico por GPU frente a la libre, energía y el error
   típico del predictor en esa GPU (calibrada, extrapolada o con el modelo solo de FLOPs). Se
   recalcula al cambiar cualquier campo. Si no cabe, sugiere lote menor, AMP o *grad checkpointing*.
   Con el monitor o el modo deep activos aparece **Cost of recording**: lo que costaron en runs
   anteriores del mismo modelo (si no, de su familia o los más cercanos, y lo dice), con enlaces a
   esos runs, y la medida controlada de [`inspeccion.md`](inspeccion.md). Es lo medido, no una
   predicción: sin runs comparables lo indica.
4. **Checks.** Los de `preflight()` (formulario, config, dataset, GPU existentes y libres, choque con
   otros jobs) más la memoria. Con uno en rojo el botón queda deshabilitado.
5. **Command.** El comando exacto, con `CUDA_VISIBLE_DEVICES` delante. **Launch** pide confirmación
   y no lanza dos veces el mismo comando en pocos segundos.
6. **Jobs launched from this machine.** Estado, GPU, comando, enlace al run cuando aparece su
   manifiesto, últimas líneas de `output.log` y **Stop** (con confirmación). Se refresca cada 5 s.

## La página Run: un run, del veredicto al detalle

Arriba, un selector con búsqueda. Debajo, siempre visible, el **resumen**: el estado (punto de
color y texto) con la frase del veredicto, cuatro cifras (mejor métrica de validación y su época,
test si existe, duración o fin previsto, y energía si el run usó `--fn energy`), las alertas del
veredicto (las tres primeras) y cómo queda frente al mejor run del mismo dataset («0.012 below the
best PANDA run on validation (…)»). Si el run está en marcha, el resumen y la pestaña abierta se
refrescan solos cada 5 s (solo ese bloque se vuelve a pintar) y hay una barra con las épocas hechas;
al terminar el run, una última vuelta apaga el temporizador. El veredicto sale del flujo de eventos
(`events_*.jsonl`, ver [eventos.md](eventos.md)) o, en los runs antiguos, de su CSV de épocas o de su
log; el estado *Failed* solo se distingue con eventos.

Debajo, **una sola fila de pestañas** y, dentro de cada una, como máximo un control segmentado con
sus vistas. Solo se calcula la pestaña abierta, y cada control pone primero las vistas con datos y
al final las que no los tienen (marcadas «no data»); al elegir una, una frase dice la opción de
entrenamiento que la genera (`--monitor`, `--layers confusion`, `--layers batch-monitor`,
`--fn energy`…).

| Pestaña | Vistas |
|---|---|
| **Progress** | *Curves* (métrica principal con la época del mejor valor y su valor en test, y pérdida), *Pace* (segundos por época y, con `--layers batch-monitor`, rendimiento por lote: muestras/s, espera del DataLoader y tiempo de paso) y *System* (utilización, memoria, potencia, temperatura y reloj por GPU, CPU y RAM del proceso). |
| **Errors** | *Confusion* (de `--layers confusion`: en tareas de una etiqueta, la matriz de confusión con la clase verdadera en filas, el porcentaje por fila y las muestras en cada celda, la diagonal en azul y los errores en naranja, bajo una frase con el error más frecuente y, en ordinal, el porcentaje de errores a un grado; en multietiqueta, los pares de etiquetas con *lift*) y *Per class*, *ROC and PR* (con intervalos *bootstrap* al 95 %), *Calibration* (diagrama de fiabilidad, ECE, pendiente e intercepto), *Clinical* (punto de operación de una clase con sensibilidad, especificidad, VPP, VPN y matriz 2×2), *Subgroups* (solo con `groups.npz`), *Misclassified* (peores errores y matriz de confusión con imágenes) y *Samples* (galería con filtros y trayectoria por época). |
| **Inside the model** | *Architecture* (la figura formal de la familia, coloreada por una métrica), *Layers* (mapas de calor por grupo de capas e histogramas), *Grad-CAM*, *Embeddings* (PCA o UMAP) y *Dynamics* (cartografía de datos y cambios de acierto entre épocas). |
| **Details** | *Settings* (el comando para reproducir el run, tal como lo registró el manifiesto, y su configuración), *Test set* (resultados de `paravit eval`), *Alerts* (la lista completa y filtrable de alertas de salud) y *Log*. |

Las vistas por época (las de *Errors* salvo *Confusion* y *Per class*, y las de *Inside the model*
salvo *Architecture* y *Layers*) usan un deslizador de época; por defecto sigue la última. Si el run
tiene `test_preds_<ts>.npz` (de `eval --save-predictions`), *Errors* añade un selector de fuente,
«Validation» (el monitor) o «Test» (la evaluación): en test funcionan *ROC and PR*, *Calibration*,
*Clinical* y *Subgroups* sobre las predicciones de la evaluación; en tareas ordinales, *Clinical*
añade la tabla de cortes «grado ≥ k». Los datos de inspección se generan con `--monitor`
([inspeccion.md](inspeccion.md)) y se cachean por ruta y fecha de modificación.

![Página Runs](img/web_runs.png)

![Página Run](img/web_run.png)

![Compare](img/web_compare.png)

![Estimate en la web](img/web_estimate.png)
