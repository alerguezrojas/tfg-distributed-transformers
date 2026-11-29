# Referencias de frontend para el panel web

Fecha de consulta de todas las fuentes: 29/11/2026. Streamlit instalado en el proyecto: 1.67.0.

Convención: "Fuente dice" es lo comprobado en la documentación citada. "Interpretación" es lo que el proyecto deduce o propone. Lo que no se pudo comprobar se marca como **no verificado**.

## 1. Alcance y límites

Se consultó documentación oficial (W&B, ClearML, Neptune, Aim, Streamlit, Carbon, Primer, Grafana). No se pudo abrir la documentación del MLflow de código abierto (la página de tracking UI devolvió 403 y la ruta en GitHub 404), así que de MLflow solo hay lo que dice su quickstart y lo que describen Databricks y Microsoft sobre su UI de MLflow. Comet se apoya en resultados de búsqueda sobre su documentación (algunos en copias alojadas por terceros), por lo que su sección es la menos firme. Ninguna documentación consultada indica colores ni iconos de estado de las herramientas. Eso solo se vería en capturas, que aquí no se han analizado, de modo que lo relativo a "cómo muestran el estado" es interpretación.

## 2. Qué hacen las herramientas del sector

### 2.1 Weights & Biases

Fuente dice:
- El proyecto tiene dos vistas: Workspace y Runs. El Workspace combina una barra lateral de runs y una rejilla de paneles agrupados en secciones. La pestaña Runs es la tabla completa, con filtro, agrupación y orden, y con columnas reordenables, fijables y ocultables. Ambas comparten la configuración de columnas.
- La barra lateral de runs tiene un icono de ojo por run (visible o no en las gráficas), un selector de color por run, búsqueda por nombre, filtros, agrupación y orden, y un contador "N selected". Se expande a tabla completa y se colapsa con Ctrl+. (Cmd+. en macOS).
- Los paneles se agrupan en secciones por el primer prefijo del nombre de la métrica (`a/b/c` va a la sección `a`). Se pueden buscar paneles por título y exportar una sección a un report.
- Estados de un run: Running (con latido reciente), Finished, Failed (salida distinta de cero) y Crashed (dejó de enviar latidos). El estado se ve en el campo State de la pestaña Overview.
- Gráfica de líneas: eje X por paso (por defecto), tiempo relativo o de pared, o rango propio. Suavizado con coeficiente de 0 a 1 y método EMA ponderada por tiempo (por defecto), media móvil, gaussiano o ninguno. Con suavizado la serie original se ve como línea tenue de fondo (se puede apagar). Opción "Ignore outliers". Por defecto se dibujan 10 runs (hasta 100 con fidelidad completa). Con agrupación se dibuja media, mediana, mínimo o máximo y una banda (mín/máx, desviación típica o error típico). Leyenda con plantilla personalizable, tooltip con valores en el cursor.
- "Color run names" está activado por defecto en las gráficas de líneas y el color se fija por run en la tabla.

Interpretación: la pieza clave es que **un run tiene un único color en toda la interfaz** (tabla, leyenda y gráficas) y un interruptor de visibilidad. Los límites por defecto (10 runs) evitan gráficas ilegibles.

Fuentes:
- https://docs.coreweave.com/models/track/project-page (la documentación de W&B redirige a este dominio)
- https://docs.coreweave.com/models/track/workspaces
- https://docs.coreweave.com/models/runs/run-states
- https://docs.coreweave.com/models/app/features/panels/line-plot/reference.md
- https://docs.wandb.ai/ref/app/features/panels/line-plot/smoothing

### 2.2 MLflow

Fuente dice (quickstart de MLflow): la UI tiene una sección "Experiments" con la lista de experimentos recientes, una tabla de runs y una página de detalle del run con resumen, métricas, hiperparámetros y etiquetas.
Databricks (que muestra MLflow) describe: vista de tabla por defecto con columnas configurables, filtro por parámetro, métrica o etiqueta, botones Compare, Delete y Add tags al seleccionar runs, y una vista de gráficas con gráficas movibles, redimensionables y ampliables a pantalla completa. Su blog sobre la UI nueva dice que se alterna entre tabla y gráficas en lugar de pulsar "compare".

Interpretación: el patrón es experimento, tabla de runs, alternar tabla/gráficas, comparar seleccionando filas. Es una jerarquía de tres niveles muy fácil de trasladar. **No verificado**: densidad, tipografía y colores concretos de MLflow OSS.

Fuentes:
- https://mlflow.org/docs/latest/ml/getting-started/quickstart/
- https://docs.databricks.com/aws/en/mlflow/visualize-runs
- https://www.databricks.com/blog/accelerate-your-model-development-new-mlflow-experiments-ui

### 2.3 TensorBoard

Fuente dice: el README indica que al pasar el ratón por una gráfica aparece una cruz con los valores de cada run en el selector de la izquierda, y que se pueden crear carpetas de etiquetas con expresiones regulares en el cuadro superior izquierdo. Las notas de versión mencionan suavizado, método de ordenación del tooltip, "ignore outliers", barra lateral de la tabla de runs redimensionable y modo oscuro. El tooltip por defecto se ordena alfabéticamente (2.11) y más tarde por distancia en píxeles en Time Series.

**No verificado**: el valor por defecto del control de suavizado (las fuentes se contradicen: 0 frente a 0,6).

Interpretación: el selector de runs a la izquierda con filtro por expresión regular y el tooltip que lista todos los runs en el cursor son patrones que Plotly cubre con `hovermode="x unified"`.

Fuentes:
- https://raw.githubusercontent.com/tensorflow/tensorboard/master/README.md
- https://github.com/tensorflow/tensorboard/blob/master/RELEASE.md

### 2.4 Aim

Fuente dice: los Explorers (Metrics, Images, Params, Scatters) comparten una barra de búsqueda con expresión Python sobre los parámetros (con modo avanzado Aim QL). En Metrics se agrupa por color, por estilo de trazo (stroke) o por gráfica (chart), con agregación (media, mediana, mín, máx) y banda (mín/máx, ± desviación, ± error, IC 95 %). Suavizado EMA por defecto o media móvil centrada, alineación del eje X por paso, época, tiempo relativo o absoluto, escala lineal o logarítmica por eje, "ignore outliers" activado por defecto, resaltado al pasar el ratón sobre el run (por defecto) o la métrica, y exportación a SVG, JPEG o PNG.

Interpretación: lo aplicable es separar "agrupar por color", "agrupar por estilo de línea" y "una gráfica por grupo" como tres controles independientes, y una barra de controles compacta junto a la gráfica.

Fuente: https://aimstack.readthedocs.io/en/latest/ui/pages/explorers.html

### 2.5 ClearML

Fuente dice: se seleccionan experimentos en la tabla, aparece una barra de acciones por lote y el botón COMPARE abre una página con pestañas Details, Hyperparameters, Scalars, Plots y Debug samples. En Details las tareas se muestran en columnas verticales alineadas campo a campo, la primera es la base, las diferencias se resaltan y hay un interruptor "Hide Identical Fields". En Scalars hay una vista Values (tabla con una fila por métrica y una columna por tarea, con selector Last, Min, Max, resaltado de extremos y descarga CSV) y una vista Graphs con superposición. Hay coordenadas paralelas y dispersión hiperparámetro-métrica con tooltip configurable. La documentación no describe los colores.

Interpretación: dos ideas muy útiles para la comparación entre runs son la tabla de valores finales con extremos resaltados y ocultar los campos idénticos para ver solo lo que difiere.

Fuente: https://clear.ml/docs/latest/docs/webapp/webapp_exp_comparing/

### 2.6 Neptune

Fuente dice: la tabla "All runs" lleva a la izquierda una columna con el ojo de visibilidad y un indicador de estado cuando el run está activo. Las columnas se añaden por ruta de atributo, se renombran, se les asigna color y formato numérico y se agrupan. Las columnas fijadas permanecen al cambiar de pestaña y se usan en la leyenda de las gráficas. Los filtros se combinan con AND y tienen operadores por tipo de dato. Pulsar una etiqueta o un propietario filtra al instante. Las vistas guardadas conservan columnas, filtros y agrupación. La pestaña Charts muestra una gráfica por métrica para los runs con el ojo activo. La documentación no describe los colores del indicador de estado.

Interpretación: "columnas fijadas = campos de la leyenda" es una decisión barata y muy buena: la leyenda de una gráfica debería mostrar los campos que distinguen los runs (pérdida, semilla, hospital), no el id.

Fuentes:
- https://docs.neptune.ai/runs_table
- https://docs.neptune.ai/compare_runs

### 2.7 Comet (solo resumen, fuentes secundarias)

Fuente dice (resultados de búsqueda sobre su documentación): para comparar se usan Panels o la tabla de experimentos. La tabla tiene botón Columns junto a filtro y orden, y permite comparar lado a lado hasta 4 experimentos con modo diff de hiperparámetros. En la UI nueva, seleccionar experimentos y pasar a la pestaña "selected" filtra paneles y tabla a esa selección. **No verificado**: página oficial de comet.com abierta. Fuente de referencia: https://www.comet.com/docs/v2/guides/experiment-management/analyze-experiments/

## 3. Design systems sobrios de referencia

### 3.1 GitHub Primer (valores comprobados)

| Token | Valor |
|---|---|
| Tamaños de texto | 0,75 / 0,875 / 1 / 1,25 / 2 / 2,5 rem (xs, sm, md, lg, xl, 2xl) |
| Pesos | 300, 400, 500, 600 |
| Interlineado | 1,25 / 1,375 / 1,5 / 1,625 / 1,75 |
| Estilos | Cuerpo medio 0,875 rem y 1,5 de interlineado. Caption 0,75 rem y 1,25. Título pequeño 1 rem peso 600. Título medio 1,25 rem peso 600. |
| Monoespaciada | `ui-monospace, SFMono-Regular, SF Mono, Menlo, Consolas, Liberation Mono, monospace` |
| Radios | 3 px, 6 px (por defecto), 12 px, pastilla 9999 px |
| Bordes | 1 px (por defecto), 2 px, 4 px |
| Alturas de control | 24, 28, 32 (medio), 40, 48 px |
| Espaciado | 2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64 px |
| Claro | texto `#1f2328`, texto atenuado `#59636e`, fondo `#ffffff`, fondo atenuado `#f6f8fa`, borde `#d1d9e0` |
| Semánticos claro | acento `#0969da`, éxito `#1a7f37`, peligro `#d1242f`, atención `#9a6700`, hecho `#8250df` |

Fuentes: https://primer.style/product/primitives/typography/, https://primer.style/product/primitives/size/, https://primer.style/product/primitives/color/

### 3.2 IBM Carbon (valores comprobados)

- Tipografía: IBM Plex Sans y IBM Plex Mono. Recomienda Light, Regular y SemiBold, y reserva SemiBold para encabezados de sección, nunca para texto largo. Escala sobre una base de 12 px (de 0,75 rem a 5,75 rem). **No verificado**: tamaños y pesos concretos de `body-compact-01` y `label-01` (están en otra página).
- Tabla de datos: alturas de fila 24, 32, 40 (por defecto) y 48 px, 64 px para la más alta. La cabecera tiene la altura de la fila. Cebreado opcional. Selección por casillas con casilla de cabecera indeterminada. Barra de acciones por lote con la altura de la fila. La barra de herramientas admite hasta cinco acciones y el resto va a un menú de desbordamiento. Búsqueda plegable tras un icono o abierta bajo el título.
- Paleta categórica por defecto (14, en este orden): `#6929c4`, `#1192e8`, `#005d5d`, `#9f1853`, `#fa4d56`, `#570408`, `#198038`, `#002d9c`, `#ee538b`, `#b28600`, `#009d9a`, `#012749`, `#8a3800`, `#a56eff`. Está "curada para maximizar el contraste entre colores vecinos".
- Estado: rojo `#da1e28` (error), naranja `#ff832b` (aviso serio), amarillo `#f1c21b` (aviso), verde `#198038` (normal).
- Los degradados se desaconsejan por accesibilidad.

Fuentes: https://carbondesignsystem.com/elements/typography/overview/, https://carbondesignsystem.com/components/data-table/usage/, https://carbondesignsystem.com/data-visualization/color-palettes/

### 3.3 Grafana (parcial)

Fuente dice: radios `sm` (casillas, insignias), `md` (campos de formulario) y `lg` (tarjetas, paneles, menús, diálogos), disponibles desde Grafana 12.3. Usa `theme.typography` y `theme.spacing()` en vez de tamaños fijos, añade bordes sutiles a tarjetas y paneles, y reserva el color primario para la acción principal de la página. **No verificado**: los valores en píxeles de radios, tipos y espaciado, y la familia tipográfica (solo la citan páginas de terceros).
Fuente: https://grafana.com/developers/plugin-tools/migration-guides/visual-design-refresh.md

## 4. Lo que estas herramientas no hacen

Ninguna documentación afirma esto de forma expresa. Es interpretación a partir de lo comprobado: los sistemas Carbon y Primer usan color solo con significado (acento, estado, categoría), bordes de 1 px en lugar de sombras marcadas, radios de 3 a 12 px, estados con texto o un punto de color, y Carbon desaconsejó expresamente los degradados. Ninguna de las páginas consultadas describe emojis ni separadores decorativos. La densidad se consigue con filas de 24 a 40 px, texto de 12 a 14 px y ayuda en el tooltip o en la documentación, no en párrafos dentro de cada sección.

## 5. Estado actual del panel (lo que ya existe)

`src/web/ui/theme.py` ya implementa una plantilla Plotly (`tfg`), una paleta categórica de 8 colores y un bloque de CSS. `.streamlit/config.toml` solo define cinco colores. Diferencias relevantes frente a la propuesta:
- El modo oscuro se logra con una capa CSS de unas 60 reglas y el propio código reconoce que "el grid de `st.dataframe` se queda claro". Streamlit 1.67 admite `[theme.light]` y `[theme.dark]` nativos, que cubren también las tablas.
- Las tarjetas llevan radio de 8 px y sombra. Primer y Carbon usan borde de 1 px sin sombra.
- La barra lateral mide 470 px fijos. W&B la hace redimensionable y plegable.
- Etiquetas de métricas en mayúsculas con espaciado. Conviene pasar a formato de oración.

## 6. Guía aplicable a Streamlit 1.67.0

### 6.1 Opciones de tema disponibles (comprobadas en la documentación de config.toml y en `streamlit/config.py` instalado)

`font`, `headingFont`, `codeFont`, `[[theme.fontFaces]]` (con `server.enableStaticServing = true`, formatos OTF, TTF, WOFF y WOFF2), `baseFontSize`, `baseFontWeight`, `headingFontSizes`, `headingFontWeights`, `codeFontSize`, `metricValueFontSize`, `baseRadius`, `buttonRadius`, `borderColor`, `showWidgetBorder`, `showSidebarBorder`, `dataframeBorderColor`, `dataframeHeaderBackgroundColor`, `dataframeHeaderTextColor`, colores semánticos (`redColor`, `greenColor`, etc., con variantes `...BackgroundColor` y `...TextColor`), `chartCategoricalColors` (lista, se repite cíclicamente), `chartSequentialColors` y `chartDivergingColors` (exactamente 10 colores) y `[theme.sidebar]` con claves propias. `[theme.light]` y `[theme.dark]` aceptan casi todas las claves, salvo `base`, `fontFaces`, `baseFontSize`, `baseFontWeight`, `metricValueFontSize`, `metricValueFontWeight` y `showSidebarBorder`.

Limitaciones: `chartCategoricalColors` solo afecta a los gráficos nativos de Streamlit y a Plotly con `theme="streamlit"`. El proyecto usa `theme=None` con su plantilla, así que la paleta debe vivir en `theme.py` y repetirse en el TOML (conviene un test que compruebe que coinciden). No se ha comprobado cómo interactúa `baseFontSize` con `rem` en los tamaños de encabezado: hay que probarlo en pantalla.

### 6.2 Propuesta de valores

Todo lo que sigue es propuesta del proyecto, construida sobre los valores verificados de Primer y Carbon, y debe validarse visualmente.

**Tipografía.** Pila de sistema para no depender de la red (el panel se usa en clúster y Kaggle): `font = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"`. Alternativa con carácter más técnico: Inter (o IBM Plex Sans) autoalojada como WOFF2 con `fontFaces`. Código: `codeFont = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"`.

| Uso | Tamaño | Peso |
|---|---|---|
| Cuerpo y tablas | 14 px (0,875 rem) | 400 |
| Texto auxiliar y etiquetas | 12 px (0,75 rem) | 400, color atenuado |
| h1 (título de página) | 1,5 rem | 600 |
| h2 (sección) | 1,125 rem | 600 |
| h3 | 1 rem | 600 |
| h4 | 0,875 rem | 600 |
| Valor de métrica | 1,5 rem | 600 |

**Paleta clara.** Fondo `#FFFFFF`, fondo secundario `#F6F8FA`, texto `#1F2328`, texto atenuado `#59636E`, borde `#D1D9E0`, acento `#2272B4` (el actual, se mantiene para no cambiar la identidad). Rejilla de gráficas `#EEF0F2`.

**Paleta oscura.** Fondo `#0F1419`, secundario `#161B22`, texto `#E6EDF3`, atenuado `#9198A1`, borde `#30363D`, acento `#4A9BD9`. Rejilla `#232A33`. Se define en `[theme.dark]` y se elimina la capa CSS oscura.

**Color por estado** (texto con un punto de color, nunca un icono):

| Estado | Color claro | Origen |
|---|---|---|
| Running | `#0969DA` | acento de Primer |
| Finished | `#1A7F37` | éxito de Primer, igual al verde de Carbon `#198038` en esencia |
| Failed | `#D1242F` | peligro de Primer |
| Crashed | `#9A6700` | atención de Primer (distingue "se perdió" de "falló") |
| Sin dato o cancelado | `#59636E` | gris atenuado |

El fondo de las insignias es el mismo color al 10 % de opacidad. Los mismos colores deben usarse en tablas, cabeceras y alertas.

**Colores de run.** Una función `run_color(run_id)` que asigne por orden de aparición un color de la paleta categórica y lo guarde en `st.session_state`, de modo que el mismo run tenga el mismo color en todas las pestañas (patrón de W&B y Neptune). Paleta de 10: la actual de 8 más dos. Para la comparación de la sección de coste se mantiene el trío apto para daltonismo (Okabe-Ito). Si se prefiere una paleta publicada, Carbon da 14 colores con contraste entre vecinos (sección 3.2).

**Bordes y radios.** `baseRadius = "4px"` para controles, `buttonRadius = "4px"`, contenedores con 6 px, borde de 1 px `#D1D9E0`, `showWidgetBorder = true`, sin sombras. `dataframeBorderColor` igual que `borderColor`, `dataframeHeaderBackgroundColor = "#F6F8FA"`.

**Tablas.** Filas de unos 32 px (Carbon "sm"), cabecera con fondo secundario, números alineados a la derecha con el mismo número de decimales por columna, columna de estado primero, columna de selección para comparar, sin cebreado salvo petición. Columnas fijadas que alimenten las leyendas (patrón de Neptune). Cuando varias tablas muestran runs, el orden y las columnas por defecto deben ser los mismos.

**Gráficas (plantilla Plotly común).** Fondo igual al de la página, sin título interno si la sección ya lo tiene, o título de 13 px alineado a la izquierda. Líneas de 1,5 a 2 px, marcadores solo con menos de unos 30 puntos. Rejilla de 1 px muy clara, sin línea de cero, ejes con marcas exteriores y texto atenuado de 11 px. Leyenda horizontal sobre el gráfico y a la derecha. `hovermode="x unified"` con borde de 1 px y sin sombra. Rejilla de 2 o 3 columnas con altura fija de 280 a 320 px. Controles por gráfica copiados de W&B y Aim: suavizado EMA con la serie original tenue de fondo, escala logarítmica opcional, ignorar valores atípicos y descarga. Suavizado por defecto desactivado (valor 0), porque con pocas épocas ocultaría datos.

**CSS mínimo.** Mantener solo lo que el tema no cubre: ancho máximo del contenedor, sidebar redimensionable (quitar el ancho fijo de 470 px y poner 320 px), pestañas con subrayado de 1 px, insignias de estado, tira de KPI con borde de 1 px y radio de 6 px, y quitar sombras de `stVerticalBlockBorderWrapper`.

### 6.3 Reglas de redacción de la interfaz

La interfaz está en inglés. Las reglas son de proyecto, no de las fuentes.
1. Etiquetas cortas en formato de oración ("Validation loss", no "VALIDATION LOSS" ni "Here you can see the validation loss"). Unidades entre paréntesis.
2. Un título de sección y, como mucho, una línea de apoyo. La explicación larga va en `help=` (tooltip) o en la documentación, no en un párrafo en cada pestaña.
3. Sin emojis ni iconos decorativos. Sin separadores "·" ni ";" en textos de interfaz. Para unir datos se usan columnas, `st.columns` o dos frases cortas. Para listas, comas o filas de tabla.
4. Estados y avisos con una palabra y un punto de color ("Running", "Failed"). Mensajes de error con qué pasó y qué hacer, sin disculpas ni exclamaciones.
5. Evitar tono promocional o de asistente: nada de "Explore", "Discover", "Let's", "Easily" ni frases como "This section shows…". Voz directa y neutra.
6. Estados vacíos con una línea que diga qué falta ("No runs selected").
7. Un mismo concepto con una sola palabra en toda la interfaz (run, no "ejecución", "experimento" y "entrenamiento" a la vez).

## 7. Pendiente de comprobar

- Capturas o demos públicas de W&B, MLflow y Neptune para confirmar colores de estado, densidad y tipografía reales (la documentación no los describe).
- Abrir la documentación de MLflow OSS (comparación de runs) con otra ruta.
- Valores de Carbon `body-compact-01` y `label-01`, y de Grafana en píxeles.
- Comportamiento de `baseFontSize` y `headingFontSizes` en rem y de `pandas.Styler` en `st.dataframe` para colorear la columna de estado: probarlo en el panel.
- Contraste (WCAG) de la paleta oscura propuesta.

## 8. Lista de URLs consultadas (29/11/2026)

- https://docs.streamlit.io/develop/api-reference/configuration/config.toml.md
- https://docs.streamlit.io/develop/concepts/configuration/theming-customize-fonts
- https://docs.coreweave.com/models/track/project-page
- https://docs.coreweave.com/models/track/workspaces
- https://docs.coreweave.com/models/runs/run-states
- https://docs.coreweave.com/models/app/features/panels/line-plot/reference.md
- https://docs.wandb.ai/ref/app/features/panels/line-plot/smoothing
- https://mlflow.org/docs/latest/ml/getting-started/quickstart/
- https://docs.databricks.com/aws/en/mlflow/visualize-runs
- https://www.databricks.com/blog/accelerate-your-model-development-new-mlflow-experiments-ui
- https://raw.githubusercontent.com/tensorflow/tensorboard/master/README.md
- https://github.com/tensorflow/tensorboard/blob/master/RELEASE.md
- https://aimstack.readthedocs.io/en/latest/ui/pages/explorers.html
- https://clear.ml/docs/latest/docs/webapp/webapp_exp_comparing/
- https://docs.neptune.ai/runs_table
- https://docs.neptune.ai/compare_runs
- https://www.comet.com/docs/v2/guides/experiment-management/analyze-experiments/ (solo resumen de búsqueda)
- https://primer.style/product/primitives/typography/
- https://primer.style/product/primitives/size/
- https://primer.style/product/primitives/color/
- https://carbondesignsystem.com/elements/typography/overview/
- https://carbondesignsystem.com/components/data-table/usage/
- https://carbondesignsystem.com/data-visualization/color-palettes/
- https://grafana.com/developers/plugin-tools/migration-guides/visual-design-refresh.md
