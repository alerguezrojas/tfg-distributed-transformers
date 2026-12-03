# PANDA: soluciones del concurso, cómo compararse y datasets externos de próstata

> Revisión para decidir cómo acercar ParaViT-Lab a los mejores resultados de PANDA y con qué datasets
> probar la generalización. Fecha de consulta de todas las fuentes: 29/11/2026. Complementa
> [`panda.md`](panda.md) (dataset, licencia, ViT y modelos de fundación, sesgo de centro) y
> [`medicion_clinica_prostata.md`](medicion_clinica_prostata.md) (Gleason, ISUP, QWK, validación
> externa); aquí no se repite lo que ya está en ellos.
>
> Convenciones: las cifras son **las que dan los autores** de cada fuente, con su configuración. La
> interpretación propia va marcada como tal. Lo que no se ha podido abrir o contrastar se marca
> *no verificado*. Las cifras de ParaViT-Lab salen de [`datasets/panda.md`](../datasets/panda.md).

Resumen en cuatro líneas:

1. Los ganadores no usaron nada exótico: una EfficientNet sobre un mosaico de 36-64 tiles con más
   resolución de la que usamos nosotros, etiquetas limpiadas, y conjuntos de modelos diversos. Los
   propios autores dicen que modelos simples puntúan 0,91-0,92 en el privado.
2. **El 0,94 de Kaggle no es comparable con nuestro 0,88**: su test tenía etiquetas de consenso de
   expertos; el nuestro tiene las mismas etiquetas ruidosas que el entrenamiento. La cifra
   comparable es el QWK de validación cruzada (0,86-0,90 según los equipos).
3. El plan con mejor relación mejora/coste empieza por tres comprobaciones sin entrenar (duplicados,
   umbrales, reponderar el test) y por una réplica de la receta de PND a 36 tiles.
4. Para validación externa, el mejor ajuste es **PAR** (biopsias con ISUP, CC BY 4.0, por
   subconjuntos) y, para empezar sin fricción, **SICAPv2** (2,2 GB, descarga directa).

## 1. Soluciones ganadoras y del grupo de cabeza

### 1.1 Qué se ha podido abrir y qué no

| Fuente | Estado |
|---|---|
| Diapositivas del equipo PND (1.º) [2] | Abiertas (texto completo exportado); es la fuente más rica |
| Repositorio PND [3] | Abierto |
| *Winning Model Documentation* de Save The Prostate (2.º) [4] | Abierto (PDF del repositorio del equipo); documento oficial de la competición, con las cinco personas del equipo |
| Resúmenes del taller MICCAI de los equipos [5], capítulo de tesis de Bulten [6], artículo de *Nature Medicine* [1] | Abiertos |
| Repositorios de iafoss (11.º) [7], ChienYiChi (8.º) [8], BarelyBears (6.º) [9], código base del 3.º [10] | Abiertos |
| **Discusiones de Kaggle de cada solución** (169143, 169108, 169232, 169230, 169114, 169205, 169303, …) | **No legibles**: Kaggle devuelve solo el título. Los enlaces salen del índice de [12] y de los repositorios; el contenido de esos textos no está verificado |
| Cuadernos (*kernels*) de iafoss y de Qishen Ha | No legibles; solo se conocen por sus títulos y por lo que cuentan [2] y [7] |

Del 3.er puesto (Mikhail Druzhinin) no hay descripción abierta; solo el *script* de partida [10].

### 1.2 Entrada y arquitectura

"Nivel 1" es la reducción ×4 del TIFF de PANDA (~2 µm/píxel). Según Bulten [6], "prácticamente
todas" las soluciones usaron esa resolución intermedia (~5x); PND lo confirma: "muchos jugadores
usaron el nivel 1" [2].

| Equipo (puesto privado) | Tiles y selección | Cómo codifica | Arquitectura |
|---|---|---|---|
| **PND (1.º)** [2][3] | Nivel 1. Modelo 1: 36 tiles de 256 px; modelo 2: 64 de 192 px. Se parte en rejilla, se ordenan por valor de píxel y se quedan los más oscuros (más tejido). Entrada final 3×1536×1536 | **Mosaico único** (tiles pegadas en una imagen), CNN y *pooling* global | M1: EfficientNet-B0, avg-pool. M2: EfficientNet-B1, GeM. Según ellos, backbones mayores (ResNeXt) sobreajustaron |
| **Save The Prostate (2.º)** [4][5] | Nivel 1 (algunos modelos, ½ del nivel 0). 144 tiles de 128 px pegadas (Xie29); 48 de 192 px y luego 32 de alta resolución elegidas por atención (R Guo); 49 y 81 tiles (DrHB); 49 tiles (CatEek) | Mezcla: Xie29, mosaico único; los otros tres, **tiles por separado** con atención, bloque SE o *reshape* a rejilla. Dicen que ambas entradas dan resultados parecidos | EfficientNet (Xie29, noisy-student, GeM), SE-ResNeXt50 con atención + max (Guo), ResNet-34 + SE (DrHB), ResNeXt50 con GroupNorm y *weight standardization*, lote 1 (CatEek) |
| 3.º (Druzhinin) [10] | *Script* de partida: 36 tiles de 256 px | Mosaico (según el nombre del *script*) | EfficientNet-B0. El *script* es la base declarada de la solución, no su versión final: *no verificado* |
| BarelyBears (6.º) [5][9] | 64 tiles de 224 px (tras iafoss) | MIL: tiles por separado, concatenación y *pooling* | SE-ResNeXt50 (el mejor backbone); conjunto de cuatro redes MIL |
| ChienYiChi (8.º) [5][8] | 16, 20 o 36 tiles de 256 px; en dos fases, un modelo con atención elige las mejores tiles | Tiles por separado + **NetVLAD** | EfficientNet-B0/B4, ResNeXt50, ResNet34, RegNetY-800m |
| iafoss (11.º) [5][7] | 16 tiles de 128 px (por el nombre del *kernel*); *no verificado* | *Concatenate tile pooling* (entrenamiento extremo a extremo con la etiqueta de la biopsia) | CNN; preentrenamiento a baja resolución |

Otros del grupo de cabeza, solo por el resumen del taller [5]: UCLA (0,9286), MIL en dos fases con
atención más LightGBM y XGBoost; Grechka (0,9283), DenseNet121 por tile + GRU; Aksell (0,9274),
segmentación de tiles + autoatención + multitarea.

### 1.3 Pérdida, ruido, entrenamiento, TTA y puntuación

| Equipo | Cabeza y pérdida | Limpieza de etiquetas | Épocas y aumentos | TTA, *folds*, conjunto | QWK privado (público) |
|---|---|---|---|---|---|
| **PND** [2][3] | Etiquetas binarias acumulativas (ISUP 2 → [1,1,0,0,0]); ISUP = suma de las 5 salidas con umbrales fijos 0,5/1,5/2,5/3,5/4,5. M2 añade el primer patrón de Gleason como salida auxiliar (10 salidas) | Un modelo OOF de 5 *folds* (EfficientNet-B1) y se quitan las biopsias con diferencia predicción-etiqueta mayor que un umbral. **M1: umbral 1,6 → 596 (5,6 %; 445 Radboud, 151 Karolinska). M2: umbral por centro y grado para quitar el 20 % de Radboud → 1.488 (14,0 %; 1.153 Radboud, 335 Karolinska).** Ablación suya: 0,892/0,916 → 0,901/0,932 (público/privado) | Coseno, 20 épocas (M1) y 30 (M2). *Cutout* y *mixup* en M1; *mixup* y *CutMix* no ayudaban antes de limpiar | TTA: modo de tile, volteos y transposición. 5 *folds* por modelo (en M2, los 3 mejores por el público). **Los *folds* se hacen con duplicados agrupados por hash de imagen (umbral 0,9)** | **0,940 (0,904)**. Modelos sueltos: 0,936 y 0,934 (0,882 y 0,900); la diapositiva no dice cuál es cuál |
| **Save The Prostate** [4] | Regresión (MSE); Xie29: Huber (δ=1) en Radboud y MSE en Karolinska; DrHB: dos cabezas (clasificación + regresión, salida de regresión escalada con sigmoide a (−1, 6)); Guo: tres cabezas (regresión, clasificación, benigno/canceroso por tile) | Quitan portaobjetos con marcas de rotulador y con etiqueta y máscara incoherentes. Guo: etiquetas suavizadas = 0,3 × predicción OOF + 0,7 × etiqueta. Xie29: saltar las muestras de Radboud con error absoluto > 4 mejoraba el privado | Un ciclo / coseno / *reduce on plateau* según la persona; jitter H&E, contraste y brillo, volteos, giros, *cutout* | Conjunto ponderado a mano por CV y por el público. Entrenamientos de 3 a 18 h por modelo (TPU o GPU de 2019) | **0,9377** (0,9209 según [11]) |
| 3.º [10] | *Script*: 5 salidas binarias con `BCEWithLogitsLoss`, ISUP = suma de sigmoides redondeada | — | Adam 3e-4, coseno, **32 épocas**, FP16, lote 4; inversión, recorte aleatorio, giros, jitter HSV leve | — | no verificado |
| **BarelyBears (6.º)** [5][9] | Regresión ordinal con pérdida **CORAL** | **OUSM** (descarta las k muestras de mayor pérdida del lote, activo tras 5 épocas) y 10 semillas para marcar ruido; mejor: ratio 0,10 y k=1 | ShiftScaleRotate a nivel de imagen y de tile, volteos, *dropout* | Conjunto de 4 redes MIL. Progresión en el público: 0,87 → 0,89 (OUSM) → 0,90 (aumentos) → 0,91 (marcar ruido) | 0,9326 |
| **ChienYiChi (8.º)** [5][8] | Probaron clasificación, regresión y regresión ordinal; **la mejor fue regresión** | No descrita | Mejor época entre la 22 y la 29 | **TTA ×8**; CV local de 0,86 a 0,90 según la corrida | 0,9323 (mejor corrida suelta: 0,920) |
| **iafoss (11.º)** [5][7] | No descrita en la fuente abierta | **Autodestilación progresiva de etiquetas** y eliminación de ruidosas (el resumen cifra el ruido de las etiquetas en 0,853 de QWK [5]) | *Tile cutout* propio; preentrenamiento a baja resolución | 5 conjuntos de 4 *folds*; voto mayoritario. Configuración básica: 0,932 ± 0,002 privado / 0,910 ± 0,004 público (mejor suelta 0,938/0,916) | 0,9301 |

Notas de coherencia:

- El resumen de PND en [3] y en [5] da 0,940 y 0,9409; la Tabla 3 de [11] da 0,9408. Es redondeo; se
  usa 0,940-0,941.
- [`panda.md`](panda.md) escribe "umbral 16" para PND porque así se llama el fichero (`thresh_16`).
  Sus diapositivas [2] aclaran que es **1,6** de diferencia de grado.
- La "optimización de umbrales en validación" **no aparece** en ninguna fuente abierta: PND usa
  umbrales fijos a 0,5-4,5. Es una técnica habitual en otras competiciones, pero aquí es una
  propuesta propia (sección 3).

### 1.4 Qué ingredientes sumaron más, según los propios autores

Interpretación propia al ordenar, citas literales o cifras de cada equipo entre paréntesis.

| Ingrediente | Evidencia de los autores | Efecto reportado |
|---|---|---|
| **Limpieza de etiquetas** | Es el título del resumen de PND [5]; [6] la llama el "denominador común" de los equipos de cabeza ("el uso extensivo de limpieza de datos") y [1] dice que varios equipos la aplicaron, de forma iterativa y más agresiva según mejoraba el modelo | PND: +0,009 público, +0,016 privado [2]. BarelyBears: OUSM +0,02 y marcar ruido +0,01 en el público [9] |
| **Conjuntos de modelos diversos** | Los 15 equipos del consorcio; "diversos" en preprocesado o arquitectura [1][6]. Xie29 se unió al equipo porque ensamblar modelos propios "no daba mucha mejora" y la diversidad sí [4] | Conjunto por voto mayoritario de los algoritmos del consorcio: QWK 0,940 interno, 0,892 y 0,899 externos [6] |
| **Entrenamiento extremo a extremo con la etiqueta de la biopsia** | "La estrategia dominante" [6]; el equipo de iafoss reduce el coste de entrenar más de 10 veces frente a la imagen entera [5] | Base de todos los demás |
| **Cabeza auxiliar** | DrHB: dos pérdidas, CV local 0,88 → 0,90 [4]. PND: primer patrón de Gleason, "entrena más rápido y mejora algo el público" [2] | +0,02 de CV (DrHB); sin cifra en PND |
| **Pérdida por centro** | Xie29: Huber en Radboud (más ruido) y MSE en Karolinska; lo considera su truco más importante [4] | Sin cifra |
| **Más memoria / lote** | R Guo: *gradient checkpointing* y AMP para triplicar el lote: "casi +0,01 en CV" [4] | +0,01 CV |
| **Reparto por *folds* sin duplicados** | PND: agrupan por hash las biopsias repetidas (500-1.500 imágenes estimadas, según sus diapositivas); dicen que así su CV y su limpieza son estables y que su resultado se reproduce con otra semilla [2] | Sin cifra |
| **Lo que no ayudó** | PND: CycleGAN entre centros, segmentación auxiliar, *Class-balanced loss*, CleanLab, otros métodos de tiles [2] | — |

Los modelos "simplificados" que los propios equipos estiman: EfficientNet-B0 con pocas tiles,
0,915-0,92 en el privado (Xie29); ResNet-34 con 49 tiles y dos pérdidas, 0,911-0,92 (DrHB); R Guo,
~0,92 [4]. **Estas estimaciones son declaraciones de los autores, no medidas contrastadas.**

Qué dicen sobre el tamaño de la entrada (importa para ParaViT-Lab): Xie29 llegó a 144 tiles de 128
px; R Guo mantenía un rendimiento "casi igual" con 24 y "muy cercano" con 12-16 tiles de alta
resolución elegidas por atención, y la atención repartía pesos a menos de 10 tiles [4].

## 2. Qué es comparable

### 2.1 Qué era el test de Kaggle

- Los 393 casos del *tuning set* y los 545 de la validación interna de [1] coinciden en número y
  centro con la tabla de la partición pública y privada de [11] (195 + 97 + 101 = 393 y
  333 + 150 + 62 = 545), y las diapositivas de PND dan ~395 y ~545 [2]. Interpretación propia: el
  **público de Kaggle es el *tuning set*** y el **privado, la validación interna**; [1] no lo dice
  con esas palabras, y [`panda.md`](panda.md) lo dejó como duda.
- Etiquetas de esas particiones: consenso de **tres uropatólogos** para la parte de Radboud y de
  **cuatro** para la de Karolinska [1]. En las diapositivas de PND: tres expertos más el experto
  que etiquetó el entrenamiento en Karolinska [2]. **Las etiquetas del entrenamiento son otra
  cosa:** en Radboud salen del informe clínico [1] y, según PND, estudiantes entrenados las derivaron de ese informe [2];
  en Karolinska, de un solo uropatólogo [1].
- Medida de PND [2]: si los estudiantes que etiquetaron el entrenamiento de Radboud hubieran
  predicho el test, habrían obtenido exactitud 0,720 y QWK **0,853**. Es la medida más clara de
  cuánto ruido hay en las etiquetas de entrenamiento de Radboud (dato del propio equipo, no
  contrastado por otros).
- Tamaño: 393 y 545 biopsias son pocas; PND atribuye parte de su salto entre público (0,904) y
  privado (0,940) a que el privado tenía menos casos difíciles y a que su modelo es mejor con los
  fáciles [2] (interpretación suya).

### 2.2 Qué no se puede comparar

- **Nuestro test no es el de Kaggle.** Sale del `train.csv`, con las mismas etiquetas ruidosas que
  el entrenamiento, con otra mezcla de centros (774 Radboud y 816 Karolinska frente a 333 y 212) y
  con la posibilidad de que haya biopsias duplicadas entre partes (nuestra partición es por
  biopsia; ver 2.4).
- Dos modelos con el mismo "error de modelo" puntúan más bajo si el test está más ruidoso. Por eso,
  el 0,88 de nuestro conjunto de tres modelos y el 0,94 de PND **no están en la misma escala**.
  No se puede afirmar "estamos a 0,08 de los ganadores".
- Por la misma razón, una mejora real de la **limpieza de etiquetas** puede no aparecer en nuestro
  test: un modelo que imita mejor las etiquetas ruidosas se parece más a ellas. Lo que midió
  [`datasets/panda.md`](../datasets/panda.md) (limpieza fuera de pliegue: −0,015 de media) no
  prueba que la limpieza sea inútil; prueba que no ayuda **contra etiquetas igual de ruidosas**
  (interpretación propia, consistente con la ablación de PND [2], medida contra un test de expertos).

### 2.3 Lo comparable: validación cruzada y centro

| Referencia | Valor | Fuente |
|---|---|---|
| CV local de ChienYiChi | ≈ 0,86-0,90 según la corrida | [8] |
| CV local de DrHB (dos pérdidas) | 0,88 → 0,90 | [4] |
| CV de R Guo | "casi +0,01" por triplicar el lote (sin valor absoluto) | [4] |
| CV de PND | **No publicada**; avisan de que un CV de 1,0 en Radboud solo daría ~0,85 en Radboud en el test [2] | [2] |
| Acuerdo estudiantes-expertos en Radboud | 0,853 | [2] |
| Acuerdo entre uropatólogos de referencia | 0,926 (UE interna), 0,907 (EE. UU.) | [1] |
| Nuestro conjunto de 8 arquitecturas, 16 tiles (test propio) | 0,858 | [`datasets/panda.md`](../datasets/panda.md) |
| Nuestro conjunto de 3 modelos, 36 tiles y TTA (test propio, 3 semillas; 01/12/2026) | 0,879-0,887 | [`datasets/panda.md`](../datasets/panda.md) |

Lectura propia: los valores de CV que dan los equipos (0,86-0,90, medidos contra etiquetas
ruidosas, a menudo con duplicados repartidos entre *folds*) son lo más cercano a nuestro 0,88 (conjunto de tres
modelos con 36 tiles y TTA; era 0,86 cuando se escribió este estudio, el 29/11/2026). **El hueco
honesto con los mejores ronda 0,01-0,03**, no 0,06-0,08; con validación externa con etiquetas de
expertos, SICAPv2 da 0,916 al conjunto.

Por centro, ningún equipo publica QWK de validación por centro. Lo que hay es el QWK global de
validación externa en [1] (0,862 EE. UU., 0,868 Europa). Para ParaViT-Lab, el QWK por centro propio
(Karolinska 0,75-0,78; Radboud 0,80-0,84 en modelos sueltos) solo se compara con él mismo.

### 2.4 Cómo comparar con honradez (propuesta propia)

1. **Auditoría de duplicados.** Calcular un hash perceptual de cada mosaico (PND usa un umbral de
   0,9 de similitud con `imagehash`), contar los pares casi idénticos entre train y test y
   volver a evaluar el test **sin** las biopsias con duplicado en train. Cuesta minutos de CPU y no
   necesita reentrenar. Dice cuánto de nuestro QWK es memoria.
2. **QWK reponderado.** Repetir el QWK del test con pesos por (centro, grado) para imitar la
   validación interna de Kaggle (Tabla 1 de [1]: Radboud 333 = 155 sin tumor, 48, 35, 38, 16, 41 de
   ISUP 1 a 5, y Karolinska 212 = 66, 53, 34, 16, 22, 21). Quita el efecto de la mezcla de grados.
3. **CV completo fuera de pliegue.** Es lo que reportan los ganadores. Con 5 *folds* sobre
   train + val (~9.000 biopsias) y el test intacto, se obtiene un QWK de CV comparable y,
   de paso, las predicciones fuera de pliegue para umbrales y apilado (sección 3).
4. **Validación externa con etiquetas independientes**: PAR o SICAPv2 (sección 4). Es la única
   cifra que no comparte el proceso de etiquetado de PANDA.
5. Decir siempre contra qué referencia se mide ("etiquetas de entrenamiento del mismo centro") y
   no escribir "comparable con el 0,94 de Kaggle".

## 3. Plan recomendado para ParaViT-Lab

Todo lo que sigue es **recomendación propia**. Ordenado por mejora esperada frente a coste. Los
costes parten de medidas del proyecto ([`datasets/panda.md`](../datasets/panda.md)): Swin-T a 512 px
y 15 épocas, **38 min** en la 3060 Ti y **47 min** en 2 × T4 de Kaggle (175 s/época); SwinV2-T 56 min
y ViT-B 53 min en 2 × T4; EfficientNet-B0 a 512 px, 17 min (3060 Ti); ViT-S a 1024 px, 11 min por
época en 2 × T4. La V100 de 32 GB **no se ha medido** con PANDA: se estima con el predictor del
proyecto (ViT-S a 512 px, AMP: 118 img/s por V100 frente a 87 en la 3060 Ti y 46 en una T4; la
propia herramienta avisa de que es una transferencia por hoja de datos y que puede ser optimista),
es decir, **~1,35 veces la 3060 Ti**. Los costes de configuraciones nuevas escalan con los píxeles,
y por eso son estimaciones.

Punto de partida de ParaViT-Lab, útil para entender el hueco: nuestro mosaico base entra a 512 px
(16 tiles de 256 px reducidas a la mitad, unos 4 µm/píxel y 0,26 Mpíxeles). PND usa **2,36
Mpíxeles** (36 tiles de 256 px a 2 µm/píxel), nueve veces más, con una EfficientNet-B0 cuyo coste en FLOPs
(~18 GFLOPs a 1536 px) es parecido al de un Swin-T a 512 px (~24 GFLOPs; cálculo propio a partir de
los FLOPs por imagen de 224 px y escalando con los píxeles). En tiempo no son iguales: la B0 está
limitada por memoria (17 min por run a 512 px frente a 38 de Swin-T).
A 1024 px (1,05 Mpíxeles) no ganamos QWK y sí exactitud (+0,03); falta probar **más tiles**.

| Prio. | Paso | Qué es | Coste (3060 Ti / 2 × T4 / V100, estimado salvo medida) | Por qué |
|---|---|---|---|---|
| **0** | Auditoría sin entrenar | Duplicados por hash perceptual, QWK reponderado (2.4), umbrales de decisión optimizados **en validación** sobre el grado esperado Σk·p_k de los modelos que ya tenemos y aplicados al test | Minutos de CPU; sin GPU | Cuesta casi nada, ordena todo lo demás y da cifras honestas. Los umbrales optimizados no se han probado en el proyecto; PND usa umbrales fijos (0,5-4,5) y de los demás equipos no se sabe, así que es una propuesta, no una réplica |
| **1** | Réplica de la receta de PND (M1) | `efficientnet_b0`, mosaico de **36 × 256 px a 1536 px**, salidas acumulativas con umbrales fijos, coseno 20 épocas, TTA ×8, 1 semilla. Requiere regenerar mosaicos con `--n-tiles 36` (≈ 17 GB de JPEG, ~2,25 × los 8 GB actuales) | ≈ 2,5-4 h por run / ≈ 4 h / ≈ 2 h. Memoria de la 3060 Ti con lote pequeño: *no verificada* | Es la única receta con 0,935+ confirmada por el repositorio del 1.º puesto. Separa "nuestro test es ruidoso" de "nos falta información en la entrada" |
| **2** | Más tiles con Swin-T | 36 tiles reducidas a 768 px (2,25 × más tokens que 512 px) | ≈ 1,5 h / ≈ 1,8 h / ≈ 1 h por run (tres semillas para decidir) | 1024 px mostró que no es solo la resolución; la cobertura de tejido (36-64 tiles) es lo que cambia respecto a los ganadores |
| **3** | Cabeza auxiliar y aumentos de tile | Salida auxiliar con el Gleason primario y secundario (ya está en `train.csv`); barajar y girar tiles dentro del mosaico; *tile cutout* | ≈ 2 h / 2,4 h / 1,4 h por variante con tres semillas (a 512 px) | PND y DrHB lo declaran útil; implica una `Task` multisalida y un cambio en el lector de mosaicos, no en el bucle. Nadie lo aísla con cifra, hay que medirlo |
| **4** | *k-fold* + conjunto diverso con OOF | 5 *folds* de Swin-T, SwinV2-T y ViT-B sobre train + val, test intacto | Swin-T: 5 × 38 min = **3,2 h** (3060 Ti), 3,9 h (T4), 2,3 h (V100); los tres modelos, ≈ 13 h en Kaggle (43 % de la cuota semanal de 30 h) | La diversidad es lo único con ganancia sólida en el proyecto (+0,017 a +0,023) y es el ingrediente universal de los 15 equipos. Da el QWK de CV comparable (2.3) y las predicciones OOF para umbrales y apilado |
| **5** | Codificador por tile con *pooling* | Partir el mosaico en su rejilla, codificar cada tile con el mismo backbone (ViT-S/Swin) y agregar con atención, SE o NetVLAD (2.º, 6.º y 8.º). **No toca el preprocesado** (el mosaico ya es una rejilla) ni el bucle de entrenamiento: es un modelo nuevo en `src/models/` | Con tiles de 128 px, el mismo coste que el mosaico a 512 px (≈ 40-60 min por run); con tiles de 224 px, ~3,1 × los píxeles (≈ 2 h / 2,4 h / 1,4 h) | Evita la atención espuria entre tiles vecinas que no son contiguas en la biopsia. Se atribuye a NetVLAD o a la atención una mejora sobre el *pooling* medio o máximo (ChienYiChi; fuente de segunda mano, *no verificado*), pero ninguna fuente abierta da una ablación limpia |
| **6** | Limpieza de etiquetas y color | Repetir la limpieza OOF **solo si** hay referencia independiente (PAR, SICAPv2) y con un modelo más fuerte (PND limpió con un B1 de CV ~0,9) | ≈ 1 conjunto OOF (3,2 h) + 3 reentrenamientos | Nuestra limpieza con un modelo de QWK 0,78 empeoró; la de PND funcionaba con un modelo mucho mejor y contra un test de expertos. El jitter de color ya se probó (sin ganancia a 512 px y más lento) |
| — | Más épocas | Ya probado: Swin-T 25 épocas, ±0,000 | — | No repetir |
| — | Modelos de fundación de patología | Ver [`jepa_y_modelos_base.md`](jepa_y_modelos_base.md) y [`panda.md`](panda.md) (caída por centro) | — | Fuera de este plan |

Presupuesto orientativo para los pasos 0-4 en Kaggle: unas 25 h de GPU (4 + 5,4 + 2,4 + 13), justo
dentro de una semana de la cuota de 30 h; lo que no quepa puede ir a la 3060 Ti.

Lo que **no** se puede prometer: ninguna fuente abierta aísla cuánto aporta cada ingrediente sobre
una base como la nuestra, y los números de los ganadores se midieron con otra métrica de test. La
expectativa razonable es acercar el CV propio al rango de 0,88-0,90 de los equipos, no reproducir
su 0,94.

## 4. Otros datasets de próstata

Se ha comprobado cada URL el 29/11/2026 (consultas a las API de los repositorios y lectura de
cabeceras). Tamaño, número de ficheros y recuentos salen de esas consultas salvo que se indique.

### 4.1 Resumen

| Dataset | Tamaño | Qué contiene | Etiqueta | Licencia | Acceso | ¿Valida un modelo de PANDA (ISUP)? |
|---|---|---|---|---|---|---|
| **PAR** (Erbil, Irak; 2026) [20] | **627 GB** en total (Grundium 119,7; Hamamatsu 245,7; Leica 262,0); un fichero por portaobjetos (media de 0,35 GB en Grundium y 0,7-0,8 GB en los otros dos) | 1.017 WSI de 339 portaobjetos de **biopsia con aguja**, 185 pacientes, cada portaobjetos en 3 escáneres | **ISUP y Gleason por portaobjetos**, de 3 patólogos independientes (`slide_labels.tsv`) | CC BY 4.0 | **Directa, sin registro** | **Sí, el mejor ajuste** (mismo tipo de muestra y objetivo; otra población y escáneres) |
| **SICAPv2** [13] | **2,16 GB** | 18.783 parches de 512 px a 10x (50 % de solape, > 20 % de tejido) de **155 portaobjetos** comprobados en el fichero (otras fuentes dicen 182 WSI y 95 pacientes) | Máscara de parche (no canceroso, G3, G4, G5) y `wsi_labels.xlsx` con **Gleason primario y secundario** por portaobjetos; particiones por paciente | CC BY 4.0 | **Directa, sin registro** | Sí, con trabajo: hay que reconstruir un mosaico por portaobjetos y pasar Gleason a ISUP |
| **Arvaniti / TMA de Zúrich** [14] | **2,58 GB** (15 ficheros) | 5 *tissue microarrays* H&E a 40x (0,23 µm/px), cientos de spots por TMA; entrenamiento (TMA 111, 199, 204), validación (76), test (80) | **Máscaras píxel** (benigno, G3, G4, G5); test anotado por 2 patólogos (QWK entre ellos 0,71) | CC0 1.0 | **Directa, sin registro** | Parcial: no son biopsias y la etiqueta es de patrón, no de ISUP |
| **TCGA-PRAD** [19] | 449 portaobjetos diagnósticos = **437,6 GB**; 723 de tejido congelado = 151,0 GB | 500 casos | Campos `primary_gleason_grade` y `secondary_gleason_grade` en la clínica del GDC (no se ha comprobado cuántos casos los tienen rellenos) | Acceso abierto en el GDC (`access: open`); condiciones del GDC no revisadas | Directa (GDC), sin registro | Sí, pero prostatectomía (no biopsia) y grande; usar un subconjunto |
| **AGGC 2022** [16] | No publicado en la página | Subconjunto 1: 150 casos de pieza completa; 2: 53 de biopsia; 3: 211 de pieza completa con varios escáneres (entrenamiento + test) | **Máscaras** binarias (Gleason 3, 4, 5, normal, estroma) en entrenamiento | CC BY-NC-SA 4.0 | **Formulario**: enlaces por correo en 15 días laborables | Parcial: patrones, no ISUP por biopsia |
| **Gleason2019** [15] | Imágenes: no verificado | 333 TMA (cifras de la fuente discrepan: 331-333) | Mapas de 6 patólogos | Las reglas prohíben compartir los datos; la copia de Mendeley (CC BY 4.0) **solo trae los mapas** (49,6 MB), no las imágenes | **Registro** en Grand Challenge | No de forma práctica |
| **DiagSet** [18] | Escaneos de 1,2 GB de media (≈ 6 TB para los 5.151, cálculo propio) | 2,6 M de parches de 430 escaneos anotados + 4.675 con diagnóstico binario + 46 con diagnóstico de un grupo de patólogos | Clases de parche (Gleason 1-5, normal, fondo, artefacto) y diagnóstico binario; **no ISUP** | No indicada para los datos | **Registro** con activación por el administrador | No |
| **PESO** [17] | 138,1 GB | 102 WSI de prostatectomía (62 + 40) | Segmentación de epitelio (IHC), **no Gleason** | CC BY-NC-SA 4.0 | Directa (Zenodo) | **No** |
| **PANDA-PLUS** [21] | — | 546 imágenes de PANDA (480 Radboud, 66 Karolinska) con máscara píxel | Máscaras; grados sistemáticamente más bajos que los de PANDA | Sin licencia indicada para las máscaras | **Bajo petición** a los autores | Sirve para estudiar el ruido de PANDA, no como validación externa |

### 4.2 Qué recomendamos para empezar

**1.º SICAPv2 (primera prueba del *pipeline* externo; ~2,2 GB).** Es el más fácil y permite
dejar listo el flujo (mosaico, Gleason → ISUP, QWK). Limitación honesta: son parches de regiones, no
biopsias enteras; el grado por portaobjetos es un Gleason primario + secundario, que se pasa a ISUP
con la regla estándar de [`medicion_clinica_prostata.md`](medicion_clinica_prostata.md) (3+3 → 1,
3+4 → 2, 4+3 → 3, 8 → 4, 9-10 → 5; sin tumor → 0).

```bash
mkdir -p /media/alejandro/SSD/datasets/sicapv2 && cd /media/alejandro/SSD/datasets/sicapv2
curl -L -o SICAPv2.zip \
  "https://data.mendeley.com/public-files/datasets/9xxm58dvs3/files/6ab087a7-ca89-47ac-9698-f6546bb50f98/file_downloaded"
# Tamaño esperado: 2159052394 bytes. Si el enlace cambia, lista los ficheros con la API:
# curl -s "https://data.mendeley.com/public-api/datasets/9xxm58dvs3/files?folder_id=root&version=2"
unzip -q SICAPv2.zip   # SICAPv2/{images,masks,partition,readme.txt,wsi_labels.xlsx}
```

**2.º PAR, por subconjuntos (la validación externa que de verdad importa).** Es lo más parecido a
PANDA (biopsias con aguja, ISUP por portaobjetos, tres patólogos) en otra población y con tres
escáneres. Los 627 GB no caben en el criterio de menos de 100 GB, pero **no hace falta bajarlo
entero**: los portaobjetos son ficheros sueltos (`c001a_grundium.svs`, 294 MB el primero) y los
339 de Grundium son 119,7 GB. Con 100 portaobjetos de Grundium salen unos 35 GB (cálculo propio con
la media de 353 MB).

```bash
BASE=https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/323/S-BIAD2323/Files/bia_prostate_wsi
mkdir -p /media/alejandro/SSD/datasets/par/grundium && cd /media/alejandro/SSD/datasets/par
curl -O $BASE/annotations/slide_labels.tsv        # 339 filas: gleason_r1..r3, isup_1, isup_r2, isup_r3, num_raters
# los 100 primeros portaobjetos del escáner Grundium (≈ 35 GB); cambiar la lista para otro subconjunto
awk -F'\t' 'NR>1{print tolower($1)}' slide_labels.tsv | head -100 | \
  xargs -I{} curl -C - -o grundium/{}_grundium.svs $BASE/component_A_grundium_svs/{}_grundium.svs
```

La estructura se comprobó con `slide_labels.tsv` (cabecera `slide_id`, `gleason_r1`…, `isup_1`, `isup_r2`,
`isup_r3`, `num_raters`) y con la cabecera HTTP del primer fichero (200, `Accept-Ranges: bytes`). La
distribución del ISUP del primer evaluador (cálculo propio sobre ese fichero): 164 sin tumor, 7 de ISUP 1,
38 de ISUP 2, 59 de ISUP 3, 30 de ISUP 4 y 41 de ISUP 5. Solo 7 casos de grado 1: el conjunto es
**pobre en grados bajos**, y conviene decirlo al reportar el QWK. Los nombres de portaobjeto del
fichero van en mayúsculas (`C001A`) y los ficheros en minúsculas (`c001a`); el `tolower` del comando lo
resuelve (no se ha ejecutado la descarga completa, solo la comprobación de cabeceras).

**Opcional: Arvaniti (2,6 GB, CC0)** para probar el flujo con máscaras de patrón y estudiar los
errores G3/G4/G5, sabiendo que no es biopsia:

```bash
curl -L -o arvaniti_tma.zip \
  "https://dataverse.harvard.edu/api/access/dataset/:persistentId/?persistentId=doi:10.7910/DVN/OCYCMP"
```

**Dejar para más adelante:** TCGA-PRAD (prostatectomía, 437 GB; consultar con
`https://api.gdc.cancer.gov/files?...` y bajar un subconjunto con `gdc-client`), AGGC (formulario,
tamaño desconocido). **Descartar:** PESO (no es de Gleason), DiagSet (registro, ~6 TB, sin ISUP),
Gleason2019 (registro y sin imágenes en el espejo abierto).

### 4.3 Cautelas al validar un modelo de PANDA con estos datasets

- **Cambio de dominio**: el propio artículo de PANDA [1] y [`panda.md`](panda.md) ya muestran caídas
  grandes fuera de los centros de entrenamiento (0,86 en validación externa frente a 0,93 interna).
  Esperen una caída; es el resultado, no un fallo.
- **La referencia importa**: PAR está etiquetado por tres patólogos; las etiquetas de PANDA, no. La
  diferencia de proceso puede explicar una parte del hueco (interpretación propia).
- **Resolución y tinción**: PAR viene en tres escáneres (Grundium, Hamamatsu, Leica), útil para
  medir la sensibilidad al escáner; PANDA se escaneó con 3DHISTECH, Hamamatsu y Leica [1].
  El nivel de reducción de los `.svs` y el de los `.ndpi` hay que leerlo del fichero, no suponerlo.
- **Licencias no comerciales**: PANDA es CC BY-NC-SA (según [`panda.md`](panda.md)); AGGC y PESO,
  CC BY-NC-SA 4.0. SICAPv2, PAR y Arvaniti son CC BY 4.0 o CC0. Para publicar, anotar siempre la
  licencia de cada conjunto.

## 5. Qué no se ha podido verificar

- El contenido de las discusiones de Kaggle (1.º a 3.º, 6.º, 8.º, 11.º, 12.º) y de los *kernels*
  de iafoss y Qishen Ha. Las fuentes secundarias abiertas son las diapositivas de PND [2], el
  documento oficial del 2.º [4], los resúmenes del taller [5] y los repositorios.
- La solución del 3.er puesto más allá de un *script* de partida, y su QWK exacto.
- La pérdida y los aumentos de iafoss, y qué hace exactamente su *tile cutout* y su autodestilación.
- Que NetVLAD o la atención superen al *pooling* medio o máximo (aparece en un resumen de
  búsqueda de segunda mano sobre ChienYiChi; no se ha encontrado la tabla original).
- El tamaño de AGGC y de las imágenes de Gleason2019; el número exacto de pacientes y portaobjetos de
  SICAPv2 (155 portaobjetos en el fichero, 182 y 95 pacientes en otras fuentes); si los TMA de
  Arvaniti son de prostatectomía (el artículo abierto no lo dice).
- Si la herramienta de descarga de PAR desde `ftp.ebi.ac.uk` aguanta un lote grande; solo se
  comprobó la cabecera de un fichero.
- El artículo de *Scientific Data* de PAR (el DOI de la ficha del BioImage Archive es
  `10.6019/S-BIAD2323`; la URL de *Scientific Data* aparece en búsquedas, pero no se pudo abrir).
- Los costes en V100: no hay ninguna medida del proyecto en PANDA; son una transferencia del predictor.

## Referencias

1. Bulten, W., Kartasalo, K., Chen, P.-H. C. et al. "Artificial intelligence for diagnosis and
   Gleason grading of prostate cancer: the PANDA challenge". *Nature Medicine* 28(1), 154-163
   (2022). DOI [10.1038/s41591-021-01620-2](https://doi.org/10.1038/s41591-021-01620-2). PDF abierto
   leído en [escholarship.org](https://escholarship.org/content/qt8px8m0dt/qt8px8m0dt.pdf).
2. Equipo PND (1.º), diapositivas del taller, "PANDA competition 1st solution" (fam_taro):
   [docs.google.com/presentation/d/1Ies4vnyVtW5U3XNDr_fom43ZJDIodu1SV6DSK8di6fs](https://docs.google.com/presentation/d/1Ies4vnyVtW5U3XNDr_fom43ZJDIodu1SV6DSK8di6fs/).
3. Equipo PND (1.º), código y *pipeline*:
   [github.com/kentaroy47/Kaggle-PANDA-1st-place-solution](https://github.com/kentaroy47/Kaggle-PANDA-1st-place-solution).
4. Equipo Save The Prostate (2.º), *Winning Model Documentation* (PDF del repositorio de DrHB):
   [github.com/DrHB/prostate-cancer-detection](https://github.com/DrHB/prostate-cancer-detection)
   (el repositorio también se llama `PANDA-2nd-place-solution`).
5. Resúmenes de los equipos en el taller MICCAI del reto:
   [panda.grand-challenge.org/workshop-abstracts](https://panda.grand-challenge.org/workshop-abstracts/).
6. Bulten, W. Capítulo "The PANDA Challenge" de su tesis:
   [wouterbulten.nl/thesis/panda-challenge](https://www.wouterbulten.nl/thesis/panda-challenge/).
7. iafoss (11.º): [github.com/iafoss/PANDA](https://github.com/iafoss/PANDA).
8. ChienYiChi (8.º): [github.com/ChienYiChi/kaggle-panda-challenge](https://github.com/ChienYiChi/kaggle-panda-challenge).
9. BarelyBears (6.º): [github.com/analokmaus/kaggle-panda-challenge-public](https://github.com/analokmaus/kaggle-panda-challenge-public).
10. Mikhail Druzhinin (3.º), *script* de partida:
    [github.com/Dipet/kaggle_panda](https://github.com/Dipet/kaggle_panda) (carpeta `effnetb0_256_36_binning`).
11. Grisi, C., Litjens, G., van der Laak, J. "Hierarchical Vision Transformers for Context-Aware
    Prostate Cancer Grading in Whole Slide Images". arXiv:2312.12619,
    [arxiv.org/abs/2312.12619](https://arxiv.org/abs/2312.12619). Tabla 2 (escáneres y tamaños de
    partición) y Tabla 3 (consorcio).
12. Índice de puestos y enlaces a las discusiones de Kaggle:
    [albumentations.ai/adoption/competitions/kaggle/prostate-cancer-grade-assessment](https://albumentations.ai/adoption/competitions/kaggle/prostate-cancer-grade-assessment/).
    Las propias discusiones (p. ej.
    [169143](https://www.kaggle.com/competitions/prostate-cancer-grade-assessment/discussion/169143),
    [169108](https://www.kaggle.com/competitions/prostate-cancer-grade-assessment/discussion/169108))
    no se pudieron leer.
13. SICAPv2: Silva-Rodríguez, J., Colomer, A., Sales, M. A., Molina, R., Naranjo, V. "Going deeper
    through the Gleason scoring scale: an automatic end-to-end system for histology prostate grading
    and cribriform pattern detection". *Computer Methods and Programs in Biomedicine* 195 (2020),
    DOI [10.1016/j.cmpb.2020.105637](https://doi.org/10.1016/j.cmpb.2020.105637). Datos:
    [data.mendeley.com/datasets/9xxm58dvs3](https://data.mendeley.com/datasets/9xxm58dvs3) (v2, 22/10/2020,
    DOI 10.17632/9xxm58dvs3.2, CC BY 4.0).
14. Arvaniti, E. et al. "Automated Gleason grading of prostate cancer tissue microarrays via deep
    learning". *Scientific Reports* (2018), DOI
    [10.1038/s41598-018-30535-1](https://doi.org/10.1038/s41598-018-30535-1). Datos:
    [doi.org/10.7910/DVN/OCYCMP](https://doi.org/10.7910/DVN/OCYCMP) (Harvard Dataverse, CC0 1.0).
15. Gleason2019: [gleason2019.grand-challenge.org](https://gleason2019.grand-challenge.org/) y copia
    parcial en [data.mendeley.com/datasets/s384w7kv78](https://data.mendeley.com/datasets/s384w7kv78/1).
16. AGGC 2022: [aggc22.grand-challenge.org](https://aggc22.grand-challenge.org/) y su
    [página de datos](https://aggc22.grand-challenge.org/Data/).
17. PESO: Bulten, W. et al., dataset en [zenodo.org/records/1485967](https://zenodo.org/records/1485967)
    (DOI 10.5281/zenodo.1485967, CC BY-NC-SA 4.0).
18. DiagSet: Koziarski, M. et al. "DiagSet: a dataset for prostate cancer histopathological image
    classification". *Scientific Reports* 14 (2024), DOI
    [10.1038/s41598-024-52183-4](https://doi.org/10.1038/s41598-024-52183-4); arXiv
    [2105.04014](https://arxiv.org/abs/2105.04014); datos y registro:
    [github.com/michalkoziarski/DiagSet](https://github.com/michalkoziarski/DiagSet).
19. TCGA-PRAD en el GDC: recuento y tamaños obtenidos de la API pública
    [api.gdc.cancer.gov](https://api.gdc.cancer.gov/) el 29/11/2026 (filtro `cases.project.project_id =
    TCGA-PRAD` y `data_type = Slide Image`).
20. PAR: Muhammad Ali, P. J. et al. "The PAR dataset: Prostate biopsy whole slide images from an
    underrepresented Middle Eastern population". arXiv:2512.03854,
    [arxiv.org/abs/2512.03854](https://arxiv.org/abs/2512.03854). Datos: BioImage Archive
    [S-BIAD2323](https://doi.org/10.6019/S-BIAD2323) (liberado el 22/06/2026, CC BY 4.0); ficheros en
    [ftp.ebi.ac.uk/biostudies/fire/S-BIAD/323/S-BIAD2323](https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/323/S-BIAD2323/Files/bia_prostate_wsi/).
21. Hopson, S. et al. "PANDA-PLUS: Improved dataset of prostate whole slide images from PANDA
    Challenge with pixel-level expert annotations". *J Pathol Inform* 20, 100540 (2026), DOI
    [10.1016/j.jpi.2025.100540](https://doi.org/10.1016/j.jpi.2025.100540); texto abierto en
    [PMC12858358](https://pmc.ncbi.nlm.nih.gov/articles/PMC12858358/).
