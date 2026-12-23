# Idiomas de la web v2: inglés y español

> Petición del autor (05/12/2026): un selector de idioma arriba para poner la web en español, "pero
> sin traducir todo literal, sino lo que es traducible"; en el ámbito científico hay términos que
> deben quedarse en inglés. El inglés sigue siendo el idioma por omisión y el de Streamlit.

## 1. Criterio

La versión en español debe sonar como un artículo o una charla de aprendizaje automático escrita en
español por alguien del campo, no como una traducción automática:

- **Se traduce** lo que tiene una traducción asentada en la literatura en español (época, pérdida,
  capa, pesos, gradiente, umbral, sobreajuste…) y toda la prosa: titulares, veredictos, lecturas,
  notas, "cómo leerla", avisos y botones.
- **Se queda en inglés** lo que la comunidad usa en inglés aunque escriba en español (batch,
  dataset, checkpoint, embedding, throughput…), los nombres propios de métodos y herramientas
  (Grad-CAM, DataLoader, Tensor Cores) y todas las siglas y nombres de métricas (QWK, AUC, F1, ROC).
  En la primera aparición dentro de un texto explicativo se puede glosar ("el throughput, imágenes
  por segundo").
- **Nombres de métricas en tablas y ejes**: el nombre estándar (Accuracy, Precision, Recall, F1,
  AUC, QWK), como en las tablas de los artículos en español. La prosa sí dice "exactitud",
  "precisión" o "recall" según el glosario.
- **Tratamiento**: la interfaz evita el tú y el usted; usa infinitivos e impersonales ("Comparar
  runs", "Descargar CSV", "Se necesita `--monitor`"). Si hace falta el plural, "ustedes".
- **Números**: punto decimal en los dos idiomas (lo recomienda la RAE para unificar, y es el formato
  de los CSV y las gráficas). Los miles, en español, con espacio fino (`15 807 MB`), nunca con
  punto ni coma; en inglés, como hasta ahora. Unidades del SI con espacio (`7.0 GB`, `177 W`).
- **Lo que no se traduce nunca**: comandos y opciones (`--monitor`, `paravit train`), nombres de
  modelos (ViT-B/16, `vit_base_patch16_224`), datasets, entornos, clases del dataset (ISUP 3,
  `adipose`), claves de configuración y nombres de fichero.

## 2. Glosario

| Inglés | Español en la web | Nota |
|---|---|---|
| run | run (m.), "los runs" | Es el objeto de la herramienta; "ejecución" solo en prosa si se repite mucho |
| epoch | época | |
| batch | batch (m.) | "batch por GPU", "batch global" |
| step | paso | |
| dataset | dataset (m.) | |
| queue / relaunch | cola / relanzar | «Añadir a la cola», «Relanzar con cambios»; el trabajador de la cola es un proceso, no una persona |
| training / validation / test | entrenamiento / validación / test | "conjunto de test", "split de validación" |
| loss | pérdida | "pérdida de validación" |
| train loss / val loss | pérdida de entrenamiento / de validación | En leyendas cortas: "Entrenamiento", "Validación" |
| learning rate | learning rate (LR) | Es lo habitual en la literatura en español; en prosa se puede glosar "tasa de aprendizaje" |
| layer / block | capa / bloque | |
| attention head | cabeza de atención | "cabeza 3 de la capa 7" |
| weights / gradients | pesos / gradientes | |
| exploding / vanishing gradients | gradientes que explotan / que se desvanecen | Coincide con las alertas del log ("explosivo", "evanescente") |
| dead activations | activaciones muertas | |
| update/weight ratio | ratio actualización/peso | |
| activation RMS | RMS de las activaciones | |
| embedding(s) | embedding(s) | |
| patch / token | patch / token | "patches de 16 × 16 px" |
| CLS token | token CLS | |
| fine-tuning | fine-tuning | |
| backbone | backbone | |
| checkpoint | checkpoint | |
| overfitting | sobreajuste | |
| threshold | umbral | |
| confusion matrix | matriz de confusión | |
| per class | por clase | |
| accuracy | Accuracy (tablas) / exactitud (prosa) | |
| precision / recall | Precision, Recall (tablas) / precisión, recall (prosa) | En la vista clínica: sensibilidad y especificidad |
| sensitivity / specificity | sensibilidad / especificidad | |
| operating point | punto de operación | |
| calibration / reliability diagram | calibración / diagrama de fiabilidad | |
| subgroups | subgrupos | |
| misclassified | mal clasificadas | |
| label / ground truth | etiqueta / etiqueta real | |
| prediction / probability | predicción / probabilidad | |
| seed | semilla | |
| mixed precision (AMP) | precisión mixta (AMP) | |
| data / model parallelism | paralelismo de datos / de modelo | DDP, pipeline: siglas y nombres sin traducir |
| throughput | throughput | Glosado: "imágenes por segundo" |
| speedup | speedup | Glosado la primera vez: "aceleración" |
| benchmark | benchmark | |
| DataLoader wait | espera del DataLoader | |
| power / energy | potencia / energía | |
| memory | memoria | |
| Grad-CAM, attention rollout | Grad-CAM, attention rollout | |
| log | log | |
| verdict | veredicto | |
| live | en directo | La etiqueta de la barra: "En directo" |

### Navegación

| Inglés | Español |
|---|---|
| Runs | Runs |
| Active | En curso |
| Compare | Comparar |
| Launch | Lanzar |
| Predictor | Predictor |
| Dataset | Dataset |
| Models | Modelos |
| Overview | Resumen |
| Training | Entrenamiento |
| Errors | Errores |
| Inside the model | Dentro del modelo |
| Log | Log |
| Classic dashboard | Panel clásico |

## 3. Diseño técnico

- **Frontend**: `frontend/src/i18n/en.ts` es la fuente de las cadenas (claves con nombre por
  página, valores con `{n}` para los parámetros) y `es.ts` se declara con el mismo tipo, así que
  TypeScript no compila si falta una traducción. `useT()` devuelve `t(clave, params)`; el idioma
  vive en `localStorage` (`paravit-lang`), se puede forzar con `?lang=es` y pone `<html lang>`.
  El selector va en la barra superior, junto al del tema ("English" / "Español"). Los formatos de
  número salen de un solo módulo (`lib/format.ts`) que sigue la regla de §1.
- **Frases del servidor** (veredictos, lecturas, notas, "needs"): el cliente manda la cabecera
  `X-Paravit-Lang: es`; un middleware la pone en un `ContextVar` (`src/i18n.py`, por omisión
  `en`) y quien construye la frase llama a `tr("English {x}", "Español {x}", x=…)`. Streamlit no
  pone la variable, así que sigue en inglés sin cambios. Toda caché que guarde texto lleva el
  idioma en la clave (lo comprueba un test: pedir en inglés, luego en español, y recibir español).
- **Comprobación**: un test recorre los runs de prueba en español y falla si una respuesta de la
  API deja una frase en inglés fuera de la lista de términos del glosario que se quedan en inglés.

**Estado (05/12/2026):** parte 1 (frontend) hecha: selector, `t()`/`useT()`, `lib/format.ts`, cabecera `X-Paravit-Lang` y todos los textos del cliente en `frontend/src/i18n/`. Parte 2 (frases del servidor) hecha: `src/i18n.py` (idioma por petición en un `ContextVar`,
`tr(en, es, **campos)` y formatos), middleware de `src/api/app.py` que lee `X-Paravit-Lang`, y
veredictos, resúmenes, notas, alertas, estados, motivos de "no disponible", Compare (cabeceras con
`label`; `key` sigue siendo el identificador en inglés), Predictor, mapas de capas y pestaña Errors
pasan por `tr()`. Las cachés de texto llevan el idioma en la clave. El frontend ya no lee la época del
sobreajuste de la frase: el veredicto trae `loss_rise_from`. Decisiones: el SVG formal de la red se
queda en inglés (como en los artículos); el `message` de una alerta es el texto que registró el
entrenamiento y no se traduce; Streamlit no cambia (idioma por omisión: inglés). La prueba
`tests/unit/test_api_lang.py` recorre los endpoints en español y falla si queda una frase inglesa
(heurística documentada en el propio test).
