# Documentación

Organizada según lo que se busque. Quien llega por primera vez empieza por
[primeros pasos](primeros_pasos.md); quien retoma el desarrollo, por el «Estado actual» del
[roadmap](roadmap.md).

## Usar ParaViT-Lab

| Documento | Contenido |
|---|---|
| [Primeros pasos](primeros_pasos.md) | Instalación, primer entrenamiento, mapa del código y protocolo para comparar modelos |
| [Guía de uso](guia_de_uso.md) | Comandos, configuración, estrategias, artefactos, web y solución de problemas |
| [La web en otro equipo](portatil.md) | Llevar la web con todos los datos a un segundo equipo: `./paravit share`, `receive` y `web` |
| [Configuraciones](../configs/README.md) | Qué fichero de `configs/` usar en cada caso |
| [Datasets](datasets/README.md) | Cómo se describe y se añade un dataset. Fichas: [BigEarthNet-S2](datasets/bigearthnet.md), [MedMNIST](datasets/medmnist.md), [PANDA](datasets/panda.md), [los de Hugging Face](datasets/huggingface.md) y, para validación externa, [SICAPv2](datasets/sicapv2.md) y [Arvaniti](datasets/arvaniti.md). [Copias entre train y test](datasets/copias.md) |
| [Modelos](modelos/README.md) | Cómo se elige y se añade un modelo, sonda lineal frente a ajuste fino, y licencias |
| [Infraestructura](infraestructura.md) | Máquinas usadas, lanzamiento en cada entorno y errores conocidos |
| [Clúster con Slurm](../cluster/README.md) | Lanzador, plantillas y receta de Apptainer |
| [Kaggle](../kaggle/README.md) | Entrenar con dos T4 gratuitas |

## Entender cómo funciona

| Documento | Contenido |
|---|---|
| [Arquitectura](arquitectura.md) | Modelo, bucle de entrenamiento, decoradores, estrategias, benchmark y artefactos |
| [Diagrama de clases](class_diagram.svg) | Vista general del sistema (fuente: [`class_diagram.puml`](class_diagram.puml)) |
| [Modelo de rendimiento](performance_model.md) | Fórmulas del predictor, calibración, validación y límites |
| [Diagnóstico](diagnostico.md) | Las preguntas que la web contesta de cada run, y de dónde salen sus límites |
| [Inspección](inspeccion.md) | Qué se puede capturar de un entrenamiento y en qué formato |
| [Explicar una respuesta](explicar.md) | Qué partes de una imagen sostienen la respuesta, cómo se comprueba y por qué no se usa Grad-CAM |
| [Radiografía](diseno_radiografia.md) | Una muestra y un paso de entrenamiento, módulo a módulo |
| [Cómo aprende](diseno_nube.md) | Las imágenes como una nube en 3D que se ordena durante el entrenamiento, y cómo se mide |
| [Bloque a bloque](diseno_laminas.md) | La red como láminas en 3D: en qué bloques se separan las clases y cuáles cambia el entrenamiento |
| [Relieve de errores](diseno_relieve.md) | Las imágenes a la altura de su error: qué zonas no aprende la red y qué fallos están sueltos |
| [Imagen a imagen](diseno_frente.md) | Dos runs ante las mismas imágenes: quién acierta cada una, si la diferencia es casualidad y si conviene juntarlos |
| [Antes de entrenar](diseno_mapa.md) | Un dataset visto por una red preentrenada: qué clases costarán, qué imágenes mirar y si test se parece a val |
| [Dónde se decide](diseno_bloques.md) | En qué bloque de la red queda decidida cada respuesta, y cómo se mide |
| [La red en 3D](diseno_red3d.md) | Qué hace una imagen dentro del modelo mientras se entrena: neuronas, atención y matrices reales |
| [Eventos](eventos.md) | Esquema de `events_*.jsonl` y del manifiesto de cada run |
| [Web](web_v2.md) | Arquitectura, API, sistema visual y cómo desarrollarla |
| [Idiomas de la web](web_idiomas.md) | Glosario y reglas de traducción |

## Resultados

| Documento | Contenido |
|---|---|
| [PANDA](datasets/panda.md) | Biopsias de próstata: línea base, resolución, semillas, conjuntos y validación externa |
| [Estrategias en 2 × T4](estrategias_t4.md) | Tiempo, memoria y calidad de cada estrategia frente a DDP |
| [Estudio por capas](estudio_capas.md) | Qué cambia dentro de la red al ajustarla y si las medidas por capa avisan antes que las curvas |
| [Validación del predictor](performance_model.md) | Error frente a entrenamientos reales en tres GPU y comparación con modelos de referencia |
| [Resultados del TFG](resultados_tfg.md) | Experimentos hasta la entrega (histórico) |

## Investigación previa

Revisiones de bibliografía y de herramientas que apoyan las decisiones del proyecto. Llevan su
fecha y no se actualizan con el código.

| Tema | Documentos |
|---|---|
| Predicción del rendimiento y entrenamiento distribuido | [Estado del arte](research/estado_del_arte_prediccion.md), [estrategias distribuidas](research/estrategias_distribuidas.md), [entrenamiento elástico](research/entrenamiento_elastico.md), [modelos elásticos](research/modelos_elasticos.md) |
| Patología digital y modelos base | [PANDA](research/panda.md), [soluciones de PANDA y otros datasets](research/panda_soluciones_y_datasets.md), [medición clínica](research/medicion_clinica_prostata.md), [JEPA y modelos base](research/jepa_y_modelos_base.md), [preentrenar con imágenes médicas o genéricas](research/preentrenamiento_medico_o_generico.md) |
| Observar e interpretar un entrenamiento | [Observabilidad](research/observabilidad_entrenamiento.md), [inventario de herramientas](research/inventario_herramientas_observabilidad.md), [herramientas comparables](research/herramientas_comparables.md), [tvis y Deepkit](research/comparativa_tvis_deepkit.md), [visualización de modelos](research/visualizacion_modelo.md) |
| Interfaz web | [Pila de frontend](research/frontend_stack.md), [referencias de diseño](research/frontend_referencias.md), [base de datos y alojamiento](research/web_datos_y_despliegue.md) |
| Proceso de desarrollo | [Auditoría de arquitectura y usabilidad](research/auditoria_arquitectura_usabilidad.md), [revisión de extensiones de terceros](research/skills_terceros.md) |

## Proyecto

| Documento | Contenido |
|---|---|
| [Roadmap](roadmap.md) | Estado actual, plan de trabajo y decisiones pendientes |
| [Cambios](../CHANGELOG.md) | Qué cambió en cada versión |
| [Contribuir](../CONTRIBUTING.md) | Entorno, ramas, pruebas y *pull requests* |
| [Seguridad](../SECURITY.md) | Cómo informar de una vulnerabilidad |
| [Flujo de trabajo con IA](flujo_ia.md) | Cómo se usan los asistentes de código y qué controles tienen |
| [Diseño de la web como producto](web_producto.md) | Decisiones de noviembre de 2026 que dieron forma a la web |
| [Historial del TFG](historial_tfg.md) | Bitácora hasta `v1.0-tfg` (congelada) |

Guías operativas de experimentos anteriores: [aceleración en Kaggle](kaggle_speedup_runbook.md),
[paralelismo de modelo](model_parallel_runbook.md) y
[pérdida focal en VERODE](verode_focal_runbook.md).
