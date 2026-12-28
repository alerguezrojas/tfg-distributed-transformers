<div align="center">

# ParaViT-Lab

**Entrenamiento distribuido de Vision Transformers y predicción de su coste antes de entrenar**

[![CI](https://github.com/alerguezrojas/tfg-distributed-transformers/actions/workflows/ci.yml/badge.svg)](https://github.com/alerguezrojas/tfg-distributed-transformers/actions/workflows/ci.yml)
[![Quality Gate Status](https://sonarcloud.io/api/project_badges/measure?project=alerguezrojas_tfg-distributed-transformers&metric=alert_status)](https://sonarcloud.io/summary/overall?id=alerguezrojas_tfg-distributed-transformers)
[![Versión](https://img.shields.io/github/v/release/alerguezrojas/tfg-distributed-transformers?label=versi%C3%B3n)](https://github.com/alerguezrojas/tfg-distributed-transformers/releases)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![Licencia](https://img.shields.io/badge/licencia-GPLv3-lightgrey)](LICENSE)

[Primeros pasos](docs/primeros_pasos.md) ·
[Guía de uso](docs/guia_de_uso.md) ·
[Documentación](docs/README.md) ·
[Cambios](CHANGELOG.md) ·
[English summary](#english-summary)

</div>

ParaViT-Lab (`paravit`) entrena modelos de visión en una o varias GPU y **estima con fórmulas
cuánto tiempo, memoria y energía costará un entrenamiento** antes de lanzarlo. Registra cada
entrenamiento, o *run*, y lo muestra en una web local donde se puede seguir, comparar e
inspeccionar capa a capa.

El proyecto nació como Trabajo de Fin de Grado en la Universidad de La Laguna y continúa como
trabajo de investigación. El repositorio incluye los registros de más de 200 runs, así que la web y
el predictor se pueden explorar sin GPU y sin descargar ningún dataset.

![Página de runs de la web: una tarjeta por dataset con su mejor resultado y la lista de runs por días](docs/img/web/runs.png)

## Qué ofrece

- **Seis estrategias de entrenamiento con el mismo bucle:** una GPU, paralelismo de datos (DDP, con
  ZeRO-1 y compresión del gradiente opcionales), FSDP, paralelismo de modelo, *pipeline* y reparto
  entre GPU y CPU. Cambiar de estrategia es cambiar una opción.
- **Predictor analítico:** tiempo por época, memoria por GPU, energía y coste en la nube, sin GPU.
  Cubre todas las estrategias salvo FSDP. Cada fórmula se contrasta con entrenamientos reales.
- **Modelos:** los de [timm](https://github.com/huggingface/pytorch-image-models) (ViT, Swin,
  ConvNeXt, ResNet…) y un [registro](docs/modelos/README.md) para los demás, como I-JEPA o
  HistoEncoder.
- **Datasets:** BigEarthNet-S2 (satélite), doce subconjuntos de MedMNIST (imagen médica de baja
  resolución) y PANDA (biopsias de próstata). [Añadir otro](docs/datasets/README.md) no exige
  tocar el entrenamiento.
- **Inspección del entrenamiento:** predicciones por imagen, calibración, Grad-CAM, estadísticas
  por capa y una radiografía que mide cada módulo de la red durante un paso real.
- **Comparación con rigor:** varias semillas por configuración, *bootstrap* emparejado sobre las
  predicciones de test y partición fija entre modelos.
- **Explorar y descargar:** redes de timm por familias y datasets de MedMNIST, desde la web o con
  `paravit download`; y un buscador de datasets de Hugging Face para verlos por dentro y
  [entrenar con ellos](docs/datasets/huggingface.md) sin escribir código.
- **Lo esperado y lo medido:** cada run se enfrenta a su predicción y, si lo hay, a un benchmark de
  la misma configuración.
- **Local, clúster o Kaggle:** lanzamiento en segundo plano, integración con
  [Slurm](cluster/README.md) y [kernels de Kaggle](kaggle/README.md) con dos T4.

## Instalación

Hacen falta `git` y [uv](https://docs.astral.sh/uv/), que instala la versión de Python necesaria.
La GPU NVIDIA y los datasets solo se necesitan para entrenar.

```bash
git clone https://github.com/alerguezrojas/tfg-distributed-transformers.git
cd tfg-distributed-transformers
uv sync
uv run paravit.py doctor        # comprueba Python, torch, GPU, rutas y disco
```

## Uso

**Estimar** el coste de un entrenamiento:

```bash
uv run paravit.py estimate --model vit_base_patch16_224 --gpu "Tesla T4" --strategy ddp --n-gpus 2
```

**Entrenar.** Este ejemplo descarga BreastMNIST, que ocupa pocos MB, y entrena dos épocas:

```bash
uv run python scripts/download_medmnist.py --root ~/datasets/medmnist --datasets medmnist_breast
uv run paravit.py train --strategy single --config configs/medmnist_breast_local.yaml \
    --data-root ~/datasets/medmnist --epochs 2 --monitor
```

**Abrir la web.** No necesita PyTorch, Node ni GPU:

```bash
./paravit web                   # la primera vez prepara su entorno; después se abre en el navegador (puerto 8600)
```

Si se cambia el código de la interfaz, se construye con Node 24 y pnpm:
`cd frontend && pnpm install --frozen-lockfile && pnpm build`. Para verla en otro equipo con todos los datos del primero,
[la web en otro equipo](docs/portatil.md).

La web escucha solo en el propio equipo. `uv run paravit.py menu` guía paso a paso desde el
terminal y `--help` describe cada comando.

## La web

La interfaz está en inglés y en español, con tema claro y oscuro. La portada muestra imágenes de
los datasets en una órbita 3D y debajo está la lista de runs.

| Página | Qué hace |
|---|---|
| **Runs** | Lo que se está entrenando, una tarjeta por dataset con su mejor resultado y la lista de runs por días |
| **Run** | Resumen con lo esperado frente a lo medido, curvas, errores, registro y el modelo por dentro, con la red en 3D como figura de su arquitectura |
| **En curso** | Entrenamientos y benchmarks en marcha, cola, trabajos y clústeres remotos |
| **Comparar** | Runs de un mismo dataset, con el dataset y los runs elegidos en tarjetas |
| **Lanzar** | Un entrenamiento, con su estimación y comprobaciones, o un benchmark de la máquina |
| **Predictor** | Coste de una configuración con su rango probable, su error frente a runs reales y los benchmarks guardados |
| **Dataset** y **Modelos** | Lo que ya usa el proyecto y, en *Explorar*, lo que se puede descargar y probar |
| **Espacio** | Lo que ocupa cada run y los pesos que se pueden borrar |

| Comparar runs | Estimar antes de entrenar |
|---|---|
| ![Comparación de dos runs con su intervalo de confianza](docs/img/web/comparar.png) | ![Predicción de tiempo, memoria y energía de una configuración](docs/img/web/predictor.png) |
| Dice si la diferencia entre dos modelos es significativa, qué ajustes cambiaron y cuánto costó cada uno. | Responde con una frase, entre qué valores quedará el tiempo y cuánto se ha desviado de los runs reales en esa GPU. |
| **Seguir un entrenamiento** | **Ver el modelo por dentro** |
| ![Curvas de pérdida y métricas de un run](docs/img/web/entrenamiento.png) | ![Tiempo de cada módulo en cada bloque de un ViT durante un paso](docs/img/web/radiografia.png) |
| Curvas, ritmo y uso de la máquina, con una reproducción época a época. | Un paso de entrenamiento real, módulo a módulo, con los tiempos medidos en la GPU. |
| **Ver cómo aprende** | **Saber dónde se decide** |
| ![Imágenes de validación como nube de puntos en 3D, coloreadas por clase](docs/img/web/nube.png) | ![Parte de las imágenes con la respuesta ya decidida en cada bloque de la red](docs/img/web/bloques.png) |
| Las imágenes de validación se agrupan por clase época a época; dice cuáles se mezclan. | En qué bloque de la red queda decidida cada respuesta y qué clases necesitan llegar hasta el final. |
| **Mirar un dataset antes de entrenar** | **Recorrer la red bloque a bloque** |
| ![Imágenes de un dataset en 3D, vistas por una red preentrenada](docs/img/web/mapa.png) | ![Imágenes de validación en una lámina por bloque de la red](docs/img/web/laminas.png) |
| Qué clases van a costar, qué imágenes conviene mirar y qué acierto se tiene ya sin entrenar. | En qué bloques se separan las clases y cuáles apenas cambia el entrenamiento. |

## Resultados

Todas las cifras salen de entrenamientos registrados en este repositorio. Cada tabla enlaza el
documento con las condiciones completas.

### Precisión del predictor

Error medio absoluto del tiempo por época en entrenamientos reales de PANDA con precisión mixta, que
no intervinieron en el ajuste del tiempo. Se compara con un modelo que solo cuenta operaciones
(FLOPs):

| Máquina | Modelos | Solo FLOPs | ParaViT-Lab |
|---|---|---|---|
| 1 × RTX 3060 Ti | 8 | 20 % | **8 %** |
| 2 × Tesla T4, DDP | 7 | 45 % | **15 %** |
| 1 × Tesla V100 | 8 | 30 % | **13 %** |

El error crece fuera de esas condiciones: en runs largos a 768 y 1024 px en la V100 llega al 22 %,
siempre por debajo del tiempo real. En precisión completa (fp32), el error medio es del 11 % en la 3060 Ti y en la
T4, sin contar ConvNeXt, que tarda más de lo predicho. Derivación, validación y límites, en
[el modelo de rendimiento](docs/performance_model.md).

### Estrategias con dos GPU

ViT-B sobre DermaMNIST con 2 × Tesla T4, lote global 64 y precisión mixta:

| Estrategia | Entrenamiento por época | Aceleración | Memoria por GPU |
|---|---|---|---|
| Una GPU | 63,3 s | 1,00× | 5391 MiB |
| DDP | 35,1 s | **1,80×** | 3624 MiB |
| DDP con ZeRO-1 | 37,6 s | 1,68× | 3297 MiB |
| FSDP (ZeRO-3) | 38,3 s | 1,65× | 2882 MiB |
| *Pipeline* (cuatro micro-lotes) | 38,8 s | 1,63× | **2715 MiB** |

El AUC de validación queda entre 0,939 y 0,943 en todas. Estudio completo, en
[estrategias en 2 × T4](docs/estrategias_t4.md).

### Calidad de los modelos

| Dataset | Tarea | Modelo | Resultado en test |
|---|---|---|---|
| [PANDA](docs/datasets/panda.md) | Grado ISUP de biopsias de próstata | ViT-B, 36 teselas a 1024 px | QWK 0,857 ± 0,008 (tres semillas) |
| [PANDA](docs/datasets/panda.md) | La misma | Conjunto de tres modelos | QWK 0,879-0,887 (tres semillas) |
| [BigEarthNet-S2](docs/datasets/bigearthnet.md) | 19 clases de cobertura del suelo | ViT-B, solo RGB | F1 macro 0,620 |

Los resultados de PANDA promedian ocho orientaciones de cada imagen (TTA) y usan una partición
propia: no son comparables con la clasificación del concurso de Kaggle, que se evaluó con otras
etiquetas. Es un trabajo de investigación, **no una herramienta de diagnóstico**.

## Organización del repositorio

| Ruta | Contenido |
|---|---|
| `src/training/` | Bucle de entrenamiento, estrategias, tareas, métricas y monitores |
| `src/models/`, `src/data/` | Registro de modelos y de datasets |
| `src/performance_model.py` | Predictor analítico |
| `src/analysis/` | Análisis estadístico de los runs |
| `src/api/`, `frontend/` | Web: API con FastAPI e interfaz con React y TypeScript |
| `src/explore/` | Catálogo y descarga de redes de timm y datasets de MedMNIST |
| `src/jobs/`, `cluster/`, `kaggle/` | Ejecución en segundo plano, con Slurm y en Kaggle |
| `configs/` | Configuraciones de entrenamiento ([índice](configs/README.md)) |
| `logs/` | Registros de los runs; los pesos y las imágenes no se versionan |
| `tests/` | Más de 3.000 pruebas, todas en CPU |

El bucle de entrenamiento está escrito una sola vez (*Template Method*) y lo transversal, como las
trazas, la energía o los monitores, se añade con decoradores. Se explica en
[arquitectura](docs/arquitectura.md).

## Documentación

- [Primeros pasos](docs/primeros_pasos.md): de cero a un entrenamiento visto en la web.
- [Guía de uso](docs/guia_de_uso.md): comandos, configuración, artefactos y solución de problemas.
- [Índice completo](docs/README.md): referencia, resultados, diseño e investigación.
- [Roadmap](docs/roadmap.md): qué está hecho, qué está en curso y qué sigue.

## Contribuir

Las propuestas son bienvenidas. [CONTRIBUTING.md](CONTRIBUTING.md) explica cómo preparar el entorno y
abrir un *pull request*; las vulnerabilidades se comunican según [SECURITY.md](SECURITY.md).

## Origen, cita y licencia

**Autor:** Alejandro Rodríguez Rojas. **Tutor:** Francisco Carmelo Almeida Rodríguez.
**Cotutor:** Daniel Suárez Labena. Grado en Ingeniería Informática, Universidad de La Laguna.

La versión entregada como TFG, *Entrenamiento distribuido de modelos abiertos de aprendizaje
automático basados en Transformers*, es la etiqueta
[`v1.0-tfg`](https://github.com/alerguezrojas/tfg-distributed-transformers/releases/tag/v1.0-tfg) y
sus resultados están en [resultados del TFG](docs/resultados_tfg.md). Para citar el proyecto, usen
[CITATION.cff](CITATION.cff) (botón *Cite this repository* de GitHub).

El código se distribuye bajo la [licencia GPLv3](LICENSE). La memoria del TFG se distribuye aparte,
bajo CC BY-NC-ND 4.0. Los datasets y los pesos preentrenados conservan sus propias licencias: PANDA,
por ejemplo, solo permite usos no comerciales.

## English summary

ParaViT-Lab trains vision models on one or several GPUs and predicts the time, memory and energy of
a training run from closed-form formulas before launching it. It supports single-GPU, DDP (with
optional ZeRO-1 and gradient compression), FSDP, model-parallel, pipeline and GPU+CPU training with
one shared loop, any timm backbone, and three dataset families (BigEarthNet-S2, MedMNIST, PANDA).
On real training runs left out of the timing fit, the mean epoch-time error is 8 % on an RTX 3060 Ti,
15 % on two T4s and 13 % on a V100. A local web app, available in English and Spanish, launches,
follows, compares and inspects the runs, and downloads timm networks and MedMNIST datasets. The logs
of more than 200 runs are included, so it can be explored without a GPU. The documentation is in Spanish; issues and pull requests in English are
welcome.
