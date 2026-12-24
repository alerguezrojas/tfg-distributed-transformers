# MedMNIST

Colección de datasets biomédicos estandarizados (MedMNIST v2/v3) para clasificación de
imágenes. Cada subconjunto viene ya dividido en train/val/test y en un único fichero `.npz`.

> Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., Ni, B. *MedMNIST v2: A
> large-scale lightweight benchmark for 2D and 3D biomedical image classification*. Scientific
> Data 10, 41 (2023). Web: <https://medmnist.com>. Datos: Zenodo, registro 10519652.

## Subconjuntos integrados

| `data.name` | Subconjunto | Tarea | Canales | Clases | Train / Val / Test | Licencia |
|---|---|---|---|---|---|---|
| `medmnist_breast` | BreastMNIST, ecografía de mama | binaria (maligno) | 1 | 1 | 546 / 78 / 156 | CC BY 4.0 |
| `medmnist_derma` | DermaMNIST, dermatoscopia (HAM10000) | multiclase | 3 | 7 | 7 007 / 1 003 / 2 005 | **CC BY-NC 4.0** |
| `medmnist_path` | PathMNIST, histología colorrectal | multiclase | 3 | 9 | 89 996 / 10 004 / 7 180 | CC BY 4.0 |
| `medmnist_chest` | ChestMNIST, radiografía de tórax (ChestX-ray14) | multi-etiqueta | 1 | 14 | 78 468 / 11 219 / 22 433 | CC BY 4.0 |
| `medmnist_pneumonia` | PneumoniaMNIST, radiografía de tórax infantil | binaria (neumonía) | 1 | 1 | 4 708 / 524 / 624 | CC BY 4.0 |
| `medmnist_retina` | RetinaMNIST, fondo de ojo (retinopatía diabética) | multiclase, 5 grados ordenados | 3 | 5 | 1 080 / 120 / 400 | CC BY 4.0 |
| `medmnist_blood` | BloodMNIST, células de la sangre | multiclase | 3 | 8 | 11 959 / 1 712 / 3 421 | CC BY 4.0 |
| `medmnist_oct` | OCTMNIST, tomografía de coherencia óptica de retina | multiclase | 1 | 4 | 97 477 / 10 832 / 1 000 | CC BY 4.0 |
| `medmnist_tissue` | TissueMNIST, células de la corteza del riñón | multiclase | 1 | 8 | 165 466 / 23 640 / 47 280 | CC BY 4.0 |
| `medmnist_organa` | OrganAMNIST, TC abdominal, plano axial | multiclase | 1 | 11 | 34 561 / 6 491 / 17 778 | CC BY 4.0 |
| `medmnist_organc` | OrganCMNIST, TC abdominal, plano coronal | multiclase | 1 | 11 | 12 975 / 2 392 / 8 216 | CC BY 4.0 |
| `medmnist_organs` | OrganSMNIST, TC abdominal, plano sagital | multiclase | 1 | 11 | 13 932 / 2 452 / 8 827 | CC BY 4.0 |

- En **BreastMNIST** la etiqueta original es 0 = maligno y 1 = normal/benigno. La clase positiva
  del modelo es **maligno**. En PneumoniaMNIST la clase positiva es **neumonía**.
- **RetinaMNIST** tiene las clases ordenadas: añade el QWK a sus métricas.
- **DermaMNIST** es solo para uso no comercial; hay que citar también su fuente (HAM10000).
- Cada subconjunto deriva de un dataset original que conviene citar si se publica: BreastMNIST
  (Al-Dhabyani et al., 2020), DermaMNIST (HAM10000, Tschandl et al., 2018), PathMNIST
  (NCT-CRC-HE-100K, Kather et al., 2019) y ChestMNIST (ChestX-ray14, Wang et al., 2017). PneumoniaMNIST y OCTMNIST (Kermany et al., 2018),
  RetinaMNIST (DeepDRiD, Liu et al., 2022), BloodMNIST (Acevedo et al., 2020), TissueMNIST
  (BBBC051, Woloshuk et al., 2021) y los tres OrganMNIST (LiTS, Bilic et al., 2023).

## Descarga

```bash
# Los doce subconjuntos a 28 px (unos 600 MB en total), con verificación MD5
uv run python scripts/download_medmnist.py --root /ruta/a/datasets/medmnist

# Solo algunos, o a otra resolución (64, 128 o 224 px; los de 224 pesan mucho más)
uv run python scripts/download_medmnist.py --root <carpeta> --datasets medmnist_breast --size 224
```

También se descarga un subconjunto a 28 px desde la web (*Dataset*, pestaña *Explorar*) o con
`uv run paravit.py download dataset medmnist_blood`. Los dos guardan en la carpeta
`data_roots.medmnist` del [perfil de máquina](../guia_de_uso.md#perfiles-de-máquina-y---set),
comprueban antes el espacio libre y después el MD5. La web ofrece en *Explorar* ocho subconjuntos:
los de pneumonia, retina, blood, oct, tissue, organa, organc y organs.

El lector usa directamente los `.npz` oficiales (`<subset>.npz` para 28 px y
`<subset>_<tamaño>.npz` para el resto), así que no hace falta el paquete `medmnist`.

## Configuración

```yaml
data:
  name: medmnist_breast
  root: "/ruta/a/datasets/medmnist"   # carpeta con los .npz
  size: 28                                          # 28 (por defecto) | 64 | 128 | 224
```

Hay un config local por subconjunto, `configs/medmnist_<subconjunto>_local.yaml`. Todos usan
`vit_tiny` y eligen el checkpoint por AUC de validación (`select_by: auc`).

**Preprocesado:** las imágenes se escalan a [0, 1], se reescalan a 224×224 (la entrada del ViT) y
se normalizan: estadísticas de ImageNet en RGB y media/desviación 0,5 en escala de grises. **No se
aplica data augmentation**, igual que en el protocolo de referencia de MedMNIST, para que los
resultados sean comparables con los publicados. Con un solo canal, timm adapta la primera capa
de los pesos preentrenados.

Los artefactos de cada run van a `logs/{env}/medmnist_<subset>/{mode}/{model}/`.

## Referencias oficiales (test)

Tabla de [medmnist.com](https://medmnist.com), consultada el 17/10/2026. ACC es accuracy y AUC es
el área bajo la curva ROC (media macro).

| Método | Breast AUC / ACC | Derma AUC / ACC | Path AUC / ACC | Chest AUC / ACC |
|---|---|---|---|---|
| ResNet-18 (28) | 0.901 / 0.863 | 0.917 / 0.735 | 0.983 / 0.907 | 0.768 / 0.947 |
| ResNet-18 (224) | 0.891 / 0.833 | 0.920 / 0.754 | 0.989 / 0.909 | 0.773 / 0.947 |
| ResNet-50 (28) | 0.857 / 0.812 | 0.913 / 0.735 | 0.990 / 0.911 | 0.769 / 0.947 |
| ResNet-50 (224) | 0.866 / 0.842 | 0.912 / 0.731 | 0.989 / 0.892 | 0.773 / 0.948 |
| Google AutoML Vision | 0.919 / 0.861 | 0.914 / 0.768 | 0.944 / 0.728 | 0.778 / 0.948 |

## Resultados propios

Solo hay resultados de BreastMNIST, DermaMNIST, PathMNIST y ChestMNIST. De los otros ocho todavía
no hay ninguno en este documento.

**vit_tiny_patch16_224** preentrenado en ImageNet, imágenes de 28 px reescaladas a 224, sin
augmentation, AdamW con LLRD 0.75, lr 1e-4, batch 128, early stopping con paciencia 5,
**checkpoint elegido por AUC de validación** (`select_by: auc`) y umbral de decisión elegido en
validación. RTX 3060 Ti. **3 semillas (42, 43, 44)**; cada run se evalúa una sola vez en test.
Media ± desviación típica muestral, calculada con `scripts/summarize_runs.py` (17/10/2026):

| Dataset | Test AUC | Test ACC | F1 macro @0,5 | Rango oficial AUC / ACC |
|---|---|---|---|---|
| BreastMNIST | **0.901 ± 0.006** | **0.861 ± 0.013** | 0.728 ± 0.026 | 0.857–0.919 / 0.812–0.863 |
| DermaMNIST | **0.933 ± 0.002** | **0.776 ± 0.010** | 0.561 ± 0.020 | 0.912–0.920 / 0.731–0.768 |
| PathMNIST | **0.993 ± 0.001** | **0.925 ± 0.004** | 0.902 ± 0.005 | 0.944–0.990 / 0.728–0.911 |
| ChestMNIST | **0.770 ± 0.003** | **0.948 ± 0.000** | 0.042 ± 0.008 | 0.768–0.778 / 0.947–0.948 |

Los rangos oficiales son el mínimo y el máximo de los métodos de la tabla anterior.

Lectura:
- **DermaMNIST y PathMNIST superan a todos los métodos de referencia** en AUC y en accuracy, con
  una desviación entre semillas muy por debajo de la diferencia. **BreastMNIST y ChestMNIST
  quedan dentro del rango** (BreastMNIST en su parte alta).
- La comparación es entre configuraciones distintas: un ViT preentrenado en ImageNet frente a
  las ResNet y AutoML del artículo de MedMNIST, con su propio protocolo. No es un "mismo modelo,
  mejor resultado", sino una comprobación de que el pipeline del proyecto da resultados
  competitivos en datos médicos.
- **PathMNIST** baja de ~0,98 de accuracy en validación a 0,925 en test: su test procede de otro
  centro clínico (desplazamiento de distribución conocido del dataset).
- **ChestMNIST**: el F1 a 0,5 es casi nulo porque las 14 patologías son raras; la accuracy alta
  sale de los negativos. Por eso se elige el checkpoint por AUC, la métrica de referencia.
- **Umbral ajustado en validación**: en BreastMNIST (78 imágenes de validación) el F1 con ese
  umbral (0,727 ± 0,034) no mejora al de 0,5; en ChestMNIST sí (0,196 frente a 0,042). Ajustarlo
  sobre el propio test, como se hacía antes, siempre parecía mejorar.
- La **potencia media** medida (165–195 W) coincide con los 180 W calibrados para la RTX 3060 Ti
  con BigEarthNet: una validación independiente de esa constante del predictor. Los tiempos por
  época de este barrido no se usan como medida de rendimiento (había otros procesos en la CPU).

El primer baseline del 17/10/2026 (un run por dataset, checkpoint elegido por F1@0,5) dio
valores coherentes con esta tabla: AUC 0.889 / 0.931 / 0.993 / 0.772.

**Cuidado con BreastMNIST y DermaMNIST:** comparten imágenes entre train y test (en BreastMNIST, al menos el 37 % del
test), así que sus métricas salen mejor de lo debido ([`copias.md`](copias.md)).

Artefactos: `logs/local/medmnist_{breast,derma,path,chest}/single/vit_tiny_patch16_224/` (log,
CSVs por época, clase, batch y matriz de confusión y `test_<timestamp>.csv` de cada run).
