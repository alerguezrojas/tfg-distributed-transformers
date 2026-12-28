# ¿Preentrenar con imágenes médicas o genéricas? Trabajo relacionado

> Búsqueda del 28/12/2026. Pregunta: ¿ha comparado alguien una red preentrenada con imágenes médicas y otra
> con imágenes genéricas (ImageNet), como hicimos con HistoEncoder y XCiT-S en PANDA
> ([`panda.md`](../datasets/panda.md#histoencoder-frente-a-imagenet-con-36-teselas-a-1024-px-15-16122026))?
> No es una revisión sistemática: son unas diez búsquedas y los trabajos más cercanos que salieron.

## Respuesta corta

Sí, y lo que dicen encaja con lo nuestro: el preentrenamiento médico ayuda sobre todo **con pocos datos** o con la
red **congelada**; con muchos datos y la red ajustada entera, la genérica se acerca o la iguala. Y ninguna
de las dos evita que el resultado cambie de un hospital a otro.

## Los más cercanos

| Trabajo | Qué compara | Qué sale | Frente a lo nuestro |
|---|---|---|---|
| Mulliqi et al., *Nature Communications* 2026 [1] | UNI y Virchow2 congelados frente a EfficientNetV2-S (ImageNet) ajustada de extremo a extremo. Más de 100 000 biopsias de próstata, 6268 pacientes, 15 centros | Con todos los datos, QWK 0,91 los tres en interno y 0,87 (genérica), 0,86 (UNI) y 0,85 (Virchow2) en externo. Las médicas ayudan con pocos datos y gastan hasta 35 veces más energía | Coincide |
| Tang et al., NeurIPS 2025 [2] | ResNet de ImageNet ajustada de extremo a extremo frente a CHIEF, UNI y GigaPath congelados; PANDA, entre otros | PANDA, exactitud: 78,8 % la ResNet-50 ajustada; 76,4 % la mejor combinación con un modelo de patología (UNI) | Coincide: ajustar la red entera compensa |
| Gustafsson y Rantalainen, 2024 (v2) [3] | Once modelos de patología y una ResNet-50 de ImageNet, todos congelados, en PANDA | Los de patología ganan dentro de los mismos hospitales. Entrenando en Radboud y probando en Karolinska caen todos (UNI con ABMIL: 0,888 en PANDA completo, 0,247 en ese caso) | Mismo aviso: mirar cada hospital |
| Pohjonen et al., 2024 [4] | HistoEncoder frente a la misma XCiT-S con ImageNet (DINO en los dos), cáncer sí o no por tesela | Gana HistoEncoder en Karolinska y en Radboud, también con muy pocos datos | En parte: a nosotros nos sube el AUC de cáncer, pero no el QWK |
| Kang et al., CVPR 2023 [5] | Las mismas redes con TCGA o con ImageNet, en cinco conjuntos de tejido | Gana el preentrenamiento con patología; la ventaja se reduce al ajustar la red entera (ViT-S/16 en CRC con todos los datos: 95,81 % las dos) | Coincide |

## Otros

- **Los modelos de patología reconocen el hospital.** De Jong et al. [6]: en los diez evaluados se predice mejor el
  centro de origen que el tejido o el tipo de cáncer. Kömen et al. [7] ven lo mismo, y normalizar la tinción no lo quita.
- **Fuera de su dominio no ayudan.** Gallagher-Syed et al. [8]: en inmunohistoquímica autoinmune, los modelos de
  patología no superan de forma significativa a los de ImageNet.
- **Depende de la tarea y del tamaño.** Kataria et al. [9]: con pocos datos mejora la segmentación de glándulas, pero no
  la de células.
- **En radiología no hay acuerdo.** Juodelyte et al. [10] repiten la comparación de RadImageNet con ImageNet en siete
  tareas y suele ganar ImageNet, al contrario que el artículo original. En [11] aciertan parecido, pero la red de
  ImageNet se apoya más en atajos.
- **ImageNet tampoco es imprescindible.** Raghu et al. [12]: con unas 200 000 imágenes médicas apenas mejora a empezar
  de cero.

## Qué tiene de propio nuestro experimento

- Es **la misma red** (XCiT-S/16) ajustada entera en los dos casos. En [1], [2] y [3] cambian a la vez el diseño y el
  preentrenamiento, y los modelos de patología van congelados. En [4] la red es la misma, pero la tarea es otra (cáncer
  por tesela, no el grado de la biopsia).
- **No es del todo limpio:** HistoEncoder se preentrenó con DINO y nuestra XCiT-S de ImageNet es supervisada
  (`fb_in1k`). Cambian los datos y el método. En [4] comparan con DINO en las dos.
- Damos el resultado **por hospital** entrenando con los dos: la médica gana en Karolinska y no en Radboud. En lo
  revisado no ha salido otro trabajo que lo dé para el grado con la misma red.

## Qué probar

1. **Con el 10 % de las biopsias:** según [1] y [4], es donde más debería ayudar HistoEncoder.
2. **De un hospital a otro:** entrenar con uno y evaluar en el otro, como [3], con la red ajustada entera.
3. **XCiT-S de ImageNet con DINO** (los pesos existen en el repositorio de DINO), para que solo cambien los datos.

## Referencias

Comprobadas el 28/12/2026 en arXiv, Crossref o Europe PMC. *Texto*: leído el texto, al menos los resultados y tablas
citados. *Resumen*: solo el resumen.

1. Mulliqi, N. et al. "Comparative analysis of end-to-end learning and foundation models for clinical-grade prostate
   pathology". *Nature Communications* (26/10/2026). DOI
   [10.1038/s41467-026-78996-7](https://doi.org/10.1038/s41467-026-78996-7), PMC13796288. *Texto.*
2. Tang, W., Qin, R., Fang, H., Zhou, F., Chen, H. et al. "Revisiting End-to-End Learning with Slide-level Supervision in
   Computational Pathology". NeurIPS 2025, [arXiv:2506.02408](https://arxiv.org/abs/2506.02408). *Texto* (tabla 2).
3. Gustafsson, F. K., Rantalainen, M. "Evaluating Computational Pathology Foundation Models for Prostate Cancer Grading
   under Distribution Shifts". [arXiv:2410.06723](https://arxiv.org/abs/2410.06723) (v2). *Texto.*
4. Pohjonen, J. et al. "HistoEncoder: a digital pathology foundation model for prostate cancer".
   [arXiv:2411.11458](https://arxiv.org/abs/2411.11458) (2024). *Texto* (tablas S1 a S3).
5. Kang, M., Song, H., Park, S., Yoo, D., Pereira, S. "Benchmarking Self-Supervised Learning on Diverse Pathology
   Datasets". CVPR 2023, [arXiv:2212.04690](https://arxiv.org/abs/2212.04690). *Texto* (tablas 4 a 6).
6. de Jong, E. D., Marcus, E., Teuwen, J. "Current Pathology Foundation Models are unrobust to Medical Center
   Differences". [arXiv:2501.18055](https://arxiv.org/abs/2501.18055) (2025). *Resumen.*
7. Kömen, J., Marienwald, H., Dippel, J., Hense, J. et al. "Do Histopathological Foundation Models Eliminate Batch
   Effects? A Comparative Study". Taller AIM-FM de NeurIPS 2024,
   [arXiv:2411.05489](https://arxiv.org/abs/2411.05489). *Resumen.*
8. Gallagher-Syed, A. et al. "Going Beyond H&E and Oncology: How Do Histopathology Foundation Models Perform for
   Multi-stain IHC and Immunology?". Taller de NeurIPS 2024,
   [arXiv:2410.21560](https://arxiv.org/abs/2410.21560). *Resumen.*
9. Kataria, T., Knudsen, B., Elhabian, S. "To pretrain or not to pretrain? A case study of domain-specific pretraining for
   semantic segmentation in histopathology". [arXiv:2307.03275](https://arxiv.org/abs/2307.03275) (2023). *Resumen.*
10. Juodelyte, D., Jiménez-Sánchez, A., Cheplygina, V. "Revisiting Hidden Representations in Transfer Learning for Medical
    Imaging". TMLR 2023, [arXiv:2302.08272](https://arxiv.org/abs/2302.08272). *Resumen.*
11. Juodelyte, D. et al. "Source Matters: Source Dataset Impact on Model Robustness in Medical Imaging".
    [arXiv:2403.04484](https://arxiv.org/abs/2403.04484) (2024). *Resumen.*
12. Raghu, M., Zhang, C., Kleinberg, J., Bengio, S. "Transfusion: Understanding Transfer Learning for Medical Imaging".
    NeurIPS 2019, [arXiv:1902.07208](https://arxiv.org/abs/1902.07208). *Texto* (secciones 3.1 a 3.3).
