"""Fichas de presentación de las redes: lo que enseña la página Modelos de la web.

Cada ficha es una arquitectura (``vit_base_patch16_224``), no unos pesos: las variantes de pesos que
aparecen en los runs (``.augreg2_in21k_ft_in1k``, ``.fb_in22k``…) se agrupan bajo ella. Aquí solo va
lo que no se puede medir: la familia, de qué trata en una frase, cómo funciona y el artículo, con
las referencias comprobadas en arXiv. Las cifras (parámetros, GFLOPs, etapas, qué ve cada bloque)
las mide ``scripts/build_model_sheets.py`` en la red real y están en ``sheets.json``.

Sin torch, porque la web lo importa. ``tests/unit/test_model_cards.py`` comprueba que cada ficha
tiene sus medidas y que coinciden con la red construida.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

SHEETS_PATH = Path(__file__).with_name("sheets.json")


@dataclass(frozen=True)
class Paper:
    title: str
    authors: str
    year: int
    arxiv: str

    @property
    def url(self) -> str:
        return f"https://arxiv.org/abs/{self.arxiv}"


@dataclass(frozen=True)
class Family:
    """A kind of network: ``idea`` explains how it looks at an image, in (English, Spanish)."""

    key: str
    label: str
    idea: tuple[str, str]


@dataclass(frozen=True)
class ModelCard:
    id: str                              # ``model.name`` without the weights tag
    family: str
    headline: tuple[str, str]
    papers: tuple[Paper, ...]
    img_size: int = 224                  # resolution of the measures of the sheet
    patch: int | None = None             # side of the patch, if the network cuts the image in patches
    same_as: tuple[str, ...] = ()        # other registered names this sheet covers
    weights_note: tuple[str, str] | None = None
    non_commercial: bool = False
    in_docs: bool = False                # it has its own section in docs/modelos/README.md


_VIT = Paper("An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
             "Dosovitskiy et al.", 2020, "2010.11929")
_AUGREG = Paper("How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers",
                "Steiner et al.", 2021, "2106.10270")
_DEIT3 = Paper("DeiT III: Revenge of the ViT", "Touvron et al.", 2022, "2204.07118")
_EVA02 = Paper("EVA-02: A Visual Representation for Neon Genesis", "Fang et al.", 2023, "2303.11331")
_IJEPA = Paper("Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture",
               "Assran et al.", 2023, "2301.08243")
_MATFORMER = Paper("MatFormer: Nested Transformer for Elastic Inference", "Devvrit et al.", 2023, "2310.07707")
_XCIT = Paper("XCiT: Cross-Covariance Image Transformers", "El-Nouby et al.", 2021, "2106.09681")
_HISTO = Paper("HistoEncoder: a digital pathology foundation model for prostate cancer",
               "Pohjonen et al.", 2024, "2411.11458")
_SWIN = Paper("Swin Transformer: Hierarchical Vision Transformer using Shifted Windows",
              "Liu et al.", 2021, "2103.14030")
_SWIN2 = Paper("Swin Transformer V2: Scaling Up Capacity and Resolution", "Liu et al.", 2021, "2111.09883")
_MAXVIT = Paper("MaxViT: Multi-Axis Vision Transformer", "Tu et al.", 2022, "2204.01697")
_CONVNEXT = Paper("A ConvNet for the 2020s", "Liu et al.", 2022, "2201.03545")
_RESNET = Paper("Deep Residual Learning for Image Recognition", "He et al.", 2015, "1512.03385")
_EFFNET = Paper("EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks",
                "Tan and Le", 2019, "1905.11946")
_EFFNET2 = Paper("EfficientNetV2: Smaller Models and Faster Training", "Tan and Le", 2021, "2104.00298")


FAMILIES: dict[str, Family] = {f.key: f for f in (
    Family("vit", "ViT", (
        "The image is cut into patches and each patch becomes a token. In every block, each token "
        "compares itself with all the others and takes in a mix of them (self-attention). The grid never "
        "shrinks: the last block works at the same resolution as the first.",
        "La imagen se corta en patches y cada patch pasa a ser un token. En cada bloque, cada token se "
        "compara con todos los demás y recoge una mezcla de ellos (autoatención). La rejilla no se reduce "
        "nunca: el último bloque trabaja a la misma resolución que el primero.")),
    Family("xcit", "XCiT", (
        "It keeps the fixed grid of a ViT, but attention compares channels with channels instead of patches "
        "with patches, so its cost grows linearly with the number of patches. Small convolutions let each "
        "patch talk to its neighbours.",
        "Mantiene la rejilla fija de un ViT, pero la atención compara canales con canales en lugar de patches "
        "con patches, así que su coste crece linealmente con el número de patches. Unas convoluciones "
        "pequeñas comunican cada patch con sus vecinos.")),
    Family("swin", "Swin", (
        "Attention stays inside small windows, and every other block shifts the windows so that "
        "neighbours end up talking. Between stages the grid is halved and the channels double, like in a "
        "convolutional network.",
        "La atención se queda dentro de ventanas pequeñas y, en bloques alternos, las ventanas se desplazan "
        "para que las vecinas acaben comunicándose. Entre etapas la rejilla se reduce a la mitad y los "
        "canales se duplican, como en una red convolucional.")),
    Family("maxvit", "MaxViT", (
        "Each block joins three steps: a convolution, attention inside a window, and attention between "
        "positions spread over the whole image. That way every block mixes near and far without comparing "
        "every pair of positions.",
        "Cada bloque junta tres pasos: una convolución, atención dentro de una ventana y atención entre "
        "posiciones repartidas por toda la imagen. Así cada bloque mezcla lo cercano y lo lejano sin comparar "
        "todos los pares de posiciones.")),
    Family("convnext", "ConvNeXt", (
        "A convolutional network rebuilt with the lessons of transformers: 7×7 convolutions that "
        "treat each channel separately, followed by a small network that mixes the channels. It has no "
        "attention at all.",
        "Una red convolucional rehecha con lo aprendido de los transformers: convoluciones de 7×7 que tratan "
        "cada canal por separado y, detrás, una red pequeña que mezcla los canales. No tiene nada de "
        "atención.")),
    Family("resnet", "ResNet", (
        "Stacks of 3×3 convolutions with a shortcut that adds the input of each block to its output, "
        "which is what allows training so many layers. Each block only sees its immediate surroundings; the "
        "wide view comes from stacking blocks and shrinking the grid.",
        "Pilas de convoluciones de 3×3 con un atajo que suma la entrada de cada bloque a su salida, que es lo "
        "que permite entrenar tantas capas. Cada bloque solo ve su entorno inmediato; la vista amplia llega "
        "al apilar bloques y reducir la rejilla.")),
    Family("efficientnet", "EfficientNet", (
        "Blocks that widen the channels, convolve each one separately and narrow them again, which saves "
        "most of the arithmetic. Depth, width and resolution grow together with a fixed recipe from one size "
        "to the next.",
        "Bloques que ensanchan los canales, los convolucionan uno a uno y los vuelven a estrechar, con lo que "
        "se ahorra la mayor parte de las operaciones. De un tamaño al siguiente, profundidad, anchura y "
        "resolución crecen juntas con una receta fija.")),
)}


_CARDS = (
    ModelCard("vit_tiny_patch16_224", "vit", (
        "The smallest ViT: quick to train and useful to try things out",
        "El ViT más pequeño: se entrena rápido y sirve para hacer pruebas"), (_VIT, _AUGREG), patch=16),
    ModelCard("vit_small_patch16_224", "vit", (
        "A ViT with a quarter of the parameters of ViT-B and the same depth",
        "Un ViT con la cuarta parte de los parámetros de ViT-B y la misma profundidad"), (_VIT, _AUGREG), patch=16),
    ModelCard("vit_base_patch16_224", "vit", (
        "The reference ViT, the one most of this project was measured with",
        "El ViT de referencia, con el que se midió la mayor parte de este proyecto"), (_VIT, _AUGREG), patch=16),
    ModelCard("vit_large_patch16_224", "vit", (
        "Twice as deep as ViT-B and a third wider",
        "El doble de profundo que ViT-B y un tercio más ancho"), (_VIT, _AUGREG), patch=16),
    ModelCard("matvit_small_patch16_224", "vit", (
        "An elastic ViT: one training gives a network that can run at four widths",
        "Un ViT elástico: de un solo entrenamiento sale una red que funciona a cuatro anchos"),
        (_MATFORMER, _VIT), patch=16, same_as=("matvit_tiny_patch16_224", "matvit_base_patch16_224"), in_docs=True,
        weights_note=("It starts from the weights of the ViT of the same size. The figures are those of the full width.",
                      "Parte de los pesos del ViT del mismo tamaño. Las cifras son las del ancho completo.")),
    ModelCard("deit3_small_patch16_224", "vit", (
        "The structure of a ViT-S with a simpler, stronger training recipe",
        "La estructura de un ViT-S con una receta de entrenamiento más simple y más fuerte"), (_DEIT3,), patch=16),
    ModelCard("eva02_small_patch14_224", "vit", (
        "A ViT-S with 14-pixel patches, pretrained by filling in hidden parts of the image",
        "Un ViT-S con patches de 14 píxeles, preentrenado completando partes ocultas de la imagen"),
        (_EVA02,), patch=14),
    ModelCard("ijepa_vith14_1k", "vit", (
        "A huge ViT pretrained without labels, by predicting the content of hidden regions",
        "Un ViT enorme preentrenado sin etiquetas, prediciendo el contenido de regiones ocultas"),
        (_IJEPA,), patch=14, same_as=("ijepa_vith14_22k",), non_commercial=True, in_docs=True,
        weights_note=("Two sets of weights: ImageNet-1k and ImageNet-22k (`ijepa_vith14_22k`).",
                      "Dos juegos de pesos: ImageNet-1k e ImageNet-22k (`ijepa_vith14_22k`).")),
    ModelCard("xcit_small_12_p16_224", "xcit", (
        "The size of a ViT-S, with attention between channels",
        "El tamaño de un ViT-S, con atención entre canales"), (_XCIT,), patch=16),
    ModelCard("histoencoder_prostate_s", "xcit", (
        "An XCiT-S pretrained on prostate tissue instead of everyday photographs",
        "Un XCiT-S preentrenado con tejido de próstata en lugar de fotografías corrientes"),
        (_HISTO, _XCIT), patch=16, in_docs=True,
        weights_note=("Pretrained without labels on 48 million prostate tissue tiles.",
                      "Preentrenado sin etiquetas con 48 millones de teselas de tejido de próstata.")),
    ModelCard("histoencoder_prostate_m", "xcit", (
        "The larger HistoEncoder, with twice the blocks",
        "El HistoEncoder grande, con el doble de bloques"), (_HISTO, _XCIT), patch=16, in_docs=True,
        weights_note=("Pretrained without labels on 48 million prostate tissue tiles.",
                      "Preentrenado sin etiquetas con 48 millones de teselas de tejido de próstata.")),
    ModelCard("swin_tiny_patch4_window7_224", "swin", (
        "The smallest Swin, similar in size to a ResNet-50",
        "El Swin más pequeño, de tamaño parecido a una ResNet-50"), (_SWIN,), patch=4),
    ModelCard("swinv2_tiny_window8_256", "swin", (
        "Swin revised to move better between resolutions",
        "El Swin revisado para cambiar mejor de resolución"), (_SWIN2,), img_size=256, patch=4),
    ModelCard("maxvit_tiny_tf_512", "maxvit", (
        "Convolution, near attention and far attention in every block",
        "Convolución, atención cercana y atención lejana en cada bloque"), (_MAXVIT,)),
    ModelCard("convnext_tiny", "convnext", (
        "The convolutional answer to Swin-T, almost equal in parameters and operations",
        "La respuesta convolucional a Swin-T, casi igual en parámetros y operaciones"), (_CONVNEXT,), patch=4),
    ModelCard("convnext_small", "convnext", (
        "ConvNeXt-T with a third stage three times as deep",
        "ConvNeXt-T con una tercera etapa el triple de profunda"), (_CONVNEXT,), patch=4),
    ModelCard("resnet50", "resnet", (
        "The classic convolutional network, the usual yardstick",
        "La red convolucional clásica, la vara de medir habitual"), (_RESNET,)),
    ModelCard("efficientnet_b0", "efficientnet", (
        "Very few operations, but a lot of memory traffic for each one",
        "Muy pocas operaciones, pero mucho tráfico de memoria por cada una"), (_EFFNET,)),
    ModelCard("efficientnet_b3", "efficientnet", (
        "EfficientNet-B0 made deeper and wider",
        "EfficientNet-B0 más profunda y más ancha"), (_EFFNET,)),
    ModelCard("tf_efficientnetv2_s", "efficientnet", (
        "EfficientNet redesigned to train faster, with ordinary convolutions in the first stages",
        "EfficientNet rediseñada para entrenar más rápido, con convoluciones normales en las primeras etapas"),
        (_EFFNET2,)),
)

CARDS: tuple[ModelCard, ...] = _CARDS
_BY_ID = {c.id: c for c in CARDS} | {alias: c for c in CARDS for alias in c.same_as}


def split_tag(name: str) -> tuple[str, str]:
    """``(architecture, weights tag)`` of a ``model.name`` ('' when it has no tag)."""
    base, _, tag = name.partition(".")
    return base, tag


def card_for(name: str) -> ModelCard | None:
    """The card of the architecture of ``name`` (with or without weights tag), if it has one."""
    return _BY_ID.get(split_tag(name)[0])


@lru_cache(maxsize=1)
def sheets() -> dict[str, dict]:
    """The measures of every card, by card id."""
    return json.loads(SHEETS_PATH.read_text(encoding="utf-8"))


# ── What a weights tag says ────────────────────────────────────────────────────

_IMAGENET = {"1k": "ImageNet-1k", "12k": "ImageNet-12k", "21k": "ImageNet-21k", "22k": "ImageNet-22k"}


def training_sets(tag: str) -> tuple[bool, tuple[str, ...]]:
    """``(masked image modelling, the datasets in order)`` that a timm tag names:
    'augreg_in21k_ft_in1k' is ImageNet-21k and then ImageNet-1k, 'mim_in22k' hides part of the
    image and has the network fill it in."""
    sets = tuple(_IMAGENET[k] for k in re.findall(r"(?:^|_)in(1k|12k|21k|22k)(?=_|$)", tag))
    return "mim" in tag.split("_"), sets
