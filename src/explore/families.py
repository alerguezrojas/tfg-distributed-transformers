"""Qué es cada familia de redes de timm, en una frase (inglés, español).

La clave es el módulo de timm que la define. Una familia sin frase se muestra con su nombre: no se
explica lo que no se ha comprobado.
"""
from __future__ import annotations

FAMILIES: dict[str, tuple[str, str, str]] = {
    "beit": ("BEiT", "A ViT that first learns by filling in hidden patches", "Un ViT que primero aprende completando patches ocultos"),
    "byobnet": ("ByobNet", "Convolutional, built from interchangeable blocks", "Convolucional, montada con bloques intercambiables"),
    "cait": ("CaiT", "A deeper ViT that gathers the class only in its last blocks", "Un ViT más profundo que reúne la clase solo en los últimos bloques"),
    "convit": ("ConViT", "A ViT that starts by looking nearby, like a convolution", "Un ViT que empieza mirando cerca, como una convolución"),
    "convmixer": ("ConvMixer", "Patches like a ViT, but mixed only with convolutions", "Patches como un ViT, pero mezclados solo con convoluciones"),
    "convnext": ("ConvNeXt", "Convolutional, rebuilt with what transformers taught", "Convolucional, rehecha con lo aprendido de los transformers"),
    "davit": ("DaViT", "Alternates attention between positions and between channels", "Alterna atención entre posiciones y entre canales"),
    "deit": ("DeiT", "A ViT trained with a stronger recipe and no extra data", "Un ViT entrenado con una receta más fuerte y sin datos extra"),
    "densenet": ("DenseNet", "Convolutional: every layer receives all the previous ones", "Convolucional: cada capa recibe todas las anteriores"),
    "edgenext": ("EdgeNeXt", "Convolution with a little attention, meant for phones", "Convolución con algo de atención, pensada para móviles"),
    "efficientformer": ("EfficientFormer", "A transformer arranged to be as fast as a mobile network", "Un transformer ordenado para ir tan rápido como una red de móvil"),
    "efficientformer_v2": ("EfficientFormerV2", "A small transformer tuned for speed and size at once", "Un transformer pequeño ajustado a la vez en velocidad y tamaño"),
    "efficientnet": ("EfficientNet", "Convolutional, with very few operations for its accuracy", "Convolucional, con muy pocas operaciones para lo que acierta"),
    "efficientvim": ("EfficientViM", "Mixes the image with a state space model instead of attention", "Mezcla la imagen con un modelo de espacio de estados en lugar de atención"),
    "efficientvit_msra": ("EfficientViT", "A transformer that spends less memory traffic per block", "Un transformer que mueve menos memoria en cada bloque"),
    "eva": ("EVA", "A modern ViT, with rotary positions", "Un ViT moderno, con posiciones rotatorias"),
    "fastvit": ("FastViT", "Convolution and attention, merged into simpler layers to run", "Convolución y atención, que se funden en capas más simples al usarla"),
    "focalnet": ("FocalNet", "Replaces attention with a summary of the surroundings", "Cambia la atención por un resumen de lo que rodea a cada punto"),
    "ghostnet": ("GhostNet", "Convolutional: makes part of its channels cheaply from others", "Convolucional: saca parte de sus canales de otros, a bajo coste"),
    "hgnet": ("HGNet", "Convolutional, designed to run fast on GPUs", "Convolucional, diseñada para ir rápido en GPU"),
    "hiera": ("Hiera", "A transformer in stages with no extra parts, taught by filling in what is hidden", "Un transformer por etapas sin piezas añadidas, que aprende completando lo oculto"),
    "hrnet": ("HRNet", "Convolutional: keeps a high resolution branch to the end", "Convolucional: mantiene hasta el final una rama a alta resolución"),
    "iformer": ("iFormer", "Convolution first and light attention later, for phones", "Primero convolución y luego una atención ligera, para móviles"),
    "inception_next": ("InceptionNeXt", "ConvNeXt with its large convolution split into four cheaper ones", "ConvNeXt con su convolución grande partida en cuatro más baratas"),
    "levit": ("LeViT", "A transformer shaped like a convolutional network, for speed", "Un transformer con forma de red convolucional, para ir rápido"),
    "lowformer": ("LowFormer", "Attention at low resolution, to run fast on real hardware", "Atención a baja resolución, para ir rápido en máquinas reales"),
    "mambaout": ("MambaOut", "The Mamba block without its state space part", "El bloque de Mamba sin su parte de espacio de estados"),
    "maxxvit": ("CoAtNet, MaxViT", "Convolution in the first stages and attention in the last", "Convolución en las primeras etapas y atención en las últimas"),
    "metaformer": ("MetaFormer", "The skeleton of a transformer with a simpler mixer", "El esqueleto de un transformer con una mezcla más simple"),
    "mlp_mixer": ("MLP-Mixer", "Neither attention nor convolution: only dense layers", "Ni atención ni convolución: solo capas densas"),
    "mobilenetv3": ("MobileNet", "Convolutional, for phones", "Convolucional, para móviles"),
    "mobilevit": ("MobileViT", "A mobile network with small transformers inside", "Una red de móvil con transformers pequeños dentro"),
    "mvitv2": ("MViTv2", "A transformer that lowers resolution as it goes deeper", "Un transformer que baja la resolución al avanzar"),
    "nextvit": ("Next-ViT", "Convolution and attention, arranged for fast deployment", "Convolución y atención, ordenadas para ir rápido en producción"),
    "nfnet": ("NFNet", "Convolutional, without batch normalisation", "Convolucional, sin normalización por lotes"),
    "pvt_v2": ("PVTv2", "A transformer in stages, with attention over a reduced image", "Un transformer por etapas, con atención sobre la imagen reducida"),
    "qwen3_vit": ("Qwen3 ViT", "The eye of a language model that also reads images", "El ojo de un modelo de lenguaje que también lee imágenes"),
    "regnet": ("RegNet", "Convolutional, with sizes that follow a simple rule", "Convolucional, con tamaños que siguen una regla sencilla"),
    "repvit": ("RepViT", "Convolutional, arranged like a light transformer", "Convolucional, ordenada como un transformer ligero"),
    "resnet": ("ResNet", "The classic convolutional network", "La red convolucional clásica"),
    "resnetv2": ("ResNetV2", "ResNet with the normalisation before each convolution", "ResNet con la normalización antes de cada convolución"),
    "rexnet": ("ReXNet", "A mobile network that widens little by little", "Una red de móvil que se ensancha poco a poco"),
    "sequencer": ("Sequencer", "Reads the image with recurrent networks instead of attention", "Lee la imagen con redes recurrentes en lugar de atención"),
    "swin_transformer": ("Swin", "Attention inside small windows that shift", "Atención dentro de ventanas pequeñas que se desplazan"),
    "swin_transformer_v2": ("Swin V2", "Swin revised to change resolution better", "Swin revisado para cambiar mejor de resolución"),
    "tiny_vit": ("TinyViT", "A small transformer that learnt from a much bigger one", "Un transformer pequeño que aprendió de otro mucho mayor"),
    "vision_transformer": ("ViT", "Attention among all the patches in every block", "Atención entre todos los patches en cada bloque"),
    "volo": ("VOLO", "A transformer that looks at fine detail before the whole", "Un transformer que mira el detalle fino antes que el conjunto"),
    "xcit": ("XCiT", "Attention between channels instead of between patches", "Atención entre canales en lugar de entre patches"),
}


def label(family: str) -> str:
    return FAMILIES[family][0] if family in FAMILIES else family


def idea(family: str) -> tuple[str, str]:
    return FAMILIES[family][1:] if family in FAMILIES else ("", "")
