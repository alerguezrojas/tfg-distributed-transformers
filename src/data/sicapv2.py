"""SICAPv2 (Silva-Rodríguez et al., 2020): validación externa de los modelos de PANDA.

Un mosaico por portaobjetos con el formato de PANDA (36 tiles de 256 px a la escala física de
PANDA, ``scripts/prepare_sicapv2.py``), ISUP derivado del Gleason del portaobjetos y una partición
"solo test". Es el lector de PANDA con otra ficha: ver :func:`src.data.panda.external_spec` y
docs/datasets/sicapv2.md. Claves: ``data.root``, ``data.mosaics`` (``mosaics_36x256``),
``data.splits``, ``data.image_size``.
"""
from src.data.panda import external_spec

SICAPV2 = external_spec(
    "sicapv2", "SICAPv2 — prostate slides (external validation), ISUP grade from the Gleason score",
    "mosaics_36x256")
