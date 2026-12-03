"""Arvaniti / TMA de Zúrich (Arvaniti et al., 2018): validación externa de los modelos de PANDA.

Un mosaico por cilindro (spot) de TMA con el formato de PANDA (tiles de 256 px a la escala
física de PANDA, ``scripts/prepare_arvaniti.py``), ISUP derivado del Gleason de las máscaras y
una partición "solo test". ``data.grade_column: isup_grade_p2`` usa al segundo patólogo (solo
en los cilindros de test; el resto cae a ``isup_grade``). Detalle en docs/datasets/arvaniti.md.
"""
from src.data.panda import external_spec

ARVANITI_TMA = external_spec(
    "arvaniti_tma", "Arvaniti Zurich TMA — prostate cores (external validation), ISUP from masks",
    "mosaics_36x256")
