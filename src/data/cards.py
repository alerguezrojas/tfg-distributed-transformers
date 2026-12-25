"""Fichas de presentación de los datasets: lo que la web enseña y la ``DatasetSpec`` no guarda.

La ficha de ejecución (``DatasetSpec``) dice cómo se lee el dataset; esta dice qué es: tamaños de
referencia de las particiones, licencia, fuente y la unidad de cada muestra. Sin torch (la web
nunca lo importa), por eso vive aparte; ``tests/unit/test_dataset_cards.py`` comprueba que cada
dataset registrado tiene la suya y que las clases y las tareas no se contradicen.

Cada cifra sale de la documentación (``docs/datasets/``) y está comprobada contra los ficheros
reales: ``metadata.parquet`` (BigEarthNet), ``splits.csv`` (PANDA y los externos) y los ``.npz`` de
MedMNIST. Cuando el dataset está en la máquina la web cuenta de nuevo sobre los ficheros y estas
cifras solo son la referencia.

``in_memory`` dice si el dataset se carga entero en memoria (los ``.npz`` de MedMNIST) o se lee de un solo
fichero de imágenes pequeñas, que el sistema acaba teniendo en memoria (los ``hf_*``): entonces no se lee un fichero por imagen y el predictor no le pone el suelo de disco (``DISK_RIO["ram"]``).

``primary_metric`` es la métrica con la que la web compara los runs de un dataset (bloque "Mejor por
dataset" y página Dataset): una fija por dataset, distinta de la ``select_by`` con la que cada run
elige su mejor época (esa no cambia). Es la del benchmark o el reto de cada dataset: QWK en PANDA y los
externos de próstata, F1 macro en BigEarthNet y AUC en MedMNIST. Sin ella, la web usa la métrica más
usada por los runs del dataset.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetCard:
    name: str
    unit: str                                   # patch | biopsy | slide | core | image
    sizes: tuple[tuple[str, int], ...]          # reference size of each split that exists
    license: str | None = None
    source: str | None = None                   # citation, short
    url: str | None = None
    doc: str | None = None                      # file of docs/datasets/
    providers: tuple[str, ...] = ()             # centres of a multicentre dataset
    input_size: int = 224                       # side (px) the models receive by default
    external: bool = False                      # validation only: it is not trained on
    negative_class: str | None = None           # binary: name of the class the output is not
    positive_label: int = 0                     # binary: the label of the files that is the positive class
    primary_metric: str | None = None           # key of the metric the web ranks its runs by (qwk | auc | f1)
    in_memory: bool = False                     # loaded whole into memory: no file read per image
    default_mosaics: str | None = None          # tile mosaics: the folder used without data.mosaics

    @property
    def total(self) -> int:
        return sum(n for _, n in self.sizes)


_CARDS = (
    DatasetCard(
        "bigearthnet", "patch", (("train", 237_871), ("val", 122_342), ("test", 119_825)),
        license="CDLA-Permissive-1.0",
        source="Clasen et al., reBEN: Refined BigEarthNet (IGARSS 2025)",
        url="https://bigearth.net/", doc="bigearthnet.md", primary_metric="f1"),
    DatasetCard(
        "panda", "biopsy", (("train", 7_433), ("val", 1_593), ("test", 1_590)),
        license="CC BY-NC-SA 4.0",
        source="Bulten et al., PANDA challenge (Nature Medicine 2022)",
        url="https://doi.org/10.1038/s41591-021-01620-2", doc="panda.md",
        providers=("radboud", "karolinska"), input_size=512, primary_metric="qwk",
        default_mosaics="mosaics_l1_16x256"),
    DatasetCard(
        "sicapv2", "slide", (("test", 155),), license="CC BY 4.0",
        source="Silva-Rodriguez et al., SICAPv2 (Comput. Methods Programs Biomed. 2020)",
        url="https://data.mendeley.com/datasets/9xxm58dvs3", doc="sicapv2.md", input_size=512, external=True, primary_metric="qwk",
        default_mosaics="mosaics_36x256"),
    DatasetCard(
        "arvaniti_tma", "core", (("test", 886),), license="CC0 1.0",
        source="Arvaniti et al., Gleason grading of tissue microarrays (Sci. Rep. 2018)",
        url="https://doi.org/10.7910/DVN/OCYCMP", doc="arvaniti.md", input_size=512, external=True, primary_metric="qwk",
        default_mosaics="mosaics_36x256"),
    DatasetCard(
        "medmnist_breast", "image", (("train", 546), ("val", 78), ("test", 156)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); Al-Dhabyani et al., 2020",
        url="https://medmnist.com", doc="medmnist.md",
        negative_class="normal, benign", primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_derma", "image", (("train", 7_007), ("val", 1_003), ("test", 2_005)),
        license="CC BY-NC 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); HAM10000, Tschandl et al., 2018",
        url="https://medmnist.com", doc="medmnist.md", primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_path", "patch", (("train", 89_996), ("val", 10_004), ("test", 7_180)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); NCT-CRC-HE-100K, Kather et al., 2019",
        url="https://medmnist.com", doc="medmnist.md", primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_chest", "image", (("train", 78_468), ("val", 11_219), ("test", 22_433)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); ChestX-ray14, Wang et al., 2017",
        url="https://medmnist.com", doc="medmnist.md", primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_pneumonia", "image", (("train", 4_708), ("val", 524), ("test", 624)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); Kermany et al., 2018",
        url="https://medmnist.com", doc="medmnist.md", negative_class="normal", positive_label=1, primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_retina", "image", (("train", 1_080), ("val", 120), ("test", 400)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); DeepDRiD, Liu et al., 2022",
        url="https://medmnist.com", doc="medmnist.md", primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_blood", "image", (("train", 11_959), ("val", 1_712), ("test", 3_421)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); Acevedo et al., 2020",
        url="https://medmnist.com", doc="medmnist.md", primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_oct", "image", (("train", 97_477), ("val", 10_832), ("test", 1_000)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); Kermany et al., 2018",
        url="https://medmnist.com", doc="medmnist.md", primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_tissue", "image", (("train", 165_466), ("val", 23_640), ("test", 47_280)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); BBBC051, Woloshuk et al., 2021",
        url="https://medmnist.com", doc="medmnist.md", primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_organa", "image", (("train", 34_561), ("val", 6_491), ("test", 17_778)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); LiTS, Bilic et al., 2023",
        url="https://medmnist.com", doc="medmnist.md", primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_organc", "image", (("train", 12_975), ("val", 2_392), ("test", 8_216)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); LiTS, Bilic et al., 2023",
        url="https://medmnist.com", doc="medmnist.md", primary_metric="auc", in_memory=True),
    DatasetCard(
        "medmnist_organs", "image", (("train", 13_932), ("val", 2_452), ("test", 8_827)),
        license="CC BY 4.0", source="MedMNIST v2 (Yang et al., Sci. Data 2023); LiTS, Bilic et al., 2023",
        url="https://medmnist.com", doc="medmnist.md", primary_metric="auc", in_memory=True),
)

CARDS: dict[str, DatasetCard] = {c.name: c for c in _CARDS}


def card_of(name: str) -> DatasetCard:
    """The card of ``name``; a dataset registered without one gets an empty card (no sizes, no
    licence), so the page still opens and says what it does not know."""
    if name in CARDS:
        return CARDS[name]
    from src.data import hf_store          # it needs DatasetCard
    return (hf_store.card(name) if hf_store.is_hub(name) else None) or DatasetCard(name, "image", ())
