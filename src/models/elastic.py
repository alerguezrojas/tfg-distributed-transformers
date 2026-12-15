"""Modelos elásticos (MatFormer/MatViT): un ViT de timm con el FFN anidado.

Cada bloque FFN (``fc1`` → act → ``fc2``) se puede usar con sus primeras ``h`` neuronas ocultas:
el submodelo de ancho ``w`` es el **prefijo** de las neuronas, ``h = w · dff``, con ``w`` en
:data:`FFN_WIDTHS` (dff/8, dff/4, dff/2, dff, los de MatFormer). Los parámetros son los de timm
(mismos nombres), así que los pesos preentrenados cargan con ``strict`` y un checkpoint de un
``vit_*`` sirve para arrancar uno elástico.

* ``matvit_{tiny,small,base}_patch16_224``: el ViT de timm del mismo tamaño (mismos pesos
  preentrenados) con el FFN elástico. En ``train()`` cada *forward* sortea **un** ancho, uniforme
  y el mismo en todos los bloques; en ``eval()`` usa el completo salvo que se fije con
  :meth:`ElasticViT.set_width`.
* ``matvit_*.ffn12`` / ``.ffn25`` / ``.ffn50``: la red pequeña **real** (un ViT de timm con el
  ``mlp_ratio`` reducido) partiendo del prefijo de los pesos preentrenados. Entrenan, miden y se
  perfilan como cualquier ViT; el ancho completo es el propio ``vit_*_patch16_224``.

El sorteo del ancho sale de ``(semilla, nº de forwards de entrenamiento)``: todos los *ranks* de DDP
eligen lo mismo en cada paso, el contador es un *buffer* del modelo (un checkpoint reanuda la
secuencia) y no se toca el estado aleatorio global (los runs de los demás modelos no cambian).

Referencia: Devvrit et al., *MatFormer: Nested Transformer for Elastic Inference*,
arXiv:2310.07707 (``docs/research/modelos_elasticos.md``).
"""
from __future__ import annotations

import math
import random

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import Mlp
from timm.models.vision_transformer import VisionTransformer

from src.models.backbones import BackboneSpec, register_backbone

#: Fracciones de las neuronas ocultas del FFN de MatFormer (dff/8, dff/4, dff/2, dff).
FFN_WIDTHS: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0)
#: Sufijo de nombre (``matvit_small_patch16_224.ffn25``, ficheros de ``eval --ffn-width``).
FFN_TAGS: dict[float, str] = {0.125: "ffn12", 0.25: "ffn25", 0.5: "ffn50", 1.0: "ffn100"}

#: Tamaño → ViT de timm del que parte (y cuyos pesos preentrenados usa el proyecto).
SIZES: dict[str, str] = {"tiny": "vit_tiny_patch16_224", "small": "vit_small_patch16_224",
                         "base": "vit_base_patch16_224"}
ELASTIC_NAMES: tuple[str, ...] = tuple(f"matvit_{s}_patch16_224" for s in SIZES)

DEFAULT_SEED = 0
_STEP_BUFFER = "elastic_step"


def match_width(width: float) -> float:
    """``width`` como el valor canónico de :data:`FFN_WIDTHS` (error claro si no es uno)."""
    for w in FFN_WIDTHS:
        if math.isclose(width, w, rel_tol=0.0, abs_tol=1e-9):
            return w
    raise ValueError(f"ancho de FFN {width!r} no válido; los anidados son {list(FFN_WIDTHS)}")


def width_at(step: int, seed: int = DEFAULT_SEED) -> float:
    """Ancho que sortea el forward de entrenamiento número ``step``: uniforme sobre
    :data:`FFN_WIDTHS`, determinista en ``(seed, step)`` y con un generador local (el estado
    aleatorio global de ``random``, ``numpy`` y ``torch`` no se toca)."""
    u = random.Random(seed * 1_000_003 + step).random()
    return FFN_WIDTHS[int(u * len(FFN_WIDTHS))]


def hidden_for(width: float, full_hidden: int) -> int:
    return max(1, round(match_width(width) * full_hidden))


class ElasticMlp(Mlp):
    """``Mlp`` de timm que, con ``active`` fijado, usa solo las primeras ``active`` neuronas
    ocultas: filas de ``fc1`` y columnas de ``fc2``. Sin ``active`` (o completo) es el ``Mlp``
    original. Las neuronas sin usar reciben gradiente cero (no ``None``: DDP no lo notaría)."""

    active: int | None = None

    def forward(self, x, *args, **kwargs):
        h = self.active
        if h is None or h >= self.fc1.out_features:
            return super().forward(x, *args, **kwargs)
        b1 = None if self.fc1.bias is None else self.fc1.bias[:h]
        x = self.drop1(self.act(F.linear(x, self.fc1.weight[:h], b1)))
        return self.drop2(F.linear(x, self.fc2.weight[:, :h], self.fc2.bias))


class ElasticViT(VisionTransformer):
    """ViT de timm con el FFN elástico (se obtiene con :func:`make_elastic`, que cambia la clase
    del modelo ya construido: nombres de parámetros y ``blocks``/``patch_embed`` no cambian)."""

    elastic = True

    def forward(self, x, *args, **kwargs):
        w = self._next_width()
        self.last_width = w
        for block in self.blocks:
            block.mlp.active = hidden_for(w, block.mlp.fc1.out_features)
        return super().forward(x, *args, **kwargs)

    def _next_width(self) -> float:
        if self._fixed_width is not None:
            return self._fixed_width
        if not self.training:
            return 1.0
        w = width_at(self._n_steps, self.width_seed)
        self._n_steps += 1
        getattr(self, _STEP_BUFFER).add_(1)
        return w

    def set_width(self, width: float | None) -> None:
        """Fija el ancho (en ``train()`` y en ``eval()``); ``None`` vuelve al comportamiento por
        defecto: sorteo en entrenamiento, ancho completo en evaluación."""
        self._fixed_width = None if width is None else match_width(width)

    @property
    def width(self) -> float:
        """Ancho que usaría ahora un forward de evaluación."""
        return 1.0 if self._fixed_width is None else self._fixed_width

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Un checkpoint de un ViT normal (sin contador) también carga: el contador empieza en 0.
        state_dict.setdefault(prefix + _STEP_BUFFER, getattr(self, _STEP_BUFFER).detach().clone())
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if not getattr(self, _STEP_BUFFER).is_meta:
            self._n_steps = int(getattr(self, _STEP_BUFFER).item())


def make_elastic(vit: VisionTransformer, base: str, ctor: dict, seed: int = DEFAULT_SEED
                 ) -> ElasticViT:
    """Convierte ``vit`` (un ``VisionTransformer`` de timm con FFN ``fc1``→``fc2``) en elástico,
    en el sitio. ``base`` y ``ctor`` (``num_classes``, ``in_chans``, ``img_size``…) son con lo que
    se construyó: :func:`extract_submodel` los reutiliza."""
    if type(vit) is not VisionTransformer:
        raise ValueError(f"solo se hace elástico un VisionTransformer de timm, no {type(vit).__name__}")
    for block in vit.blocks:
        mlp = block.mlp
        if type(mlp) is not Mlp or not isinstance(mlp.norm, nn.Identity) or mlp.fc1.bias is None:
            raise ValueError("el FFN elástico necesita el Mlp estándar de timm (fc1 → act → fc2)")
        mlp.__class__ = ElasticMlp
    vit.__class__ = ElasticViT
    vit.register_buffer(_STEP_BUFFER, torch.zeros((), dtype=torch.long))
    vit.width_seed = seed
    vit.last_width = 1.0
    vit._n_steps = 0
    vit._fixed_width = None
    vit._elastic_base = base
    vit._elastic_ctor = dict(ctor)
    return vit


def _ctor_kwargs(cfg: dict) -> dict:
    """Argumentos de ``timm.create_model`` sin ``pretrained``, como los usa ``TimmClassifier``."""
    kwargs = {"num_classes": 0, "in_chans": cfg.get("in_chans", 3)}
    if cfg.get("img_size"):
        kwargs["img_size"] = cfg["img_size"]
    if cfg.get("pooling") == "mean":
        kwargs["global_pool"] = "avg"
    return kwargs


def prefix_state_dict(state: dict, width: float) -> dict:
    """``state`` (de un ViT de timm) con el FFN recortado a las primeras neuronas de ``width``:
    filas de ``fc1`` y columnas de ``fc2``; el resto, igual (y sin el contador del elástico)."""
    out = {}
    for key, value in state.items():
        if key == _STEP_BUFFER:
            continue
        if key.endswith(".mlp.fc1.weight") or key.endswith(".mlp.fc1.bias"):
            value = value[:hidden_for(width, value.shape[0])]
        elif key.endswith(".mlp.fc2.weight"):
            value = value[:, :hidden_for(width, value.shape[1])]
        out[key] = value
    return out


def _small_vit(base: str, width: float, ctor: dict) -> VisionTransformer:
    """ViT de timm (sin pesos) con el FFN a ``width``: ``mlp_ratio`` reducido, las mismas formas
    que el prefijo del grande."""
    with torch.device("meta"):      # solo las dimensiones del grande
        full = timm.create_model(base, pretrained=False, num_classes=0)
    dim = full.embed_dim
    hidden = full.blocks[0].mlp.fc1.out_features
    ratio = hidden_for(width, hidden) / dim
    small = timm.create_model(base, pretrained=False, mlp_ratio=ratio, **ctor)
    got = small.blocks[0].mlp.fc1.out_features
    if got != hidden_for(width, hidden):
        raise ValueError(f"mlp_ratio={ratio} da un FFN de {got} neuronas, no {hidden_for(width, hidden)}")
    return small


def extract_submodel(model: ElasticViT, width: float) -> VisionTransformer:
    """La red pequeña **real** de ``width``: un ViT de timm con el ``mlp_ratio`` reducido y los
    pesos prefijo copiados. En ``eval()`` su salida coincide con la de ``model`` tras
    ``set_width(width)``."""
    if not getattr(model, "elastic", False):
        raise ValueError("extract_submodel necesita un modelo elástico (matvit_*)")
    small = _small_vit(model._elastic_base, width, model._elastic_ctor)
    small.load_state_dict(prefix_state_dict(model.state_dict(), width), strict=True)
    return small


def build_elastic(base: str, cfg: dict, seed: int = DEFAULT_SEED) -> ElasticViT:
    """ViT de timm ``base`` (con sus pesos preentrenados si ``cfg['pretrained']``) hecho elástico."""
    ctor = _ctor_kwargs(cfg)
    vit = timm.create_model(base, pretrained=cfg.get("pretrained", True), **ctor)
    return make_elastic(vit, base, ctor, seed)


def build_submodel(base: str, width: float, cfg: dict) -> VisionTransformer:
    """Red pequeña independiente de ``width``: prefijo de los pesos preentrenados de ``base`` (o
    pesos aleatorios si no se piden preentrenados)."""
    ctor = _ctor_kwargs(cfg)
    if not cfg.get("pretrained", True):
        return _small_vit(base, width, ctor)
    full = timm.create_model(base, pretrained=True, **ctor)
    small = _small_vit(base, width, ctor)
    small.load_state_dict(prefix_state_dict(full.state_dict(), width), strict=True)
    return small


def submodel_name(elastic_name: str, width: float) -> str:
    """``matvit_small_patch16_224`` + 0.25 → ``matvit_small_patch16_224.ffn25``."""
    return f"{elastic_name}.{FFN_TAGS[match_width(width)]}"


def is_elastic_name(name: str) -> bool:
    """True para el modelo elástico (``matvit_*``), no para sus submodelos independientes."""
    return name in ELASTIC_NAMES


_NOTE = ("MatViT: FFN anidado (dff/8, dff/4, dff/2, dff) sobre el ViT de timm del mismo tamaño y "
         "con sus pesos preentrenados; docs/modelos/README.md")


def _register() -> None:
    for size, base in SIZES.items():
        name = f"matvit_{size}_patch16_224"
        common = dict(source="timm", pooling="cls", patch_size=16, default_img_size=224,
                      llrd=True, license="Apache-2.0")
        register_backbone(BackboneSpec(
            name=name, build=lambda cfg, _b=base: build_elastic(_b, cfg),
            description=f"{_NOTE}; un ancho de FFN sorteado por paso al entrenar, el completo al "
                        f"evaluar (ViT-{size.capitalize()}/16)", **common))
        for width in FFN_WIDTHS[:-1]:
            register_backbone(BackboneSpec(
                name=submodel_name(name, width),
                build=lambda cfg, _b=base, _w=width: build_submodel(_b, _w, cfg),
                description=f"{_NOTE}; red independiente con el FFN a {width:g} "
                            f"(ViT-{size.capitalize()}/16, prefijo de los pesos de {base})",
                **common))


_register()
