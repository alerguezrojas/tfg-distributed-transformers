"""HistoEncoder (XCiT de timm + pesos DINO de próstata): registro, construcción sin pesos,
descarga simulada con la comprobación del SHA-256 y encaje con ``TimmClassifier`` / LLRD /
validador. Sin red ni GPU: la descarga se sustituye por un fichero local."""
import hashlib

import pytest
import torch

from src.models import backbones
from src.models.backbones import available_backbones, resolve_backbone
from src.models.vit import TimmClassifier, build_llrd_optimizer
from src.training.config_validator import ConfigError, validate_config

NAMES = ("histoencoder_prostate_s", "histoencoder_prostate_m")
SMALL = "histoencoder_prostate_s"


class TestRegistry:
    @pytest.mark.parametrize("name", NAMES)
    def test_registered_with_license_and_defaults(self, name):
        spec = resolve_backbone(name)
        assert name in available_backbones()
        assert spec.source == "timm" and spec.license == "Apache-2.0" and not spec.non_commercial
        assert spec.pooling == "cls" and spec.patch_size == 16 and spec.default_img_size == 224
        assert spec.llrd and spec.imagenet_normalized
        assert "48 M" in spec.description and "ImageNet" in spec.description

    def test_weights_table_is_pinned(self):
        for name, w in backbones._HISTOENCODER_WEIGHTS.items():
            assert w.url.startswith("https://dl.dropboxusercontent.com/")
            assert len(w.sha256) == 64 and int(w.sha256, 16) >= 0
            assert w.timm_name.startswith("xcit_")
        assert set(backbones._HISTOENCODER_WEIGHTS) == set(NAMES)


class TestBuild:
    def test_forward_backward_without_weights(self):
        m = TimmClassifier(SMALL, num_classes=6, pretrained=False, img_size=64)
        assert m.img_size == 64 and m.backbone.num_features == 384
        logits = m(torch.randn(2, 3, 64, 64))
        assert logits.shape == (2, 6)
        logits.sum().backward()
        assert all(p.grad is not None for p in m.parameters())     # nada sin gradiente (DDP)

    def test_default_size_and_medium_width(self):
        m = backbones.build_histoencoder("histoencoder_prostate_m", {"pretrained": False})
        assert m.num_features == 512 and m.default_cfg is not None
        assert len(m.blocks) == 24

    @pytest.mark.parametrize("pooling", ["cls", "mean"])
    def test_pooling_changes_the_vector(self, pooling):
        torch.manual_seed(0)
        cfg = {"pretrained": False, "img_size": 64, "pooling": pooling}
        enc = backbones.build_histoencoder(SMALL, cfg).eval()
        out = enc(torch.randn(2, 3, 64, 64))
        assert out.shape == (2, 384)
        assert enc.global_pool == ("avg" if pooling == "mean" else "token")

    def test_needs_three_channels(self):
        with pytest.raises(ValueError, match="3-channel"):
            TimmClassifier(SMALL, num_classes=2, pretrained=False, in_chans=1)

    def test_grad_checkpointing_and_freeze(self):
        m = TimmClassifier(SMALL, num_classes=2, pretrained=False, img_size=32,
                           freeze_backbone=True)
        m.set_grad_checkpointing(True)
        m.train()
        assert not m.backbone.training
        m(torch.randn(1, 3, 32, 32)).sum().backward()
        assert all(p.grad is None for p in m.backbone.parameters())


class TestLLRD:
    def test_groups_cover_every_parameter(self):
        m = TimmClassifier(SMALL, num_classes=3, pretrained=False, img_size=32)
        assert m.supports_llrd
        opt = build_llrd_optimizer(m, 1e-3, 0.05, 0.75)
        assert sum(len(g["params"]) for g in opt.param_groups) == len(list(m.parameters()))
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)             # cabeza
        assert min(g["lr"] for g in opt.param_groups) == pytest.approx(1e-3 * 0.75 ** 14)


# ── Descarga simulada ────────────────────────────────────────────────────────

@pytest.fixture
def fake_download(tmp_path, monkeypatch):
    """``torch.hub.load_state_dict_from_url`` que guarda un state dict diminuto en la caché
    de ``torch.hub`` (en ``tmp_path``) y anota la URL y los argumentos."""
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path / "hub"))
    calls = []
    src = backbones.build_histoencoder(SMALL, {"pretrained": False, "img_size": 32})
    state = {k: v.clone() for k, v in src.state_dict().items()}

    def fake(url, map_location=None, weights_only=False, file_name=None, **kw):
        calls.append({"url": url, "map_location": map_location, "weights_only": weights_only})
        path = tmp_path / "hub" / "checkpoints" / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)
        return torch.load(path, map_location="cpu", weights_only=True)

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", fake)
    path = tmp_path / "hub" / "checkpoints" / f"{SMALL}.pth"

    def pin_hash():     # fija el SHA-256 esperado al del fichero que escribirá la simulación
        fake("x", file_name=f"{SMALL}.pth")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        path.unlink()
        calls.clear()
        monkeypatch.setitem(backbones._HISTOENCODER_WEIGHTS, SMALL,
                            backbones._HistoEncoderWeights(
                                backbones._HISTOENCODER_WEIGHTS[SMALL].timm_name,
                                backbones._HISTOENCODER_WEIGHTS[SMALL].url, digest))
        return digest

    return calls, state, path, pin_hash


class TestPretrainedDownload:
    def test_url_hash_and_strict_load(self, fake_download):
        calls, state, _, pin_hash = fake_download
        pin_hash()
        m = TimmClassifier(SMALL, num_classes=2, pretrained=True, img_size=32)
        assert len(calls) == 1 and calls[0]["map_location"] == "cpu" and calls[0]["weights_only"]
        assert calls[0]["url"] == ("https://dl.dropboxusercontent.com/s/tbff9wslc8p7ie3/"
                                   "prostate_small.pth?dl=0")
        for k, v in m.backbone.state_dict().items():
            assert torch.equal(v, state[k])

    def test_wrong_hash_is_a_clear_error_and_drops_the_cached_file(self, fake_download):
        calls, _, path, _ = fake_download          # sin fijar el hash: el de verdad no coincide
        with pytest.raises(ValueError, match="SHA-256"):
            TimmClassifier(SMALL, num_classes=2, pretrained=True, img_size=32)
        assert len(calls) == 1 and not path.exists()

    def test_pretrained_false_downloads_nothing(self, fake_download):
        calls, *_ = fake_download
        TimmClassifier(SMALL, num_classes=2, pretrained=False, img_size=32)
        assert calls == []

    def test_state_dict_of_another_shape_fails_strict(self, fake_download):
        _, state, _, pin_hash = fake_download
        state.pop("cls_token")                      # pesos que no son los de este XCiT
        pin_hash()                                  # con hash correcto: falla la carga estricta
        with pytest.raises(RuntimeError, match="cls_token"):
            TimmClassifier(SMALL, num_classes=2, pretrained=True, img_size=32)


class TestValidator:
    def test_config_accepts_the_names(self):
        for name in NAMES:
            validate_config({"data": {"root": "/r", "metadata": "/m.parquet"},
                             "model": {"name": name, "pretrained": True, "pooling": "mean"},
                             "training": {"epochs": 1, "batch_size": 4, "lr": 0.001}})

    def test_model_parallel_is_rejected(self):
        cfg = {"data": {"root": "/r", "metadata": "/m.parquet"}, "model": {"name": SMALL},
               "training": {"epochs": 1, "batch_size": 4, "lr": 0.001}}
        with pytest.raises(ConfigError, match="model parallelism"):
            validate_config(cfg, model_parallel=True)
