"""Validación externa (SICAPv2, Arvaniti): Gleason → ISUP, máscaras, escala, lienzo, fichas y lector.
Datos sintéticos con el formato real, sin dataset ni GPU."""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data import external_prostate as ext
from src.data import panda
from src.data.registry import get_dataset_spec

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
import prepare_arvaniti  # noqa: E402


class TestGleasonToIsup:
    @pytest.mark.parametrize("p,s,isup", [
        (0, 0, 0), (3, 3, 1), (3, 4, 2), (4, 3, 3), (4, 4, 4), (3, 5, 4), (5, 3, 4),
        (4, 5, 5), (5, 4, 5), (5, 5, 5)])
    def test_standard_table(self, p, s, isup):
        assert ext.gleason_to_isup(p, s) == isup

    @pytest.mark.parametrize("p,s", [(0, 3), (6, 3), (3, 0)])
    def test_invalid_patterns(self, p, s):
        with pytest.raises(ValueError):
            ext.gleason_to_isup(p, s)

    def test_label_text(self):
        assert ext.gleason_label(3, 4) == "3+4" and ext.gleason_label(0, 0) == "negative"


def _mask(**areas):
    """100x100 mask: background 4, then ``b``enign / ``g3`` / ``g4`` / ``g5`` row bands."""
    m = np.full((100, 100), ext.MASK_BACKGROUND, np.uint8)
    row = 0
    for key, val in (("b", 0), ("g3", 1), ("g4", 2), ("g5", 3)):
        n = areas.get(key, 0)
        m[row:row + n] = val
        row += n
    return m


class TestMaskToGleason:
    def test_no_tissue_is_none(self):
        assert ext.mask_to_gleason(_mask()) is None

    def test_benign(self):
        assert ext.mask_to_gleason(_mask(b=50)) == (0, 0)

    def test_tiny_cancer_is_benign(self):
        assert ext.mask_to_gleason(_mask(b=98, g4=0)) == (0, 0)
        m = _mask(b=99)
        m[99, :20] = 2        # 0,2 % of the tissue < 1 %
        assert ext.mask_to_gleason(m) == (0, 0)

    def test_primary_and_secondary_by_area(self):
        assert ext.mask_to_gleason(_mask(b=10, g3=20, g4=60)) == (4, 3)
        assert ext.mask_to_gleason(_mask(g3=60, g4=30)) == (3, 4)

    def test_single_pattern_doubles(self):
        assert ext.mask_to_gleason(_mask(b=30, g3=40)) == (3, 3)

    def test_secondary_below_five_percent_is_ignored(self):
        assert ext.mask_to_gleason(_mask(g4=96, g5=4)) == (4, 4)     # 4 % of the cancer
        assert ext.mask_to_gleason(_mask(g4=90, g5=10)) == (4, 5)

    def test_tie_goes_to_higher_pattern(self):
        assert ext.mask_to_gleason(_mask(g3=40, g4=40)) == (4, 3)

    def test_three_patterns_keep_two_largest(self):
        assert ext.mask_to_gleason(_mask(g3=10, g4=50, g5=30)) == (4, 5)


class TestScale:
    def test_panda_scale_is_identity(self):
        assert ext.scale_factor(ext.PANDA_UM_PER_PX) == pytest.approx(1.0)

    def test_published_scales(self):
        assert ext.SICAP_UM_PER_PX == pytest.approx(0.92)
        assert ext.scale_factor(ext.SICAP_UM_PER_PX) == pytest.approx(0.4894, abs=1e-3)
        assert ext.scale_factor(ext.ARVANITI_UM_PER_PX) == pytest.approx(0.1223, abs=1e-3)

    def test_rescale_size(self):
        out = ext.rescale(np.zeros((3100, 3100, 3), np.uint8), ext.scale_factor(0.23))
        assert out.shape == (379, 379, 3)

    def test_invalid(self):
        with pytest.raises(ValueError):
            ext.scale_factor(0)


class TestSlideCanvas:
    def test_parse_patch_name(self):
        name = "16B0001851_Block_Region_1_0_1_xini_7827_yini_59786"
        assert ext.parse_patch_name(name) == ("16B0001851", 7827, 59786)
        with pytest.raises(ValueError):
            ext.parse_patch_name("not_a_patch")

    def test_patches_land_at_scaled_positions(self):
        black = np.zeros((512, 512, 3), np.uint8)
        gray = np.full((512, 512, 3), 100, np.uint8)
        # second patch 1024 px (40x) to the right = 256 px at 10x = ~125 px at PANDA scale
        canvas = ext.slide_canvas([(black, 1000, 2000), (gray, 2024, 2000)])
        side = round(512 * ext.scale_factor(ext.SICAP_UM_PER_PX))
        shift = round(256 * ext.scale_factor(ext.SICAP_UM_PER_PX))
        assert canvas.shape == (side, shift + side, 3)
        assert canvas[0, 0].max() == 0 and canvas[0, shift + 1, 0] == 100

    def test_gaps_stay_white(self):
        black = np.zeros((512, 512, 3), np.uint8)
        canvas = ext.slide_canvas([(black, 0, 0), (black, 8192, 0)])
        assert canvas[:, 260:400].min() == 255


def test_read_xlsx_rows(tmp_path):
    path = tmp_path / "t.xlsx"
    sheet = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
             '<row><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row>'
             '<row><c t="s"><v>2</v></c><c><v>5</v></c></row></sheetData></worksheet>')
    strings = ('<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
               '<si><t>id</t></si><si><t>n</t></si><si><t>a</t></si></sst>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        z.writestr("xl/sharedStrings.xml", strings)
    assert ext.read_xlsx_rows(path) == [["id", "n"], ["a", "5"]]


class TestRepeatFill:
    def _core(self):
        img = np.full((300, 300, 3), 255, np.uint8)
        yy, xx = np.mgrid[:300, :300]
        img[(yy - 150) ** 2 + (xx - 150) ** 2 < 140 ** 2] = (180, 80, 160)
        img[100:140, 60:100] = (60, 20, 90)        # asymmetric mark: D4 copies differ
        return img

    def test_d4_is_the_group(self):
        t = np.arange(2 * 2 * 3, dtype=np.uint8).reshape(2, 2, 3)
        views = {d4.tobytes() for d4 in (ext.d4(t, k) for k in range(8))}
        assert len(views) == 8 and (ext.d4(t, 0) == t).all()

    def test_fills_with_tissue_and_keeps_scale(self):
        out = ext.make_mosaic_repeat(self._core(), tile=64, n_tiles=16)
        assert out.shape == (256, 256, 3)
        assert (out == 255).all(axis=-1).mean() < 0.35         # blank would be > 60 %

    def test_deterministic_and_blank_unchanged_when_full(self):
        a = ext.make_mosaic_repeat(self._core(), tile=64, n_tiles=16)
        assert (a == ext.make_mosaic_repeat(self._core(), tile=64, n_tiles=16)).all()
        from src.data.wsi import make_mosaic
        full = np.full((128, 128, 3), 120, np.uint8)
        assert (ext.make_mosaic_repeat(full, 64, 4) == make_mosaic(full, 64, 4)).all()

    def test_no_tissue_stays_white(self):
        out = ext.make_mosaic_repeat(np.full((100, 100, 3), 255, np.uint8), 64, 4)
        assert (out == 255).all()


class TestArvanitiLabels:
    def _palette_png(self, path, mask):
        Image.fromarray(mask).save(path)

    def test_build_labels_with_two_pathologists(self, tmp_path):
        for d in ("ZT80_38_A", "ZT111_4_A", "Gleason_masks_train",
                  "Gleason_masks_test_pathologist1", "Gleason_masks_test_pathologist2"):
            (tmp_path / d).mkdir()
        for core in ("ZT80_38_A_1_1", "ZT111_4_A_1_1"):
            folder = core.rsplit("_", 2)[0]
            Image.new("RGB", (40, 40), (200, 100, 200)).save(tmp_path / folder / f"{core}.jpg")
        self._palette_png(tmp_path / "Gleason_masks_train/mask_ZT111_4_A_1_1.png", _mask(g3=100))
        self._palette_png(tmp_path / "Gleason_masks_test_pathologist1/mask1_ZT80_38_A_1_1.png",
                          _mask(g4=60, g3=40))
        self._palette_png(tmp_path / "Gleason_masks_test_pathologist2/mask2_ZT80_38_A_1_1.png",
                          _mask(g5=100))
        df = prepare_arvaniti.build_labels(tmp_path).set_index("image_id")
        assert df.loc["ZT111_4_A_1_1", ["isup_grade", "gleason_score", "cohort"]].tolist() == [
            1, "3+3", "train"]
        assert pd.isna(df.loc["ZT111_4_A_1_1", "isup_grade_p2"])
        test = df.loc["ZT80_38_A_1_1"]
        assert (test["isup_grade"], test["gleason_score"], test["isup_grade_p2"]) == (3, "4+3", 5)
        assert test["data_provider"] == "ZT80_38_A"


class TestExternalSpecs:
    @pytest.mark.parametrize("name", ["sicapv2", "arvaniti_tma"])
    def test_registered_like_panda(self, name):
        spec, base = get_dataset_spec(name), get_dataset_spec("panda")
        assert spec.classes == base.classes and spec.ordinal and spec.task == "multiclass"
        assert spec.in_channels == 3

    def _make(self, tmp_path):
        mosaics = tmp_path / "mosaics_36x256"
        mosaics.mkdir()
        for i in "abc":
            Image.new("RGB", (48, 48), (150, 80, 150)).save(mosaics / f"{i}.jpg")
        pd.DataFrame({"image_id": list("abc"), "data_provider": "x", "isup_grade": [0, 2, 5],
                      "isup_grade_p2": [None, 3, None]}).to_csv(tmp_path / "train.csv", index=False)
        pd.DataFrame({"image_id": list("abc"), "split": "test"}).to_csv(
            tmp_path / "splits.csv", index=False)
        pd.DataFrame({"image_id": list("abc"), "split": ["train", "test", "test"]}).to_csv(
            tmp_path / "splits_b.csv", index=False)

    def test_reads_test_split_with_default_mosaic_dir(self, tmp_path):
        self._make(tmp_path)
        spec = get_dataset_spec("sicapv2")
        ds = spec.build({"root": str(tmp_path), "image_size": 32}, "test", spec.transforms("test"))
        assert len(ds) == 3 and ds[0][0].shape == (3, 32, 32)
        assert ds.targets.argmax(1).tolist() == [0, 2, 5]
        assert spec.class_counts({"root": str(tmp_path)}, "test")[0].tolist() == [1, 0, 1, 0, 0, 1]

    def test_second_pathologist_and_relative_splits(self, tmp_path):
        self._make(tmp_path)
        cfg = {"root": str(tmp_path), "image_size": 32, "grade_column": "isup_grade_p2",
               "splits": "splits_b.csv"}
        spec = get_dataset_spec("arvaniti_tma")
        ds = spec.build(cfg, "test", None)
        assert ds.image_ids == ["b", "c"]
        assert ds.targets.argmax(1).tolist() == [3, 5]       # empty cell falls back to isup_grade
        assert spec.class_counts(cfg, "test")[0].tolist() == [0, 0, 0, 1, 0, 1]

    def test_unknown_grade_column(self, tmp_path):
        self._make(tmp_path)
        with pytest.raises(ValueError, match="grade_column"):
            get_dataset_spec("sicapv2").build(
                {"root": str(tmp_path), "grade_column": "nope"}, "test", None)

    def test_panda_default_unchanged(self):
        assert panda.GRADE_COLUMN == "isup_grade"
