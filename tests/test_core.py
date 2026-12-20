"""Unit tests for labels, model shapes and preprocessing fidelity. Run from the repository root: python -m pytest -q tests"""
import numpy as np
import pytest
import torch
from PIL import Image

from aq.data import pil_nearest_index, rrc_params
from aq.labels import N_CLASSES, to_class
from aq.model import AQNet


def test_boundaries_lower_class():
    assert to_class("pm25", [12.4, 12.5, 30.4, 30.5, 50.4, 50.5, 125.5]).tolist() == [0, 1, 1, 2, 2, 3, 3]
    assert to_class("pm10", [30, 31, 75, 76, 190, 191, 400]).tolist() == [0, 1, 1, 2, 2, 2, 2]
    assert to_class("aqi", [50, 51, 100, 101, 150, 151, 250]).tolist() == [0, 1, 1, 2, 2, 3, 3]
    assert to_class("pm25", [np.nan]).tolist() == [-1]


@pytest.mark.parametrize("backbone,weather,dct", [("s0", True, False), ("s0", False, False), ("s0", True, True),
                                                  (None, True, False)])
def test_model_shapes(backbone, weather, dct):
    m = AQNet(backbone, weather, dct, N_CLASSES["pm25"], pretrained=False).eval()
    img = torch.randn(4, 3, 224, 224) if backbone else None
    w = torch.randn(4, 3) if weather else None
    d = torch.randn(4, 1024) if dct else None
    r, c, g = m(img, w, d)
    assert r.shape == (4,) and c.shape == (4, 4) and g.shape == (4,)
    assert ((g >= 0) & (g <= 1)).all()


@pytest.mark.parametrize("h,w", [(695, 1280), (256, 256), (210, 190), (231, 205), (256, 214)])
def test_gather_matches_pil_nearest(h, w):
    a = np.random.default_rng(h * w).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    pil = np.asarray(Image.fromarray(a).resize((224, 224), Image.NEAREST))
    mine = a[pil_nearest_index(h, 224)][:, pil_nearest_index(w, 224)]
    assert (pil == mine).all()


def test_train_crop_equals_pil_pipeline():
    """A GPU training crop equals PIL crop + NEAREST resize of the same cached 256 frame (flip aside)."""
    a = np.random.default_rng(1).integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    g = torch.Generator().manual_seed(3)
    i, j, h, w = rrc_params(256, 256, g)
    pil = np.asarray(Image.fromarray(a).crop((j, i, j + w, i + h)).resize((224, 224), Image.NEAREST))
    mine = a[pil_nearest_index(h, 224) + i][:, pil_nearest_index(w, 224) + j]
    assert (pil == mine).all()


def test_rrc_params_valid():
    g = torch.Generator().manual_seed(0)
    for _ in range(500):
        i, j, h, w = rrc_params(256, 256, g)
        assert 0 <= i and 0 <= j and i + h <= 256 and j + w <= 256
        assert 0.8 * 256 * 256 * 0.95 <= h * w <= 256 * 256


def test_outputs_fp32_under_autocast():
    m = AQNet("s0", True, False, 4, pretrained=False).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        r, c, g = m(torch.randn(2, 3, 224, 224), torch.randn(2, 3))
    assert r.dtype == torch.float32 and c.dtype == torch.float32 and g.dtype == torch.float32


def test_macro_over_present_classes():
    from aq.metrics import classification
    res = classification([0, 0, 1, 1], [0, 0, 1, 1], 4)  # classes 2 and 3 absent from this fold
    assert res["macro_recall"] == 1.0 and res["classes_present"] == [0, 1]
    assert len(res["per_class"]["recall"]) == 4


def test_run_id_and_identity(tmp_path):
    import json
    from aq.train import check_identity, parse, run_id
    a = parse(["--target", "pm25", "--backbone", "s0", "--weather", "--scheme", "month6", "--fold", "fold1"])
    assert run_id(a) == "pm25__s0+w__month6__fold1"
    b = parse(["--target", "pm25", "--backbone", "s0", "--weather", "--scheme", "month6", "--fold", "fold1",
               "--max-epochs", "2"])
    assert run_id(b) == "pm25__s0+w__month6__fold1__max_epochs2"
    json.dump(vars(a), open(tmp_path / "config.json", "w"))
    check_identity(str(tmp_path), a)
    with pytest.raises(SystemExit):
        check_identity(str(tmp_path), b)


def test_pil_default_resize_is_bicubic():
    """PIL's resize((224,224)) without a filter is BICUBIC; aq.cache passes BICUBIC explicitly."""
    a = Image.fromarray(np.random.default_rng(0).integers(0, 256, (100, 130), dtype=np.uint8))
    assert (np.asarray(a.resize((224, 224))) == np.asarray(a.resize((224, 224), Image.BICUBIC))).all()
