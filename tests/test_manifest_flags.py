"""Quality flags of aq.manifest_2025.inspect_frame on synthetic 1280x720 (old720) frames."""
import numpy as np
from PIL import Image

from aq.manifest_2025 import inspect_frame


def _save(tmp_path, rgb, name="041_20260205_0700.jpg"):
    p = tmp_path / name
    Image.fromarray(rgb).save(p, quality=95)
    return str(p)


def test_white_frame_is_saturated(tmp_path):
    rgb = np.full((720, 1280, 3), 255, np.uint8)
    rgb[:25] = 0  # overlay band (outside the crop)
    rgb[400:410, 100:400] = 0  # a little structure so the blank test does not fire
    assert inspect_frame(_save(tmp_path, rgb))["flag"] == "saturated"


def test_uniform_frame_is_blank(tmp_path):
    assert inspect_frame(_save(tmp_path, np.full((720, 1280, 3), 90, np.uint8)))["flag"] == "blank"


def test_normal_frame_is_not_flagged(tmp_path):
    ramp = np.linspace(20, 220, 1280, dtype=np.float32)[None, :] * np.linspace(0.5, 1.0, 720)[:, None]
    rgb = np.repeat(ramp[..., None], 3, axis=2).astype(np.uint8)  # sky-to-ground style gradient
    out = inspect_frame(_save(tmp_path, rgb))
    assert out["flag"] == "" and out["layout"] == "old720" and out["crop_md5"]
