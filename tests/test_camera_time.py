"""Camera time read from the JPEG comment (aq.camera_time) on synthetic frames and a small data root."""
import datetime as dt
import struct

import numpy as np
import pandas as pd
from PIL import Image

from aq import camera_time


def _dhav(t: dt.datetime) -> bytes:
    d = ((t.year - 2000) << 26) | (t.month << 22) | (t.day << 17) | (t.hour << 12) | (t.minute << 6) | t.second
    return b"DHAV" + bytes([0xFB]) + bytes(11) + struct.pack("<I", d) + bytes(20)


def _save(path, comment=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {"comment": comment} if comment is not None else {}
    Image.fromarray(np.full((8, 8, 3), 120, np.uint8)).save(path, quality=90, **kw)


def test_dhav_header_gives_the_camera_time():
    t = dt.datetime(2024, 1, 4, 15, 51, 18)
    assert camera_time.dhav_time(_dhav(t)) == t


def test_other_tags_and_bad_dates_give_none():
    assert camera_time.dhav_time(b"\n\x00\x01\xc8\x062\x03\xac\xcc\x8eB\xecw") is None
    assert camera_time.dhav_time(b"") is None
    assert camera_time.dhav_time(b"DHAV" + bytes(12) + struct.pack("<I", 0) + bytes(4)) is None  # month 0


def test_table_reads_the_frames(tmp_path, monkeypatch):
    monkeypatch.setenv("AQ_DATA", str(tmp_path))
    (tmp_path / "manifests").mkdir()
    for period, name, stamp, comment in (
            ("2024", "052_20240104_1600.jpg", "2024-01-04 16:00:00", _dhav(dt.datetime(2024, 1, 4, 15, 51, 18))),
            ("2025_26", "041_20251005_0900.jpg", "2025-10-05 09:00:00", b"\n\x00\x01\xc8\x062\x03\xac\xcc\x8eB\xecw")):
        rel = f"frames/{period}/{name[:3]}/{name}"
        _save(tmp_path / rel, comment)
        pd.DataFrame([{"name": name, "station": name[:3], "timestamp": stamp, "rel_path": rel}]).to_csv(
            tmp_path / "manifests" / f"frames_{period}.csv", index=False)
    t = camera_time.table()
    assert list(t.camera_time) == ["2024-01-04 15:51:18", ""]
    assert list(t.offset_s) == ["-522", ""]
    assert list(t.station) == ["052", "041"]
