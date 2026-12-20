"""Camera time stored in the frame files, written to manifests/camera_time.csv (one row per frame of both periods).

A frame is the image the MOENV camera service stamps with an hour. The 2024 frames show no clock (their text band was
removed), but most station cameras also store their clock time in the JPEG comment segment: a 'DHAV' header whose
bytes 16-19 hold the time as little-endian bit fields (seconds 6 bits, minutes 6, hours 5, day 5, month 4, year minus
2000 6). Other cameras store a fixed tag without a time; their rows have an empty camera_time.

Columns: name, period (2024, 2025_26), station, timestamp (the hour stamp), camera_time (YYYY-MM-DD HH:MM:SS as the
camera's clock gives it; empty when the file stores none) and offset_s (camera_time minus timestamp in seconds,
negative = before the stamp; empty with camera_time).

Usage: python -m aq.camera_time
"""
import datetime as dt
import struct

import pandas as pd
from PIL import Image

from . import paths

PERIODS = ("2024", "2025_26")


def dhav_time(comment: bytes):
    """Camera time of a Dahua 'DHAV' JPEG comment, or None (no such header, or not a valid date)."""
    if not comment or not comment.startswith(b"DHAV") or len(comment) < 20:
        return None
    d = struct.unpack("<I", comment[16:20])[0]
    try:
        return dt.datetime(((d >> 26) & 0x3F) + 2000, (d >> 22) & 0xF, (d >> 17) & 0x1F, (d >> 12) & 0x1F,
                           (d >> 6) & 0x3F, d & 0x3F)
    except ValueError:
        return None


def frame_time(path: str):
    try:
        with Image.open(path) as im:
            return dhav_time(im.info.get("comment", b""))
    except OSError:
        return None


def table() -> pd.DataFrame:
    rows = []
    for period in PERIODS:
        m = pd.read_csv(paths.data(paths.MANIFEST[period]), dtype=str, keep_default_na=False,
                        usecols=["name", "station", "timestamp", "rel_path"])
        for r in m.itertuples(index=False):
            t = frame_time(paths.data(r.rel_path))
            stamp = dt.datetime.strptime(r.timestamp, "%Y-%m-%d %H:%M:%S")
            rows.append({"name": r.name, "period": period, "station": r.station, "timestamp": r.timestamp,
                         "camera_time": t.strftime("%Y-%m-%d %H:%M:%S") if t else "",
                         "offset_s": str(int((t - stamp).total_seconds())) if t else ""})
    return pd.DataFrame(rows)


def main():
    t = table()
    out = paths.data("manifests", "camera_time.csv")
    t.to_csv(out, index=False)
    has = t[t.camera_time != ""].copy()
    has["off"] = has.offset_s.astype(int)
    within = has[has.off.abs() <= 3600]
    print(f"wrote {out}: {len(t)} frames, {len(has)} with a camera time "
          f"({len(has) - len(within)} more than an hour from the stamp: camera clock not set)")
    for (period, station), g in within.groupby(["period", "station"]):
        print(f"  {period} {station}: {len(g):5d} frames, {g.timestamp.min()[:10]} to {g.timestamp.max()[:10]}, "
              f"{g.off.min() / 60:6.2f} to {g.off.max() / 60:5.2f} min from the stamp, {int((g.off > 0).sum())} after it")


if __name__ == "__main__":
    main()
