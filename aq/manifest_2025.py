"""Build the out-of-year test manifest from the 2025-10 .. 2026-11 frames (MOENV AirSitePic, scripts/crawl_moenv_images.py).

All paths are under the data root (aq.paths): frames/2025_26/<station>/, moenv/, weather/codis/; the manifest goes to
manifests/frames_2025_26.csv with rel_path relative to the data root.

Labels and weather follow the rule checked on the 2024 frames:
  pm25, pm10  MOENV AQX_P_13 hourly value at the frame's hour stamp (moenv/hourly_<site>.csv)
  aqi         MOENV AQX_P_488 hourly AQI at that stamp. MOENV changed the AQI breakpoints on 2025-01-01, so these
              values are on the new scale and not comparable with the 2024 AQI labels (kept, not used as a target
              until recomputed on the 2024 scale)
  weather     CODiS hourly observation of the co-named CWA station at that stamp (weather/codis; CSV column h =
              hour h:00): humidity (%), temperature (degC), wind speed (m/s), wind direction (deg)

Camera layout and overlay crop per frame (crop box applied by aq/cache.py before the resize). Every box removes the
text overlay and has the 2024 frame aspect 1280/695 (the 2024 frames are 1280x720 with the top 25 rows removed):
  old720  1280x720, black text band on top (041 until Feb 2026, the 2024 camera): rows 25..720, exactly as 2024
  ptz     1920x1080 with "IP PTZ Camera" bottom left and the time top right (049 until 2025-11-26): rows 105..980
  tl      every other 1920x1080 frame (station name and time top left): rows 80..1080
The layout is read from each frame (size; for station 049 the bright label pixels bottom left), not from dates.
The label test is used for 049 only: on other stations a bright foreground (037's light roof) passes it too.

Quality flags (frames are flagged, not dropped; the evaluation decides): undecodable, other_size (a size not listed
above), blank (near-uniform crop), saturated (at least 90% of the crop's pixels white, all channels >= 250: a camera
fault, e.g. 041 on 2026-02-05..11; on 2025-26 the share is >= 0.99 on 70 frames and < 0.1 on all others), frozen
(cropped pixels identical to an earlier frame of the same station: the overlay clock keeps changing the file bytes
of a frozen camera, so file hashes cannot detect it). The first matching flag in this order is kept.

Usage: python -m aq.manifest_2025 [--data <data root>] [--workers 4]
"""
import argparse
import hashlib
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

from . import STATIONS, paths
from .weather import CODIS_STATION, read_codis

ASPECT_2024 = 1280 / 695
NAME_RE = re.compile(r"^(?P<station>\d{3})_(?P<date>\d{8})_(?P<hh>\d{2})00\.jpg$")
# label box of the ptz layout (x0, y0, x1, y1) and the share of bright pixels that marks it (0.228 on every 049 frame
# up to 2025-11-26 17:00, 0.0 from 2025-11-27 07:00; checked on the first, middle and last frame of each day)
PTZ_LABEL_BOX, PTZ_LABEL_MIN, PTZ_STATION = (50, 990, 460, 1040), 0.1, "049"
SATURATED_MIN = 0.9  # share of crop pixels with all channels >= 250 that flags a white (saturated) frame
TAG = "2025_26"


def crop_box(width: int, height: int, y0: int, y1: int) -> tuple:
    """Rows y0..y1, full-height-limited, columns centred so that the box has the 2024 aspect."""
    w = int(round((y1 - y0) * ASPECT_2024))
    if w > width:
        raise ValueError(f"crop rows {y0}..{y1} need width {w} > {width}")
    x0 = (width - w) // 2
    return x0, y0, x0 + w, y1


LAYOUTS = {
    "old720": ((1280, 720), (0, 25, 1280, 720)),
    "ptz": ((1920, 1080), crop_box(1920, 1080, 105, 980)),
    "tl": ((1920, 1080), crop_box(1920, 1080, 80, 1080)),
}


def inspect_frame(path: str) -> dict:
    """Size, layout, md5 and quality of one frame."""
    out = {"width": 0, "height": 0, "layout": "", "md5": "", "flag": ""}
    try:
        data = open(path, "rb").read()
        out["md5"] = hashlib.md5(data).hexdigest()
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"))
    except Exception:  # noqa: BLE001 - any decode error flags the frame
        out["flag"] = "undecodable"
        return out
    h, w = rgb.shape[:2]
    out["width"], out["height"] = w, h
    if (w, h) == (1280, 720):
        out["layout"] = "old720"
    elif (w, h) == (1920, 1080) and os.path.basename(path).startswith(PTZ_STATION + "_"):
        x0, y0, x1, y1 = PTZ_LABEL_BOX
        bright = float((rgb[y0:y1, x0:x1].min(2) > 200).mean())
        out["ptz_label"] = round(bright, 4)
        out["layout"] = "ptz" if bright > PTZ_LABEL_MIN else "tl"
    elif (w, h) == (1920, 1080):
        out["layout"] = "tl"
    else:
        out["flag"] = "other_size"
        return out
    x0, y0, x1, y1 = LAYOUTS[out["layout"]][1]
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    # the overlay clock changes the file bytes of a frozen camera, so "frozen" compares the cropped pixels
    out["crop_md5"] = hashlib.md5(crop.tobytes()).hexdigest()
    small = np.asarray(Image.fromarray(crop).convert("L").resize((64, 36)), dtype=np.float32)
    if small.std() < 2.0:
        out["flag"] = "blank"
    elif float((crop.min(2) >= 250).mean()) >= SATURATED_MIN:
        out["flag"] = "saturated"
    return out


def build(data_root: str, workers: int = 4) -> pd.DataFrame:
    frames_rel = f"{paths.FRAMES}/{TAG}"
    moenv_dir, codis_dir = os.path.join(data_root, paths.MOENV), os.path.join(data_root, paths.CODIS)
    rows = []
    for s in STATIONS:
        for f in sorted(os.listdir(os.path.join(data_root, frames_rel, s))):
            mt = NAME_RE.match(f)
            if mt and mt.group("station") == s:
                d = mt.group("date")
                rows.append({"name": f, "station": s, "rel_path": f"{frames_rel}/{s}/{f}",
                             "timestamp": f"{d[:4]}-{d[4:6]}-{d[6:]} {mt.group('hh')}:00"})
    m = pd.DataFrame(rows)
    with Pool(workers) as pool:
        info = pool.map(inspect_frame, [os.path.join(data_root, p) for p in m["rel_path"]], chunksize=64)
    m = pd.concat([m, pd.DataFrame(info)], axis=1)
    ts = pd.to_datetime(m["timestamp"])
    m["date"], m["year"], m["month"], m["hour"] = ts.dt.strftime("%Y-%m-%d"), ts.dt.year, ts.dt.month, ts.dt.hour

    # frozen camera: the cropped image (overlay removed) equals an earlier frame of the station pixel for pixel
    m = m.sort_values(["station", "timestamp"]).reset_index(drop=True)
    cm = m["crop_md5"].fillna("")
    same = (cm != "") & m.assign(cm=cm).duplicated(["station", "cm"], keep="first")
    m.loc[same & (m["flag"] == ""), "flag"] = "frozen"

    boxes = m["layout"].map(lambda k: LAYOUTS[k][1] if k in LAYOUTS else (0, 0, 0, 0))
    for i, c in enumerate(["crop_x0", "crop_y0", "crop_x1", "crop_y1"]):
        m[c] = boxes.map(lambda b: b[i]).astype(int)
    m["camera"] = np.where(m["layout"] != "", m["station"] + "_" + m["layout"], "")

    lab, wea = [], []
    for s in STATIONS:
        h = pd.read_csv(os.path.join(moenv_dir, f"hourly_{int(s)}.csv")).set_index("timestamp")
        if h.index.duplicated().any():
            raise ValueError(f"MOENV hourly_{int(s)}: duplicated timestamps")
        part = h.reindex(m.loc[m["station"] == s, "timestamp"])[["PM2.5", "PM10", "AQI", "AQI_pollutant"]]
        part.index = m.index[m["station"] == s]
        lab.append(part)
        c = read_codis(codis_dir, CODIS_STATION[s])
        if c.index.duplicated().any():
            raise ValueError(f"CODiS {CODIS_STATION[s]}: duplicated hours")
        part = c.reindex(m.loc[m["station"] == s, "timestamp"])
        part.index = m.index[m["station"] == s]
        wea.append(part)
    lab = pd.concat(lab).rename(columns={"PM2.5": "pm25", "PM10": "pm10", "AQI": "aqi_2025scale",
                                         "AQI_pollutant": "aqi_pollutant"})
    m = m.join(lab).join(pd.concat(wea))
    m["timestamp"] = m["timestamp"] + ":00"  # same format as the 2024 manifest (YYYY-MM-DD HH:MM:SS); joins used HH:00
    cols = ["name", "station", "timestamp", "date", "year", "month", "hour", "pm25", "pm10", "aqi_2025scale",
            "aqi_pollutant", "humidity", "temperature", "wind_speed", "wind_direction", "rel_path", "width", "height",
            "layout", "camera", "crop_x0", "crop_y0", "crop_x1", "crop_y1", "ptz_label", "md5", "crop_md5", "flag"]
    return m[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=paths.data(), help="data root (default: aq.paths)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    m = build(a.data, a.workers)
    out = os.path.join(a.data, paths.MANIFEST[TAG])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    m.to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    print(f"{len(m)} frames -> {out}")
    print("flags:", m["flag"].replace("", "ok").value_counts().to_dict())
    print(m.groupby(["station", "camera"]).agg(first=("timestamp", "min"), last=("timestamp", "max"),
                                                n=("name", "size")).to_string())
    for c in ["pm25", "pm10", "aqi_2025scale", "humidity", "temperature", "wind_speed"]:
        print(f"missing {c}: {int(m[c].isna().sum())}")


if __name__ == "__main__":
    main()
