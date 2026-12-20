"""Hourly weather inputs from CODiS (Central Weather Administration, codis.cwa.gov.tw) for the frames.

Rule (checked on all 2024 frames): the weather of a frame stamped YYYY-MM-DD HH:00 is the CODiS
hourly observation at HH:00 of the CWA station co-named with the air quality station (037 C0K400 Douliu 1.0 km away,
041 C0K530 Taixi 0.2 km, 049 C0V680 Renwu 2.0 km, 052 C0V720 Linyuan 3.6 km, 075 467990 Matsu 3.4 km; haversine on the
CODiS station-list and MOENV station coordinates): air temperature (degC), relative humidity (%),
wind speed (m/s) and direction (deg). Files: single-element hourly monthly reports as downloaded from CODiS,
<data>/weather/codis/<station>/<Element>_<YYYY-MM>.csv (Element = AirTemperature, RelativeHumidity, WindSpeed), a
day x hour table where column h = hour h:00 ("--", "X", "V" etc. = missing). CWA's member terms do not allow us to
redistribute these files; users download them from CODiS themselves.

  python -m aq.weather check  --tag 2024      # compare a manifest's weather columns with the CODiS files
  python -m aq.weather attach --tag 2024 --out <csv>   # write a manifest with weather columns rebuilt from CODiS
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

from . import paths

CODIS_STATION = {"037": "C0K400", "041": "C0K530", "049": "C0V680", "052": "C0V720", "075": "467990"}
WEATHER_FROM_CODIS = ["humidity", "temperature", "wind_speed", "wind_direction"]


def read_codis(codis_dir: str, station: str) -> pd.DataFrame:
    """Hourly CODiS values of one CWA station from the monthly single-element CSVs, indexed by 'YYYY-MM-DD HH:00'."""
    cols = {"AirTemperature": "temperature", "RelativeHumidity": "humidity", "WindSpeed": "wind_speed"}
    frames = []
    for el, name in cols.items():
        rows = []
        for f in sorted(os.listdir(os.path.join(codis_dir, station))):
            mt = re.match(rf"^{el}_(\d{{4}})-(\d{{2}})\.csv$", f)
            if not mt:
                continue
            t = pd.read_csv(os.path.join(codis_dir, station, f), dtype=str, encoding="utf-8-sig")
            day_col = t.columns[0]
            for _, r in t.iterrows():
                if not str(r[day_col]).strip().isdigit():
                    continue
                day = int(r[day_col])
                for hh in range(1, 24):  # column h = hour h:00; 24 (= next day 00:00) is not needed (frames 07-17)
                    cell = str(r[str(hh)]).strip()
                    speed, _, direction = cell.partition("/")
                    rec = {"timestamp": f"{mt.group(1)}-{mt.group(2)}-{day:02d} {hh:02d}:00",
                           name: pd.to_numeric(speed.strip(), errors="coerce")}
                    if el == "WindSpeed":
                        rec["wind_direction"] = pd.to_numeric(direction.strip(), errors="coerce")
                    rows.append(rec)
        frames.append(pd.DataFrame(rows).set_index("timestamp"))
    return pd.concat(frames, axis=1)


def weather_for(m: pd.DataFrame, codis_dir: str) -> pd.DataFrame:
    """Weather columns for manifest rows (index aligned with m), from the CODiS files."""
    key = pd.to_datetime(m["timestamp"]).dt.strftime("%Y-%m-%d %H:00")
    out = pd.DataFrame(index=m.index, columns=WEATHER_FROM_CODIS, dtype=float)
    for s, st in CODIS_STATION.items():
        sel = (m["station"] == s).to_numpy()
        if not sel.any():
            continue
        c = read_codis(codis_dir, st)
        if c.index.duplicated().any():
            raise ValueError(f"CODiS {st}: duplicated hours")
        out.loc[sel, WEATHER_FROM_CODIS] = c.reindex(key[sel])[WEATHER_FROM_CODIS].to_numpy(float)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "attach"])
    ap.add_argument("--tag", default="2024", choices=sorted(paths.MANIFEST))
    ap.add_argument("--out")
    a = ap.parse_args()
    m = pd.read_csv(paths.data(paths.MANIFEST[a.tag]), dtype={"station": str})
    w = weather_for(m, paths.data(paths.CODIS))
    if a.cmd == "attach":
        if not a.out:
            raise SystemExit("--out is required (a new file, or the manifest path to replace the manifest)")
        m[WEATHER_FROM_CODIS] = w[WEATHER_FROM_CODIS].to_numpy()
        m.to_csv(a.out, index=False)
        print(f"wrote {a.out}")
        return
    for c in WEATHER_FROM_CODIS:
        if c not in m.columns:
            print(f"{c}: not in the manifest"); continue
        mv, cv = m[c].to_numpy(float), w[c].to_numpy(float)
        both = ~np.isnan(mv) & ~np.isnan(cv)
        eq = np.isclose(mv[both], cv[both], atol=1e-6)
        print(f"{c:15s} equal {int(eq.sum())}/{int(both.sum())}; manifest-only {int((~np.isnan(mv) & np.isnan(cv)).sum())}; "
              f"codis-only {int((np.isnan(mv) & ~np.isnan(cv)).sum())}")
        if (~eq).any():
            bad = m.loc[np.flatnonzero(both)[~eq], ["name"]].assign(manifest=mv[both][~eq], codis=cv[both][~eq])
            print(bad.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
