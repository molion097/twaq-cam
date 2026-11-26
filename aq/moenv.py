"""Download MOENV hourly monitoring records through the open-data API (data.moenv.gov.tw, key required).

Datasets (ids from the MOENV open-data catalogue, data.moenv.gov.tw):
  AQX_P_13   hourly values per site, item and day (monitorvalue00..23): PM2.5, PM10, O3, NO2, SO2, CO, AMB_TEMP, RH,
             WIND_SPEED, WIND_DIREC, ...; value HH belongs to the frame stamped HH:00 (checked 2026-11-22: PM2.5/PM10 of
             site 52 on 2024-01-01 07-17 equal the 2024 labels at the same stamps).
  AQX_P_488  hourly real-time AQI per site; its datacreationdate equals the frame stamp (checked 2026-11-22: the 2024
             AQI labels of site 52, 2024-01-01..02-08, match at offset 0 for 414/414 frames, 0.05-0.10 at +-1..3 h).
             Duplicates/empty rows exist; `pollutant` is the leading pollutant of that hour.
Raw JSON per request window is kept (resumable: an existing window file is not fetched again); `tidy` writes one
hourly CSV per site. The API key (free MOENV open-data
member key) is read from $MOENV_API_KEY or from the file named by $MOENV_API_KEY_FILE, and never printed or logged.
Licence: Open Government Data License v1 (data.gov.tw/license), attribution required.

Usage:
  python -m aq.moenv fetch --sites 37 41 49 52 75 69 83 38 54 51 19 --start 2024-01-01 --end 2026-11-21
  python -m aq.moenv fetch-aqi --sites 37 41 49 52 75 --start 2024-01-01 --end 2026-11-21
  python -m aq.moenv tidy --sites ...
"""
import argparse
import datetime as dt
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from . import paths

OUT = paths.data(paths.MOENV)
API = "https://data.moenv.gov.tw/api/v2/"



def _key() -> str:
    if os.environ.get("MOENV_API_KEY"):
        return os.environ["MOENV_API_KEY"].strip()
    f = os.environ.get("MOENV_API_KEY_FILE")
    if not f:
        raise SystemExit("set MOENV_API_KEY or MOENV_API_KEY_FILE (MOENV open-data member key)")
    return open(os.path.expanduser(f)).read().strip()


def _get(dataset: str, filters: str, pause: float = 1.0) -> list:
    q = {"api_key": _key(), "format": "JSON", "limit": "1000", "filters": filters}
    url = API + dataset + "?" + urllib.parse.urlencode(q)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research"}), timeout=60) as r:
                d = json.load(r)
            time.sleep(pause)
            return d.get("records", d) if isinstance(d, dict) else d
        except Exception as e:  # never include the URL (it carries the key) in the message
            if attempt == 3:
                raise RuntimeError(f"{dataset} {filters}: {type(e).__name__}") from None
            time.sleep(5 * (attempt + 1))


def _windows(start: dt.date, end: dt.date, days: int):
    d = start
    while d <= end:
        e = min(end, d + dt.timedelta(days=days - 1))
        yield d, e
        d = e + dt.timedelta(days=1)


def _fetch_window(dataset, filters_for, s, a, b, out, tag):
    """Fetch one date window; if it hits the 1000-row cap, split it in half and recurse (no row is ever lost)."""
    path = os.path.join(out, f"{a}_{b}.json")
    if os.path.exists(path):
        return
    recs = _get(dataset, filters_for(a, b))
    if len(recs) >= 1000:
        if a == b:
            raise RuntimeError(f"site {s} {a}: 1000 rows in a single day")
        mid = a + (b - a) // 2
        print(f"{tag} site {s} {a}..{b}: hit the 1000-row cap, splitting", flush=True)
        _fetch_window(dataset, filters_for, s, a, mid, out, tag)
        _fetch_window(dataset, filters_for, s, mid + dt.timedelta(days=1), b, out, tag)
        return
    json.dump(recs, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print(f"{tag} site {s} {a}..{b}: {len(recs)} rows", flush=True)


def fetch(sites, start, end, days=50):
    """AQX_P_13: usually 18 items x 50 days = 900 rows per request; windows that hit the cap are split."""
    for s in sites:
        out = os.path.join(OUT, "raw_aqx13", str(s))
        os.makedirs(out, exist_ok=True)
        for a, b in _windows(start, end, days):
            _fetch_window("aqx_p_13", lambda x, y: f"SiteId,EQ,{s}|MonitorDate,GR,{x}|MonitorDate,LE,{y} 23:59",
                          s, a, b, out, "aqx13")


def fetch_aqi(sites, start, end, days=40):
    """AQX_P_488: one row per site-hour, at most 960 rows per 40-day request."""
    for s in sites:
        out = os.path.join(OUT, "raw_aqx488", str(s))
        os.makedirs(out, exist_ok=True)
        def filt(x, y):
            lo = dt.datetime.combine(x, dt.time()) - dt.timedelta(hours=1)
            return f"SiteId,EQ,{s}|DataCreationDate,GR,{lo:%Y-%m-%d %H:%M}|DataCreationDate,LE,{y} 23:59"
        for a, b in _windows(start, end, days):
            _fetch_window("aqx_p_488", filt, s, a, b, out, "aqx488")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan  # MOENV marks invalid hours with symbols such as x, #, *, -


def tidy(sites):
    for s in sites:
        rows = []
        for f in sorted(os.listdir(os.path.join(OUT, "raw_aqx13", str(s)))):
            for r in json.load(open(os.path.join(OUT, "raw_aqx13", str(s), f))):
                day = r["monitordate"][:10]
                for h in range(24):
                    rows.append((f"{day} {h:02d}:00", r["itemengname"], _num(r.get(f"monitorvalue{h:02d}"))))
        df = pd.DataFrame(rows, columns=["timestamp", "item", "value"]).drop_duplicates(["timestamp", "item"])
        wide = df.pivot(index="timestamp", columns="item", values="value").sort_index()
        aqi_dir = os.path.join(OUT, "raw_aqx488", str(s))
        if os.path.isdir(aqi_dir):
            arows = []
            for f in sorted(os.listdir(aqi_dir)):
                for r in json.load(open(os.path.join(aqi_dir, f))):
                    t = pd.to_datetime(r.get("datacreationdate"), errors="coerce")
                    if pd.notna(t):  # same stamp as the frame (see docstring)
                        arows.append((t.strftime("%Y-%m-%d %H:%M"), _num(r.get("aqi")), r.get("pollutant") or ""))
            a = pd.DataFrame(arows, columns=["timestamp", "AQI", "AQI_pollutant"]).dropna(subset=["AQI"])
            a = a.drop_duplicates("timestamp", keep="last")
            wide = wide.join(a.set_index("timestamp"), how="left")
        path = os.path.join(OUT, f"hourly_{s}.csv")
        wide.to_csv(path)
        print(f"site {s}: {len(wide)} hours, columns {list(wide.columns)[:12]} -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "fetch-aqi", "tidy"])
    ap.add_argument("--sites", nargs="+", type=int, required=True)
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-11-21")
    a = ap.parse_args()
    s, e = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    {"fetch": lambda: fetch(a.sites, s, e), "fetch-aqi": lambda: fetch_aqi(a.sites, s, e),
     "tidy": lambda: tidy(a.sites)}[a.cmd]()


if __name__ == "__main__":
    main()
