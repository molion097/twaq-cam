"""Neighbouring hours in the random frame split (Sect. 5.1 of the paper).

For each label set t in {pm25, pm10, aqi} and its random 70/15/15 frame split (splits/random_<t>.csv, column `orig`),
on the frames that have the label t:
  coverage  share of the test frames with a training frame of the same station within one hour. Frames are on the
            hour and (station, timestamp) is unique, so "within one hour" means a training frame at t - 1 h or t + 1 h.
  nearest   the label of the same station's training frame nearest in time (any gap; if the nearest earlier and later
            frames are equally far, their labels are averaged), used as the prediction for every test frame: no image,
            no weather, no training. Scored by RMSE, MAE and R2 over all test frames.
  network   (PM2.5, once its runs exist) the image+weather network trained on the random split, scored on its test
            frames, and the same network's pooled out-of-fold month-CV predictions on the same frames.
CPU only (parsing and statistics; no image is read).

usage: python -m aq.random_split [--out results/analysis/random_split_copy.json]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import analysis as A
from . import metrics as M
from . import paths

TARGETS = ("pm25", "pm10", "aqi")
OUT = ("analysis", "random_split_copy.json")  # under RESULTS
H = np.timedelta64(1, "h")


def load_manifest(path: str) -> pd.DataFrame:
    m = pd.read_csv(path, dtype={"station": str}, parse_dates=["timestamp"])
    assert (m["timestamp"].dt.minute == 0).all() and (m["timestamp"].dt.second == 0).all(), "frames not on the hour"
    assert not m.duplicated(["station", "timestamp"]).any(), "two frames share station and timestamp"
    return m


def nearest_copy(test: pd.DataFrame, train: pd.DataFrame, target: str) -> pd.DataFrame:
    """One row per test frame: label, nearest same-station training label, gap to it in hours, and whether a training
    frame of the station exists at t - 1 h or t + 1 h."""
    out = []
    for s, g in test.groupby("station"):
        p = train[train["station"] == s].sort_values("timestamp")
        pt = p["timestamp"].to_numpy("datetime64[ns]")
        pv = p[target].to_numpy(float)
        tt = g["timestamp"].to_numpy("datetime64[ns]")
        assert len(pt) and not np.isin(tt, pt).any()
        j = np.searchsorted(pt, tt, side="left")
        has_prev, has_next = j > 0, j < len(pt)
        ip, inx = np.clip(j - 1, 0, len(pt) - 1), np.clip(j, 0, len(pt) - 1)
        big = np.timedelta64(10 ** 6, "h")
        dprev = np.where(has_prev, tt - pt[ip], big)
        dnext = np.where(has_next, pt[inx] - tt, big)
        prev_v = np.where(has_prev, pv[ip], np.nan)
        next_v = np.where(has_next, pv[inx], np.nan)
        near = np.where(dprev < dnext, prev_v, np.where(dnext < dprev, next_v, (prev_v + next_v) / 2))
        out.append(pd.DataFrame({"name": g["name"].to_numpy(), "station": s, "y": g[target].to_numpy(float),
                                 "pred": near, "gap_h": np.minimum(dprev, dnext) / H,
                                 "within_1h": (dprev == H) | (dnext == H)}))
    return pd.concat(out, ignore_index=True)


def analyse(m: pd.DataFrame, split: pd.DataFrame, target: str) -> dict:
    d = m.merge(split[["name", "orig"]], on="name", how="left", validate="one_to_one")
    d["role"] = d["orig"].fillna("")
    d = d[d[target].notna()]
    assert set(d["role"]) <= {"train", "val", "test"}, set(d["role"])
    p = nearest_copy(d[d["role"] == "test"], d[d["role"] == "train"], target)
    assert not p["pred"].isna().any()
    return {"roles": {r: int((d["role"] == r).sum()) for r in ("train", "val", "test")},
            "coverage_within_1h": {"n": int(p["within_1h"].sum()), "n_test": int(len(p)),
                                   "pct": float(100 * p["within_1h"].mean())},
            "coverage_by_station_pct": {s: float(100 * g["within_1h"].mean()) for s, g in p.groupby("station")},
            "nearest": M.regression(p["y"], p["pred"])}


def network_vs_month_cv(target: str = "pm25", model: str = "s0+w") -> dict:
    """The network trained on the random split (run <target>__<model>__random_<target>__orig) and the same network's
    pooled out-of-fold month-CV predictions, both scored on the random split's test frames that each predicts.
    {'status': 'missing'} while any of the runs is unfinished."""
    rs = A.load(target, model, f"random_{target}", "orig")
    cv = [A.load(target, model, "month6", f) for f in A.MONTH6_FOLDS]
    if rs is None or any(c is None for c in cv):
        return {"status": "missing"}
    cv = pd.concat(cv)
    assert cv.index.is_unique, "a frame is tested in two month-CV folds"
    rs = rs[rs["y"].notna() & rs["pred"].notna()]
    cv = cv[cv["y"].notna() & cv["pred"].notna()]
    idx = rs.index.intersection(cv.index)
    assert np.allclose(rs.loc[idx, "y"], cv.loc[idx, "y"]), "labels differ between the two runs"
    return {"status": "complete", "target": target, "model": model, "n_random_test": int(len(rs)), "n": int(len(idx)),
            "random_split": M.regression(rs.loc[idx, "y"], rs.loc[idx, "pred"]),
            "month_cv_same_frames": M.regression(cv.loc[idx, "y"], cv.loc[idx, "pred"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=paths.data(paths.MANIFEST["2024"]))
    ap.add_argument("--splits", default=paths.data(paths.SPLITS))
    ap.add_argument("--out", default=paths.results(*OUT))
    a = ap.parse_args()
    m = load_manifest(a.manifest)
    res = {t: analyse(m, pd.read_csv(os.path.join(a.splits, f"random_{t}.csv"), keep_default_na=False), t)
           for t in TARGETS}
    net = network_vs_month_cv()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"script": "aq.random_split", "results": res, "network": net}, f, indent=2)
        f.write("\n")
    for t, r in res.items():
        c, n = r["coverage_within_1h"], r["nearest"]
        print(f"{t:5s} within 1 h {c['pct']:.2f}% ({c['n']}/{c['n_test']}); nearest-frame copy RMSE {n['rmse']:.3f}"
              f" R2 {n['r2']:.3f} (n {n['n']})")
    if net["status"] == "complete":
        print(f"pm25  network on the random split RMSE {net['random_split']['rmse']:.3f}, its month-CV predictions on"
              f" the same {net['n']} frames {net['month_cv_same_frames']['rmse']:.3f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
