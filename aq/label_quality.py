"""Label provenance and representativeness of the 2024 frames, written to results/analysis/label_quality.json.

The 2024 labels came with the original frame set; the 2025-26 labels are read from the MOENV records by
aq.manifest_2025, so only the 2024 labels are checked here.

1. Provenance: each 2024 label is compared with the MOENV record of the camera's station at the frame's hour stamp
   (moenv/hourly_<site>.csv: PM2.5 and PM10 from AQX_P_13, AQI from AQX_P_488) and counted as matching (|diff| < 1e-6),
   differing, or unchecked (no MOENV value at that stamp).
2. Effect: the frames whose label is unchecked or differs are removed from the test rows, and the month-CV and transfer
   results are recomputed on the remaining rows: per-fold RMSE of the image+weather network and of the stronger
   non-image model, their fold-paired difference with the corrected resampled t-test and Holm over the three targets
   (as in aq.analysis), and the transfer R^2 per station. Training is unchanged (the networks were trained with these
   labels); only scoring is redone.
3. Representativeness: per station, the share of 2024 daytime hours (07:00-17:00) that have a frame, and the PM2.5
   mean, SD and share of hours at or above 30.5 ug/m3 (the lower limit of MOENV's USG band) on the frame hours, on all
   daytime hours and on all hours of the station's 2024 record.

Usage: python -m aq.label_quality
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import STATIONS, metrics as M, paths
from .analysis import (MONTH6_FOLDS, TRANSFER_FOLDS, corrected_ttest, fold_sizes, holm, load,
                       strongest_non_image)

TARGETS = {"pm25": "PM2.5", "pm10": "PM10", "aqi": "AQI"}
DAY_HOURS = range(7, 18)
USG_PM25 = 30.5


def _records(station: str) -> pd.DataFrame:
    h = pd.read_csv(paths.data(paths.MOENV, f"hourly_{int(station)}.csv"))
    h["timestamp"] = pd.to_datetime(h["timestamp"])
    return h.set_index("timestamp")


def provenance(m: pd.DataFrame) -> tuple:
    """Per target: counts of matching / differing / unchecked labels, the differing frames, and the set of frames to
    leave out of scoring (unchecked or differing)."""
    out, bad = {}, set()
    for t, col in TARGETS.items():
        status = pd.Series("", index=m.index, dtype=object)
        ref = pd.Series(np.nan, index=m.index)
        for s, g in m.groupby("station"):
            rec = _records(s)
            ref.loc[g.index] = rec[col].reindex(pd.to_datetime(g["timestamp"])).to_numpy()
        lab = m[t]
        has_lab = lab.notna()
        status[has_lab & ref.isna()] = "unchecked"
        status[has_lab & ref.notna() & ((lab - ref).abs() < 1e-6)] = "match"
        status[has_lab & ref.notna() & ((lab - ref).abs() >= 1e-6)] = "differs"
        diff = m.loc[status == "differs", ["name", t]].assign(moenv=ref[status == "differs"])
        unchecked = m.loc[status == "unchecked"]
        out[t] = {"labelled": int(has_lab.sum()), "match": int((status == "match").sum()),
                  "differs": int((status == "differs").sum()), "unchecked": int((status == "unchecked").sum()),
                  "differing_frames": diff.to_dict("records"),
                  "unchecked_by_date": unchecked["date"].value_counts().sort_index().to_dict()}
        bad |= set(m.loc[status.isin(["unchecked", "differs"]), "name"])
        out[t]["excluded_frames"] = sorted(m.loc[status.isin(["unchecked", "differs"]), "name"])
    return out, bad


def _paired(target, a, b, scheme, folds, drop) -> dict:
    rows = []
    for f in folds:
        pa, pb = load(target, a, scheme, f), load(target, b, scheme, f)
        if pa is None or pb is None:
            return {"status": "runs missing"}
        idx = pa.index[pa["pred"].notna()].intersection(pb.index[pb["pred"].notna()])
        full = M.regression(pa.loc[idx, "y"], pa.loc[idx, "pred"])["rmse"], M.regression(pb.loc[idx, "y"], pb.loc[idx, "pred"])["rmse"]
        keep = idx[~idx.isin(list(drop))]
        kept = M.regression(pa.loc[keep, "y"], pa.loc[keep, "pred"])["rmse"], M.regression(pb.loc[keep, "y"], pb.loc[keep, "pred"])["rmse"]
        n_tr, n_te = fold_sizes(target, scheme, f)
        rows.append({"fold": f, "n": int(len(idx)), "n_kept": int(len(keep)), "a_all": full[0], "b_all": full[1],
                     "a_kept": kept[0], "b_kept": kept[1], "ratio": n_te / n_tr})
    df = pd.DataFrame(rows)
    ratio = float(df["ratio"].mean())
    res = {"a": a, "b": b, "folds": rows}
    for k in ("all", "kept"):
        d = df[f"a_{k}"] - df[f"b_{k}"]
        res[k] = {"mean_a": float(df[f"a_{k}"].mean()), "mean_b": float(df[f"b_{k}"].mean()),
                  "folds_a_lower": int((d < 0).sum()), "ttest": corrected_ttest(d, ratio)}
    res["max_abs_rmse_change"] = float(max((df["a_kept"] - df["a_all"]).abs().max(),
                                           (df["b_kept"] - df["b_all"]).abs().max()))
    return res


def effect(drop: set) -> dict:
    out = {"month_cv_images_vs_non_image": {}, "transfer_r2": {}}
    res = {t: _paired(t, "s0+w", strongest_non_image(t), "month6", MONTH6_FOLDS, drop) for t in TARGETS}
    for k in ("all", "kept"):
        if all(k in r for r in res.values()):
            adj = holm({t: r[k]["ttest"]["p"] for t, r in res.items()})
            for t, r in res.items():
                r[k]["p_holm"] = adj[t]
    out["month_cv_images_vs_non_image"] = res
    for t in TARGETS:
        parts = [load(t, "s0+w", "transfer", f) for f in TRANSFER_FOLDS]
        if any(p is None for p in parts):
            out["transfer_r2"][t] = "runs missing"
            continue
        df = pd.concat(parts)
        df = df[df["pred"].notna()]
        kept = df[~df.index.isin(list(drop))]
        out["transfer_r2"][t] = {s: {"all": M.regression(g["y"], g["pred"])["r2"],
                                     "kept": M.regression(kept.loc[kept["station"] == s, "y"],
                                                          kept.loc[kept["station"] == s, "pred"])["r2"]}
                                 for s, g in df.groupby("station")}
    return out


def representativeness(m: pd.DataFrame) -> dict:
    out = {}
    for s in STATIONS:
        rec = _records(s)
        rec = rec[rec.index.year == 2024]
        day = rec[rec.index.hour.isin(DAY_HOURS)]
        g = m[m["station"] == s]
        fr = pd.to_datetime(g["timestamp"])

        def summ(x):
            x = pd.Series(x, dtype=float).dropna()
            return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                    "share_ge_usg": float((x >= USG_PM25).mean())}
        out[s] = {"daytime_hours": int(len(day)), "frames": int(len(g)),
                  "share_daytime_hours_with_frame": float(fr.isin(day.index).sum() / len(day)),
                  "pm25_frame_hours": summ(g["pm25"]), "pm25_daytime_hours": summ(day["PM2.5"]),
                  "pm25_all_hours": summ(rec["PM2.5"])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=paths.results("analysis"))
    a = ap.parse_args()
    m = pd.read_csv(paths.data(paths.MANIFEST["2024"]), dtype={"station": str})
    prov, drop = provenance(m)
    res = {"provenance_2024": prov, "n_frames_left_out_of_scoring": len(drop), "effect": effect(drop),
           "representativeness_2024": representativeness(m)}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "label_quality.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    print("written", os.path.join(a.out, "label_quality.json"))


if __name__ == "__main__":
    main()
