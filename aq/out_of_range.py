"""Estimates above the highest 2024 label of their target, per scheme of the image+weather network, written to
results/analysis/out_of_range.json (frame, fold, station, label and estimate of each such estimate).

The highest 2024 labels are 146 (PM2.5) and 251 ug/m3 (PM10) and 182 (AQI); they are read from the 2024 manifest.

Usage: python -m aq.out_of_range
"""
import argparse
import json
import os

import pandas as pd

from . import paths
from .adapt import BUDGETS
from .analysis import MONTH6_FOLDS, TARGETS, TRANSFER_FOLDS, load

MODEL = "s0+w"
SCHEMES = {"month6": MONTH6_FOLDS, "month6sub": MONTH6_FOLDS, "month6day": MONTH6_FOLDS,
           "transfer": TRANSFER_FOLDS, "transferseen": TRANSFER_FOLDS,
           **{f"adapt{k}d": TRANSFER_FOLDS for k in BUDGETS}}


def highest_labels() -> dict:
    m = pd.read_csv(paths.data("manifests", "frames_2024.csv"), usecols=list(TARGETS))
    return {t: float(m[t].max()) for t in TARGETS}


def above(target: str, scheme: str, folds: list, bound: float) -> dict:
    """Test estimates above `bound` over the folds of one scheme; unfinished folds are listed, not counted."""
    n_test, frames, missing = 0, [], []
    for f in folds:
        p = load(target, MODEL, scheme, f)
        if p is None:
            missing.append(f)
            continue
        n_test += len(p)
        for name, r in p[p["pred"] > bound].iterrows():
            frames.append({"fold": f, "frame": name, "station": r["station"], "label": float(r["y"]),
                           "estimate": float(r["pred"])})
    by_station = {}
    for e in frames:
        by_station[e["station"]] = by_station.get(e["station"], 0) + 1
    return {"n_test": n_test, "n_above": len(frames), "by_station": dict(sorted(by_station.items())),
            "max_estimate": max((e["estimate"] for e in frames), default=None), "missing_folds": missing,
            "frames": frames}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].replace("\n", " "))
    ap.add_argument("--out", default=paths.results("analysis"))
    a = ap.parse_args()
    bounds = highest_labels()
    res = {"model": MODEL, "highest_2024_label": bounds,
           "by_target": {t: {s: above(t, s, folds, bounds[t]) for s, folds in SCHEMES.items()} for t in TARGETS}}
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "out_of_range.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    for t in TARGETS:
        for s, r in res["by_target"][t].items():
            if r["n_above"] or r["missing_folds"]:
                print(f"{t:5s} {s:12s} {r['n_above']:3d} of {r['n_test']:6d} {r['by_station']} "
                      f"max {r['max_estimate']} missing {r['missing_folds']}")
    print("written", out)


if __name__ == "__main__":
    main()
