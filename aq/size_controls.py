"""Training-size controls for the transfer split, written to results/analysis/size_controls.json.

Three controls of the S0 image+weather network (splits in aq.splits; each rule was fixed before its runs):
  transferseen vs transfer  same test and validation rows, months and training size; only whether the test station
                            was seen in training differs. Ten folds, paired.
  month6sub vs month6       month CV with training drawn down to the median transfer training size. Six folds, paired.
  month6day vs month6       the same size, drawn as whole station-days (about as many days as transfer). Six folds.
For each control and target: fold-paired RMSE difference d = RMSE(control) - RMSE(reference) on matched rows, its mean
and 95% interval, folds with lower RMSE, and the corrected resampled t-test with the smaller training size of the two
schemes; Holm over the three targets within each control. Per station (folds pooled): RMSE and R2 of the network on
transfer, transferseen, month6, month6sub and month6day, with the "does not transfer" flag R2 < 0.1, and the share of
the station's RMSE gap to month CV that site-specific training closes, 100 * (transfer - transferseen) /
(transfer - month6), with its range over stations and targets.

Usage: python -m aq.size_controls
"""
import argparse
import json
import os

from . import STATIONS, paths
from .analysis import MONTH6_FOLDS, TRANSFER_FOLDS, compare, holm, per_station_rmse

TARGETS = ("pm25", "pm10", "aqi")
MODEL = "s0+w"
CONTROLS = {"transferseen_vs_transfer": ("transferseen", "transfer", TRANSFER_FOLDS),
            "month6sub_vs_month6": ("month6sub", "month6", MONTH6_FOLDS),
            "month6day_vs_month6": ("month6day", "month6", MONTH6_FOLDS)}


def control(name: str) -> dict:
    sa, sb, folds = CONTROLS[name]
    res = {t: compare(t, MODEL, MODEL, scheme=sa, scheme_b=sb, folds=folds) for t in TARGETS}
    complete = all("ttest" in r for r in res.values())
    adj = holm({t: r["ttest"]["p"] for t, r in res.items()}) if complete else {}
    out = {}
    for t, r in res.items():
        row = {"missing": r["missing"], "folds": r["folds"]}
        if "ttest" in r:
            row.update({"mean_control": r["mean_a"], "sd_control": r["sd_a"], "mean_reference": r["mean_b"],
                        "sd_reference": r["sd_b"], "d_mean": r["ttest"]["mean"], "d_ci95": r["ttest"]["ci95"],
                        "folds_lower": int(sum(f["d"] < 0 for f in r["folds"])), "k": r["ttest"]["k"],
                        "ratio_test_train": r["ratio_test_train"], "p": r["ttest"]["p"],
                        "p_holm": adj.get(t, float("nan"))})
        out[t] = row
    return {"control": sa, "reference": sb, "complete": complete, "by_target": out}


def stations() -> dict:
    out = {}
    for t in TARGETS:
        out[t] = {}
        for scheme, folds in (("transfer", TRANSFER_FOLDS), ("transferseen", TRANSFER_FOLDS),
                              ("month6", MONTH6_FOLDS), ("month6sub", MONTH6_FOLDS), ("month6day", MONTH6_FOLDS)):
            r = per_station_rmse(t, MODEL, scheme, folds)
            out[t][scheme] = None if r is None else {
                s: {"rmse": r[s]["rmse"], "r2": r[s]["r2"], "no_transfer": bool(r[s]["r2"] < 0.1)}
                for s in STATIONS if s in r}
        rm = {k: out[t][k] for k in ("transfer", "transferseen", "month6")}
        if all(v is not None for v in rm.values()):
            out[t]["gap_closed_pct"] = {
                s: 100 * (rm["transfer"][s]["rmse"] - rm["transferseen"][s]["rmse"])
                / (rm["transfer"][s]["rmse"] - rm["month6"][s]["rmse"])
                for s in STATIONS if all(s in v for v in rm.values())}
    pct = [v for t in TARGETS for v in out[t].get("gap_closed_pct", {}).values()]
    out["gap_closed_pct_range"] = [min(pct), max(pct)] if pct else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=paths.results("analysis"))
    a = ap.parse_args()
    res = {"model": MODEL, "controls": {n: control(n) for n in CONTROLS}, "per_station": stations()}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "size_controls.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    print("written", os.path.join(a.out, "size_controls.json"))


if __name__ == "__main__":
    main()
