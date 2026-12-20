"""Zero-shot transfer, few-day adaptation and site-specific training on the same test rows, written to
results/analysis/transfer_regimes.json. The rule was fixed before any adaptation run.

Regimes of the S0 image+weather network on the ten transfer folds (station s, half H):
  zero-shot    transfer             the station never seen in training
  adaptation   adapt<k>d (aq.adapt) the zero-shot network fine-tuned on k days of the station's own frames
  site-specific transferseen        trained with the station's own frames, same months and size as transfer
Registered readings:
  (1) per target, the smallest budget k at which the adapted network beats the nearest MOENV station on matched rows
      at all four comparable stations (the paper's unseen-station rule), or "none up to 28 days";
  (2) per budget, the fold-paired RMSE difference against zero-shot (mean, 95% interval, folds lower, corrected
      resampled t-test with the regime's own n_train: transfer rows plus adaptation frames; Holm over the three targets
      within each regime) and the number of the five stations with R^2 >= 0.1 (halves pooled, all rows);
  (3) site-specific training shown beside them, descriptive.

Usage: python -m aq.regimes
"""
import argparse
import json
import os

from . import paths
from .adapt import BUDGETS
from .analysis import STATIONS, TRANSFER_FOLDS, compare, holm, unseen_stations

TARGETS = ("pm25", "pm10", "aqi")
MODEL = "s0+w"
REGIMES = ["transfer"] + [f"adapt{k}d" for k in BUDGETS] + ["transferseen"]
R2_MIN = 0.1


def station_r2(by_station: dict) -> dict:
    """R^2 on all rows per station (075 has no comparator, so its result sits under "image"); None if runs missing."""
    out = {}
    for s in STATIONS:
        v = by_station.get(s, {})
        m = v.get("image_all_rows") or v.get("image")
        out[s] = m["r2"] if m else None
    return out


def smallest_budget(rows: dict):
    """Reading (1): smallest k whose regime passes the unseen-station rule; "none up to 28 days" if no budget passes;
    "incomplete" if a smaller budget that could decide it is not finished."""
    for k in BUDGETS:
        r = rows[f"adapt{k}d"]
        if not r["complete"]:
            return "incomplete"
        if r["beats_nearest_at_all_four"]:
            return k
    return f"none up to {max(BUDGETS)} days"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].replace("\n", " "))
    ap.add_argument("--out", default=paths.results("analysis"))
    a = ap.parse_args()
    res = {"model": MODEL, "regimes": REGIMES, "r2_min": R2_MIN, "by_target": {}}
    paired = {r: {t: compare(t, MODEL, MODEL, scheme=r, scheme_b="transfer", folds=TRANSFER_FOLDS, n_train_from="a")
                  for t in TARGETS} for r in REGIMES[1:]}
    for r, by_t in paired.items():
        for v in by_t.values():
            if "ttest" in v:
                v["folds_lower"] = int(sum(f["d"] < 0 for f in v["folds"]))
        if all("ttest" in v for v in by_t.values()):
            adj = holm({t: v["ttest"]["p"] for t, v in by_t.items()})
            for t, v in by_t.items():
                v["p_holm"] = adj[t]
    for t in TARGETS:
        rows = {}
        for r in REGIMES:
            u = unseen_stations(t, MODEL, scheme=r)
            r2 = station_r2(u["by_station"])
            row = {"stations": u["by_station"], "wins": u["wins"], "comparable": u["comparable"],
                   "complete": u["complete"], "beats_nearest_at_all_four": u["passes"], "r2_all_rows": r2,
                   "n_stations_r2_ge_0.1": (sum(v >= R2_MIN for v in r2.values())
                                            if all(v is not None for v in r2.values()) else None)}
            if r in paired:
                v = paired[r][t]
                row["vs_zero_shot"] = {k: v.get(k) for k in ("mean_a", "sd_a", "mean_b", "sd_b", "ttest", "p_holm",
                                                             "folds_lower", "missing", "ratio_test_train")}
            rows[r] = row
        res["by_target"][t] = {"smallest_budget_all_four": smallest_budget(rows), "regimes": rows}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "transfer_regimes.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    print("written", os.path.join(a.out, "transfer_regimes.json"))


if __name__ == "__main__":
    main()
