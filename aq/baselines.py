"""Non-image baselines on the same splits and with the same metric format as aq.train.

Fitted baselines run on the GPU (XGBoost device=cuda). The weather-only neural baseline is aq.train without a
backbone (same weather branch, gate and heads as the image model).

  train_mean          mean of the training targets
  station_mean        mean per station over the training rows (falls back to train_mean for an unseen station)
  station_hour_mean   mean per station x hour of day (falls back to station_mean, then train_mean)
  gbm                 XGBoost on humidity, temperature, wind speed, hour, day-of-year (sin, cos) and station
                      (one-hot; omitted on the transfer scheme where the test station is unseen). Depth and learning
                      rate chosen on the validation rows; boosting rounds by early stopping on validation.
  others_same_hour    mean target of the OTHER study stations at the same timestamp (measured readings of other
                      sites, not training labels). Missing where no other station has a frame at that hour. NOT the
                      unseen-station comparator, which is the nearest other MOENV station (aq.moenv data): the study stations
                      are far apart (Matsu is 168 km from any other station).
  persistence         the same station's reading one hour earlier among the frames (missing at 07:00 and gaps).
  persistence_moenv   the same station's MOENV hourly reading one hour earlier (covers 07:00 with the 06:00 value).
  nearest_station     unseen-station comparator: same-hour MOENV reading of the nearest other MOENV station of
                      any type (037->69 Zhushan 14.3 km, 041->83 Mailiao 7.8 km (industrial),
                      049->54 Zuoying 4.4 km, 052->51 Daliao 9.5 km; 075 Matsu has none within 160 km: missing).
  nearest_general_station  sensitivity: nearest general station (041->38 Lunbei 16.4 km, others as above).
MOENV-based baselines need the target in the neighbour's hourly file (AQI only where fetched). Classes for baselines are
the class of the predicted value (labels.to_class).
Scheme oyear: fitted on the 2024 rows of splits/oyear.csv, tested on the 2025-26 frames that aq.evaluate scores
(unflagged, with label and weather); AQI is skipped there (MOENV changed the AQI scale on 2025-01-01).

Usage:
  python -m aq.baselines --scheme month6 [--targets pm25 pm10 aqi] [--only nearest_station ...]
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd

from . import WEATHER_COLS, paths
from . import metrics as M
from .labels import N_CLASSES, to_class

NEAREST = {"037": "69", "041": "83", "049": "54", "052": "51"}
NEAREST_GENERAL = {"037": "69", "041": "38", "049": "54", "052": "51"}
MOENV_COL = {"pm25": "PM2.5", "pm10": "PM10", "aqi": "AQI"}


def features(m: pd.DataFrame, with_station: bool) -> np.ndarray:
    doy = pd.to_datetime(m["date"]).dt.dayofyear.to_numpy()
    cols = [m["humidity"], m["temperature"], m["wind_speed"], m["hour"],
            np.sin(2 * np.pi * doy / 366), np.cos(2 * np.pi * doy / 366)]
    x = np.column_stack(cols).astype(np.float32)
    if with_station:
        x = np.column_stack([x, pd.get_dummies(m["station"]).to_numpy(np.float32)])
    return x


def gbm(m, y, tr, va, te, with_station, seed=42):
    import xgboost as xgb
    x = features(m, with_station)
    dtr, dva = xgb.DMatrix(x[tr], label=y[tr]), xgb.DMatrix(x[va], label=y[va])
    best = None
    for depth, eta in itertools.product((4, 6, 8), (0.03, 0.1)):
        params = {"device": "cuda", "tree_method": "hist", "objective": "reg:squarederror", "max_depth": depth,
                  "eta": eta, "subsample": 0.8, "colsample_bytree": 0.8, "seed": seed, "eval_metric": "rmse"}
        b = xgb.train(params, dtr, num_boost_round=3000, evals=[(dva, "val")], early_stopping_rounds=100,
                      verbose_eval=False)
        score = b.best_score
        if best is None or score < best[0]:
            best = (score, b, {"max_depth": depth, "eta": eta, "rounds": b.best_iteration + 1})
    _, b, chosen = best
    pred = lambda idx: b.predict(xgb.DMatrix(x[idx]), iteration_range=(0, chosen["rounds"]))
    return pred(va), pred(te), chosen


def group_mean(m, y, tr, keys, fallback):
    g = pd.DataFrame({k: m[k].to_numpy()[tr] for k in keys} | {"y": y[tr]}).groupby(keys)["y"].mean()
    idx = pd.MultiIndex.from_frame(m[keys]) if len(keys) > 1 else m[keys[0]]
    out = g.reindex(idx).to_numpy()
    return np.where(np.isnan(out), fallback, out)


def others_same_hour(m, y):
    df = pd.DataFrame({"st": m["station"], "ts": m["timestamp"], "y": y})
    tot = df.groupby("ts")["y"].agg(["sum", "count"])
    s, n = tot["sum"].reindex(df["ts"]).to_numpy(), tot["count"].reindex(df["ts"]).to_numpy()
    own = np.nan_to_num(y)
    n_other = n - (~np.isnan(y)).astype(int)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n_other > 0, (s - own) / n_other, np.nan)


def persistence(m, y):
    ts = pd.to_datetime(m["timestamp"])
    key = pd.Series(y, index=pd.MultiIndex.from_arrays([m["station"], ts]))
    prev = pd.MultiIndex.from_arrays([m["station"], ts - pd.Timedelta(hours=1)])
    return key.reindex(prev).to_numpy()


def moenv_at(m, data_root, site_of_station, target, hours_back=0):
    """MOENV hourly value of each frame's mapped site at the frame stamp minus hours_back (NaN if unmapped/missing)."""
    out = np.full(len(m), np.nan)
    key = (pd.to_datetime(m["timestamp"]) - pd.Timedelta(hours=hours_back)).dt.strftime("%Y-%m-%d %H:00")
    for st, site in site_of_station.items():
        h = pd.read_csv(os.path.join(data_root, paths.MOENV, f"hourly_{int(site)}.csv")).set_index("timestamp")
        if MOENV_COL[target] not in h.columns:
            continue
        sel = (m["station"] == st).to_numpy()
        out[sel] = pd.to_numeric(h[MOENV_COL[target]], errors="coerce").reindex(key[sel]).to_numpy(float)
    return out


def load(data_root: str, scheme: str):
    """Manifest rows and their roles for one scheme; oyear appends the scored 2025-26 rows as 'test'."""
    m = pd.read_csv(os.path.join(data_root, paths.MANIFEST["2024"]), dtype={"station": str})
    roles = pd.read_csv(os.path.join(data_root, paths.SPLITS, f"{scheme}.csv"), keep_default_na=False)
    if roles["name"].tolist() != m["name"].tolist():
        raise SystemExit("split row order does not match the manifest")
    if scheme != "oyear":
        return m, roles
    t = pd.read_csv(os.path.join(data_root, paths.MANIFEST["2025_26"]), dtype={"station": str})
    ok = (t["flag"].fillna("").astype(str) == "") & t[list(WEATHER_COLS)].notna().all(axis=1)
    t = t[ok].drop(columns=["aqi_2025scale"]).assign(aqi=np.nan)
    m = pd.concat([m, t[[c for c in m.columns if c in t.columns]]], ignore_index=True)
    fold = [c for c in roles.columns if c != "name"]
    roles = pd.concat([roles, pd.DataFrame({"name": t["name"].to_numpy(), **{f: "test" for f in fold}})],
                      ignore_index=True)
    return m, roles


def evaluate(name, target, scheme, fold, m, y, c, te, pred, extra, out_root):
    """Metrics on the test rows the baseline covers; per-row predictions saved for matched-row comparisons."""
    ok = ~np.isnan(pred[te])
    idx = te[ok]
    res = {"run_id": f"{target}__{name}__{scheme}__{fold}", "baseline": name, "coverage": float(ok.mean()),
           "n_test_rows": int(len(te)),
           "test": {**M.regression(y[idx], pred[idx]),
                    **M.classification(c[idx], to_class(target, pred[idx]), N_CLASSES[target])}, **extra}
    out = os.path.join(out_root, res["run_id"])
    os.makedirs(out, exist_ok=True)
    pd.DataFrame({"name": m["name"].to_numpy()[te], "station": m["station"].to_numpy()[te], "y": y[te],
                  "pred": pred[te], "cls": c[te]}).to_csv(os.path.join(out, "predictions_test.csv"), index=False)
    with open(os.path.join(out, "metrics.json.tmp"), "w") as f:
        json.dump(res, f, indent=2)
    os.replace(os.path.join(out, "metrics.json.tmp"), os.path.join(out, "metrics.json"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--targets", nargs="+", default=["pm25", "pm10", "aqi"])
    ap.add_argument("--dataset", default=paths.data(), help="data root (default: aq.paths)")
    ap.add_argument("--out", default=paths.results("baselines"))
    ap.add_argument("--only", nargs="+", default=None, help="compute only these baselines (e.g. to add new ones)")
    a = ap.parse_args()
    m, roles = load(a.dataset, a.scheme)
    for target in a.targets:
        if a.scheme == "oyear" and target == "aqi":
            print("oyear: AQI skipped (MOENV AQI scale changed on 2025-01-01)", flush=True)
            continue
        y = m[target].to_numpy(float)
        c = to_class(target, y)
        osh, pers = others_same_hour(m, y), persistence(m, y)
        own = moenv_at(m, a.dataset, {s: s for s in m["station"].unique()}, target)
        both = ~np.isnan(y) & ~np.isnan(own)
        print(f"{target}: manifest label == MOENV value at the same stamp for {int((y[both] == own[both]).sum())}"
              f"/{int(both.sum())} frames ({int((~np.isnan(y) & np.isnan(own)).sum())} without a MOENV value)",
              flush=True)
        moenv_preds = {"persistence_moenv": moenv_at(m, a.dataset, {s: s for s in m["station"].unique()}, target, 1),
                       "nearest_station": moenv_at(m, a.dataset, NEAREST, target),
                       "nearest_general_station": moenv_at(m, a.dataset, NEAREST_GENERAL, target)}
        for fold in [col for col in roles.columns if col != "name"]:
            r = roles[fold].to_numpy()
            tr, va, te = (np.flatnonzero((r == k) & ~np.isnan(y)) for k in ("train", "val", "test"))
            if len(te) == 0:
                continue
            mu = float(y[tr].mean())
            preds = {
                "train_mean": np.full(len(y), mu),
                "station_mean": group_mean(m, y, tr, ["station"], mu),
                "station_hour_mean": group_mean(m, y, tr, ["station", "hour"],
                                                group_mean(m, y, tr, ["station"], mu)),
                "others_same_hour": osh,
                "persistence": pers,
                **moenv_preds,
            }
            for name, p in preds.items():
                if a.only and name not in a.only:
                    continue
                if np.isnan(p[te]).all():
                    print(f"{target}__{name}__{a.scheme}__{fold}: no predictions on the test rows, skipped", flush=True)
                    continue
                res = evaluate(name, target, a.scheme, fold, m, y, c, te, p, {}, a.out)
                print(f"{res['run_id']:55s} rmse {res['test']['rmse']:7.3f} r2 {res['test']['r2']:6.3f} "
                      f"cov {res['coverage']:.2f}", flush=True)
            if a.only and "gbm" not in a.only:
                continue
            pv, pt, chosen = gbm(m, y, tr, va, te, with_station=(a.scheme != "transfer"))
            p = np.full(len(y), np.nan); p[te] = pt; p[va] = pv
            res = evaluate("gbm", target, a.scheme, fold, m, y, c, te, p,
                           {"chosen": chosen, "val": M.regression(y[va], pv)}, a.out)
            print(f"{res['run_id']:55s} rmse {res['test']['rmse']:7.3f} r2 {res['test']['r2']:6.3f} {chosen}",
                  flush=True)


if __name__ == "__main__":
    main()
