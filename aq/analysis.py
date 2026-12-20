"""Statistics behind the paper's claims, written to results/analysis/claims.json:
  images_vs_non_image    image+weather network vs the stronger non-image model (weather-only network or trees), month CV
  weather_vs_image_only  image+weather vs image-only network, month CV
  larger_backbone, dct_branch, imbalance, backbones, prior_methods   PM2.5 design comparisons with the image+weather
                         network (Holm within each family; the first two are single tests)
  classification_pooled  pooled out-of-fold per-class results
  month_cv_nearest       month CV, descriptive (no test): image+weather vs the nearest MOENV station's same-hour
                         reading on matched rows, per fold
  unseen_stations        transfer split: image+weather vs the nearest MOENV station on matched rows, per station
  unseen_stations_general  the same with the nearest general MOENV station as reference (differs only at 041 Taixi:
                         Lunbei instead of the industrial Mailiao); a sensitivity check, not a rule
  camera_change          later-year RMSE vs 1.2 x month-CV RMSE per station, and by level of camera change

Comparisons are paired by fold on matched test rows (rows where both models have a prediction):
  corrected_ttest  Nadeau-Bengio corrected resampled t-test on per-fold RMSE differences d_j:
                   t = mean(d) / sqrt((1/k + n_test/n_train) * var(d)), df = k - 1, two-sided; 95% interval from the
                   same corrected standard error (Nadeau & Bengio 2003, Machine Learning 52:239-281)
  holm             Holm step-down adjustment across the three targets of one question
  wilcoxon         Wilcoxon signed-rank on the per-fold differences, reported as a secondary sign check only
No bootstrap anywhere. Classification tests use fold-level accuracy and balanced accuracy (same corrected t-test and
Holm; a better = higher); pooled out-of-fold macro P/R/F1 and per-class recall with Wilson 95% intervals are
descriptive. A model's predicted class is its classifier's output; a baseline has no classifier, so its predicted
class is the class of its predicted value (labels.to_class).

Models are named like run ids without target/scheme/fold: image runs "s0+w", "s0", "noimg+w", "resnet50+w",
"s0+w@focal-undersample" (suffix after @); baselines "gbm", "nearest_station", ... (results/baselines).

Usage: python -m aq.analysis [--out results/analysis]   # evaluates every rule whose runs are complete
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from . import convergence
from . import metrics as M
from . import paths
from .baselines import NEAREST
from .labels import N_CLASSES, class_names, to_class

TARGETS = ("pm25", "pm10", "aqi")
MONTH6_FOLDS = [f"fold{i}" for i in range(1, 7)]
STATIONS = ("037", "041", "049", "052", "075")
TRANSFER_FOLDS = [f"{s}_{h}" for s in STATIONS for h in ("H1", "H2")]
BASELINES = {"train_mean", "station_mean", "station_hour_mean", "others_same_hour", "persistence", "persistence_moenv",
             "nearest_station", "nearest_general_station", "gbm", "zhu2019"}


def run_dir(target: str, model: str, scheme: str, fold: str) -> str:
    name, _, suffix = model.partition("@")
    rid = f"{target}__{name}__{scheme}__{fold}" + (f"__{suffix}" if suffix else "")
    root = paths.results("baselines") if name in BASELINES else paths.results("runs")
    return os.path.join(root, rid)


def load(target, model, scheme, fold):
    """Test predictions of one finished run (None if not finished), indexed by frame name. A run that did not
    converge is replaced by its retry (aq.convergence); None while the retry is unfinished."""
    d = convergence.resolve(run_dir(target, model, scheme, fold))
    if d is None:
        return None
    if not os.path.exists(os.path.join(d, "metrics.json")) or not os.path.exists(os.path.join(d, "predictions_test.csv")):
        return None
    return pd.read_csv(os.path.join(d, "predictions_test.csv"), dtype={"station": str}).set_index("name")


def fold_sizes(target, scheme, fold):
    """(n_train, n_test) of a fold, from the config of any finished training run on it."""
    root = paths.results("runs")
    for rid in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if rid.startswith(f"{target}__") and f"__{scheme}__{fold}" in rid:
            p = os.path.join(root, rid, "config.json")
            if os.path.exists(p):
                c = json.load(open(p))
                return c["n_train"], c["n_test"]
    return None


def cls_pred(df: pd.DataFrame, target: str) -> np.ndarray:
    """Predicted classes: the run's classifier output, or for a baseline the class of its predicted value."""
    if "cls_pred" in df:
        return df["cls_pred"].to_numpy()
    return to_class(target, df["pred"].to_numpy())


def corrected_ttest(d, ratio: float) -> dict:
    d = np.asarray(d, float)
    k = len(d)
    mean, var = float(d.mean()), float(d.var(ddof=1))
    se = float(np.sqrt((1.0 / k + ratio) * var))
    if se == 0:
        return {"k": k, "mean": mean, "sd": 0.0, "se": 0.0, "t": float("nan"), "df": k - 1, "p": float("nan"),
                "ci95": [mean, mean]}
    t = mean / se
    q = stats.t.ppf(0.975, k - 1)
    return {"k": k, "mean": mean, "sd": float(np.sqrt(var)), "se": se, "t": float(t), "df": k - 1,
            "p": float(2 * stats.t.sf(abs(t), k - 1)), "ci95": [mean - q * se, mean + q * se]}


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values for {name: p} (NaN p-values are left out and returned as NaN)."""
    items = sorted([(p, n) for n, p in pvals.items() if p == p])
    m, out, run = len(items), {n: float("nan") for n in pvals}, 0.0
    for i, (p, n) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[n] = run
    return out


def compare(target, a, b, scheme="month6", folds=None, metric="rmse", scheme_b=None, n_train_from="min") -> dict:
    """Paired per-fold comparison of model a vs model b on matched rows; d = metric(a) - metric(b). Model b is read
    from scheme_b (default: the same scheme), so one model can be compared across two schemes with the same test
    rows; the corrected t-test then uses the smaller of the two training sizes (the larger test/train ratio), or with
    n_train_from="a" scheme a's own training size (the rule registered for adaptation: transfer rows + adaptation
    frames)."""
    scheme_b = scheme_b or scheme
    folds = folds or (MONTH6_FOLDS if scheme.startswith("month6") else TRANSFER_FOLDS)
    rows, missing = [], []
    for f in folds:
        pa, pb = load(target, a, scheme, f), load(target, b, scheme_b, f)
        if pa is None or pb is None:
            missing.append(f)
            continue
        idx = pa.index.intersection(pb.index[pb["pred"].notna()])
        idx = idx[pa.loc[idx, "pred"].notna().to_numpy()]
        ya, yb = pa.loc[idx, "y"].to_numpy(), pb.loc[idx, "y"].to_numpy()
        if not np.allclose(ya, yb, equal_nan=True):
            raise ValueError(f"{target} {scheme} {f}: labels differ between {a} and {b}")
        k = N_CLASSES[target]
        if metric == "rmse":
            va = M.regression(ya, pa.loc[idx, "pred"])["rmse"]
            vb = M.regression(yb, pb.loc[idx, "pred"])["rmse"]
        else:  # accuracy / balanced_accuracy: higher is better, so d > 0 means a is better
            c = to_class(target, ya)
            va = M.classification(c, cls_pred(pa.loc[idx], target), k)[metric]
            vb = M.classification(c, cls_pred(pb.loc[idx], target), k)[metric]
        sizes = fold_sizes(target, scheme, f)
        if scheme_b != scheme and n_train_from == "min":
            sb = fold_sizes(target, scheme_b, f)
            sizes = (min(sizes[0], sb[0]), sizes[1]) if sizes and sb else None
        rows.append({"fold": f, "a": va, "b": vb, "d": va - vb, "n_matched": int(len(idx)),
                     "n_train": sizes[0] if sizes else np.nan, "n_test": sizes[1] if sizes else np.nan})
    out = {"target": target, "a": a, "b": b, "scheme": scheme, "scheme_b": scheme_b, "metric": metric, "folds": rows,
           "missing": missing}
    if len(rows) >= 2 and not missing:
        df = pd.DataFrame(rows)
        ratio = float((df["n_test"] / df["n_train"]).mean())
        out["ratio_test_train"] = ratio
        out["mean_a"], out["mean_b"] = float(df["a"].mean()), float(df["b"].mean())
        out["sd_a"], out["sd_b"] = float(df["a"].std(ddof=1)), float(df["b"].std(ddof=1))
        out["ttest"] = corrected_ttest(df["d"], ratio)
        try:
            out["wilcoxon_p"] = float(stats.wilcoxon(df["d"]).pvalue)
        except ValueError:
            out["wilcoxon_p"] = float("nan")
    return out


def question(name, pairs, rule) -> dict:
    """One pre-registered question over the three targets with Holm; pairs = {target: (a, b)}. The claim rule is on
    RMSE; fold-level accuracy and balanced accuracy get the same test (Holm across targets per metric)."""
    res = {t: compare(t, a, b) for t, (a, b) in pairs.items()}
    complete = all("ttest" in r for r in res.values())
    adj = holm({t: r["ttest"]["p"] for t, r in res.items()}) if complete else {}
    for t, r in res.items():
        if complete:
            r["p_holm"] = adj[t]
            r["passes"] = bool(adj[t] < 0.05 and r["ttest"]["mean"] < 0)  # a has lower RMSE than b
    cls = {}
    for metric in ("accuracy", "balanced_accuracy"):
        rm = {t: compare(t, a, b, metric=metric) for t, (a, b) in pairs.items()}
        if all("ttest" in r for r in rm.values()):
            adj_m = holm({t: r["ttest"]["p"] for t, r in rm.items()})
            for t, r in rm.items():
                r["p_holm"] = adj_m[t]
                r["passes"] = bool(adj_m[t] < 0.05 and r["ttest"]["mean"] > 0)  # a has higher accuracy than b
        cls[metric] = rm
    return {"question": name, "rule": rule, "complete": complete, "by_target": res, "classification": cls}


def pooled_classification(target, model, scheme="month6", folds=None) -> dict:
    """Descriptive: pooled out-of-fold accuracy, macro/weighted P/R/F1, confusion matrix, and per-class recall with
    Wilson 95% intervals (every frame is tested once per scheme, so the folds' test rows do not overlap)."""
    folds = folds or (MONTH6_FOLDS if scheme.startswith("month6") else TRANSFER_FOLDS)
    parts = [load(target, model, scheme, f) for f in folds]
    if any(p is None for p in parts):
        return {"status": "runs missing"}
    df = pd.concat(parts)
    df = df[df["pred"].notna()]
    k = N_CLASSES[target]
    c, q = to_class(target, df["y"].to_numpy()), cls_pred(df, target)
    out = M.classification(c, q, k)
    names = class_names(target)
    out["recall_wilson95"] = {names[i]: {"k": int(((c == i) & (q == i)).sum()), "n": int((c == i).sum()),
                                         "ci95": M.wilson(int(((c == i) & (q == i)).sum()), int((c == i).sum()))}
                              for i in range(k)}
    return out


def holm_family(res: dict) -> dict:
    """One family of comparisons with the image+weather network: Holm across the comparisons of one question;
    'better' = adjusted p < 0.05 and lower RMSE; 'worse' = adjusted p < 0.05 and higher RMSE; else 'not significant'
    (which does not show that the two models are equivalent)."""
    if all("ttest" in r for r in res.values()):
        adj = holm({k: r["ttest"]["p"] for k, r in res.items()})
        for k, r in res.items():
            r["p_holm"] = adj[k]
            sig = adj[k] < 0.05
            r["verdict"] = "better" if sig and r["ttest"]["mean"] < 0 else "worse" if sig else "not significant"
    return res


def strongest_non_image(target) -> str:
    """The stronger non-image model: lowest mean month-CV RMSE among the weather-only network and the GBM."""
    best = None
    for m in ("noimg+w", "gbm"):
        vals = [load(target, m, "month6", f) for f in MONTH6_FOLDS]
        if any(v is None for v in vals):
            return None
        r = np.mean([M.regression(v["y"], v["pred"])["rmse"] for v in vals])
        best = min(best or (r, m), (r, m))
    return best[1]


def per_station_rmse(target, model, scheme, folds) -> dict:
    parts = [load(target, model, scheme, f) for f in folds]
    if any(p is None for p in parts):
        return None
    df = pd.concat(parts)
    df = df[df["pred"].notna()]
    return {s: M.regression(g["y"], g["pred"]) for s, g in df.groupby("station")}


def month_cv_vs_nearest(target="pm25", model="s0+w") -> dict:
    """Month CV, descriptive only (no test is part of any rule): per-fold RMSE of the network and of the nearest MOENV
    station's same-hour reading on the rows where both exist (Matsu has no nearest station, so its rows drop out)."""
    r = compare(target, model, "nearest_station")
    out = {k: r[k] for k in ("target", "a", "b", "scheme", "folds", "missing", "mean_a", "mean_b", "sd_a", "sd_b")
           if k in r}
    out["folds_a_lower"] = int(sum(row["d"] < 0 for row in r["folds"]))
    return out


def unseen_stations(target="pm25", model="s0+w", scheme="transfer", ref="nearest_station") -> dict:
    """Transfer split, per station: image+weather RMSE vs nearest-station RMSE on matched rows (both halves pooled).
    `scheme` names the network's runs on the transfer folds' test rows (transfer, transferseen, adapt<k>d); the
    nearest-station baseline is always read from the transfer folds (same test rows). `ref` = "nearest_general_station"
    uses the nearest general MOENV station instead (the sensitivity check at Taixi)."""
    out = {}
    for s in STATIONS:
        folds = [f"{s}_H1", f"{s}_H2"]
        pa = [load(target, model, scheme, f) for f in folds]
        pb = [load(target, ref, "transfer", f) for f in folds]
        if any(p is None for p in pa):
            out[s] = {"status": "image runs missing"}
            continue
        a = pd.concat(pa)
        if s not in NEAREST:
            out[s] = {"status": "no nearest-station comparator (no MOENV station nearby)", "image": M.regression(a["y"], a["pred"])}
            continue
        if any(p is None for p in pb):  # a comparator exists, its baseline runs are not finished: not a verdict
            out[s] = {"status": "nearest-station runs missing", "image": M.regression(a["y"], a["pred"])}
            continue
        b = pd.concat(pb)
        idx = a.index.intersection(b.index[b["pred"].notna()])
        ra, rb = M.regression(a.loc[idx, "y"], a.loc[idx, "pred"]), M.regression(b.loc[idx, "y"], b.loc[idx, "pred"])
        full = M.regression(a["y"], a["pred"])
        out[s] = {"image_matched": ra, "nearest_matched": rb, "image_all_rows": full, "image_wins": ra["rmse"] < rb["rmse"],
                  "does_not_transfer": full["r2"] < 0.1}
    comparable = [s for s, v in out.items() if "image_wins" in v]
    wins = sum(out[s]["image_wins"] for s in comparable)
    complete = all("image_wins" in out[s] for s in NEAREST)  # every station with a comparator has a result
    return {"by_station": out, "wins": wins, "comparable": len(comparable), "complete": complete,
            "passes": bool(complete and wins == len(NEAREST)),
            "rule": "all 4 comparable stations (037, 041, 049, 052) must win; 075 has no comparator and is reported "
                    "separately"}


# camera change levels of the 2025-26 cameras: same camera and view / new camera, similar view / new view
CAMERA_LEVEL = {"041_old720": "same_camera", "037_tl": "new_camera_similar_view", "052_tl": "new_camera_similar_view",
                "075_tl": "new_camera_similar_view", "049_ptz": "new_view", "049_tl": "new_view", "041_tl": "new_view"}


def camera_change(target="pm25", model="s0+w") -> dict:
    """Out-of-year RMSE per station vs 1.2 x the same configuration's month-CV RMSE at that station (the rule), plus
    descriptive results by camera-change level (out-of-year RMSE and R2, with the month-CV RMSE of the same stations)."""
    run = convergence.resolve(run_dir(target, model, "oyear", "all2024"))
    if run is None:
        return {"status": "retry of a non-converged run not finished"}
    ev = os.path.join(run, "oyear_test", "metrics.json")
    cv = per_station_rmse(target, model, "month6", MONTH6_FOLDS)
    if not os.path.exists(ev) or cv is None:
        return {"status": "runs missing"}
    oy = json.load(open(ev))["by_station"]
    out = {"by_station": {s: {"oyear_rmse": oy[s]["rmse"], "month_cv_rmse": cv[s]["rmse"],
                              "robust": oy[s]["rmse"] <= 1.2 * cv[s]["rmse"]} for s in oy if s in cv}}
    pred = pd.read_csv(os.path.join(run, "oyear_test", "predictions.csv"), dtype={"station": str})
    pred["level"] = pred["camera"].map(CAMERA_LEVEL)
    cvp = pd.concat([load(target, model, "month6", f) for f in MONTH6_FOLDS])
    out["by_level"] = {}
    for lvl, g in pred.groupby("level"):
        st = sorted(g["station"].unique())
        c = cvp[cvp["station"].isin(st)]
        out["by_level"][lvl] = {"stations": st, "n": int(len(g)), "oyear": M.regression(g["y"], g["pred"]),
                                "month_cv_same_stations": M.regression(c["y"], c["pred"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=paths.results("analysis"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    pairs = {t: ("s0+w", strongest_non_image(t)) for t in TARGETS}
    if all(b for _, b in pairs.values()):
        res["images_vs_non_image"] = question("images beyond non-image inputs", pairs,
                                              "Holm-adjusted corrected t p < 0.05, a better")
    res["weather_vs_image_only"] = question("weather beyond the image", {t: ("s0+w", "s0") for t in TARGETS},
                                            "Holm-adjusted corrected t p < 0.05, a better")
    res["larger_backbone"] = holm_family({"pm25": compare("pm25", "s2+w", "s0+w")})  # one test: no adjustment
    res["dct_branch"] = holm_family({"pm25": compare("pm25", "s0+w+dct", "s0+w")})  # one test: no adjustment
    res["imbalance"] = holm_family({m: compare("pm25", f"s0+w@{m}", "s0+w")
                                    for m in ("weighted_ce-none", "focal-oversample", "focal-undersample")})
    res["backbones"] = holm_family({m: compare("pm25", f"{m}+w", "s0+w")
                                    for m in ("resnet50", "mobilenetv2", "iformer_m")})
    res["prior_methods"] = holm_family({m: compare("pm25", "s0+w", m) for m in ("zhu2019", "pepm25")})  # a = ours
    res["classification_pooled"] = {t: {m: pooled_classification(t, m) for m in ("s0+w", "s0", "noimg+w", "gbm", "zhu2019")}
                                     for t in TARGETS}
    res["month_cv_nearest"] = {t: month_cv_vs_nearest(t) for t in TARGETS}
    res["unseen_stations"] = {t: unseen_stations(t) for t in TARGETS}
    res["unseen_stations_general"] = {t: unseen_stations(t, ref="nearest_general_station") for t in TARGETS}
    res["camera_change"] = {t: camera_change(t) for t in ("pm25", "pm10")}
    with open(os.path.join(a.out, "claims.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    for k in ("images_vs_non_image", "weather_vs_image_only"):
        if k in res:
            q = res[k]
            print(k, "complete" if q["complete"] else "incomplete",
                  {t: (round(r["ttest"]["mean"], 3), round(r.get("p_holm", float("nan")), 4)) if "ttest" in r
                   else ("missing", r["missing"]) for t, r in q["by_target"].items()})
    print("written", os.path.join(a.out, "claims.json"))


if __name__ == "__main__":
    main()
