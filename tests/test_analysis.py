"""Statistics used for the pre-registered claims (aq.analysis), checked against hand computations."""
import math

from scipy import stats

from aq.analysis import corrected_ttest, holm, tost


def test_corrected_ttest_matches_hand_computation():
    d, ratio = [1, 2, 3, 4, 5, 6], 0.2
    r = corrected_ttest(d, ratio)
    se = math.sqrt((1 / 6 + 0.2) * 3.5)  # var(ddof=1) of 1..6 is 3.5
    assert abs(r["mean"] - 3.5) < 1e-12 and abs(r["se"] - se) < 1e-12 and r["df"] == 5
    assert abs(r["t"] - 3.5 / se) < 1e-12
    assert abs(r["p"] - 2 * stats.t.sf(3.5 / se, 5)) < 1e-12
    q = stats.t.ppf(0.975, 5)
    assert abs(r["ci95"][0] - (3.5 - q * se)) < 1e-12 and abs(r["ci95"][1] - (3.5 + q * se)) < 1e-12


def test_correction_widens_the_interval():
    d = [0.5, 0.7, 0.4, 0.6, 0.8, 0.5]
    assert corrected_ttest(d, 0.2)["se"] > corrected_ttest(d, 0.0)["se"]


def test_holm_step_down():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12


def test_tost_equivalence_and_not():
    assert tost([0.01, -0.02, 0.0, 0.02, -0.01, 0.01], 0.2, margin=0.3)["equivalent"]
    assert not tost([0.5, 0.6, 0.4, 0.7, 0.5, 0.6], 0.2, margin=0.3)["equivalent"]


def _fake_runs(root, rng):
    """Six month6 folds of a model with a classifier (runs/) and a baseline without one (baselines/)."""
    import json
    import os

    import pandas as pd
    for f in [f"fold{i}" for i in range(1, 7)]:
        y = rng.uniform(1, 60, 200)
        names = [f"x{f}_{i}" for i in range(200)]
        from aq.labels import to_class
        good = y + rng.normal(0, 3, 200)
        bad = y + rng.normal(0, 12, 200)
        for kind, rid, pred, with_cls in (("runs", f"pm25__s0+w__month6__{f}", good, True),
                                          ("baselines", f"pm25__gbm__month6__{f}", bad, False)):
            d = os.path.join(root, kind, rid)
            os.makedirs(d)
            df = pd.DataFrame({"name": names, "station": "037", "y": y, "pred": pred, "cls": to_class("pm25", y)})
            if with_cls:
                df["cls_pred"] = to_class("pm25", pred)
                json.dump({"n_train": 10000, "n_test": 3000}, open(os.path.join(d, "config.json"), "w"))
            df.to_csv(os.path.join(d, "predictions_test.csv"), index=False)
            json.dump({}, open(os.path.join(d, "metrics.json"), "w"))


def test_classification_compare_and_pooled_with_a_baseline(tmp_path, monkeypatch):
    import numpy as np

    from aq import analysis as A
    monkeypatch.setenv("AQ_RESULTS", str(tmp_path))
    _fake_runs(str(tmp_path), np.random.default_rng(0))
    r = A.compare("pm25", "s0+w", "gbm", metric="accuracy")
    assert "ttest" in r and r["ttest"]["mean"] > 0  # the better model has the higher accuracy
    assert A.compare("pm25", "s0+w", "gbm")["ttest"]["mean"] < 0  # and the lower RMSE
    p = A.pooled_classification("pm25", "gbm")
    assert sum(v["n"] for v in p["recall_wilson95"].values()) == 1200
    lo, hi = p["recall_wilson95"]["Good"]["ci95"]
    assert 0 <= lo <= p["per_class"]["recall"][0] <= hi <= 1


def test_g4_missing_comparator_runs_is_incomplete_not_no_comparator(tmp_path, monkeypatch):
    import json
    import os

    import numpy as np
    import pandas as pd

    from aq import analysis as A
    monkeypatch.setenv("AQ_RESULTS", str(tmp_path))
    rng = np.random.default_rng(1)
    for s in ("037", "041", "049", "052", "075"):
        for h in ("H1", "H2"):
            y = rng.uniform(5, 50, 50)
            names = [f"{s}{h}_{i}" for i in range(50)]
            d = tmp_path / "runs" / f"pm25__s0+w__transfer__{s}_{h}"
            os.makedirs(d)
            pd.DataFrame({"name": names, "station": s, "y": y, "pred": y + rng.normal(0, 3, 50), "cls": 0}).to_csv(d / "predictions_test.csv", index=False)
            json.dump({}, open(d / "metrics.json", "w"))
            if s in ("037", "041", "049"):  # 052's nearest-station runs are missing; 075 has no comparator
                b = tmp_path / "baselines" / f"pm25__nearest_station__transfer__{s}_{h}"
                os.makedirs(b)
                pd.DataFrame({"name": names, "station": s, "y": y, "pred": y + rng.normal(0, 1, 50), "cls": 0}).to_csv(b / "predictions_test.csv", index=False)
                json.dump({}, open(b / "metrics.json", "w"))
    g = A.unseen_stations("pm25")
    assert g["by_station"]["052"]["status"] == "nearest-station runs missing"
    assert g["by_station"]["075"]["status"].startswith("no nearest-station comparator")
    assert g["comparable"] == 3 and g["complete"] is False and g["passes"] is False
