"""Convergence rule: which runs count as not converged, and which directory the analyses use."""
import json
import os

from aq import convergence as C


def _run(root, rid, cfg, metrics):
    d = os.path.join(root, rid)
    os.makedirs(d)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    if metrics is not None:
        json.dump(metrics, open(os.path.join(d, "metrics.json"), "w"))
    return d


CFG = {"target": "pm10", "backbone": "s0", "weather": True, "dct": False, "scheme": "month6", "fold": "fold1",
       "cls_loss": "focal", "sampler": "none", "seed": 42, "max_epochs": 50, "patience": 15, "batch": 16, "lr": 1e-4,
       "no_amp": False}


def test_rule():
    assert not C.converged({"stopped_early": True, "best_epoch": 2})
    assert not C.converged({"stopped_early": True, "best_epoch": 3})
    assert C.converged({"stopped_early": True, "best_epoch": 4})
    assert C.converged({"stopped_early": False, "best_epoch": 2})  # still improving when the epoch cap ended it
    assert C.converged({"rmse": 1.0})  # baselines have no epochs


def test_retry_id_matches_aq_train():
    assert C.retry_id(CFG) == "pm10__s0+w__month6__fold1__seed43"


def test_resolve(tmp_path):
    root = str(tmp_path)
    ok = _run(root, "pm25__s0+w__month6__fold1", {**CFG, "target": "pm25"}, {"stopped_early": True, "best_epoch": 20})
    assert C.resolve(ok) == ok
    bad = _run(root, "pm10__s0+w__month6__fold1", CFG, {"stopped_early": True, "best_epoch": 2})
    assert C.resolve(bad) is None  # retry not finished: treated as missing, never silently the failed run
    retry = _run(root, "pm10__s0+w__month6__fold1__seed43", {**CFG, "seed": 43}, None)
    assert C.resolve(bad) is None  # retry started but not finished
    json.dump({"stopped_early": True, "best_epoch": 2}, open(os.path.join(retry, "metrics.json"), "w"))
    assert C.resolve(bad) == retry  # the retry is final under the rule, even if it did not converge either
    assert C.resolve(retry) == retry
    unfinished = _run(root, "aqi__s0+w__month6__fold1", {**CFG, "target": "aqi"}, None)
    assert C.resolve(unfinished) == unfinished
