"""Convergence rule for training runs.

A run has not converged when early stopping ended it and the epoch it kept is 3 or earlier, that is, its validation
RMSE never improved after its first epochs. Such a run is retrained once with the same settings and seed 43. The
retry is the run that every analysis uses; the first attempt stays in results/runs.
aq.train applies the rule at the end of every run (also when a finished run is requested again). The prior methods
(aq.pe_pm25, aq.zhu2019) keep their own procedures and are not covered: their metrics have no `stopped_early`, so
`converged` is True for them.

Usage: python -m aq.convergence check      # list runs that did not converge and the state of their retry
"""
import argparse
import glob
import json
import os
from argparse import Namespace

from . import paths

MAX_BEST_EPOCH = 3
RETRY_SEED = 43


def converged(metrics: dict) -> bool:
    """False only for a run stopped early whose kept epoch is <= MAX_BEST_EPOCH (baselines have no epochs: True)."""
    return not (metrics.get("stopped_early") and metrics.get("best_epoch", MAX_BEST_EPOCH + 1) <= MAX_BEST_EPOCH)


def retry_id(config: dict) -> str:
    from .train import run_id  # late import: aq.train imports this module
    return run_id(Namespace(**{**config, "seed": RETRY_SEED}))


def resolve(run_dir: str):
    """The run directory analyses should use: the run itself if it converged (or is unfinished, or is a retry);
    its retry if it did not converge and the retry has finished; None if it did not converge and the retry is not
    finished yet (the analysis then treats the run as missing)."""
    mpath = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(mpath) or converged(json.load(open(mpath))):
        return run_dir
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(cfg_path):  # a baseline: no training run, the rule does not apply
        return run_dir
    cfg = json.load(open(cfg_path))
    if cfg.get("seed") == RETRY_SEED:  # the rule applies once: a retry is final whatever its outcome
        return run_dir
    retry = os.path.join(os.path.dirname(run_dir), retry_id(cfg))
    return retry if os.path.exists(os.path.join(retry, "metrics.json")) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check"])
    ap.parse_args()
    n = 0
    for mpath in sorted(glob.glob(paths.results("runs", "*", "metrics.json"))):
        run = os.path.dirname(mpath)
        res = json.load(open(mpath))
        if converged(res):
            continue
        n += 1
        cfg = json.load(open(os.path.join(run, "config.json")))
        if cfg.get("seed") == RETRY_SEED:
            print(f"{os.path.basename(run)}: retry did not converge either (best epoch {res['best_epoch']}); "
                  f"it is final under the rule")
            continue
        r = resolve(run)
        state = "retry finished" if r else "retry NOT finished"
        print(f"{os.path.basename(run)}: best epoch {res['best_epoch']} of {res['epochs_run']}; {retry_id(cfg)}: {state}")
    print(f"{n} run(s) not converged")


if __name__ == "__main__":
    main()
