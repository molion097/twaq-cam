"""Adapt a transfer-split network to its unseen test station with a few days of that station's own labelled frames.

Three regimes on the same test rows of each transfer fold (station s, half H): zero-shot (the transfer network as
trained, station s never seen), adaptation (this module: that network fine-tuned on k days of station s), and
site-specific training (the transferseen control: trained from ImageNet weights with station s's frames in the pool).

Adaptation data: the k consecutive available days, from a random start, of the station's own frames that a
site-specific model may train on (aq.splits.own_station_pool: the other half's months, not the validation month, no
month-edge or validation-buffer day), so the test half stays unseen. The start is drawn once per fold (seed
ADAPT_SEED) and the budgets are nested: the 1-day frames are the first day of the 3-day frames, and so on.

Recipe, fixed before any adaptation run (no labelled frames of the target station are left for model selection, so
there is none): start from the transfer run's best.pt; all layers trained with AdamW (learning rate 1e-5, weight
decay 1e-4), batch 16 (the last, smaller batch is kept), 20 epochs, the same loss, augmentation, bf16 mixed precision
and gradient clipping as aq.train; batch-normalisation statistics frozen (eval mode) because a day has only 11 frames;
the weather is standardised with the transfer network's own training statistics. The model after the last epoch is
scored in fp32 (as aq.train). Output: <results>/runs/<target>__s0+w__adapt<k>d__<fold>/ with config.json,
predictions_test.csv and metrics.json in aq.train's format, so aq.analysis reads it as scheme "adapt<k>d". In
config.json, n_train is the transfer run's training rows plus the adaptation frames (used by the corrected t-test).

Usage: python -m aq.adapt --target pm25 --fold 037_H1 --days 7
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from . import metrics as M
from . import paths
from .data import Frames, train_images
from .labels import N_CLASSES
from .model import AQNet, HybridLoss
from .splits import own_station_pool
from .train import atomic_json, final_scores

ADAPT_SEED = 20261219  # fixed before any adaptation run
BUDGETS = (1, 3, 7, 14, 28)
LR, EPOCHS, BATCH = 1e-5, 20, 16


def adaptation_days(m: pd.DataFrame, fold: str, base_roles: np.ndarray) -> list:
    """The longest budget's consecutive available days from the fold's random start; shorter budgets are prefixes."""
    pool = own_station_pool(m, fold, base_roles)
    dates = sorted(set(m.loc[pool, "date"]))
    n = max(BUDGETS)
    if len(dates) < n:
        raise SystemExit(f"{fold}: only {len(dates)} available days, need {n}")
    s, h = fold.split("_")
    rng = np.random.default_rng([ADAPT_SEED, int(s), 1 if h == "H1" else 2])
    start = int(rng.integers(0, len(dates) - n + 1))
    return dates[start:start + n]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", choices=["pm25", "pm10", "aqi"], required=True)
    ap.add_argument("--fold", required=True, help="transfer fold, e.g. 037_H1")
    ap.add_argument("--days", type=int, choices=BUDGETS, required=True)
    ap.add_argument("--dataset", default=paths.data())
    ap.add_argument("--out", default=paths.results("runs"))
    a = ap.parse_args(argv)
    rid = f"{a.target}__s0+w__adapt{a.days}d__{a.fold}"
    out = os.path.join(a.out, rid)
    base_dir = os.path.join(a.out, f"{a.target}__s0+w__transfer__{a.fold}")
    if os.path.exists(os.path.join(out, "metrics.json")):
        old = json.load(open(os.path.join(out, "config.json")))
        want = {"lr": LR, "epochs": EPOCHS, "batch": BATCH, "seed": ADAPT_SEED, "base_run": os.path.basename(base_dir)}
        diff = {k: (old.get(k), v) for k, v in want.items() if old.get(k) != v}
        if diff:  # a finished run from another recipe is never reused silently
            raise SystemExit(f"{rid}: finished run has another recipe {diff}; move it away first")
        print(f"[skip] {rid} already complete")
        return 0
    base_cfg = json.load(open(os.path.join(base_dir, "config.json")))
    if not os.path.exists(os.path.join(base_dir, "metrics.json")):
        raise SystemExit(f"{base_dir}: transfer run not finished")

    device = torch.device("cuda")
    torch.manual_seed(ADAPT_SEED); np.random.seed(ADAPT_SEED)
    torch.backends.cudnn.benchmark = False
    fr = Frames(a.dataset, a.target, "transfer", a.fold)
    base_roles = pd.read_csv(paths.data(paths.SPLITS, "transfer.csv"), keep_default_na=False)[a.fold].to_numpy()
    days = adaptation_days(fr.m, a.fold, base_roles)[:a.days]
    pool = own_station_pool(fr.m, a.fold, base_roles)
    ad = np.flatnonzero(pool & fr.m["date"].isin(days).to_numpy() & ~np.isnan(fr.y))
    va, te = fr.indices("val"), fr.indices("test")
    assert not set(ad) & set(te) and not set(ad) & set(va)
    stats = base_cfg["weather_stats"]  # the deployed network keeps its own standardisation
    k = N_CLASSES[a.target]

    model = AQNet("s0", True, False, k).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(os.path.join(base_dir, "best.pt"), map_location=device, weights_only=False)["model"])
    crit = HybridLoss(0.6, "focal", None).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(ADAPT_SEED)
    rng = np.random.default_rng(ADAPT_SEED)
    os.makedirs(out, exist_ok=True)
    cfg = {"run_id": rid, "target": a.target, "fold": a.fold, "scheme": f"adapt{a.days}d", "days": a.days,
           "backbone": "s0", "weather": True, "dct": False,
           "adapt_dates": days, "n_adapt": int(len(ad)), "base_run": os.path.basename(base_dir),
           "n_train": int(base_cfg["n_train"]) + int(len(ad)), "n_val": int(len(va)), "n_test": int(len(te)),
           "lr": LR, "epochs": EPOCHS, "batch": BATCH, "seed": ADAPT_SEED, "bn": "frozen (eval mode)",
           "weather_stats": stats, "code_version": paths.code_version(), "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0)}
    atomic_json(os.path.join(out, "config.json"), cfg)

    t0, hist = time.time(), []
    for ep in range(EPOCHS):
        model.train()
        for mod in model.modules():
            if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                mod.eval()
        order = rng.permutation(ad)
        tot = 0.0
        for bi in range(0, len(order), BATCH):
            b = order[bi:bi + BATCH]
            img = train_images(fr, b, device, gen)
            w = torch.from_numpy(fr.weather(b, stats)).to(device)
            y = torch.from_numpy(fr.y[b]).to(device)
            c = torch.from_numpy(fr.c[b]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r, logits, _ = model(img, w, None)
            loss, _, _ = crit(r.float(), y, logits.float(), c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        hist.append({"epoch": ep + 1, "train_loss": tot / len(ad)})
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    scores, pred = final_scores(model, fr, va, te, stats, None, device, k)
    pred.to_csv(os.path.join(out, "predictions_test.csv"), index=False)
    res = {"run_id": rid, "epochs_run": EPOCHS, "stopped_early": False, **scores,
           "seconds_total": round(time.time() - t0, 1)}
    atomic_json(os.path.join(out, "metrics.json"), res)
    t = res["test"]
    print(f"[done] {rid} n_adapt {len(ad)} test rmse {t['rmse']:.3f} r2 {t['r2']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
