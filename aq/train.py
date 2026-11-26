"""Train and evaluate one configuration on one fold. Resumable and idempotent.

Recipe: AdamW lr 1e-4, weight decay 1e-4; batch 16 (drop_last); gradient clipping
1.0; loss 0.6 * Huber(delta=1) + 0.4 * focal(gamma=2) on raw target values; ReduceLROnPlateau(factor 0.5,
patience 5, min_lr 1e-6) on validation RMSE; at most 50 epochs; early stopping when validation RMSE has not
improved for `patience` epochs (default 15); the best-validation checkpoint is evaluated on the test fold.
Mixed precision (bf16 autocast) on the GPU.

Output: <out>/<run_id>/ with config.json, history.csv, best.pt, last.pt (resume), predictions_test.csv and
metrics.json. metrics.json is written last; a run with metrics.json is complete and is skipped.

Usage example:
  python -m aq.train --target pm25 --backbone s0 --weather --scheme month6 --fold fold1
"""
import argparse
import fcntl
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import convergence
from . import metrics as M
from . import paths
from .data import Frames, eval_images, train_images
from .labels import N_CLASSES
from .model import AQNet, HybridLoss

DEFAULTS = {"seed": 42, "max_epochs": 50, "patience": 15, "batch": 16, "lr": 1e-4, "no_amp": False}
# fields that define a run: a resumed or skipped run must match all of them
IDENTITY = ("target", "backbone", "weather", "dct", "scheme", "fold", "cls_loss", "sampler", *DEFAULTS)


def run_id(a) -> str:
    model = (a.backbone or "noimg") + ("+w" if a.weather else "") + ("+dct" if a.dct else "")
    extra = "" if (a.cls_loss == "focal" and a.sampler == "none") else f"__{a.cls_loss}-{a.sampler}"
    nondefault = [f"{k}{getattr(a, k)}" for k, v in DEFAULTS.items() if getattr(a, k) != v]
    return f"{a.target}__{model}__{a.scheme}__{a.fold}{extra}" + ("__" + "-".join(nondefault) if nondefault else "")


def atomic_write(path: str, write) -> None:
    """Write via a temp file, fsync file and directory, then rename: never an empty or half file after a crash."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    d = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def atomic_json(path: str, obj) -> None:
    atomic_write(path, lambda f: f.write(json.dumps(obj, indent=2).encode()))


def check_identity(out: str, a) -> None:
    """Refuse to skip or resume a run directory written with different settings."""
    path = os.path.join(out, "config.json")
    if os.path.exists(path):
        old = json.load(open(path))
        diff = {k: (old.get(k), getattr(a, k)) for k in IDENTITY if old.get(k) != getattr(a, k)}
        if diff:
            raise SystemExit(f"run dir {out} was written with different settings: {diff}")


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["pm25", "pm10", "aqi"], required=True)
    ap.add_argument("--backbone", default=None, help="a key of aq.model.BACKBONES (s0, s1, s2, resnet50, mobilenetv2, iformer_m); omit for weather-only")
    ap.add_argument("--weather", action="store_true")
    ap.add_argument("--dct", action="store_true")
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--cls-loss", default="focal", choices=["focal", "ce", "weighted_ce"])
    ap.add_argument("--sampler", default="none", choices=["none", "oversample", "undersample"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--dataset", default=paths.data(), help="data root (default: aq.paths)")
    ap.add_argument("--out", default=paths.results("runs"))
    return ap.parse_args(argv)


def epoch_order(fr: Frames, tr_idx, sampler, rng) -> np.ndarray:
    if sampler in ("none", "undersample"):  # undersample: tr_idx is already the fixed balanced subset
        return rng.permutation(tr_idx)
    cls = fr.c[tr_idx]
    counts = np.bincount(cls, minlength=N_CLASSES[fr.target])
    if sampler == "oversample":  # draw with replacement, probability inversely proportional to class size
        p = 1.0 / counts[cls]
        return rng.choice(tr_idx, size=len(tr_idx), replace=True, p=p / p.sum())
    raise ValueError(sampler)


def predict(model, fr, idx, stats, dct, device, amp, batch=64):
    model.eval()
    reg, cls, gate = [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            img = eval_images(fr, b, device) if model.backbone_name else None
            w = torch.from_numpy(fr.weather(b, stats)).to(device) if model.use_weather else None
            d = torch.from_numpy(dct[b]).to(device) if model.use_dct else None
            r, c, g = model(img, w, d)
            reg.append(r.float().cpu().numpy()); cls.append(c.float().argmax(1).cpu().numpy())
            gate.append(g.float().cpu().numpy())
    return np.concatenate(reg), np.concatenate(cls), np.concatenate(gate)


def fp32_eval_mode() -> None:
    """Reported metrics are computed in full fp32, as the deployed (LiteRT fp32) model runs: autocast off at the call
    site and TF32 off (on Ampere GPUs PyTorch would otherwise run fp32 convolutions/matmuls in TF32). Training and
    the per-epoch validation used for model selection stay in bf16 mixed precision."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def final_scores(model, fr, va, te, stats, dct, device, k):
    """Validation and test scores of the selected model in fp32 (see fp32_eval_mode)."""
    fp32_eval_mode()
    pv, _, _ = predict(model, fr, va, stats, dct, device, False)
    out = {"val": M.regression(fr.y[va], pv), "test": None, "eval_precision": "fp32, TF32 off"}
    pred = None
    if len(te):
        pt, ct, gt = predict(model, fr, te, stats, dct, device, False)
        out["test"] = {**M.regression(fr.y[te], pt), **M.classification(fr.c[te], ct, k)}
        out.update(gate_mean=float(gt.mean()), gate_sd=float(gt.std()))
        pred = pd.DataFrame({"name": fr.m["name"].to_numpy()[te], "station": fr.m["station"].to_numpy()[te],
                             "y": fr.y[te], "pred": pt, "cls": fr.c[te], "cls_pred": ct, "gate": gt})
    return out, pred


def main(argv=None):
    """Train one run, then apply the convergence rule (aq.convergence): a run that kept epoch <= 3 after early
    stopping is retrained once with seed 43 (also when the finished run is only requested again)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    rc = train(argv)
    a = parse(argv)
    mpath = os.path.join(a.out, run_id(a), "metrics.json")
    if rc == 0 and a.seed != convergence.RETRY_SEED and os.path.exists(mpath):
        res = json.load(open(mpath))
        if not convergence.converged(res):
            print(f"[convergence] {run_id(a)} kept epoch {res['best_epoch']} after early stopping: not converged; "
                  f"retraining once with seed {convergence.RETRY_SEED} (aq.convergence)", flush=True)
            return train([*argv, "--seed", str(convergence.RETRY_SEED)])
    return rc


def train(argv):
    a = parse(argv)
    rid = run_id(a)
    out = os.path.join(a.out, rid)
    os.makedirs(out, exist_ok=True)
    run_lock = open(os.path.join(out, "run.lock"), "a")  # held until this process exits
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[busy] {rid} is being trained by another process")
        return 3
    check_identity(out, a)
    mpath = os.path.join(out, "metrics.json")
    if os.path.exists(mpath):
        try:
            json.load(open(mpath))
            print(f"[skip] {rid} already complete")
            return 0
        except (ValueError, OSError):  # unreadable (e.g. power loss): not complete, evaluate again
            os.remove(mpath)
    if a.backbone is None and a.dct:
        raise ValueError("DCT needs an image")
    device = torch.device("cuda")
    amp = not a.no_amp
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    # benchmark mode cancels the channels_last speed-up on this GPU (measured: 161 vs 296 img/s at batch 16)
    torch.backends.cudnn.benchmark = False

    fr = Frames(a.dataset, a.target, a.scheme, a.fold)
    tr, va, te = fr.indices("train"), fr.indices("val"), fr.indices("test")
    stats = fr.weather_stats()
    dct = np.load(os.path.join(a.dataset, paths.CACHE, "dct_2024.npy"), mmap_mode="r") if a.dct else None
    if dct is not None and dct.shape != (len(fr.m), 1024):
        raise SystemExit(f"dct cache shape {dct.shape} does not fit {len(fr.m)} manifest rows")
    k = N_CLASSES[a.target]
    if a.sampler == "undersample":  # one fixed balanced subset of the training fold
        rng0 = np.random.default_rng(a.seed)
        n_min = np.bincount(fr.c[tr], minlength=k).min()
        if n_min == 0:
            raise SystemExit(f"undersample: a class has no training frames in {a.scheme}/{a.fold}")
        tr = np.sort(np.concatenate([rng0.choice(tr[fr.c[tr] == j], n_min, replace=False) for j in range(k)]))
    counts = np.bincount(fr.c[tr], minlength=k)
    class_weight = torch.tensor(len(tr) / (k * np.maximum(counts, 1)), dtype=torch.float32, device=device)

    cfg = {**vars(a), "run_id": rid, "code_version": paths.code_version(), "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
           "train_class_counts": counts.tolist(), "weather_stats": stats, "n_classes": k,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    atomic_json(os.path.join(out, "config.json"), cfg)

    # channels_last: same arithmetic, ~1.7x faster on this GPU (images from aq.data are already NHWC-strided)
    model = AQNet(a.backbone, a.weather, a.dct, k).to(device).to(memory_format=torch.channels_last)
    crit = HybridLoss(0.6, a.cls_loss, class_weight if a.cls_loss == "weighted_ce" else None).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5, min_lr=1e-6)
    gen = torch.Generator().manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    state = {"epoch": 0, "best_rmse": float("inf"), "best_epoch": 0, "bad": 0, "history": []}

    last, best_path = os.path.join(out, "last.pt"), os.path.join(out, "best.pt")
    if os.path.exists(last):  # resume after a crash or reboot
        # map to CPU: RNG states must stay CPU ByteTensors; load_state_dict copies weights/optimizer state to the GPU
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"]); rng.bit_generator.state = ck["rng"]; state = ck["state"]
        torch.set_rng_state(ck["torch_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"])
        if os.path.exists(best_path):  # best.pt may be one epoch newer than last.pt after a crash between saves
            bk = torch.load(best_path, map_location="cpu", weights_only=False)
            if bk["val_rmse"] < state["best_rmse"]:  # that epoch improved: same state as an uninterrupted run
                state.update(best_rmse=bk["val_rmse"], best_epoch=bk["epoch"], bad=0)
        print(f"[resume] {rid} from epoch {state['epoch']}")

    while state["epoch"] < a.max_epochs and state["bad"] < a.patience:
        t0 = time.time()
        model.train()
        order = epoch_order(fr, tr, a.sampler, rng)
        n_batches = len(order) // a.batch
        tot = {"loss": 0.0, "reg": 0.0, "cls": 0.0}
        for bi in range(n_batches):
            b = order[bi * a.batch:(bi + 1) * a.batch]
            img = train_images(fr, b, device, gen) if a.backbone else None
            w = torch.from_numpy(fr.weather(b, stats)).to(device) if a.weather else None
            d = torch.from_numpy(np.asarray(dct[np.sort(b)])[np.argsort(np.argsort(b))]).to(device) if a.dct else None
            y = torch.from_numpy(fr.y[b]).to(device)
            c = torch.from_numpy(fr.c[b]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                r, logits, _ = model(img, w, d)
            loss, lr_, lc_ = crit(r.float(), y, logits.float(), c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot["loss"] += loss.item(); tot["reg"] += lr_.item(); tot["cls"] += lc_.item()
        pv, _, _ = predict(model, fr, va, stats, dct, device, amp)
        val = M.regression(fr.y[va], pv)
        sched.step(val["rmse"])
        state["epoch"] += 1
        improved = val["rmse"] < state["best_rmse"]
        if improved:
            state.update(best_rmse=val["rmse"], best_epoch=state["epoch"], bad=0)
            best_ck = {"epoch": state["epoch"], "val_rmse": val["rmse"], "model": model.state_dict()}
            atomic_write(best_path, lambda f: torch.save(best_ck, f))
        else:
            state["bad"] += 1
        row = {"epoch": state["epoch"], **{f"train_{k_}": v / max(n_batches, 1) for k_, v in tot.items()},
               "val_rmse": val["rmse"], "val_r2": val["r2"], "lr": opt.param_groups[0]["lr"],
               "seconds": round(time.time() - t0, 1), "improved": improved}
        state["history"].append(row)
        last_ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                   "gen": gen.get_state(), "rng": rng.bit_generator.state, "state": state,
                   "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}
        atomic_write(last, lambda f: torch.save(last_ck, f))
        print(f"{rid} ep {state['epoch']:02d} val_rmse {val['rmse']:.3f} r2 {val['r2']:.3f} "
              f"{'*' if improved else ' '} {row['seconds']}s", flush=True)

    pd.DataFrame(state["history"]).to_csv(os.path.join(out, "history.csv"), index=False)
    bk = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(bk["model"])
    scores, pred = final_scores(model, fr, va, te, stats, dct, device, k)  # out-of-year runs: no 2024 test rows
    res = {"run_id": rid, "best_epoch": int(bk["epoch"]), "epochs_run": state["epoch"],
           "stopped_early": state["bad"] >= a.patience, **scores,
           "seconds_total": float(sum(h["seconds"] for h in state["history"]))}
    if pred is not None:
        pred.to_csv(os.path.join(out, "predictions_test.csv"), index=False)
    atomic_json(os.path.join(out, "metrics.json"), res)
    if os.path.exists(last):
        os.remove(last)
    t = res["test"]
    summary = f"test rmse {t['rmse']:.3f} r2 {t['r2']:.3f} acc {t['accuracy']:.3f}" if t else "no test rows"
    print(f"[done] {rid} {summary} best_ep {res['best_epoch']} / {res['epochs_run']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
