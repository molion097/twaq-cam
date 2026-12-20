"""PE-PM2.5 (Fang, Li, Yuan, Chen, IEEE Sensors J. 24(4):4677-4693, 2024, doi 10.1109/JSEN.2023.3343080) retrained
on our splits as a prior-method comparison, using the authors' code (github.com/lizhangray/PE-PM2.5 @52e7552,
"free for academic/research purpose", no licence file: used for experiments only, never copied into this repository).
Clone that commit into external/PE-PM2.5 (git clone https://github.com/lizhangray/PE-PM2.5 external/PE-PM2.5 &&
git -C external/PE-PM2.5 checkout 52e7552; external/ is not tracked) or set PEPM25_DIR to a checkout.

Unchanged from the authors' code: the model PM_Pie_Net(Body='resnet18', DS_type='DIS', pretrained=True) (RGB
branch + prior branch on the dark channel (15x15) and inverted saturation map, SE fusion); input = PIL image resized
to 256x256 with torchvision Resize (bilinear), ToTensor without mean/std normalisation, random horizontal flip for
training; targets min-max scaled with the training set; LDS label-distribution weights (lds_weights_bin, bin width 10,
clip 90, kernel size 5, sigma 2: their "data imbalance learning" setting) with weighted_mse_loss; Adam lr 1e-4,
per-step cosine decay over 150 epochs, batch 16; validation every 5 epochs, a checkpoint only when RMSE and MAE both
improve, stop after more than 10 validations without one; predictions clamped to [0, 1] and rescaled; seed 1029.
Changed: model selection uses OUR validation rows (their script validates and selects on the test loader); the
priors are computed once per frame and cached (flip-equivariant: odd window, so flipping the cached maps equals
recomputing them on the flipped image); cudnn non-deterministic (theirs disables cudnn); classes = class of the
predicted value.
Output: results/runs/<target>__pepm25__<scheme>__<fold>/ (config.json, history.csv, predictions_test.csv, metrics.json).

Usage: python -m aq.pe_pm25 cache                      # once (CPU): resized RGB + DIS prior caches for the 2024 frames
       python -m aq.pe_pm25 --target pm25 --scheme month6 --fold fold1
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from . import metrics as M
from . import paths
from .labels import N_CLASSES, to_class
from .train import atomic_json, atomic_write

TAG = "2024"
EPOCHS, BATCH, LR, SEED = 150, 16, 1e-4, 1029
PEPM25_DIR = os.environ.get("PEPM25_DIR") or os.path.join(paths.REPO, "external", "PE-PM2.5")


def _authors():
    if not os.path.isdir(os.path.join(PEPM25_DIR, "models")):
        raise SystemExit(f"PE-PM2.5 code not found at {PEPM25_DIR} (set PEPM25_DIR)")
    sys.path.insert(0, PEPM25_DIR)
    # their model files import thop and torchsummary only for profiling printouts (used in __main__ blocks): stub them
    # instead of installing extra packages; the authors' code itself is not modified
    import types
    for name, attr in (("thop", "profile"), ("torchsummary", "summary")):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            setattr(mod, attr, lambda *a, **k: None)
            sys.modules[name] = mod
    # DIR/PM_utils imports their plotting module (matplotlib) for optional histogram plots that lds_weights_bin does
    # not call: stub it as well
    if "figs.plots" not in sys.modules:
        figs, plots = types.ModuleType("figs"), types.ModuleType("figs.plots")
        figs.plots = plots
        sys.modules["figs"], sys.modules["figs.plots"] = figs, plots
    from DIR.loss import weighted_mse_loss
    from DIR.PM_utils import lds_weights_bin
    from models.PM_Dual_Net import PM_Pie_Net
    from utils.dcp import DarkChannel, SaturationMap
    return PM_Pie_Net, weighted_mse_loss, lds_weights_bin, DarkChannel, SaturationMap


def cache_paths():
    d = paths.data(paths.CACHE)
    return os.path.join(d, f"pepm25_rgb256_{TAG}.npy"), os.path.join(d, f"pepm25_dis256_{TAG}.npy")


def _one(path):
    from PIL import Image, ImageOps
    import torchvision.transforms as tfs
    _, _, _, DarkChannel, SaturationMap = _authors()
    with Image.open(path) as im:
        im = tfs.Resize((256, 256))(im.convert("RGB"))
    dc = np.asarray(DarkChannel(im, win=15))
    ism = np.asarray(ImageOps.invert(SaturationMap(im)))
    return np.asarray(im), np.stack([dc, ism])


def build_cache(workers=2):
    m = pd.read_csv(paths.data(paths.MANIFEST[TAG]), dtype={"station": str})
    rgb_p, dis_p = cache_paths()
    rgb = np.lib.format.open_memmap(rgb_p + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(len(m), 256, 256, 3))
    dis = np.lib.format.open_memmap(dis_p + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(len(m), 2, 256, 256))
    with Pool(workers) as pool:
        for i, (a, b) in enumerate(pool.imap(_one, [paths.data(p) for p in m["rel_path"]], chunksize=32)):
            rgb[i], dis[i] = a, b
            if (i + 1) % 2000 == 0:
                print(f"  pepm25 cache {i + 1}/{len(m)}", flush=True)
    rgb.flush(); dis.flush()
    del rgb, dis
    os.replace(rgb_p + ".tmp.npy", rgb_p)
    os.replace(dis_p + ".tmp.npy", dis_p)
    json.dump({"names": m["name"].tolist()}, open(os.path.join(paths.data(paths.CACHE), f"pepm25_{TAG}.json"), "w"))
    print("wrote", rgb_p, dis_p)


def batches(rgb, dis, idx, y01, w, device, train, rng):
    order = rng.permutation(idx) if train else idx
    for s in range(0, len(order) - (0 if not train else 0), BATCH):
        b = np.sort(order[s:s + BATCH])
        x = torch.from_numpy(np.ascontiguousarray(rgb[b])).to(device).permute(0, 3, 1, 2).float().div_(255)
        d = torch.from_numpy(np.ascontiguousarray(dis[b])).to(device).float().div_(255)
        if train:
            flip = torch.from_numpy(rng.random(len(b)) < 0.5).to(device)
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            d = torch.where(flip[:, None, None, None], d.flip(3), d)
        yield b, x, d, torch.from_numpy(y01[b]).float().to(device)[:, None], \
            (torch.from_numpy(w[b]).float().to(device)[:, None] if w is not None else None)


def predict01(net, rgb, dis, idx, device):
    net.eval()
    out = []
    with torch.no_grad():
        for b, x, d, _, _ in batches(rgb, dis, idx, np.zeros(len(rgb), np.float32), None, device, False, None):
            out.append(torch.clamp(net({"RGB": x, "DS": d})["PM"].mean(-1), 0, 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def run_id(target, scheme, fold, epochs=EPOCHS) -> str:
    return f"{target}__pepm25__{scheme}__{fold}" + ("" if epochs == EPOCHS else f"__epochs{epochs}")


def parse(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="pm25", choices=["pm25", "pm10", "aqi"])
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--out", default=paths.results("runs"))
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="cap for smoke tests only (run id gets a suffix)")
    return ap.parse_args(argv)


def train_fold(target, scheme, fold, out_root, epochs=EPOCHS):
    PM_Pie_Net, weighted_mse_loss, lds_weights_bin, _, _ = _authors()
    rid = run_id(target, scheme, fold, epochs)
    out = os.path.join(out_root, rid)
    if os.path.exists(os.path.join(out, "metrics.json")):
        print(f"[skip] {rid} already complete")
        return 0
    os.makedirs(out, exist_ok=True)
    m = pd.read_csv(paths.data(paths.MANIFEST[TAG]), dtype={"station": str})
    roles = pd.read_csv(paths.data(paths.SPLITS, f"{scheme}.csv"), keep_default_na=False)
    meta = json.load(open(os.path.join(paths.data(paths.CACHE), f"pepm25_{TAG}.json")))
    if roles["name"].tolist() != m["name"].tolist() or meta["names"] != m["name"].tolist():
        raise SystemExit("split or cache row order does not match the manifest")
    rgb_p, dis_p = cache_paths()
    rgb, dis = np.load(rgb_p, mmap_mode="r"), np.load(dis_p, mmap_mode="r")
    y = m[target].to_numpy(float)
    r = roles[fold].to_numpy()
    tr, va, te = (np.flatnonzero((r == k) & ~np.isnan(y)) for k in ("train", "val", "test"))
    lo, hi = float(y[tr].min()), float(y[tr].max())
    y01 = ((y - lo) / (hi - lo)).astype(np.float32)
    w = np.ones(len(y), np.float32)
    w[tr] = lds_weights_bin(y[tr], bin_width=10, clip=90, lds_kernel="gaussian", lds_ks=5, lds_sigma=2)
    torch.manual_seed(SEED); np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    net = PM_Pie_Net(Body="resnet18", DS_type="DIS", pretrained=True).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR, betas=(0.9, 0.999), eps=1e-8)
    steps = math.ceil(len(tr) / BATCH)
    T = EPOCHS * steps  # the cosine schedule always spans the authors' 150 epochs
    best = (float("inf"), float("inf"))
    bad, hist, best_path = 0, [], os.path.join(out, "best.pt")
    json.dump({"run_id": rid, "target": target, "scheme": scheme, "fold": fold, "method": "PE-PM2.5 (Fang et al. 2024)",
               "code": "lizhangray/PE-PM2.5@52e7552", "n_train": int(len(tr)), "n_val": int(len(va)),
               "n_test": int(len(te)), "y_min_train": lo, "y_max_train": hi}, open(os.path.join(out, "config.json"), "w"), indent=2)
    for epoch in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for i, (b, x, d, yt, wt) in enumerate(batches(rgb, dis, tr, y01, w, device, True, rng)):
            for g in opt.param_groups:
                g["lr"] = 0.5 * (1 + math.cos((epoch * steps + i + 1) * math.pi / T)) * LR
            loss = weighted_mse_loss(net({"RGB": x, "DS": d})["PM"], yt, weights=wt)
            loss.backward(); opt.step(); opt.zero_grad()
            tot += loss.item()
        row = {"epoch": epoch, "train_loss": tot / steps, "seconds": round(time.time() - t0, 1)}
        if epoch % 5 == 0:
            pv = predict01(net, rgb, dis, va, device) * (hi - lo) + lo
            v = M.regression(y[va], pv)
            row.update(val_rmse=v["rmse"], val_mae=v["mae"])
            bad += 1
            if v["rmse"] < best[0] and v["mae"] < best[1]:
                bad, best = 0, (v["rmse"], v["mae"])
                atomic_write(best_path, lambda f: torch.save({"epoch": epoch, "model": net.state_dict()}, f))
                row["saved"] = True
            print(f"{rid} ep {epoch:03d} val_rmse {v['rmse']:.3f} mae {v['mae']:.3f} {'*' if row.get('saved') else ' '} "
                  f"{row['seconds']}s", flush=True)
        hist.append(row)
        if bad > 10:
            break
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    ck = torch.load(best_path, map_location=device, weights_only=False)
    net.load_state_dict(ck["model"])
    pt = predict01(net, rgb, dis, te, device) * (hi - lo) + lo
    k = N_CLASSES[target]
    c, q = to_class(target, y[te]), to_class(target, pt)
    pd.DataFrame({"name": m["name"].to_numpy()[te], "station": m["station"].to_numpy()[te], "y": y[te], "pred": pt,
                  "cls": c, "cls_pred": q}).to_csv(os.path.join(out, "predictions_test.csv"), index=False)
    res = {"run_id": rid, "best_epoch": int(ck["epoch"]), "epochs_run": len(hist),
           "val": {"rmse": best[0], "mae": best[1]}, "test": {**M.regression(y[te], pt), **M.classification(c, q, k)}}
    atomic_json(os.path.join(out, "metrics.json"), res)
    print(f"[done] {rid} test rmse {res['test']['rmse']:.3f} r2 {res['test']['r2']:.3f} best_ep {res['best_epoch']}", flush=True)
    return 0


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["cache"]:
        if {"-h", "--help"} & set(argv[1:]):
            print(__doc__)
            return 0
        build_cache()
        return 0
    a = parse(argv)
    return train_fold(a.target, a.scheme, a.fold, a.out, a.epochs)


if __name__ == "__main__":
    raise SystemExit(main())
