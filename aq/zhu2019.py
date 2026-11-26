"""Reimplementation of Zhu, Zhao, Ni, Zhang, "Image and spectrum based deep feature analysis for particle matter
estimation with weather information", ICIP 2019
(doi 10.1109/ICIP.2019.8803713), the "ResNet-50 with weather fusion" prior method, on our splits.

Paper (Sect. 2): (1) 470/580/680 nm spectrum images reconstructed from RGB with its ref. [10]; (2) frozen ImageNet
ResNet-50 features (no training): low-level = output of res2a_branch2a (first conv of the first stage-2 bottleneck,
flattened), high-level = 2048-d global average pool; Relief selects the top 2048 low-level features; (3) one linear
SVM regression per feature set (coarse); (4) an ensemble of regression trees on the coarse outputs + humidity, wind
speed, temperature (fine).
Our choices where the paper is silent or the step is not reproducible (stated in the paper):
  - spectrum step omitted (its ref. [10] is a separate method): 2 feature sets (RGB low, RGB high) instead of 4;
  - ResNet-50 = torchvision's original ImageNet weights (timm `resnet50.tv_in1k`); input = our 224x224 eval frames;
    low-level map 64x56x56 = 200,704 features (55x55 in the paper's MATLAB network);
  - RReliefF (k = 10 nearest neighbours, Robnik-Sikonja & Kononenko 1997; Euclidean neighbours) on the training
    rows of each fold among a fixed random subset of 3000 frames (memory), features scaled to [0, 1] on those rows;
  - coarse model sklearn LinearSVR (features standardised); its predictions for the training rows that feed the fine
    model are cross-fitted (5 folds) so the fine model never sees in-sample coarse outputs;
  - fine model: gradient-boosted regression trees (sklearn, 100 trees, the MATLAB default ensemble type is LSBoost);
  - classes = class of the predicted value (as for the other baselines).
Outputs: results/baselines/<target>__zhu2019__<scheme>__<fold>/ (same format as aq.baselines).

Usage: python -m aq.zhu2019 features            # once: GPU feature extraction for the 2024 frames
       python -m aq.zhu2019 fit --scheme month6 [--targets pm25 pm10 aqi]
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from . import WEATHER_COLS, paths
from .baselines import evaluate as save_result
from .data import _normalise
from .labels import to_class

TAG = "2024"
N_LOW = 64 * 56 * 56
SUBSET = 3000          # rows whose full low-level features are kept for Relief (random over the dataset, seed 0)
K_SELECT = 2048


def feat_paths():
    d = paths.data(paths.CACHE)
    return (os.path.join(d, f"zhu_low_{TAG}.npy"), os.path.join(d, f"zhu_high_{TAG}.npy"),
            os.path.join(d, f"zhu_subset_{TAG}.npz"))


def extract():
    """Low-level features feature-major (N_LOW, N) float16 so per-fold column selection reads only 2048 rows;
    high-level (N, 2048) float32; full low-level vectors of a fixed random subset for Relief."""
    import timm
    m = pd.read_csv(paths.data(paths.MANIFEST[TAG]), dtype={"station": str})
    img = np.load(paths.data(paths.CACHE, f"frames224_{TAG}.npy"), mmap_mode="r")
    n = len(m)
    low_p, high_p, sub_p = feat_paths()
    dev = torch.device("cuda")
    net = timm.create_model("resnet50.tv_in1k", pretrained=True).eval().to(dev)
    store = {}
    hook = net.layer1[0].conv1.register_forward_hook(lambda mod, i, o: store.__setitem__("low", o))
    low = np.lib.format.open_memmap(low_p + ".tmp.npy", mode="w+", dtype=np.float16, shape=(N_LOW, n))
    high = np.zeros((n, 2048), np.float32)
    sub_idx = np.sort(np.random.default_rng(0).choice(n, min(SUBSET, n), replace=False))
    sub = np.zeros((len(sub_idx), N_LOW), np.float16)
    pos = {int(r): j for j, r in enumerate(sub_idx)}
    bs = 256
    with torch.no_grad():
        for s in range(0, n, bs):
            x = _normalise(torch.from_numpy(np.ascontiguousarray(img[s:s + bs])).to(dev))
            h = net.forward_head(net.forward_features(x), pre_logits=True)
            lo = store["low"].reshape(len(x), -1).half().cpu().numpy()
            assert lo.shape[1] == N_LOW
            low[:, s:s + len(x)] = lo.T
            high[s:s + len(x)] = h.float().cpu().numpy()
            for r in range(s, s + len(x)):
                if r in pos:
                    sub[pos[r]] = lo[r - s]
            print(f"  zhu features {min(s + bs, n)}/{n}", flush=True)
    hook.remove()
    low.flush()
    del low
    os.replace(low_p + ".tmp.npy", low_p)
    np.save(high_p, high)
    np.savez(sub_p, idx=sub_idx, low=sub)
    print("wrote", low_p, high_p, sub_p)


def rrelieff(x: np.ndarray, y: np.ndarray, dev, k: int = 10, chunk: int = 25000) -> np.ndarray:
    """RReliefF feature weights for regression (Robnik-Sikonja & Kononenko 1997). x (n, features) already scaled to
    [0, 1]; processed in feature chunks on the GPU (squared Euclidean distances accumulated over chunks)."""
    n, f = x.shape
    d2 = torch.zeros(n, n, device=dev)
    for s in range(0, f, chunk):
        xc = torch.from_numpy(x[:, s:s + chunk].astype(np.float32)).to(dev)
        d2 += torch.cdist(xc, xc) ** 2
        del xc
    d2.fill_diagonal_(float("inf"))
    nn = d2.topk(k, largest=False).indices                       # (n, k) nearest neighbours
    yt = torch.from_numpy(y.astype(np.float32)).to(dev)
    dy = (yt[:, None] - yt[nn]).abs() / (yt.max() - yt.min()).clamp_min(1e-12)
    n_dc = dy.sum() / (n * k)
    out = np.zeros(f, np.float32)
    for s in range(0, f, chunk):
        xc = torch.from_numpy(x[:, s:s + chunk].astype(np.float32)).to(dev)
        n_da = torch.zeros(xc.shape[1], device=dev)
        n_dcda = torch.zeros(xc.shape[1], device=dev)
        for j in range(k):
            da = (xc - xc[nn[:, j]]).abs()
            n_da += da.sum(0) / (n * k)
            n_dcda += (dy[:, j:j + 1] * da).sum(0) / (n * k)
        out[s:s + chunk] = (n_dcda / n_dc - (n_da - n_dcda) / (1 - n_dc)).cpu().numpy()
        del xc
    return out


def fit(scheme: str, targets, out_root: str):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVR
    m = pd.read_csv(paths.data(paths.MANIFEST[TAG]), dtype={"station": str})
    roles = pd.read_csv(paths.data(paths.SPLITS, f"{scheme}.csv"), keep_default_na=False)
    assert roles["name"].tolist() == m["name"].tolist()
    low_p, high_p, sub_p = feat_paths()
    low = np.load(low_p, mmap_mode="r")
    high = np.load(high_p)
    sub = np.load(sub_p)
    sub_idx, sub_low = sub["idx"], sub["low"]
    w = m[list(WEATHER_COLS)].to_numpy(np.float32)
    dev = torch.device("cuda")
    for target in targets:
        y = m[target].to_numpy(float)
        c = to_class(target, y)
        for fold in [f for f in roles.columns if f != "name"]:
            r = roles[fold].to_numpy()
            tr, te = (np.flatnonzero((r == k) & ~np.isnan(y)) for k in ("train", "test"))
            if len(te) == 0:
                continue
            # Relief on the subset rows that are training rows of this fold (no test or validation rows)
            in_tr = np.isin(sub_idx, tr)
            xs = sub_low[in_tr].astype(np.float32)
            lo, hi = xs.min(0), xs.max(0)
            xs = (xs - lo) / np.maximum(hi - lo, 1e-6)
            wts = rrelieff(xs, y[sub_idx[in_tr]], dev)
            sel = np.sort(np.argsort(-wts)[:K_SELECT])
            del xs
            torch.cuda.empty_cache()
            x_low = np.asarray(low[sel]).T.astype(np.float32)      # (N, 2048)
            sets = {"low": x_low, "high": high}
            coarse_tr, coarse_te = [], []
            for name, x in sets.items():
                mk = lambda: make_pipeline(StandardScaler(), LinearSVR(C=1.0, max_iter=5000, random_state=0))
                oof = np.zeros(len(tr))
                for a, b in KFold(5, shuffle=True, random_state=0).split(tr):
                    oof[b] = mk().fit(x[tr[a]], y[tr[a]]).predict(x[tr[b]])
                coarse_tr.append(oof)
                coarse_te.append(mk().fit(x[tr], y[tr]).predict(x[te]))
            f_tr = np.column_stack([*coarse_tr, w[tr]])
            f_te = np.column_stack([*coarse_te, w[te]])
            gbr = GradientBoostingRegressor(n_estimators=100, random_state=0).fit(f_tr, y[tr])
            pred = np.full(len(y), np.nan)
            pred[te] = gbr.predict(f_te)
            res = save_result("zhu2019", target, scheme, fold, m, y, c, te, pred,
                              {"relief_rows": int(in_tr.sum()), "coarse": "LinearSVR x2 (RGB low, RGB high)",
                               "fine": "GradientBoostingRegressor(100) on coarse + weather",
                               "spectrum": "omitted"}, out_root)
            print(f"{res['run_id']:45s} rmse {res['test']['rmse']:7.3f} r2 {res['test']['r2']:6.3f} "
                  f"(relief rows {int(in_tr.sum())})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "fit"])
    ap.add_argument("--scheme", default="month6")
    ap.add_argument("--targets", nargs="+", default=["pm25", "pm10", "aqi"])
    ap.add_argument("--out", default=paths.results("baselines"))
    a = ap.parse_args()
    if a.cmd == "features":
        extract()
    else:
        fit(a.scheme, a.targets, a.out)


if __name__ == "__main__":
    main()
