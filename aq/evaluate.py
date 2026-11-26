"""Score out-of-year runs (scheme oyear, trained on 2024) on the 2025-10 .. 2026-11 frames (manifest tag 2025_26).

Test rows: frames without a quality flag that have the target label and all three weather inputs (the same rows for
image-only, weather-only and image+weather models; counts are reported). Classes use the same MOENV bands as 2024.
AQI is not scored: MOENV changed the AQI breakpoints on 2025-01-01, so the 2025-26 AQI values are on another scale
than the 2024 training labels.
Reported overall and per station, per camera (<station>_<layout>) and per month. Camera 041_old720 is the 2024 camera
(until 2026-02-11), so it separates "new year" from "new camera".
Output: <run>/oyear_test/metrics.json and predictions.csv (atomic writes).

Usage: python -m aq.evaluate --run results/runs/<run_id>
       python -m aq.evaluate --all          # every finished oyear run under results/runs without oyear_test/
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from . import WEATHER_COLS, paths
from . import metrics as M
from .labels import N_CLASSES, to_class
from .model import AQNet
from .train import atomic_json, atomic_write, fp32_eval_mode, predict

TAG = "2025_26"


class TestFrames:
    """The 2025-26 frames in the interface aq.train.predict uses (img224, weather())."""

    def __init__(self, data_root: str, target: str):
        self.m = pd.read_csv(os.path.join(data_root, paths.MANIFEST[TAG]), dtype={"station": str})
        meta = json.load(open(os.path.join(data_root, paths.CACHE, f"frames_{TAG}.json")))
        if meta["names"] != self.m["name"].tolist():
            raise ValueError("cache row order does not match the 2025-26 manifest")
        self.img224 = np.load(os.path.join(data_root, paths.CACHE, f"frames224_{TAG}.npy"), mmap_mode="r")
        if self.img224.shape != (len(self.m), 224, 224, 3):
            raise ValueError(f"cache shape {self.img224.shape} does not fit {len(self.m)} manifest rows")
        self.y = self.m[target].to_numpy(dtype=np.float32)
        self.weather_raw = self.m[list(WEATHER_COLS)].to_numpy(dtype=np.float32)
        flagged = self.m["flag"].fillna("").astype(str) != ""
        self.counts = {"frames": int(len(self.m)), "flagged": int(flagged.sum()),
                       "no_label": int(np.isnan(self.y).sum()),
                       "no_weather": int(np.isnan(self.weather_raw).any(1).sum())}
        self.idx = np.flatnonzero(~flagged.to_numpy() & ~np.isnan(self.y) & ~np.isnan(self.weather_raw).any(1))
        self.counts["scored"] = int(len(self.idx))
        self.c = np.full(len(self.m), -1, dtype=np.int64)
        self.c[self.idx] = to_class(target, self.y[self.idx])

    def weather(self, idx, stats) -> np.ndarray:  # same standardisation as aq.data.Frames.weather
        return ((self.weather_raw[idx] - np.asarray(stats["mean"], np.float32)) / np.asarray(stats["std"], np.float32))


def scores(y, p, c, q, k) -> dict:
    return {"n": int(len(y)), **M.regression(y, p), **M.classification(c, q, k)}


def evaluate(run: str, data_root: str, device, out_dir: str = None, any_scheme: bool = False) -> dict:
    cfg = json.load(open(os.path.join(run, "config.json")))
    out_dir = out_dir or os.path.join(run, "oyear_test")
    if cfg["scheme"] != "oyear" and not any_scheme:
        raise SystemExit(f"{cfg['run_id']}: scheme {cfg['scheme']}, not oyear")
    if cfg["target"] == "aqi":
        res = {"run_id": cfg["run_id"], "skipped": "AQI scale changed on 2025-01-01; 2025-26 AQI not comparable"}
        os.makedirs(out_dir, exist_ok=True)
        atomic_json(os.path.join(out_dir, "metrics.json"), res)
        return res
    if cfg["dct"]:
        raise SystemExit("DCT runs need a 2025-26 DCT cache (python -m aq.cache --tag 2025_26 --dct)")
    fr = TestFrames(data_root, cfg["target"])
    k = N_CLASSES[cfg["target"]]
    net = AQNet(cfg["backbone"], cfg["weather"], cfg["dct"], cfg["n_classes"], pretrained=False).to(device)
    net = net.to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=device, weights_only=False)["model"])
    idx = fr.idx
    fp32_eval_mode()  # reported metrics in fp32 like the deployed model (aq.train.fp32_eval_mode)
    p, q, g = predict(net, fr, idx, cfg["weather_stats"], None, device, False)
    rows = fr.m.iloc[idx]
    pred = pd.DataFrame({"name": rows["name"].to_numpy(), "station": rows["station"].to_numpy(),
                         "camera": rows["camera"].to_numpy(), "timestamp": rows["timestamp"].to_numpy(),
                         "y": fr.y[idx], "pred": p, "cls": fr.c[idx], "cls_pred": q, "gate": g})
    res = {"run_id": cfg["run_id"], "target": cfg["target"], "test_set": TAG, "counts": fr.counts,
           "overall": scores(pred["y"], pred["pred"], pred["cls"], pred["cls_pred"], k)}
    month = pred["timestamp"].str[:7]
    for name, key in (("station", pred["station"]), ("camera", pred["camera"]), ("month", month)):
        res[f"by_{name}"] = {str(v): scores(g_["y"], g_["pred"], g_["cls"], g_["cls_pred"], k)
                             for v, g_ in pred.groupby(key)}
    os.makedirs(out_dir, exist_ok=True)
    atomic_write(os.path.join(out_dir, "predictions.csv"), lambda f: f.write(pred.to_csv(index=False).encode()))
    atomic_json(os.path.join(out_dir, "metrics.json"), res)
    o = res["overall"]
    print(f"[oyear] {cfg['run_id']} n {o['n']} rmse {o['rmse']:.3f} r2 {o['r2']:.3f} acc {o['accuracy']:.3f}",
          flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="a run directory (scheme oyear)")
    ap.add_argument("--all", action="store_true", help="every finished oyear run without oyear_test/metrics.json")
    ap.add_argument("--data", default=paths.data())
    ap.add_argument("--out", default=None, help="output dir (default <run>/oyear_test); only with --run")
    ap.add_argument("--any-scheme", action="store_true", help="pipeline smoke test on a non-oyear run (with --out)")
    a = ap.parse_args()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False  # as in training (channels_last speed on this GPU)
    if a.run:
        if a.any_scheme and not a.out:
            raise SystemExit("--any-scheme needs --out (never write smoke-test numbers into a run directory)")
        evaluate(a.run, a.data, device, a.out, a.any_scheme)
        return 0
    if not a.all:
        raise SystemExit("give --run or --all")
    for cfg_path in sorted(glob.glob(paths.results("runs", "*", "config.json"))):
        run = os.path.dirname(cfg_path)
        cfg = json.load(open(cfg_path))
        done = os.path.exists(os.path.join(run, "oyear_test", "metrics.json"))
        if cfg.get("scheme") == "oyear" and os.path.exists(os.path.join(run, "metrics.json")) and not done:
            evaluate(run, a.data, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
