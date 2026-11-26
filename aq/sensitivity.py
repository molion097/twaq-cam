"""Sensitivity of image+weather models to errors in the weather inputs (a user typing weather by hand, or a nearby
public source). Inference only: each run's best.pt on its own test rows, with the raw weather inputs perturbed before
the run's standardisation. Perturbation set fixed before any result:
  temperature +-1, +-2 degC; humidity +-5, +-10 %RH (clipped to 0-100); wind speed +-0.5, +-1 m/s (clipped at 0);
  combined (+2 degC, -10 %RH, +1 m/s) and (-2 degC, +10 %RH, -1 m/s); swapped temperature and humidity (inputs
  entered in the wrong order). Reported descriptively: per fold RMSE and its change from the unperturbed inputs.
Output: <out>/<run_id>.json

Usage: python -m aq.sensitivity --runs results/runs/pm25__s0+w__month6__fold1 ... [--out results/sensitivity]
"""
import argparse
import json
import os

import numpy as np
import torch

from . import WEATHER_COLS, convergence, paths
from . import metrics as M
from .data import Frames
from .model import AQNet
from .train import atomic_json, fp32_eval_mode, predict

I_HUM, I_TEMP, I_WIND = (WEATHER_COLS.index(c) for c in ("humidity", "temperature", "wind_speed"))
PERTURBATIONS = {
    "temp+1": {I_TEMP: 1.0}, "temp-1": {I_TEMP: -1.0}, "temp+2": {I_TEMP: 2.0}, "temp-2": {I_TEMP: -2.0},
    "hum+5": {I_HUM: 5.0}, "hum-5": {I_HUM: -5.0}, "hum+10": {I_HUM: 10.0}, "hum-10": {I_HUM: -10.0},
    "wind+0.5": {I_WIND: 0.5}, "wind-0.5": {I_WIND: -0.5}, "wind+1": {I_WIND: 1.0}, "wind-1": {I_WIND: -1.0},
    "combined_a": {I_TEMP: 2.0, I_HUM: -10.0, I_WIND: 1.0}, "combined_b": {I_TEMP: -2.0, I_HUM: 10.0, I_WIND: -1.0},
}


def perturbed(raw: np.ndarray, name: str) -> np.ndarray:
    w = raw.copy()
    if name == "swap_temp_hum":
        w[:, [I_TEMP, I_HUM]] = raw[:, [I_HUM, I_TEMP]]
        return w
    for i, delta in PERTURBATIONS[name].items():
        w[:, i] += delta
    w[:, I_HUM] = np.clip(w[:, I_HUM], 0, 100)
    w[:, I_WIND] = np.clip(w[:, I_WIND], 0, None)
    return w


def run_one(run: str, device) -> dict:
    resolved = convergence.resolve(run)  # a non-converged run is replaced by its retry (aq.convergence)
    if resolved is None:
        raise SystemExit(f"{run}: did not converge and its retry is not finished")
    run = resolved
    cfg = json.load(open(os.path.join(run, "config.json")))
    if not cfg["weather"]:
        raise SystemExit(f"{cfg['run_id']}: no weather input")
    fr = Frames(paths.data(), cfg["target"], cfg["scheme"], cfg["fold"])
    te = fr.indices("test")
    net = AQNet(cfg["backbone"], cfg["weather"], cfg["dct"], cfg["n_classes"], pretrained=False).to(device)
    net = net.to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=device, weights_only=False)["model"])
    dct = np.load(paths.data(paths.CACHE, "dct_2024.npy"), mmap_mode="r") if cfg["dct"] else None
    fp32_eval_mode()  # fp32 like the deployed model (aq.train.fp32_eval_mode)
    raw = fr.weather_raw.copy()
    out = {"run_id": cfg["run_id"], "n_test": int(len(te)), "results": {}}
    for name in ["none", *PERTURBATIONS, "swap_temp_hum"]:
        fr.weather_raw = raw if name == "none" else perturbed(raw, name)
        p, _, _ = predict(net, fr, te, cfg["weather_stats"], dct, device, False)
        out["results"][name] = M.regression(fr.y[te], p)
    fr.weather_raw = raw
    base = out["results"]["none"]["rmse"]
    for r in out["results"].values():
        r["rmse_change"] = r["rmse"] - base
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=paths.results("sensitivity"))
    a = ap.parse_args()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    os.makedirs(a.out, exist_ok=True)
    for run in a.runs:
        res = run_one(run, device)
        atomic_json(os.path.join(a.out, res["run_id"] + ".json"), res)
        r = res["results"]
        print(f"{res['run_id']}: rmse {r['none']['rmse']:.3f}; " + ", ".join(
            f"{k} {v['rmse_change']:+.3f}" for k, v in r.items() if k != "none"), flush=True)


if __name__ == "__main__":
    main()
