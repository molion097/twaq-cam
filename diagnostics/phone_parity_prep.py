"""Prepare a phone parity set: N frames as JPEG + exact model-input tensors + desktop PyTorch reference outputs.

Writes <out>/batch/<set>/frames.csv (name, humidity, temperature, wind_speed), images/<name>, tensors/<name>.f32
(3x224x224 float32 little-endian, the exact tensor the PyTorch model sees: aq.cache 224 row + ImageNet normalisation),
and <out>/ref/<set>__pytorch.csv (value and logits from the trained PyTorch model in fp32 on the GPU, TF32 off).
The desktop LiteRT reference is added by phone_parity_litert.py (env `aq-export`).

Usage: python diagnostics/phone_parity_prep.py --run results/runs/<run_id> --set v50 --n 50 [--role val]
For out-of-year models (trained on all 2024 but December) use --role val: December 2024 frames need no crop, so the
app's JPEG path is tested without a crop; parity is about numeric agreement, not accuracy.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aq import WEATHER_COLS, paths  # noqa: E402
from aq.data import Frames, _normalise  # noqa: E402
from aq.model import AQNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", default="v50")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default=paths.results("phone"))
    ap.add_argument("--role", default="test", choices=["test", "val"],
                    help="rows to sample: val for oyear models (no 2024 test rows; Dec 2024 was never trained on)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    fr = Frames(paths.data(), cfg["target"], cfg["scheme"], cfg["fold"])
    te = fr.indices(a.role)
    idx = np.sort(np.random.default_rng(20261122).choice(te, a.n, replace=False))
    d = os.path.join(a.out, "batch", a.set)
    for sub in ("images", "tensors"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    os.makedirs(os.path.join(a.out, "ref"), exist_ok=True)
    rows = fr.m.iloc[idx]
    rows[["name", *WEATHER_COLS]].to_csv(os.path.join(d, "frames.csv"), index=False)
    x = _normalise(torch.from_numpy(np.ascontiguousarray(fr.img224[idx]))).contiguous()  # (n,3,224,224)
    for i, (_, r) in enumerate(rows.iterrows()):
        shutil.copyfile(paths.data(r["rel_path"]), os.path.join(d, "images", r["name"]))
        x[i].numpy().astype("<f4").tofile(os.path.join(d, "tensors", r["name"] + ".f32"))
    # PyTorch reference (fp32, GPU), same weather standardisation as the run
    dev = torch.device("cuda")
    from aq.train import fp32_eval_mode
    fp32_eval_mode()  # true fp32 reference (TF32 off), like the reported metrics and the LiteRT fp32 model
    net = AQNet(cfg["backbone"], cfg["weather"], cfg["dct"], cfg["n_classes"], pretrained=False).to(dev).eval()
    net.load_state_dict(torch.load(os.path.join(a.run, "best.pt"), map_location=dev, weights_only=False)["model"])
    w = torch.from_numpy(fr.weather(idx, cfg["weather_stats"])).to(dev)
    with torch.no_grad():
        reg, cls, _ = net(x.to(dev), w, None)
    out = pd.DataFrame({"name": rows["name"].to_numpy(), "value": reg.cpu().numpy(), "y": fr.y[idx]})
    for k in range(cls.shape[1]):
        out[f"logit{k}"] = cls[:, k].cpu().numpy()
    out.to_csv(os.path.join(a.out, "ref", f"{a.set}__pytorch.csv"), index=False)
    print(f"{a.n} frames -> {d}; PyTorch reference -> ref/{a.set}__pytorch.csv")


if __name__ == "__main__":
    main()
