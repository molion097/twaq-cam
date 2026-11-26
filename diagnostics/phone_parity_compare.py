"""Compare phone outputs with the desktop references against the deployment-fidelity rule:
  tensor input, CPU: max |value diff| <= 0.01 vs desktop LiteRT;
  JPEG input, CPU:   99th-percentile |value diff| <= 0.5 and class agreement >= 99% vs desktop PyTorch.
Writes a JSON summary next to the phone outputs and prints a table. CPU-only parsing (no model runs).

Usage: python diagnostics/phone_parity_compare.py --phone-dir results/phone/out/<serial> --model <run_id> --set r50
"""
import argparse
import json
import os

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aq import paths  # noqa: E402



def classes(df):
    return df[[c for c in df.columns if c.startswith("logit")]].to_numpy().argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phone-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", default="r50")
    a = ap.parse_args()
    ref_dir = paths.results("phone", "ref")
    pt = pd.read_csv(os.path.join(ref_dir, f"{a.set}__pytorch.csv")).set_index("name")
    lt = pd.read_csv(os.path.join(ref_dir, f"{a.set}__litert_desktop.csv")).set_index("name")
    y = pt["y"]
    summary = {"model": a.model, "set": a.set,
               "desktop_litert_vs_pytorch_max_abs": float((lt["value"] - pt["value"]).abs().max())}
    prefix, suffix = f"{a.model}__", ".csv"
    for fname in sorted(os.listdir(a.phone_dir)):  # <model>__cpu__<set>__<tensor|jpeg-DECODER>.csv
        if not (fname.startswith(prefix) and fname.endswith(suffix)):
            continue
        parts = fname[len(prefix):-len(suffix)].split("__")
        if len(parts) != 3 or parts[1] != a.set:
            continue
        accel, inp = parts[0], parts[2]
        f = os.path.join(a.phone_dir, fname)
        if os.path.getsize(f) > 0:
            ph = pd.read_csv(f).set_index("name").loc[pt.index]
            ref = lt if inp.startswith("tensor") else pt
            d = (ph["value"] - ref["value"]).abs()
            agree = float((classes(ph) == classes(ref)).mean())
            err = ph["value"] - y
            s = {"n": int(len(ph)), "max_abs_diff": float(d.max()), "p99_abs_diff": float(np.percentile(d, 99)),
                 "mean_abs_diff": float(d.mean()), "class_agreement": agree,
                 "rmse_vs_truth": float(np.sqrt((err ** 2).mean())),
                 "rmse_ref_vs_truth": float(np.sqrt(((ref["value"] - y) ** 2).mean())),
                 "median_infer_ms": float(ph["infer_ms"].median()), "median_preprocess_ms": float(ph["preprocess_ms"].median())}
            if accel == "cpu" and inp == "tensor":
                s["fidelity_pass"] = s["max_abs_diff"] <= 0.01
            if accel == "cpu" and inp.startswith("jpeg"):
                s["fidelity_pass"] = s["p99_abs_diff"] <= 0.5 and agree >= 0.99
            summary[f"{accel}_{inp}"] = s
    log = os.path.join(a.phone_dir, "gate.log")
    if os.path.exists(log):
        summary["gate_log"] = [l.rstrip("\n") for l in open(log) if "\tlatency\t" in l or "\tstart\t" in l]
    json.dump(summary, open(os.path.join(a.phone_dir, f"parity_{a.model}_{a.set}.json"), "w"), indent=2)
    print(f"desktop LiteRT vs PyTorch max |diff| = {summary['desktop_litert_vs_pytorch_max_abs']:.2e}")
    print(f"{'job':24s} {'max|d|':>9s} {'p99|d|':>9s} {'cls agree':>9s} {'RMSE':>7s} {'ref RMSE':>8s} "
          f"{'infer ms':>8s} {'prep ms':>8s}  pass")
    for k, s in summary.items():
        if isinstance(s, dict):
            print(f"{k:24s} {s['max_abs_diff']:9.2e} {s['p99_abs_diff']:9.2e} {s['class_agreement']:9.3f} "
                  f"{s['rmse_vs_truth']:7.3f} {s['rmse_ref_vs_truth']:8.3f} {s['median_infer_ms']:8.2f} "
                  f"{s['median_preprocess_ms']:8.1f}  {s.get('fidelity_pass', '-')}")
    for l in summary.get("gate_log", []):
        print(l)


if __name__ == "__main__":
    main()
