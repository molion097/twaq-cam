"""Accuracy of the exported (deployed) LiteRT model, run on the desktop CPU over the full out-of-year test set.

Env `aq-export` (environment-export.yml). The phone CPU reproduces desktop LiteRT on identical input tensors,
so the deployed model's accuracy is measured here: the same 2025-26 test rows and input tensors as aq.evaluate (the
aq.cache 224 row with ImageNet normalisation; weather standardised with the statistics in the model's JSON sidecar,
in the sidecar's input order). Writes <out>/metrics.json and predictions.csv, and compares them with the PyTorch fp32
predictions in <run>/oyear_test when they exist (maximum and 99th-percentile |value difference|, class agreement).

Usage: python diagnostics/litert_eval.py --run results/runs/<run_id> --model results/phone/models/<run_id>
           [--out <dir>] [--limit N]   # default out: <run>/oyear_test_litert; --limit for a pipeline smoke test
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from ai_edge_litert.interpreter import Interpreter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aq import WEATHER_COLS, paths  # noqa: E402
from aq.evaluate import TestFrames, scores  # noqa: E402
from aq.labels import N_CLASSES  # noqa: E402
from aq.train import atomic_json, atomic_write  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True, help="path prefix of <run_id>.tflite / .json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N test rows (smoke test)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    spec = json.load(open(a.model + ".json"))
    out = a.out or os.path.join(a.run, "oyear_test_litert")
    if a.limit and not a.out:
        raise SystemExit("--limit needs --out (never write smoke-test numbers into a run directory)")
    w_in = next(i for i in spec["inputs"] if i["name"] == "weather")
    cols = [WEATHER_COLS.index(c) for c in w_in["order"]]
    mean, std = np.asarray(w_in["mean"], np.float32), np.asarray(w_in["std"], np.float32)
    ws = cfg["weather_stats"]
    if list(w_in["order"]) != list(ws["order"]) or not (np.allclose(mean, ws["mean"]) and np.allclose(std, ws["std"])):
        raise SystemExit("the sidecar's weather order or statistics differ from the run's config")
    names = spec["tensor_names"]
    runner = Interpreter(model_path=a.model + ".tflite").get_signature_runner(spec["signature"])

    fr = TestFrames(paths.data(), cfg["target"])
    idx = fr.idx[: a.limit] if a.limit else fr.idx
    vals, cls = np.empty(len(idx), np.float32), np.empty(len(idx), np.int64)
    for j, i in enumerate(idx):
        img = np.asarray(fr.img224[i], dtype=np.float32)[None].transpose(0, 3, 1, 2) / 255.0
        x = ((img - MEAN) / STD).astype(np.float32)
        w = ((fr.weather_raw[i, cols] - mean) / std).astype(np.float32).reshape(1, 3)
        o = runner(**{names["image"]: x, names["weather"]: w})
        vals[j] = float(np.asarray(o[names["value"]]).reshape(-1)[0])
        cls[j] = int(np.argmax(np.asarray(o[names["class_logits"]]).reshape(-1)))
    rows = fr.m.iloc[idx]
    pred = pd.DataFrame({"name": rows["name"].to_numpy(), "station": rows["station"].to_numpy(),
                         "camera": rows["camera"].to_numpy(), "timestamp": rows["timestamp"].to_numpy(),
                         "y": fr.y[idx], "pred": vals, "cls": fr.c[idx], "cls_pred": cls})
    k = N_CLASSES[cfg["target"]]
    res = {"run_id": cfg["run_id"], "model": os.path.basename(a.model), "runtime": "LiteRT, desktop CPU",
           "n": int(len(idx)), "overall": scores(pred["y"], pred["pred"], pred["cls"], pred["cls_pred"], k)}
    for name, key in (("station", pred["station"]), ("camera", pred["camera"])):
        res[f"by_{name}"] = {str(v): scores(g["y"], g["pred"], g["cls"], g["cls_pred"], k) for v, g in pred.groupby(key)}
    ref_path = os.path.join(a.run, "oyear_test", "predictions.csv")
    if os.path.exists(ref_path):
        ref = pd.read_csv(ref_path).set_index("name").loc[pred["name"]]
        d = np.abs(pred["pred"].to_numpy() - ref["pred"].to_numpy())
        res["vs_pytorch_fp32"] = {"n": int(len(d)), "max_abs_diff": float(d.max()), "p99_abs_diff": float(np.quantile(d, 0.99)),
                                  "class_agreement": float(np.mean(pred["cls_pred"].to_numpy() == ref["cls_pred"].to_numpy())),
                                  "rmse_pytorch": float(np.sqrt(np.mean((ref["pred"] - ref["y"]) ** 2)))}
    os.makedirs(out, exist_ok=True)
    atomic_write(os.path.join(out, "predictions.csv"), lambda f: f.write(pred.to_csv(index=False).encode()))
    atomic_json(os.path.join(out, "metrics.json"), res)
    o = res["overall"]
    extra = res.get("vs_pytorch_fp32")
    print(f"[litert] {cfg['run_id']} n {o['n']} rmse {o['rmse']:.3f} r2 {o['r2']:.3f} acc {o['accuracy']:.3f}"
          + (f"; vs PyTorch max |d| {extra['max_abs_diff']:.2e}, classes {extra['class_agreement']:.4f}" if extra else ""),
          flush=True)


if __name__ == "__main__":
    main()
