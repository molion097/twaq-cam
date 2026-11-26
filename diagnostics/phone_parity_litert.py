"""Desktop LiteRT reference on the same tensors as the phone (env `aq-export`): <out>/ref/<set>__litert_desktop.csv.

Usage: python diagnostics/phone_parity_litert.py --model results/phone/models/<run_id> --set r50 --out results/phone
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from ai_edge_litert.interpreter import Interpreter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path prefix of <run_id>.tflite / .json")
    ap.add_argument("--set", default="r50")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = json.load(open(a.model + ".json"))
    w_in = next(i for i in spec["inputs"] if i["name"] == "weather")
    mean, std = np.asarray(w_in["mean"], np.float32), np.asarray(w_in["std"], np.float32)
    runner = Interpreter(model_path=a.model + ".tflite").get_signature_runner(spec["signature"])
    names = spec["tensor_names"]
    d = os.path.join(a.out, "batch", a.set)
    frames = pd.read_csv(os.path.join(d, "frames.csv"))
    rows = []
    for _, r in frames.iterrows():
        x = np.fromfile(os.path.join(d, "tensors", r["name"] + ".f32"), dtype="<f4").reshape(1, 3, 224, 224)
        w = ((np.asarray([r[c] for c in w_in["order"]], np.float32) - mean) / std).reshape(1, 3)
        o = runner(**{names["image"]: x, names["weather"]: w})
        logits = np.asarray(o[names["class_logits"]]).reshape(-1)
        rows.append({"name": r["name"], "value": float(np.asarray(o[names["value"]]).reshape(-1)[0]),
                     **{f"logit{k}": float(v) for k, v in enumerate(logits)}})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "ref", f"{a.set}__litert_desktop.csv"), index=False)
    print(f"desktop LiteRT reference for {len(rows)} frames")


if __name__ == "__main__":
    main()
