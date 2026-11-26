"""Export a trained AQNet to LiteRT (.tflite) with a JSON sidecar, and check desktop parity (PyTorch vs LiteRT).

Runs in the conda env `aq-export` (environment-export.yml: torch CPU, litert-torch 0.10.0). The exported graph is the inference path only:
inputs image (1, 3, 224, 224) float32, ImageNet-normalised, NCHW, and weather (1, 3) float32, standardised in the
order [humidity, temperature, wind_speed]; outputs regression value (1,) and class logits (1, k).
The app reads everything it needs from the sidecar (<name>.json): input order and shapes, weather mean/std,
image normalisation, resize rule, class names, target and units.

Usage:
  python -m aq.export --run <results/runs/<run_id>> --out <dir>      # trained model
  python -m aq.export --random --target pm25 --backbone s0 --out <dir>  # conversion spike with random weights
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import WEATHER_COLS
from .labels import N_CLASSES, class_names
from .model import AQNet

UNITS = {"pm25": "ug/m3", "pm10": "ug/m3", "aqi": "index"}


class InferenceNet(nn.Module):
    """AQNet's inference path without autocast contexts (torch.export-friendly). Image + weather only."""

    def __init__(self, net: AQNet):
        super().__init__()
        if not (net.backbone_name and net.use_weather) or net.use_dct:
            raise ValueError("export supports image+weather models")
        self.net = net

    def forward(self, image, weather):
        n = self.net
        combined = torch.cat([n.features(image), n.weather_fc(weather)], dim=1)
        g = n.gate(combined)
        return n.regressor(combined * g).squeeze(1), n.classifier(combined)


def load_trained(run_dir: str):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    net = AQNet(cfg["backbone"], cfg["weather"], cfg["dct"], cfg["n_classes"], pretrained=False)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"])
    return net.eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--target", default="pm25")
    ap.add_argument("--backbone", default="s0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-check", type=int, default=32)
    a = ap.parse_args()
    import litert_torch

    if a.random:
        torch.manual_seed(0)
        net = AQNet(a.backbone, True, False, N_CLASSES[a.target], pretrained=False).eval()
        cfg = {"run_id": f"random_{a.target}_{a.backbone}", "target": a.target, "backbone": a.backbone,
               "weather_stats": {"order": list(WEATHER_COLS), "mean": [0, 0, 0], "std": [1, 1, 1]}}
    else:
        net, cfg = load_trained(a.run)
    model = InferenceNet(net).eval()
    os.makedirs(a.out, exist_ok=True)
    name = cfg["run_id"]
    sample = (torch.randn(1, 3, 224, 224), torch.randn(1, 3))
    t0 = time.time()
    edge = litert_torch.convert(model, sample)
    path = os.path.join(a.out, f"{name}.tflite")
    edge.export(path)
    conv_s = time.time() - t0

    # The app's C shim (app/native/aq_litert.c) binds tensors by these names: fail here if the converter changes them.
    from ai_edge_litert.interpreter import Interpreter
    sig = Interpreter(model_path=path).get_signature_runner("serving_default")
    names = {"image": "args_0", "weather": "args_1", "value": "output_0", "class_logits": "output_1"}
    ins, outs = sig.get_input_details(), sig.get_output_details()
    assert list(ins["args_0"]["shape"]) == [1, 3, 224, 224] and list(ins["args_1"]["shape"]) == [1, 3], ins
    assert list(outs["output_0"]["shape"]) == [1] and outs["output_1"]["shape"][-1] == N_CLASSES[cfg["target"]], outs

    # Desktop parity on random inputs in the realistic range (PyTorch fp32 vs LiteRT CPU)
    rng = np.random.default_rng(0)
    d_reg, d_cls, agree = [], [], 0
    with torch.no_grad():
        for _ in range(a.n_check):
            img = torch.from_numpy(rng.normal(0, 1, (1, 3, 224, 224)).astype(np.float32))
            w = torch.from_numpy(rng.normal(0, 1, (1, 3)).astype(np.float32))
            r_pt, c_pt = model(img, w)
            r_lt, c_lt = edge(img, w)
            d_reg.append(abs(float(r_pt[0]) - float(np.asarray(r_lt).reshape(-1)[0])))
            d_cls.append(float(np.abs(c_pt.numpy() - np.asarray(c_lt).reshape(c_pt.shape)).max()))
            agree += int(c_pt.argmax(1).item() == int(np.asarray(c_lt).reshape(c_pt.shape).argmax(1)[0]))
    sidecar = {
        "model_file": os.path.basename(path), "run_id": name, "target": cfg["target"], "units": UNITS[cfg["target"]],
        "backbone": cfg["backbone"],
        "inputs": [{"name": "image", "shape": [1, 3, 224, 224], "dtype": "float32", "layout": "NCHW",
                    "preprocess": "full frame resized to 224x224 with PIL NEAREST index rule; RGB/255; "
                                  "(x - mean) / std per channel",
                    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                   {"name": "weather", "shape": [1, 3], "dtype": "float32", "order": cfg["weather_stats"]["order"],
                    "mean": cfg["weather_stats"]["mean"], "std": cfg["weather_stats"]["std"]}],
        "outputs": [{"name": "value", "shape": [1]}, {"name": "class_logits", "shape": [1, N_CLASSES[cfg["target"]]],
                                                       "class_names": class_names(cfg["target"])}],
        "desktop_parity": {"n": a.n_check, "max_abs_diff_value": max(d_reg), "max_abs_diff_logits": max(d_cls),
                           "class_agreement": agree / a.n_check},
        "tensor_names": names, "signature": "serving_default",
        "convert_seconds": round(conv_s, 1), "file_bytes": os.path.getsize(path),
    }
    json.dump(sidecar, open(os.path.join(a.out, f"{name}.json"), "w"), indent=2)
    print(json.dumps({k: sidecar[k] for k in ("model_file", "desktop_parity", "convert_seconds", "file_bytes")},
                     indent=2))


if __name__ == "__main__":
    main()
