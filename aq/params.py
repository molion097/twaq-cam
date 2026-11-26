"""Trainable parameters of the PM2.5 networks compared in Table 3 of the paper.

Each network is built as it was trained (aq.model.AQNet; PE-PM2.5 with the authors' PM_Pie_Net, resnet18 body), with
random weights (parameter counts do not depend on them), and its trainable parameters are counted. Zhu et al. uses
frozen ResNet-50 features with a linear SVR and regression trees, so it has no comparable count. CPU only: the
networks are built, not run.

usage: python -m aq.params [--out results/analysis/params.json]
"""
import argparse
import json
import os

from . import paths
from .labels import N_CLASSES

TARGET = "pm25"
AQNETS = {"s0+w": ("s0", False), "s2+w": ("s2", False), "s0+w+dct": ("s0", True), "resnet50+w": ("resnet50", False),
          "mobilenetv2+w": ("mobilenetv2", False), "iformer_m+w": ("iformer_m", False)}
OUT = ("analysis", "params.json")  # under RESULTS


def count(net) -> int:
    return int(sum(p.numel() for p in net.parameters() if p.requires_grad))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=paths.results(*OUT))
    a = ap.parse_args()
    from .model import AQNet
    res = {m: count(AQNet(b, True, dct, N_CLASSES[TARGET], pretrained=False)) for m, (b, dct) in AQNETS.items()}
    from .pe_pm25 import _authors
    PM_Pie_Net = _authors()[0]
    res["pepm25"] = count(PM_Pie_Net(Body="resnet18", DS_type="DIS", pretrained=False))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"script": "aq.params", "target": TARGET, "trainable_parameters": res}, f, indent=2)
        f.write("\n")
    for m, n in res.items():
        print(f"{m:15s} {n / 1e6:.2f} M")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
