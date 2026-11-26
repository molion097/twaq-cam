"""Batches from the uint8 frame caches, with the training augmentation done on the GPU.

Train: 256x256 cache -> RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(3/4, 4/3)) -> random horizontal flip.
Eval:  224x224 cache (the full frame resized straight to 224).
Both: ImageNet mean/std normalisation. Resizing inside the crop gathers pixels with exactly the index sequence of
PIL's NEAREST: source index = int(x), x starting at s/2 and advanced by s = n_in/n_out in
double precision. Checked equal to PIL for every input size 150-1299 -> 224 on both axes (one-off check;
tests/test_core.py keeps five sizes and the full crop pipeline); torch's 'nearest-exact' differs at exact
half-pixel boundaries.
"""
import functools
import json
import math
import os

import numpy as np
import pandas as pd
import torch

from . import WEATHER_COLS, paths
from .labels import to_class

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Frames:
    """Manifest rows + cached frames + split roles for one (scheme, fold, target)."""

    def __init__(self, dataset_dir: str, target: str, scheme: str, fold: str, tag: str = "2024",
                 manifest: str = None):
        self.m = pd.read_csv(os.path.join(dataset_dir, manifest or paths.MANIFEST[tag]), dtype={"station": str})
        meta = json.load(open(os.path.join(dataset_dir, paths.CACHE, f"frames_{tag}.json")))
        if meta["names"] != self.m["name"].tolist():
            raise ValueError("cache row order does not match the manifest")
        self.img256 = np.load(os.path.join(dataset_dir, paths.CACHE, f"frames256_{tag}.npy"), mmap_mode="r")
        self.img224 = np.load(os.path.join(dataset_dir, paths.CACHE, f"frames224_{tag}.npy"), mmap_mode="r")
        n = len(self.m)
        if self.img256.shape != (n, 256, 256, 3) or self.img224.shape != (n, 224, 224, 3):
            raise ValueError(f"cache shapes {self.img256.shape}, {self.img224.shape} do not fit {n} manifest rows")
        roles = pd.read_csv(os.path.join(dataset_dir, paths.SPLITS, f"{scheme}.csv"), keep_default_na=False)
        if roles["name"].tolist() != self.m["name"].tolist():
            raise ValueError("split row order does not match the manifest")
        self.role = roles[fold].to_numpy()
        self.target = target
        self.y = self.m[target].to_numpy(dtype=np.float32)
        self.c = to_class(target, self.y)
        self.weather_raw = self.m[list(WEATHER_COLS)].to_numpy(dtype=np.float32)

    def indices(self, role: str) -> np.ndarray:
        return np.flatnonzero((self.role == role) & ~np.isnan(self.y))

    def weather_stats(self) -> dict:
        tr = self.m.loc[self.indices("train"), list(WEATHER_COLS)]
        return {"order": list(WEATHER_COLS), "mean": tr.mean().tolist(), "std": tr.std().tolist()}  # ddof=1

    def weather(self, idx, stats) -> np.ndarray:
        return ((self.weather_raw[idx] - np.asarray(stats["mean"], np.float32)) / np.asarray(stats["std"], np.float32))


def _normalise(x_uint8_nhwc: torch.Tensor) -> torch.Tensor:
    x = x_uint8_nhwc.permute(0, 3, 1, 2).float().div_(255.0)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


@functools.lru_cache(maxsize=4096)
def pil_nearest_index(n_in: int, n_out: int) -> np.ndarray:
    """Source indices PIL's NEAREST resize reads for one axis."""
    s = n_in / n_out
    x = s * 0.5
    idx = np.empty(n_out, dtype=np.int64)
    for k in range(n_out):
        idx[k] = int(x)
        x += s
    return idx


def rrc_params(height: int, width: int, gen: torch.Generator, scale=(0.8, 1.0), ratio=(3 / 4, 4 / 3)):
    """torchvision RandomResizedCrop.get_params, drawing from a dedicated generator."""
    area = height * width
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target_area = area * torch.empty(1).uniform_(scale[0], scale[1], generator=gen).item()
        aspect = math.exp(torch.empty(1).uniform_(log_ratio[0], log_ratio[1], generator=gen).item())
        w = int(round(math.sqrt(target_area * aspect)))
        h = int(round(math.sqrt(target_area / aspect)))
        if 0 < w <= width and 0 < h <= height:
            i = int(torch.randint(0, height - h + 1, (1,), generator=gen))
            j = int(torch.randint(0, width - w + 1, (1,), generator=gen))
            return i, j, h, w
    in_ratio = width / height
    if in_ratio < min(ratio):
        w, h = width, int(round(width / min(ratio)))
    elif in_ratio > max(ratio):
        h, w = height, int(round(height * max(ratio)))
    else:
        w, h = width, height
    return (height - h) // 2, (width - w) // 2, h, w


def train_images(frames: Frames, idx: np.ndarray, device, gen: torch.Generator) -> torch.Tensor:
    order = np.argsort(idx)
    rows = frames.img256[idx[order]]  # sorted reads from the memmap
    batch = torch.from_numpy(np.ascontiguousarray(rows[np.argsort(order)])).to(device, non_blocking=True)
    out = torch.empty((len(idx), 224, 224, 3), dtype=torch.uint8, device=device)
    for k in range(len(idx)):
        i, j, h, w = rrc_params(256, 256, gen)
        rows = torch.from_numpy(pil_nearest_index(h, 224) + i).to(device)
        cols = torch.from_numpy(pil_nearest_index(w, 224) + j).to(device)
        crop = batch[k].index_select(0, rows).index_select(1, cols)
        if torch.rand(1, generator=gen).item() < 0.5:
            crop = crop.flip(1)
        out[k] = crop
    return _normalise(out)


def eval_images(frames: Frames, idx: np.ndarray, device) -> torch.Tensor:
    order = np.argsort(idx)
    rows = frames.img224[idx[order]]
    batch = torch.from_numpy(np.ascontiguousarray(rows[np.argsort(order)]))
    return _normalise(batch.to(device, non_blocking=True))
