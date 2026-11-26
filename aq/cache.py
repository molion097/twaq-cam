"""Decode every frame once into uint8 .npy memmaps (row order = manifest order), plus the DCT features.

Two image sizes:
  256x256 nearest  -> training input (as Resize((256,256), NEAREST) then RandomResizedCrop(224))
  224x224 nearest  -> evaluation input (as Resize((224,224), NEAREST) on the full frame)
DCT features: grayscale (PIL 'L'), resize to 224x224 with PIL's default filter (BICUBIC), float32, cv2.dct (orthonormal DCT-II), the top-left
32x32 coefficients flattened to 1024 values, computed on the un-augmented frame.

If the manifest has crop_x0, crop_y0, crop_x1, crop_y1 (the 2025-26 frames: overlay removed, 2024 aspect kept;
aq/manifest_2025.py), each frame is cropped to that box first; the 2024 manifest has none (full frame). Rows flagged
"undecodable" in the manifest are stored as zeros (the evaluation excludes flagged rows).

Usage:
  python -m aq.cache --tag 2024 [--dct]        # manifest, frames and output under the data root (aq.paths)
  python -m aq.cache --tag 2025_26
Writes <out>/frames<size>_<tag>.npy (N, size, size, 3) uint8, optionally <out>/dct_<tag>.npy (N, 1024) float32, and
<out>/frames_<tag>.json (names, manifest sha256). Resumable: an output with its .done marker is skipped; the json is
written only together with the arrays, so it always describes them.
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

from . import paths


CROP_COLS = ["crop_x0", "crop_y0", "crop_x1", "crop_y1"]


def open_rgb(path, box=None) -> Image.Image:
    """The frame as RGB, cropped to box (x0, y0, x1, y1) when given."""
    with Image.open(path) as im:
        im = im.convert("RGB")
    return im.crop(box) if box is not None else im


def build_frames(files, boxes, skip, size, out_path):
    mm = np.lib.format.open_memmap(out_path + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(len(files), size, size, 3))
    for i, (p, box) in enumerate(zip(files, boxes)):
        if skip[i]:  # undecodable frame (manifest flag): zeros; the evaluation excludes flagged rows
            mm[i] = 0
            continue
        mm[i] = np.asarray(open_rgb(p, box).resize((size, size), Image.NEAREST))
        if (i + 1) % 2000 == 0:
            print(f"  {size}: {i + 1}/{len(files)}", flush=True)
    mm.flush()
    del mm
    os.replace(out_path + ".tmp.npy", out_path)


def dct_feature(path, box=None) -> np.ndarray:
    import cv2
    gray = np.asarray(open_rgb(path, box).convert("L").resize((224, 224), Image.BICUBIC), dtype=np.float32)
    return cv2.dct(gray)[:32, :32].reshape(-1)


def build_dct(files, boxes, skip, out_path):
    mm = np.lib.format.open_memmap(out_path + ".tmp.npy", mode="w+", dtype=np.float32, shape=(len(files), 1024))
    for i, (p, box) in enumerate(zip(files, boxes)):
        mm[i] = 0 if skip[i] else dct_feature(p, box)
        if (i + 1) % 2000 == 0:
            print(f"  dct: {i + 1}/{len(files)}", flush=True)
    mm.flush()
    del mm
    os.replace(out_path + ".tmp.npy", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2024", choices=sorted(paths.MANIFEST))
    ap.add_argument("--manifest", default=None, help="default: the tag's manifest under the data root")
    ap.add_argument("--root", default=paths.data(), help="base of the manifest's rel_path (the data root)")
    ap.add_argument("--out", default=paths.data(paths.CACHE))
    ap.add_argument("--path-col", default="rel_path")
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 224])
    ap.add_argument("--dct", action="store_true")
    a = ap.parse_args()
    a.manifest = a.manifest or paths.data(paths.MANIFEST[a.tag])
    m = pd.read_csv(a.manifest, dtype={"station": str})
    files = [os.path.join(a.root, p) for p in m[a.path_col]]
    cropped = all(c in m.columns for c in CROP_COLS)
    boxes = ([tuple(int(v) for v in r) for r in m[CROP_COLS].itertuples(index=False)] if cropped
             else [None] * len(m))
    sha = hashlib.sha256(open(a.manifest, "rb").read()).hexdigest()  # of the manifest the arrays are built from
    # undecodable or unknown-size frames (no valid crop box) are zero-filled; the evaluation excludes flagged rows
    skip = (m["flag"].fillna("").astype(str).isin(["undecodable", "other_size"]).to_numpy() if "flag" in m.columns
            else np.zeros(len(m), bool))
    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.out, f"frames_{a.tag}.json")
    if os.path.exists(meta_path) and json.load(open(meta_path))["names"] != m["name"].tolist():
        raise SystemExit(f"{meta_path} describes a different manifest: rebuild all arrays for this tag")
    frames_built = False
    jobs = [(f"frames{s}_{a.tag}.npy", lambda o, s=s: build_frames(files, boxes, skip, s, o), True) for s in a.sizes]
    if a.dct:
        jobs.append((f"dct_{a.tag}.npy", lambda o: build_dct(files, boxes, skip, o), False))
    for name, fn, is_frames in jobs:
        out_path = os.path.join(a.out, name)
        if os.path.exists(out_path + ".done"):
            print(f"skip {out_path} (done)")
            continue
        fn(out_path)
        open(out_path + ".done", "w").close()
        frames_built = frames_built or is_frames
        print(f"wrote {out_path}", flush=True)
    if frames_built or not os.path.exists(meta_path):
        json.dump({"n": len(m), "names": m["name"].tolist(), "manifest": os.path.abspath(a.manifest),
                   "manifest_sha256": sha,
                   "resize": "PIL NEAREST after the manifest crop box" if cropped else "PIL NEAREST, full frame"}, open(meta_path, "w"))


if __name__ == "__main__":
    main()
