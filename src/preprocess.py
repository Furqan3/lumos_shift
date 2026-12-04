"""Step 1: turn raw DICOM X-rays into small, cached arrays.

Each DICOM is about 2,000-3,000 px square. Reading and resizing them once and
caching the result makes every later step fast.

Run from the project root:
    python3 -I -m src.preprocess --limit 5     # quick test on 5 images
    python3 -I -m src.preprocess               # all images

The `-I` flag stops Python from importing anything from the data folders. The
user site-packages is added explicitly in `_ensure_site()` below, because
`-I` also hides them.
"""
import argparse
import os
import sys
from multiprocessing import Pool

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/.local/lib/python3.10/site-packages"))
sys.path.insert(0, _PROJECT_ROOT)  # -I drops the cwd, so add the project root for `src`

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pydicom  # noqa: E402
from pydicom.pixel_data_handlers.util import apply_voi_lut  # noqa: E402

from src.config import ROOT, load_config  # noqa: E402


def load_xray(path, size=224, low_pct=0.5, high_pct=99.5):
    """Read one DICOM and return a float32 array in [0, 1] with shape (size, size).

    Steps:
      1. apply_voi_lut uses the scanner's own windowing tags when they exist.
      2. MONOCHROME1 images are inverted so that bone is bright in every image.
      3. Percentile clipping stops a few extreme pixels from squashing contrast.
      4. Resize with INTER_AREA, which is the right choice for shrinking.
    """
    ds = pydicom.dcmread(path, force=True)
    img = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        img = img.max() - img
    lo, hi = np.percentile(img, [low_pct, high_pct])
    img = np.clip((img - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    # Resizing can overshoot 1.0 by ~1e-7 from float rounding. Clip so [0, 1] holds exactly.
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _worker(args):
    rel_path, size, low, high = args
    try:
        return load_xray(os.path.join(ROOT, rel_path), size, low, high), None
    except Exception as exc:  # keep going; report at the end
        return None, f"{rel_path}: {type(exc).__name__}: {exc}"


def run(limit=None, out_dir=None, workers=8):
    cfg = load_config()
    p = cfg["preprocess"]
    out_dir = out_dir or cfg["paths"]["processed_dir"]
    os.makedirs(out_dir, exist_ok=True)

    index = pd.read_csv(cfg["paths"]["dicom_index"])
    patients = pd.read_csv(cfg["paths"]["patients"])[["patient_id", "label"]]
    # image_index.csv already carries a label column; replace it with the patients file's version.
    index = index.drop(columns=["label"], errors="ignore").merge(patients, on="patient_id", how="left")
    if limit:
        index = index.head(limit)

    jobs = [(f, p["image_size"], p["window_low_pct"], p["window_high_pct"]) for f in index.file]
    with Pool(workers) as pool:
        results = pool.map(_worker, jobs, chunksize=8)

    ok_rows, arrays, errors = [], [], []
    for row, (arr, err) in zip(index.itertuples(index=False), results):
        if err:
            errors.append(err)
            continue
        arrays.append(arr)
        ok_rows.append(row._asdict())

    images = np.stack(arrays) if arrays else np.empty((0, p["image_size"], p["image_size"]), np.float32)
    meta = pd.DataFrame(ok_rows)

    suffix = "" if limit is None else f"_test{limit}"
    np.save(os.path.join(out_dir, f"images_{p['image_size']}{suffix}.npy"), images)
    meta.to_csv(os.path.join(out_dir, f"index{suffix}.csv"), index=False)

    print(f"converted {len(arrays)} images -> shape {images.shape}, dtype {images.dtype}")
    print(f"value range: min {images.min():.3f}, max {images.max():.3f}, mean {images.mean():.3f}")
    if errors:
        print(f"{len(errors)} failed:")
        for e in errors[:10]:
            print("  ", e)
    return images, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only convert the first N images")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    run(limit=args.limit, workers=args.workers)
