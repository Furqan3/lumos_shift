"""Sanity checks for step 1 (preprocessing). Run: python3 -m pytest tests/ -q"""
import os

import numpy as np
import pandas as pd
import pytest

from src.config import load_config

CFG = load_config()
PROC = CFG["paths"]["processed_dir"]
IMG_PATH = os.path.join(PROC, "images_224.npy")
IDX_PATH = os.path.join(PROC, "index.csv")

needs_cache = pytest.mark.skipif(not os.path.exists(IMG_PATH), reason="run src/preprocess.py first")


@needs_cache
def test_shape_and_range():
    imgs = np.load(IMG_PATH, mmap_mode="r")
    size = CFG["preprocess"]["image_size"]
    assert imgs.shape[1:] == (size, size)
    assert imgs.dtype == np.float32
    sample = np.asarray(imgs[:50])
    assert sample.min() >= 0.0 and sample.max() <= 1.0


@needs_cache
def test_index_matches_array_rows():
    imgs = np.load(IMG_PATH, mmap_mode="r")
    idx = pd.read_csv(IDX_PATH)
    assert len(idx) == imgs.shape[0]


@needs_cache
def test_no_dxa_columns_in_index():
    cols = pd.read_csv(IDX_PATH, nrows=1).columns
    banned = [c for c in cols if c.startswith(("bmd", "bmc", "T_", "Z_", "t_value", "s_", "avgh", "avgw"))]
    assert banned == [], f"DXA columns leaked into the image index: {banned}"
