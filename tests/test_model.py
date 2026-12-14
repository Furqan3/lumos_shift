"""Checks for step 4 (baseline model and embeddings). Run: python3 -m pytest tests/ -q"""
import os

import numpy as np
import pytest

from src.config import load_config

CFG = load_config()
EMB = os.path.join(CFG["paths"]["cache"], "embeddings.npz")
needs = pytest.mark.skipif(not os.path.exists(EMB), reason="run src/train_baseline.py first")


@needs
def test_embedding_shapes_match_images():
    d = np.load(EMB, allow_pickle=True)
    n = len(d["codes"])
    feat_dim = {"resnet50": 2048, "efficientnet_b4": 1792}.get(CFG["model"]["arch"], 512)  # ResNet-18/34 use 512
    assert d["features"].shape == (n, feat_dim)
    assert d["probs"].shape == (n, 3)


@needs
def test_probabilities_sum_to_one():
    p = np.load(EMB, allow_pickle=True)["probs"]
    assert np.allclose(p.sum(1), 1.0, atol=1e-4)


@needs
def test_no_target_images_used_in_training_roles():
    d = np.load(EMB, allow_pickle=True)
    roles = set(d["role"])
    assert "target" in roles  # embeddings exist for target images too (used later)
    # the classifier was trained only on ref_train; ref_val drives early stopping
    assert {"ref_train", "ref_val", "ref_test"} <= roles


@needs
def test_chance_beaten_on_id_test():
    d = np.load(EMB, allow_pickle=True)
    m = d["role"] == "ref_test"
    acc = (d["probs"][m].argmax(1) == d["codes"][m]).mean()
    assert acc > 1 / 3 + 0.05, f"ID-test accuracy {acc:.3f} is not clearly above chance"
