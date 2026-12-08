"""Checks for the shift detector's pure parts (no model needed).

Run: python3 -m pytest tests/ -q
The full detect() path needs the trained model and the calibration file, so it is
checked by the development evaluation (src/evaluate_detector.py), not here.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import detector  # noqa: E402


# ---- shift-type mapping: the rules in detector.classify()

@pytest.mark.parametrize("fired, expected", [
    ([], "none"),
    (["lowlevel"], "covariate"),
    (["mmd"], "covariate"),                 # MMD alone is covariate
    (["mmd", "bbse"], "label"),             # MMD with BBSE is read as label, not covariate
    (["bbse"], "label"),
    (["marker"], "spurious"),
    (["concept"], "concept"),
    (["lowlevel", "bbse"], "mixed"),        # two kinds fired
    (["lowlevel", "marker"], "mixed"),
])
def test_classify_mapping(fired, expected):
    assert detector.classify(fired) == expected


def test_classify_order_does_not_matter():
    assert detector.classify(["bbse", "lowlevel"]) == detector.classify(["lowlevel", "bbse"])


# ---- image statistics

def test_low_level_stats_shape_and_values():
    imgs = np.full((4, 32, 32), 0.5, dtype=np.float32)
    stats = detector.low_level_stats(imgs)
    assert stats.shape == (4, 4)
    assert np.allclose(stats[:, 0], 0.5)    # mean brightness
    assert np.allclose(stats[:, 1], 0.0)    # no variation in a flat image


def test_corner_saturated_flags_white_corner_only():
    imgs = np.zeros((2, 64, 64), dtype=np.float32)
    imgs[0, :16, :16] = 1.0                 # saturated top-left corner
    flags = detector.corner_saturated(imgs)
    assert flags[0] and not flags[1]


# ---- MMD estimate

def test_rbf_mmd_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 8))
    y = rng.normal(size=(200, 8))
    assert abs(detector._rbf_mmd2(x, y)) < 0.05


def test_rbf_mmd_large_for_shifted_distribution():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 8))
    y = rng.normal(loc=2.0, size=(200, 8))
    assert detector._rbf_mmd2(x, y) > 0.2


# ---- class mix and histograms

def test_hard_histogram_sums_to_one():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    h = detector.hard_histogram(probs)
    assert np.isclose(h.sum(), 1.0)
    assert np.allclose(h, [1 / 3, 1 / 3, 1 / 3])


def test_class_mix_is_on_the_simplex():
    C = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.3], [0.1, 0.2, 0.6]])
    mu = np.array([0.9, 0.05, 0.05])        # an impossible-looking histogram
    q = detector.class_mix(C, mu)
    assert np.all(q >= 0) and np.isclose(q.sum(), 1.0)


def test_class_mix_recovers_known_mix():
    C = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.3], [0.1, 0.2, 0.6]])
    q_true = np.array([0.5, 0.3, 0.2])
    q = detector.class_mix(C, C @ q_true)
    assert np.allclose(q, q_true, atol=1e-6)
