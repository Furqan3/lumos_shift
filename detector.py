"""Step 8: the shift detector (plan Part D). Submission file.

    detect(reference, target, model, labelled_target=None) -> dict
      shift_detected : bool
      p_value        : float, Bonferroni-adjusted global p-value
      severity       : float, -log10(p_value). Higher = stronger evidence of shift.
      implicated     : list of tests that fired at alpha
      shift_type     : one of none, covariate, label, concept, spurious, mixed

Design: one test per factor of P(X, Y) = P(Y|X) P(X), plus one label-free test for
the marker. Each test gives a p-value. The global p-value is the minimum after
Bonferroni correction over the tests that ran, so the family-wise false-positive
rate is at most alpha.

  lowlevel  KS tests on four image statistics (brightness, contrast, sharpness,
            high-frequency noise). Targets acquisition shift P(X). Label-free.
  mmd       permutation test with an RBF-MMD on the model's embeddings. Targets any
            change in P(X). Label-free.
  bbse      test on the class mix estimated from the model's predictions (confusion
            matrix inversion). Targets label shift P(Y). Label-free.
  marker    one-sided binomial test on the rate of fully saturated 16x16 corner
            patches, against the reference rate. Targets the spurious shortcut. Label-free.
  concept   one-sided binomial test of the model's accuracy on LABELLED target
            images, against the reference accuracy. Only runs if labelled_target is
            given. Targets P(Y|X).

Calibration (fixed before any evaluation): the confusion matrix C, the reference
class mix and the reference accuracy come from the TRAIN and ref_val partitions
only. Run `python3 -I detector.py --fit` once to write them.

Known limit: with no labelled target data, a pure concept shift leaves P(X) unchanged
and cannot be detected. The detector returns "none" for it.
"""
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/.local/lib/python3.10/site-packages"))
sys.path.insert(0, _PROJECT_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binom, ks_2samp  # noqa: E402

from src.model import embed  # noqa: E402

ALPHA = 0.05
N_PERM = 100
N_BOOT = 200
CORNER = 16
SATURATION = 0.99
CALIB_PATH = os.path.join(_PROJECT_ROOT, "results", "cache", "detector_calib.npz")
SEED = 2026


# ------------------------------------------------------------- image statistics
def low_level_stats(imgs):
    """Four label-free image statistics per image, shape (N, 4)."""
    means = imgs.mean((1, 2))
    stds = imgs.std((1, 2))
    sharp = np.abs(np.diff(imgs, axis=2)).mean((1, 2)) + np.abs(np.diff(imgs, axis=1)).mean((1, 2))
    hf = np.array([np.abs(im - cv2.blur(im, (3, 3))).mean() for im in imgs])
    return np.stack([means, stds, sharp, hf], 1)


def corner_saturated(imgs):
    corner = imgs[:, :CORNER, :CORNER].reshape(len(imgs), -1)
    return corner.min(1) >= SATURATION


def _rbf_mmd2(x, y):
    z = np.vstack([x, y])
    aa = (z * z).sum(1)[:, None]
    d2 = np.maximum(aa + aa.T - 2 * z @ z.T, 0.0)
    sigma = np.sqrt(np.median(d2[d2 > 0]) / 2)
    k = np.exp(-d2 / (2 * sigma ** 2))
    n, m = len(x), len(y)
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    return ((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
            - 2 * kxy.mean())


# ------------------------------------------------------------- tests
def test_lowlevel(ref_imgs, tgt_imgs):
    a, b = low_level_stats(ref_imgs), low_level_stats(tgt_imgs)
    ps = [ks_2samp(a[:, j], b[:, j]).pvalue for j in range(a.shape[1])]
    return min(1.0, min(ps) * len(ps))


def test_mmd(ref_f, tgt_f, rng):
    obs = _rbf_mmd2(ref_f, tgt_f)
    pooled = np.vstack([ref_f, tgt_f])
    n = len(ref_f)
    count = 0
    for _ in range(N_PERM):
        perm = rng.permutation(len(pooled))
        count += _rbf_mmd2(pooled[perm[:n]], pooled[perm[n:]]) >= obs
    return (count + 1) / (N_PERM + 1)


def class_mix(C, mu):
    q = np.clip(np.linalg.lstsq(C, mu, rcond=None)[0], 0, None)
    return q / q.sum() if q.sum() > 0 else np.ones(len(mu)) / len(mu)


def hard_histogram(probs, k=3):
    # BBSE uses the histogram of hard predictions, the same statistic C was built from.
    return np.bincount(probs.argmax(1), minlength=k) / len(probs)


def test_bbse(C, p_ref, ref_probs, tgt_probs, rng):
    obs = 0.5 * np.abs(class_mix(C, hard_histogram(tgt_probs)) - p_ref).sum()
    count = 0
    for _ in range(N_BOOT):
        idx = rng.choice(len(ref_probs), size=len(tgt_probs), replace=True)
        null = 0.5 * np.abs(class_mix(C, hard_histogram(ref_probs[idx])) - p_ref).sum()
        count += null >= obs
    return (count + 1) / (N_BOOT + 1)


def test_marker(ref_imgs, tgt_imgs):
    r = corner_saturated(ref_imgs).sum()
    t = corner_saturated(tgt_imgs).sum()
    p0 = (r + 0.5) / (len(ref_imgs) + 1)
    return float(binom.sf(t - 1, len(tgt_imgs), p0))  # P(X >= t) under the reference rate


def test_concept(ref_acc, labelled_imgs, labelled_y, model):
    _, probs = embed(model, labelled_imgs)
    correct = int((probs.argmax(1) == labelled_y).sum())
    return float(binom.cdf(correct, len(labelled_y), ref_acc))  # P(X <= correct | ref accuracy)


# ------------------------------------------------------------- calibration
def fit_calibration(model=None):
    """Compute C (from ref_val), the reference class mix (from train) and the reference accuracy (ref_val)."""
    import pandas as pd  # local import: only needed here
    from src.config import load_config
    from src.model import load_backbone
    import torch

    cfg = load_config()
    if model is None:
        model = load_backbone(cfg["model"]["arch"], num_classes=3, pretrained=False)
        model.load_state_dict(torch.load(os.path.join(cfg["paths"]["cache"], "baseline.pt"),
                                         map_location="cpu", weights_only=True))
    emb = np.load(os.path.join(cfg["paths"]["cache"], "embeddings.npz"), allow_pickle=True)
    codes, probs, role = emb["codes"], emb["probs"], emb["role"]
    tr = role == "ref_train"
    va = role == "ref_val"
    # The confusion matrix must come from HELD-OUT labelled data. On the training
    # images the network is almost perfect (train accuracy 0.998), which would give an
    # identity matrix and a meaningless BBSE. So C uses ref_val.
    pred = probs[va].argmax(1)
    C = np.zeros((3, 3))
    for t in range(3):
        m = codes[va] == t
        for p in range(3):
            C[p, t] = (pred[m] == p).mean() if m.sum() else 0.0
    p_ref = np.bincount(codes[tr], minlength=3) / tr.sum()
    ref_acc = float((probs[va].argmax(1) == codes[va]).mean())
    os.makedirs(os.path.dirname(CALIB_PATH), exist_ok=True)
    np.savez(CALIB_PATH, C=C, p_ref=p_ref, ref_acc=ref_acc)
    return C, p_ref, ref_acc


def _load_calibration():
    if not os.path.exists(CALIB_PATH):
        return fit_calibration()
    d = np.load(CALIB_PATH)
    return d["C"], d["p_ref"], float(d["ref_acc"])


# ------------------------------------------------------------- decision
def classify(fired):
    """Map the set of fired tests to a shift type."""
    if not fired:
        return "none"
    fired = set(fired)
    kinds = []
    cov = "lowlevel" in fired or ("mmd" in fired and not ({"bbse", "marker"} & fired))
    if cov:
        kinds.append("covariate")
    if "bbse" in fired:
        kinds.append("label")
    if "marker" in fired:
        kinds.append("spurious")
    if "concept" in fired:
        kinds.append("concept")
    if len(kinds) == 0:
        return "covariate"  # only mmd fired alongside bbse/marker, which cov excluded; treat as covariate
    if len(kinds) == 1:
        return kinds[0]
    return "mixed"


def run_tests(reference, target, model, labelled_target=None):
    """Compute the raw p-values of every test (before the decision)."""
    C, p_ref, ref_acc = _load_calibration()
    rng = np.random.default_rng(SEED)
    ref_f, ref_p = embed(model, reference)
    tgt_f, tgt_p = embed(model, target)
    tests = {
        "lowlevel": test_lowlevel(reference, target),
        "mmd": test_mmd(ref_f, tgt_f, rng),
        "bbse": test_bbse(C, p_ref, ref_p, tgt_p, rng),
        "marker": test_marker(reference, target),
    }
    if labelled_target is not None:
        limgs, ly = labelled_target
        tests["concept"] = test_concept(ref_acc, limgs, np.asarray(ly), model)
    return tests


def fit_alpha(model=None, n_draws_per_size=100, sizes=(50, 100), quantile=0.05):
    """Empirical decision threshold from NO-SHIFT batches.

    Reference = 200 train images. No-shift batches = images from the held-out ID-val
    patients, which are disjoint from train. The decision threshold is the 5% quantile
    of the global p-values on these batches, so the false-positive rate is 5% on them.

    Why empirical: batches contain correlated images (two views per patient) and
    sampled duplicates, so the nominal p-values, and Bonferroni on top, are not
    reliable on their own.
    """
    import pandas as pd
    import torch
    from src.config import load_config
    from src.model import load_backbone

    cfg = load_config()
    if model is None:
        model = load_backbone(cfg["model"]["arch"], num_classes=3, pretrained=False)
        model.load_state_dict(torch.load(os.path.join(cfg["paths"]["cache"], "baseline.pt"),
                                         map_location="cpu", weights_only=True))
    images = np.load(os.path.join(cfg["paths"]["processed_dir"], "images_224.npy"))
    man = pd.read_csv(os.path.join(cfg["paths"]["manifests"], "none.csv"))
    train_rows = man.query("partition == 'train'").row.values
    val_rows = man.query("partition == 'id_val'").row.values
    rng = np.random.default_rng(SEED + 99)
    p_null = []
    for n in sizes:
        for _ in range(n_draws_per_size):
            ref = images[rng.choice(train_rows, 200, replace=False)]
            batch = images[rng.choice(val_rows, n, replace=False)]
            tests = run_tests(ref, batch, model)
            p_null.append(min(1.0, min(tests.values()) * len(tests)))
    alpha = float(np.quantile(p_null, quantile))
    alpha = max(alpha, 1.0 / (len(p_null) + 1))
    np.savez(CALIB_PATH, **{k: v for k, v in np.load(CALIB_PATH).items()} if os.path.exists(CALIB_PATH) else {},
             alpha=alpha, p_null=np.array(p_null))
    return alpha


def _load_alpha():
    if os.path.exists(CALIB_PATH):
        d = np.load(CALIB_PATH)
        if "alpha" in d.files:
            return float(d["alpha"])
    return ALPHA


def detect(reference, target, model, labelled_target=None):
    """Return the detection dict described in the module docstring."""
    tests = run_tests(reference, target, model, labelled_target)
    k = len(tests)
    adjusted = {name: min(1.0, p * k) for name, p in tests.items()}
    p_global = min(adjusted.values())
    alpha = _load_alpha()
    fired = [name for name, p in adjusted.items() if p < alpha]
    return {
        "shift_detected": bool(p_global < alpha),
        "p_value": float(p_global),
        "severity": float(-np.log10(max(p_global, 1e-12))),
        "implicated": fired,
        "shift_type": classify(fired),
    }


if __name__ == "__main__":
    if "--fit" in sys.argv:
        C, p_ref, ref_acc = fit_calibration()
        print("confusion matrix C (rows predicted, cols true):\n", np.round(C, 3))
        print("reference class mix:", np.round(p_ref, 3))
        print("reference accuracy (ref_val):", round(ref_acc, 3))
        alpha = fit_alpha()
        print("empirical decision threshold alpha (5% FPR on no-shift batches):", round(alpha, 5))
        print("wrote", CALIB_PATH)
