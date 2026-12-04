"""Step 7: baseline shift detectors (plan Part C).

Four detectors, each returning a score where HIGHER means "more shifted":
  MMD      unbiased RBF-MMD^2 between embeddings (median bandwidth)
  CLF2ST   classifier two-sample test: cross-validated accuracy of a logistic
           regression that tells reference from batch (0.5 = cannot tell apart)
  BBSD     Bonferroni-corrected KS tests on the 3 softmax outputs; score = -log10 p
  BBSE     total-variation distance between the class mix estimated from the
           batch (confusion-matrix inversion) and the reference class mix

Threshold: for each detector and batch size n, the threshold is the 95th
percentile of the scores on NO-SHIFT batches. That sets the false-positive rate
to 5% by construction. No per-batch permutation test is needed.

Reference: a random 200 images from the train partition, redrawn for every draw.
Batch: n images drawn from the OOD-test partition with its sampling weights
(for no-shift, the ID-test partition).

Run:  python3 -I src/baselines.py          (about 30 to 60 minutes; see --draws)
Writes: results/baseline_detection.csv, results/figures/baseline_detection_rate.png
"""
import argparse
import glob
import os
import sys

# Many small sklearn/numpy calls run faster on one BLAS thread here; more threads
# only add overhead (measured: 1m49s with threads vs 20s without, for the same work).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/.local/lib/python3.10/site-packages"))
sys.path.insert(0, _PROJECT_ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402

from src.config import load_config  # noqa: E402
from src.model import embed  # noqa: E402
from src.verify import load_model, rbf_mmd2  # noqa: E402

DETECTORS = ["MMD", "CLF2ST", "BBSD", "BBSE"]
FAMILIES = ["acquisition", "view", "prior", "concept", "spurious"]
REF_SIZE = 200


# ------------------------------------------------------------------ data
def manifest_embeddings(cfg, name, model, clean):
    """Features and probabilities for every image, under this manifest's shift.

    Acquisition and spurious change pixels, so their embeddings are recomputed
    from the shifted images and cached. The other families reuse the clean ones.
    """
    family = name.rsplit("_sev", 1)[0] if "_sev" in name else name
    if family in ("acquisition", "spurious"):
        k = name.split("sev")[-1]
        cache = os.path.join(cfg["paths"]["cache"], f"emb_{family}_{k}.npz")
        if os.path.exists(cache):
            d = np.load(cache)
            return d["features"], d["probs"]
        arr = np.load(os.path.join(cfg["paths"]["cache"], f"shifted_{family}_{k}.npy")).astype(np.float32)
        feats, probs = embed(model, arr)
        np.savez(cache, features=feats, probs=probs)
        return feats, probs
    return clean["features"], clean["probs"]


def sample_batch(rng, rows, weights, n):
    """n row indices, drawn with replacement by sampling weight."""
    if weights.sum() <= 0:
        return None
    p = weights / weights.sum()
    return rng.choice(rows, size=n, replace=True, p=p)


# ------------------------------------------------------------------ scores
def score_mmd(ref_f, bat_f):
    return rbf_mmd2(ref_f, bat_f)


def score_clf2st(ref_f, bat_f, rng):
    x = np.vstack([ref_f, bat_f])
    y = np.r_[np.zeros(len(ref_f)), np.ones(len(bat_f))]
    x = PCA(n_components=32, random_state=0).fit(ref_f).transform(x)
    clf = LogisticRegression(max_iter=200)
    n_splits = 3 if min(len(ref_f), len(bat_f)) >= 3 else 2
    return float(cross_val_score(clf, x, y, cv=n_splits, scoring="accuracy").mean())


def score_bbsd(ref_p, bat_p):
    ps = [ks_2samp(ref_p[:, d], bat_p[:, d]).pvalue for d in range(ref_p.shape[1])]
    return float(-np.log10(max(min(min(ps) * len(ps), 1.0), 1e-300)))


def class_mix_estimate(C, mu):
    """Solve C q = mu for the target class mix q, then project onto the simplex."""
    q = np.linalg.lstsq(C, mu, rcond=None)[0]
    q = np.clip(q, 0, None)
    return q / q.sum() if q.sum() > 0 else np.ones(len(mu)) / len(mu)


def hard_histogram(bat_p, k=3):
    """Fraction of batch predicted into each class (argmax). Matches C, which is built from argmax too."""
    return np.bincount(bat_p.argmax(1), minlength=k) / len(bat_p)


def score_bbse(C, p_ref, bat_p):
    q = class_mix_estimate(C, hard_histogram(bat_p))
    return float(0.5 * np.abs(q - p_ref).sum())


# ------------------------------------------------------------------ run
def run(draws=None, seed=None):
    cfg = load_config()
    seed = cfg["seed"] if seed is None else seed
    draws = cfg["shifts"]["draws"] if draws is None else draws
    batch_sizes = cfg["shifts"]["batch_sizes"]
    fpr = cfg["shifts"]["fpr_target"]
    rng = np.random.default_rng(seed + 11)

    model = load_model(cfg)
    clean = np.load(os.path.join(cfg["paths"]["cache"], "embeddings.npz"), allow_pickle=True)

    # reference: the train partition. The BBSE confusion matrix C is estimated on the
    # HELD-OUT ref_val partition: on training images the model is near perfect and C
    # would be the identity, which makes BBSE meaningless.
    train_rows = np.where(clean["role"] == "ref_train")[0]
    val_rows = np.where(clean["role"] == "ref_val")[0]
    codes = clean["codes"]
    pred_val = clean["probs"][val_rows].argmax(1)
    C = np.zeros((3, 3))
    for t in range(3):
        m = codes[val_rows] == t
        for p in range(3):
            C[p, t] = (pred_val[m] == p).mean() if m.sum() else 0
    p_ref = np.bincount(codes[train_rows], minlength=3) / len(train_rows)

    manifests = [("none", "none")] + [(f"{f}_sev{k}", f) for f in FAMILIES for k in (1, 2, 3)]
    records = []  # (manifest, detector, n, draw, score)
    for name, family in manifests:
        man = pd.read_csv(os.path.join(cfg["paths"]["manifests"], f"{name}.csv"))
        feats, probs = manifest_embeddings(cfg, name, model, clean)
        part = "id_test" if name == "none" else "ood_test"
        sub = man[man.partition == part]
        rows = sub.row.values
        w = sub.weight.values.astype(float)
        for n in batch_sizes:
            for d in range(draws):
                ref_idx = rng.choice(train_rows, size=min(REF_SIZE, len(train_rows)), replace=False)
                bat_idx = sample_batch(rng, rows, w, n)
                if bat_idx is None:
                    continue
                ref_f, ref_p = clean["features"][ref_idx], clean["probs"][ref_idx]
                bat_f, bat_p = feats[bat_idx], probs[bat_idx]
                records.append((name, "MMD", n, d, score_mmd(ref_f, bat_f)))
                records.append((name, "CLF2ST", n, d, score_clf2st(ref_f, bat_f, rng)))
                records.append((name, "BBSD", n, d, score_bbsd(ref_p, bat_p)))
                records.append((name, "BBSE", n, d, score_bbse(C, p_ref, bat_p)))
        print(f"done {name}", flush=True)

    rec = pd.DataFrame(records, columns=["manifest", "detector", "n", "draw", "score"])
    rec["family"] = rec.manifest.map(lambda m: "none" if m == "none" else m.rsplit("_sev", 1)[0])
    rec["severity"] = rec.manifest.map(lambda m: 0 if m == "none" else int(m.split("sev")[-1]))
    rec.to_csv(os.path.join(cfg["paths"]["cache"], "baseline_scores.csv"), index=False)

    # threshold = 95th percentile of the no-shift scores, per detector and batch size
    out = []
    for (det, n), g in rec.groupby(["detector", "n"]):
        null = g[g.family == "none"].score.values
        thr = np.quantile(null, 1 - fpr)
        for (fam, sev), h in g[g.family != "none"].groupby(["family", "severity"]):
            s = h.score.values
            y = np.r_[np.zeros(len(null)), np.ones(len(s))]
            auc = roc_auc_score(y, np.r_[null, s])
            out.append({"detector": det, "n": n, "family": fam, "severity": sev,
                        "threshold": thr, "detection_rate": float((s > thr).mean()),
                        "AUROC_vs_null": auc, "null_FPR": float((null > thr).mean())})
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(cfg["paths"]["results"], "baseline_detection.csv"), index=False)
    plot(res, cfg)
    return res


def plot(res, cfg):
    fam_list = FAMILIES
    fig, axes = plt.subplots(len(fam_list), len(DETECTORS), figsize=(14, 13), sharex=True, sharey=True)
    for i, fam in enumerate(fam_list):
        for j, det in enumerate(DETECTORS):
            ax = axes[i, j]
            for sev, color in zip([1, 2, 3], ["#9DBBD8", "#4A6FA5", "#1B2F55"]):
                g = res[(res.family == fam) & (res.detector == det) & (res.severity == sev)].sort_values("n")
                ax.plot(g.n, g.detection_rate, marker="o", color=color, label=f"severity {sev}")
            ax.axhline(cfg["shifts"]["fpr_target"], color="grey", ls="--", lw=0.8)
            ax.set_xscale("log")
            ax.set_ylim(-0.02, 1.02)
            if i == 0:
                ax.set_title(det)
            if j == 0:
                ax.set_ylabel(f"{fam}\ndetection rate")
            if i == len(fam_list) - 1:
                ax.set_xlabel("batch size n")
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Detection rate vs batch size (dashed line = 5% false-positive rate)")
    fig.tight_layout()
    fig.savefig(os.path.join(cfg["paths"]["results"], "figures", "baseline_detection_rate.png"), dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=None)
    args = ap.parse_args()
    r = run(draws=args.draws)
    print(r.to_string())
