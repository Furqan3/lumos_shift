"""Step 9 (stand-in): evaluate detect() on our held-out OOD-test batches.

IMPORTANT: this is NOT the hidden-batch evaluation of plan Part E. The instructor's
hidden batches are not in the project. This script uses the ood_test partition of
our own manifests. That partition was looked at during development (the detector
design and the BBSE fix were made after inspecting batches from it), so these numbers
are optimistic. They are reported as a development estimate.

For each manifest (no-shift control plus 15 shifted), at batch sizes 50 and 100,
draws random batches from ood_test (with the sampling weights, without replacement
when possible) and runs detect(). Reference = 200 train images, redrawn per draw.

Metrics (plan Part E):
  detection   AUROC of the severity score (no-shift vs shifted), TPR at 5% FPR
  type        macro-F1 over shift types, true type from the family
  severity    Spearman between the score and the true severity level, within family
  accuracy    Pearson correlation between the score and the classifier accuracy drop

Run:  python3 -I src/evaluate_detector.py [--draws 5] [--null-draws 100]
Writes: results/detector_batches.csv, results/detector_metrics.csv
"""
import argparse
import glob
import os
import sys

# NumPy/sklearn: one BLAS thread (many small calls). PyTorch embedding: all cores.
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/.local/lib/python3.10/site-packages"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

from detector import detect  # noqa: E402
from src.config import load_config  # noqa: E402
from src.verify import load_model  # noqa: E402

TYPE_OF_FAMILY = {"none": "none", "acquisition": "covariate", "view": "covariate",
                  "prior": "label", "concept": "concept", "spurious": "spurious"}
TYPES = ["none", "covariate", "label", "concept", "spurious", "mixed"]
SIZES = [50, 100]


def draw_batch(rng, rows, w, n):
    p = w / w.sum()
    replace = n > (w > 0).sum()
    return rng.choice(rows, size=n, replace=replace, p=p)


def main(draws, null_draws):
    import torch
    torch.set_num_threads(8)  # embedding speed: 1 thread 25 s, 8 threads 4.6 s per 300 images
    cfg = load_config()
    images = np.load(os.path.join(cfg["paths"]["processed_dir"], "images_224.npy"))
    model = load_model(cfg)
    rng = np.random.default_rng(cfg["seed"] + 31)
    emb = np.load(os.path.join(cfg["paths"]["cache"], "embeddings.npz"), allow_pickle=True)

    man_names = ["none"] + [f"{f}_sev{k}" for f in ["acquisition", "view", "prior", "concept", "spurious"]
                            for k in (1, 2, 3)]
    rows_out = []
    for name in man_names:
        man = pd.read_csv(os.path.join(cfg["paths"]["manifests"], f"{name}.csv"))
        family = "none" if name == "none" else name.rsplit("_sev", 1)[0]
        sev = 0 if name == "none" else int(name.split("sev")[-1])
        part = "id_test" if name == "none" else "ood_test"
        sub = man[man.partition == part]
        rows = sub.row.values
        w = sub.weight.values.astype(float)
        labels = sub.label_shifted.values
        train_rows = man.query("partition == 'train'").row.values
        # load shifted pixels once per manifest (they are large)
        shifted_arr = None
        probs_for_manifest = emb["probs"]
        if family in ("acquisition", "spurious"):
            shifted_arr = np.load(os.path.join(cfg["paths"]["cache"], f"shifted_{family}_{sev}.npy")).astype(np.float32)
            cached = np.load(os.path.join(cfg["paths"]["cache"], f"emb_{family}_{sev}.npz"))
            probs_for_manifest = cached["probs"]
        for n in SIZES:
            for d in range(null_draws if name == "none" else draws):
                ref = images[rng.choice(train_rows, size=200, replace=False)]
                idx_in_sub = draw_batch(rng, np.arange(len(rows)), w, n)
                batch_rows = rows[idx_in_sub]
                batch = images[batch_rows]
                labelled = None
                if family == "concept" or name.startswith("concept"):
                    labelled = (batch, labels[idx_in_sub])
                if shifted_arr is not None:
                    batch = shifted_arr[batch_rows]
                out = detect(ref, batch, model, labelled_target=labelled)
                # accuracy of the classifier on this batch, against the shifted labels (cached probs)
                acc = float((probs_for_manifest[batch_rows].argmax(1) == labels[idx_in_sub]).mean())
                rows_out.append({
                    "manifest": name, "family": family, "severity": sev, "n": n, "draw": d,
                    "shift_detected": out["shift_detected"], "p_value": out["p_value"],
                    "score": out["severity"], "implicated": ";".join(out["implicated"]),
                    "pred_type": out["shift_type"], "true_type": TYPE_OF_FAMILY[family],
                    "batch_accuracy": acc,
                })
        print(f"done {name}", flush=True)

    res = pd.DataFrame(rows_out)
    res.to_csv(os.path.join(cfg["paths"]["results"], "detector_batches.csv"), index=False)
    metrics = compute_metrics(res, emb)
    metrics.to_csv(os.path.join(cfg["paths"]["results"], "detector_metrics.csv"), index=False)
    print(metrics.to_string(index=False))
    return res, metrics


def _embed(model, batch):
    from src.model import embed
    return embed(model, batch)


def compute_metrics(res, emb):
    out = []
    null = res[res.family == "none"]
    shifted = res[res.family != "none"]

    # detection: AUROC of score (no-shift vs shifted), TPR at 5% FPR (threshold from no-shift scores)
    null_scores = null.score.values
    thr = np.quantile(null_scores, 0.95)
    fpr_at_decision = float(null.shift_detected.mean())
    out.append({"metric": "FPR (decision on no-shift batches)", "value": round(fpr_at_decision, 3), "detail": ""})
    for n in SIZES:
        nn = null[null.n == n]
        for fam in ["acquisition", "view", "prior", "concept", "spurious"]:
            sh = shifted[(shifted.n == n) & (shifted.family == fam)]
            y = np.r_[np.zeros(len(nn)), np.ones(len(sh))]
            s = np.r_[nn.score.values, sh.score.values]
            auroc = roc_auc_score(y, s)
            tpr = float(sh.shift_detected.mean())
            out.append({"metric": f"AUROC n={n}", "value": round(auroc, 3), "detail": fam})
            out.append({"metric": f"TPR n={n}", "value": round(tpr, 3), "detail": fam})

    # type identification: macro-F1 over shift types (the 'none' batches are included)
    f1 = f1_score(res.true_type, res.pred_type, labels=TYPES, average="macro", zero_division=0)
    out.append({"metric": "macro-F1 shift type", "value": round(f1, 3), "detail": "all batches"})

    # severity: Spearman between score and true severity level, within each family
    for fam in ["acquisition", "view", "prior", "concept", "spurious"]:
        sub = shifted[shifted.family == fam]
        rho, _ = spearmanr(sub.severity, sub.score)
        out.append({"metric": "Spearman severity", "value": round(rho, 3), "detail": fam})

    # accuracy link: score vs accuracy drop (ID-test accuracy minus batch accuracy)
    id_acc = float((emb["probs"][emb["role"] == "ref_test"].argmax(1)
                    == emb["codes"][emb["role"] == "ref_test"]).mean())
    drop = id_acc - res.batch_accuracy.values
    r = np.corrcoef(res.score.values, drop)[0, 1]
    out.append({"metric": "corr(score, accuracy drop)", "value": round(float(r), 3),
                "detail": f"ID-test accuracy {id_acc:.3f}"})
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--null-draws", type=int, default=5,
                    help="draws for the no-shift control (the false-alarm check needs many)")
    args = ap.parse_args()
    main(args.draws, args.null_draws)
