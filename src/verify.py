"""Step 6: verify every constructed shift (plan B.7).

For each manifest, report what was actually produced, not what was intended:
  - P(Y) in the ID reference vs the OOD partition (weighted, using the shifted label)
  - MMD on embeddings between ID-test and OOD-test (weighted resampling, RBF kernel,
    median bandwidth, permutation p-value)
  - accuracy of the baseline classifier on ID-test and on OOD-test
  - demographic confounds: female share and mean age, ID vs OOD (weighted)
  - the realised knob: lateral share, realised concept fraction, marker rate and
    marker-label correlation, mean pixel change for acquisition

Run:  python3 -I src/verify.py
Writes: results/verification_table.csv and results/verification_table.md
"""
import glob
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/.local/lib/python3.10/site-packages"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.config import load_config  # noqa: E402
from src.model import embed, load_backbone  # noqa: E402

CLASS_NAMES = ["Normal", "Osteopenia", "Osteoporosis"]


def _sqdist(a, b):
    """Pairwise squared Euclidean distances via ||a||^2 + ||b||^2 - 2 a.b (no big 3-D tensor)."""
    aa = (a * a).sum(1)[:, None]
    bb = (b * b).sum(1)[None, :]
    return np.maximum(aa + bb - 2 * a @ b.T, 0.0)


def rbf_mmd2(x, y, sigma=None):
    """Unbiased MMD^2 with an RBF kernel and the median heuristic bandwidth."""
    z = np.vstack([x, y])
    d2 = _sqdist(z, z)
    if sigma is None:
        sigma = np.sqrt(np.median(d2[d2 > 0]) / 2)
    k = np.exp(-d2 / (2 * sigma ** 2))
    n, m = len(x), len(y)
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    return (kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean()


def weighted_sample(rng, feats, weights, n):
    p = weights / weights.sum()
    idx = rng.choice(len(feats), size=n, replace=True, p=p)
    return feats[idx]


def mmd_permutation_p(x, y, rng, n_perm=200):
    obs = rbf_mmd2(x, y)
    pooled = np.vstack([x, y])
    n = len(x)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(pooled))
        stat = rbf_mmd2(pooled[perm[:n]], pooled[perm[n:]])
        count += stat >= obs
    return obs, (count + 1) / (n_perm + 1)


def load_model(cfg):
    model = load_backbone(cfg["model"]["arch"], num_classes=3, pretrained=False)
    model.load_state_dict(torch.load(os.path.join(cfg["paths"]["cache"], "baseline.pt"),
                                     map_location="cpu", weights_only=True))
    return model


def verify_all(seed=None, n_boot=200):
    cfg = load_config()
    seed = cfg["seed"] if seed is None else seed
    rng = np.random.default_rng(seed + 7)
    proc = cfg["paths"]["processed_dir"]
    images = np.load(os.path.join(proc, "images_224.npy"))
    index = pd.read_csv(os.path.join(proc, "index.csv"))
    patients = pd.read_csv(cfg["paths"]["patients"])[["patient_id", "gender", "age"]]
    model = load_model(cfg)

    # clean embeddings (cached from step 4)
    emb = np.load(os.path.join(cfg["paths"]["cache"], "embeddings.npz"), allow_pickle=True)
    clean_feats, clean_probs = emb["features"], emb["probs"]

    rows = []
    manifests = sorted(glob.glob(os.path.join(cfg["paths"]["manifests"], "*.csv")))
    manifests = [m for m in manifests if os.path.basename(m) not in ("base_split.csv", "target_split.csv")]

    for mpath in manifests:
        man = pd.read_csv(mpath)
        name = os.path.basename(mpath).replace(".csv", "")
        family = man.family.iloc[0]
        sev = man.severity.iloc[0]
        k = None if family == "none" else int(name.split("sev")[-1])

        # images for this manifest: shifted if the family changes pixels
        if family in ("acquisition", "spurious") and k is not None:
            arr = np.load(os.path.join(cfg["paths"]["cache"], f"shifted_{family}_{k}.npy")).astype(np.float32)
            feats, probs = embed(model, arr)
        else:
            arr = images
            feats, probs = clean_feats, clean_probs

        m = man.merge(patients, on="patient_id", how="left")
        m["pred"] = probs[m.row.values].argmax(1)
        m["feat_idx"] = m.row.values

        id_test = m[m.partition == "id_test"]
        ood_test = m[m.partition == "ood_test"]
        ref_mask = m.partition.isin(["train", "id_val", "id_test"])

        def weighted_dist(df, col):
            w = df.weight.values
            vals = df[col].values
            out = np.array([w[vals == c].sum() for c in range(3)])
            return out / out.sum()

        p_ref = np.bincount(id_test.label.map({c: i for i, c in enumerate(CLASS_NAMES)}), minlength=3) / len(id_test)
        p_ood = weighted_dist(ood_test.assign(lab=ood_test.label_shifted), "lab")

        # classifier accuracy on ID-test (true label) and OOD-test (shifted label, weighted)
        acc_id = (id_test.pred.values == id_test.label_shifted.values).mean()
        w = ood_test.weight.values
        correct = (ood_test.pred.values == ood_test.label_shifted.values).astype(float)
        acc_ood = (correct * w).sum() / w.sum() if w.sum() > 0 else np.nan

        # embedding shift: MMD with weighted resampling of the OOD side
        fx = feats[id_test.feat_idx.values]
        fy_all = feats[ood_test.feat_idx.values]
        if len(fy_all) and w.sum() > 0:
            sx = fx[rng.choice(len(fx), size=min(200, len(fx)), replace=False)]
            sy = weighted_sample(rng, fy_all, w, min(200, len(fy_all)))
            mmd, p_mmd = mmd_permutation_p(sx, sy, rng, n_perm=100)
        else:
            mmd, p_mmd = np.nan, np.nan

        # demographic confounds (weighted)
        def female_share(df):
            ww = df.weight.values
            return float((ww * (df.gender == "Female").values).sum() / ww.sum()) if ww.sum() else np.nan

        def mean_age(df):
            ww = df.weight.values
            return float((ww * df.age.values).sum() / ww.sum()) if ww.sum() else np.nan

        row = {
            "manifest": name, "family": family, "severity": sev,
            "n_id_test": len(id_test), "n_ood_test": len(ood_test),
            "P(Y) ID normal": p_ref[0], "P(Y) ID osteopenia": p_ref[1], "P(Y) ID osteoporosis": p_ref[2],
            "P(Y) OOD normal": p_ood[0], "P(Y) OOD osteopenia": p_ood[1], "P(Y) OOD osteoporosis": p_ood[2],
            "acc ID-test": round(acc_id, 3), "acc OOD-test": round(acc_ood, 3) if not np.isnan(acc_ood) else np.nan,
            "MMD2": round(mmd, 5) if not np.isnan(mmd) else np.nan,
            "MMD p": round(p_mmd, 3) if not np.isnan(p_mmd) else np.nan,
            "female ID": round(female_share(id_test), 3), "female OOD": round(female_share(ood_test), 3),
            "age ID": round(mean_age(id_test), 1), "age OOD": round(mean_age(ood_test), 1),
        }

        if family == "view":
            row["lateral share OOD"] = round(float((ood_test.weight * (ood_test.view == "lateral")).sum() / ood_test.weight.sum()), 3)
        if family == "concept":
            row["realised label change"] = round(float((ood_test.label_shifted != ood_test.label.map({c: i for i, c in enumerate(CLASS_NAMES)})).mean()), 3)
            row["concept cut-off"] = round(float(man.concept_cut.iloc[0]), 3)
        if family == "spurious":
            row["marker rate OOD"] = round(float(ood_test.marker.mean()), 3)
            row["marker-label corr OOD"] = round(float(np.corrcoef(ood_test.marker, ood_test.label_shifted)[0, 1]), 3)
            row["marker rate ID"] = 0.0
        if family == "acquisition" and k is not None:
            orig = images[ood_test.row.values]
            new = arr[ood_test.row.values]
            row["mean abs pixel change"] = round(float(np.abs(new - orig).mean()), 4)
        rows.append(row)
        print(f"{name:18s} acc ID {row['acc ID-test']:.3f}  acc OOD {row['acc OOD-test']}  MMD2 {row['MMD2']}  p {row['MMD p']}")

    out = pd.DataFrame(rows)
    out_dir = cfg["paths"]["results"]
    out.to_csv(os.path.join(out_dir, "verification_table.csv"), index=False)
    with open(os.path.join(out_dir, "verification_table.md"), "w") as f:
        f.write(out.to_markdown(index=False) if hasattr(out, "to_markdown") else out.to_string(index=False))
    return out


if __name__ == "__main__":
    table = verify_all()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(table.T.to_string())
