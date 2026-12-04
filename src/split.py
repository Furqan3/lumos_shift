"""Step 3: base patient split (plan A.2).

Splits PATIENTS (never images) into:
  reference pool (50%) -> the classifier is trained here, and the ID partitions come from here
    ref_train  70%  classifier training
    ref_val    15%  early stopping; also ID-val for the shifts
    ref_test   15%  ID-test; never used in training
  target pool (50%) -> the OOD source for the shifts in Part B

Stratified on the label, so every piece has roughly the same class mix.
Only patients with at least one image are included (see Journey/Step-03).

Run:  python3 -I src/split.py
Output: manifests/base_split.csv  (patient_id, label, pool, role)
"""
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/.local/lib/python3.10/site-packages"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402

REFERENCE_ROLES = {"ref_train": 0.70, "ref_val": 0.15, "ref_test": 0.15}


def _stratified_assign(df, fractions, rng):
    """Assign each row a role so each label is split by the given fractions.

    Within each label, shuffle the patients with the seeded rng, then cut the
    shuffled list at the cumulative fractions. Rounding goes to the first roles.
    """
    roles = list(fractions)
    out = pd.Series(index=df.index, dtype=object)
    for _, group in df.groupby("label"):
        ids = group.index.values.copy()
        rng.shuffle(ids)
        n = len(ids)
        counts = {r: int(round(f * n)) for r, f in fractions.items()}
        # fix rounding so the counts add up exactly
        diff = n - sum(counts.values())
        counts[roles[0]] += diff
        start = 0
        for r in roles:
            out.loc[ids[start:start + counts[r]]] = r
            start += counts[r]
    return out


def make_base_split(seed=None):
    cfg = load_config()
    seed = cfg["seed"] if seed is None else seed
    rng = np.random.default_rng(seed)

    patients = pd.read_csv(cfg["paths"]["patients"])
    index = pd.read_csv(cfg["paths"]["dicom_index"])
    imaged = set(index.patient_id)
    df = patients[patients.patient_id.isin(imaged)][["patient_id", "label"]].reset_index(drop=True)

    # 1. reference vs target, 50/50, stratified by label
    ref_frac = cfg["split"]["reference_fraction"]
    pool = _stratified_assign(df, {"reference": ref_frac, "target": 1 - ref_frac}, rng)
    df["pool"] = pool

    # 2. inside the reference pool: train / val / test, 70/15/15, stratified by label
    ref = df[df.pool == "reference"].copy()
    ref["role"] = _stratified_assign(ref, REFERENCE_ROLES, rng)
    df.loc[ref.index, "role"] = ref["role"]
    df.loc[df.pool == "target", "role"] = "target"

    out_path = os.path.join(cfg["paths"]["manifests"], "base_split.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def summarise(df):
    lines = []
    lines.append(f"patients included: {len(df)} (with at least one image)")
    lines.append("\npatients per pool and role:")
    lines.append(df.groupby(["pool", "role"]).size().to_string())
    lines.append("\nclass mix (% of pool):")
    mix = pd.crosstab(df.pool, df.label, normalize="index").mul(100).round(1)
    lines.append(mix.to_string())
    lines.append("\nclass counts:")
    lines.append(pd.crosstab(df.role, df.label).to_string())
    return "\n".join(lines)


if __name__ == "__main__":
    df = make_base_split()
    print(summarise(df))
