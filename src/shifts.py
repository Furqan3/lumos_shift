"""Step 5: construct the five shift families (plan Part B).

Partitions (GOOD-style), all at the patient level:
  train     = ref_train                       (unshifted reference)
  id_val    = ref_val                         (unshifted reference)
  id_test   = ref_test                        (unshifted reference)
  ood_val   = target_val, with the shift      (50% of the target pool)
  ood_test  = target_test, with the shift     (other 50%, held out)

Each partition is described by image rows with a sampling `weight`. A shift
that changes class mix or view mix is realised by weights, so no patients
have to be thrown away. Batches for the detectors are drawn with these weights.

Families and their severity knob (three levels each):
  acquisition  pixels change (gamma, blur, noise, JPEG). Severity 1, 2, 3.
  view         share of lateral images in the OOD partitions. 0.20, 0.80, 0.95.
  prior        share of Osteoporosis in the OOD partitions. 0.40, 0.50, 0.60.
  concept      label rule changes: osteoporosis cut-off moves so that a target
               fraction of labels changes. Target 0.05, 0.10, 0.20.
  spurious     a corner marker, present in the OOD images. Its link to the label
               is reversed at strength q. 0.60, 0.80, 0.95.
  none         no shift. OOD rows are unshifted target images (sets the FPR).

Run:  python3 -I src/shifts.py
Writes:
  manifests/target_split.csv                 target-pool split into target_val / target_test
  manifests/<family>_sev<k>.csv              one manifest per family and severity (5 partitions)
  results/cache/shifted_<family>_<k>.npy     shifted images, float16, aligned to the index rows
"""
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/.local/lib/python3.10/site-packages"))
sys.path.insert(0, _PROJECT_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402

CLASS_NAMES = ["Normal", "Osteopenia", "Osteoporosis"]
LABEL_TO_CODE = {n: i for i, n in enumerate(CLASS_NAMES)}

LEVELS = {
    "acquisition": [1, 2, 3],
    "view": [0.20, 0.80, 0.95],
    "prior": [0.40, 0.50, 0.60],
    "concept": [0.05, 0.10, 0.20],
    "spurious": [0.60, 0.80, 0.95],
}
MARKER_SIZE = 16  # pixels, square, top-left corner

PARTITION_NAME = {"ref_train": "train", "ref_val": "id_val", "ref_test": "id_test",
                  "target_val": "ood_val", "target_test": "ood_test"}


# ---------------------------------------------------------------- target split
def make_target_split(seed=None):
    """Split the target pool 50/50 by patient, stratified by label."""
    cfg = load_config()
    rng = np.random.default_rng((cfg["seed"] if seed is None else seed) + 1)
    base = pd.read_csv(os.path.join(cfg["paths"]["manifests"], "base_split.csv"))
    tgt = base[base.pool == "target"][["patient_id", "label"]].reset_index(drop=True)
    tgt["role"] = None
    for _, grp in tgt.groupby("label"):
        ids = grp.index.values.copy()
        rng.shuffle(ids)
        half = len(ids) // 2
        tgt.loc[ids[:half], "role"] = "target_val"
        tgt.loc[ids[half:], "role"] = "target_test"
    tgt.to_csv(os.path.join(cfg["paths"]["manifests"], "target_split.csv"), index=False)
    return tgt


# ---------------------------------------------------------------- image shifts
def acquisition_transform(img, severity, rng):
    """A 'new scanner': gamma, blur, noise and JPEG, strength set by severity (1, 2, 3)."""
    gamma = 1.0 + 0.25 * severity
    out = np.power(np.clip(img, 0, 1), gamma)
    sigma = 0.6 * severity
    out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)
    out = out + rng.normal(0, 0.02 * severity, out.shape).astype(np.float32)
    out = np.clip(out, 0, 1)
    quality = int(90 - 20 * severity)
    u8 = (out * 255).round().astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        u8 = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return u8.astype(np.float32) / 255.0


def add_marker(img):
    """Place a bright square in the top-left corner. This is the shortcut."""
    out = img.copy()
    out[:MARKER_SIZE, :MARKER_SIZE] = 1.0
    return out


def concept_threshold_for_fraction(tv, codes_old, target_fraction):
    """Find the osteoporosis cut-off (t_value threshold) that changes about target_fraction of labels.

    The old rule: osteoporosis if t_value <= -2.5. The new rule moves that cut-off
    to the right, so more patients become osteoporosis. Returns the cut-off and
    the realised fraction of changed labels.
    """
    best = None
    for cut in np.round(np.arange(-2.5, -1.0, 0.005), 3):
        new = np.where(tv <= cut, 2, np.where(tv <= -1.0, 1, 0))
        frac = (new != codes_old).mean()
        if best is None or abs(frac - target_fraction) < abs(best[1] - target_fraction):
            best = (cut, frac)
    return best


# ---------------------------------------------------------------- manifests
def _base_rows(index, split, tgt_split):
    """Rows for the reference partitions and the target partitions, before any shift."""
    idx = index.copy()
    idx["row"] = np.arange(len(idx))
    idx = idx.merge(split[["patient_id", "role"]].rename(columns={"role": "base_role"}), on="patient_id", how="left")
    idx = idx.merge(tgt_split[["patient_id", "role"]].rename(columns={"role": "tgt_role"}), on="patient_id", how="left")
    idx["role"] = idx["base_role"].where(idx["base_role"] != "target", idx["tgt_role"])
    idx = idx[idx.role.notna()].copy()
    idx["code"] = idx.label.map(LABEL_TO_CODE)
    return idx


def build_all(seed=None):
    cfg = load_config()
    seed = cfg["seed"] if seed is None else seed
    proc = cfg["paths"]["processed_dir"]
    manifests = cfg["paths"]["manifests"]
    cache = cfg["paths"]["cache"]
    os.makedirs(cache, exist_ok=True)

    images = np.load(os.path.join(proc, f"images_{cfg['preprocess']['image_size']}.npy"))
    index = pd.read_csv(os.path.join(proc, "index.csv"))
    dxa = pd.read_csv(os.path.join(cfg["paths"]["root"], "datasets/LUMOS/clinical/dxa_DO_NOT_USE_AS_INPUT.csv"))
    split = pd.read_csv(os.path.join(manifests, "base_split.csv"))
    tgt_split = make_target_split(seed)

    base = _base_rows(index, split, tgt_split)
    tv_by_patient = dxa.set_index("patient_id")["t_value"]
    base["t_value"] = base.patient_id.map(tv_by_patient)

    summary = []
    for family in ["none"] + list(LEVELS):
        levels = [0] if family == "none" else LEVELS[family]
        for k, sev in enumerate(levels, start=1):
            rng = np.random.default_rng(seed + 100 * list(LEVELS).index(family) + k if family != "none" else seed)
            df = base.copy()
            df["family"] = family
            df["severity"] = sev if family != "none" else 0
            df["partition"] = df.role.map(PARTITION_NAME)
            if family == "none":
                # No-shift control: both OOD partitions are drawn from the REFERENCE pool
                # (ID-val and ID-test patients), as the spec asks. They set the FPR.
                keep = df[df.partition.isin(["train", "id_val", "id_test"])]
                ood_val_copy = keep[keep.partition == "id_val"].assign(partition="ood_val")
                ood_test_copy = keep[keep.partition == "id_test"].assign(partition="ood_test")
                df = pd.concat([keep, ood_val_copy, ood_test_copy], ignore_index=True)
            df["weight"] = 1.0
            df["marker"] = 0
            df["label_shifted"] = df.code
            shifted = images.copy() if family in ("acquisition", "spurious") else None

            ood = df.partition.isin(["ood_val", "ood_test"])
            if family == "acquisition":
                rows = df.loc[ood, "row"].values
                for r in rows:
                    shifted[r] = acquisition_transform(images[r], sev, rng)
            elif family == "view":
                lat = ood & df.view.eq("lateral")
                ap = ood & df.view.eq("AP")
                f = sev
                if lat.sum() and ap.sum():
                    df.loc[lat, "weight"] = f / lat.sum()
                    df.loc[ap, "weight"] = (1 - f) / ap.sum()
                    # unknown-view images keep weight 0 in the OOD partitions
                    df.loc[ood & df.view.eq("unknown"), "weight"] = 0.0
            elif family == "prior":
                cls_pool = df.loc[ood].groupby("code").size()
                q = sev
                share = {2: q, 0: (1 - q) * cls_pool.get(0, 1) / (cls_pool.get(0, 1) + cls_pool.get(1, 1)),
                         1: (1 - q) * cls_pool.get(1, 1) / (cls_pool.get(0, 1) + cls_pool.get(1, 1))}
                for code, target_share in share.items():
                    m = ood & df.code.eq(code)
                    if m.sum():
                        df.loc[m, "weight"] = target_share / m.sum()
            elif family == "concept":
                tv = df.loc[ood, "t_value"].values
                codes_old = df.loc[ood, "code"].values
                cut, realised = concept_threshold_for_fraction(tv, codes_old, sev)
                new_codes = np.where(tv <= cut, 2, np.where(tv <= -1.0, 1, 0))
                df.loc[ood, "label_shifted"] = new_codes
                df["concept_cut"] = cut
                df["concept_realised_fraction"] = realised
            elif family == "spurious":
                # Target patients get a marker bit. Its link to the label is reversed at strength q:
                # P(marker | osteoporosis) = 1 - q, P(marker | not osteoporosis) = q.
                q = sev
                pat = df.loc[ood, ["patient_id", "code"]].drop_duplicates("patient_id")
                p_mark = np.where(pat.code.values == 2, 1 - q, q)
                bit = rng.random(len(pat)) < p_mark
                bit_map = dict(zip(pat.patient_id.values, bit.astype(int)))
                df.loc[ood, "marker"] = df.loc[ood, "patient_id"].map(bit_map).values
                for r in df.loc[ood & df.marker.eq(1), "row"].values:
                    shifted[r] = add_marker(images[r])

            # write the manifest (all five partitions)
            cols = ["patient_id", "row", "partition", "family", "severity", "view", "label",
                    "label_shifted", "weight", "marker"]
            if family == "concept":
                cols += ["concept_cut", "concept_realised_fraction"]
            name = f"{family}_sev{k}" if family != "none" else "none"
            df[cols].to_csv(os.path.join(manifests, f"{name}.csv"), index=False)

            if shifted is not None:
                np.save(os.path.join(cache, f"shifted_{family}_{k}.npy"), shifted.astype(np.float16))

            # quick numbers for the log
            part_counts = df.groupby("partition").size().to_dict()
            summary.append((name, part_counts))
    return summary


if __name__ == "__main__":
    tgt = make_target_split()
    print("target split:", tgt.role.value_counts().to_dict())
    for name, counts in build_all():
        print(f"{name:18s}", counts)
