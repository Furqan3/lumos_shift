"""Prepare the LUMOS dataset for the CS-871 dataset-shift project.

Inputs
  lumos_clinical_data.xlsx                     (sheet 'meta', 803 patients)
  datasets/LUMOS/xray/lumos_x_NNN/*.Dcm        (extracted from the lumos_x_*_dcm.zip files)

Outputs (under datasets/LUMOS/)
  clinical/patients.csv                  non-DXA features + label. Allowed model inputs.
  clinical/dxa_DO_NOT_USE_AS_INPUT.csv   DXA columns. Kept ONLY to verify the label.
  image_index.csv                        one row per DICOM file: patient, view, size, label.

Run:  python3 -I scripts/prepare_data.py
(-I isolates the interpreter from the extracted data. Here the script only reads
 DICOM headers with pydicom, and it never imports anything from the data folders.)
"""
import glob
import os
import re
import sys

# -I drops the user site-packages, where pydicom/pandas are installed here.
sys.path.insert(0, os.path.expanduser("~/.local/lib/python3.10/site-packages"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pydicom  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LUMOS = os.path.join(ROOT, "datasets", "LUMOS")
XLSX = os.path.join(ROOT, "lumos_clinical_data.xlsx")
XRAY_DIR = os.path.join(LUMOS, "xray")
CLIN_DIR = os.path.join(LUMOS, "clinical")

LABELS = {0: "Normal", 1: "Osteopenia", 2: "Osteoporosis"}
DXA_PREFIX = re.compile(r"^(bmd|bmc|s_|t_value|T_|Z_|avgh_|avgw_)")


def build_clinical():
    os.makedirs(CLIN_DIR, exist_ok=True)
    meta = pd.read_excel(XLSX, sheet_name="meta")
    meta["patient_id"] = meta["patient_id"].astype(int)

    feats = meta[["patient_id", "age", "gender", "ethnicity", "height", "weight", "BMI"]].copy()
    feats["label_code"] = meta["Osteoporosis"].astype(int)
    feats["label"] = feats["label_code"].map(LABELS)
    feats.to_csv(os.path.join(CLIN_DIR, "patients.csv"), index=False)

    dxa_cols = [c for c in meta.columns if DXA_PREFIX.match(c)]
    meta[["patient_id", "Osteoporosis"] + dxa_cols].to_csv(
        os.path.join(CLIN_DIR, "dxa_DO_NOT_USE_AS_INPUT.csv"), index=False)

    # Verify the label against the WHO T-score rule, using the lowest T across levels.
    t_cols = [c for c in meta.columns if c.startswith("T_")]
    tmin = meta[t_cols].min(axis=1)
    who = np.select([tmin <= -2.5, tmin <= -1.0], [2, 1], default=0)
    ok = tmin.notna()
    agree = (who[ok] == meta.loc[ok, "Osteoporosis"].values).mean()

    print("== clinical")
    print("patients:", len(feats), "| unique ids:", feats.patient_id.nunique())
    print("label counts:", feats.label.value_counts().to_dict())
    print("female share: %.1f%%" % (100 * (feats.gender == "Female").mean()))
    print("missing values per column (non-DXA):", feats.isna().sum()[lambda s: s > 0].to_dict() or "none")
    print("label vs WHO rule on min(T): %.1f%% agree" % (100 * agree))
    tv = meta["t_value"]
    tv_ok = tv.notna()
    tv_who = np.select([tv <= -2.5, tv <= -1.0], [2, 1], default=0)
    print("label vs WHO rule on t_value: %.1f%% agree (label is DXA-derived; DXA stays out of model inputs)"
          % (100 * (tv_who[tv_ok] == meta.loc[tv_ok, "Osteoporosis"].values).mean()))
    return feats


def build_image_index(feats):
    rows, missing_dirs = [], []
    for pid in feats.patient_id:
        folder = os.path.join(XRAY_DIR, f"lumos_x_{pid:03d}")
        if not os.path.isdir(folder):
            missing_dirs.append(pid)
            continue
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(".dcm"):
                continue
            path = os.path.join(folder, fname)
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
            rows.append({
                "patient_id": pid,
                "file": os.path.relpath(path, ROOT),
                "view_position": str(getattr(ds, "ViewPosition", "") or ""),
                "laterality": str(getattr(ds, "ImageLaterality", "") or ""),
                "rows": int(getattr(ds, "Rows", 0) or 0),
                "cols": int(getattr(ds, "Columns", 0) or 0),
            })
    idx = pd.DataFrame(rows).merge(feats[["patient_id", "label"]], on="patient_id", how="left")

    # Resolve a view label. DICOM ViewPosition (AP / LL / RL) wins when present.
    # Otherwise fall back to the filename suffix (_1 -> AP, _2 -> lateral). This
    # fallback is only ~88% accurate on the tagged files, so view_source is kept.
    suffix = idx.file.str.extract(r"_(\d+)\.dcm$", flags=re.IGNORECASE)[0]
    tagged = idx.view_position.isin(["AP", "LL", "RL"])
    idx["view"] = np.where(tagged, np.where(idx.view_position == "AP", "AP", "lateral"),
                           np.where(suffix == "1", "AP", np.where(suffix == "2", "lateral", "unknown")))
    idx["view_source"] = np.where(tagged, "dicom_ViewPosition", "filename_suffix_fallback")
    idx.to_csv(os.path.join(LUMOS, "image_index.csv"), index=False)

    print("\n== images")
    print("dicom files indexed:", len(idx), "(project spec says 1,620)")
    print("patients with >=1 image:", idx.patient_id.nunique(), "/", len(feats))
    print("patients with no folder:", missing_dirs or "none")
    print("images per patient:", idx.groupby("patient_id").size().value_counts().sort_index().to_dict())
    print("ViewPosition values:", idx.view_position.value_counts(dropna=False).to_dict())
    print("Laterality values:", idx.laterality.value_counts(dropna=False).to_dict())
    print("image sizes (rows x cols):", idx.groupby(["rows", "cols"]).size().to_dict())
    return idx


if __name__ == "__main__":
    feats = build_clinical()
    build_image_index(feats)
