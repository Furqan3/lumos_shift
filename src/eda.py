"""Step 2: exploratory data analysis (plan Part A.1).

Produces figures in results/figures/ and a text summary in results/eda_summary.txt.
Every number in the summary is computed here, so the notes can quote it directly.

Run:  python3 -I src/eda.py
"""
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/.local/lib/python3.10/site-packages"))
sys.path.insert(0, _PROJECT_ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402

LABEL_ORDER = ["Normal", "Osteopenia", "Osteoporosis"]


def main():
    cfg = load_config()
    fig_dir = os.path.join(cfg["paths"]["results"], "figures")
    os.makedirs(fig_dir, exist_ok=True)
    lines = []

    def out(text=""):
        print(text)
        lines.append(text)

    patients = pd.read_csv(cfg["paths"]["patients"])
    index = pd.read_csv(cfg["paths"]["dicom_index"])

    # ---- 1. class counts (patient level and image level) ----
    out("== 1. Class counts")
    pc = patients.label.value_counts().reindex(LABEL_ORDER)
    out(f"patients per class: {pc.to_dict()}  (total {pc.sum()})")
    per_img = index.merge(patients[["patient_id", "label"]], on="patient_id", suffixes=("_idx", ""))
    ic = per_img.label.value_counts().reindex(LABEL_ORDER)
    out(f"images per class:   {ic.to_dict()}  (total {ic.sum()})")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(LABEL_ORDER, pc.values, color=["#4C8C4A", "#E0A030", "#C0392B"])
    ax[0].set_title("Patients per class")
    ax[1].bar(LABEL_ORDER, ic.values, color=["#4C8C4A", "#E0A030", "#C0392B"])
    ax[1].set_title("Images per class")
    for a in ax:
        a.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "eda_class_counts.png"), dpi=110)
    plt.close(fig)

    # ---- 2. sex, age and BMI by class ----
    out("\n== 2. Sex, age and BMI by class")
    out(pd.crosstab(patients.label, patients.gender).reindex(LABEL_ORDER).to_string())
    summ = patients.groupby("label")[["age", "BMI"]].agg(["mean", "std", "min", "max"]).reindex(LABEL_ORDER)
    out(summ.round(1).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for lab, color in zip(LABEL_ORDER, ["#4C8C4A", "#E0A030", "#C0392B"]):
        sub = patients[patients.label == lab]
        ax[0].hist(sub.age, bins=20, alpha=0.5, label=lab, color=color)
        ax[1].hist(sub.BMI.dropna(), bins=20, alpha=0.5, label=lab, color=color)
    ax[0].set_title("Age by class")
    ax[1].set_title("BMI by class")
    ax[0].legend()
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "eda_age_bmi.png"), dpi=110)
    plt.close(fig)

    # ---- 3. views and images per patient ----
    out("\n== 3. Views and images per patient")
    tagged = index.view_position.isin(["AP", "LL", "RL"])
    out(f"view_position tagged: {tagged.sum()} of {len(index)}")
    out(f"resolved view counts: {index.get('view', pd.Series(dtype=str)).value_counts().to_dict()}")
    per_patient = index.groupby("patient_id").size()
    out(f"images per patient: {per_patient.value_counts().sort_index().to_dict()}")
    out(f"patients with images: {per_patient.size} of {len(patients)}")
    fig, ax = plt.subplots(figsize=(6, 4))
    per_patient.value_counts().sort_index().plot.bar(ax=ax, color="#4A6FA5")
    ax.set_title("Images per patient")
    ax.set_xlabel("images")
    ax.set_ylabel("patients")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "eda_images_per_patient.png"), dpi=110)
    plt.close(fig)

    # ---- 4. missing values ----
    out("\n== 4. Missing values (patients, non-DXA columns)")
    cols = ["age", "gender", "height", "weight", "BMI", "label"]
    miss = patients[cols].isna().sum()
    out(miss.to_string())

    with open(os.path.join(cfg["paths"]["results"], "eda_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nwrote results/eda_summary.txt and 4 figures")


if __name__ == "__main__":
    main()
