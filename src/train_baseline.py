"""Step 4: train the baseline classifier, extract embeddings, and report accuracy.

Plan items A.3 (train), A.4 (embeddings), A.5 (check it actually learns).

Uses only the base split. The classifier sees ref_train for learning and
ref_val for early stopping. ref_test is held out and reported at the end.
Target-pool images are never touched here.

Run:  python3 -I src/train_baseline.py [--arch resnet50]
Writes:
  results/cache/candidates/<arch>_s<seed>/baseline.pt     (ignored by git)
  results/cache/candidates/<arch>_s<seed>/embeddings.npz  (ignored by git; features, probs, ids, roles)
  results/candidates/<arch>_s<seed>_report.txt            (accuracy, confusion matrix)
  results/figures/baseline_confusion.png
"""
import argparse
import os
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/.local/lib/python3.10/site-packages"))
sys.path.insert(0, _PROJECT_ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.config import load_config  # noqa: E402
from src.model import embed, load_backbone, train  # noqa: E402

CLASS_NAMES = ["Normal", "Osteopenia", "Osteoporosis"]
LABEL_TO_CODE = {name: i for i, name in enumerate(CLASS_NAMES)}


def load_data(cfg):
    images = np.load(os.path.join(cfg["paths"]["processed_dir"], f"images_{cfg['preprocess']['image_size']}.npy"))
    index = pd.read_csv(os.path.join(cfg["paths"]["processed_dir"], "index.csv"))
    split = pd.read_csv(os.path.join(cfg["paths"]["manifests"], "base_split.csv"))
    index = index.merge(split[["patient_id", "pool", "role"]], on="patient_id", how="left")
    assert len(index) == len(images), "index and image array are out of step"
    index["code"] = index.label.map(LABEL_TO_CODE)
    return images, index


def main(arch=None, seed=None):
    cfg = load_config()
    arch = arch or cfg["model"]["arch"]
    seed = cfg["seed"] if seed is None else seed
    torch.set_num_threads(os.cpu_count())
    images, index = load_data(cfg)
    # every architecture gets its own folder, so candidates never overwrite each other.
    # the chosen one is copied to the canonical paths that the later steps read.
    tag = f"{arch}_s{seed}"  # one folder per (architecture, seed)
    cache = os.path.join(cfg["paths"]["cache"], "candidates", tag)
    os.makedirs(cache, exist_ok=True)
    report_dir = os.path.join(cfg["paths"]["results"], "candidates")
    os.makedirs(report_dir, exist_ok=True)
    report = []

    def log(msg):
        print(msg)
        report.append(msg)

    train_mask = (index.role == "ref_train").values
    val_mask = (index.role == "ref_val").values
    test_mask = (index.role == "ref_test").values
    log(f"images: train {train_mask.sum()}, val {val_mask.sum()}, test {test_mask.sum()} "
        f"(target pool {(index.pool == 'target').sum()} not used here)")

    log(f"architecture: {arch}")
    model = load_backbone(arch, num_classes=3, pretrained=cfg["model"]["pretrained"])
    t0 = time.time()
    model = train(
        model,
        images[train_mask], index.code.values[train_mask],
        images[val_mask], index.code.values[val_mask],
        cfg, seed, log=log,
    )
    log(f"training time: {time.time() - t0:.0f}s")
    torch.save(model.state_dict(), os.path.join(cache, "baseline.pt"))

    feats, probs = embed(model, images)
    np.savez(
        os.path.join(cache, "embeddings.npz"),
        features=feats, probs=probs,
        codes=index.code.values, patient_id=index.patient_id.values,
        view=index.view.values, role=index.role.values, pool=index.pool.values,
    )

    # ---- A.5: does the model actually learn? ----
    pred = probs.argmax(1)
    true = index.code.values
    for name, mask in [("ref_train", train_mask), ("ref_val", val_mask), ("ref_test (ID test)", test_mask)]:
        acc = (pred[mask] == true[mask]).mean()
        log(f"image-level accuracy, {name}: {acc:.3f}")

    # patient-level: average the probabilities over each patient's images
    df = pd.DataFrame(probs, columns=CLASS_NAMES)
    df["patient_id"] = index.patient_id.values
    df["true"] = index.code.values
    df["role"] = index.role.values
    pat = df.groupby("patient_id").agg({**{c: "mean" for c in CLASS_NAMES}, "true": "first", "role": "first"})
    pat["pred"] = pat[CLASS_NAMES].values.argmax(1)
    for role in ["ref_train", "ref_val", "ref_test"]:
        sub = pat[pat.role == role]
        log(f"patient-level accuracy, {role}: {(sub.pred == sub.true).mean():.3f} (n={len(sub)})")

    chance = 1 / 3
    log(f"chance level (3 classes): {chance:.3f}")

    sub = index[test_mask]
    cm = pd.crosstab(
        pd.Series(np.array(CLASS_NAMES)[true[test_mask]], name="true"),
        pd.Series(np.array(CLASS_NAMES)[pred[test_mask]], name="predicted"),
    ).reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0)
    log("\nconfusion matrix on ref_test (image level):")
    log(cm.to_string())

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_NAMES, rotation=20)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm.values[i, j], ha="center", va="center")
    ax.set_title("ref_test confusion (images)")
    fig.tight_layout()
    fig.savefig(os.path.join(cfg["paths"]["results"], "figures", "baseline_confusion.png"), dpi=110)
    plt.close(fig)

    with open(os.path.join(report_dir, f"{tag}_report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default=None, help="resnet18 | resnet34 | resnet50 (default: config)")
    ap.add_argument("--seed", type=int, default=None, help="training seed (default: config)")
    a = ap.parse_args()
    main(a.arch, a.seed)
