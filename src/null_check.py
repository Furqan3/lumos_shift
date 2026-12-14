"""False-alarm check of detect() on FRESH no-shift batches.

Calibration (detector.py --fit) used no-shift batches from the id_val patients.
This check draws no-shift batches from the id_test patients, which were never used
for calibration, and reports how often detect() fires. Target: 5%.

Run: python3 -I src/null_check.py [--draws 100]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
from detector import detect  # noqa: E402
from src.config import load_config  # noqa: E402
from src.model import load_backbone  # noqa: E402


def main(draws):
    torch.set_num_threads(8)
    cfg = load_config()
    model = load_backbone(cfg["model"]["arch"], num_classes=3, pretrained=False)
    model.load_state_dict(torch.load(os.path.join(cfg["paths"]["cache"], "baseline.pt"),
                                     map_location="cpu", weights_only=True))
    model.eval()
    images = np.load(os.path.join(cfg["paths"]["processed_dir"], "images_224.npy"))
    man = pd.read_csv(os.path.join(cfg["paths"]["manifests"], "none.csv"))
    train_rows = man.query("partition == 'train'").row.values
    test_rows = man.query("partition == 'id_test'").row.values
    rng = np.random.default_rng(cfg["seed"] + 777)

    out = {}
    for n in (50, 100):
        fired, pvals = 0, []
        for _ in range(draws):
            ref = images[rng.choice(train_rows, 200, replace=False)]
            batch = images[rng.choice(test_rows, n, replace=False)]
            res = detect(ref, batch, model)
            fired += int(res["shift_detected"])
            pvals.append(res["p_value"])
        out[f"n{n}"] = {"draws": draws, "false_alarm_rate": fired / draws,
                        "median_p": float(np.median(pvals))}
        print(f"n={n}: false-alarm rate {fired}/{draws} = {fired / draws:.2f}, "
              f"median p {np.median(pvals):.3f}", flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/null_check.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=100)
    main(ap.parse_args().draws)
