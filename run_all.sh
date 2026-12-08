#!/usr/bin/env bash
# Rebuild the whole project from the raw zip files, in order.
#
# Usage:  bash run_all.sh            (several hours on a 20-core CPU; the baseline sweep and the detector evaluation are the slow parts)
#         bash run_all.sh --quick    (skips the slow sweeps; for a smoke test)
#
# Inputs:  the lumos_x_*_dcm.zip files in $ZIP_DIR (default ~/Downloads)
#          and lumos_clinical_data.xlsx in the project root.
# Every script is run with `python3 -I` (isolated mode, see Journey/Step-00).
# The script stops at the first error.

set -euo pipefail
cd "$(dirname "$0")"
PY="python3 -I"
QUICK="${1:-}"
ZIP_DIR="${ZIP_DIR:-$HOME/Downloads}"

step() { echo; echo "=== $1"; }

step "0. unit tests on the code (fast)"
# plain python3 here, not -I: pytest is installed in the user site, which -I hides
python3 -m pytest -q tests

step "1. extract the DICOM zip files into datasets/LUMOS/xray (unzip -n: never overwrite)"
mkdir -p datasets/LUMOS/xray
for z in "$ZIP_DIR"/lumos_x_*_dcm.zip; do
  unzip -n -q "$z" -d datasets/LUMOS/xray
done

step "2. prepare clinical and image index files"
$PY scripts/prepare_data.py

step "3. preprocess DICOMs to a 224px cache"
$PY src/preprocess.py --workers 16

step "4. EDA figures and summary"
$PY src/eda.py

step "5. patient-level split (reference / target pools)"
$PY src/split.py

step "6. train the baseline classifier (architecture and seed from configs/config.yaml)"
$PY src/train_baseline.py

step "7. build the five shift families and the no-shift control"
$PY src/shifts.py

step "8. verify each constructed shift"
$PY src/verify.py

if [ "$QUICK" = "--quick" ]; then
  echo "quick mode: stopping before the slow detector sweeps"
  exit 0
fi

step "9. baseline detectors (Part C), 200 draws"
$PY src/baselines.py

step "10. calibrate the shift detector (Part D)"
$PY detector.py --fit

step "11. development evaluation on our held-out OOD partition (Part E stand-in)"
$PY src/evaluate_detector.py --draws 5

echo
echo "done. The hidden-batch evaluation (Part E) is NOT run here: the batches are not in the project."
