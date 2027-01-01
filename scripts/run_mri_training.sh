#!/usr/bin/env bash
# The MRI model on recipe v2, in one go (run on the Mac, repo root, venv active, after
# `sync.sh t1pull`):
#
#   1. merge the cloud T1 results into the T1 table
#   2. the label file (cohort_v2: group, sex, age) for everyone with a DTI v2 result
#   3. T1 and DTI v2 features for one feature set, into data/processed/features/dtiv2_<set>/
#   4. cross-validated training: baseline ladder, ComBat inside each fold, site gate and
#      label-permutation control, and the fusion-vs-each-part comparison (train_mri.py;
#      an INVALID run exits with an error)
#
#   bash scripts/run_mri_training.sh          # feature set fs2 (default)
#   bash scripts/run_mri_training.sh fs1      # the original 8 regions, for comparison
#
# Every output gets a manifest.json (code version, input fingerprints, settings, counts); see
# docs/mri/versions.md. The log is data/interim/mri_training_v2_<set>.log. Prints counts and
# metrics only. Nothing under data/ is committed (CLAUDE.md section 4).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -n "${VIRTUAL_ENV:-}" ] || { echo "activate the venv first: source .venv/bin/activate"; exit 1; }
fs="${1:-fs2}"
FEAT="data/processed/features/dtiv2_${fs}"
log="data/interim/mri_training_v2_${fs}.log"
mkdir -p "$FEAT"

{
  echo "== $(date) MRI training, recipe v2, feature set $fs"
  echo "== 1/4 T1 results"
  python models/mri/cloud/merge_t1_results.py
  echo "== 2/4 labels"
  python scripts/make_mri_labels.py
  echo "== 3/4 features ($fs) -> $FEAT"
  python models/mri/src/t1_features.py --feature-set "$fs" --out "$FEAT/t1_features.csv" | tail -3
  python models/mri/src/dti_features.py --feature-set "$fs" --dti-dir data/processed/dti_v2 \
      --results data/interim/dti_v2/dti_preprocess_table.csv \
      --out "$FEAT/dti_features.csv" | tail -3
  echo "== 4/4 training"
  python models/mri/src/train_mri.py --labels data/interim/mri_labels_v2.csv --features "$FEAT"
  echo "== finished $(date)"
} 2>&1 | tee "$log"
exit "${PIPESTATUS[0]}"
