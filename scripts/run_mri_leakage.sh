#!/usr/bin/env bash
# The leakage experiment (MRI proposal, baseline ladder: "leakage-permitting variant of this
# pipeline"). Re-trains on an existing feature set three times with a deliberately careless
# harmonisation, then compares each with the strict run. No preprocessing or feature
# extraction: it reuses the features already in data/processed/features/dtiv2_<set>/.
#
#   bash scripts/run_mri_leakage.sh            # feature set fs3
#   bash scripts/run_mri_leakage.sh fs2
#
#   leaky_dx  ComBat fitted on everyone before the split, diagnosis kept as a covariate
#   leaky     ComBat fitted on everyone before the split, age and sex only
#   none      no harmonisation
#
# Results go to data/processed/results/<stamp>_leak_<mode>/, each report headed
# "LEAKAGE EXPERIMENT: do not quote". The controls are expected to catch the leaks; a failed
# control is part of the result here, so the script does not stop on it.
# Log: data/interim/mri_leakage_<set>.log. Plan and results: docs/mri/versions.md.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -n "${VIRTUAL_ENV:-}" ] || { echo "activate the venv first: source .venv/bin/activate"; exit 1; }
fs="${1:-fs3}"
FEAT="data/processed/features/dtiv2_${fs}"
[ -f "$FEAT/t1_features.csv" ] && [ -f "$FEAT/dti_features.csv" ] \
  || { echo "no $fs features in $FEAT - run scripts/run_mri_training.sh $fs first"; exit 1; }
log="data/interim/mri_leakage_${fs}.log"
{
  echo "== $(date) leakage experiment on feature set $fs"
  for mode in leaky_dx leaky none; do
    echo "== harmonisation: $mode"
    python models/mri/src/train_mri.py --labels data/interim/mri_labels_v2.csv \
        --features "$FEAT" --harmonisation "$mode"
  done
  echo "== comparison with the strict runs on $fs"
  python scripts/compare_mri_runs.py --feature-set "$fs"
  echo "== finished $(date)"
} 2>&1 | tee "$log"
exit "${PIPESTATUS[0]}"
