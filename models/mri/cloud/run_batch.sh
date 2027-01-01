#!/usr/bin/env bash
# Process one uploaded batch on the cloud machine. Start it inside tmux so it keeps
# running when your laptop disconnects:
#
#     tmux new -s dti
#     bash ~/J26-SE-356/models/mri/cloud/run_batch.sh batch01          # 4 people x 2 threads
#     bash ~/J26-SE-356/models/mri/cloud/run_batch.sh batch01 8 1      # 8 people x 1 thread
#     bash ~/J26-SE-356/models/mri/cloud/run_batch.sh check01 4 2 data/processed/dti_cloudcheck
#     (detach: Ctrl-b then d    reattach later: tmux attach -t dti)
#
# Recipe v2 (denoising + Gibbs removal + eddy_quad QC), full eddy profile, outlier
# replacement on, 2 mm target voxel: the same command the Mac would run. Only the
# parallelism differs, which does not change the results.
set -euo pipefail

name="${1:?give the batch name, e.g. batch01}"
# On a GPU machine FSL's `eddy` runs its CUDA version by itself; CPU threads then do not
# apply to eddy, so the default is 1 thread per person (each person's cleaning step still
# uses one CPU, so 4 people at once fits a 4-vCPU g4dn.xlarge).
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  gpu="yes"; default_threads=1
else
  gpu="no"; default_threads=2
fi
jobs="${2:-4}"      # people at the same time
threads="${3:-$default_threads}"   # eddy CPU threads per person (CPU machines only)
out="${4:-data/processed/dti_v2}"  # recheck batches: data/processed/dti_cloudcheck
REPO="$HOME/J26-SE-356"
table="data/interim/cloud/${name}_table.csv"
results="data/interim/cloud/${name}_results.csv"
logfile="data/interim/cloud/${name}_run.log"

export FSLDIR="$HOME/fsl"
# shellcheck disable=SC1091
[ -f "$FSLDIR/etc/fslconf/fsl.sh" ] && source "$FSLDIR/etc/fslconf/fsl.sh"
export FSLOUTPUTTYPE="${FSLOUTPUTTYPE:-NIFTI_GZ}"
export PATH="$FSLDIR/share/fsl/bin:$PATH:$FSLDIR/bin"  # bin: minimal FSL install
# Keep the other steps (ANTs registration, numpy) from each grabbing every CPU.
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$threads"
export OMP_NUM_THREADS="$threads"
export OPENBLAS_NUM_THREADS="$threads"

cd "$REPO"
[ -f "$table" ] || { echo "no $table - push the batch first"; exit 1; }
echo "batch $name: $jobs people at once x $threads eddy threads, GPU: $gpu, started $(date)" | tee -a "$logfile"
[ "$gpu" = "yes" ] && nvidia-smi -L | tee -a "$logfile"
SECONDS=0
# --delete-inputs: after a person passes every check, their uploaded NIfTI is removed
# here on the cloud disk (the Mac keeps its own copy).
.venv/bin/python models/mri/src/preprocess_dti.py \
  --preproc v2 \
  --table "$table" \
  --results "$results" \
  --out "$out" \
  --jobs "$jobs" \
  --eddy-threads "$threads" \
  --delete-inputs \
  2>&1 | tee -a "$logfile" || true
echo "batch $name finished $(date), took $((SECONDS / 60)) min" | tee -a "$logfile"
echo "Next, on the Mac: bash models/mri/cloud/sync.sh pull"
