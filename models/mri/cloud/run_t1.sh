#!/usr/bin/env bash
# Run T1 preprocessing on the cloud: N work lists side by side, then (optionally) stop the
# machine. The lists come from the Mac (scripts/select_t1_series.py --parts N), sent with sync.sh.
#
#   bash models/mri/cloud/run_t1.sh 4                  # 4 lists at once, machine stays on
#   bash models/mri/cloud/run_t1.sh 4 --stop           # ... and stop the machine 10 min after
#   bash models/mri/cloud/run_t1.sh 4 --at-once 2      # all 4 lists, but only 2 at a time
#
# Memory: SynthStrip and ANTs registration each need a few GB. With 4 at once on a 16 GB
# machine they can run out (SynthStrip "exit 137"). --at-once 2 avoids that. Running again
# is safe: people already finished are skipped, so only the failed and the unstarted run.
#
# Same tools as the Mac, so new people are processed like the first 94: FSL 6.0.7.23 (FAST +
# MNI152 template, from install_fsl_minimal.sh), ANTs via antspyx 0.6.3 (the venv), and the
# SynthStrip Docker image freesurfer/synthstrip:1.8 called through ~/synthstrip-docker.
# Run it inside tmux. Logs: data/interim/cloud/t1_part<i>.log. Prints counts only.
set -euo pipefail

parts="${1:?usage: run_t1.sh <number of lists> [--stop] [--at-once N]}"
shift
stop=""
at_once="$parts"
while [ $# -gt 0 ]; do
  case "$1" in
    --stop) stop="--stop" ;;
    --at-once) at_once="${2:?--at-once needs a number}"; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
cd "$HOME/J26-SE-356"

export FSLDIR="$HOME/fsl"
[ -f "$FSLDIR/etc/fslconf/fsl.sh" ] && source "$FSLDIR/etc/fslconf/fsl.sh"
export FSLOUTPUTTYPE="${FSLOUTPUTTYPE:-NIFTI_GZ}"
export PATH="$FSLDIR/share/fsl/bin:$PATH:$FSLDIR/bin"
threads=$(( $(nproc) / at_once )); [ "$threads" -lt 1 ] && threads=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$threads" OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"

echo "== checks"
fail=0
command -v fast >/dev/null && echo "FSL fast: yes" || { echo "FSL fast: MISSING (run install_fsl_minimal.sh 6.0.7.23)"; fail=1; }
[ -f "$FSLDIR/data/standard/MNI152_T1_1mm_brain.nii.gz" ] && echo "MNI152 template: yes" \
  || { echo "MNI152 template: MISSING (run install_fsl_minimal.sh 6.0.7.23)"; fail=1; }
[ -f "$HOME/synthstrip-docker" ] && echo "SynthStrip wrapper: yes" \
  || { echo "SynthStrip wrapper: MISSING (copy ~/synthstrip-docker from the Mac)"; fail=1; }
if docker info >/dev/null 2>&1; then
  echo "Docker: yes"
  docker image inspect freesurfer/synthstrip:1.8 >/dev/null 2>&1 || docker pull freesurfer/synthstrip:1.8
  echo "SynthStrip image: $(docker image inspect -f '{{.RepoTags}}' freesurfer/synthstrip:1.8)"
else
  echo "Docker: not usable by this user. Run: sudo usermod -aG docker \$USER  then log out and in"; fail=1
fi
.venv/bin/python -c "import ants; print('antspyx', ants.__version__, '(Mac: 0.6.3)')"
for i in $(seq 1 "$parts"); do
  [ -f "data/interim/t1_todo_part$i.csv" ] || { echo "missing data/interim/t1_todo_part$i.csv (send it from the Mac)"; fail=1; }
done
[ "$fail" = 0 ] || { echo "fix the items above, then run this again"; exit 1; }

echo "== $parts lists, at most $at_once at a time, $threads threads each, $(date -u +%H:%M) UTC"
run_list() {
  local i="$1"
  # a new log each time, so an earlier attempt's log is kept next to it
  local log="data/interim/cloud/t1_part$i.log"
  [ -f "$log" ] && mv "$log" "data/interim/cloud/t1_part${i}_$(date -u +%m%d_%H%M%S).log"
  .venv/bin/python models/mri/src/preprocess_t1.py \
      --table "data/interim/t1_todo_part$i.csv" \
      --results "data/interim/t1_todo_part${i}_results.csv" \
      > "$log" 2>&1 || true
  echo "list $i: $(grep -h 'T1 preprocessing:' "$log" | tail -1)"
}
running=0
for i in $(seq 1 "$parts"); do
  if [ "$running" -ge "$at_once" ]; then
    wait -n || true
    running=$((running - 1))
  fi
  run_list "$i" &
  running=$((running + 1))
done
wait
echo "== all lists finished $(date -u +%H:%M) UTC"

if [ "$stop" = "--stop" ]; then
  echo "Stopping the machine in 10 min (Ctrl+c to cancel)."
  sleep 600
  sudo shutdown -h now
fi
