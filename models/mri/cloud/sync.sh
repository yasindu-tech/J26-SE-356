#!/usr/bin/env bash
# Move code, batches and results between the Mac and the cloud machine (run on the Mac,
# from the repo root). Set these two first, in the same terminal:
#
#     export AWS_HOST=ubuntu@<public IPv4 of the machine>
#     export AWS_KEY=~/.ssh/pd-xai-dti.pem
#
# Then:
#     bash models/mri/cloud/sync.sh code             # pipeline code -> cloud
#     bash models/mri/cloud/sync.sh push batch01     # that batch's NIfTI files -> cloud
#     bash models/mri/cloud/sync.sh pull             # finished results -> Mac
#     bash models/mri/cloud/sync.sh pullcheck        # recheck results -> Mac (separate folder)
#     bash models/mri/cloud/sync.sh t1push           # T1 work lists (make_t1_todo.py) -> cloud
#     bash models/mri/cloud/sync.sh t1pull           # finished T1 results -> Mac
#
# Everything travels over SSH (encrypted). Nothing is uploaded except the code and
# the files listed by make_batch.py.
set -euo pipefail

: "${AWS_HOST:?set AWS_HOST=ubuntu@<ip>}"
: "${AWS_KEY:?set AWS_KEY=<path to .pem>}"
SSH="ssh -i $AWS_KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
# Never list file names: they are PPMI subject and image IDs (CLAUDE.md section 4).
# GNU rsync (brew install rsync) can show one progress line, resume half-sent files and give
# up after 60 s of silence; macOS's built-in openrsync cannot, so it runs quietly instead.
if rsync --version 2>&1 | head -1 | grep -q '^rsync  *version 3'; then
  OPTS=(-a --partial --timeout=60 --info=progress2 --no-inc-recursive)
else
  OPTS=(-a)
  echo "note: macOS built-in rsync: no progress shown, no resume. Better: brew install rsync"
fi
REMOTE="J26-SE-356"
cmd="${1:-}"

case "$cmd" in
  code)
    # Only the MRI pipeline code; -R keeps the repo-relative folders.
    rsync "${OPTS[@]}" -R -e "$SSH" --exclude '__pycache__' \
      models/mri/src/ models/mri/cloud/ "$AWS_HOST:$REMOTE/"
    ;;
  push)
    name="${2:?give the batch name, e.g. batch01}"
    list="data/interim/cloud/${name}_files.txt"
    [ -f "$list" ] || { echo "no $list - run make_batch.py first"; exit 1; }
    echo "uploading $(wc -l < "$list" | tr -d ' ') files of batch $name"
    rsync "${OPTS[@]}" -e "$SSH" --files-from="$list" ./ "$AWS_HOST:$REMOTE/"
    echo "upload finished"
    ;;
  pull)
    # Results only: per-person output folders, batch result tables, run logs.
    rsync "${OPTS[@]}" -e "$SSH" "$AWS_HOST:$REMOTE/data/processed/dti_v2/" data/processed/dti_v2/
    rsync "${OPTS[@]}" -e "$SSH" "$AWS_HOST:$REMOTE/data/interim/cloud/" data/interim/cloud/
    rsync "${OPTS[@]}" -e "$SSH" "$AWS_HOST:$REMOTE/data/interim/runs/" data/interim/runs/
    # downloads made on the cloud (cloud_ingest.sh): their conversion tables and T1 files,
    # so the T1 pipeline, labels and the next download list on the Mac know about them
    rsync "${OPTS[@]}" -e "$SSH" --include='dti_*_conversion.csv' --exclude='*' \
      "$AWS_HOST:$REMOTE/data/interim/" data/interim/
    for list in data/interim/cloud/*_t1_files.txt; do
      [ -s "$list" ] || continue
      echo "T1 files from $(basename "$list" _t1_files.txt)"
      rsync "${OPTS[@]}" -e "$SSH" --files-from="$list" "$AWS_HOST:$REMOTE/" ./
    done
    ;;
  t1push)
    # Only the small work lists; the T1 scans themselves are already on the cloud.
    ls data/interim/t1_todo_part*.csv >/dev/null 2>&1 || { echo "no work lists - run scripts/make_t1_todo.py first"; exit 1; }
    rsync "${OPTS[@]}" -e "$SSH" data/interim/t1_todo_part*.csv "$AWS_HOST:$REMOTE/data/interim/"
    echo "sent $(ls data/interim/t1_todo_part*.csv | grep -vc _results) work lists"
    ;;
  t1pull)
    # T1 outputs (per-person folders; the Mac's existing ones are kept), result tables, logs.
    rsync "${OPTS[@]}" -e "$SSH" "$AWS_HOST:$REMOTE/data/processed/t1/" data/processed/t1/
    rsync "${OPTS[@]}" -e "$SSH" --include='t1_todo_part*_results.csv' --exclude='*' \
      "$AWS_HOST:$REMOTE/data/interim/" data/interim/
    rsync "${OPTS[@]}" -e "$SSH" "$AWS_HOST:$REMOTE/data/interim/cloud/" data/interim/cloud/
    ;;
  pullcheck)
    # Results of a --recheck batch, kept apart from the Mac's own results.
    rsync "${OPTS[@]}" -e "$SSH" "$AWS_HOST:$REMOTE/data/processed/dti_cloudcheck/" \
      data/processed/dti_cloudcheck/
    rsync "${OPTS[@]}" -e "$SSH" "$AWS_HOST:$REMOTE/data/interim/cloud/" data/interim/cloud/
    ;;
  *)
    echo "usage: sync.sh code | push <batch> | pull | pullcheck | t1push | t1pull"
    exit 2
    ;;
esac
