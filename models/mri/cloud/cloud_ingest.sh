#!/usr/bin/env bash
# Download one IDA zip straight onto the cloud machine and convert it, then delete the raw files.
# Run inside tmux on the cloud machine:
#
#     bash ~/J26-SE-356/models/mri/cloud/cloud_ingest.sh cloud01 "<zip link copied from IDA>"
#
# The link must be copied in the PROXY Chrome window (IDA only serves a download to the
# internet address that started it; through the proxy that address is this machine's).
# The link works like a password: paste it only here, never into a chat.
#
# Steps:  download -> unzip -> delete zip -> convert_dicom.py (same dcm2niix as the Mac)
#         -> delete DICOMs -> list the new T1 files for the Mac to pull.
# Temporary files go to the machine's local SSD (/opt/dlami/nvme, wiped on every stop) when
# it exists, so the main disk only keeps the converted NIfTI files and results.
# Prints counts only; subject IDs stay in the files under data/ (never committed).
set -euo pipefail

name="${1:?give a name for this download, e.g. cloud01}"
link="${2:?give the zip link copied from IDA (in quotes)}"
[[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "name: letters, digits, - and _ only"; exit 2; }
REPO="$HOME/J26-SE-356"
EXPECT_DCM2NIIX="v1.0.20260724"   # the Mac's version: conversions must match it
cd "$REPO"
export PATH="$REPO/.venv/bin:$PATH"   # dcm2niix is installed in the project's venv

# read the version text first: dcm2niix -v exits non-zero, and grep -q in a pipe would
# make it look like a failure under "set -o pipefail"
dcm_version="$(dcm2niix -v 2>&1 || true)"
if [[ "$dcm_version" != *"$EXPECT_DCM2NIIX"* ]]; then
  echo "dcm2niix is not $EXPECT_DCM2NIIX (found: $(grep -io 'v1\.0\.[0-9]*' <<<"$dcm_version" | head -1))."
  echo "Install it: ~/.local/bin/uv pip install --python .venv/bin/python dcm2niix==${EXPECT_DCM2NIIX#v} pydicom==3.0.2"
  exit 2
fi

if [ -d /opt/dlami/nvme ]; then
  SCRATCH=/opt/dlami/nvme/ingest
  sudo mkdir -p "$SCRATCH" && sudo chown "$USER:$USER" "$SCRATCH"
else
  SCRATCH="$HOME/ingest_scratch"
  mkdir -p "$SCRATCH"
fi
zip="$SCRATCH/$name.zip"
raw="$SCRATCH/$name"
table="data/interim/dti_${name}_conversion.csv"
log="data/interim/cloud/${name}_ingest.log"
mkdir -p data/interim/cloud
echo "ingest $name started $(date)" | tee -a "$log"

echo "== 1/4 download (resumes if interrupted: just run the same command again)"
curl -L --fail --retry 10 --retry-all-errors --retry-delay 10 -C - -o "$zip" "$link"
bytes=$(stat -c %s "$zip")
if [ "$bytes" -lt 1000000 ]; then
  echo "The download is only $bytes bytes: IDA sent a message instead of scans:"
  unzip -p "$zip" README.txt 2>/dev/null || true
  echo "(Was the link copied in the proxy Chrome window, and is it fresh?)"
  rm -f "$zip"
  exit 1
fi
echo "downloaded $((bytes / 1000000)) MB" | tee -a "$log"

echo "== 2/4 unzip, then delete the zip"
rm -rf "$raw" && mkdir -p "$raw"
unzip -q "$zip" -d "$raw"
rm -f "$zip"
# IDA zips hold PPMI/<subject>/<series>/<date>/I<id>/*.dcm (plus metadata XML files)
scans="$raw"
[ -d "$raw/PPMI" ] && scans="$raw/PPMI"
echo "unzipped: $(find "$scans" -name '*.dcm' | wc -l) DICOM files" | tee -a "$log"

echo "== 3/4 convert DICOM -> NIfTI into $table"
.venv/bin/python models/mri/src/convert_dicom.py \
  --raw-dir "$scans" --metadata-dir "$raw" --table "$table" >> "$log" 2>&1 || true
.venv/bin/python - "$table" "$name" <<'PY' | tee -a "$log"
import sys
from pathlib import Path
import pandas as pd
table, name = Path(sys.argv[1]), sys.argv[2]
if not table.exists():
    sys.exit("conversion wrote no table - see the ingest log")
df = pd.read_csv(table, dtype=str)
ok = df["status"] == "ok"
for kind in ("dti", "t1"):
    k = df["kind"] == kind
    print(f"{kind}: {int((k & ok).sum())} ok, {int((k & ~ok).sum())} failed, "
          f"{df.loc[k & ok, 'subject_id'].nunique()} people")
print(f"other series: {int((~df['kind'].isin(['dti', 't1'])).sum())}")
# T1 files for the Mac to pull (T1 preprocessing stays on the Mac)
files = []
for rel in df.loc[(df["kind"] == "t1") & ok, "nifti_path"]:
    stem = rel.removesuffix(".nii.gz")
    files += [f for f in (stem + ".nii.gz", stem + ".json") if Path(f).exists()]
out = Path("data/interim/cloud") / f"{name}_t1_files.txt"
out.write_text("\n".join(files) + ("\n" if files else ""))
print(f"T1 files listed for the Mac: {len(files)}  ({out})")
PY

echo "== 4/4 delete the DICOMs (the NIfTI files and the table are kept)"
rm -rf "$raw"
echo "ingest $name finished $(date)" | tee -a "$log"
echo
echo "Next, here on the cloud:"
echo "  .venv/bin/python models/mri/cloud/make_batch.py --name $name --size 200"
echo "  bash models/mri/cloud/run_batch.sh $name"
