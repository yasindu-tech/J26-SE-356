#!/usr/bin/env bash
# Install ONLY the FSL parts the DTI pipeline uses, at the exact versions of an FSL release.
# Use this when the full installer keeps failing because FSL's download server is slow:
# the full install pulls ~4 GB through that server, this pulls a small fraction.
#
#     bash ~/J26-SE-356/models/mri/cloud/install_fsl_minimal.sh 6.0.7.23
#
# What it installs into ~/fsl (the same place the full installer uses):
#   fsl-base (FSL's set-up files), bet (fsl-bet2), eddy incl. its GPU build (fsl-eddy*),
#   eddy_quad (fsl-eddy_qc), slicer/pngappend which eddy_quad draws its pictures with
#   (fsl-miscvis), fslmaths & co (fsl-avwutils), and whatever those need. Versions are copied from the release's
#   own package list (fsl-<version>_linux-64.yml), so they match a full install of that version.
# Not installed: FSL's data package. The one file the pipeline needs from it, the FMRIB58 FA
#   template, is copied from the Mac afterwards (same FSL version there):
#     Mac: rsync -av -e "ssh -i $AWS_KEY" "$FSLDIR/data/standard/FMRIB58_FA_1mm.nii.gz" \
#            "$AWS_HOST:fsl/data/standard/"
# Then run setup_instance.sh as usual: it sees eddy is installed and skips the FSL step.
# Run it again on an existing install to ADD packages missing from it (nothing is removed).
set -euo pipefail

VERSION="${1:?give the FSL version, e.g. 6.0.7.23}"
PREFIX="$HOME/fsl"
WORK="$(mktemp -d)"
RELEASES="https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/releases"
FSL_CHANNEL="https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/"
# Package names to keep from the release list (regular expressions on the package name).
# fsl-fast4 + fsl-data_standard: FAST tissue labelling and the MNI152 template, for the T1 pipeline
WANTED='^(fsl-base|fsl-bet2|fsl-eddy.*|fsl-miscvis|fsl-avwutils|fsl-fast4|fsl-data_standard|python)$'

if [ -x "$PREFIX/bin/eddy" ]; then
  MODE=install   # add what is missing to the existing install
  echo "FSL found in $PREFIX: adding any missing packages."
else
  [ -e "$PREFIX" ] && { echo "$PREFIX exists but has no eddy: remove it first (rm -rf ~/fsl)"; exit 1; }
  MODE=create
fi

fetch() {  # fetch URL FILE: patient download with retries
  curl -fL --retry 10 --retry-delay 15 --retry-all-errors --connect-timeout 60 \
       --max-time 1800 -o "$2" "$1"
}

echo "== 1/4 release package list for FSL $VERSION"
fetch "$RELEASES/fsl-${VERSION}_linux-64.yml" "$WORK/full.yml"

echo "== 2/4 keep only the packages the pipeline uses"
{
  echo "channels:"
  echo "  - $FSL_CHANNEL"
  echo "  - conda-forge"
  echo "dependencies:"
  # lines look like "  - fsl-bet2 2111.8" or "- fsl-eddy 2401.2"; keep wanted names with their pins
  awk -v re="$WANTED" '
    /^[[:space:]]*-[[:space:]]/ {
      line=$0; sub(/^[[:space:]]*-[[:space:]]*/, "", line)
      split(line, f, /[ =<>!]/); name=f[1]
      if (name ~ re) print "  - " line
    }' "$WORK/full.yml"
} > "$WORK/minimal.yml"
echo "packages kept:"; grep '^  - ' "$WORK/minimal.yml" | grep -v '://' | grep -v '^  - conda-forge'
grep -q 'fsl-eddy' "$WORK/minimal.yml" || { echo "no fsl-eddy in the release list - stop"; exit 1; }
grep -q 'fsl-bet2' "$WORK/minimal.yml" || { echo "no fsl-bet2 in the release list - stop"; exit 1; }
grep -q 'fsl-fast4' "$WORK/minimal.yml" || { echo "no fsl-fast4 in the release list - stop"; exit 1; }
grep -q 'fsl-data_standard' "$WORK/minimal.yml" || { echo "no fsl-data_standard in the release list - stop"; exit 1; }

echo "== 3/4 micromamba (package manager)"
fetch "https://anaconda.org/conda-forge/micromamba/2.8.1/download/linux-64/micromamba-2.8.1-0.tar.bz2" \
      "$WORK/micromamba.tar.bz2"
tar -xjf "$WORK/micromamba.tar.bz2" -C "$WORK" bin/micromamba
MM="$WORK/bin/micromamba"
# Our own settings: wait long for the slow FSL server and retry, instead of giving up after 2 s.
cat > "$WORK/condarc" <<EOF
channels:
  - $FSL_CHANNEL
  - conda-forge
channel_priority: strict
remote_connect_timeout_secs: 60
remote_read_timeout_secs: 300
remote_max_retries: 10
remote_backoff_factor: 3
EOF

echo "== 4/4 install (retries up to 5 times; the FSL server is slow, be patient)"
export MAMBA_ROOT_PREFIX="$WORK/mamba-root"
for i in 1 2 3 4 5; do
  if "$MM" "$MODE" -y -p "$PREFIX" -f "$WORK/minimal.yml" --rc-file "$WORK/condarc"; then
    break
  fi
  echo "attempt $i failed $(date) - retrying in 2 min"
  [ "$MODE" = create ] && rm -rf "$PREFIX"
  [ "$i" = 5 ] && { echo "FSL minimal install failed 5 times - try again later"; exit 1; }
  sleep 120
done

mkdir -p "$PREFIX/data/standard"
echo "Installed. eddy builds present:"
ls "$PREFIX"/bin/eddy* 2>/dev/null | xargs -n1 basename
for t in slicer pngappend fslmaths fast; do
  [ -x "$PREFIX/bin/$t" ] && echo "$t: yes" || echo "$t: MISSING"
done
[ -f "$PREFIX/data/standard/MNI152_T1_1mm_brain.nii.gz" ] && echo "MNI152 T1 template: yes" || echo "MNI152 T1 template: MISSING"
echo "Next: copy the FMRIB58 template from the Mac (see the top of this script), then run"
echo "      bash ~/J26-SE-356/models/mri/cloud/setup_instance.sh $VERSION"
