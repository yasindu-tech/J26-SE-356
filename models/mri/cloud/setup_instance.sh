#!/usr/bin/env bash
# Run ONCE on a fresh cloud machine (Ubuntu 24.04, x86_64), after the code was pushed:
#
#     bash ~/J26-SE-356/models/mri/cloud/setup_instance.sh 6.0.7.x
#
# The argument is the FSL version. It MUST be the same version as on the Mac
# (on the Mac: cat $FSLDIR/etc/fslversion), so eddy and bet behave identically.
#
# Installs: FSL (bet, eddy, FMRIB58 template), tmux, rsync, Python 3.13 with the
# pinned packages from requirements-cloud.txt. Takes about 20-40 minutes, mostly FSL.
set -euo pipefail

FSL_VERSION="${1:?give the FSL version from the Mac, e.g. 6.0.7.17}"
REPO="$HOME/J26-SE-356"
CLOUD="$REPO/models/mri/cloud"

echo "== 1/4 system packages"
sudo apt-get update -y
# mrtrix3: recipe v2's fast denoising / Gibbs removal (dwidenoise, mrdegibbs), from Ubuntu
sudo apt-get install -y tmux rsync curl python3 bzip2 htop mrtrix3

echo "== 2/4 FSL $FSL_VERSION into ~/fsl (the long step)"
if [ ! -x "$HOME/fsl/bin/eddy" ]; then
  curl -fsSL https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/releases/fslinstaller.py \
    -o /tmp/fslinstaller.py
  # -d: where to install, -V: exact version. If it asks a question, answer it.
  python3 /tmp/fslinstaller.py -d "$HOME/fsl" -V "$FSL_VERSION"
fi
if ! grep -q "FSLDIR=" "$HOME/.bashrc"; then
  {
    echo 'export FSLDIR="$HOME/fsl"'
    echo '[ -f "$FSLDIR/etc/fslconf/fsl.sh" ] && source "$FSLDIR/etc/fslconf/fsl.sh"'
    echo 'export PATH="$FSLDIR/share/fsl/bin:$PATH:$FSLDIR/bin"'
  } >> "$HOME/.bashrc"
fi
export FSLDIR="$HOME/fsl"
# shellcheck disable=SC1091
[ -f "$FSLDIR/etc/fslconf/fsl.sh" ] && source "$FSLDIR/etc/fslconf/fsl.sh"
# full installs put FSL commands in share/fsl/bin; the minimal install (install_fsl_minimal.sh)
# leaves them in bin, which goes LAST so FSL's own python never shadows the system one
export PATH="$FSLDIR/share/fsl/bin:$PATH:$FSLDIR/bin"

echo "== 3/4 Python 3.13 + pinned packages"
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV="$HOME/.local/bin/uv"
"$UV" python install 3.13
[ -d "$REPO/.venv" ] || "$UV" venv --python 3.13 "$REPO/.venv"
# antspyx 0.6.3 declares scipy<1.16, but the Mac runs it with scipy 1.18.1 (the versions
# the existing results were made with). --override installs the Mac's combination anyway.
"$UV" pip install --python "$REPO/.venv/bin/python" -r "$CLOUD/requirements-cloud.txt" \
  --override "$CLOUD/overrides-cloud.txt"

echo "== 4/4 checks"
echo "dcm2niix: $("$REPO/.venv/bin/dcm2niix" -v 2>&1 | grep -io 'v1\.0\.[0-9]*' | head -1) (Mac: v1.0.20260724)"
echo "MRtrix3: $(dwidenoise -version 2>/dev/null | head -1 || echo 'NOT INSTALLED')"
echo "FSL version: $(cat "$FSLDIR/etc/fslversion" 2>/dev/null || echo "no fslversion file (minimal install: packages pinned to the $FSL_VERSION list)")"
which bet eddy
if eddy --help 2>&1 | grep -q -- "--nthr"; then
  echo "eddy --nthr: yes (so --eddy-threads 2 works)"
else
  echo "eddy --nthr: NO -> run with --eddy-threads 1 --jobs 8 instead"
fi
ls "$FSLDIR/data/standard/FMRIB58_FA_1mm.nii.gz"
"$REPO/.venv/bin/python" - <<'PY'
import ants, dipy, matplotlib, nibabel, numpy, pandas, scipy
for m in (numpy, pandas, scipy, nibabel, dipy, ants, matplotlib):
    print(f"{m.__name__:12s} {m.__version__}")
PY
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  echo "GPU: $(nvidia-smi -L)"
  if ls "$FSLDIR"/bin/eddy_cuda* >/dev/null 2>&1; then
    echo "eddy GPU version: yes ($(basename "$(ls "$FSLDIR"/bin/eddy_cuda* | head -1)"))"
  else
    echo "eddy GPU version: NOT INSTALLED -> tell Claude (eddy would silently run on the CPU)"
  fi
else
  echo "GPU: none (CPU machine)"
fi
echo "CPUs: $(nproc)   memory: $(free -g | awk '/Mem:/ {print $2}') GB   disk free: $(df -h "$HOME" | awk 'NR==2 {print $4}')"
echo "Setup done."
