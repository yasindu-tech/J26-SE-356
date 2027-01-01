"""MRI-15: DTI preprocessing pipeline.

One diffusion scan in, FA and MD maps in standard space out:

1. pick one diffusion series per person, by the same rule for everyone, and keep
   only its b0 volumes and its b~1000 shell (so every person is measured alike);
   scans finer than 2 mm are averaged down to 2 mm voxels (see below);
2. brain mask from the mean b0 (FSL BET);
3. motion and eddy-current correction with FSL eddy, which also rotates the
   gradient directions to match;
4. tensor fit with DIPY -> FA (fractional anisotropy) and MD (mean diffusivity);
5. registration of FA to the FMRIB58_FA template with ANTs; MD follows the same
   transform.

Recipe v2 (``--preproc v2``, own output folders) adds two things to the steps above:
MP-PCA denoising then Gibbs-ringing removal on the kept volumes at their acquired
resolution (start of step 1, before any averaging), and FSL eddy_quad QC numbers
(outlier %, b0 SNR, b~1000 CNR) after eddy. v1 stays the default because the current
model was trained on it.

Design choice for PP1: NO susceptibility-distortion correction (topup) for anyone.
Only some sites acquired the reverse phase-encode data topup needs, so correcting
only those people would make processing differ by site, which is the very effect
harmonisation tries to remove. This is a stated limitation, not an oversight.

Design choice: every scan with voxels finer than 2 mm (e.g. GE 256x256 at 1 x 1 x 2 mm) is
averaged down to 2 mm before eddy. Most of our scans are acquired at 2 mm; the finer ones
were mostly interpolated by the scanner, take about four times longer in eddy, and would
give FA maps with a different smoothness from everyone else. The rule depends only on the
voxel size, so it applies the same way to every scanner. When the size ratio is a whole
number (1 mm -> 2 mm) neighbouring voxels are averaged; otherwise linear interpolation is
used. The voxel axes keep their directions, so the gradient directions (bvecs) stay valid.
Turn it off with ``--target-voxel 0``.

Nothing here learns from the dataset (templates are fixed external files), so it is
safe before any train/test split. A failed step or check gives ``status="failed"``
with the reason, never zeros.

Disk space: with ``--delete-inputs --raw-dir <folder>``, a person who passes every check has
their converted NIfTI files and raw DICOM folders deleted right away (see input_cleanup.py).
Only the results are kept. People who fail keep their inputs.

Needs: FSL (bet, eddy; eddy_quad for v2), Python packages antspyx, dipy, nibabel.

Usage (from the repo root, venv active):
    python models/mri/src/preprocess_dti.py --subject <patno>
    python models/mri/src/preprocess_dti.py --limit 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from input_cleanup import SeriesRef, delete_inputs
from progress import NullRecorder, RunRecorder

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TABLE_IN = REPO_ROOT / "data" / "interim" / "mri_conversion_table.csv"
DEFAULT_TABLE_OUT = REPO_ROOT / "data" / "interim" / "dti_preprocess_table.csv"
DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "dti"
# The fast profile writes here by default so it can never overwrite or be mistaken for the
# full-eddy results that the model was trained on (feature extraction globs data/interim
# only, so this sub-folder is not picked up either).
DEFAULT_OUT_FAST = REPO_ROOT / "data" / "processed" / "dti_fast"
DEFAULT_TABLE_OUT_FAST = REPO_ROOT / "data" / "interim" / "eddy_fast" / "dti_preprocess_table.csv"

# Preprocessing recipes. "v1" is what the current trained model used, and stays the default
# (predict_scan.py must prepare a new scan exactly as the model's training data was).
# "v2" adds, before anything else touches the signal, MP-PCA denoising and then Gibbs-ringing
# removal (both DIPY, both per person, nothing learned from the dataset), and after eddy the
# FSL eddy_quad QC numbers. Reason: denoising improves cross-scanner FA reproducibility,
# which matters in a multi-site cohort. v2 writes to its own folders so v1 and v2 results
# can never be mixed; the model must be retrained on v2 before v2 scans are scored.
PREPROC_RECIPES = ("v1", "v2")
DEFAULT_OUT_V2 = REPO_ROOT / "data" / "processed" / "dti_v2"
DEFAULT_TABLE_OUT_V2 = REPO_ROOT / "data" / "interim" / "dti_v2" / "dti_preprocess_table.csv"
DEFAULT_OUT_V2_FAST = REPO_ROOT / "data" / "processed" / "dti_v2_fast"
DEFAULT_TABLE_OUT_V2_FAST = (
    REPO_ROOT / "data" / "interim" / "dti_v2_fast" / "dti_preprocess_table.csv"
)
MPPCA_PATCH_RADIUS = 2  # DIPY default: 5x5x5-voxel patches
# Which program does v2's cleaning. Both run the same published methods (MP-PCA denoising,
# Veraart 2016, with the original "Exp1" estimator and 5x5x5 patches; Gibbs removal by local
# sub-voxel shifts, Kellner 2016). MRtrix3 is C++ and multi-threaded, so it is many times
# faster than DIPY's Python version; DIPY stays available for machines without MRtrix.
DENOISERS = ("mrtrix", "dipy")
# Gibbs removal works within each acquired slice, so it must know the slice axis. Taken from
# the sidecar's SliceEncodingDirection when dcm2niix wrote it; otherwise the third voxel
# axis, which is how dcm2niix stores 2D axial EPI. Recorded per person.
DEFAULT_SLICE_AXIS = 2

# Extra eddy options per profile. "full" adds nothing (FSL defaults, which is what every
# trained feature used). "fast" does fewer iterations (FSL default is 5) and starts with a
# smoothed conditioning filter. NOT validated on our scans yet: compare its features with
# the full profile's on the same people before it is used with a trained model.
EDDY_PROFILES: dict[str, tuple[str, ...]] = {
    "full": (),
    "fast": ("--niter=2", "--fwhm=10,0"),
}

B0_MAX = 50.0  # volumes with b below this are treated as b0
SHELL_TARGET = 1000.0
SHELL_TOLERANCE = 200.0  # keep volumes with b in 800-1200
MIN_DIRECTIONS = 6  # the tensor has 6 unknowns, so fewer directions cannot fit it
# Used when the scan does not record its readout time (Philips often doesn't).
# Without topup this only scales eddy's internal field model; recorded per person.
FALLBACK_READOUT_S = 0.05

# PROVISIONAL limits, set before seeing the 38 scans. Check them against the batch
# results and adjust, writing down why. They are not from a paper.
MASK_ML_RANGE = (800.0, 2400.0)  # BET mask on b0, includes CSF
MEDIAN_FA_RANGE = (0.10, 0.50)  # median FA inside the brain mask
MAX_MEAN_ABS_MOTION_MM = 3.0  # eddy's mean absolute displacement
MIN_TEMPLATE_CORRELATION = 0.5  # warped FA vs FMRIB58_FA, inside the template

log = logging.getLogger("preprocess_dti")


class StepError(Exception):
    """A pipeline step failed or a check did not pass. The message is the reason."""


def pseudonym(subject_id: str) -> str:
    """Short hash for log lines. Never log the raw PPMI subject ID."""
    return hashlib.sha256(subject_id.encode()).hexdigest()[:8]


def default_fa_template() -> Path:
    fsldir = Path(os.environ.get("FSLDIR", Path.home() / "fsl"))
    return fsldir / "data" / "standard" / "FMRIB58_FA_1mm.nii.gz"


@dataclass(frozen=True)
class DTIConfig:
    fa_template: Path = field(default_factory=default_fa_template)
    bet_command: str = "bet"
    eddy_command: str = "eddy"  # FSL picks the CPU build; "eddy_cpu" also works
    bet_fraction: float = 0.3  # BET strictness for b0 images (T1 used 0.4)
    keep_intermediates: bool = False  # False: delete big in-between files once a person passes
    eddy_threads: int = 1  # eddy --nthr; only newer FSL builds support it
    repol: bool = True  # eddy outlier replacement: better data, somewhat slower
    target_voxel_mm: float = 2.0  # average finer scans down to this; 0 = keep native size
    eddy_profile: str = "full"  # a key of EDDY_PROFILES
    preproc: str = "v1"  # one of PREPROC_RECIPES
    eddy_quad_command: str = "eddy_quad"
    denoiser: str = "mrtrix"  # one of DENOISERS (v2 only)
    clean_threads: int = 1  # CPU threads for one person's MRtrix cleaning

    @property
    def denoise(self) -> bool:
        return self.preproc == "v2"

    @property
    def gibbs(self) -> bool:
        return self.preproc == "v2"

    @property
    def eddy_qc(self) -> bool:
        return self.preproc == "v2"


@dataclass
class DTIResult:
    subject_id: str
    image_id: str
    input_nifti: str
    status: str = "failed"
    reason: str = ""
    b_value: float | None = None
    n_directions: int | None = None
    n_b0: int | None = None
    pe_axis: str = ""
    pe_source: str = ""  # "json", "series_name" or "assumed"
    readout_s: float | None = None
    readout_source: str = ""  # "json" or "fallback"
    input_voxel_mm: str = ""  # voxel size of the scan as acquired, e.g. "1.00x1.00x2.00"
    resampled: bool | None = False  # True when averaged down to target_voxel_mm; None = unknown
    brain_mask_ml: float | None = None
    mean_abs_motion_mm: float | None = None
    mean_rel_motion_mm: float | None = None
    median_fa: float | None = None
    template_correlation: float | None = None
    fa_mni: str = ""
    md_mni: str = ""
    transform_dir: str = ""
    qc_image: str = ""
    eddy_profile: str = ""  # "full" or "fast": which eddy settings produced this person
    eddy_seconds: float | None = None  # wall time of the eddy step; blank when reused
    preproc: str = ""  # "v1" or "v2": which recipe produced this person
    noise_sigma: float | None = None  # v2: median MP-PCA noise level (signal units)
    slice_axis: int | None = None  # v2: voxel axis Gibbs removal treated as the slice axis
    slice_axis_source: str = ""  # "json" or "assumed"
    cleaner: str = ""  # v2: program and version that denoised / de-ringed, e.g. "mrtrix3 3.0.4"
    qc_outliers_pct: float | None = None  # v2, eddy_quad: % of slices replaced as outliers
    qc_snr_b0: float | None = None  # v2, eddy_quad: average SNR of the b0 volumes
    qc_cnr_b1000: float | None = None  # v2, eddy_quad: average CNR of the b~1000 shell


# ---------------------------------------------------------------- choices (pure)


def choose_series(rows: pd.DataFrame) -> pd.Series:
    """One DTI series per person: the lowest image ID that has a usable b~1000 shell.

    ``rows`` are this person's conversion-table rows with kind == "dti" and a
    ``n_shell_dirs`` column. Raises StepError when none qualify.
    """
    usable = rows[rows["n_shell_dirs"] >= MIN_DIRECTIONS]
    if usable.empty:
        raise StepError(
            f"no DTI series with >= {MIN_DIRECTIONS} directions at b~{SHELL_TARGET:.0f}"
        )
    return usable.sort_values("image_id", key=lambda s: s.astype(int)).iloc[0]


def select_shell(bvals: np.ndarray) -> np.ndarray:
    """Indices of the b0 volumes plus the b~1000 shell. Raises StepError if unusable."""
    b0 = bvals < B0_MAX
    shell = np.abs(bvals - SHELL_TARGET) <= SHELL_TOLERANCE
    if not b0.any():
        raise StepError("no b0 volume in this series")
    if shell.sum() < MIN_DIRECTIONS:
        raise StepError(
            f"only {int(shell.sum())} volumes at b~{SHELL_TARGET:.0f}, need {MIN_DIRECTIONS}"
        )
    return np.flatnonzero(b0 | shell)


def count_shell_dirs(bval_file: Path) -> int:
    bvals = np.atleast_1d(np.loadtxt(bval_file))
    return int((np.abs(bvals - SHELL_TARGET) <= SHELL_TOLERANCE).sum())


_AXIS_FROM_JSON = {
    "i": ("i", 1),
    "i-": ("i", -1),
    "j": ("j", 1),
    "j-": ("j", -1),
    "k": ("k", 1),
    "k-": ("k", -1),
}


def phase_encoding(sidecar: dict, series_name: str) -> tuple[str, list[int], str]:
    """(axis label, acqparams vector, source). The JSON is trusted first, then the
    series name (LR/RL -> i axis, AP/PA -> j axis), and only then an assumption."""
    pe = sidecar.get("PhaseEncodingDirection")
    if pe in _AXIS_FROM_JSON:
        axis, sign = _AXIS_FROM_JSON[pe]
        vec = [0, 0, 0]
        vec["ijk".index(axis)] = sign
        return pe, vec, "json"
    name = series_name.upper()
    if re.search(r"(^|[^A-Z])(LR|RL|L_-_R|R_-_L)([^A-Z]|$)|FAT_SHIFT_[LR]", name):
        return "i", [1, 0, 0], "series_name"
    if re.search(r"(^|[^A-Z])(AP|PA|A_P)([^A-Z]|$)", name):
        return "j", [0, 1, 0], "series_name"
    return "j", [0, 1, 0], "assumed"  # most axial EPI is phase-encoded anterior-posterior


def readout_time(sidecar: dict) -> tuple[float, str]:
    value = sidecar.get("TotalReadoutTime")
    if isinstance(value, int | float) and value > 0:
        return float(value), "json"
    return FALLBACK_READOUT_S, "fallback"


# ---------------------------------------------------------------- checks (pure)


def _in_range(value: float, limits: tuple[float, float], what: str) -> None:
    if not (limits[0] <= value <= limits[1]):  # NaN fails too
        raise StepError(f"{what} is {value:.3g}, outside {limits[0]:g}-{limits[1]:g}")


def check_mask_volume(ml: float) -> None:
    _in_range(ml, MASK_ML_RANGE, "brain mask (mL)")


def check_median_fa(fa: float) -> None:
    _in_range(fa, MEDIAN_FA_RANGE, "median FA in brain")


def check_motion(mean_abs_mm: float) -> None:
    if not mean_abs_mm <= MAX_MEAN_ABS_MOTION_MM:
        raise StepError(
            f"head motion too large: mean {mean_abs_mm:.2f} mm > {MAX_MEAN_ABS_MOTION_MM} mm"
        )


def check_template_correlation(corr: float) -> None:
    if not corr >= MIN_TEMPLATE_CORRELATION:
        raise StepError(f"aligned FA matches template poorly (correlation {corr:.2f})")


def check_tools(config: DTIConfig) -> None:
    if not config.fa_template.exists():
        raise StepError(f"FA template not found: {config.fa_template}")
    if config.preproc not in PREPROC_RECIPES:
        raise StepError(f"unknown preprocessing recipe '{config.preproc}'")
    if config.denoiser not in DENOISERS:
        raise StepError(f"unknown denoiser '{config.denoiser}', use one of {list(DENOISERS)}")
    needed = [config.bet_command, config.eddy_command]
    if config.eddy_qc:
        needed.append(config.eddy_quad_command)
    if config.denoise and config.denoiser == "mrtrix":
        needed += ["dwidenoise", "mrdegibbs"]
    for cmd in needed:
        if shutil.which(cmd) is None:
            raise StepError(f"'{cmd}' not found (is FSL / MRtrix3 installed and on PATH?)")
    if config.eddy_threads > 1 and not eddy_supports_threads(config.eddy_command):
        raise StepError(
            f"'{config.eddy_command}' has no --nthr option; run with --eddy-threads 1 and --jobs N"
        )


def eddy_supports_threads(eddy_command: str) -> bool:
    """True when this eddy build accepts --nthr (newer FSL versions)."""
    proc = subprocess.run([eddy_command, "--help"], capture_output=True, text=True, check=False)
    return "--nthr" in (proc.stdout + proc.stderr)


def eddy_arguments(
    dwi: Path,
    mask: Path,
    bval: Path,
    bvec: Path,
    acqp: Path,
    index: Path,
    prefix: Path,
    config: DTIConfig,
) -> list[str]:
    cmd = [
        config.eddy_command,
        f"--imain={dwi}",
        f"--mask={mask}",
        f"--acqp={acqp}",
        f"--index={index}",
        f"--bvecs={bvec}",
        f"--bvals={bval}",
        f"--out={prefix}",
        "--data_is_shelled",
    ]
    if config.eddy_profile not in EDDY_PROFILES:
        raise StepError(
            f"unknown eddy profile '{config.eddy_profile}', use one of {sorted(EDDY_PROFILES)}"
        )
    cmd.extend(EDDY_PROFILES[config.eddy_profile])
    if config.repol:
        cmd.append("--repol")
    if config.eddy_threads > 1:
        cmd.append(f"--nthr={config.eddy_threads}")
    if config.eddy_qc:
        cmd.append("--cnr_maps")  # eddy_quad reads these for its SNR/CNR numbers
    return cmd


# ---------------------------------------------------------------- steps


def _run_streaming(cmd: list[str], what: str, on_line: Callable[[str], None]) -> None:
    """Run a long tool, passing each output line to ``on_line`` as it appears."""
    tail: deque[str] = deque(maxlen=20)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            tail.append(line.rstrip())
            on_line(line)
        code = proc.wait()
    if code != 0:
        last = next((t for t in reversed(tail) if t.strip()), "")
        raise StepError(f"{what} failed (exit {code}): {last}")


def _run(cmd: list[str], what: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
        raise StepError(f"{what} failed (exit {proc.returncode}): {tail[0]}")


RESAMPLE_TOLERANCE = 0.05  # voxels within 5% of the target are left alone


def downsample_factors(zooms: tuple[float, ...], target_mm: float) -> tuple[float, float, float]:
    """How many input voxels go into one output voxel, per axis. Never below 1 (no upsampling)."""
    if target_mm <= 0:
        return (1.0, 1.0, 1.0)
    out = []
    for z in zooms[:3]:
        f = target_mm / float(z)
        out.append(f if f > 1 + RESAMPLE_TOLERANCE else 1.0)
    return (out[0], out[1], out[2])


def resample_affine(affine: np.ndarray, factors: tuple[float, float, float]) -> np.ndarray:
    """Same axes and directions, bigger voxels; voxel 0 sits at the centre of the old block."""
    f = np.asarray(factors, dtype=float)
    new = affine.copy()
    new[:3, :3] = affine[:3, :3] * f[None, :]
    new[:3, 3] = affine[:3, :3] @ ((f - 1) / 2) + affine[:3, 3]
    return new


def downsample(data: np.ndarray, factors: tuple[float, float, float]) -> np.ndarray:
    """Average (whole-number factors) or linearly interpolate a 3D or 4D array onto bigger voxels."""
    from scipy.ndimage import affine_transform

    f = np.asarray(factors, dtype=float)
    shape = tuple(int(np.floor(n / k)) for n, k in zip(data.shape[:3], f, strict=True))
    if min(shape) < 1:
        raise StepError("scan is too small to resample")
    vols = data[..., None] if data.ndim == 3 else data
    if np.allclose(f, np.round(f)):
        k = np.round(f).astype(int)
        crop = vols[: shape[0] * k[0], : shape[1] * k[1], : shape[2] * k[2]]
        blocks = crop.reshape(shape[0], k[0], shape[1], k[1], shape[2], k[2], -1)
        out = blocks.mean(axis=(1, 3, 5))
    else:
        out = np.stack(
            [
                affine_transform(
                    vols[..., t].astype(float),
                    np.diag(f),
                    offset=(f - 1) / 2,
                    output_shape=shape,
                    order=1,
                    mode="nearest",
                )
                for t in range(vols.shape[-1])
            ],
            axis=-1,
        )
    return out[..., 0] if data.ndim == 3 else out


def slice_axis(sidecar: dict) -> tuple[int, str]:
    """Voxel axis the 2D slices were acquired along, and where that came from."""
    direction = str(sidecar.get("SliceEncodingDirection", "")).rstrip("-")
    if direction in ("i", "j", "k"):
        return "ijk".index(direction), "json"
    return DEFAULT_SLICE_AXIS, "assumed"


def denoise_mppca(data: np.ndarray) -> tuple[np.ndarray, float]:
    """MP-PCA denoising (Veraart et al. 2016) of a 4D scan. Returns data and median noise level."""
    from dipy.denoise.localpca import mppca

    if data.ndim != 4 or data.shape[-1] < 2:
        raise StepError("denoising needs a 4D scan with at least 2 volumes")
    out, sigma = mppca(
        data, patch_radius=MPPCA_PATCH_RADIUS, return_sigma=True, suppress_warning=True
    )
    sigma = np.asarray(sigma)
    positive = sigma[np.isfinite(sigma) & (sigma > 0)]
    if positive.size == 0:
        raise StepError("denoising estimated no noise anywhere (empty or constant scan?)")
    return np.asarray(out, dtype=np.float32), float(np.median(positive))


def remove_gibbs(data: np.ndarray, axis: int, threads: int = 1) -> np.ndarray:
    """Gibbs-ringing removal by local sub-voxel shifts (Kellner et al. 2016), slice by slice."""
    from dipy.denoise.gibbs import gibbs_removal

    out = gibbs_removal(
        data, slice_axis=axis, n_points=3, inplace=False, num_processes=max(1, threads)
    )
    return np.asarray(out, dtype=np.float32)


def _clean_array(
    data: np.ndarray, denoise: bool, gibbs_axis: int | None, threads: int
) -> tuple[np.ndarray | None, float | None, str]:
    """Denoise then de-ring; runs in a child process. Errors come back as text, not raised,
    so they cross the process boundary safely."""
    try:
        sigma = None
        if denoise:
            data, sigma = denoise_mppca(data)
        if gibbs_axis is not None:
            data = remove_gibbs(data, gibbs_axis, threads)
        return data, sigma, ""
    except (StepError, ValueError, RuntimeError, MemoryError) as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def clean_signal(
    data: np.ndarray, denoise: bool, gibbs_axis: int | None, threads: int = 1
) -> tuple[np.ndarray, float | None]:
    """Recipe-v2 cleaning in its own process.

    Several people run at once as threads of one Python process (--jobs). eddy is a separate
    program so that is fine, but MP-PCA is mostly Python code holding the interpreter lock:
    in threads the people would take turns on a single CPU. A child process per call lets
    them really run side by side. "spawn" starts a clean interpreter (forking a process
    that has threads is unsafe).
    """
    if not denoise and gibbs_axis is None:
        return data, None
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        out, sigma, error = pool.submit(_clean_array, data, denoise, gibbs_axis, threads).result()
    if error or out is None:
        raise StepError(f"denoising / Gibbs removal failed: {error}")
    return out, sigma


def _dipy_version() -> str:
    import dipy

    return str(dipy.__version__)


def mrtrix_version() -> str:
    """'mrtrix3 3.0.4' from `dwidenoise -version`, or 'mrtrix3 (unknown version)'."""
    proc = subprocess.run(["dwidenoise", "-version"], capture_output=True, text=True, check=False)
    found = re.search(r"dwidenoise\s+([0-9][\w.\-]*)", proc.stdout + proc.stderr)
    return f"mrtrix3 {found.group(1)}" if found else "mrtrix3 (unknown version)"


def mrtrix_commands(
    src: Path, work: Path, denoise: bool, gibbs_axis: int | None, threads: int
) -> tuple[list[list[str]], Path, Path | None]:
    """The dwidenoise / mrdegibbs calls for one scan, the final file and the noise map."""
    cmds: list[list[str]] = []
    cur, noise = src, None
    common = ["-nthreads", str(max(1, threads)), "-quiet", "-force"]
    if denoise:
        noise = work / "noise.nii"
        out = work / "denoised.nii"
        cmds.append(
            [
                "dwidenoise",
                str(cur),
                str(out),
                "-estimator",
                "Exp1",
                "-extent",
                "5",
                "-noise",
                str(noise),
                *common,
            ]
        )
        cur = out
    if gibbs_axis is not None:
        axes = ",".join(str(a) for a in (0, 1, 2) if a != gibbs_axis)  # the in-plane axes
        out = work / "degibbs.nii"
        cmds.append(["mrdegibbs", str(cur), str(out), "-axes", axes, *common])
        cur = out
    return cmds, cur, noise


def clean_with_mrtrix(
    data: np.ndarray, affine: np.ndarray, denoise: bool, gibbs_axis: int | None, threads: int
) -> tuple[np.ndarray, float | None]:
    """Recipe-v2 cleaning with MRtrix3 (separate programs, so no Python lock issue)."""
    import nibabel as nib

    with tempfile.TemporaryDirectory(prefix="dti_clean_") as tmp:
        work = Path(tmp)
        src = work / "in.nii"
        nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine), str(src))
        cmds, final, noise = mrtrix_commands(src, work, denoise, gibbs_axis, threads)
        for cmd in cmds:
            _run(cmd, f"MRtrix {cmd[0]}")
        out = np.asarray(nib.load(str(final)).dataobj, dtype=np.float32)
        sigma = None
        if noise is not None:
            nmap = np.asarray(nib.load(str(noise)).dataobj, dtype=np.float64)
            positive = nmap[np.isfinite(nmap) & (nmap > 0)]
            if positive.size == 0:
                raise StepError("denoising estimated no noise anywhere (empty or constant scan?)")
            sigma = float(np.median(positive))
    if out.shape != data.shape:
        raise StepError(f"MRtrix changed the image shape {data.shape} -> {out.shape}")
    return out, sigma


def write_selected(
    nifti: Path,
    bval: Path,
    bvec: Path,
    out: Path,
    stem: str,
    target_voxel_mm: float = 0.0,
    denoise: bool = False,
    gibbs_axis: int | None = None,
    threads: int = 1,
    report: dict | None = None,
    denoiser: str = "dipy",
) -> tuple[Path, Path, Path, np.ndarray]:
    """Keep only the b0 + b~1000 volumes and, if finer than the target, average them down.

    With ``denoise`` and/or ``gibbs_axis`` (recipe v2) the kept volumes are first denoised
    and then de-ringed, in that order and at the acquired resolution: both rely on the
    noise and k-space structure of the scan as acquired, which averaging would destroy.
    The median noise level goes into ``report["noise_sigma"]``.

    Returns new (dwi, bval, bvec, bvals). bvecs are unchanged: resampling keeps the voxel
    axes and their directions.
    """
    import nibabel as nib

    bvals = np.atleast_1d(np.loadtxt(bval))
    bvecs = np.loadtxt(bvec).reshape(3, -1)  # FSL layout: 3 rows x N volumes
    img = nib.load(str(nifti))
    if img.shape[-1] != bvals.size or bvecs.shape[1] != bvals.size:
        raise StepError(
            f"volumes {img.shape[-1]}, bvals {bvals.size}, bvecs {bvecs.shape[1]} disagree"
        )
    keep = select_shell(bvals)
    data = np.asarray(img.dataobj)[..., keep].astype(np.float32)
    if denoise or gibbs_axis is not None:
        if denoiser == "mrtrix":
            data, sigma = clean_with_mrtrix(data, img.affine, denoise, gibbs_axis, threads)
        else:
            data, sigma = clean_signal(data, denoise, gibbs_axis, threads)
        if report is not None and sigma is not None:
            report["noise_sigma"] = sigma
    affine, header = img.affine, img.header.copy()
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    factors = downsample_factors(zooms, target_voxel_mm)
    if factors != (1.0, 1.0, 1.0):
        data = downsample(data, factors).astype(np.float32)
        affine = resample_affine(img.affine, factors)
    dwi, bv, bc = out / f"{stem}_dwi.nii.gz", out / f"{stem}_dwi.bval", out / f"{stem}_dwi.bvec"
    new = nib.Nifti1Image(data, affine, header)
    new.header.set_zooms(
        tuple(z * k for z, k in zip(zooms, factors, strict=True)) + tuple(header.get_zooms()[3:])
    )
    new.set_sform(affine, code=int(img.header["sform_code"]) or 1)
    new.set_qform(affine, code=int(img.header["qform_code"]) or 1)
    nib.save(new, str(dwi))
    np.savetxt(bv, bvals[keep][None, :], fmt="%g")
    np.savetxt(bc, bvecs[:, keep], fmt="%.6f")
    return dwi, bv, bc, bvals[keep]


def voxel_summary(nifti: Path, target_voxel_mm: float) -> tuple[str, bool]:
    """Voxel size as acquired, and whether this scan gets averaged down."""
    import nibabel as nib

    zooms = tuple(float(z) for z in nib.load(str(nifti)).header.get_zooms()[:3])
    factors = downsample_factors(zooms, target_voxel_mm)
    return "x".join(f"{z:.2f}" for z in zooms), factors != (1.0, 1.0, 1.0)


def input_voxel_info(
    nifti: Path, clean_file: Path, target_voxel_mm: float
) -> tuple[str, bool | None]:
    """Voxel size as acquired, for the results table.

    A finished person's input may have been deleted to save space (--delete-inputs). Then the
    values saved with the results are used; if an older run did not save them, the voxel size is
    reported as unknown rather than guessed (the conversion table still has it, as voxel_mm)."""
    if nifti.exists():
        return voxel_summary(nifti, target_voxel_mm)
    saved = json.loads(clean_file.read_text()) if clean_file.exists() else {}
    if "input_voxel_mm" in saved:
        return saved["input_voxel_mm"], saved.get("resampled")
    return "unknown (input deleted)", None


def brain_mask(dwi: Path, bvals: np.ndarray, out: Path, stem: str, config: DTIConfig) -> Path:
    import nibabel as nib

    img = nib.load(str(dwi))
    mean_b0 = np.asarray(img.dataobj)[..., bvals < B0_MAX].mean(axis=-1)
    b0_file = out / f"{stem}_b0mean.nii.gz"
    nib.save(nib.Nifti1Image(mean_b0.astype(np.float32), img.affine), str(b0_file))
    brain = out / f"{stem}_b0brain"
    _run(
        [config.bet_command, str(b0_file), str(brain), "-f", str(config.bet_fraction), "-m", "-n"],
        "BET on b0",
    )
    mask = out / f"{stem}_b0brain_mask.nii.gz"
    if not mask.exists():
        raise StepError("BET produced no mask")
    return mask


def mask_volume_ml(mask: Path) -> float:
    import nibabel as nib

    img = nib.load(str(mask))
    voxel_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
    return float((np.asarray(img.dataobj) > 0).sum()) * voxel_ml


def write_eddy_inputs(
    out: Path, stem: str, pe_vec: list[int], readout_s: float, n_vol: int
) -> tuple[Path, Path]:
    acqp, index = out / f"{stem}_acqparams.txt", out / f"{stem}_index.txt"
    acqp.write_text(" ".join(str(v) for v in pe_vec) + f" {readout_s:g}\n")
    index.write_text(" ".join(["1"] * n_vol) + "\n")
    return acqp, index


def run_eddy(
    dwi: Path,
    mask: Path,
    bval: Path,
    bvec: Path,
    acqp: Path,
    index: Path,
    prefix: Path,
    config: DTIConfig,
    on_line: Callable[[str], None] | None = None,
) -> tuple[Path, Path]:
    cmd = eddy_arguments(dwi, mask, bval, bvec, acqp, index, prefix, config)
    if on_line is None:
        _run(cmd, "FSL eddy")
    else:
        _run_streaming(cmd + ["--verbose"], "FSL eddy", on_line)
    corrected = prefix.with_name(prefix.name + ".nii.gz")
    rotated = prefix.with_name(prefix.name + ".eddy_rotated_bvecs")
    if not corrected.exists() or not rotated.exists():
        raise StepError("eddy did not produce corrected data and rotated bvecs")
    return corrected, rotated


def eddy_motion(prefix: Path) -> tuple[float, float]:
    """Mean absolute and relative displacement (mm) from eddy's movement_rms file."""
    rms = prefix.with_name(prefix.name + ".eddy_movement_rms")
    if not rms.exists():
        raise StepError("eddy movement file missing")
    values = np.atleast_2d(np.loadtxt(rms))
    return float(values[:, 0].mean()), float(values[1:, 1].mean() if len(values) > 1 else 0.0)


def run_eddy_quad(
    prefix: Path,
    index: Path,
    acqp: Path,
    mask: Path,
    bval: Path,
    bvec: Path,
    qc_dir: Path,
    config: DTIConfig,
) -> dict[str, float | None]:
    """FSL eddy_quad on one person's eddy output. Returns the numbers we keep."""
    if qc_dir.exists():
        shutil.rmtree(qc_dir)  # eddy_quad refuses to write into an existing folder
    _run(
        [
            config.eddy_quad_command,
            str(prefix),
            "-idx",
            str(index),
            "-par",
            str(acqp),
            "-m",
            str(mask),
            "-b",
            str(bval),
            "-g",
            str(bvec),
            "-o",
            str(qc_dir),
        ],
        "FSL eddy_quad",
    )
    return read_eddy_quad(qc_dir)


def read_eddy_quad(qc_dir: Path) -> dict[str, float | None]:
    """Outlier %, b0 SNR and b~1000 CNR from eddy_quad's qc.json (None when absent)."""
    qc_json = qc_dir / "qc.json"
    if not qc_json.exists():
        raise StepError("eddy_quad wrote no qc.json")
    qc = json.loads(qc_json.read_text())

    def num(v: object) -> float | None:
        try:
            f = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return f if np.isfinite(f) else None

    cnr = qc.get("qc_cnr_avg")
    cnr = list(cnr) if isinstance(cnr, list | tuple) else []
    return {
        "qc_outliers_pct": num(qc.get("qc_outliers_tot")),
        # eddy_quad lists the b0 SNR first, then one CNR per diffusion shell
        "qc_snr_b0": num(cnr[0]) if cnr else None,
        "qc_cnr_b1000": num(cnr[-1]) if len(cnr) > 1 else None,
    }


def fit_tensor(dwi: Path, bval: Path, bvec: Path, mask: Path, fa_out: Path, md_out: Path) -> float:
    """DIPY tensor fit. Writes FA and MD; returns the median FA inside the mask."""
    import nibabel as nib
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel

    img = nib.load(str(dwi))
    data = np.asarray(img.dataobj, dtype=np.float32)
    m = np.asarray(nib.load(str(mask)).dataobj) > 0
    gtab = gradient_table(np.atleast_1d(np.loadtxt(bval)), bvecs=np.loadtxt(bvec).reshape(3, -1).T)
    fit = TensorModel(gtab).fit(data, mask=m)
    fa, md = np.asarray(fit.fa, dtype=np.float32), np.asarray(fit.md, dtype=np.float32)
    bad = ~np.isfinite(fa[m])
    if bad.mean() > 0.01:
        raise StepError(f"tensor fit failed in {bad.mean():.1%} of brain voxels")
    nib.save(nib.Nifti1Image(fa, img.affine), str(fa_out))
    nib.save(nib.Nifti1Image(md, img.affine), str(md_out))
    inside = fa[m][np.isfinite(fa[m])]
    if inside.min() < 0 or inside.max() > 1.0001:
        raise StepError(f"FA outside 0-1 (min {inside.min():.3f}, max {inside.max():.3f})")
    return float(np.median(inside))


def register_to_template(
    fa: Path, md: Path, template: Path, fa_mni: Path, md_mni: Path, tdir: Path, stem: str
) -> None:
    import ants

    fixed = ants.image_read(str(template))
    reg = ants.registration(
        fixed=fixed, moving=ants.image_read(str(fa)), type_of_transform="SyN", verbose=False
    )
    ants.image_write(reg["warpedmovout"], str(fa_mni))
    md_w = ants.apply_transforms(
        fixed=fixed,
        moving=ants.image_read(str(md)),
        transformlist=reg["fwdtransforms"],
        interpolator="linear",
    )
    ants.image_write(md_w, str(md_mni))
    tdir.mkdir(parents=True, exist_ok=True)
    for kind, files in (("fwd", reg["fwdtransforms"]), ("inv", reg["invtransforms"])):
        for f in files:
            name = "warp.nii.gz" if f.endswith(".nii.gz") else "affine.mat"
            shutil.copy(f, tdir / f"{stem}_{kind}_{name}")


def template_correlation(img_path: Path, template: Path) -> float:
    import nibabel as nib

    a = np.asarray(nib.load(str(img_path)).dataobj, dtype=float)
    b = np.asarray(nib.load(str(template)).dataobj, dtype=float)
    if a.shape != b.shape:
        raise StepError(f"aligned shape {a.shape} differs from template {b.shape}")
    inside = b > 0
    return float(np.corrcoef(a[inside], b[inside])[0, 1])


def save_qc_image(fa_mni: Path, md_mni: Path, dst: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib

    fa = np.asarray(nib.load(str(fa_mni)).dataobj, dtype=float)
    md = np.asarray(nib.load(str(md_mni)).dataobj, dtype=float)
    c = [n // 2 for n in fa.shape]
    md_hi = np.percentile(md[md > 0], 99) if (md > 0).any() else 1.0
    fig, ax = plt.subplots(2, 3, figsize=(12, 8), facecolor="black")
    for row, (vol, vmax) in enumerate([(fa, 0.8), (md, md_hi)]):
        for col, sl in enumerate([vol[c[0]], vol[:, c[1]], vol[:, :, c[2]]]):
            ax[row, col].imshow(np.rot90(sl), cmap="gray", vmin=0, vmax=vmax)
            ax[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(dst, dpi=80, facecolor="black")
    plt.close(fig)


# ---------------------------------------------------------------- the pipeline


DTI_STEP_KEYS = ["select", "mask", "eddy", "tensor", "align", "qc"]


def preprocess_dti(
    nifti: Path,
    subject_id: str,
    image_id: str,
    series_name: str,
    out_root: Path,
    config: DTIConfig | None = None,
    redo: bool = False,
    recorder: RunRecorder | NullRecorder | None = None,
) -> DTIResult:
    """Run all steps on one DTI series. Never raises for a bad scan: returns a failed result."""
    config = config or DTIConfig()
    rec = recorder or NullRecorder()
    res = DTIResult(subject_id=subject_id, image_id=image_id, input_nifti=str(nifti))
    out = out_root / subject_id
    stem = subject_id
    try:
        check_tools(config)
        bval = nifti.with_name(nifti.name.removesuffix(".nii.gz") + ".bval")
        bvec = bval.with_suffix(".bvec")
        sidecar_file = bval.with_suffix(".json")
        # A finished person (inputs possibly deleted to save space) is reused, not re-read.
        reuse = not redo and final_outputs_exist(out, stem)
        if not reuse:
            for f in (nifti, bval, bvec):
                if not f.exists():
                    raise StepError(f"input not found: {f.name}")
        sidecar = json.loads(sidecar_file.read_text()) if sidecar_file.exists() else {}
        out.mkdir(parents=True, exist_ok=True)

        res.pe_axis, pe_vec, res.pe_source = phase_encoding(sidecar, series_name)
        res.preproc = config.preproc
        gibbs_axis = None
        if config.gibbs:
            gibbs_axis, res.slice_axis_source = slice_axis(sidecar)
            res.slice_axis = gibbs_axis
        res.readout_s, res.readout_source = readout_time(sidecar)

        prefix = out / f"{stem}_eddy"
        corrected = prefix.with_name(prefix.name + ".nii.gz")
        rotated = prefix.with_name(prefix.name + ".eddy_rotated_bvecs")
        fa, md = out / f"{stem}_FA.nii.gz", out / f"{stem}_MD.nii.gz"
        fa_mni, md_mni, tdir = (
            out / f"{stem}_FA_mni.nii.gz",
            out / f"{stem}_MD_mni.nii.gz",
            out / "transforms",
        )
        kept_mask, kept_bval = out / f"{stem}_b0brain_mask.nii.gz", out / f"{stem}_dwi.bval"
        # Finished earlier and cleaned up: reuse the kept results instead of redoing eddy.
        finished = not redo and final_outputs_exist(out, stem)

        clean_file = out / f"{stem}_clean.json"
        with rec.step(subject_id, "select"):
            if finished:
                bv, bc = kept_bval, out / f"{stem}_dwi.bvec"
                bvals = np.atleast_1d(np.loadtxt(kept_bval))
                if clean_file.exists():
                    kept = json.loads(clean_file.read_text())
                    res.noise_sigma, res.cleaner = kept.get("noise_sigma"), kept.get("cleaner", "")
            else:
                cleaned: dict = {}
                dwi, bv, bc, bvals = write_selected(
                    nifti,
                    bval,
                    bvec,
                    out,
                    stem,
                    config.target_voxel_mm,
                    denoise=config.denoise,
                    gibbs_axis=gibbs_axis,
                    threads=config.clean_threads
                    if config.denoiser == "mrtrix"
                    else config.eddy_threads,
                    report=cleaned,
                    denoiser=config.denoiser,
                )
                res.noise_sigma = cleaned.get("noise_sigma")
                if config.denoise or config.gibbs:
                    res.cleaner = (
                        mrtrix_version()
                        if config.denoiser == "mrtrix"
                        else f"dipy {_dipy_version()}"
                    )
            res.input_voxel_mm, res.resampled = input_voxel_info(
                nifti, clean_file, config.target_voxel_mm
            )
            if not finished:
                # kept with the results, so a later rerun that reuses them (after the input
                # was deleted) still reports these
                clean_file.write_text(
                    json.dumps(
                        {
                            "noise_sigma": res.noise_sigma,
                            "cleaner": res.cleaner,
                            "input_voxel_mm": res.input_voxel_mm,
                            "resampled": res.resampled,
                        }
                    )
                )
            res.n_b0 = int((bvals < B0_MAX).sum())
            res.n_directions = int(bvals.size - res.n_b0)
            res.b_value = float(np.median(bvals[bvals >= B0_MAX]))

        with rec.step(subject_id, "mask"):
            mask = kept_mask if finished else brain_mask(dwi, bvals, out, stem, config)
            res.brain_mask_ml = mask_volume_ml(mask)
            check_mask_volume(res.brain_mask_ml)

        with rec.step(subject_id, "eddy"):
            res.eddy_profile = config.eddy_profile
            if not finished and (redo or not (corrected.exists() and rotated.exists())):
                acqp, index = write_eddy_inputs(out, stem, pe_vec, res.readout_s, int(bvals.size))
                eddy_started = time.monotonic()
                corrected, rotated = run_eddy(
                    dwi,
                    mask,
                    bv,
                    bc,
                    acqp,
                    index,
                    prefix,
                    config,
                    on_line=lambda line: rec.note(subject_id, "eddy", line),
                )
                res.eddy_seconds = round(time.monotonic() - eddy_started, 1)
            res.mean_abs_motion_mm, res.mean_rel_motion_mm = eddy_motion(prefix)
            check_motion(res.mean_abs_motion_mm)

        with rec.step(subject_id, "tensor"):
            if finished:
                res.median_fa = median_in_mask(fa, mask)
            else:
                # rotated bvecs from eddy, not the originals
                res.median_fa = fit_tensor(corrected, bv, rotated, mask, fa, md)
            check_median_fa(res.median_fa)

        with rec.step(subject_id, "align"):
            if redo or not (fa_mni.exists() and md_mni.exists() and any(tdir.glob("*"))):
                register_to_template(fa, md, config.fa_template, fa_mni, md_mni, tdir, stem)
            res.template_correlation = template_correlation(fa_mni, config.fa_template)
            check_template_correlation(res.template_correlation)

        qc = out / f"{stem}_qc.png"
        with rec.step(subject_id, "qc"):
            save_qc_image(fa_mni, md_mni, qc)
            if config.eddy_qc:
                qc_dir = out / f"{stem}_eddyqc"
                cnr_maps = prefix.with_name(prefix.name + ".eddy_cnr_maps.nii.gz")
                eddy_files_left = corrected.exists() and cnr_maps.exists()
                if finished and (qc_dir / "qc.json").exists():
                    numbers = read_eddy_quad(qc_dir)
                elif finished and not eddy_files_left:
                    numbers = {}  # in-between files already deleted; cannot be redone
                else:
                    numbers = run_eddy_quad(
                        prefix,
                        out / f"{stem}_index.txt",
                        out / f"{stem}_acqparams.txt",
                        mask,
                        bv,
                        bc,
                        qc_dir,
                        config,
                    )
                res.qc_outliers_pct = numbers.get("qc_outliers_pct")
                res.qc_snr_b0 = numbers.get("qc_snr_b0")
                res.qc_cnr_b1000 = numbers.get("qc_cnr_b1000")
        res.fa_mni, res.md_mni, res.transform_dir, res.qc_image = (
            _rel(fa_mni),
            _rel(md_mni),
            _rel(tdir),
            _rel(qc),
        )
        res.status = "ok"
        if not config.keep_intermediates:
            remove_intermediates(out, stem)
    except StepError as exc:
        res.reason = str(exc)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        res.reason = f"{type(exc).__name__}: {exc}"
    log.info("subject %s -> %s %s", pseudonym(subject_id), res.status, res.reason)
    return res


# Files kept for each person after a successful run (everything else is deleted unless
# --keep-intermediates). These are what feature extraction and the report need.
KEEP_SUFFIXES = (
    "_FA.nii.gz",
    "_MD.nii.gz",
    "_FA_mni.nii.gz",
    "_MD_mni.nii.gz",
    "_b0brain_mask.nii.gz",
    "_dwi.bval",
    "_dwi.bvec",
    "_eddy.eddy_rotated_bvecs",
    "_eddy.eddy_movement_rms",
    "_eddy.eddy_parameters",
    "_acqparams.txt",
    "_index.txt",
    "_qc.png",
    "_clean.json",
)
FINAL_SUFFIXES = (
    "_FA.nii.gz",
    "_MD.nii.gz",
    "_FA_mni.nii.gz",
    "_MD_mni.nii.gz",
    "_b0brain_mask.nii.gz",
    "_dwi.bval",
    "_dwi.bvec",
    "_eddy.eddy_rotated_bvecs",
    "_eddy.eddy_movement_rms",
)


def final_outputs_exist(out: Path, stem: str) -> bool:
    """True when this person's results are complete (with or without in-between files)."""
    tdir = out / "transforms"
    files_ok = all((out / f"{stem}{sfx}").exists() for sfx in FINAL_SUFFIXES)
    return files_ok and tdir.is_dir() and any(tdir.iterdir())


def remove_intermediates(out: Path, stem: str) -> int:
    """Delete in-between files (selected DWI copy, eddy output, b0 mean...). Returns bytes freed.

    Only called after every check passed, and never touches the kept results or transforms.
    """
    freed = 0
    for f in out.iterdir():
        if f.is_file() and f.name.startswith(stem) and not f.name.endswith(KEEP_SUFFIXES):
            freed += f.stat().st_size
            f.unlink()
    # Non-linear warp fields are ~70 MB each. The aligned images are already saved and
    # features are measured on them, so only the small affine files are kept.
    tdir = out / "transforms"
    if tdir.is_dir():
        for f in tdir.glob("*_warp.nii.gz"):
            freed += f.stat().st_size
            f.unlink()
    return freed


def clean_inputs(
    subject_id: str, conversion: pd.DataFrame, raw_dirs: list[Path], dry_run: bool = False
) -> int:
    """Delete this person's converted inputs. Returns bytes freed (or that would be)."""
    rows = conversion[
        (conversion["subject_id"] == subject_id)
        & (conversion["status"] == "ok")
        & conversion["kind"].isin(["dti", "dti_b0_only"])
    ]
    series = [SeriesRef(str(r.image_id), REPO_ROOT / str(r.nifti_path)) for r in rows.itertuples()]
    return delete_inputs(subject_id, series, raw_dirs, dry_run=dry_run).bytes_freed


def median_in_mask(fa: Path, mask: Path) -> float:
    import nibabel as nib

    values = np.asarray(nib.load(str(fa)).dataobj)[np.asarray(nib.load(str(mask)).dataobj) > 0]
    values = values[np.isfinite(values)]
    return float(np.median(values))


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------- command line


def dti_inputs(
    table: Path, out_root: Path | None = None
) -> tuple[list[tuple[str, str, str, Path]], list[tuple[str, str]]]:
    """Chosen series per person, plus (subject, reason) for people with no usable DTI.

    A person whose inputs were deleted after a finished run is counted from the b-values
    kept with their results, so rerunning the same table does not mark them as failed.
    """
    df = pd.read_csv(table, dtype=str)
    df = df[(df["status"] == "ok") & (df["kind"] == "dti")].copy()
    df["path"] = df["nifti_path"].map(lambda p: REPO_ROOT / p)

    def shell_dirs(row: pd.Series) -> int:
        bval = row["path"].with_name(row["path"].name.removesuffix(".nii.gz") + ".bval")
        if not bval.exists() and out_root is not None:
            sid = str(row["subject_id"])
            if final_outputs_exist(out_root / sid, sid):
                return count_shell_dirs(out_root / sid / f"{sid}_dwi.bval")
        return count_shell_dirs(bval)

    df["n_shell_dirs"] = df.apply(shell_dirs, axis=1)
    chosen, skipped = [], []
    for subject, rows in df.groupby("subject_id"):
        try:
            r = choose_series(rows)
            chosen.append((str(subject), str(r.image_id), str(r.series_name), Path(r.path)))
        except StepError as exc:
            skipped.append((str(subject), str(exc)))
    return chosen, skipped


RESULT_FOLDERS: dict[tuple[str, str], tuple[Path, Path]] = {
    ("full", "v1"): (DEFAULT_OUT, DEFAULT_TABLE_OUT),
    ("fast", "v1"): (DEFAULT_OUT_FAST, DEFAULT_TABLE_OUT_FAST),
    ("full", "v2"): (DEFAULT_OUT_V2, DEFAULT_TABLE_OUT_V2),
    ("fast", "v2"): (DEFAULT_OUT_V2_FAST, DEFAULT_TABLE_OUT_V2_FAST),
}


def default_paths(eddy_profile: str, preproc: str) -> tuple[Path, Path]:
    """Default results folder and table for an eddy profile + recipe; each pair is separate."""
    return RESULT_FOLDERS[("full" if eddy_profile == "full" else "fast", preproc)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--table", type=Path, default=DEFAULT_TABLE_IN)
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"default: {_rel(DEFAULT_OUT)} (full) or {_rel(DEFAULT_OUT_FAST)} (fast)",
    )
    ap.add_argument(
        "--results",
        type=Path,
        default=None,
        help=f"default: {_rel(DEFAULT_TABLE_OUT)} (full) or {_rel(DEFAULT_TABLE_OUT_FAST)} (fast)",
    )
    ap.add_argument(
        "--eddy-profile",
        choices=sorted(EDDY_PROFILES),
        default="full",
        help="full = FSL default settings (what the model was trained on); fast = "
        "--niter=2 --fwhm=10,0, NOT validated: compare its features with full's first",
    )
    ap.add_argument(
        "--preproc",
        choices=PREPROC_RECIPES,
        default="v1",
        help="v1 = what the current model was trained on; v2 = adds MP-PCA denoising, "
        "Gibbs-ringing removal and eddy_quad QC, written to its own folders",
    )
    ap.add_argument(
        "--denoiser",
        choices=DENOISERS,
        default="mrtrix",
        help="v2 cleaning program: mrtrix (fast, C++) or dipy (same methods, much slower)",
    )
    ap.add_argument(
        "--clean-threads",
        type=int,
        default=0,
        help="CPU threads for one person's MRtrix cleaning (default: CPUs / jobs)",
    )
    ap.add_argument("--subject", help="only this subject ID")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fa-template", type=Path, default=default_fa_template())
    ap.add_argument("--eddy", default="eddy", help="eddy command (eddy or eddy_cpu)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--events-url", help="also send progress events to this dashboard URL")
    ap.add_argument(
        "--eddy-threads",
        type=int,
        default=1,
        help="CPU threads per eddy (needs a newer FSL; check: eddy --help | grep nthr)",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="people processed at the same time (each runs its own eddy)",
    )
    ap.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="keep big in-between files (eddy output etc.) instead of deleting them",
    )
    ap.add_argument(
        "--delete-inputs",
        action="store_true",
        help="after a person passes every check, delete their converted NIfTI files and the "
        "raw DICOM folders of those series (needs --raw-dir for the DICOM part)",
    )
    ap.add_argument(
        "--raw-dir",
        type=Path,
        action="append",
        default=[],
        help="raw DICOM folder holding <subject>/<series>/<date>/I<id> (repeatable; must be "
        "inside data/raw). Only used with --delete-inputs",
    )
    ap.add_argument(
        "--dry-run-delete",
        action="store_true",
        help="with --delete-inputs: say what would be deleted, delete nothing",
    )
    ap.add_argument(
        "--target-voxel",
        type=float,
        default=2.0,
        help="average scans finer than this (mm) down to it before eddy; 0 keeps native size",
    )
    ap.add_argument(
        "--no-repol",
        action="store_true",
        help="skip eddy outlier replacement (faster; applies to everyone in the run)",
    )
    args = ap.parse_args(argv)
    fast = args.eddy_profile != "full"
    default_out, default_table = default_paths(args.eddy_profile, args.preproc)
    if args.out is None:
        args.out = default_out
    if args.results is None:
        args.results = default_table
    if fast and args.out.resolve() == DEFAULT_OUT.resolve():
        # Existing people would be reused as-is (their full-eddy results), so the fast
        # settings would silently never run, and anything new would mix the two.
        ap.error(f"--eddy-profile {args.eddy_profile} must not write into {_rel(DEFAULT_OUT)}")
    for (_profile, recipe), (folder, _table) in RESULT_FOLDERS.items():
        if args.out.resolve() == folder.resolve() and recipe != args.preproc:
            # Same reason: finished people are reused, so recipes would silently mix.
            ap.error(f"--preproc {args.preproc} must not write into {_rel(folder)} ({recipe})")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = DTIConfig(
        eddy_profile=args.eddy_profile,
        preproc=args.preproc,
        denoiser=args.denoiser,
        clean_threads=args.clean_threads or max(1, (os.cpu_count() or 1) // max(1, args.jobs)),
        fa_template=args.fa_template,
        eddy_command=args.eddy,
        eddy_threads=args.eddy_threads,
        repol=not args.no_repol,
        target_voxel_mm=args.target_voxel,
        keep_intermediates=args.keep_intermediates,
    )
    try:
        check_tools(config)  # fail once, clearly, before starting anyone
    except StepError as exc:
        log.error("%s", exc)
        return 2

    chosen, skipped = dti_inputs(args.table, args.out)
    if args.subject:
        chosen = [c for c in chosen if c[0] == args.subject]
        skipped = [s for s in skipped if s[0] == args.subject]
    if args.limit:
        chosen = chosen[: args.limit]

    conversion = pd.read_csv(args.table, dtype=str)
    everyone = [c[0] for c in chosen] + [s for s, _ in skipped]
    rec = RunRecorder("dti", everyone, DTI_STEP_KEYS, events_url=args.events_url, jobs=args.jobs)
    print(f"run events: {_rel(rec.path)}  (watch live: python models/mri/src/pipeline_monitor.py)")
    results = []
    for subject, reason in skipped:  # no usable DTI series: recorded as failed straight away
        rec.subject_start(subject)
        rec.subject_end(subject, "failed", reason)
        results.append(DTIResult(subject_id=subject, image_id="", input_nifti="", reason=reason))

    def one(item: tuple[str, str, str, Path]) -> DTIResult:
        s, i, n, p = item
        rec.subject_start(s)
        r = preprocess_dti(p, s, i, n, args.out, config, args.redo, recorder=rec)
        rec.subject_end(
            s,
            r.status,
            r.reason,
            metrics={
                "brain_mask_ml": r.brain_mask_ml,
                "mean_abs_motion_mm": r.mean_abs_motion_mm,
                "median_fa": r.median_fa,
                "template_correlation": r.template_correlation,
            },
        )
        if args.delete_inputs and r.status == "ok" and final_outputs_exist(args.out / s, s):
            freed = clean_inputs(s, conversion, args.raw_dir, args.dry_run_delete)
            print(
                f"{pseudonym(s)}: inputs {'would free' if args.dry_run_delete else 'freed'} "
                f"{freed / 1e6:.0f} MB"
            )
        return r

    # Threads are enough: the slow part (eddy) runs as a separate FSL process.
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results += list(pool.map(one, chosen))
    rec.run_end()
    if not results:
        log.error("no DTI series selected from %s", args.table)
        return 2

    table = pd.DataFrame([asdict(r) for r in results])
    args.results.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.results, index=False)
    ok = int((table["status"] == "ok").sum())
    print(f"DTI preprocessing: {ok} ok, {len(table) - ok} failed, of {len(table)}")
    for r in results:
        if r.status != "ok":
            print(f"FAILED subject {pseudonym(r.subject_id)}: {r.reason}")
    print(f"table: {_rel(args.results)}")
    return 0 if ok == len(table) else 1


if __name__ == "__main__":
    sys.exit(main())
