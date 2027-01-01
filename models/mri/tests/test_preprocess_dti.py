"""Tests for models/mri/src/preprocess_dti.py.

The choices and checks are tested with tiny synthetic files. eddy, BET and ANTs
need real tools and are checked by eye on real scans. Each check is shown to FAIL
on bad input as well as pass on good input.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "preprocess_dti.py"
spec = importlib.util.spec_from_file_location("preprocess_dti", SRC)
assert spec and spec.loader
d = importlib.util.module_from_spec(spec)
sys.modules["preprocess_dti"] = d
spec.loader.exec_module(d)


def write_dwi(folder: Path, stem: str, bvals: list[float]) -> tuple[Path, Path, Path]:
    n = len(bvals)
    data = np.arange(4 * 4 * 4 * n, dtype=np.float32).reshape(4, 4, 4, n)
    nifti = folder / f"{stem}.nii.gz"
    nib.save(nib.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0])), nifti)
    bval, bvec = folder / f"{stem}.bval", folder / f"{stem}.bvec"
    bval.write_text(" ".join(str(b) for b in bvals) + "\n")
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(3, n))
    vecs /= np.linalg.norm(vecs, axis=0)
    np.savetxt(bvec, vecs)
    return nifti, bval, bvec


# --- shell selection -----------------------------------------------------------


def test_select_shell_keeps_b0_and_b1000_only() -> None:
    bvals = np.array([0, 700, 1000, 1000, 1000, 1000, 1000, 1000, 2000, 5])
    assert d.select_shell(bvals).tolist() == [0, 2, 3, 4, 5, 6, 7, 9]


def test_select_shell_without_b0_fails() -> None:
    with pytest.raises(d.StepError, match="no b0"):
        d.select_shell(np.array([1000.0] * 10))


def test_select_shell_too_few_directions_fails() -> None:
    with pytest.raises(d.StepError, match="need 6"):
        d.select_shell(np.array([0, 1000, 1000, 1000, 2000, 2000, 2000]))


def test_write_selected_drops_other_shells(tmp_path: Path) -> None:
    nifti, bval, bvec = write_dwi(tmp_path, "s", [0, 2000] + [1000] * 6)
    dwi, bv, bc, kept = d.write_selected(nifti, bval, bvec, tmp_path, "out")
    assert kept.tolist() == [0] + [1000] * 6
    assert nib.load(str(dwi)).shape[-1] == 7
    assert np.loadtxt(bc).shape == (3, 7)


def test_write_selected_mismatched_files_fail(tmp_path: Path) -> None:
    nifti, bval, bvec = write_dwi(tmp_path, "s", [0] + [1000] * 6)
    bval.write_text("0 1000 1000\n")  # 3 values for 7 volumes
    with pytest.raises(d.StepError, match="disagree"):
        d.write_selected(nifti, bval, bvec, tmp_path, "out")


# --- choosing one series per person ------------------------------------------------


def test_choose_series_lowest_usable_image_id() -> None:
    rows = pd.DataFrame({"image_id": ["300", "100", "200"], "n_shell_dirs": [32, 0, 32]})
    assert d.choose_series(rows)["image_id"] == "200"  # 100 has no b~1000 shell


def test_choose_series_none_usable_fails() -> None:
    rows = pd.DataFrame({"image_id": ["1", "2"], "n_shell_dirs": [0, 3]})
    with pytest.raises(d.StepError, match="no DTI series"):
        d.choose_series(rows)


def test_choose_series_sorts_numerically_not_as_text() -> None:
    rows = pd.DataFrame({"image_id": ["900", "1000"], "n_shell_dirs": [32, 32]})
    assert d.choose_series(rows)["image_id"] == "900"


# --- phase encoding and readout ------------------------------------------------------


@pytest.mark.parametrize(
    ("sidecar", "name", "axis", "source"),
    [
        ({"PhaseEncodingDirection": "j-"}, "DTI_gated", "j-", "json"),
        ({}, "DTI_RL", "i", "series_name"),
        ({}, "AX_DTI___L_-_R", "i", "series_name"),
        ({}, "DTI_B1000_64dir_PA", "j", "series_name"),
        ({}, "DTI_gated", "j", "assumed"),
    ],
)
def test_phase_encoding_sources(sidecar: dict, name: str, axis: str, source: str) -> None:
    got_axis, vec, got_source = d.phase_encoding(sidecar, name)
    assert (got_axis, got_source) == (axis, source)
    assert sum(abs(v) for v in vec) == 1


def test_readout_from_json_or_fallback() -> None:
    assert d.readout_time({"TotalReadoutTime": 0.04}) == (0.04, "json")
    assert d.readout_time({}) == (d.FALLBACK_READOUT_S, "fallback")
    assert d.readout_time({"TotalReadoutTime": 0}) == (d.FALLBACK_READOUT_S, "fallback")


def test_eddy_inputs(tmp_path: Path) -> None:
    acqp, index = d.write_eddy_inputs(tmp_path, "s", [1, 0, 0], 0.05, 4)
    assert acqp.read_text().split() == ["1", "0", "0", "0.05"]
    assert index.read_text().split() == ["1", "1", "1", "1"]


def test_eddy_motion_parsed(tmp_path: Path) -> None:
    (tmp_path / "s_eddy.eddy_movement_rms").write_text("0.5 0.0\n1.0 0.2\n1.5 0.4\n")
    abs_mm, rel_mm = d.eddy_motion(tmp_path / "s_eddy")
    assert abs_mm == pytest.approx(1.0)
    assert rel_mm == pytest.approx(0.3)


def test_eddy_motion_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(d.StepError, match="movement"):
        d.eddy_motion(tmp_path / "s_eddy")


# --- checks ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("check", "good", "bad"),
    [
        (d.check_mask_volume, 1500.0, 100.0),
        (d.check_median_fa, 0.25, 0.9),
        (d.check_motion, 0.8, 5.0),
        (d.check_template_correlation, 0.8, 0.1),
    ],
)
def test_checks_pass_good_and_fail_bad(check, good: float, bad: float) -> None:
    check(good)
    with pytest.raises(d.StepError):
        check(bad)


@pytest.mark.parametrize(
    "check", [d.check_mask_volume, d.check_median_fa, d.check_motion, d.check_template_correlation]
)
def test_checks_fail_on_nan(check) -> None:
    with pytest.raises(d.StepError):
        check(float("nan"))


def test_missing_template_reported(tmp_path: Path) -> None:
    with pytest.raises(d.StepError, match="FA template"):
        d.check_tools(d.DTIConfig(fa_template=tmp_path / "nope.nii.gz"))


def test_bad_scan_gives_failed_result(tmp_path: Path) -> None:
    cfg = d.DTIConfig(fa_template=tmp_path / "nope.nii.gz")
    res = d.preprocess_dti(tmp_path / "x.nii.gz", "123", "1", "DTI", tmp_path / "out", cfg)
    assert res.status == "failed" and res.reason and res.fa_mni == ""


# --- input selection --------------------------------------------------------------------


def test_dti_inputs_chooses_one_per_person_and_reports_unusable(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(d, "REPO_ROOT", tmp_path)
    write_dwi(tmp_path, "a_I10", [0] + [1000] * 6)
    write_dwi(tmp_path, "a_I11", [0] + [1000] * 6)
    write_dwi(tmp_path, "b_I20", [0, 2000, 2000])
    table = tmp_path / "conv.csv"
    pd.DataFrame(
        {
            "subject_id": ["a", "a", "b", "c"],
            "image_id": ["11", "10", "20", "30"],
            "series_name": ["DTI_RL", "DTI_LR", "DTI_B2000", "MPRAGE"],
            "status": ["ok", "ok", "ok", "ok"],
            "kind": ["dti", "dti", "dti", "t1"],
            "nifti_path": ["a_I11.nii.gz", "a_I10.nii.gz", "b_I20.nii.gz", "c.nii.gz"],
        }
    ).to_csv(table, index=False)
    chosen, skipped = d.dti_inputs(table)
    assert [(c[0], c[1]) for c in chosen] == [("a", "10")]
    assert [s[0] for s in skipped] == ["b"]  # c is a T1, not a DTI person


def test_eddy_arguments_threads_and_repol() -> None:
    p = Path("x")
    fast = d.DTIConfig(eddy_threads=8, repol=False)
    args = d.eddy_arguments(p, p, p, p, p, p, p, fast)
    assert "--nthr=8" in args and "--repol" not in args
    default = d.eddy_arguments(p, p, p, p, p, p, p, d.DTIConfig())
    assert "--repol" in default and not any(a.startswith("--nthr") for a in default)


def test_full_eddy_profile_adds_no_options() -> None:
    p = Path("x")
    cmd = d.eddy_arguments(p, p, p, p, p, p, p, d.DTIConfig())
    assert not any(a.startswith(("--niter", "--fwhm")) for a in cmd)


def test_fast_eddy_profile_sets_iterations_and_smoothing() -> None:
    p = Path("x")
    cmd = d.eddy_arguments(p, p, p, p, p, p, p, d.DTIConfig(eddy_profile="fast"))
    assert "--niter=2" in cmd and "--fwhm=10,0" in cmd
    assert "--repol" in cmd  # outlier replacement stays on


def test_unknown_eddy_profile_is_rejected() -> None:
    p = Path("x")
    with pytest.raises(d.StepError, match="unknown eddy profile"):
        d.eddy_arguments(p, p, p, p, p, p, p, d.DTIConfig(eddy_profile="turbo"))


def test_fast_profile_cannot_write_into_the_full_results_folder() -> None:
    with pytest.raises(SystemExit):
        d.main(["--eddy-profile", "fast", "--out", str(d.DEFAULT_OUT)])


def test_fast_profile_defaults_to_its_own_folders() -> None:
    assert d.DEFAULT_OUT_FAST != d.DEFAULT_OUT
    assert d.DEFAULT_TABLE_OUT_FAST.parent != d.DEFAULT_TABLE_OUT.parent


def test_threads_requested_but_unsupported_is_reported(tmp_path: Path, monkeypatch) -> None:
    template = tmp_path / "t.nii.gz"
    template.write_bytes(b"x")
    monkeypatch.setattr(d.shutil, "which", lambda cmd: "/bin/" + cmd)
    monkeypatch.setattr(d, "eddy_supports_threads", lambda cmd: False)
    with pytest.raises(d.StepError, match="no --nthr"):
        d.check_tools(d.DTIConfig(fa_template=template, eddy_threads=4))


def test_streaming_run_passes_lines_and_reports_failure() -> None:
    seen: list[str] = []
    d._run_streaming(["sh", "-c", "echo one; echo two"], "demo", seen.append)
    assert [x.strip() for x in seen] == ["one", "two"]
    with pytest.raises(d.StepError, match="boom"):
        d._run_streaming(["sh", "-c", "echo boom; exit 3"], "demo", lambda _: None)


def _touch_outputs(out: Path, stem: str, suffixes: tuple[str, ...]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for sfx in suffixes:
        (out / f"{stem}{sfx}").write_bytes(b"x" * 10)
    (out / "transforms").mkdir(exist_ok=True)
    (out / "transforms" / f"{stem}_fwd_affine.mat").write_bytes(b"x")
    (out / "transforms" / f"{stem}_fwd_warp.nii.gz").write_bytes(b"x" * 50)


def test_cleanup_keeps_results_and_deletes_intermediates(tmp_path: Path) -> None:
    _touch_outputs(tmp_path, "s", d.KEEP_SUFFIXES)
    for junk in (
        "_dwi.nii.gz",
        "_eddy.nii.gz",
        "_eddy.eddy_outlier_free_data.nii.gz",
        "_b0mean.nii.gz",
    ):
        (tmp_path / f"s{junk}").write_bytes(b"x" * 100)
    freed = d.remove_intermediates(tmp_path, "s")
    assert freed == 450  # 4 in-between files + the warp field
    left = sorted(f.name for f in tmp_path.iterdir() if f.is_file())
    assert left == sorted(f"s{sfx}" for sfx in d.KEEP_SUFFIXES)
    assert (tmp_path / "transforms" / "s_fwd_affine.mat").exists()  # transforms untouched
    assert d.final_outputs_exist(tmp_path, "s")  # a rerun reuses these, no new eddy


def test_final_outputs_missing_means_not_finished(tmp_path: Path) -> None:
    _touch_outputs(tmp_path, "s", d.FINAL_SUFFIXES)
    (tmp_path / "s_FA_mni.nii.gz").unlink()
    assert not d.final_outputs_exist(tmp_path, "s")


def test_median_in_mask(tmp_path: Path) -> None:
    fa = np.zeros((4, 4, 4), dtype=np.float32)
    fa[:2] = 0.3
    fa[2:] = 0.9
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[:2] = 1  # only the 0.3 half is brain
    nib.save(nib.Nifti1Image(fa, np.eye(4)), tmp_path / "fa.nii.gz")
    nib.save(nib.Nifti1Image(mask, np.eye(4)), tmp_path / "m.nii.gz")
    assert d.median_in_mask(tmp_path / "fa.nii.gz", tmp_path / "m.nii.gz") == pytest.approx(0.3)


# --- averaging fine scans down to 2 mm ---------------------------------------------------


@pytest.mark.parametrize(
    ("zooms", "target", "expected"),
    [
        ((1.0, 1.0, 2.0), 2.0, (2.0, 2.0, 1.0)),  # GE 256x256: average in-plane only
        ((2.0, 2.0, 2.0), 2.0, (1.0, 1.0, 1.0)),  # already 2 mm: untouched
        ((2.5, 2.5, 2.5), 2.0, (1.0, 1.0, 1.0)),  # coarser: never upsampled
        ((1.96, 1.96, 2.0), 2.0, (1.0, 1.0, 1.0)),  # within 5%: untouched
        ((1.0, 1.0, 2.0), 0.0, (1.0, 1.0, 1.0)),  # switched off
        ((1.5, 1.5, 2.0), 2.0, (2.0 / 1.5, 2.0 / 1.5, 1.0)),  # non-whole factor
    ],
)
def test_downsample_factors(zooms, target, expected) -> None:
    assert d.downsample_factors(zooms, target) == pytest.approx(expected)


def test_block_average_values() -> None:
    data = np.arange(4 * 4 * 2, dtype=float).reshape(4, 4, 2)
    out = d.downsample(data, (2.0, 2.0, 1.0))
    assert out.shape == (2, 2, 2)
    assert out[0, 0, 0] == pytest.approx(data[:2, :2, 0].mean())
    assert out[1, 1, 1] == pytest.approx(data[2:, 2:, 1].mean())


def test_new_voxel_sits_at_centre_of_old_block_and_axes_keep_direction() -> None:
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # oblique-ish axes
    affine = np.eye(4)
    affine[:3, :3] = rot @ np.diag([1.0, 1.0, 2.0])
    affine[:3, 3] = [10.0, -5.0, 3.0]
    new = d.resample_affine(affine, (2.0, 2.0, 1.0))
    old_centre = (affine @ np.array([0.5, 0.5, 0.0, 1.0]))[:3]  # middle of voxels 0 and 1
    assert np.allclose(new @ np.array([0, 0, 0, 1.0]), [*old_centre, 1.0])
    unit = lambda m: m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)  # noqa: E731
    assert np.allclose(unit(new), unit(affine))  # same directions, so bvecs stay valid
    assert np.allclose(np.linalg.norm(new[:3, :3], axis=0), [2.0, 2.0, 2.0])


def test_non_whole_factor_interpolates_a_flat_image_exactly() -> None:
    out = d.downsample(np.full((9, 9, 4, 2), 7.0), (1.5, 1.5, 1.0))
    assert out.shape == (6, 6, 4, 2) and np.allclose(out, 7.0)


def test_write_selected_averages_fine_scan_and_keeps_bvecs(tmp_path: Path) -> None:
    bvals = [0, 1000, 1000, 1000, 1000, 1000, 1000]
    nifti, bval, bvec = write_dwi(tmp_path, "s", bvals)
    img = nib.load(str(nifti))
    fine = nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), np.diag([1.0, 1.0, 2.0, 1.0]))
    nib.save(fine, str(nifti))
    dwi, _, bc, _ = d.write_selected(nifti, bval, bvec, tmp_path, "out", target_voxel_mm=2.0)
    out = nib.load(str(dwi))
    assert out.header.get_zooms()[:3] == pytest.approx((2.0, 2.0, 2.0))
    assert out.shape[:2] == (img.shape[0] // 2, img.shape[1] // 2)
    assert np.allclose(np.loadtxt(bc), np.loadtxt(bvec).reshape(3, -1))
    assert d.voxel_summary(nifti, 2.0) == ("1.00x1.00x2.00", True)
    assert d.voxel_summary(nifti, 0.0)[1] is False


def test_too_small_to_resample_fails() -> None:
    with pytest.raises(d.StepError, match="too small"):
        d.downsample(np.ones((1, 1, 1)), (2.0, 2.0, 1.0))


# --- deleting inputs after a finished run --------------------------------------------------


def _finished_outputs(out: Path, stem: str) -> None:
    (out / "transforms").mkdir(parents=True, exist_ok=True)
    (out / "transforms" / "a_affine.mat").write_bytes(b"x")
    for suffix in d.FINAL_SUFFIXES:
        (out / f"{stem}{suffix}").write_bytes(b"x")
    (out / f"{stem}_dwi.bval").write_text("0 1000 1000 1000 1000 1000 1000\n")


def _table(tmp_path: Path, nifti: Path, subject: str) -> Path:
    path = tmp_path / "conv.csv"
    pd.DataFrame(
        {
            "subject_id": [subject],
            "image_id": ["111"],
            "series_name": ["Ax_DTI"],
            "status": ["ok"],
            "kind": ["dti"],
            "nifti_path": [str(nifti)],
        }
    ).to_csv(path, index=False)
    return path


def test_finished_person_with_deleted_inputs_is_still_chosen(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _finished_outputs(out / "S1", "S1")
    table = _table(tmp_path, tmp_path / "gone" / "S1_I111.nii.gz", "S1")  # inputs not there
    chosen, skipped = d.dti_inputs(table, out)
    assert [c[0] for c in chosen] == ["S1"] and skipped == []


def test_voxel_info_of_a_deleted_input_comes_from_the_saved_results(tmp_path: Path) -> None:
    clean = tmp_path / "S1_clean.json"
    clean.write_text('{"noise_sigma": 1.0, "input_voxel_mm": "1.00x1.00x2.00", "resampled": true}')
    assert d.input_voxel_info(tmp_path / "gone.nii.gz", clean, 2.0) == ("1.00x1.00x2.00", True)


def test_voxel_info_of_a_deleted_input_from_an_older_run_is_unknown_not_guessed(
    tmp_path: Path,
) -> None:
    clean = tmp_path / "S1_clean.json"
    clean.write_text('{"noise_sigma": 1.0, "cleaner": "mrtrix"}')  # saved before this fix
    assert d.input_voxel_info(tmp_path / "gone.nii.gz", clean, 2.0) == (
        "unknown (input deleted)",
        None,
    )
    assert d.input_voxel_info(tmp_path / "gone.nii.gz", tmp_path / "none.json", 2.0)[1] is None


def test_voxel_info_reads_the_input_when_it_is_there(tmp_path: Path) -> None:
    import nibabel as nib

    img = nib.Nifti1Image(np.zeros((4, 4, 4, 2), np.float32), np.diag([1.0, 1.0, 2.0, 1.0]))
    img.header.set_zooms((1.0, 1.0, 2.0, 1.0))
    nifti = tmp_path / "S1.nii.gz"
    nib.save(img, str(nifti))
    assert d.input_voxel_info(nifti, tmp_path / "none.json", 2.0) == ("1.00x1.00x2.00", True)


def test_unfinished_person_with_missing_inputs_fails_loudly(tmp_path: Path) -> None:
    table = _table(tmp_path, tmp_path / "gone" / "S1_I111.nii.gz", "S1")
    with pytest.raises(FileNotFoundError):
        d.dti_inputs(table, tmp_path / "out")


def test_clean_inputs_only_touches_the_named_person(tmp_path: Path, monkeypatch) -> None:
    import input_cleanup

    nifti_root = tmp_path / "data" / "processed" / "nifti"
    monkeypatch.setattr(input_cleanup, "NIFTI_ROOT", nifti_root)
    monkeypatch.setattr(d, "REPO_ROOT", tmp_path)
    mine = nifti_root / "S1" / "S1_I111.nii.gz"
    theirs = nifti_root / "S2" / "S2_I222.nii.gz"
    for f in (mine, theirs):
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
    conv = pd.DataFrame(
        {
            "subject_id": ["S1", "S2"],
            "image_id": ["111", "222"],
            "status": ["ok", "ok"],
            "kind": ["dti", "dti"],
            "nifti_path": [str(mine.relative_to(tmp_path)), str(theirs.relative_to(tmp_path))],
        }
    )
    assert d.clean_inputs("S1", conv, [], dry_run=True) == 1
    assert mine.exists()
    d.clean_inputs("S1", conv, [])
    assert not mine.exists() and theirs.exists()


# --- recipe v2: denoising, Gibbs removal, eddy_quad QC ---------------------------


def test_v1_stays_the_default_and_turns_nothing_on() -> None:
    c = d.DTIConfig()
    assert c.preproc == "v1"
    assert not (c.denoise or c.gibbs or c.eddy_qc)


def test_v2_turns_on_denoise_gibbs_and_qc() -> None:
    c = d.DTIConfig(preproc="v2")
    assert c.denoise and c.gibbs and c.eddy_qc


def test_unknown_recipe_is_rejected(tmp_path: Path) -> None:
    template = tmp_path / "t.nii.gz"
    template.write_bytes(b"x")
    with pytest.raises(d.StepError, match="unknown preprocessing recipe"):
        d.check_tools(d.DTIConfig(fa_template=template, preproc="v9"))


def test_v2_needs_eddy_quad(tmp_path: Path, monkeypatch) -> None:
    template = tmp_path / "t.nii.gz"
    template.write_bytes(b"x")
    monkeypatch.setattr(d.shutil, "which", lambda cmd: None if cmd == "eddy_quad" else cmd)
    d.check_tools(d.DTIConfig(fa_template=template))  # v1 does not need it
    with pytest.raises(d.StepError, match="eddy_quad"):
        d.check_tools(d.DTIConfig(fa_template=template, preproc="v2"))


def test_cnr_maps_only_for_v2() -> None:
    p = Path("x")
    assert "--cnr_maps" not in d.eddy_arguments(p, p, p, p, p, p, p, d.DTIConfig())
    assert "--cnr_maps" in d.eddy_arguments(p, p, p, p, p, p, p, d.DTIConfig(preproc="v2"))


@pytest.mark.parametrize(
    ("sidecar", "axis", "source"),
    [
        ({"SliceEncodingDirection": "k"}, 2, "json"),
        ({"SliceEncodingDirection": "j-"}, 1, "json"),
        ({"SliceEncodingDirection": "i"}, 0, "json"),
        ({}, 2, "assumed"),
        ({"SliceEncodingDirection": "?"}, 2, "assumed"),
    ],
)
def test_slice_axis(sidecar: dict, axis: int, source: str) -> None:
    assert d.slice_axis(sidecar) == (axis, source)


def _noisy_scan(sigma: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Smooth 'brain' signal that differs per volume (like diffusion weighting) + noise."""
    rng = np.random.default_rng(1)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, 12)] * 3, indexing="ij")
    base = 1000.0 * np.exp(-(x**2 + y**2 + z**2))
    weights = np.linspace(1.0, 0.4, 30)
    clean = (base[..., None] * weights[None, None, None, :]).astype(np.float32)
    noisy = clean + rng.normal(0.0, sigma, clean.shape).astype(np.float32)
    return clean, noisy


def test_mppca_reduces_noise_and_estimates_its_level() -> None:
    clean, noisy = _noisy_scan(sigma=20.0)
    out, sigma = d.denoise_mppca(noisy)
    assert out.shape == noisy.shape and out.dtype == np.float32
    err_before = np.sqrt(np.mean((noisy - clean) ** 2))
    err_after = np.sqrt(np.mean((out - clean) ** 2))
    assert err_after < 0.7 * err_before
    assert 10.0 < sigma < 30.0  # true noise level is 20


def test_mppca_rejects_a_3d_image() -> None:
    with pytest.raises(d.StepError, match="4D"):
        d.denoise_mppca(np.ones((8, 8, 8), dtype=np.float32))


def test_mppca_on_a_constant_scan_fails_loudly() -> None:
    with pytest.raises(d.StepError, match="no noise"):
        d.denoise_mppca(np.zeros((10, 10, 10, 12), dtype=np.float32))


def test_gibbs_removal_leaves_a_flat_image_alone_and_keeps_shape() -> None:
    flat = np.full((10, 10, 6, 3), 500.0, dtype=np.float32)
    out = d.remove_gibbs(flat, axis=2)
    assert out.shape == flat.shape
    assert np.allclose(out, 500.0, atol=1e-3)


def test_gibbs_removal_reduces_ringing_next_to_an_edge() -> None:
    # A sharp-edged band, "acquired" by keeping only the central k-space of a finer image:
    # that truncation is what makes real scans ring. The correction should cut the overshoot.
    big, small = 256, 64
    band = np.zeros((big, big))
    band[:, big // 2 : 7 * big // 8] = 1.0
    k = np.fft.fftshift(np.fft.fft2(band))
    c, h = big // 2, small // 2
    acquired = np.real(np.fft.ifft2(np.fft.ifftshift(k[c - h : c + h, c - h : c + h])))
    acquired *= (small * small) / (big * big)
    vol = np.repeat(acquired[:, :, None], 3, axis=2)[..., None].astype(np.float32)
    out = d.remove_gibbs(vol, axis=2)
    assert vol.max() - 1.0 > 0.05  # the test image really rings
    assert out.max() - 1.0 < 0.5 * (vol.max() - 1.0)


def test_write_selected_v2_denoises_before_averaging(tmp_path: Path) -> None:
    clean, noisy = _noisy_scan(sigma=20.0)
    nifti = tmp_path / "s.nii.gz"
    nib.save(nib.Nifti1Image(noisy, np.diag([1.0, 1.0, 1.0, 1.0])), nifti)
    bvals = [0, 0] + [1000] * 28
    bval, bvec = tmp_path / "s.bval", tmp_path / "s.bvec"
    bval.write_text(" ".join(str(b) for b in bvals) + "\n")
    vecs = np.random.default_rng(0).normal(size=(3, 30))
    np.savetxt(bvec, vecs / np.linalg.norm(vecs, axis=0))
    report: dict = {}
    dwi, _, _, kept = d.write_selected(
        nifti, bval, bvec, tmp_path, "s", 2.0, denoise=True, gibbs_axis=2, report=report
    )
    img = nib.load(str(dwi))
    assert img.shape == (6, 6, 6, 30)  # averaged 1 mm -> 2 mm after cleaning
    assert kept.size == 30
    assert 10.0 < report["noise_sigma"] < 30.0


def test_write_selected_v1_is_unchanged_by_the_new_options(tmp_path: Path) -> None:
    nifti, bval, bvec = write_dwi(tmp_path, "s", [0, 1000, 1000, 1000, 1000, 1000, 1000])
    report: dict = {}
    dwi, *_ = d.write_selected(nifti, bval, bvec, tmp_path, "s", report=report)
    assert report == {}
    assert np.array_equal(
        np.asarray(nib.load(str(dwi)).dataobj), np.asarray(nib.load(str(nifti)).dataobj)
    )


def test_read_eddy_quad_numbers(tmp_path: Path) -> None:
    (tmp_path / "qc.json").write_text(
        '{"qc_outliers_tot": 1.25, "qc_cnr_avg": [22.5, 1.8], "qc_mot_abs": 0.4}'
    )
    assert d.read_eddy_quad(tmp_path) == {
        "qc_outliers_pct": 1.25,
        "qc_snr_b0": 22.5,
        "qc_cnr_b1000": 1.8,
    }


def test_read_eddy_quad_blank_values_stay_blank(tmp_path: Path) -> None:
    (tmp_path / "qc.json").write_text('{"qc_outliers_tot": "nan", "qc_cnr_avg": [9.0]}')
    assert d.read_eddy_quad(tmp_path) == {
        "qc_outliers_pct": None,
        "qc_snr_b0": 9.0,
        "qc_cnr_b1000": None,
    }


def test_read_eddy_quad_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(d.StepError, match="qc.json"):
        d.read_eddy_quad(tmp_path)


def test_run_eddy_quad_replaces_an_old_folder(tmp_path: Path, monkeypatch) -> None:
    qc_dir = tmp_path / "s_eddyqc"
    qc_dir.mkdir()
    (qc_dir / "stale.txt").write_text("old")
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], what: str) -> None:
        calls.append(cmd)
        assert not qc_dir.exists()  # eddy_quad must get a fresh folder
        qc_dir.mkdir()
        (qc_dir / "qc.json").write_text('{"qc_outliers_tot": 0.5, "qc_cnr_avg": [20, 2]}')

    monkeypatch.setattr(d, "_run", fake_run)
    p = tmp_path / "x"
    numbers = d.run_eddy_quad(p, p, p, p, p, p, qc_dir, d.DTIConfig(preproc="v2"))
    assert numbers["qc_outliers_pct"] == 0.5
    assert calls[0][0] == "eddy_quad" and calls[0][-2:] == ["-o", str(qc_dir)]


def test_each_recipe_and_profile_has_its_own_folders() -> None:
    outs = [o for o, _ in d.RESULT_FOLDERS.values()]
    tables = [t for _, t in d.RESULT_FOLDERS.values()]
    assert len(set(outs)) == len(outs) and len(set(tables)) == len(tables)
    assert d.default_paths("full", "v1") == (d.DEFAULT_OUT, d.DEFAULT_TABLE_OUT)
    assert d.default_paths("full", "v2") == (d.DEFAULT_OUT_V2, d.DEFAULT_TABLE_OUT_V2)


def test_v2_cannot_write_into_the_v1_results_folder() -> None:
    with pytest.raises(SystemExit):
        d.main(["--preproc", "v2", "--out", str(d.DEFAULT_OUT)])


def test_v1_cannot_write_into_the_v2_results_folder() -> None:
    with pytest.raises(SystemExit):
        d.main(["--preproc", "v1", "--out", str(d.DEFAULT_OUT_V2)])


def test_cleaning_runs_in_a_child_process_and_matches_in_process() -> None:
    clean, noisy = _noisy_scan(sigma=20.0)
    out, sigma = d.clean_signal(noisy, denoise=True, gibbs_axis=2)
    ref, ref_sigma = d.denoise_mppca(noisy)
    ref = d.remove_gibbs(ref, 2)
    assert np.allclose(out, ref) and sigma == pytest.approx(ref_sigma)


def test_cleaning_error_in_the_child_becomes_a_step_error() -> None:
    with pytest.raises(d.StepError, match="denoising / Gibbs removal failed"):
        d.clean_signal(np.zeros((10, 10, 10, 12), dtype=np.float32), True, None)


def test_nothing_to_clean_does_not_start_a_process() -> None:
    data = np.ones((2, 2, 2, 3), dtype=np.float32)
    out, sigma = d.clean_signal(data, False, None)
    assert out is data and sigma is None


# --- v2 cleaning with MRtrix3 -----------------------------------------------------

needs_mrtrix = pytest.mark.skipif(
    shutil.which("dwidenoise") is None or shutil.which("mrdegibbs") is None,
    reason="MRtrix3 not installed",
)


def test_mrtrix_commands_use_the_original_estimator_and_in_plane_axes(tmp_path: Path) -> None:
    cmds, final, noise = d.mrtrix_commands(tmp_path / "in.nii", tmp_path, True, 2, 3)
    assert [c[0] for c in cmds] == ["dwidenoise", "mrdegibbs"]
    den = cmds[0]
    assert den[den.index("-estimator") + 1] == "Exp1"
    assert den[den.index("-extent") + 1] == "5"
    assert den[den.index("-nthreads") + 1] == "3"
    assert cmds[1][cmds[1].index("-axes") + 1] == "0,1"  # slices along axis 2
    assert final.name == "degibbs.nii" and noise is not None


def test_mrtrix_gibbs_axes_follow_the_slice_axis(tmp_path: Path) -> None:
    cmds, _, noise = d.mrtrix_commands(tmp_path / "in.nii", tmp_path, False, 1, 1)
    assert [c[0] for c in cmds] == ["mrdegibbs"] and noise is None
    assert cmds[0][cmds[0].index("-axes") + 1] == "0,2"


def test_v2_with_mrtrix_needs_its_programs(tmp_path: Path, monkeypatch) -> None:
    template = tmp_path / "t.nii.gz"
    template.write_bytes(b"x")
    monkeypatch.setattr(d.shutil, "which", lambda cmd: None if cmd == "dwidenoise" else cmd)
    with pytest.raises(d.StepError, match="dwidenoise"):
        d.check_tools(d.DTIConfig(fa_template=template, preproc="v2"))
    d.check_tools(d.DTIConfig(fa_template=template, preproc="v2", denoiser="dipy"))
    d.check_tools(d.DTIConfig(fa_template=template))  # v1 never needs MRtrix


def test_unknown_denoiser_is_rejected(tmp_path: Path) -> None:
    template = tmp_path / "t.nii.gz"
    template.write_bytes(b"x")
    with pytest.raises(d.StepError, match="unknown denoiser"):
        d.check_tools(d.DTIConfig(fa_template=template, denoiser="magic"))


def test_mrtrix_failure_becomes_a_step_error(tmp_path: Path, monkeypatch) -> None:
    def boom(cmd: list[str], what: str) -> None:
        raise d.StepError(f"{what} failed (exit 1): bad input")

    monkeypatch.setattr(d, "_run", boom)
    with pytest.raises(d.StepError, match="MRtrix dwidenoise failed"):
        d.clean_with_mrtrix(np.ones((6, 6, 6, 8), np.float32), np.eye(4), True, None, 1)


@needs_mrtrix
def test_mrtrix_denoising_reduces_noise_and_estimates_its_level() -> None:
    clean, noisy = _noisy_scan(sigma=20.0)
    out, sigma = d.clean_with_mrtrix(noisy, np.eye(4), True, None, 2)
    assert out.shape == noisy.shape and out.dtype == np.float32
    err_before = np.sqrt(np.mean((noisy - clean) ** 2))
    err_after = np.sqrt(np.mean((out - clean) ** 2))
    assert err_after < 0.7 * err_before
    assert 10.0 < sigma < 30.0  # true noise level is 20


@needs_mrtrix
def test_mrtrix_and_dipy_give_nearly_the_same_denoised_scan() -> None:
    _, noisy = _noisy_scan(sigma=20.0)
    a, sa = d.clean_with_mrtrix(noisy, np.eye(4), True, None, 2)
    b, sb = d.denoise_mppca(noisy)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.995
    assert sa == pytest.approx(sb, rel=0.25)


@needs_mrtrix
def test_mrtrix_gibbs_removal_reduces_ringing() -> None:
    big, small = 256, 64
    band = np.zeros((big, big))
    band[:, big // 2 : 7 * big // 8] = 1.0
    k = np.fft.fftshift(np.fft.fft2(band))
    c, h = big // 2, small // 2
    acquired = np.real(np.fft.ifft2(np.fft.ifftshift(k[c - h : c + h, c - h : c + h])))
    acquired *= (small * small) / (big * big)
    vol = np.repeat(acquired[:, :, None], 3, axis=2)[..., None].astype(np.float32)
    vol = np.repeat(vol, 2, axis=3)
    out, _ = d.clean_with_mrtrix(vol, np.eye(4), False, 2, 1)
    assert out.max() - 1.0 < 0.5 * (vol.max() - 1.0)


@needs_mrtrix
def test_write_selected_with_mrtrix_reports_noise(tmp_path: Path) -> None:
    _, noisy = _noisy_scan(sigma=20.0)
    nifti = tmp_path / "s.nii.gz"
    nib.save(nib.Nifti1Image(noisy, np.eye(4)), nifti)
    bval, bvec = tmp_path / "s.bval", tmp_path / "s.bvec"
    bval.write_text(" ".join(str(b) for b in [0, 0] + [1000] * 28) + "\n")
    vecs = np.random.default_rng(0).normal(size=(3, 30))
    np.savetxt(bvec, vecs / np.linalg.norm(vecs, axis=0))
    report: dict = {}
    dwi, *_ = d.write_selected(
        nifti,
        bval,
        bvec,
        tmp_path,
        "s",
        2.0,
        denoise=True,
        gibbs_axis=2,
        report=report,
        denoiser="mrtrix",
    )
    assert nib.load(str(dwi)).shape == (6, 6, 6, 30)
    assert 10.0 < report["noise_sigma"] < 30.0
