# MRI module: versions of data, features and results

Owner: D.G.Y. Sulochana (MRI module). Every number below is a count or an aggregate metric;
no subject IDs belong in this file (CLAUDE.md section 4). The data itself stays under
`data/` and is never committed.

Each data product carries a `*.manifest.json` beside it (written by
`models/mri/src/versioning.py`): the code commit and whether it had uncommitted changes, every
input file with its sha256 fingerprint, the settings, and the counts. To check which inputs a
result used, open its manifest; two results built from the same inputs have the same
fingerprints.

## How things are named

| Product | Version name | Where | Manifest |
|---|---|---|---|
| Preprocessing recipe | `v1` (original), `v2` (MP-PCA + Gibbs + eddy QC) | `data/processed/dti/`, `data/processed/dti_v2/` | per-person result tables |
| Cohort (labels) | `cohort_v2` | `data/interim/mri_labels_v2.csv` | `mri_labels_v2.manifest.json` |
| Feature set | `fs1`, `fs2` (later `fs3`) | `data/processed/features/dtiv2_<set>/` | `t1_features.manifest.json`, `dti_features.manifest.json` |
| Training run | timestamp `YYYYMMDD_HHMMSS` | `data/processed/results/<stamp>/` | `manifest.json` |

## Preprocessing recipes

- **v1**: the original DTI recipe, run on the Mac (CPU eddy). Used by the model shipped in the
  desktop app until a v2 model replaces it.
- **v2**: MP-PCA denoising and Gibbs-ringing removal at native resolution (MRtrix3
  `dwidenoise`, `mrdegibbs`), then averaging to 2 mm, eddy with CNR maps and eddy QC. Run on
  AWS (GPU eddy, g4dn.xlarge). Every person in a v2 model is processed with v2.
- **T1**: N4 bias correction, SynthStrip (Docker image `freesurfer/synthstrip:1.8`), ANTs
  registration to MNI152 (antspyx 0.6.3), FSL FAST (FSL 6.0.7.23). The first 93 people were
  processed on the Mac (Apple silicon), the rest on AWS (c7i.2xlarge, x86) with the same tool
  versions. ANTs registration is not bit-for-bit repeatable even on one machine, so the
  platform difference is within that variation; it is stated here so a reader knows.

## Cohort

- **cohort_v2** (29 Dec 2026): PPMI PD and healthy controls with a T1 and a DTI on the same
  day (selected from the IDA search export `idaSearch_12_15_2026.csv`), DTI processed with v2.
  483 labelled people (325 PD, 158 Control); 476 with both T1 and DTI features (320 PD,
  156 Control). Age 63.0 +- 9.3 (PD) and 63.0 +- 11.3 (Control). Sex M/F 212/113 (PD),
  88/70 (Control). Groups other than PD and Control (prodromal, SWEDD) are left out.
  Excluded from DTI: 10 with no usable DTI series in IDA (failed twice, after their whole
  visit was downloaded), 4 rejected by a quality check.
  - *Deviation from the MRI proposal*: the proposal's cohort was 410 people with paired
    imaging including prodromal and SWEDD; this cohort is PD and Control only, chosen by
    same-day T1 and DTI. The ratio is about 2.06 PD per control; all eligible controls in the
    search export are used.

## Feature sets

- **fs1** (8 deep grey regions: caudate, putamen, pallidum, thalamus, left and right;
  Harvard-Oxford subcortical atlas, FSL). T1: 74 features (tissue fractions and brightness
  statistics per region, plus brain volume and registration scale). DTI: 32 features (FA and
  MD in 11 JHU tracts, MD in the 8 regions, whole white-matter FA and MD medians).
- **fs2** (29 Dec 2026): fs1 plus amygdala, hippocampus and accumbens, left and right
  (14 regions, same atlas). T1: 128 features; DTI: 38 features. Added because the MRI
  proposal's region list includes them and fs1 left them out.
- **fs3** (30 Dec 2026): fs2 plus the substantia nigra in the DTI features. 12 new columns:
  FA and MD in the pars compacta (SNc), the pars reticulata (SNr) and the whole nigra
  (SNc + SNr), left and right, each a probability-weighted mean (`dti_L_SNc_fa_wmean` ...).
  T1: 128 features (same regions as fs2); DTI: 50 features.
  - Atlas: CIT168 subcortical atlas v1.1.0, the `MNI152-FSL` version
    (`CIT168toMNI152-FSL_prob.nii.gz` with `labels.txt`), already on FSL's MNI152 1 mm grid,
    so no extra alignment is needed. Pauli, W. M., Nili, A. N. & Tyszka, J. M. (2018). A
    high-resolution probabilistic in vivo atlas of human subcortical brain nuclei.
    Scientific Data 5, 180063. Licence CC BY 4.0; files from osf.io/jkzwp, downloaded
    30 Dec 2026 into `data/external/cit168/` (not committed; fingerprints in the feature
    manifests). The probabilities are used as weights, as the atlas authors recommend.
  - The atlas has one label for both sides; left and right are split at the midline
    (x = 0 mm). On the real atlas the weights are about 141/148 (SNc), 312/325 (SNr)
    voxel-equivalents left/right, centred near x = +-9, y = -17, z = -13 mm.
  - A person whose scan covers under half of a nigra region's weight fails with the reason,
    as for every other region.
  - The nigra is not added to the T1 features: it has almost no contrast on a T1 scan.
  - Caution for reading results: the nigra is small (SNc about 0.3 ml for both sides), and the
    DTI was acquired at about 2 mm, so each value mixes in neighbouring tissue.
  - *Deviation from the MRI proposal*: the proposal planned AD and RD maps too; v2 keeps only
    FA and MD, so AD and RD would need reprocessing.

## Harmonisation modes (train_mri.py --harmonisation)

- **strict** (default; the only mode whose numbers may be quoted): ComBat fitted per fold on
  the training people only, age and sex as covariates, never the diagnosis; applied unchanged
  to the test people.
- **leaky_dx** (leakage experiment only): ComBat fitted once on everyone, test people
  included, before the split, with the diagnosis kept as a covariate (common published
  practice). Applying it needs every test person's diagnosis.
- **leaky** (leakage experiment only): ComBat fitted once on everyone before the split, age
  and sex only.
- **none** (leakage experiment only): no harmonisation.

Non-strict runs write to `data/processed/results/<stamp>_leak_<mode>/`, their reports are
headed "LEAKAGE EXPERIMENT: do not quote", and the controls are reported but do not stop the
run (catching the leak is part of the result). In this ComBat (the neuroCombat equations) the
diagnosis term is removed and added back for every person, so the label is not copied into
the features directly; what the leaky modes change is that the scanner corrections are
estimated from everyone, including the test people (and, in leaky_dx, with the diagnosis
protected). How much that inflates the score is the measured result, not assumed. It may be
larger where the PD/control mix differs between scanners.

## Models (trained bundles for the app, data/models/mri/)

| Bundle | Recipe | Features | Notes |
|---|---|---|---|
| 20261015_115137_6b64e7a | DTI v1 | fs1 | early cohort; superseded |
| 20261022_220745_b948f12 | DTI v1 | fs1 | `LATEST`, used by the desktop app's MRI result |

No v2 bundle yet. A v2 bundle will be built from the strict pipeline on cohort_v2, with the
feature set chosen before the external test (Brno). Before it ships, predict_scan.py must
extract the same feature set as the bundle (it uses fs1 today) and the bundle must record its
recipe and feature set; a bundle/feature mismatch must stop the prediction, not guess.

## Training runs

All runs: 5-fold x 10 repeats, subject-wise; ComBat fitted inside each training fold;
LightGBM with fixed small-data settings (no tuning); site-prediction gate and
label-permutation control must pass or the run is INVALID.

| Run | Cohort | Features | Set | People (PD) | Main model AUC mean (pooled, 95% CI) | Controls |
|---|---|---|---|---|---|---|
| 20261015_105719 | early v1 | v1, fs1 | paired | 37 (18) | 0.59 (CI 0.40 to 0.78) | valid |
| 20261022_220523 | early v1 | v1, fs1 | paired | 54 (35) | 0.57 (CI 0.43 to 0.74) | valid |
| 20261229_095924 | cohort_v2 | dtiv2, fs1 | t1 | 476 (320) | 0.58 (CI 0.55 to 0.65) | valid |
| 20261229_095924 | cohort_v2 | dtiv2, fs1 | dti | 483 (325) | 0.53 (CI 0.48 to 0.60) | valid |
| 20261229_095924 | cohort_v2 | dtiv2, fs1 | paired | 476 (320) | 0.60 (CI 0.56 to 0.67) | valid |
| 20261229_104209 | cohort_v2 | dtiv2, fs1 | t1 | 476 (320) | 0.58 (0.60, CI 0.55 to 0.65) | valid |
| 20261229_104209 | cohort_v2 | dtiv2, fs1 | dti | 483 (325) | 0.53 (0.54, CI 0.48 to 0.60) | valid |
| 20261229_104209 | cohort_v2 | dtiv2, fs1 | paired | 476 (320) | 0.60 (0.62, CI 0.56 to 0.67) | valid |
| 20261229_104804 | cohort_v2 | dtiv2, fs2 | t1 | 476 (320) | 0.60 (0.62, CI 0.56 to 0.67) | valid |
| 20261229_104804 | cohort_v2 | dtiv2, fs2 | dti | 483 (325) | 0.53 (0.54, CI 0.48 to 0.59) | valid |
| 20261229_104804 | cohort_v2 | dtiv2, fs2 | paired | 476 (320) | 0.61 (0.63, CI 0.58 to 0.69) | valid |
| 20261230_002742 | cohort_v2 | dtiv2, fs3 | t1 | 476 (320) | 0.60 (0.62, CI 0.56 to 0.67) | valid |
| 20261230_002742 | cohort_v2 | dtiv2, fs3 | dti | 483 (325) | 0.57 (0.58, CI 0.52 to 0.64) | valid |
| 20261230_002742 | cohort_v2 | dtiv2, fs3 | paired | 476 (320) | 0.64 (0.65, CI 0.60 to 0.71) | valid |

### Does T1 + DTI beat each part alone? (objective SO4, same people, paired set)

| Run | Set | vs T1 alone | vs DTI alone | vs best single feature |
|---|---|---|---|---|
| 20261229_104209 | fs1 | +0.020 (CI -0.021 to +0.061), 8/10 repeats: **no clear difference** | +0.070 (CI +0.022 to +0.119): **better** | +0.026 (CI -0.023 to +0.074): **no clear difference** |
| 20261229_104804 | fs2 | +0.016 (CI -0.017 to +0.052), 7/10 repeats: **no clear difference** | +0.090 (CI +0.036 to +0.144): **better** | +0.048 (CI -0.003 to +0.098): **no clear difference** |
| 20261230_002742 | fs3 | +0.038 (CI -0.002 to +0.081), 10/10 repeats: **no clear difference** (borderline) | +0.076 (CI +0.032 to +0.125): **better** | +0.069 (CI +0.015 to +0.121): **better** |

Reading: adding DTI to T1 gives no measurable gain in either feature set (the CI includes
zero), so the fusion claim is not made; this null result is the SO4 answer for cohort_v2.
Fusion beats DTI alone, so the useful signal comes mainly from T1. fs2 raised T1 alone from
0.58 to 0.60 (AUC mean); that change has not been tested on the same people yet, so it is
reported as a direction, not a gain. 20261229_104209 is the fs1 re-run of 20261229_095924
with the new report (same numbers, plus pooled AUC and the comparisons).

fs3 (substantia nigra added to DTI, 0 people failed): DTI alone rose from 0.53 to 0.57
(AUC mean; CI 0.52 to 0.64) and T1 + DTI from 0.61 to 0.64 (pooled 0.65, CI 0.60 to 0.71),
the best result so far. T1 + DTI was above T1 alone in all 10 repeats, but the 95% CI of the
difference still touches zero (-0.002), so by the rule set in advance (SO4: the CI must
exclude zero) the fusion claim is not made; it is reported as a borderline, consistent
direction. Three feature sets have now been tried on the same people (all planned in the
proposal), so the fs3 numbers carry some selection optimism; the external test (Brno) is
the fair check of whichever set is carried forward, and it must be chosen before that test.

Notes on 20261229_095924 (made before manifests existed, from uncommitted code at commit
c1cbfec): its features are in `data/processed/features_v2/` (the fs1 set). Its "AUC vs
age+sex" column is measured against an age+sex baseline whose pooled AUC fell below 0.5, so
those differences look larger than they are; from the next run on, the report also shows the
pooled AUC and compares the main model with each part alone (T1 only, DTI only, best single
feature) on the same people, which is what objective SO4 asks.

## Leakage experiment results (30 Dec 2026, cohort_v2, fs3)

Do not quote the non-strict rows as model performance; they measure the leakage penalty.

| Run | Harmonisation | Set | AUC mean | 95% CI | Site gate | Permutation | T1 + DTI vs T1 |
|---|---|---|---|---|---|---|---|
| 20261230_002742 | strict | t1 | 0.599 | 0.56 to 0.67 | pass | pass | |
| 20261230_002742 | strict | dti | 0.570 | 0.52 to 0.64 | pass | pass | |
| 20261230_002742 | strict | paired | 0.635 | 0.60 to 0.71 | pass | pass | +0.038, no clear difference |
| 20261230_004340_leak_leaky_dx | leaky_dx | t1 | 0.609 | 0.57 to 0.67 | pass | pass | |
| 20261230_004340_leak_leaky_dx | leaky_dx | dti | 0.570 | 0.52 to 0.63 | pass | pass | |
| 20261230_004340_leak_leaky_dx | leaky_dx | paired | 0.652 | 0.62 to 0.72 | pass | pass | +0.048, **better** |
| 20261230_004514_leak_leaky | leaky | t1 | 0.595 | 0.56 to 0.66 | pass | pass | |
| 20261230_004514_leak_leaky | leaky | dti | 0.571 | 0.52 to 0.64 | pass | pass | |
| 20261230_004514_leak_leaky | leaky | paired | 0.633 | 0.59 to 0.70 | pass | pass | +0.039, no clear difference |
| 20261230_004648_leak_none | none | t1 | 0.558 | 0.52 to 0.62 | **FAIL** | pass | |
| 20261230_004648_leak_none | none | dti | 0.574 | 0.53 to 0.64 | **FAIL** | pass | |
| 20261230_004648_leak_none | none | paired | 0.590 | 0.55 to 0.65 | **FAIL** | pass | +0.032, no clear difference |

Reading:

1. **leaky_dx** (ComBat on everyone, diagnosis protected) raised the paired AUC by only about
   0.02 (0.635 to 0.652), far smaller than the 0.902 to 0.550 gap Saqib & Horovitz report.
   But it **changed the answer to the research question**: with the leak, T1 + DTI comes out
   "better" than T1 alone (CI above zero); without it, there is no clear difference. A
   careless pipeline would have let us claim the fusion benefit.
2. Neither control caught this mild leak (site gate and permutation both passed). The
   protection against it is the design itself (fit inside each fold), not the two checks;
   the checks catch large leaks and scanner confounding, not every leak.
3. **leaky** (ComBat on everyone, no diagnosis) changed nothing measurable.
4. **none** (no harmonisation) failed the site gate in every set: the scanner was still
   recoverable from the features, so the model could have learned scanners. Its AUC was
   lower (0.590 paired), most likely because scanner differences added noise; in another
   cohort where the PD/control mix differs by scanner, the same pipeline could look better
   instead, for the wrong reason.
5. Possible reasons the inflation is smaller than in Saqib & Horovitz: this ComBat removes
   and adds back the covariate effect for every person, so labels are not copied into the
   features; PD and controls are spread over the scanners here; their pipelines differ in
   features and other steps. These are explanations to check, not established.

## Strength tables for the combining rule (1 Jan 2027, contract v1.3)

Built by `models/mri/src/build_mri_strength_tables.py` from strict run `20261230_002742`
(cohort_v2, fs3), out-of-fold mean per person over 5 folds x 10 repeats. Quartile bands set
without labels; out-of-order bands merged; 95% range by the log method (Simel et al. 1991).
All three shuffle checks pass (means 1.01 to 1.03). Files:
`models/mri/artifacts/strength_tables/strength_table_{paired,t1,dti}.json`.

| Sub-model | Bands (score ranges) | Strengths (95% range) |
|---|---|---|
| paired (lgbm_t1dti), 320 PD / 156 HC | 0-0.5102, 0.5102-0.812, 0.812-1 | x0.45 (0.33-0.61), x1.08 (0.89-1.32), x2.38 (1.54-3.68) |
| t1 (lgbm_t1), 320 / 156 | 0-0.4968, 0.4968-0.6623, 0.6623-0.7711, 0.7711-1 | x0.65 (0.48-0.89), x0.72 (0.53-0.99), x1.31 (0.92-1.86), x1.84 (1.24-2.72) |
| dti (lgbm_dti), 325 / 158 | 0-0.4713, 0.4713-0.6485, 0.6485-0.7751, 0.7751-1 | x0.72 (0.53-0.98), x0.88 (0.64-1.21), x1.23 (0.87-1.73), x1.35 (0.95-1.92) |

Paired: the two middle quartile bands (x1.17, x1.00, overlapping ranges) were merged by the
ordering rule. Reading: MRI moves the odds modestly; with both scans, a top-quarter score
roughly doubles them and a bottom-quarter score roughly halves them. DTI alone is the weakest
(its top band's range includes 1). The paired top band (x2.38) is stronger than T1 alone
(x1.84), consistent with DTI adding to T1. These tables match the fold copies of run
20261230_002742; the app's v2 bundle must be built from the same code and settings, or the
tables rebuilt.

History: v1 fixed-width bands gave a 16-person bottom band with an out-of-order strength;
v1.1 bootstrap ranges were falsely narrow for empty bands; both replaced (contract v1.1-v1.3).

## Planned experiments (decided before running; all results reported)

1. fs2 vs fs1 on cohort_v2: done (runs 20261229_104209 and 20261229_104804, above).
2. fs3: add the substantia nigra: done (run 20261230_002742, above).
3. Leakage experiment (planned 30 Dec 2026, before running): on cohort_v2 with fs3, train
   once with each of leaky_dx, leaky and none (scripts/run_mri_leakage.sh fs3), and compare
   with the strict fs3 run 20261230_002742 (scripts/compare_mri_runs.py --feature-set fs3).
   Reported for each: main-model AUC with CI per set, the site gate and the label-permutation
   control, and T1 + DTI vs T1. Expected: none fails the site gate; the leaky modes score at
   least as high as strict; whether the permutation control flags them is measured, not
   assumed. These numbers are reported as the leakage penalty, never as performance.
   Done: see "Leakage experiment results" above.
4. External test on the Brno dataset (Dryad, CC0), when the download is available.

## App bundle knows its feature set (1 Jan 2027, bundle schema mri-bundle/2)

- `mri_bundle.py` now records the **feature set** (fs1/fs2/fs3) and the **training run** of each
  set. It refuses a run whose T1 and DTI feature sets differ or are unrecorded, and refuses a model
  that uses a column its feature set's code does not make.
- `predict_scan.py` switches the feature code to the bundle's set before measuring a scan (fs3 turns
  on the substantia nigra DTI columns, which need `data/external/cit168/` on the app machine), and
  abstains if any column the model needs was not measured.
- Results now carry `feature_set` and `fusion_model_version` (`mri-<fs>-<set>-<run>`), the key of
  the strength table built from the same run. The combining rule refuses a mismatch.
- Old `mri-bundle/1` bundles still load, as fs1.
- To build the fs3 bundle: `.venv/bin/python models/mri/src/mri_bundle.py` (uses the newest VALID
  run; check it prints `mri-fs3-paired-20261230_002742`, the run the strength tables came from).
