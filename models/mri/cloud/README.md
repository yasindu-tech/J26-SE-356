# models/mri/cloud — running MRI preprocessing on an AWS machine

This is how the cohort_v2 scans were processed (December 2026), kept so the results can be
reproduced and new scans (for example the planned Brno external test) can be processed the
same way. What was run and with which tool versions is in `docs/mri/versions.md`
("Preprocessing recipes").

- **DTI, recipe v2** (`preprocess_dti.py --preproc v2`): MP-PCA denoising and Gibbs-ringing
  removal, then eddy (GPU on a g4dn.xlarge) with eddy QC. Written to `data/processed/dti_v2`.
- **T1** (`preprocess_t1.py`): N4, SynthStrip, ANTs registration to MNI152, FSL FAST, with the
  same tool versions as the Mac (c7i.2xlarge).

**Before any PPMI data goes up:** the decision is written in the governance note. Data travels
only over SSH, sits on an encrypted disk, and the machine and disk are deleted at the end.

## Files

| File | Runs on | What it does |
|---|---|---|
| `setup_instance.sh` | cloud, once | installs FSL (same version as the Mac), MRtrix3, Python and the pinned packages |
| `install_fsl_minimal.sh` | cloud, once | installs only the FSL parts the pipeline uses, at a release's exact versions |
| `requirements-cloud.txt`, `overrides-cloud.txt` | cloud | package versions copied from the Mac's `.venv` |
| `make_batch.py` | Mac | picks the next N people not finished with v2; writes the batch table and upload list |
| `sync.sh` | Mac | `code` / `push <batch>` / `pull` / `t1push` / `t1pull` over SSH |
| `run_batch.sh` | cloud, in tmux | runs DTI recipe v2 on one batch |
| `run_t1.sh` | cloud, in tmux | runs T1 preprocessing on the work lists from `scripts/select_t1_series.py` |
| `merge_results.py` | Mac | adds pulled DTI results to `data/interim/dti_v2/dti_preprocess_table.csv` |
| `merge_t1_results.py` | Mac | adds pulled T1 results to `data/interim/t1_preprocess_table.csv` (step 1 of `scripts/run_mri_training.sh`) |

## Order of work

1. Launch the machine; on the Mac: `export AWS_HOST=ubuntu@<ip> AWS_KEY=<pem>`.
2. Mac: `bash models/mri/cloud/sync.sh code`
3. Cloud: `bash ~/J26-SE-356/models/mri/cloud/setup_instance.sh 6.0.7.23` (the Mac's FSL version).
4. DTI, repeat per batch: `make_batch.py --name batch01 --size 40` → `sync.sh push batch01` →
   `run_batch.sh batch01` (cloud, in tmux) → `sync.sh pull` → `merge_results.py`.
5. T1: `python scripts/select_t1_series.py --parts 4` → `sync.sh t1push` →
   `run_t1.sh 4 --at-once 2` (cloud, in tmux) → `sync.sh t1pull`.
6. Features and training: `bash scripts/run_mri_training.sh fs3`.
7. End: terminate the machine, delete the disk and any snapshots, note the dates.

Progress can be followed with `models/mri/src/pipeline_monitor.py` (pages `/dti` and `/t1`).

## Notes

- People who fail on the cloud stay "failed" in the table; retry them with
  `preprocess_dti.py --preproc v2 --subject <id> --redo`, or in a later batch with
  `make_batch.py --allow-overlap`.
- `make_batch.py` leaves out people whose converted files are gone, and says how many.
- Stop the machine between batches if the next one is not uploaded at once; a stopped machine
  costs only its disk.
