# models/mri/cloud — running DTI preprocessing on an AWS CPU machine

Runs `preprocess_dti.py --preproc v2` on a bigger machine that processes several people at
once. Recipe **v2** = v1 + MP-PCA denoising and Gibbs-ringing removal (before anything
else touches the signal) + FSL `eddy_quad` QC numbers. It writes to its own folders
(`data/processed/dti_v2`, `data/interim/dti_v2/`), so it never mixes with the v1 results
the current model was trained on. **Everyone is reprocessed with v2**, including the
people already done with v1, and the model is retrained on v2 features.

No GPU is used (CPU eddy, as on the Mac).

**Before any PPMI data goes up:** the MJFF notice email is sent and the decision is
written in the governance note. Data travels only over SSH, sits on an encrypted
disk, and the machine and disk are deleted at the end.

## Files
| File | Runs on | What it does |
|---|---|---|
| `setup_instance.sh` | cloud, once | installs FSL (same version as the Mac), Python 3.13, pinned packages |
| `requirements-cloud.txt` | cloud | package versions copied from the Mac's `.venv` |
| `make_batch.py` | Mac | picks the next N people not finished with v2, writes the batch table + upload list |
| `sync.sh` | Mac | `code` / `push <batch>` / `pull` / `pullcheck` over SSH |
| `run_batch.sh` | cloud, in tmux | runs `preprocess_dti.py --preproc v2` on one batch (default 4 people x 2 threads) |
| `compare_recheck.py` | Mac | checks the cloud reproduces the Mac's v2 FA/MD maps |
| `merge_results.py` | Mac | adds pulled cloud results to `data/interim/dti_v2/dti_preprocess_table.csv` |

## Machine
`c6i.2xlarge` (8 vCPU, 16 GB), Ubuntu 24.04, us-east-1, 60 GB encrypted gp3 disk,
security group allowing SSH from **My IP** only. Fits the account's 8-vCPU quota.
FSL on the Mac: **6.0.7.23** (setup installs the same).

## Order of work
1. **Launch** the machine; `export AWS_HOST=ubuntu@<ip> AWS_KEY=<pem>` on the Mac.
2. **Mac:** `bash models/mri/cloud/sync.sh code`
3. **Cloud:** `bash ~/J26-SE-356/models/mri/cloud/setup_instance.sh 6.0.7.23`
4. **Same-machine check first** (2 people, recipe v2 on both machines):
   - Mac: `python models/mri/src/preprocess_dti.py --preproc v2 --limit 2 --jobs 2`
   - Mac: `python models/mri/cloud/make_batch.py --name check01 --size 2 --recheck`
   - Mac: `bash models/mri/cloud/sync.sh push check01`
   - Cloud (in tmux): `bash ~/J26-SE-356/models/mri/cloud/run_batch.sh check01 2 4 data/processed/dti_cloudcheck`
   - Mac: `bash models/mri/cloud/sync.sh pullcheck` then `python models/mri/cloud/compare_recheck.py`
   - Only continue on **PASS**. The run log also gives the real minutes per person.
5. **Real batches**, repeat: `make_batch.py --name batch01 --size 40` → `sync.sh push batch01`
   → `run_batch.sh batch01` → `sync.sh pull` → `merge_results.py`.
6. **Features + training on v2:**
   `python models/mri/src/dti_features.py --dti-dir data/processed/dti_v2 --interim data/interim/dti_v2 --out data/processed/features/dti_features_v2.csv`
   then retrain with those features.
7. **End:** terminate the machine, delete the disk and any snapshots, note the dates.

## Watching a run (the monitor's Cloud page)
The monitor runs **on the cloud machine** and stays on 127.0.0.1 there; the Mac looks at it
through an SSH tunnel, so nothing is opened to the internet.
- Cloud, in its own tmux window (`tmux new -s monitor`):
  `cd ~/J26-SE-356 && .venv/bin/python models/mri/src/pipeline_monitor.py --disk-gb 60`
- Mac, in a spare terminal (leave it open): `ssh -i $AWS_KEY -N -L 8765:127.0.0.1:8765 $AWS_HOST`
- Mac browser: http://127.0.0.1:8765/cloud

It shows project and batch progress with finish times, cost so far and projected
(estimates from the batches' run time; the AWS Billing page is the real figure), and CPU,
memory, disk and eddy processes, with warnings for a full disk, low memory, a stalled
batch, an idle CPU, a finished batch and a projection above your credits. Prices are flags:
`--hourly-price 0.34 --disk-price 0.08 --credits 100 --project-people 527`.

## Notes
- `make_batch.py` warns when a person's converted NIfTI is gone (v1 runs with
  `--delete-inputs` removed them). Those people must be downloaded and converted again.
- Stop the machine between batches if you're not uploading the next one at once;
  a stopped machine costs only its disk.
- People who fail on the cloud stay "failed" in the table; retry them on the Mac with
  `preprocess_dti.py --preproc v2 --subject <id> --redo`, or in a later batch with
  `make_batch.py --allow-overlap`.
- The v2 QC numbers (`qc_outliers_pct`, `qc_snr_b0`, `qc_cnr_b1000`, `noise_sigma`) are
  recorded but do not exclude anyone yet. Set the exclusion limits after seeing their
  spread, before training, and write down why.
- `predict_scan.py` (desktop app) still uses v1 because the shipped model was trained on
  v1. Switch it to v2 in the same PR that ships a v2-trained model.
