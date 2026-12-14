# Stable AF score

Code for a repeat-stable, within-age discriminative score for hidden atrial fibrillation from sinus-rhythm ECGs, on the ml4af cohort (Gruwez et al. 2023).

This folder is self-contained: the cohort cache, the patient folds, the baseline CNN and the model are all implemented here, and nothing is imported, read or linked from outside it.

## Prerequisites

- The cohort file `ML4AF-FAIR-Z2025124-ecgs.snappy.parquet`, obtained under its data-transfer agreement, at `~/data/ml4af/` or at the path in `ML4AF_PARQUET`.
- The packed Python env, built once on the cluster login node: `bash -l code/hpc/env_build.sh`. It carries its own CPython 3.12.3 (`hpc/python.sh`) and the exact packages of `hpc/requirements-lock.txt`.
- For the external validation, MIMIC-IV-ECG v1.0 (`record_list.csv`, `machine_measurements.csv` and the records zip) at `~/data/mimic-ecg/` or `MIMIC_ECG_DIR`, and MIMIC-IV v3.1 (`hosp/diagnoses_icd.csv.gz`, `hosp/admissions.csv.gz`, `hosp/patients.csv.gz`) at `~/data/mimic-iv/` or `MIMIC_IV_DIR`, both from PhysioNet under its credentialed access.

## Reproduce

From the project folder on the cluster (`~/projects/ecg-af-stable-score`, with this folder as `code/`):

```bash
bash code/run_all.sh
```

It checks the prerequisites and submits the whole pipeline as 60 SLURM jobs in dependency order, under the cluster's limit of 100 submitted jobs per user (each run trains its five folds in one task, and each step after training is one job): the cohort; five training seeds each of the reference CNN, the proposed objective, the ablation (patient batches without the stability term), augmentation consistency, same-patient contrastive pretraining with its fine-tuning, and MC dropout on each reference seed; the proposed objective at stability weights 0.1, 1 and 3 (five seeds each) for the trade-off figure; inference averaging per seed and the five-seed ensembles; the swing measures, the comparisons over seeds and patients, and the calibration; then the figures (`results/figures/`, the manuscript figures in `results/figures/paper/`) and the comparator and calibration tables (`results/tables/`); and the external validation: the MIMIC-IV-ECG cohort, the scoring of every seed of standard training and of the proposed objective, and the analyses (`results/mimic/external.json`); and the comparison by sex on both cohorts (`results/subgroups/subgroups.json`). Before submitting it moves an earlier run's `data/<tag>/` and `~/models/ecg-af-stable-score/<tag>/` to `runs/<time>/` beside them, so no run's predictions are overwritten; with `RESUME=1` it moves nothing and leaves out the cohort, the MIMIC cohort and every run whose five folds are done. The tables are rebuilt from the committed aggregates without the cluster by `python -m stable_af.tables results` from the project folder, with `code/` on `PYTHONPATH`.

A training run gives the same result on the same GPU model and a slightly different one on another model, and SLURM picks the model per job, so a rerun differs from the committed results by the spread between GPU models. Two complete runs on the UTwente cluster gave the proposed objective a rho within 7 days of 0.836 on ml4af in both and 0.871 on MIMIC-IV-ECG in both, and standard training 0.731 and 0.704 on ml4af and 0.783 and 0.760 on MIMIC-IV-ECG; first-ECG AUROC differed by at most 0.001 for the proposed objective and standard training.

The settings that `run_all.sh` fixes were chosen on fold-0 validation. `bash code/run_development.sh`, run after `run_all.sh`, submits those development runs and applies the choice rule to them; `python -m stable_af.choose results` applies the rule to the committed results.

## Running on another cluster

`run_all.sh` reads its cluster settings from environment variables, each with the University of Twente value as its default (`code/hpc/cluster.sh`), and stops before it submits anything when one of them does not exist on the cluster it runs on:

| Variable | Default | What it sets |
| --- | --- | --- |
| `GPU_PARTITION` | `main-gpu` | partition of the GPU jobs |
| `GPU_GRES` | `gpu:1` | GPU request of each GPU job; empty: the `--gres` line of each job script |
| `GPU_CONSTRAINT` | empty | node feature of the GPU jobs (the GPU model); empty: any node |
| `GPU_EXCLUDE` | `ctit088` | nodes the GPU jobs avoid; empty: none |
| `CPU_PARTITION` | `main-cpu` | partition of the jobs that use no GPU; empty: the `--partition` line of each job script |
| `SLURM_QOS` | empty | quality of service of every job; empty: the cluster default |
| `SCRATCH_ROOT` | `/local` | node-local disk the jobs stage the environment and work on |
| `ENV_PYTHON` | `/usr/bin/python3` | the Python that builds the packed environment and runs it on the nodes |

For example: `GPU_PARTITION=gpu GPU_EXCLUDE= CPU_PARTITION=cpu SCRATCH_ROOT=/scratch bash code/run_all.sh`. `ENV_PYTHON` must be the same minor version on the login node, where the environment is built, and on the compute nodes; a job stops on a node where it is not. The cohort job copies the 18 GB cohort file to node-local disk and therefore avoids the University of Twente node `caserta`, whose `/local` has 16 GB free; `run_all.sh` adds that exclusion only when the cluster has a node of that name.


## Layout

- `stable_af/cohort.py`: the cohort index (patient order, first-ECG flag, days since the previous ECG), the five patient folds (each a 7:1:2 train, validation and test split, a fixed function of `PatNR` and a seed) and the int16 signal array of shape (ECGs, 8 leads, 5000 samples).
- `hpc/cohort.slurm`: builds the index and the aggregate summary `results/cohort/cohort_summary.json`, and checks the signal array build. `hpc/cohort_summary.slurm` writes that summary again from an existing index (counts, age bands, sex, age and ECGs per patient).
- `hpc/cluster.sh`: the cluster settings `run_all.sh` reads ("Running on another cluster").
- `hpc/env_build.sh`, `hpc/python.sh`, `hpc/requirements-lock.txt`, `hpc/env_stage.sh`, `hpc/scratch.sh`: the packed env, the Python it carries, its exact package versions and the node-local scratch every job uses.
- `stable_af/model.py`: the published CNN (the Attia et al. 2019 network), 188,852 parameters; its variants with an age offset on the AF logit, with age-modulated feature maps and with a standardised (variance-pinned) AF logit; and the patient-level teacher (attention pooling over a patient's ECGs).
- `stable_af/train_baseline.py`: standard cross-entropy training on one fold, checkpoint chosen on validation first-ECG AUROC.
- `stable_af/objective.py`: the stable within-age objective on one batch of patients (cross-entropy, within-age ranking of patient mean scores, the stability term on same-patient pairs in ratio, additive, interval, tolerance, directed and soft-rank forms, distillation to the teacher's targets, and a within-age contrastive term on the network's features).
- `stable_af/train_stable.py`: training with that objective, batches built from patients with one or two ECGs each, optionally fitted to the teacher's targets or started from a saved checkpoint; the checkpoint is chosen on a validation measure.
- `stable_af/train_teacher.py`: the patient-level teacher on one fold, cross-fitted over two halves of the training patients, so each training ECG gets a target from a teacher that did not see its patient.
- `stable_af/augment.py`, `stable_af/arms.py`, `stable_af/mc_dropout.py`, `stable_af/pretrain_contrastive.py`: the comparator arms (random views for augmentation consistency and contrastive pretraining; inference averaging and ensembling from predictions; MC dropout; same-patient contrastive pretraining); `hpc/arms.slurm` runs the arms built without training and the calibration.
- `stable_af/calibrate.py`: calibration of the first-ECG probabilities, raw and after a recalibration fitted on the validation patients.
- `stable_af/swing.py`: score swing between repeat ECGs, the age-conditional reliability and the within-age AUROC from out-of-fold predictions.
- `stable_af/compare_seeds.py`: comparison of two arms over their training seeds and the patients (each level the mean over the seeds, the interval from a bootstrap that resamples the patients and each arm's seed), with the non-inferiority verdicts against standard training and the secondary measures; `hpc/compare_seeds.slurm` runs several comparisons in parallel in one job with `COMPARISONS`.
- `stable_af/mimic.py`: the MIMIC-IV-ECG external validation cohort, defined like ml4af, and the lead amplitude check against ml4af (`hpc/mimic.slurm`); the scoring of every cohort ECG with models trained on ml4af, at 4.88 microvolts per ml4af count, each run's score the mean AF logit of its five fold models (`score`, `hpc/mimic_score.slurm`).
- `stable_af/external.py`: the external validation analyses (`hpc/external.slurm`): reliability and non-inferiority on MIMIC, the drop of first-ECG AUROC and AUPRC from ml4af to MIMIC per arm with one model per ECG on both cohorts, the first-ECG flag flips on both cohorts at each run's ml4af threshold, and the score change of AF patients near and far from the first AF event; intervals over patients and training seeds.
- `stable_af/compare.py`: paired comparison of two runs on the out-of-fold test predictions (DeLong for first-ECG AUROC, a patient bootstrap for AUPRC, within-age AUROC and reliability) and the non-inferiority margins.
- `stable_af/subgroups.py`: first-ECG AUROC and AUPRC and age-conditional reliability for all patients and for each sex, on ml4af and on MIMIC-IV-ECG, each level and each difference with its interval over the group's patients and the training seeds (`hpc/subgroups.slurm`); `stable_af/tables.py` turns it into `results/tables/subgroups.md`.
- `stable_af/figures.py`: the Direction 1 figures from the swing summaries and the trade-off figure (first-ECG AUPRC against reliability for every single-ECG arm over its seeds and for the proposed objective at four stability weights over their seeds), into `results/figures/`; and, from `results/mimic/external.json` when it exists, the external validation figure `external.png` (first-ECG AUROC and AUPRC on both cohorts with one model per ECG, and the reliability on each).
- `stable_af/choose.py`: the choice rule on the development runs' validation measures (non-inferior AUROC and AUPRC, then the highest reliability); `hpc/choose.slurm` runs it.
- `stable_af/paper_figures.py`: the five manuscript figures as vector PDFs into `results/figures/paper/`, every value read from `results/compare_seeds/`, the per-seed swing summaries and `results/mimic/external.json`: agreement (pair density as the mean over the five seeds, reliability by age band, flag flips), reliability and the variance split, the trade-off over stability weights, the paired differences from each comparator, and the external validation. `hpc/report.slurm` runs it; the manuscript includes copies of these PDFs from `manuscript/figures/`. Without the cluster: `python -m stable_af.paper_figures results` from the project folder, with `code/` on `PYTHONPATH`.
- `stable_af/tables.py`: the comparator table (each arm's levels over its seeds and the method minus the arm with its interval over seeds and patients; the non-inferiority verdict against standard training) and the calibration table, into `results/tables/`; `hpc/report.slurm` runs it with the figures; and, from `results/mimic/external.json` when it exists, the external validation table `external.md` and `external.csv`. `run_all.sh` runs this report job after the external validation job.
- `hpc/train.slurm`: one fold per array task of any of the three trainers, or a group of folds per task with `FOLD_GROUPS`; `hpc/swing.slurm`: the swing measures of a trained run, or of several in one job with `TAGS`; `hpc/arms.slurm`: inference averaging, the ensembles and the calibration, several in one job with `SPECS`; `hpc/compare.slurm`: the paired comparison, several in one job with `PAIRS`, with patient-bootstrap intervals for the co-primaries, AUPRC and the secondary measures (reliability per age band and label, over all ages, flag flips, variance shares).
- `tests/`: the fold function, the patient order, the network, the swing measures, the objective's terms and the patient sampler, the memory bank, the age offset and age modulation, the distillation term, the interval term, the within-age contrastive term, the teacher's pooling and sampler, the paired comparison, the comparison over seeds and patients, the figure aggregates, the MIMIC cohort codes, unit conversion and scoring, and the external validation analyses.

License: MIT (`LICENSE`).
