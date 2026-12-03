# Stable AF score

Code for a repeat-stable, within-age discriminative score for hidden atrial fibrillation from sinus-rhythm ECGs, on the ml4af cohort (Gruwez et al. 2023).

This folder is self-contained: the cohort cache, the patient folds, the baseline CNN and the model are all implemented here, and nothing is imported, read or linked from outside it.

## Prerequisites

- The cohort file `ML4AF-FAIR-Z2025124-ecgs.snappy.parquet`, obtained under its data-transfer agreement, at `~/data/ml4af/` or at the path in `ML4AF_PARQUET`.
- The packed Python env, built once on the UTwente cluster login node: `bash -l code/hpc/env_build.sh`.

## Reproduce

From the project folder on the cluster (`~/projects/ecg-af-stable-score`, with this folder as `code/`):

```bash
bash code/run_all.sh
```

It checks both prerequisites and submits the whole pipeline as 40 SLURM jobs in dependency order, under the cluster's limit of 100 submitted jobs per user (each model trains its five folds as a two-task array, and each step after training is one job): the cohort; the reference CNN and the proposed objective, five seeds each; the ablation and the comparator arms (MC dropout, augmentation consistency, same-patient contrastive pretraining, age-matched training, age as model input, inference averaging and five-seed ensembles); the swing measures, the paired comparisons and the calibration; then the figures (`results/figures/`) and the comparator and calibration tables (`results/tables/`). The tables are rebuilt from the committed aggregates without the cluster by `python -m stable_af.tables results` from the project folder, with `code/` on `PYTHONPATH`.

The settings that `run_all.sh` fixes were chosen on fold-0 validation. `bash code/run_development.sh`, run after `run_all.sh`, submits those development runs and applies the choice rule to them; `python -m stable_af.choose results` applies the rule to the committed results.

## Layout

- `stable_af/cohort.py`: the cohort index (patient order, first-ECG flag, days since the previous ECG), the five patient folds (each a 7:1:2 train, validation and test split, a fixed function of `PatNR` and a seed) and the int16 signal array of shape (ECGs, 8 leads, 5000 samples).
- `hpc/cohort.slurm`: builds the index and the aggregate summary `results/cohort/cohort_summary.json`, and checks the signal array build. `hpc/cohort_summary.slurm` writes that summary again from an existing index (counts, age bands, sex, age and ECGs per patient).
- `hpc/env_build.sh`, `hpc/requirements.txt`, `hpc/env_stage.sh`, `hpc/scratch.sh`: the packed env, its pinned package versions and the node-local scratch every job uses.
- `stable_af/model.py`: the published CNN (the Attia et al. 2019 network), 188,852 parameters; its variants with an age offset on the AF logit, with age-modulated feature maps and with a standardised (variance-pinned) AF logit; and the patient-level teacher (attention pooling over a patient's ECGs).
- `stable_af/train_baseline.py`: standard cross-entropy training on one fold, checkpoint chosen on validation first-ECG AUROC.
- `stable_af/objective.py`: the stable within-age objective on one batch of patients (cross-entropy, within-age ranking of patient mean scores, the stability term on same-patient pairs in ratio, additive and interval forms, distillation to the teacher's targets, and a within-age contrastive term on the network's features).
- `stable_af/train_stable.py`: training with that objective, batches built from patients with one or two ECGs each, optionally fitted to the teacher's targets or started from a saved checkpoint; the checkpoint is chosen on a validation measure.
- `stable_af/train_teacher.py`: the patient-level teacher on one fold, cross-fitted over two halves of the training patients, so each training ECG gets a target from a teacher that did not see its patient.
- `stable_af/augment.py`, `stable_af/arms.py`, `stable_af/mc_dropout.py`, `stable_af/pretrain_contrastive.py`: the comparator arms (random views for augmentation consistency and contrastive pretraining; inference averaging and ensembling from predictions; MC dropout; same-patient contrastive pretraining); `hpc/arms.slurm` runs the arms built without training and the calibration.
- `stable_af/calibrate.py`: calibration of the first-ECG probabilities, raw and after a recalibration fitted on the validation patients.
- `stable_af/swing.py`: score swing between repeat ECGs, the age-conditional reliability and the within-age AUROC from out-of-fold predictions.
- `stable_af/compare.py`: paired comparison of two runs on the out-of-fold test predictions (DeLong for first-ECG AUROC, a patient bootstrap for AUPRC, within-age AUROC and reliability) and the non-inferiority margins.
- `stable_af/figures.py`: the Direction 1 figures from the swing summaries, into `results/figures/`.
- `stable_af/choose.py`: the choice rule on the development runs' validation measures (non-inferior AUROC and AUPRC, then the highest reliability); `hpc/choose.slurm` runs it.
- `stable_af/tables.py`: the comparator table (each arm's levels and the method minus the arm with its interval and non-inferiority verdict) and the calibration table, into `results/tables/`; `hpc/report.slurm` runs it with the figures.
- `hpc/train.slurm`: one fold per array task of any of the three trainers, or a group of folds per task with `FOLD_GROUPS`; `hpc/swing.slurm`: the swing measures of a trained run, or of several in one job with `TAGS`; `hpc/arms.slurm`: inference averaging, the ensembles and the calibration, several in one job with `SPECS`; `hpc/compare.slurm`: the paired comparison, several in one job with `PAIRS`, with patient-bootstrap intervals for the co-primaries, AUPRC and the secondary measures (reliability per age band and label, over all ages, flag flips, variance shares).
- `tests/`: the fold function, the patient order, the network, the swing measures, the objective's terms and the patient sampler, the memory bank, the age offset and age modulation, the distillation term, the interval term, the within-age contrastive term, the teacher's pooling and sampler, the paired comparison and the figure aggregates.

License: MIT (`LICENSE`).
