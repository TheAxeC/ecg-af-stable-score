#!/bin/bash
# The development runs behind the settings that run_all.sh fixes. Run on the UTwente cluster login node from
# ~/projects/ecg-af-stable-score, after run_all.sh has trained the reference (data/ml4af/index.parquet and
# data/baseline/fold0/predictions.parquet are read):
#   bash code/run_development.sh
# It submits, as SLURM jobs in dependency order, the tuning of the reference CNN, the fold-0 rounds of the objective,
# the teacher and its students, the augmentation-consistency grids, the validation measures and the choice of the
# method's and the augmentation arm's settings (stable_af.choose, in logs/stableaf-choose_*.out). Every run is fold 0
# and is selected on validation, except the batch-256 reference, which has five folds and a swing summary.
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARQUET="${ML4AF_PARQUET:-$HOME/data/ml4af/ML4AF-FAIR-Z2025124-ecgs.snappy.parquet}"
ENV_TARBALL="${ENV_TARBALL:-$HOME/envs/ecg-af-stable-score_env.tgz}"
[ -f "$PARQUET" ] || { echo "ERROR: cohort file $PARQUET missing (obtained under the ml4af data-transfer agreement; or set ML4AF_PARQUET)" >&2; exit 1; }
[ -f "$ENV_TARBALL" ] || { echo "ERROR: $ENV_TARBALL missing; build it first: bash -l code/hpc/env_build.sh" >&2; exit 1; }
cd "$PROJ"; mkdir -p logs
for f in data/ml4af/index.parquet data/baseline/fold0/predictions.parquet; do
  [ -f "$f" ] || { echo "ERROR: $PROJ/$f missing; run bash code/run_all.sh first and wait for its baseline jobs" >&2; exit 1; }
done
MODELS="$HOME/models/ecg-af-stable-score"
ALL=""

# run <module> <tag> <train arguments> [job to wait for]: one fold-0 run; its job id is left in JOB
run() {
  if [ -n "${4:-}" ]; then
    JOB=$(MODULE=$1 TAG=$2 TRAIN_ARGS="$3" sbatch --parsable --dependency=afterok:$4 --array=0 code/hpc/train.slurm)
  else
    JOB=$(MODULE=$1 TAG=$2 TRAIN_ARGS="$3" sbatch --parsable --array=0 code/hpc/train.slurm)
  fi
  echo "submitted $2: job $JOB"; ALL="$ALL:$JOB"
}
ref() { run train_baseline "$@"; }
obj() { run train_stable "$@"; }
# val <tag> [job]: the validation measures of a run, results/swing/<tag>_val.json
val() {
  local v
  if [ -n "${2:-}" ]; then
    v=$(VAL_ONLY=1 TAG=$1 sbatch --parsable --dependency=afterok:$2 code/hpc/swing.slurm)
  else
    v=$(VAL_ONLY=1 TAG=$1 sbatch --parsable code/hpc/swing.slurm)
  fi
  ALL="$ALL:$v"
}

# The AUPRC round, submitted alone with ROUND=auprc bash code/run_development.sh: the tolerance and the directed
# stability term on all five folds, validation only (the AUPRC cost of the additive term shows in the five-fold
# validation mean and not on fold 0 alone), each a two-task array like run_all.sh's training jobs. A variant is
# compared with the five-fold validation means of stable_ce and stable_add_b0.3 to stable_add_b0.3_s4.
auprc() {
  local tag=$1 args=$2 j
  j=$(MODULE=train_stable TAG=$tag TRAIN_ARGS="--alpha 0 $args" FOLD_GROUPS="0 1 2;3 4" sbatch --parsable --array=0-1 code/hpc/train.slurm)
  echo "submitted $tag: job $j"
}
if [ "${ROUND:-}" = auprc ]; then
  auprc dev10_tol0.5_b0.3 "--mode tolerance --tolerance 0.5 --beta 0.3"
  auprc dev10_tol1_b0.3 "--mode tolerance --tolerance 1 --beta 0.3"
  auprc dev10_tol0.5_b1 "--mode tolerance --tolerance 0.5 --beta 1"
  auprc dev10_dir_b0.3 "--mode directed --beta 0.3"
  auprc dev10_dir_b0.6 "--mode directed --beta 0.6"
  exit 0
fi
# The soft-rank round, submitted alone with ROUND=rank bash code/run_development.sh: the stability term on soft
# ranks, five folds, validation only. In rank units the additive term's weight 0.3 corresponds to about 12 (the
# score SD of 1.86 against about 0.29 for ranks), so the weights bracket it.
if [ "${ROUND:-}" = rank ]; then
  auprc dev11_rank_t0.1_b10 "--mode soft_rank --rank-temperature 0.1 --beta 10"
  auprc dev11_rank_t0.1_b30 "--mode soft_rank --rank-temperature 0.1 --beta 30"
  auprc dev11_rank_t0.1_b100 "--mode soft_rank --rank-temperature 0.1 --beta 100"
  auprc dev11_rank_t0.3_b30 "--mode soft_rank --rank-temperature 0.3 --beta 30"
  exit 0
fi

# The reference CNN: the batch-256 five-fold run and the fold-0 tuning sweep around it (batch 64 is the default now).
BS256=$(TAG=baseline_bs256 TRAIN_ARGS="--batch-size 256" sbatch --parsable --array=0-4 code/hpc/train.slurm)
echo "submitted baseline_bs256: job $BS256"
ALL="$ALL:$BS256:$(TAG=baseline_bs256 sbatch --parsable --dependency=afterok:$BS256 code/hpc/swing.slurm)"
ref tune_lr3e-4 "--batch-size 256 --lr 3e-4"
ref tune_lr3e-3 "--batch-size 256 --lr 3e-3"
ref tune_wd1e-2 "--batch-size 256 --weight-decay 1e-2"
ref tune_bs64 "--batch-size 64"
val baseline

# First grid: ranking and the ratio stability term.
obj dev_ce "--alpha 0 --beta 0"; CE=$JOB
obj dev_rank "--alpha 1 --beta 0"
obj dev_stab "--alpha 0 --beta 1"
obj dev_a1_b0.3 "--alpha 1 --beta 0.3"
obj dev_a1_b1 "--alpha 1 --beta 1"
obj dev_a1_b3 "--alpha 1 --beta 3"
obj dev_add_a1_b0.3 "--alpha 1 --beta 0.3 --mode additive"
# Second grid: the additive term, the detached ratio, seed repeats.
obj dev2_ce_s1 "--alpha 0 --beta 0 --seed 1"
obj dev2_add_a1_b0.3_s1 "--alpha 1 --beta 0.3 --mode additive --seed 1"
obj dev2_add_a0_b0.3 "--alpha 0 --beta 0.3 --mode additive"
obj dev2_add_a0_b1 "--alpha 0 --beta 1 --mode additive"
obj dev2_add_a0_b3 "--alpha 0 --beta 3 --mode additive"
obj dev2_add_a0.3_b0.3 "--alpha 0.3 --beta 0.3 --mode additive"
obj dev2_det_a0_b0.3 "--alpha 0 --beta 0.3 --mode ratio_detached"
obj dev2_det_a0_b1 "--alpha 0 --beta 1 --mode ratio_detached"
# Within-age elements: memory-bank ranking, age offset, age modulation.
obj dev3_bank_a1_b0 "--rank-bank --alpha 1 --beta 0 --mode additive"
obj dev3_bank_a0.3_b0.3 "--rank-bank --alpha 0.3 --beta 0.3 --mode additive"
obj dev3_bank_a1_b0.3 "--rank-bank --alpha 1 --beta 0.3 --mode additive"
obj dev3_bank_a3_b0.3 "--rank-bank --alpha 3 --beta 0.3 --mode additive"
obj dev3_bank_a1_b0.3_h2 "--rank-bank --alpha 1 --beta 0.3 --mode additive --bandwidth 2"
obj dev4_age_b0 "--age-offset --alpha 0 --beta 0 --mode additive"
obj dev4_age_b0.3 "--age-offset --alpha 0 --beta 0.3 --mode additive"
obj dev4_age_b0.3_s1 "--age-offset --alpha 0 --beta 0.3 --mode additive --seed 1"
obj dev4_age_bank_a0.3_b0.3 "--age-offset --rank-bank --alpha 0.3 --beta 0.3 --mode additive"
obj dev5_film_b0 "--mode additive --alpha 0 --beta 0 --age-film"
obj dev5_film_b0.3 "--mode additive --alpha 0 --beta 0.3 --age-film"
obj dev5_film_b0.3_s1 "--mode additive --alpha 0 --beta 0.3 --age-film --seed 1"
# The patient-level teacher and its students.
run train_teacher teacher ""; T=$JOB
KD="--teacher $PROJ/data/teacher/fold0/predictions.parquet --distill 1"
obj dev6_kd_b0 "--mode additive --alpha 0 --beta 0 $KD" "$T"
obj dev6_kd_b0.3 "--mode additive --alpha 0 --beta 0.3 $KD" "$T"
obj dev6_kd_b0.3_s1 "--mode additive --alpha 0 --beta 0.3 --seed 1 $KD" "$T"
# The interval term and the within-age contrastive term.
obj dev7_int_b0.3 "--mode interval --alpha 0 --beta 0.3"
obj dev7_int_b0.3_s1 "--mode interval --alpha 0 --beta 0.3 --seed 1"
obj dev7_con0.1_b0.3 "--mode additive --alpha 0 --beta 0.3 --contrast 0.1"
obj dev7_con0.3_b0.3 "--mode additive --alpha 0 --beta 0.3 --contrast 0.3"
obj dev7_con0.3_b0 "--mode additive --alpha 0 --beta 0 --contrast 0.3"
# The warm-started ratio and the pinned score.
INIT="--init $MODELS/dev_ce/fold0/model.pt"
obj dev8_rd_b0.3 "--mode ratio_detached --alpha 0 --beta 0.3 --tau2-running 0.01 $INIT" "$CE"
obj dev8_rd_b1 "--mode ratio_detached --alpha 0 --beta 1 --tau2-running 0.01 $INIT" "$CE"
obj dev8_rd_b3 "--mode ratio_detached --alpha 0 --beta 3 --tau2-running 0.01 $INIT" "$CE"
obj dev8_add_b0.3 "--mode additive --alpha 0 --beta 0.3 $INIT" "$CE"
obj dev9_pin_b0.3 "--mode additive --alpha 0 --beta 0.3 --pinned"
obj dev9_pin_b1 "--mode additive --alpha 0 --beta 1 --pinned"
obj dev9_pin_b3 "--mode additive --alpha 0 --beta 3 --pinned"
# Augmentation consistency: full strength, then the grid of strength and weight.
for w in 0.1 0.3 1 10; do ref dev_cons_w$w "--consistency $w"; val dev_cons_w$w "$JOB"; done
for s in 0.5 0.25; do
  for w in 0 0.1 0.3 1; do
    if [ $w = 0 ]; then a="--augment --aug-strength $s"; else a="--aug-strength $s --consistency $w"; fi
    ref dev_aug_s${s}_w$w "$a"; val dev_aug_s${s}_w$w "$JOB"
  done
done

CHOOSE=$(sbatch --parsable --dependency=afterok$ALL code/hpc/choose.slurm)
echo "submitted the validation measures; choice job $CHOOSE"
