#!/bin/bash
# The one reproduction command. Run on the UTwente cluster login node from ~/projects/ecg-af-stable-score:
#   bash code/run_all.sh
# It checks the prerequisites and submits the whole pipeline as 40 SLURM jobs in dependency order: the cohort; the
# reference CNN and the proposed objective, five seeds each, the ablation and the comparator arms, each as one
# two-task array (folds 0 to 2, folds 3 and 4); one job for inference averaging and the ensembles; one for the
# swing measures, one for the paired comparisons and one for the calibration; then the figures and tables. The
# job count stays under the cluster's limit of 100 submitted jobs per user. The settings of the method
# (additive stability term, beta 0.3) and of the augmentation-consistency arm (strength 0.25, weight 0.3) were
# chosen on fold-0 validation and are fixed here.
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARQUET="${ML4AF_PARQUET:-$HOME/data/ml4af/ML4AF-FAIR-Z2025124-ecgs.snappy.parquet}"
ENV_TARBALL="${ENV_TARBALL:-$HOME/envs/ecg-af-stable-score_env.tgz}"
[ -f "$PARQUET" ] || { echo "ERROR: cohort file $PARQUET missing (obtained under the ml4af data-transfer agreement; or set ML4AF_PARQUET)" >&2; exit 1; }
[ -f "$ENV_TARBALL" ] || { echo "ERROR: $ENV_TARBALL missing; build it first: bash -l code/hpc/env_build.sh" >&2; exit 1; }
cd "$PROJ"; mkdir -p logs
MODELS="$HOME/models/ecg-af-stable-score"
METHOD="--mode additive --alpha 0 --beta 0.3 --report-test"

# train <tag> <dependency or ""> [env assignments...]: the five folds of code/hpc/train.slurm as a two-task array
train() {
  local tag=$1 dep=$2; shift 2
  local d=(); [ -n "$dep" ] && d=(--dependency=afterok:$dep)
  env TAG="$tag" FOLD_GROUPS="0 1 2;3 4" "$@" sbatch --parsable "${d[@]}" --array=0-1 code/hpc/train.slurm
}
# after <job> <script> [env assignments...]: one job of a CPU script after <job>
after() {
  local dep=$1 script=$2; shift 2
  env "$@" sbatch --parsable --dependency=afterok:$dep "code/hpc/$script"
}

COHORT=$(sbatch --parsable code/hpc/cohort.slurm)
echo "submitted cohort job $COHORT"

declare -A JOB
JOB[baseline]=$(train baseline "$COHORT")
JOB[stable_add_b0.3]=$(train stable_add_b0.3 "$COHORT" MODULE=train_stable TRAIN_ARGS="$METHOD")
for s in 1 2 3 4; do
  JOB[baseline_s$s]=$(train baseline_s$s "$COHORT" TRAIN_ARGS="--seed $s")
  JOB[stable_add_b0.3_s$s]=$(train stable_add_b0.3_s$s "$COHORT" MODULE=train_stable TRAIN_ARGS="$METHOD --seed $s")
done
JOB[stable_ce]=$(train stable_ce "$COHORT" MODULE=train_stable TRAIN_ARGS="--alpha 0 --beta 0 --report-test")
JOB[mcdrop]=$(train mcdrop "${JOB[baseline]}" MODULE=mc_dropout TRAIN_ARGS="--checkpoint $MODELS/baseline/fold{fold}/model.pt")
JOB[cons]=$(train cons "$COHORT" TRAIN_ARGS="--aug-strength 0.25 --consistency 0.3")
PRE=$(train contrast_pre "$COHORT" MODULE=pretrain_contrastive)
JOB[contrast_ft]=$(train contrast_ft "$PRE" TRAIN_ARGS="--init $MODELS/contrast_pre/fold{fold}/model.pt")
JOB[agematched]=$(train agematched "$COHORT" TRAIN_ARGS="--age-matched")
JOB[ageinput]=$(train ageinput "$COHORT" TRAIN_ARGS="--age-offset")

TRAINED=""; for t in "${!JOB[@]}"; do echo "submitted $t: job ${JOB[$t]}"; TRAINED="$TRAINED:${JOB[$t]}"; done
TRAINED="${TRAINED#:}"
ENS_B="baseline,baseline_s1,baseline_s2,baseline_s3,baseline_s4"
ENS_M="stable_add_b0.3,stable_add_b0.3_s1,stable_add_b0.3_s2,stable_add_b0.3_s3,stable_add_b0.3_s4"
ARMS=$(after "$TRAINED" arms.slurm SPECS="average:avg_baseline:baseline average:avg_stable_add_b0.3:stable_add_b0.3 \
ensemble:ens5_baseline:$ENS_B ensemble:ens5_stable_add_b0.3:$ENS_M")
echo "submitted averaging and ensembles: job $ARMS"

SWING=$(after "$TRAINED:$ARMS" swing.slurm \
  TAGS="${!JOB[*]} avg_baseline avg_stable_add_b0.3 ens5_baseline ens5_stable_add_b0.3")
PAIRS=""
for arm in baseline stable_ce mcdrop cons contrast_ft agematched ageinput avg_baseline ens5_baseline; do
  PAIRS="$PAIRS stable_add_b0.3:$arm"
done
PAIRS="${PAIRS# } avg_stable_add_b0.3:avg_baseline ens5_stable_add_b0.3:ens5_baseline"
COMPARE=$(after "$TRAINED:$ARMS" compare.slurm PAIRS="$PAIRS")
CALIB=$(after "${JOB[baseline]}:${JOB[stable_add_b0.3]}:${JOB[stable_ce]}" arms.slurm \
  SPECS="calibrate:baseline calibrate:stable_add_b0.3 calibrate:stable_ce")
echo "submitted swing job $SWING, comparison job $COMPARE, calibration job $CALIB"
REPORT=$(sbatch --parsable --dependency=afterok:$SWING:$COMPARE:$CALIB code/hpc/report.slurm)
echo "submitted figures and tables job $REPORT"
