#!/bin/bash
# The one reproduction command. Run on the UTwente cluster login node from ~/projects/ecg-af-stable-score:
#   bash code/run_all.sh
# It checks the prerequisites and submits the whole pipeline as SLURM jobs in dependency order: the cohort; the
# reference CNN and the proposed objective, five seeds each; the ablation and the comparator arms; the swing
# measures, the paired comparisons and the calibration; then the figures and tables. The settings of the method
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
ALL=""

# train <tag> <dependency or ""> [env assignments...]: one five-fold array of code/hpc/train.slurm
train() {
  local tag=$1 dep=$2; shift 2
  local d=(); [ -n "$dep" ] && d=(--dependency=afterok:$dep)
  env TAG="$tag" "$@" sbatch --parsable "${d[@]}" --array=0-4 code/hpc/train.slurm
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

JOB[avg_baseline]=$(after "${JOB[baseline]}" arms.slurm ARM=average SRC=baseline TAG=avg_baseline)
JOB[avg_stable_add_b0.3]=$(after "${JOB[stable_add_b0.3]}" arms.slurm ARM=average SRC=stable_add_b0.3 TAG=avg_stable_add_b0.3)
DEP_ENS_B="${JOB[baseline]}"; DEP_ENS_M="${JOB[stable_add_b0.3]}"
for s in 1 2 3 4; do DEP_ENS_B="$DEP_ENS_B:${JOB[baseline_s$s]}"; DEP_ENS_M="$DEP_ENS_M:${JOB[stable_add_b0.3_s$s]}"; done
JOB[ens5_baseline]=$(after "$DEP_ENS_B" arms.slurm ARM=ensemble TAG=ens5_baseline \
  SRC="baseline baseline_s1 baseline_s2 baseline_s3 baseline_s4")
JOB[ens5_stable_add_b0.3]=$(after "$DEP_ENS_M" arms.slurm ARM=ensemble TAG=ens5_stable_add_b0.3 \
  SRC="stable_add_b0.3 stable_add_b0.3_s1 stable_add_b0.3_s2 stable_add_b0.3_s3 stable_add_b0.3_s4")

for t in "${!JOB[@]}"; do
  echo "submitted $t: job ${JOB[$t]}"
  ALL="$ALL:$(after "${JOB[$t]}" swing.slurm TAG="$t")"
done
for arm in baseline stable_ce mcdrop cons contrast_ft agematched ageinput avg_baseline ens5_baseline; do
  ALL="$ALL:$(after "${JOB[stable_add_b0.3]}:${JOB[$arm]}" compare.slurm TAG=stable_add_b0.3 REF=$arm)"
done
ALL="$ALL:$(after "${JOB[avg_stable_add_b0.3]}:${JOB[avg_baseline]}" compare.slurm TAG=avg_stable_add_b0.3 REF=avg_baseline)"
ALL="$ALL:$(after "${JOB[ens5_stable_add_b0.3]}:${JOB[ens5_baseline]}" compare.slurm TAG=ens5_stable_add_b0.3 REF=ens5_baseline)"
for t in baseline stable_add_b0.3 stable_ce; do
  ALL="$ALL:$(after "${JOB[$t]}" arms.slurm ARM=calibrate TAG=$t)"
done
REPORT=$(sbatch --parsable --dependency=afterok${ALL} code/hpc/report.slurm)
echo "submitted swing, comparison and calibration jobs; figures and tables job $REPORT"
