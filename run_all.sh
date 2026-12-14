#!/bin/bash
# The one reproduction command. Run on the UTwente cluster login node from ~/projects/ecg-af-stable-score:
#   bash code/run_all.sh
# On another cluster than the University of Twente one, set the variables of code/hpc/cluster.sh first, e.g.
#   GPU_PARTITION=gpu GPU_EXCLUDE= CPU_PARTITION=cpu SCRATCH_ROOT=/scratch bash code/run_all.sh
# It checks the prerequisites and submits the whole pipeline as SLURM jobs in dependency order: the cohort; five
# training seeds of standard training, the proposed objective, the ablation (patient batches without the stability
# term), augmentation consistency, same-patient contrastive pretraining with its fine-tuning, and MC dropout on each
# standard-training seed; the proposed objective at stability weights 0.1, 1 and 3 (five seeds) for the trade-off figure;
# each run is one task training its five folds in turn. Then one job for inference averaging (per seed) and the
# five-seed ensembles, one for the swing measures, one for the comparisons over seeds and patients
# (stable_af.compare_seeds), one for the calibration; the external validation on MIMIC-IV-ECG: the cohort, the
# scoring of every seed of standard training and of the proposed objective, and the analyses (stable_af.external,
# results/mimic/external.json), and the comparison by sex on both cohorts (stable_af.subgroups,
# results/subgroups/subgroups.json); then the figures and tables, the external validation's included. 60 jobs in all, under the cluster's
# limit of 100 submitted jobs per user. The settings of the method (additive stability term, beta 0.3) and of the
# augmentation-consistency arm (strength 0.25, weight 0.3) were chosen on fold-0 validation and are fixed here.
#
# Before submitting, the outputs of an earlier run (data/<tag>/ and ~/models/ecg-af-stable-score/<tag>/) are moved
# to data/runs/<time>/ and ~/models/ecg-af-stable-score/runs/<time>/, so no run's predictions are overwritten.
# With RESUME=1 nothing is moved, and the cohort and every training run whose five folds are already done
# (results/<tag>/fold<k>/summary.json) are not submitted again; the jobs after them are.
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARQUET="${ML4AF_PARQUET:-$HOME/data/ml4af/ML4AF-FAIR-Z2025124-ecgs.snappy.parquet}"
ENV_TARBALL="${ENV_TARBALL:-$HOME/envs/ecg-af-stable-score_env.tgz}"
[ -f "$PARQUET" ] || { echo "ERROR: cohort file $PARQUET missing (obtained under the ml4af data-transfer agreement; or set ML4AF_PARQUET)" >&2; exit 1; }
[ -f "$ENV_TARBALL" ] || { echo "ERROR: $ENV_TARBALL missing; build it first: bash -l code/hpc/env_build.sh" >&2; exit 1; }
MIMIC_ECG_DIR="${MIMIC_ECG_DIR:-$HOME/data/mimic-ecg}"; MIMIC_IV_DIR="${MIMIC_IV_DIR:-$HOME/data/mimic-iv}"
for f in "$MIMIC_ECG_DIR/record_list.csv" "$MIMIC_ECG_DIR/machine_measurements.csv" \
         "$MIMIC_ECG_DIR/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip" \
         "$MIMIC_IV_DIR/hosp/diagnoses_icd.csv.gz" "$MIMIC_IV_DIR/hosp/admissions.csv.gz" "$MIMIC_IV_DIR/hosp/patients.csv.gz"; do
  [ -f "$f" ] || { echo "ERROR: $f missing (MIMIC-IV-ECG v1.0 and MIMIC-IV v3.1 from PhysioNet, credentialed; or set MIMIC_ECG_DIR, MIMIC_IV_DIR)" >&2; exit 1; }
done
export MIMIC_ECG_DIR MIMIC_IV_DIR
cd "$PROJ"; mkdir -p logs
source code/hpc/cluster.sh
cluster_check gpu cpu python
MODELS="$HOME/models/ecg-af-stable-score"
METHOD="--mode additive --alpha 0 --beta 0.3 --report-test"
SEEDS=(0 1 2 3 4)
RESUME="${RESUME:-0}"

if [ "$RESUME" != 1 ]; then
  STAMP=$(date +%Y%m%d-%H%M%S)
  for d in data/*/; do
    [ -d "$d" ] || continue; t=$(basename "$d"); case "$t" in ml4af|mimic|runs) continue ;; esac
    mkdir -p "data/runs/$STAMP"; mv "data/$t" "data/runs/$STAMP/$t"
  done
  if [ -d "$MODELS" ]; then
    for d in "$MODELS"/*/; do
      [ -d "$d" ] || continue; t=$(basename "$d"); [ "$t" = runs ] && continue
      mkdir -p "$MODELS/runs/$STAMP"; mv "$MODELS/$t" "$MODELS/runs/$STAMP/$t"
    done
  fi
  [ -d "data/runs/$STAMP" ] && echo "moved the earlier run's outputs to data/runs/$STAMP and $MODELS/runs/$STAMP"
fi

# tag <base> <seed>: the run tag of a training seed (seed 0 has no suffix)
tag() { if [ "$2" = 0 ]; then echo "$1"; else echo "$1_s$2"; fi; }
# done_run <tag>: true when all five folds of the run have their summary and their model; a new run moves the
# models of the earlier run away, so a summary left from that run does not count
done_run() { for k in 0 1 2 3 4; do [ -f "results/$1/fold$k/summary.json" ] && [ -f "$MODELS/$1/fold$k/model.pt" ] || return 1; done; }
# train <tag> <dependency or ""> [env assignments...]: the five folds of code/hpc/train.slurm in one task; its job
# id is left in J, empty when RESUME=1 and the run is done
train() {
  local t=$1 dep=$2; shift 2
  J=""
  if [ "$RESUME" = 1 ] && done_run "$t"; then echo "done already: $t"; return; fi
  local d=(); [ -n "$dep" ] && d=(--dependency=afterok:$dep)
  J=$(env TAG="$t" FOLD_GROUPS="0 1 2 3 4" "$@" sbatch --parsable "${GPU_SBATCH[@]}" "${d[@]}" --array=0 --time=48:00:00 code/hpc/train.slurm)
  echo "submitted $t: job $J"
}
# deps <job ...>: the colon-joined non-empty job ids
deps() { local o=""; for j in "$@"; do [ -n "$j" ] && o="$o:$j"; done; echo "${o#:}"; }
# after <deps> <script> [env assignments...]: one job of a CPU script after the jobs in <deps> (none when empty)
after() {
  local dep=$1 script=$2; shift 2
  local d=(); [ -n "$dep" ] && d=(--dependency=afterok:$dep)
  local o=(${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"}); grep -q "^#SBATCH --gres" "code/hpc/$script" && o=("${GPU_SBATCH[@]}")
  env "$@" sbatch --parsable "${o[@]}" "${d[@]}" "code/hpc/$script"
}

COHORT=""
if [ "$RESUME" = 1 ] && [ -f data/ml4af/index.parquet ]; then echo "done already: cohort"
else COHORT=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} code/hpc/cohort.slurm); echo "submitted cohort job $COHORT"; fi

ALL=(); declare -A BASEJOB; SCORED=()
for s in "${SEEDS[@]}"; do
  sa=(); [ "$s" = 0 ] || sa=(--seed "$s")
  train "$(tag baseline "$s")" "$COHORT" TRAIN_ARGS="${sa[*]}"; BASEJOB[$s]=$J; ALL+=("$J"); SCORED+=("$J")
  train "$(tag stable_add_b0.3 "$s")" "$COHORT" MODULE=train_stable TRAIN_ARGS="$METHOD ${sa[*]}"; ALL+=("$J"); SCORED+=("$J")
  train "$(tag stable_ce "$s")" "$COHORT" MODULE=train_stable TRAIN_ARGS="--alpha 0 --beta 0 --report-test ${sa[*]}"; ALL+=("$J")
  train "$(tag cons "$s")" "$COHORT" TRAIN_ARGS="--aug-strength 0.25 --consistency 0.3 ${sa[*]}"; ALL+=("$J")
  train "$(tag contrast_pre "$s")" "$COHORT" MODULE=pretrain_contrastive TRAIN_ARGS="${sa[*]}"; PRE=$J
  train "$(tag contrast_ft "$s")" "$(deps "$COHORT" "$PRE")" \
    TRAIN_ARGS="--init $MODELS/$(tag contrast_pre "$s")/fold{fold}/model.pt ${sa[*]}"; ALL+=("$PRE" "$J")
  train "$(tag mcdrop "$s")" "$(deps "$COHORT" "${BASEJOB[$s]}")" MODULE=mc_dropout \
    TRAIN_ARGS="--checkpoint $MODELS/$(tag baseline "$s")/fold{fold}/model.pt ${sa[*]}"; ALL+=("$J")
done
for b in 0.1 1 3; do
  for s in "${SEEDS[@]}"; do
    sa=(); [ "$s" = 0 ] || sa=(--seed "$s")
    train "$(tag "stable_add_b$b" "$s")" "$COHORT" MODULE=train_stable \
      TRAIN_ARGS="--mode additive --alpha 0 --beta $b --report-test ${sa[*]}"; ALL+=("$J")
  done
done
TRAINED=$(deps "$COHORT" "${ALL[@]}")

seedlist() { local o=""; for s in "${SEEDS[@]}"; do o="$o,$(tag "$1" "$s")"; done; echo "${o#,}"; }
SPECS=""
for s in "${SEEDS[@]}"; do
  for m in baseline stable_add_b0.3; do SPECS="$SPECS average:$(tag "avg_$m" "$s"):$(tag "$m" "$s")"; done
done
SPECS="$SPECS ensemble:ens5_baseline:$(seedlist baseline) ensemble:ens5_stable_add_b0.3:$(seedlist stable_add_b0.3)"
ARMS=$(after "$TRAINED" arms.slurm SPECS="${SPECS# }")
echo "submitted averaging and ensembles: job $ARMS"

TAGS=""
for m in baseline stable_add_b0.3 stable_ce cons contrast_ft mcdrop avg_baseline avg_stable_add_b0.3; do
  TAGS="$TAGS $(seedlist "$m" | tr ',' ' ')"
done
TAGS="$TAGS ens5_baseline ens5_stable_add_b0.3"
for b in 0.1 1 3; do TAGS="$TAGS $(seedlist "stable_add_b$b" | tr ',' ' ')"; done
SWING=$(after "$(deps "$TRAINED" "$ARMS")" swing.slurm TAGS="${TAGS# }")

M=$(seedlist stable_add_b0.3)
COMPARISONS="method_vs_baseline:$M:$(seedlist baseline):ni,sec"
for arm in stable_ce mcdrop cons contrast_ft avg_baseline; do
  COMPARISONS="$COMPARISONS method_vs_$arm:$M:$(seedlist "$arm"):-"
done
COMPARISONS="$COMPARISONS method_vs_ens5_baseline:$M:ens5_baseline:-"
COMPARISONS="$COMPARISONS avg_method_vs_avg_baseline:$(seedlist avg_stable_add_b0.3):$(seedlist avg_baseline):-"
COMPARISONS="$COMPARISONS ens5_method_vs_ens5_baseline:ens5_stable_add_b0.3:ens5_baseline:-"
COMPARE=$(after "$(deps "$TRAINED" "$ARMS")" compare_seeds.slurm COMPARISONS="$COMPARISONS")
CALIB=$(after "$TRAINED" arms.slurm SPECS="calibrate:baseline calibrate:stable_add_b0.3 calibrate:stable_ce")
echo "submitted swing job $SWING, comparison job $COMPARE, calibration job $CALIB"
MIMIC=""
if [ "$RESUME" = 1 ] && [ -f data/mimic/index.parquet ]; then echo "done already: MIMIC cohort"
else MIMIC=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} code/hpc/mimic.slurm); echo "submitted MIMIC cohort job $MIMIC"; fi
SCORE=$(after "$(deps "$COHORT" "$MIMIC" "${SCORED[@]}")" mimic_score.slurm \
  TAGS="$(seedlist baseline | tr ',' ' ') $(seedlist stable_add_b0.3 | tr ',' ' ')")
EXTERNAL=$(after "$SCORE" external.slurm A_TAGS="$(seedlist stable_add_b0.3 | tr ',' ' ')" B_TAGS="$(seedlist baseline | tr ',' ' ')")
SUBGROUPS=$(after "$SCORE" subgroups.slurm A_TAGS="$(seedlist stable_add_b0.3 | tr ',' ' ')" B_TAGS="$(seedlist baseline | tr ',' ' ')")
echo "submitted MIMIC scoring job $SCORE, external validation job $EXTERNAL and the job by sex $SUBGROUPS"
REPORT=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --dependency=afterok:$SWING:$COMPARE:$CALIB:$EXTERNAL:$SUBGROUPS code/hpc/report.slurm)
echo "submitted figures and tables job $REPORT"
