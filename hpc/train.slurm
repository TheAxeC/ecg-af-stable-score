#!/bin/bash
# Train the published CNN (Attia et al. 2019 network) on one fold per array task, or on a group of folds per task
# with FOLD_GROUPS (groups separated by ";", the task id picks the group, e.g. FOLD_GROUPS="0 1 2;3 4" with
# --array=0-1; the folds of a group train one after the other on one signal array), with standard cross-entropy
# (MODULE=train_baseline, the default) or with the stable within-age objective (MODULE=train_stable), or the
# patient-level teacher whose cross-fitted targets train_stable --teacher reads (MODULE=train_teacher; its
# predictions.parquet holds the teacher logit of every training ECG), the MC dropout arm (MODULE=mc_dropout,
# TRAIN_ARGS="--checkpoint <model.pt>") or same-patient contrastive pretraining (MODULE=pretrain_contrastive; it
# writes no predictions, and train_baseline --init <its model.pt> is the second stage).
# Each task stages the parquet file to node-local scratch, rebuilds the signal array there, trains, and copies back
#   results/<TAG>/fold<k>/summary.json        settings and per-epoch validation measures
#   data/<TAG>/fold<k>/predictions.parquet    AF logit of every validation and test ECG (patient-linked, stays here)
#   ~/models/ecg-af-stable-score/<TAG>/fold<k>/model.pt
# Needs data/ml4af/index.parquet from cohort.slurm. Submit from ~/projects/ecg-af-stable-score:
#   sbatch --array=0-4 code/hpc/train.slurm                                    the reference CNN, TAG=baseline
#   TAG=lr3e-4 TRAIN_ARGS="--lr 3e-4" sbatch --array=0 code/hpc/train.slurm    other settings, own output folders
#   MODULE=train_stable TAG=stable_a1_b1 TRAIN_ARGS="--alpha 1 --beta 1" sbatch --array=0 code/hpc/train.slurm
#   SMOKE=1 [MODULE=...] sbatch --array=0 code/hpc/train.slurm                  two short epochs on a small subset
#   FOLD_GROUPS="0 1 2;3 4" sbatch --array=0-1 code/hpc/train.slurm            all five folds in two tasks
# In TRAIN_ARGS, {fold} is replaced by the array task's fold, e.g. --init ~/models/ecg-af-stable-score/<tag>/fold{fold}/model.pt
#SBATCH --job-name=stableaf-train
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
TASK="${SLURM_ARRAY_TASK_ID:?submit as an array, e.g. --array=0-4}"
if [ -n "${FOLD_GROUPS:-}" ]; then
  IFS=';' read -r -a GROUPS_ <<< "$FOLD_GROUPS"
  [ "$TASK" -lt "${#GROUPS_[@]}" ] || { echo "ERROR: task $TASK has no group in FOLD_GROUPS=$FOLD_GROUPS" >&2; exit 1; }
  read -r -a FOLDS <<< "${GROUPS_[$TASK]}"
else
  FOLDS=("$TASK")
fi
PARQUET="${ML4AF_PARQUET:-$HOME/data/ml4af/ML4AF-FAIR-Z2025124-ecgs.snappy.parquet}"
INDEX="$PROJ/data/ml4af/index.parquet"
MODULE="${MODULE:-train_baseline}"
case "$MODULE" in train_baseline|train_stable|train_teacher|mc_dropout|pretrain_contrastive) ;;
  *) echo "ERROR: MODULE must be train_baseline, train_stable, train_teacher, mc_dropout or pretrain_contrastive" >&2; exit 1 ;; esac
TAG="${TAG:-baseline}"
SMOKE_ARGS=()
if [ "${SMOKE:-0}" = 1 ]; then
  TAG="${MODULE}_smoke"
  case "$MODULE" in
    train_baseline) SMOKE_ARGS=(--epochs 2 --max-train 8192 --max-eval 4000) ;;
    mc_dropout) SMOKE_ARGS=(--max-eval 4000) ;;
    *) SMOKE_ARGS=(--epochs 2 --max-patients 4000) ;;
  esac
fi
[ -f "$PARQUET" ] || { echo "ERROR: $PARQUET missing (ml4af cohort, data-transfer agreement; or set ML4AF_PARQUET)" >&2; exit 1; }
[ -f "$INDEX" ] || { echo "ERROR: $INDEX missing; run code/hpc/cohort.slurm first" >&2; exit 1; }

source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

stage_lock "$PARQUET"
echo "[$TAG $(date +%T)] staging parquet and index"
cp "$PARQUET" "$SCRATCH/ecgs.parquet"
cp "$INDEX" "$SCRATCH/index.parquet"
echo "[$TAG $(date +%T)] building the signal array"
$PY -u -m stable_af.cohort signals "$SCRATCH/ecgs.parquet" "$SCRATCH/signals.npy" --workers "${SLURM_CPUS_PER_TASK:-8}"
rm "$SCRATCH/ecgs.parquet"
stage_unlock

for FOLD in "${FOLDS[@]}"; do
  ARGS="${TRAIN_ARGS:-}"; ARGS="${ARGS//\{fold\}/$FOLD}"; read -r -a EXTRA <<< "$ARGS"
  EXTRA+=("${SMOKE_ARGS[@]}")
  echo "[$TAG $(date +%T)] training fold $FOLD"
  rm -rf "$SCRATCH/out"
  $PY -u -m "stable_af.$MODULE" "$SCRATCH/signals.npy" "$SCRATCH/index.parquet" "$SCRATCH/out" \
    --fold "$FOLD" --workers 8 "${EXTRA[@]}"

  RES="$PROJ/results/$TAG/fold$FOLD"; DAT="$PROJ/data/$TAG/fold$FOLD"; MOD="$HOME/models/ecg-af-stable-score/$TAG/fold$FOLD"
  mkdir -p "$RES" "$DAT" "$MOD"
  cp "$SCRATCH/out/summary.json" "$RES/"
  if [ -f "$SCRATCH/out/predictions.parquet" ]; then cp "$SCRATCH/out/predictions.parquet" "$DAT/"; fi
  cp "$SCRATCH/out/model.pt" "$MOD/"
  echo "[$TAG $(date +%T)] done: $RES, $DAT, $MOD"
done
