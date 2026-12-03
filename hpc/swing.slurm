#!/bin/bash
# Score swing between repeat ECGs and the two primary measures of a trained model, from its five folds'
# out-of-fold test predictions. Writes results/swing/<TAG>.json (aggregates only). TAGS, a space-separated list,
# measures several runs one after the other in one job.
# Needs data/ml4af/index.parquet and data/<TAG>/fold<k>/predictions.parquet. Submit from ~/projects/ecg-af-stable-score:
#   sbatch code/hpc/swing.slurm                  the baseline CNN
#   TAG=tune_lr3e-4 sbatch code/hpc/swing.slurm  another run's predictions
#   TAGS="baseline stable_ce" sbatch code/hpc/swing.slurm  several runs in one job
#   VAL_ONLY=1 TAG=baseline sbatch code/hpc/swing.slurm  validation measures of each fold present, results/swing/<TAG>_val.json
#SBATCH --job-name=stableaf-swing
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
read -r -a TAGLIST <<< "${TAGS:-${TAG:-baseline}}"
INDEX="$PROJ/data/ml4af/index.parquet"
[ -f "$INDEX" ] || { echo "ERROR: $INDEX missing; run code/hpc/cohort.slurm first" >&2; exit 1; }
for TAG in "${TAGLIST[@]}"; do
  if [ "${VAL_ONLY:-0}" = 1 ]; then
    ls "$PROJ/data/$TAG"/fold*/predictions.parquet > /dev/null || { echo "ERROR: no predictions of $TAG; run code/hpc/train.slurm" >&2; exit 1; }
  else
    for k in 0 1 2 3 4; do
      [ -f "$PROJ/data/$TAG/fold$k/predictions.parquet" ] || { echo "ERROR: predictions of $TAG fold $k missing; run code/hpc/train.slurm" >&2; exit 1; }
    done
  fi
done

source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"

cp "$INDEX" "$SCRATCH/index.parquet"
if [ "${VAL_ONLY:-0}" = 1 ]; then FLAG=(--val-only); else FLAG=(); fi
mkdir -p "$PROJ/results/swing"
for TAG in "${TAGLIST[@]}"; do
  rm -rf "$SCRATCH/pred" "$SCRATCH/swing.json"
  cp -r "$PROJ/data/$TAG" "$SCRATCH/pred"
  echo "[swing $(date +%T)] $TAG"
  if [ "${VAL_ONLY:-0}" = 1 ]; then OUT="${TAG}_val.json"; else OUT="$TAG.json"; fi
  $PY -u -m stable_af.swing "$SCRATCH/index.parquet" "$SCRATCH/pred" "$SCRATCH/swing.json" "${FLAG[@]}"
  cp "$SCRATCH/swing.json" "$PROJ/results/swing/$OUT"
  echo "[swing $(date +%T)] done: $PROJ/results/swing/$OUT"
done
