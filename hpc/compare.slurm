#!/bin/bash
# Paired comparison of a trained run with the reference on the out-of-fold test predictions of all five folds
# (stable_af.compare). Writes results/compare/<TAG>_vs_<REF>.json (aggregates only). PAIRS, a space-separated list
# of <TAG>:<REF>, runs several comparisons one after the other in one job.
# Needs data/ml4af/index.parquet and data/<TAG>/fold<k>/predictions.parquet, data/<REF>/fold<k>/predictions.parquet.
# Submit from ~/projects/ecg-af-stable-score:
#   TAG=stable_add_b0.3 sbatch code/hpc/compare.slurm            against REF=baseline
#   TAG=stable_add_b0.3 REF=stable_ce sbatch code/hpc/compare.slurm
#   PAIRS="stable_add_b0.3:baseline stable_add_b0.3:stable_ce" sbatch code/hpc/compare.slurm
#SBATCH --job-name=stableaf-compare
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -n "${PAIRS:-}" ]; then read -r -a PAIRLIST <<< "$PAIRS"
else PAIRLIST=("${TAG:?set TAG to the run to compare, or PAIRS}:${REF:-baseline}"); fi
INDEX="$PROJ/data/ml4af/index.parquet"
[ -f "$INDEX" ] || { echo "ERROR: $INDEX missing; run code/hpc/cohort.slurm first" >&2; exit 1; }
for pair in "${PAIRLIST[@]}"; do
  for t in "${pair%%:*}" "${pair#*:}"; do
    for k in 0 1 2 3 4; do
      [ -f "$PROJ/data/$t/fold$k/predictions.parquet" ] || { echo "ERROR: predictions of $t fold $k missing; run code/hpc/train.slurm" >&2; exit 1; }
    done
  done
done

source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"

cp "$INDEX" "$SCRATCH/index.parquet"
mkdir -p "$PROJ/results/compare"
for pair in "${PAIRLIST[@]}"; do
  TAG="${pair%%:*}"; REF="${pair#*:}"
  rm -rf "$SCRATCH/a" "$SCRATCH/b" "$SCRATCH/compare.json"
  cp -r "$PROJ/data/$TAG" "$SCRATCH/a"
  cp -r "$PROJ/data/$REF" "$SCRATCH/b"
  echo "[compare $(date +%T)] $TAG vs $REF"
  $PY -u -m stable_af.compare "$SCRATCH/index.parquet" "$SCRATCH/a" "$SCRATCH/b" "$SCRATCH/compare.json" ${COMPARE_ARGS:-}
  cp "$SCRATCH/compare.json" "$PROJ/results/compare/${TAG}_vs_${REF}.json"
  echo "[compare $(date +%T)] done: $PROJ/results/compare/${TAG}_vs_${REF}.json"
done
