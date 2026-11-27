#!/bin/bash
# Write the aggregate cohort summary (stable_af.cohort summary) again from the existing index, without rebuilding
# the index or the signal array. Writes results/cohort/cohort_summary.json (aggregates only). The full pipeline
# writes the same file from code/hpc/cohort.slurm.
# Needs data/ml4af/index.parquet. Submit from ~/projects/ecg-af-stable-score:
#   sbatch code/hpc/cohort_summary.slurm
#SBATCH --job-name=stableaf-cohortsum
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
PARQUET="${ML4AF_PARQUET:-$HOME/data/ml4af/ML4AF-FAIR-Z2025124-ecgs.snappy.parquet}"
INDEX="$PROJ/data/ml4af/index.parquet"
[ -f "$INDEX" ] || { echo "ERROR: $INDEX missing; run code/hpc/cohort.slurm first" >&2; exit 1; }
source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"
cp "$INDEX" "$SCRATCH/index.parquet"
$PY -u -m stable_af.cohort summary "$SCRATCH/index.parquet" "$PARQUET" "$SCRATCH/qa"
mkdir -p "$PROJ/results/cohort"
cp "$SCRATCH/qa/cohort_summary.json" "$PROJ/results/cohort/cohort_summary.json"
echo "[cohort summary $(date +%T)] done: $PROJ/results/cohort/cohort_summary.json"
