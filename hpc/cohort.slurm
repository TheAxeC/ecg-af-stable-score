#!/bin/bash
# Build the cohort index and patient folds, and check the signal array, for the ml4af cohort.
# Stages the parquet file to node-local scratch once, then
#   data/ml4af/index.parquet          one row per ECG with patient order and fold (patient-level, stays here)
#   results/cohort/cohort_summary.json aggregate counts, per-fold sizes and prevalence, repeat-pair counts
#   results/cohort/signals.json        the signal array build: rows, sample range, ECGs near the int16 limit, seconds
#   data/ml4af/near_limit_rows.npy     the parquet rows of those ECGs
# under the project dir. The signal array itself is rebuilt on local disk by every GPU job, so it is
# built and checked here and not copied back.
# Submit from ~/projects/ecg-af-stable-score:  sbatch code/hpc/cohort.slurm
#SBATCH --job-name=stableaf-cohort
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --exclude=ctit088,caserta
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
PARQUET="${ML4AF_PARQUET:-$HOME/data/ml4af/ML4AF-FAIR-Z2025124-ecgs.snappy.parquet}"
DATA="$PROJ/data/ml4af"
QA="$PROJ/results/cohort"

if [ ! -f "$PARQUET" ]; then
  echo "ERROR: $PARQUET is missing. The ml4af cohort is obtained under its data-transfer agreement;" >&2
  echo "       place it there or set ML4AF_PARQUET." >&2
  exit 1
fi
source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"

stage_lock "$PARQUET"
echo "[cohort $(date +%T)] staging $(du -h "$PARQUET" | cut -f1) parquet to $SCRATCH"
t0=$(date +%s); cp "$PARQUET" "$SCRATCH/ecgs.parquet"; t1=$(date +%s)
echo "[cohort $(date +%T)] staged in $((t1 - t0)) s ($(( $(stat -c %s "$SCRATCH/ecgs.parquet") / 1000000 / (t1 - t0 + 1) )) MB/s)"

echo "[cohort $(date +%T)] tests"
$PY -m pytest -q "$PROJ/code/tests" -p no:cacheprovider

echo "[cohort $(date +%T)] index and folds"
$PY -u -m stable_af.cohort index "$SCRATCH/ecgs.parquet" "$SCRATCH/data" "$SCRATCH/qa"

echo "[cohort $(date +%T)] signal array"
$PY -u -m stable_af.cohort signals "$SCRATCH/ecgs.parquet" "$SCRATCH/signals.npy" \
  --workers "${SLURM_CPUS_PER_TASK:-8}" --near-limit-rows "$SCRATCH/data/near_limit_rows.npy" | tee "$SCRATCH/qa/signals.json"
ls -la "$SCRATCH/signals.npy"

mkdir -p "$DATA" "$QA"
cp "$SCRATCH/data/index.parquet" "$DATA/index.parquet.new" && mv "$DATA/index.parquet.new" "$DATA/index.parquet"
cp "$SCRATCH/data/near_limit_rows.npy" "$DATA/near_limit_rows.npy"
cp "$SCRATCH/qa/"* "$QA/"
echo "[cohort $(date +%T)] done: $DATA/index.parquet, $QA"
