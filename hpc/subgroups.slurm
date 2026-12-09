#!/bin/bash
# First-ECG AUROC and AUPRC and age-conditional reliability overall and by sex, on ml4af and MIMIC-IV-ECG, each
# level and each difference with its interval over patients and training seeds (stable_af.subgroups): the proposed
# objective (A_TAGS) against standard training (B_TAGS), one run per training seed. Writes
# results/subgroups/subgroups.json (aggregates only); report.slurm turns it into results/tables/subgroups.md.
# Needs data/ml4af/index.parquet, data/mimic/index.parquet, data/<tag>/fold<k>/predictions.parquet and
# data/mimic/pred/<tag>/predictions.parquet of every tag. Submit from ~/projects/ecg-af-stable-score:
#   A_TAGS="stable_add_b0.3 stable_add_b0.3_s1" B_TAGS="baseline baseline_s1" sbatch code/hpc/subgroups.slurm
#SBATCH --job-name=stableaf-subgroups
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
read -r -a A <<< "${A_TAGS:?set A_TAGS}"
read -r -a B <<< "${B_TAGS:?set B_TAGS}"
for f in "$PROJ/data/ml4af/index.parquet" "$PROJ/data/mimic/index.parquet"; do
  [ -f "$f" ] || { echo "ERROR: $f missing; run code/hpc/cohort.slurm and code/hpc/mimic.slurm first" >&2; exit 1; }
done
for t in "${A[@]}" "${B[@]}"; do
  [ -f "$PROJ/data/mimic/pred/$t/predictions.parquet" ] || { echo "ERROR: MIMIC scores of $t missing; run code/hpc/mimic_score.slurm" >&2; exit 1; }
  for k in 0 1 2 3 4; do
    [ -f "$PROJ/data/$t/fold$k/predictions.parquet" ] || { echo "ERROR: predictions of $t fold $k missing" >&2; exit 1; }
  done
done
source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$PROJ"
mkdir -p results/subgroups
$PY -u -m stable_af.subgroups data/ml4af/index.parquet data/mimic/index.parquet data "$SCRATCH/subgroups.json" \
  --a "${A[@]}" --b "${B[@]}" --workers 6
cp "$SCRATCH/subgroups.json" results/subgroups/subgroups.json
echo "[subgroups $(date +%T)] done"
