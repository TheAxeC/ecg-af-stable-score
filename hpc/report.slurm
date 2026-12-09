#!/bin/bash
# Draw the figures (stable_af.figures) and write the comparator, calibration, external validation and by-sex tables
# (stable_af.tables) from the aggregates in results/. Writes results/figures/ (d1_*.png, trade_off.png and, with
# results/mimic/external.json, external.png), the manuscript figures (stable_af.paper_figures, results/figures/paper/)
# and results/tables/. Submit from
# ~/projects/ecg-af-stable-score:
#   sbatch code/hpc/report.slurm
#SBATCH --job-name=stableaf-report
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
source "$PROJ/code/hpc/env_stage.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"
$PY -u -m stable_af.figures "$PROJ/results"
$PY -u -m stable_af.paper_figures "$PROJ/results"
$PY -u -m stable_af.tables "$PROJ/results"
echo "[report $(date +%T)] done: $PROJ/results/figures, $PROJ/results/tables"
