#!/bin/bash
# Apply the choice rule to the fold-0 development runs (stable_af.choose) and print every candidate's validation
# measures and the chosen settings to the log. Reads results/ only. Submit from ~/projects/ecg-af-stable-score:
#   sbatch code/hpc/choose.slurm
#SBATCH --job-name=stableaf-choose
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJ"
PYTHONPATH="$PROJ/code" python3 -u -m stable_af.choose "$PROJ/results"
