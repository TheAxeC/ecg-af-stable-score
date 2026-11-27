#!/bin/bash
# Comparator arms built from trained runs' predictions without training (stable_af.arms), and the calibration of a
# run's first-ECG probabilities (stable_af.calibrate). Writes data/<TAG>/fold<k>/predictions.parquet (patient-linked,
# stays here) or results/calibration/<TAG>.json (aggregates). Submit from ~/projects/ecg-af-stable-score:
#   ARM=average SRC=baseline TAG=avg_baseline sbatch code/hpc/arms.slurm
#   ARM=ensemble SRC="baseline baseline_s1 baseline_s2 baseline_s3 baseline_s4" TAG=ens5_baseline sbatch code/hpc/arms.slurm
#   ARM=calibrate TAG=stable_add_b0.3 sbatch code/hpc/arms.slurm
#SBATCH --job-name=stableaf-arms
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
ARM="${ARM:?set ARM to average, ensemble or calibrate}"
TAG="${TAG:?set TAG}"
INDEX="$PROJ/data/ml4af/index.parquet"
[ -f "$INDEX" ] || { echo "ERROR: $INDEX missing; run code/hpc/cohort.slurm first" >&2; exit 1; }
case "$ARM" in
  average|ensemble) read -r -a SRCS <<< "${SRC:?set SRC to the run(s) to build from}" ;;
  calibrate) SRCS=("$TAG") ;;
  *) echo "ERROR: ARM must be average, ensemble or calibrate" >&2; exit 1 ;;
esac
for t in "${SRCS[@]}"; do
  for k in 0 1 2 3 4; do
    [ -f "$PROJ/data/$t/fold$k/predictions.parquet" ] || { echo "ERROR: predictions of $t fold $k missing" >&2; exit 1; }
  done
done

source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"
cp "$INDEX" "$SCRATCH/index.parquet"
DIRS=()
for t in "${SRCS[@]}"; do cp -r "$PROJ/data/$t" "$SCRATCH/src_$t"; DIRS+=("$SCRATCH/src_$t"); done
echo "[arms $(date +%T)] $ARM $TAG from ${SRCS[*]}"
case "$ARM" in
  average) $PY -u -m stable_af.arms average "$SCRATCH/index.parquet" "${DIRS[0]}" "$SCRATCH/out" ;;
  ensemble) $PY -u -m stable_af.arms ensemble "$SCRATCH/out" "${DIRS[@]}" ;;
  calibrate) $PY -u -m stable_af.calibrate "$SCRATCH/index.parquet" "${DIRS[0]}" "$SCRATCH/calibration.json" ;;
esac
if [ "$ARM" = calibrate ]; then
  mkdir -p "$PROJ/results/calibration"
  cp "$SCRATCH/calibration.json" "$PROJ/results/calibration/$TAG.json"
  echo "[arms $(date +%T)] done: $PROJ/results/calibration/$TAG.json"
else
  mkdir -p "$PROJ/data/$TAG"
  cp -r "$SCRATCH/out/." "$PROJ/data/$TAG/"
  echo "[arms $(date +%T)] done: $PROJ/data/$TAG"
fi
