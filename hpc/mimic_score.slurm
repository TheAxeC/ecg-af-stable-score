#!/bin/bash
# Score every ECG of the MIMIC-IV-ECG cohort with models trained on ml4af (stable_af.mimic score): each run in TAGS
# gives one score per ECG, the mean AF logit of its five fold models, at 4.88 microvolts per ml4af count. The zip is
# copied to node-local scratch and read once for all runs. Writes data/mimic/pred/<tag>/predictions.parquet
# (patient-linked, stays on the cluster) and results/mimic/score_summary.json (aggregates).
# Needs data/mimic/index.parquet (mimic.slurm) and ~/models/ecg-af-stable-score/<tag>/fold<k>/model.pt. Submit from
# ~/projects/ecg-af-stable-score:
#   TAGS="baseline stable_add_b0.3" sbatch code/hpc/mimic_score.slurm
#   SMOKE=1 TAGS="baseline" sbatch code/hpc/mimic_score.slurm     the first 2000 ECGs, into data/mimic/pred_smoke/
#SBATCH --job-name=stableaf-mimicscore
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=ctit088,caserta
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
ECG_DIR="${MIMIC_ECG_DIR:-$HOME/data/mimic-ecg}"
ZIP="$ECG_DIR/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip"
MODELS="$HOME/models/ecg-af-stable-score"
INDEX="$PROJ/data/mimic/index.parquet"
read -r -a TAGLIST <<< "${TAGS:?set TAGS}"
[ -f "$ZIP" ] || { echo "ERROR: $ZIP missing (MIMIC-IV-ECG v1.0 from PhysioNet; set MIMIC_ECG_DIR)" >&2; exit 1; }
[ -f "$INDEX" ] || { echo "ERROR: $INDEX missing; run code/hpc/mimic.slurm first" >&2; exit 1; }
for t in "${TAGLIST[@]}"; do
  for k in 0 1 2 3 4; do
    [ -f "$MODELS/$t/fold$k/model.pt" ] || { echo "ERROR: $MODELS/$t/fold$k/model.pt missing" >&2; exit 1; }
  done
done
source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"
OUT=pred; EXTRA=()
if [ "${SMOKE:-0}" = 1 ]; then OUT=pred_smoke; EXTRA=(--max-ecgs 2000); fi
echo "[mimic_score $(date +%T)] copying the zip to $SCRATCH"
cp "$ZIP" "$SCRATCH/records.zip"
echo "[mimic_score $(date +%T)] scoring ${TAGLIST[*]}"
$PY -u -m stable_af.mimic score "$SCRATCH/records.zip" "$INDEX" "$MODELS" "$SCRATCH/$OUT" "$SCRATCH/qa" \
  --tags "${TAGLIST[@]}" --workers 9 "${EXTRA[@]}"
mkdir -p "$PROJ/data/mimic/$OUT" "$PROJ/results/mimic"
cp -r "$SCRATCH/$OUT/." "$PROJ/data/mimic/$OUT/"
[ "${SMOKE:-0}" = 1 ] || cp "$SCRATCH/qa/score_summary.json" "$PROJ/results/mimic/score_summary.json"
echo "[mimic_score $(date +%T)] done"
