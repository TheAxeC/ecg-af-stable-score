#!/bin/bash
# The MIMIC-IV-ECG external validation cohort (stable_af.mimic): the cohort index from the metadata and the
# diagnosis codes, its aggregate summary, and the lead amplitude check against ml4af on 2000 ECGs of each.
# Writes data/mimic/index.parquet (patient-linked, stays on the cluster), results/mimic/cohort_summary.json and
# results/mimic/scale.json (aggregates). Submit from ~/projects/ecg-af-stable-score:
#   sbatch code/hpc/mimic.slurm
#SBATCH --job-name=stableaf-mimic
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
PARQUET="${ML4AF_PARQUET:-$HOME/data/ml4af/ML4AF-FAIR-Z2025124-ecgs.snappy.parquet}"
ECG_DIR="${MIMIC_ECG_DIR:-$HOME/data/mimic-ecg}"
IV_DIR="${MIMIC_IV_DIR:-$HOME/data/mimic-iv}"
for f in "$ECG_DIR/record_list.csv" "$ECG_DIR/machine_measurements.csv" "$ECG_DIR/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip" \
         "$IV_DIR/hosp/diagnoses_icd.csv.gz" "$IV_DIR/hosp/admissions.csv.gz" "$IV_DIR/hosp/patients.csv.gz" "$PARQUET"; do
  [ -f "$f" ] || { echo "ERROR: $f missing (MIMIC-IV-ECG v1.0 and MIMIC-IV v3.1 from PhysioNet; set MIMIC_ECG_DIR, MIMIC_IV_DIR)" >&2; exit 1; }
done
source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
cd "$PROJ"
$PY -u -m stable_af.mimic cohort "$ECG_DIR" "$IV_DIR" "$SCRATCH/data" "$SCRATCH/qa"
$PY -u -m stable_af.mimic scale "$PARQUET" "$ECG_DIR" "$SCRATCH/data/index.parquet" "$SCRATCH/qa"
mkdir -p "$PROJ/data/mimic" "$PROJ/results/mimic"
cp "$SCRATCH/data/index.parquet" "$PROJ/data/mimic/index.parquet"
cp "$SCRATCH/qa/cohort_summary.json" "$SCRATCH/qa/scale.json" "$PROJ/results/mimic/"
echo "[mimic $(date +%T)] done"
