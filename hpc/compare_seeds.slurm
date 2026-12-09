#!/bin/bash
# Comparisons of two arms over their training seeds and the patients (stable_af.compare_seeds), on the out-of-fold
# test predictions of all five folds. Writes results/compare_seeds/<NAME>.json (aggregates only). COMPARISONS is a
# space-separated list of <NAME>:<A,A,...>:<B,B,...>:<FLAGS>, each A and B a run tag (one per training seed) and
# FLAGS "-" or a comma-separated subset of ni (non-inferiority verdicts) and sec (secondary measures); the
# comparisons run in parallel within the job.
# Needs data/ml4af/index.parquet and data/<tag>/fold<k>/predictions.parquet of every tag. Submit from
# ~/projects/ecg-af-stable-score:
#   COMPARISONS="method_vs_baseline:stable_add_b0.3,stable_add_b0.3_s1:baseline,baseline_s1:ni,sec" sbatch code/hpc/compare_seeds.slurm
#SBATCH --job-name=stableaf-compseeds
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --exclude=ctit088
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$PWD}"
read -r -a SPECLIST <<< "${COMPARISONS:?set COMPARISONS}"
INDEX="$PROJ/data/ml4af/index.parquet"
[ -f "$INDEX" ] || { echo "ERROR: $INDEX missing; run code/hpc/cohort.slurm first" >&2; exit 1; }
for spec in "${SPECLIST[@]}"; do
  IFS=':' read -r name a b flags <<< "$spec"
  [ -n "$name" ] && [ -n "$a" ] && [ -n "$b" ] && [ -n "$flags" ] || { echo "ERROR: $spec is not <NAME>:<A,...>:<B,...>:<FLAGS>" >&2; exit 1; }
  for t in ${a//,/ } ${b//,/ }; do
    for k in 0 1 2 3 4; do
      [ -f "$PROJ/data/$t/fold$k/predictions.parquet" ] || { echo "ERROR: predictions of $t fold $k missing" >&2; exit 1; }
    done
  done
done

source "$PROJ/code/hpc/env_stage.sh"
source "$PROJ/code/hpc/scratch.sh"
export PYTHONPATH="$PROJ/code:$PYTHONPATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$PROJ"
cp "$INDEX" "$SCRATCH/index.parquet"
mkdir -p "$SCRATCH/data" "$SCRATCH/out" "$PROJ/results/compare_seeds"
for spec in "${SPECLIST[@]}"; do
  IFS=':' read -r name a b flags <<< "$spec"
  for t in ${a//,/ } ${b//,/ }; do [ -d "$SCRATCH/data/$t" ] || cp -r "$PROJ/data/$t" "$SCRATCH/data/$t"; done
done
PIDS=()
for spec in "${SPECLIST[@]}"; do
  IFS=':' read -r name a b flags <<< "$spec"
  extra=(); [[ ",$flags," == *",ni,"* ]] && extra+=(--noninferiority); [[ ",$flags," == *",sec,"* ]] && extra+=(--secondary)
  A=(); for t in ${a//,/ }; do A+=("$SCRATCH/data/$t"); done
  B=(); for t in ${b//,/ }; do B+=("$SCRATCH/data/$t"); done
  echo "[compare_seeds $(date +%T)] $name: ${#A[@]} runs against ${#B[@]}"
  $PY -u -m stable_af.compare_seeds "$SCRATCH/index.parquet" "$SCRATCH/out/$name.json" --a "${A[@]}" --b "${B[@]}" "${extra[@]}" \
    > "$SCRATCH/out/$name.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
for spec in "${SPECLIST[@]}"; do
  IFS=':' read -r name a b flags <<< "$spec"
  echo "----- $name"; cat "$SCRATCH/out/$name.log"
  [ -f "$SCRATCH/out/$name.json" ] && cp "$SCRATCH/out/$name.json" "$PROJ/results/compare_seeds/$name.json"
done
[ "$FAIL" = 0 ] || { echo "ERROR: a comparison failed; see its log above" >&2; exit 1; }
echo "[compare_seeds $(date +%T)] done: $PROJ/results/compare_seeds"
