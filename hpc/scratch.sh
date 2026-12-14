# Source in every SLURM job after env_stage.sh: creates the job's private node-local dir /local/<jobid>
# and removes it on exit. The cluster's SLURM epilog does not clean /local, so the trap is required.
SR="${SCRATCH_ROOT:-/local}"
SCRATCH="$SR/${SLURM_JOB_ID:-$$}"
cleanup_node() {
  cd "${SLURM_SUBMIT_DIR:-/}" 2>/dev/null || cd /
  if [ -d "$SCRATCH" ]; then
    echo "[scratch $(date +%T)] removing $SCRATCH ($(du -sh "$SCRATCH" 2>/dev/null | cut -f1))"
    rm -rf "$SCRATCH"
  fi
}
trap cleanup_node EXIT SIGINT SIGTERM
mkdir -p "$SCRATCH"
export TMPDIR="$SCRATCH"
echo "[scratch $(date +%T)] $SCRATCH on $(hostname), $(df -h "$SR" | tail -1 | awk '{print $4}') free on $SR"

# stage_lock <parquet>: before a job copies the cohort parquet to /local and builds the signal array from it, take
# the node-wide lock of this project's jobs and wait until /local has room for both (the parquet, the int16 array
# of shape (rows, 8, 5000), and 1 GiB). Jobs on one node then stage one at a time, so concurrent jobs cannot fill
# /local between their checks. stage_unlock releases the lock once the parquet is removed; exit also releases it.
stage_lock() {
  local need waited=0
  need=$(( $(stat -c %s "$1") + $($PY -c "import pyarrow.parquet as pq, sys; print(pq.ParquetFile(sys.argv[1]).metadata.num_rows * 8 * 5000 * 2)" "$1") + 2**30 ))
  exec 9>>"$SR/.ecg-af-stable-score-stage.lock"
  flock 9
  while [ "$(df -B1 --output=avail "$SR" | tail -1)" -lt "$need" ]; do
    if [ "$waited" -ge 21600 ]; then
      echo "ERROR: $SR on $(hostname) has had less than $(( need / 2**30 ))G free for 6 h" >&2; exit 1
    fi
    [ "$waited" = 0 ] && echo "[scratch $(date +%T)] waiting for $(( need / 2**30 ))G free on $SR"
    sleep 60; waited=$(( waited + 60 ))
  done
  echo "[scratch $(date +%T)] staging lock taken, $(df -h "$SR" | tail -1 | awk '{print $4}') free, $(( need / 2**30 ))G needed"
}
stage_unlock() { flock -u 9; exec 9>&-; }
