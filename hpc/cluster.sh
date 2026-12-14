# Cluster settings of this project's SLURM pipeline, sourced by run_all.sh. Each variable defaults to the value the
# reported runs used; set it in the environment of run_all.sh to run on another SLURM cluster
# (code/README.md, "Running on another cluster"). The values are exported, so every job sees them.
#   GPU_PARTITION   partition of the GPU jobs
#   GPU_GRES        GPU request of the GPU jobs; empty: the --gres line of each job script
#   GPU_CONSTRAINT  node feature of the GPU jobs (the GPU model); empty: any node of the partition
#   GPU_EXCLUDE     nodes the GPU jobs avoid; empty: none
#   CPU_PARTITION   partition of the CPU jobs; empty: the --partition line of each job script
#   SLURM_QOS       quality of service of every job; empty: the cluster default
#   SCRATCH_ROOT    node-local disk the jobs stage the env and work on
#   ENV_PYTHON      the Python that builds the packed env and runs it on the nodes; empty: the Python the packed
#                   env carries in its python/ folder
export GPU_PARTITION="${GPU_PARTITION-main-gpu}"
export GPU_GRES="${GPU_GRES-gpu:1}"
export GPU_CONSTRAINT="${GPU_CONSTRAINT-}"
export GPU_EXCLUDE="${GPU_EXCLUDE-ctit088}"
export CPU_PARTITION="${CPU_PARTITION-main-cpu}"
export SLURM_QOS="${SLURM_QOS-}"
export SCRATCH_ROOT="${SCRATCH_ROOT-/local}"
export ENV_PYTHON="${ENV_PYTHON-}"

# The sbatch options of a GPU job and of a CPU job; run_all.sh passes them to every sbatch call, and they override
# the #SBATCH lines of the job scripts.
GPU_SBATCH=(--partition="$GPU_PARTITION")
[ -n "$GPU_GRES" ] && GPU_SBATCH+=(--gres="$GPU_GRES")
[ -n "$GPU_CONSTRAINT" ] && GPU_SBATCH+=(--constraint="$GPU_CONSTRAINT")
[ -n "$GPU_EXCLUDE" ] && GPU_SBATCH+=(--exclude="$GPU_EXCLUDE")
CPU_SBATCH=()
[ -n "$CPU_PARTITION" ] && CPU_SBATCH+=(--partition="$CPU_PARTITION")
if [ -n "$SLURM_QOS" ]; then GPU_SBATCH+=(--qos="$SLURM_QOS"); CPU_SBATCH+=(--qos="$SLURM_QOS"); fi

# cluster_check gpu cpu python gpu:<script> cpu:<script>: stops run_all.sh before the first job is submitted when a
# setting does not exist on this cluster. gpu and cpu try a one-minute job with the GPU or CPU options; gpu:<script>
# and cpu:<script> try that job script with those options, so the #SBATCH lines a variable left empty also count. Both
# use sbatch --test-only, which checks the partition, the GPU request, the feature, the excluded nodes and the QOS and
# submits nothing. python checks that ENV_PYTHON, when set, runs here.
cluster_check() {
  command -v sbatch >/dev/null || { echo "ERROR: sbatch not found; run run_all.sh on the login node of a SLURM cluster" >&2; exit 1; }
  local kind out s
  local -a opts
  for kind in "$@"; do
    case "$kind" in
      gpu) out=$(sbatch --test-only "${GPU_SBATCH[@]}" --time=00:01:00 --wrap=true 2>&1) \
             || { echo "ERROR: the GPU job settings do not exist here ($out); set GPU_PARTITION, GPU_GRES, GPU_CONSTRAINT, GPU_EXCLUDE or SLURM_QOS" >&2; exit 1; } ;;
      cpu) out=$(sbatch --test-only ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} --time=00:01:00 --wrap=true 2>&1) \
             || { echo "ERROR: the CPU job settings do not exist here ($out); set CPU_PARTITION or SLURM_QOS" >&2; exit 1; } ;;
      gpu:*|cpu:*) s="${kind#*:}"
             if [ "${kind%%:*}" = gpu ]; then opts=("${GPU_SBATCH[@]}"); else opts=(${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"}); fi
             out=$(sbatch --test-only ${opts[@]+"${opts[@]}"} "$s" 2>&1) \
             || { echo "ERROR: $s cannot be submitted here ($out); set GPU_PARTITION, GPU_GRES, GPU_CONSTRAINT, GPU_EXCLUDE, CPU_PARTITION or SLURM_QOS" >&2; exit 1; } ;;
      python) [ -z "$ENV_PYTHON" ] || [ -x "$ENV_PYTHON" ] \
             || { echo "ERROR: ENV_PYTHON=$ENV_PYTHON is not an executable here; set ENV_PYTHON to the Python that builds and runs the packed env" >&2; exit 1; } ;;
    esac
  done
}
