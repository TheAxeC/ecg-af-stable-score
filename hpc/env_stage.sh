# Source in every SLURM job: extracts the packed env to /local/$USER/ecg-af-stable-score once per node and
# points the system python3 at its site-packages. The venv's own bin/python has a non-relocatable shebang,
# so jobs run /usr/bin/python3 with PYTHONPATH. A flock lets array tasks on one node share one extract.
ENV_NAME=stable_af_env
ENV_TARBALL="${ENV_TARBALL:-$HOME/envs/ecg-af-stable-score_env.tgz}"
STAGE="/local/$USER/ecg-af-stable-score"
if [ ! -f "$ENV_TARBALL" ]; then
  echo "ERROR: $ENV_TARBALL is missing. Build it on the login node: bash -l code/hpc/env_build.sh" >&2
  exit 1
fi
mkdir -p "$STAGE"
exec 9>"$STAGE/$ENV_NAME.lock"
flock 9
if [ ! -f "$STAGE/$ENV_NAME.ready" ] || [ "$ENV_TARBALL" -nt "$STAGE/$ENV_NAME.ready" ]; then
  echo "[env_stage $(date +%T)] extracting $ENV_NAME to $STAGE"
  rm -rf "$STAGE/$ENV_NAME"
  tar xzf "$ENV_TARBALL" -C "$STAGE"
fi
touch "$STAGE/$ENV_NAME.ready"
flock -u 9
# -S keeps the node's system site-packages off sys.path, so every import comes from the env: a node whose system
# python ships matplotlib has a regular mpl_toolkits package there that would win over the env's copy.
export PY="/usr/bin/python3 -S"
# The env's site-packages folder is named after the python that built it (the login node's system python);
# the node's system python must be the same minor version, or the compiled packages will not import.
ENV_PY=$(ls "$STAGE/$ENV_NAME/lib" | grep -m1 '^python3\.')
NODE_PY=$($PY -c 'import sys; print("python%d.%d" % sys.version_info[:2])')
if [ "$ENV_PY" != "$NODE_PY" ]; then
  echo "ERROR: env built for $ENV_PY, but $PY on $(hostname) is $NODE_PY; resubmit with --exclude=$(hostname)" >&2
  exit 1
fi
export PYTHONPATH="$STAGE/$ENV_NAME/lib/$ENV_PY/site-packages${PYTHONPATH:+:$PYTHONPATH}"
