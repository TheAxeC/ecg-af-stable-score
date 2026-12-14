#!/bin/bash
# Build the ecg-af-stable-score Python env on the cluster login node's /tmp and pack it to one tarball on home.
# An env built on NFS home imports torch in minutes, so it is built on local disk, packed once, and extracted
# to $SCRATCH_ROOT (default /local) on each compute node by env_stage.sh. torch is the default PyPI CUDA build, which runs on the
# cluster GPU driver without a cuda module. The env carries its own Python (hpc/python.sh) and installs the exact
# packages of hpc/requirements-lock.txt.
#   bash -l code/hpc/env_build.sh
set -euo pipefail
export PYTHONNOUSERSITE=1   # pip ignores ~/.local, so every locked package is installed into the env itself
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/python.sh"
ENV_NAME=stable_af_env
BUILD=/tmp/$USER/${ENV_NAME}_build
export TMPDIR=/tmp
rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
if [ -n "${ENV_PYTHON:-}" ]; then PYBIN="$ENV_PYTHON"; else fetch_python 3.12.3 "$BUILD/$ENV_NAME"; PYBIN="$BUILD/$ENV_NAME/python/bin/python3"; fi
echo "##### ENV BUILD on $(hostname) $(date) #####"; "$PYBIN" --version
"$PYBIN" -m venv "$BUILD/$ENV_NAME"
source "$BUILD/$ENV_NAME/bin/activate"
python -m pip install --no-cache-dir --no-deps -r "$HERE/requirements-lock.txt"
python - <<'PY'
import torch, numpy, pandas, pyarrow, sklearn
print("env OK | torch", torch.__version__, "| cuda", torch.version.cuda, "| numpy", numpy.__version__,
      "| pandas", pandas.__version__, "| pyarrow", pyarrow.__version__, "| sklearn", sklearn.__version__)
PY
deactivate
mkdir -p "$HOME/envs"
tar czf "$HOME/envs/ecg-af-stable-score_env.tgz" -C "$BUILD" "$ENV_NAME"
ls -la "$HOME/envs/ecg-af-stable-score_env.tgz"
rm -rf "$BUILD"
echo "##### ENV BUILD DONE $(date) #####"
