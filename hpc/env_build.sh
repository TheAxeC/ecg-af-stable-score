#!/bin/bash
# Build the ecg-af-stable-score Python env on the cluster login node's /tmp and pack it to one tarball on home.
# An env built on NFS home imports torch in minutes, so it is built on local disk, packed once, and extracted
# to /local on each compute node by env_stage.sh. torch is the default PyPI CUDA build, which runs on the
# cluster GPU driver without a cuda module. The versions are pinned in requirements.txt.
#   bash -l code/hpc/env_build.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME=stable_af_env
BUILD=/tmp/$USER/${ENV_NAME}_build
PYBIN=/usr/bin/python3
export TMPDIR=/tmp
echo "##### ENV BUILD on $(hostname) $(date) #####"; $PYBIN --version
rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
$PYBIN -m venv venv
source venv/bin/activate
python -m pip install --no-cache-dir -U pip setuptools wheel
python -m pip install --no-cache-dir -r "$HERE/requirements.txt"
python - <<'PY'
import torch, numpy, pandas, pyarrow, sklearn
print("env OK | torch", torch.__version__, "| cuda", torch.version.cuda, "| numpy", numpy.__version__,
      "| pandas", pandas.__version__, "| pyarrow", pyarrow.__version__, "| sklearn", sklearn.__version__)
PY
deactivate
mv venv "$ENV_NAME"; mkdir -p "$HOME/envs"
tar czf "$HOME/envs/ecg-af-stable-score_env.tgz" -C "$BUILD" "$ENV_NAME"
ls -la "$HOME/envs/ecg-af-stable-score_env.tgz"
rm -rf "$BUILD"
echo "##### ENV BUILD DONE $(date) #####"
