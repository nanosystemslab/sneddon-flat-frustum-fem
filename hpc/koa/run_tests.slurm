#!/bin/bash
# Unit tests in the container, including the 2-rank MPI test that cannot run on the Mac.
#   sbatch hpc/koa/run_tests.slurm          (from ~/sneddon-flat-frustum-fem)
#SBATCH --job-name=sfff-tests
#SBATCH --partition=sandbox,shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
SIF="${SIF:-$HOME/dolfinx-fe.sif}"
WORK="/tmp/$USER/sfff_tests_$SLURM_JOB_ID"
rm -rf "$WORK"; mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
# JIT cache in node-local scratch: concurrent jobs corrupt a shared one
run() { apptainer exec --cleanenv --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
            --env XDG_CACHE_HOME="$WORK/.cache" "$SIF" "$@"; }

echo "[tests] host=$(hostname) sif=$SIF"
# sys.path, not PYTHONPATH: PYTHONPATH would replace the image's own (dolfinx).
run python -m pip install --quiet --disable-pip-version-check --target "$WORK/pylib" pytest
PY="import sys; sys.path.insert(0, '$WORK/pylib');"
run python -c "$PY import dolfinx, gmsh, petsc4py, scipy, pytest; print('dolfinx', dolfinx.__version__, '| gmsh', gmsh.__version__, '| petsc', '.'.join(map(str, petsc4py.PETSc.Sys.getVersion())), '| pytest', pytest.__version__)"
run python -c "$PY import pytest; sys.exit(pytest.main(sys.argv[1:]))" tests -v -rs -p no:cacheprovider --continue-on-collection-errors
