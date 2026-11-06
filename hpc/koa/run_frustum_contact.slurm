#!/bin/bash
# One FEM configuration per array task: mesh, both rigid punches and the depth
# sweep up to the 5 % small-strain limit, solved with MPI inside the container
# on one node. A manifest line is "<name> <frustum_contact.py arguments>"
# ('#' lines are comments); results go to results_koa/<name>/.
#
#   M=hpc/koa/manifest_mesh.txt; N=$(grep -cv -e '^#' -e '^$' $M)
#   sbatch --array=0-$((N-1)) --export=ALL,MANIFEST=$M hpc/koa/run_frustum_contact.slurm
#
# Size the allocation to the largest mesh in the manifest (hpc/koa/README.md);
# every rank is one MPI process, so --cpus-per-task is the number of ranks.
#SBATCH --job-name=sfff
#SBATCH --partition=shared,kill-shared     # kill-shared is preemptible: --requeue restarts the task
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
SIF="${SIF:-$HOME/dolfinx-fe.sif}"
MANIFEST="${MANIFEST:?set MANIFEST=hpc/koa/manifest_<study>.txt}"
LINE="$(grep -v -e '^#' -e '^$' "$MANIFEST" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")"
NAME="${LINE%% *}"
ARGS="${LINE#* }"
# An array index past the manifest's end, or a line with a name and no arguments, would
# otherwise run the default model into the results root.
if [ -z "$LINE" ] || [ -z "$NAME" ] || [ "$ARGS" = "$LINE" ]; then
    echo "[task $SLURM_ARRAY_TASK_ID] no manifest line with a name and arguments in $MANIFEST" >&2
    exit 1
fi
OUT="results_koa/$NAME"
mkdir -p "$OUT" logs
WORK="/tmp/$USER/sfff_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
rm -rf "$WORK"; mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
NP="${SLURM_CPUS_PER_TASK:-1}"

echo "[task $SLURM_ARRAY_TASK_ID] $NAME on $(hostname), $NP ranks, restart ${SLURM_RESTART_COUNT:-0}: $ARGS"
# --cleanenv keeps SLURM's variables out, so the container's mpirun forks its
# ranks on this node; the JIT cache is per task in node-local scratch.
apptainer exec --cleanenv --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
    --env XDG_CACHE_HOME="$WORK/.cache" "$SIF" \
    mpirun -n "$NP" python frustum_contact.py $ARGS --out-dir "$OUT"
echo "[task $SLURM_ARRAY_TASK_ID] done $(date)"
