#!/bin/bash
# One elastic_punch_contact.py run per array task; manifest line "<name> <args>", results in results_elastic_punch/<name>/.
#   M=hpc/koa/manifest_elastic_datasheet.txt; N=$(grep -cv -e '^#' -e '^$' $M)
#   sbatch --array=0-$((N-1)) --export=ALL,MANIFEST=$M hpc/koa/run_elastic_punch.slurm
# --cpus-per-task is the number of MPI ranks.
#SBATCH --job-name=sfff-ep
#SBATCH --partition=shared,kill-shared
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
SIF="${SIF:-$HOME/dolfinx-fe.sif}"
MANIFEST="${MANIFEST:?set MANIFEST=hpc/koa/manifest_<study>.txt}"
LINE="$(grep -v -e '^#' -e '^$' "$MANIFEST" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")"
NAME="${LINE%% *}"
ARGS="${LINE#* }"
if [ -z "$LINE" ] || [ -z "$NAME" ] || [ "$ARGS" = "$LINE" ]; then
    echo "[task $SLURM_ARRAY_TASK_ID] no manifest line with a name and arguments in $MANIFEST" >&2
    exit 1
fi
OUT="results_elastic_punch/$NAME"
mkdir -p "$OUT" logs
WORK="/tmp/$USER/sfffep_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
rm -rf "$WORK"; mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
NP="${SLURM_CPUS_PER_TASK:-1}"

echo "[task $SLURM_ARRAY_TASK_ID] $NAME on $(hostname), $NP ranks, restart ${SLURM_RESTART_COUNT:-0}: $ARGS"
apptainer exec --cleanenv --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
    --env XDG_CACHE_HOME="$WORK/.cache" "$SIF" \
    mpirun -n "$NP" python elastic_punch_contact.py $ARGS --out-dir "$OUT"
echo "[task $SLURM_ARRAY_TASK_ID] done $(date)"
