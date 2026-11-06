#!/bin/bash
# Pull the Koa results and job logs into results_koa/, results_imperfect/ and logs/koa/.
# Field files (XDMF/HDF5) can be large and are skipped; FIELDS=1 includes them.
set -euo pipefail
KOA="${KOA:-koa}"
KOA_DEST="${KOA_DEST:-sneddon-flat-frustum-fem}"
LOCAL="$(cd "$(dirname "$0")/../.." && pwd)"
SKIP_FIELDS=(--exclude='*.h5' --exclude='*.xdmf')
[ "${FIELDS:-0}" = 1 ] && SKIP_FIELDS=()

mkdir -p "$LOCAL/results_koa" "$LOCAL/logs/koa"
rsync -az "${SKIP_FIELDS[@]}" "$KOA:$KOA_DEST/results_koa/" "$LOCAL/results_koa/"
# Created on Koa if missing, so a failed pull (e.g. a dropped connection) stops the script instead of passing silently
ssh "$KOA" "mkdir -p $KOA_DEST/results_imperfect"
rsync -az "${SKIP_FIELDS[@]}" "$KOA:$KOA_DEST/results_imperfect/" "$LOCAL/results_imperfect/"
rsync -az "$KOA:$KOA_DEST/logs/" "$LOCAL/logs/koa/"
echo "pulled -> $LOCAL/results_koa/, $LOCAL/results_imperfect/ and $LOCAL/logs/koa/"
