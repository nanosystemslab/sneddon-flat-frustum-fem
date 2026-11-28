#!/bin/bash
# Pull Koa results and logs into results_koa/, results_imperfect/ and logs/koa/; FIELDS=1 includes XDMF/HDF5.
set -euo pipefail
KOA="${KOA:-koa}"
KOA_DEST="${KOA_DEST:-sneddon-flat-frustum-fem}"
LOCAL="$(cd "$(dirname "$0")/../.." && pwd)"
SKIP_FIELDS=(--exclude='*.h5' --exclude='*.xdmf')
[ "${FIELDS:-0}" = 1 ] && SKIP_FIELDS=()

mkdir -p "$LOCAL/results_koa" "$LOCAL/logs/koa"
rsync -az "${SKIP_FIELDS[@]}" "$KOA:$KOA_DEST/results_koa/" "$LOCAL/results_koa/"
# Ensure it exists, so an rsync failure means a real error (set -e stops the script)
ssh "$KOA" "mkdir -p $KOA_DEST/results_imperfect"
rsync -az "${SKIP_FIELDS[@]}" "$KOA:$KOA_DEST/results_imperfect/" "$LOCAL/results_imperfect/"
rsync -az "$KOA:$KOA_DEST/logs/" "$LOCAL/logs/koa/"
echo "pulled -> $LOCAL/results_koa/, $LOCAL/results_imperfect/ and $LOCAL/logs/koa/"
