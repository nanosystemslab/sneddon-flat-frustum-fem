#!/bin/bash
# Push the code to Koa (results and logs there are left alone); log in first with `ssh koa`.
set -euo pipefail
KOA="${KOA:-koa}"
KOA_DEST="${KOA_DEST:-sneddon-flat-frustum-fem}"
LOCAL="$(cd "$(dirname "$0")/../.." && pwd)"     # repo root
# .git/info/exclude files stay off Koa too.
LOCAL_ONLY=()
[ -f "$LOCAL/.git/info/exclude" ] && LOCAL_ONLY=(--exclude-from="$LOCAL/.git/info/exclude")

rsync -az --delete ${LOCAL_ONLY[@]+"${LOCAL_ONLY[@]}"} \
  --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' \
  --exclude='results*' --exclude='logs/' --exclude='*.log' \
  --exclude='*.pdf' --exclude='*.png' --exclude='*.xdmf' --exclude='*.h5' \
  "$LOCAL"/ "$KOA:$KOA_DEST"/
echo "synced $LOCAL -> $KOA:$KOA_DEST"
