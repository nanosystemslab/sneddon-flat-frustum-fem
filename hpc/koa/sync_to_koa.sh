#!/bin/bash
# Push the code to Koa; results and logs already there are left alone.
# Uses the `koa` host alias from ~/.ssh/config: log in first (ssh koa, with DUO).
set -euo pipefail
KOA="${KOA:-koa}"
KOA_DEST="${KOA_DEST:-sneddon-flat-frustum-fem}"
LOCAL="$(cd "$(dirname "$0")/../.." && pwd)"     # repo root
# Files kept out of git on this machine (.git/info/exclude) stay off Koa as well.
LOCAL_ONLY=()
[ -f "$LOCAL/.git/info/exclude" ] && LOCAL_ONLY=(--exclude-from="$LOCAL/.git/info/exclude")

rsync -az --delete ${LOCAL_ONLY[@]+"${LOCAL_ONLY[@]}"} \
  --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' \
  --exclude='results*' --exclude='logs/' --exclude='*.log' \
  --exclude='*.pdf' --exclude='*.png' --exclude='*.xdmf' --exclude='*.h5' \
  "$LOCAL"/ "$KOA:$KOA_DEST"/
echo "synced $LOCAL -> $KOA:$KOA_DEST"
