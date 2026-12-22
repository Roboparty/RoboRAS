#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/stage_b_env.sh"
run=$(realpath "$1")
pkg="$ROOT/packages/rp121-calib1127-v2/fast/package"
while IFS= read -r src; do
    trial=$(basename "$(dirname "$src")")
    "$PY" mj_code/recovery_export.py export --attempt "$src" --dest "$run/export/$trial" \
        --split train --release-manifest "$pkg/release-manifest.json"
done < "$run/selected.txt"
