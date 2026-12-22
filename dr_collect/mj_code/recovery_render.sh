#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/stage_b_env.sh"
run=$(realpath "$1")
gpu=$2
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$uuid" RP_PHYSICS_GPU=0
"$PY" - "$run" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
rows = json.loads((p/'trials.json').read_text())
cases = [next(r['case'] for r in rows if r['group']==g and r['passed']) for g in ('G1','G4','G5')]
(p/'selected.txt').write_text('\n'.join(cases)+'\n')
PY
mapfile -t cases < "$run/selected.txt"
for i in 1 2; do
    nvidia-smi -i "$gpu" > "$run/gpu-before-$i.txt"
    read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    [[ $mem -lt 100 && $util == 0 ]]
    [[ -z $(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader) ]]
    [[ $i == 2 ]] || sleep 1
done
"$PY" -u mj_code/render_isaac_r6_61.py --gpu "$gpu" --case "${cases[@]}" > "$run/render.log" 2>&1 &
pid=$!
echo "$pid" > "$run/render.pid"
(
    while kill -0 "$pid" 2>/dev/null; do
        rows=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | awk -F', ' -v pid="$pid" '$2==pid')
        [[ -z $rows ]] || printf '%s\n' "$rows"
        if awk -F', ' -v u="$uuid" 'NF && $1!=u {found=1} END {exit !found}' <<< "$rows"; then
            kill -TERM "$pid"
            exit 1
        fi
        sleep 2
    done
) > "$run/gpu-worker.csv" &
watcher=$!
trap 'wait "$watcher" || :; nvidia-smi -i "$gpu" > "$run/gpu-after.txt"' EXIT
wait "$pid"
