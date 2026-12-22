#!/usr/bin/env bash
set -euo pipefail

# Standardized Sim2Real Visual Alignment Pipeline
# Stage 0 & 2 & 3 run on GPU server (5090-15); Stage 1 runs on piper@<ROBOT_IP>.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MJ_CODE="$(dirname "$HERE")"
PIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_ROOT="$(cd "$PIPE_DIR/../.." && pwd)"
PKG="${RP_PKG_DIR:-$BUNDLE_ROOT/packages/rp121-calib1204/fast/package}"
WORK="${WORK:-$BUNDLE_ROOT/sim2real_align_run}"

usage() { cat <<EOF
Usage: WORK=/path/to/output PY=/path/to/python bash run_pipeline.sh --real-dir CAPTURE_DIR
=== Sim2Real Single-Pass Alignment Pipeline ===
0. [GPU Server] Offline obstacle + FOV preflight:
   \$PY "$HERE/0_preflight_check.py" --poses "$HERE/poses_default.json" --workcell "<workcell.json>" --pkg "$PKG"

1. [Real Piper <ROBOT_IP>] Capture: first inspect passive_head.png:
   PYTHONPATH=/opt/intact_piper/src:\$PYTHONPATH /opt/intact_piper/.venv/bin/python \\
     1_capture_single_pass.py --hardware-config hardware_example.json --out-dir /tmp/align_cap --passive-snap

   After confirming the passive image and pose, start the single-pass capture:
   PYTHONPATH=/opt/intact_piper/src:\$PYTHONPATH /opt/intact_piper/.venv/bin/python \\
     1_capture_single_pass.py --hardware-config hardware_example.json --poses poses_default.json --out-dir /tmp/align_cap --capture-mode brief_pause

2. [GPU Server] Solve strictly on Cal split:
   source "$MJ_CODE/spec_env.sh"
   \$PY "$HERE/2_solve_alignment.py" --real-dir "$WORK/real" --out-dir "$WORK/solve" --pkg "$PKG" --nominal-fingers left

3. [GPU Server] Isaac Sim 6.1 holdout verification:
   OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y \$PY "$HERE/3_verify_holdout.py" \\
     --real-dir "$WORK/real" --profile "$WORK/solve/sim2real_cal_profile.json" \\
     --out-dir "$WORK/verify" --pkg "$PKG" --gpu 0 < /dev/null
EOF
}
case "${1:---help}" in
  --help|-h) usage; exit 0 ;;
  --real-dir) [[ $# == 2 ]] || { usage >&2; exit 2; } ;;
  *) usage >&2; exit 2 ;;
esac
"${PY:-python3}" "$HERE/2_solve_alignment.py" --real-dir "$2" --out-dir "$WORK/solve" --pkg "$PKG" --nominal-fingers left
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "${PY:-python3}" "$HERE/3_verify_holdout.py" --real-dir "$2" \
  --profile "$WORK/solve/sim2real_cal_profile.json" --out-dir "$WORK/verify" --pkg "$PKG" --gpu "${GPU:-0}"
