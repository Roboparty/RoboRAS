#!/usr/bin/env bash
set -euo pipefail

# End-to-end fast Piper dual-arm geometric calibration loop (zero pose drop, bit-exact accuracy):
#   1. optimize_plan_tsp.py    : L_inf TSP shortest-tour ordering + 0.01 rad collision audit
#   2. fast_capture_run.py     : Round-1 capture (live RGB+CAN only) + multi-core offline enrich
#   3. fast_capture_run.py     : Round-2 capture + multi-core offline enrich
#   4. ras robot prepare-layered -> task.json
#   5. fast_layered_solve.py   : Parallel layered MAP selection (--preset top4 / full)
#
# Usage:
#   PIPER_OPERATOR_AT_ESTOP=CONFIRMED bash run_fast_pipeline.sh \
#     --workcell ./workcell.json \
#     --plan ./plan.json \
#     --config ./hardware.json \
#     --baseline ./nominal-baseline.json \
#     --error-model ./paper-error-model.json \
#     --out-dir ./calib_run

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CALIB_DIR="$(cd "${KIT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CALIB_DIR}/../.." && pwd)"
if [[ -n "${ROBORAS_ENV_SH:-}" && -f "${ROBORAS_ENV_SH}" ]]; then
  # shellcheck disable=SC1090
  source "${ROBORAS_ENV_SH}"
fi
PY="${PYTHON:-${P:-python3}}"
export PYTHONPATH="${REPO_ROOT}:${KIT_DIR}:${CALIB_DIR}:${PYTHONPATH:-}"

WORKCELL=""
PLAN=""
CONFIG=""
OUT_DIR=""
BASELINE=""
ERROR_MODEL="${ROBORAS_ERROR_MODEL:-}"
WORKERS=8
SOLVE_WORKERS=6
PRESET="top4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workcell) WORKCELL="$2"; shift 2 ;;
    --plan) PLAN="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --baseline) BASELINE="$2"; shift 2 ;;
    --error-model) ERROR_MODEL="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --solve-workers) SOLVE_WORKERS="$2"; shift 2 ;;
    --preset) PRESET="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,19p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$WORKCELL" || -z "$PLAN" || -z "$CONFIG" || -z "$OUT_DIR" || -z "$BASELINE" ]]; then
  echo "Usage: PIPER_OPERATOR_AT_ESTOP=CONFIRMED bash $0 --workcell W --plan P --config C --baseline B [--error-model E] --out-dir OUT" >&2
  exit 2
fi

if [[ "${PIPER_OPERATOR_AT_ESTOP:-}" != "CONFIRMED" ]]; then
  echo "ERROR: Confirm E-STOP operator is present and set PIPER_OPERATOR_AT_ESTOP=CONFIRMED" >&2
  exit 3
fi

mkdir -p "${OUT_DIR}/solve"
PLAN_TSP="${OUT_DIR}/plan_tsp.json"
C1="${OUT_DIR}/capture-r1"
C2="${OUT_DIR}/capture-r2"
SOLVE_DIR="${OUT_DIR}/solve"

echo "[1/5] TSP ordering & fine collision audit..."
"${PY}" "${KIT_DIR}/optimize_plan_tsp.py" \
  --plan "${PLAN}" \
  --workcell "${WORKCELL}" \
  --out "${PLAN_TSP}"

echo "[2/5] Round-1 fast capture + ${WORKERS}-worker offline detection..."
"${PY}" "${KIT_DIR}/fast_capture_run.py" \
  --plan "${PLAN_TSP}" \
  --config "${CONFIG}" \
  --out "${C1}" \
  --workers "${WORKERS}"

echo "[3/5] Round-2 fast capture + ${WORKERS}-worker offline detection..."
"${PY}" "${KIT_DIR}/fast_capture_run.py" \
  --plan "${PLAN_TSP}" \
  --config "${CONFIG}" \
  --out "${C2}" \
  --workers "${WORKERS}"

echo "[4/5] Head PnP & prepare-layered task generation..."
"${PY}" -m ras robot calibrate \
  --mode head_pnp \
  --input "${C1}/head_pnp.json" \
  --output "${SOLVE_DIR}/head.json"

PREP_ARGS=(
  --capture "${C1}/capture.json" "${C2}/capture.json"
  --baseline "${BASELINE}"
  --head-calibration "${SOLVE_DIR}/head.json"
  --output "${SOLVE_DIR}/task.json"
)
if [[ -n "${ERROR_MODEL}" ]]; then
  PREP_ARGS+=(--error-model "${ERROR_MODEL}")
fi
"${PY}" -m ras robot prepare-layered "${PREP_ARGS[@]}"

echo "[5/5] Parallel layered calibration solve (preset=${PRESET}, workers=${SOLVE_WORKERS})..."
"${PY}" "${CALIB_DIR}/fast_layered_solve.py" \
  --input "${SOLVE_DIR}/task.json" \
  --output "${SOLVE_DIR}/calibration.json" \
  --preset "${PRESET}" \
  --workers "${SOLVE_WORKERS}"

echo "=== Fast calibration pipeline complete: ${SOLVE_DIR}/calibration.json ==="
