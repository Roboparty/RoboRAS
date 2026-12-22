#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$HERE/../.." && pwd)}"
stage= run_id=${RUN_ID:-}
while (($#)); do
  case "$1" in
    --stage) stage="$2"; shift 2 ;;
    --run-id) run_id="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$run_id" && "$stage" == preflight ]]; then run_id="$(date +%Y%m%d_%H%M%S)"; fi
[[ "$run_id" =~ ^[0-9]{8}_[0-9]{6}$ ]] || { echo 'Use --run-id YYYYMMDD_HHMMSS from preflight' >&2; exit 2; }
run="$BUNDLE_ROOT/daily_recal_runs/$run_id"
echo "Run $run_id: $run"
poses="${POSES:-$HERE/poses_default.json}"
base="$HERE/../assets/sim2real_cal_profile.json"
pkg="${RP_PKG_DIR:-$BUNDLE_ROOT/packages/rp121-calib1204/fast/package}"
prof="$run/solve/sim2real_cal_profile.json"
report="$run/verify/verification_report.json"
check_dir="$run/check"
check_report="$check_dir/daily_check_report.json"
cap="$run/real/real_capture.json"

policy_args=()
if [[ -n "${WRIST_PASS_TOLERANCES:-}" ]]; then policy_args=(--wrist-pass-tolerances "$WRIST_PASS_TOLERANCES"); fi
check_args=()
if [[ -n "${CHECK_THRESHOLDS:-}" ]]; then check_args=(--check-thresholds "$CHECK_THRESHOLDS"); fi

gpu_env() { source "$HERE/../spec_env.sh"; }
check_only() {
  [[ ! -e "$check_report" ]] || { echo "Check report already exists; start a fresh run" >&2; return 2; }
  local rc=0 grc=0
  "$PY" "$HERE/3_verify_holdout.py" --check-only "${check_args[@]}" --base-profile "$base" \
    --pkg "$pkg" --real-dir "$run/real" --out-dir "$check_dir" --gpu "${GPU:-0}" </dev/null || rc=$?
  if ((rc != 0 && rc != 10)) && ! [[ "$rc" == 2 && -s "$check_report" ]]; then return "$rc"; fi
  "${PY:-python3}" "$HERE/4_daily_recal_guard.py" --check-only "${check_args[@]}" --base-profile "$base" \
    --real-capture "$cap" --verify-report "$check_report" --out-dir "$run" || grc=$?
  case "$grc" in
    0) echo "Check PASS: keep R2, skip recalibration" ;;
    10) echo "Check YELLOW: visual recalibration recommended or reset hardware" ;;
    20) echo "Check RED/BLOCKED: escalate to metric recalibration" ;;
    *) echo "Check guard execution failed: $grc" >&2 ;;
  esac
  return "$grc"
}
solve() {
  [[ ! -e "$prof" ]] || { echo "Candidate exists; start a fresh run" >&2; return 2; }
  "$PY" "$HERE/2_solve_alignment.py" --daily-visual-only --nominal-fingers none --base-profile "$base" \
    --solve-scope "${SOLVE_SCOPE:-all_visual}" --pkg "$pkg" --real-dir "$run/real" --out-dir "$run/solve"
}
verify() {
  [[ ! -e "$report" ]] || { echo "Verification already exists; use guard or start a fresh run" >&2; return 2; }
  "$PY" "$HERE/3_verify_holdout.py" --daily-recal "${policy_args[@]}" --base-profile "$base" --profile "$prof" \
    --pkg "$pkg" --real-dir "$run/real" --out-dir "$run/verify" --gpu "${GPU:-0}" </dev/null
}
guard() {
  local rc=0
  "${PY:-python3}" "$HERE/4_daily_recal_guard.py" "${policy_args[@]}" --base-profile "$base" --profile "$prof" \
    --real-capture "$cap" --verify-report "$report" --out-dir "$run" || rc=$?
  case "$rc" in
    0) echo "Keep R2" ;;
    10) echo "Block the old model; reset hardware or collect under the versioned profile" ;;
    20) echo "Blocked: inspect daily_recal_decision.json" ;;
    *) echo "Guard execution failed: $rc" >&2 ;;
  esac
  return "$rc"
}
case "$stage" in
  preflight)
    gpu_env
    mkdir -p "$(dirname "$run")"
    mkdir "$run"
    cp "$poses" "$run/poses.json"
    "$PY" "$HERE/0_preflight_check.py" --poses "$run/poses.json" --pkg "$pkg" \
      --workcell "${WORKCELL:-$HERE/workcell_default.json}" | tee "$run/preflight.log"
    cp "$run/poses.json" "$run/poses.approved.json" ;;
  color-lock|capture)
    cmp "$run/poses.json" "$run/poses.approved.json"
    export PYTHONPATH="/opt/intact_piper/src:/opt/recal-paper-map/code:/opt/intact_piper/artifacts/ras-r2s-real-20261029/daylight/daylight-deps:/opt/intact_piper/artifacts/rp_capture_20261026/deps:/opt/intact_piper/artifacts/direct_clickbell_20261019/recalibration_v1/deps:${PYTHONPATH:-}"
    real_py="${PIPER_PY:-/opt/intact_piper/.venv/bin/python}"
    args=(--poses "$run/poses.approved.json" --strict-color-lock)
    if [[ -n "${COLOR_PROFILE:-}" ]]; then args+=(--color-profile "$COLOR_PROFILE"); fi
    if [[ "$stage" == color-lock ]]; then
      args+=(--color-lock-only --out-dir "$run/color-lock")
    else
      [[ -s "$run/color-lock/color_lock_only.json" && ! -e "$run/real" ]] || { echo 'Need passed color-lock and unused capture directory' >&2; exit 2; }
      args+=(--out-dir "$run/real")
    fi
    "$real_py" "$HERE/1_capture_single_pass.py" "${args[@]}" ;;
  check-only) gpu_env; check_only ;;
  solve) gpu_env; solve ;;
  verify) gpu_env; verify ;;
  guard) guard ;;
  all-gpu)
    gpu_env
    solve
    rc=0; verify || rc=$?
    if ((rc != 0)) && ! [[ "$rc" == 2 && -s "$report" ]]; then exit "$rc"; fi
    guard ;;
  daily-auto)
    gpu_env
    rc=0; check_only || rc=$?
    if ((rc == 10)) && [[ "${AUTO_RECAL:-0}" == 1 ]]; then
      solve
      vrc=0; verify || vrc=$?
      if ((vrc != 0)) && ! [[ "$vrc" == 2 && -s "$report" ]]; then exit "$vrc"; fi
      guard
    else
      exit "$rc"
    fi ;;
  *) echo 'Use --stage preflight|color-lock|capture|check-only|solve|verify|guard|all-gpu|daily-auto' >&2; exit 2 ;;
esac
