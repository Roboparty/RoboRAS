#!/bin/bash
# Piper 标定每日检查（CLI 版）：手动摆姿态逐组拍摄，拍完评分。不发任何运动指令。
# 支持无标定板快检（指尖 ArUco ID=1 对准头部相机）与放标定板全检。用法见 manual_shoot.py 开头。
D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$D/.." && pwd)
if [ -n "${ROBORAS_ENV_SH:-}" ] && [ -f "$ROBORAS_ENV_SH" ]; then
  # shellcheck disable=SC1090
  source "$ROBORAS_ENV_SH"
fi
PY="${PYTHON:-${P:-python3}}"
if [ -f "$D/manual_shoot.py" ]; then
  SHOOT="$D/manual_shoot.py"
else
  SHOOT="$ROOT/manual_shoot.py"
fi
ROBORAS_PATH="${ROBORAS_PKG_CODE:-${W:+$W/code}}"
ROBORAS_PATH="${ROBORAS_PATH:-$(cd "$ROOT/.." && pwd)}"
exec "$PY" "$SHOOT" \
  --solve "${ROBORAS_SOLVE_DIR:-$D/solve_joint}" \
  --cov "${ROBORAS_COV_DIR:-$D/cov}" \
  --code "${ROBORAS_CODE_DIR:-$(cd "$ROOT/.." && pwd)/core}" \
  --roboras "$ROBORAS_PATH" \
  --config "${ROBORAS_CONFIG:-$D/hardware.json}" "$@"
