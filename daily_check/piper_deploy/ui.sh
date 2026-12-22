#!/bin/bash
# Piper 标定每日检查的网页界面：三路相机画面、拍摄、结果表。启动后在浏览器打开 http://localhost:8765
D=$(cd "$(dirname "$0")" && pwd)
if [ -n "${ROBORAS_ENV_SCRIPT:-}" ] && [ -f "$ROBORAS_ENV_SCRIPT" ]; then
  source "$ROBORAS_ENV_SCRIPT"
fi
P=${PYTHON:-python3}
SOLVE=${ROBORAS_SOLVE_DIR:-$D/solve}
COV=${ROBORAS_COV_DIR:-$D/cov}
CODE=${ROBORAS_CODE_DIR:-$D/r2s_code}
ROBORAS=${ROBORAS_ROOT:-$(cd "$D/../.." && pwd)}
CONFIG=${ROBORAS_CONFIG:-$D/hardware.json}
cd "$D" && exec "$P" "$D/shoot_ui.py" --solve "$SOLVE" --cov "$COV" --code "$CODE" --roboras "$ROBORAS" --config "$CONFIG" "$@"
