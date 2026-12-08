#!/bin/bash
# Piper 标定每日检查：手动摆姿态逐组拍摄，拍完评分。不发任何运动指令。用法见 manual_shoot.py 开头。
D=$(cd "$(dirname "$0")" && pwd)
source /home/piper/xhy/recal-paper-map-20261125/scripts/env.sh
exec $P "$D/manual_shoot.py" --solve /home/piper/xhy/intact_piper/artifacts/calibration/intact_zero_dual_20261204/full-calibration-01/solve1 --cov "$D/cov_1204" --code "$D/r2s_code" --roboras "$W/code" --config "$D/hardware.json" "$@"
