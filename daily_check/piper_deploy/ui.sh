#!/bin/bash
# Piper 标定每日检查的网页界面：三路相机画面、拍摄、结果表。启动后在浏览器打开 http://localhost:8765
D=$(cd "$(dirname "$0")" && pwd)
source /home/piper/xhy/recal-paper-map-20261125/scripts/env.sh
cd "$D" && exec $P "$D/shoot_ui.py" --solve /home/piper/xhy/intact_piper/artifacts/calibration/intact_zero_dual_20261204/full-calibration-01/solve1 --cov "$D/cov_1204" --code "$D/r2s_code" --roboras "$W/code" --config "$D/hardware.json" "$@"
