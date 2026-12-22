#!/bin/bash
# 在这台电脑上打开 Piper 标定每日检查窗口：三路相机画面、拍摄、结果表。关掉窗口即结束。
# 程序在 Piper 工控机上运行（只读关节角和图像，不发运动指令），这里只是把它的界面显示成一个窗口。
HOST=${PIPER_HOST:-piper@ROBOT_IP}; PORT=${PIPER_CHECK_PORT:-8765}; DIR=${PIPER_REMOTE_DIR:-~/roboras/daily_check}
BROWSER=$(command -v microsoft-edge google-chrome google-chrome-stable chromium chromium-browser 2>/dev/null | head -1)
[ -n "$BROWSER" ] || { echo "这台电脑上没有找到 Edge / Chrome，无法开应用窗口。"; exit 1; }
if curl -s -m 1 "localhost:$PORT/state" >/dev/null; then echo "本机 $PORT 端口已经有一个检查界面在运行，先关掉它。"; exit 1; fi
ssh -n -q -o BatchMode=yes -o ExitOnForwardFailure=yes -L "$PORT:localhost:$PORT" "$HOST" "cd $DIR && ./ui.sh --no-window --port $PORT $*" &
SSH=$!
trap 'curl -s -m 3 -X POST -H "X-Daily-Check: 1" "localhost:$PORT/quit" >/dev/null 2>&1; sleep 1; kill $SSH 2>/dev/null' EXIT
for i in $(seq 80); do
  curl -s -m 1 "localhost:$PORT/state" >/dev/null && break
  kill -0 $SSH 2>/dev/null || { echo "连不上工控机，或那边没能启动。"; exit 1; }
  sleep .5
done
"$BROWSER" --app="http://localhost:$PORT" --user-data-dir="$HOME/.cache/piper-daily-check-window" --no-first-run --no-default-browser-check --disable-sync --window-size=1600,1000 >/dev/null 2>&1
