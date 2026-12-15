#!/usr/bin/env bash
# 本机（WSL）：等 run_session.sh 启动训练后再运行看门狗，避免 setup 期间因没有状态文件而误判。
#   bash colab/watchdog_after_setup.sh [会话名，默认 max]
session="${1:-max}"
cd "$(dirname "$0")/.." || exit 1
log="$HOME/.cache/pose69/run_session.log"
echo "waiting for training to start ..."
until grep -q "training started" "$log" 2>/dev/null; do
  grep -q "FAILED" "$log" 2>/dev/null && { echo "setup failed, nothing to watch"; exit 1; }
  sleep 10
done
sleep 150   # 让远端先写出第一份状态
: > "$HOME/.cache/pose69/watchdog.log"
exec bash colab/watchdog.sh "$session"
