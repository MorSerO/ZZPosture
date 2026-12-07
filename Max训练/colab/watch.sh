#!/usr/bin/env bash
# 在 WSL 里实时查看 Colab 上 Max 训练的状态（每分钟刷新，Ctrl+C 退出，不影响训练）。
#   bash colab/watch.sh            # 默认会话 max
#   bash colab/watch.sh max 30     # 每 30 秒刷新
session="${1:-max}"; every="${2:-60}"
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
colab="$HOME/.local/bin/colab"; tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
while true; do
  clear
  if "$colab" download -s "$session" /content/max_status.txt "$tmp/status.txt" >/dev/null 2>&1; then
    cat "$tmp/status.txt"
  else
    echo "读不到会话 $session 的状态：会话可能已经结束。用 bash colab/colab.sh sessions 查看。"
  fi
  echo; echo "每 ${every} 秒刷新一次，Ctrl+C 退出（只退出查看，不影响训练）。"
  sleep "$every"
done
