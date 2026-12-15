#!/usr/bin/env bash
# 本机客户端（在 WSL 里运行）：一直挂着 Colab 会话，不碰训练。
# 连接断了就重新挂上；训练进程结束或会话不存在时退出。只读，不会启动、停止或重开任何东西。
#
#   bash colab/keep_attached.sh [会话名，默认 max]
session="${1:-max}"
cd "$(dirname "$0")/.." || exit 1
dir="$HOME/.cache/pose69"; mkdir -p "$dir"; log="$dir/client_attach_loop.log"; out="$dir/client_attach.log"
: > "$log"; i=0
note(){ echo "$(date '+%F %T') $*" | tee -a "$log"; }
while true; do
  i=$((i+1)); note "attach #$i"
  bash colab/colab.sh exec -s "$session" --timeout 0 -f colab/attach.py < /dev/null 2>&1 | tee "$out"
  # attach.py 只在训练进程不再运行时自己结束，此时最后一条状态不含 running
  last=$(grep 'process:' "$out" | tail -1)
  if [ -n "$last" ] && ! printf '%s' "$last" | grep -q 'process: running'; then note "training no longer running, client stops"; break; fi
  # 会话列表读取成功且没有本会话，才认为会话已经不在；读取失败时继续重试
  if list=$(timeout 120 bash colab/colab.sh sessions < /dev/null 2>/dev/null) && ! printf '%s\n' "$list" | grep -q "^\[$session\]"; then
    note "session $session is gone, client stops"; break
  fi
  note "connection lost, reattaching"; sleep 15
done
