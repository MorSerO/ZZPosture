#!/usr/bin/env bash
# 本机（WSL）：在已挂载 Drive 的会话里准备数据、续训，然后一直挂着客户端。
# 只用于会话刚开好、训练还没启动的时候。任何一步失败都不重试：关闭全部 L4 后退出。
#
#   bash colab/run_session.sh [会话名，默认 max]
session="${1:-max}"
cd "$(dirname "$0")/.." || exit 1
dir="$HOME/.cache/pose69"; mkdir -p "$dir"; log="$dir/run_session.log"; : > "$log"
export PYTHONUNBUFFERED=1
note(){ echo "$(date '+%F %T') $*" | tee -a "$log"; }
close_all(){
  for n in $(timeout 120 bash colab/colab.sh sessions < /dev/null 2>/dev/null | grep 'Hardware: L4' | sed -n 's/^\[\([^]]*\)\].*/\1/p'); do timeout 180 bash colab/colab.sh stop -s "$n" < /dev/null >> "$log" 2>&1; done
  note "FAILED: $1 | $(timeout 120 bash colab/colab.sh sessions < /dev/null 2>&1 | tail -1)"; exit 1
}
# 连接断开只影响本机显示，远端的 setup 仍在跑：读远端日志，等它自己写出结果
note "setup started"
bash colab/colab.sh exec -s "$session" --timeout 0 -f colab/setup.py < /dev/null 2>&1 | tee "$dir/setup.log"
if ! grep -q "SETUP COMPLETE" "$dir/setup.log"; then
  grep -q "Connection was lost" "$dir/setup.log" || close_all "setup did not complete"
  note "client lost during setup, waiting for the remote log"; ok=0
  for _ in $(seq 1 50); do
    sleep 30; timeout 90 bash colab/colab.sh download -s "$session" /content/max_session.log "$dir/setup_remote.log" < /dev/null > /dev/null 2>&1
    grep -q "SETUP COMPLETE" "$dir/setup_remote.log" 2>/dev/null && { ok=1; break; }
  done
  [ $ok = 1 ] || close_all "setup did not complete within 25 min after the client was lost"
fi
note "setup complete, training started"
bash colab/colab.sh exec -s "$session" --timeout 0 -f colab/train.py < /dev/null 2>&1 | tee "$dir/client_train.log"
note "training client returned"
grep -q "Connection was lost" "$dir/client_train.log" && exec bash colab/keep_attached.sh "$session"
note "done"
