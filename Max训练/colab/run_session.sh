#!/usr/bin/env bash
# 本机（WSL）：在已挂载 Drive 的会话里准备数据、续训，然后一直挂着客户端。
# 只用于会话刚开好、训练还没启动的时候。
# 发出启动命令后会读远端日志核对训练真的启动了；确认没送到时，在同一会话里补发一次（只补发一次）。
# 其他任何失败都不重试：关闭全部 L4 后退出。训练一旦启动，就只由看门狗按规则处理，这里不会重启它。
#
#   bash colab/run_session.sh [会话名，默认 max]
session="${1:-max}"
cd "$(dirname "$0")/.." || exit 1
dir="${SESSION_LOGDIR:-$HOME/.cache/pose69}"; mkdir -p "$dir"; log="$dir/run_session.log"; : > "$log"
export PYTHONUNBUFFERED=1
. colab/client.sh
note(){ echo "$(date '+%F %T') $*" | tee -a "$log"; }
close_all(){
  for n in $(timeout 120 bash "$colab_sh" sessions < /dev/null 2>/dev/null | grep 'Hardware: L4' | sed -n 's/^\[\([^]]*\)\].*/\1/p'); do timeout 180 bash "$colab_sh" stop -s "$n" < /dev/null >> "$log" 2>&1; done
  note "FAILED: $1 | $(timeout 120 bash "$colab_sh" sessions < /dev/null 2>&1 | tail -1)"; exit 1
}
remote_log(){ rm -f "$dir/remote.log"; timeout 90 bash "$colab_sh" download -s "$session" /content/max_session.log "$dir/remote.log" < /dev/null > /dev/null 2>&1; [ -s "$dir/remote.log" ]; }

# 连接断开只影响本机显示，远端的 setup 仍在跑：读远端日志，等它自己写出结果
note "setup started"
client_exec colab/setup.py "$dir/setup.log"
if ! grep -q "SETUP COMPLETE" "$dir/setup.log"; then
  grep -q "Connection was lost" "$dir/setup.log" || close_all "setup did not complete"
  note "client lost during setup, waiting for the remote log"; ok=0
  for _ in $(seq 1 50); do
    sleep "${SETUP_POLL:-30}"; remote_log && grep -q "SETUP COMPLETE" "$dir/remote.log" && { ok=1; break; }
  done
  [ $ok = 1 ] || close_all "setup did not complete within 25 min after the client was lost"
fi

# 发出启动命令，等远端日志出现 "Starting train"。
# 返回 0 = 已启动；1 = 日志一直读得到、但确实没有启动；2 = 日志读不到，不知道有没有启动
send_start(){
  local seen=2
  : > "$dir/client_train.log"
  bash "$colab_sh" exec -s "$session" --timeout 0 -f colab/train.py < /dev/null > "$dir/client_train.log" 2>&1 & client=$!
  for _ in $(seq 1 "${START_TRIES:-9}"); do
    sleep "${START_POLL:-10}"
    if remote_log; then grep -q "Starting train" "$dir/remote.log" && return 0; seen=1; else seen=2; fi
  done
  return $seen
}
note "setup complete, sending the start command"
send_start; rc=$?
if [ $rc = 1 ]; then
  kill "$client" 2>/dev/null; wait "$client" 2>/dev/null
  note "start command did not reach the VM, sending it once more"
  send_start; rc=$?
fi
if [ $rc != 0 ]; then kill "$client" 2>/dev/null; close_all "training did not start (code $rc)"; fi
note "training started"
client_wait "$client" "$dir/client_train.log"
note "training client returned"
grep -q "Connection was lost" "$dir/client_train.log" && exec bash colab/keep_attached.sh "$session"
note "done"
