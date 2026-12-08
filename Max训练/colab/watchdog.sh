#!/usr/bin/env bash
# 本机看门狗（在 WSL 里运行）：盯住 Colab 上的 Max 训练。
#   - 训练正常结束：关闭所有 L4 会话。
#   - 遇到任何问题：停止训练，关闭所有 L4 会话，不重开会话或续训。
# 关机前先等 Drive 上的断点传完。处理完后打印 WATCHDOG ACTION 一行并退出，供上层通知用户。
#
# 判定为"有问题"的情况：
#   1. 训练进程非 0 退出；
#   2. 连续 MAX_FAILS 次读不到完整的远端状态（如会话到了时长上限、连接断开）；
#      读到空的或不完整的状态文件也算一次读取失败；
#   3. 状态文件超过 STALE_MIN 分钟没有更新，且间隔重读 3 次仍是旧的（远端内核卡死）；
#   4. 最新训练记录超过 STUCK_MIN 分钟没有变化。
#
#   bash colab/watchdog.sh [会话名，默认 max]
session="${1:-max}"
INTERVAL=${WATCHDOG_INTERVAL:-60}; MAX_FAILS=5; STALE_MIN=10; STUCK_MIN=40
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
read -r -a colab <<< "${COLAB_BIN:-$HOME/.local/bin/colab}"; tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
logdir="${WATCHDOG_LOGDIR:-$HOME/.cache/pose69}"; log="$logdir/watchdog.log"; mkdir -p "$logdir"
note(){ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$log"; }

# 下载远端状态文件到 $tmp/status.txt。返回 0 = 读到完整状态；1 = 下载失败；
# 2 = 下载成功但内容为空或不完整（远端正好在重写状态文件时读到）。
# 空的时间戳不能交给 date -d：它会被当成当天零点，算出一个虚假的"很久没更新"。
read_status(){
  timeout 120 "${colab[@]}" download -s "$session" /content/max_status.txt "$tmp/status.txt" >/dev/null 2>&1 || return 1
  head -1 "$tmp/status.txt" | grep -q -E '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$' || return 2
  grep -q '^process: .' "$tmp/status.txt" || return 2
  return 0
}
status_age(){ echo $(( $(date +%s) - $(date -u -d "$(head -1 "$tmp/status.txt")" +%s) )); }

# 状态显得过时后，隔一会儿再读几次；只要有一次读到新的状态，就不算卡住。
stale_confirmed(){
  local i
  for i in 1 2 3; do
    sleep ${WATCHDOG_POLL:-20}
    if read_status && [ "$(status_age)" -le $((STALE_MIN*60)) ]; then return 1; fi
  done
  return 0
}

# 列出 L4 会话名。会话列表命令本身失败时返回 1，不能当成"没有会话"。
l4_sessions(){
  local out
  out=$(timeout 120 "${colab[@]}" sessions 2>/dev/null) || return 1
  printf '%s\n' "$out" | grep -E "Hardware: L4" | sed -n 's/^\[\([^]]*\)\].*/\1/p'
}

stop_all_l4(){
  # 关闭会话列表里所有 L4 会话（包括本会话），最多重试 3 轮，最后核对列表。
  local names left
  for round in 1 2 3; do
    names=$(l4_sessions) || { note "cannot list sessions (round $round)" >&2; sleep 20; continue; }
    [ -z "$names" ] && break
    for n in $names; do note "stopping L4 session $n (round $round)" >&2; timeout 180 "${colab[@]}" stop -s "$n" >>"$log" 2>&1; done
    sleep 10
  done
  if ! left=$(l4_sessions); then echo "COULD NOT VERIFY: session list unavailable, check with colab sessions"; return; fi
  left=$(echo $left)
  if [ -n "$left" ]; then echo "STILL RUNNING: $left"; else echo "all L4 sessions closed"; fi
}

fetch_session_log(){ timeout 120 "${colab[@]}" download -s "$session" /content/max_session.log "$tmp/session.log" >/dev/null 2>&1; }

# Colab 的 Drive 挂载在后台上传大文件（3.75 GB 的断点约需 3 分钟）。会话一关，没传完的版本就丢了，
# 所以关机前用 rclone 核对 Drive 服务器上断点的 SHA-256 与收据一致，最多等 DRIVE_WAIT_MIN 分钟。
DRIVE_WAIT_MIN=${WATCHDOG_DRIVE_WAIT_MIN:-15}
read -r -a rclone <<< "${RCLONE_BIN:-$HOME/.local/bin/rclone}"
receipts=("gdrive:pose69_max/state/checkpoints")
drive_consistent(){
  local dir want have
  for dir in "${receipts[@]}"; do
    want=$("${rclone[@]}" cat "$dir/last.json" 2>/dev/null | sed -n 's/.*"sha256": *"\([0-9a-f]\{64\}\)".*/\1/p' | head -1)
    [ -z "$want" ] && continue
    have=$("${rclone[@]}" hashsum sha256 "$dir/" 2>/dev/null | awk '$2=="last.pt"{print $1}')
    [ "$have" = "$want" ] || return 1
  done
  return 0
}
wait_drive_upload(){
  [ "$DRIVE_WAIT_MIN" -gt 0 ] || return 0
  local deadline=$(( $(date +%s) + DRIVE_WAIT_MIN*60 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if drive_consistent; then note "Drive checkpoint matches its receipt"; return 0; fi
    sleep 30
  done
  note "WARNING: Drive checkpoint still differs from its receipt after $DRIVE_WAIT_MIN min; stopping anyway"
}

act(){
  reason="$1"
  note "action: $reason"
  # 先把最后的状态和会话日志取回本机留档，再关机。
  fetch_session_log && cp -f "$tmp/session.log" "$logdir/last_session.log"
  cp -f "$tmp/status.txt" "$logdir/last_status.txt" 2>/dev/null
  wait_drive_upload
  result=$(stop_all_l4)
  note "WATCHDOG ACTION: $reason | $result"
  exit 0
}

fails=0; last_latest=""; last_change=$(date +%s)
note "watchdog started for session $session"
while true; do
  read_status; rs=$?
  if [ $rs -eq 0 ]; then
    fails=0
    proc=$(sed -n 's/^process: //p' "$tmp/status.txt")
    task=$(sed -n 's/^task: //p' "$tmp/status.txt")
    latest=$(sed -n 's/^latest: //p' "$tmp/status.txt")
    stamp=$(head -1 "$tmp/status.txt")
    if [ -n "$proc" ] && [ "$proc" != running ]; then
      if [ "$proc" = "exited 0" ]; then act "training finished ($task); latest: ${latest:0:200}"; fi
      act "training process $proc ($task); latest: ${latest:0:200}"
    fi
    age=$(status_age)
    if [ "$age" -gt $((STALE_MIN*60)) ]; then
      note "status looks $((age/60)) min old (stamp $stamp); re-reading to confirm"
      if stale_confirmed; then act "status file not updated for $(( $(status_age)/60 )) min after 3 re-reads (remote kernel may be stuck)"; fi
      note "fresh status on re-read; not stuck"; sleep $INTERVAL; continue
    fi
    now=$(date +%s)
    if [ "$latest" != "$last_latest" ]; then last_latest="$latest"; last_change=$now
    elif [ $((now-last_change)) -gt $((STUCK_MIN*60)) ]; then act "no new training record for $(( (now-last_change)/60 )) min ($task)"; fi
  else
    fails=$((fails+1))
    if [ $rs -eq 2 ]; then note "status file empty or incomplete ($fails/$MAX_FAILS)"; else note "cannot read status ($fails/$MAX_FAILS)"; fi
    if [ $fails -ge $MAX_FAILS ]; then
      if sl=$(timeout 120 "${colab[@]}" sessions 2>/dev/null) && ! printf '%s\n' "$sl" | grep -q "^\[$session\]"; then
        act "session $session is gone (time limit or disconnect)"
      fi
      act "status unreadable $fails times in a row"
    fi
  fi
  sleep $INTERVAL
done
