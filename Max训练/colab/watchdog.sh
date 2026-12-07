#!/usr/bin/env bash
# 本机看门狗（在 WSL 里运行）：盯住 Colab 上的 Max 训练。
#   - 一个阶段正常结束、且阶段检查通过：在同一会话里自动开始下一阶段
#     （warmup → distill → finetune → quality → finish，finish 依次做校准、正式评测、导出）。
#   - 遇到任何问题：停止训练，关闭所有 L4 会话，不重开会话或续训。
#   - 全部完成：同样关闭所有 L4 会话。
# 处理完后打印 WATCHDOG ACTION 一行并退出，供上层通知用户。
#
# 判定为"有问题"的情况：
#   1. 训练进程非 0 退出，或阶段检查没有通过；
#   2. 连续 MAX_FAILS 次读不到远端状态（如会话到了时长上限、连接断开）；
#   3. 状态文件超过 STALE_MIN 分钟没有更新（远端内核卡死）；
#   4. 最新训练记录超过 STUCK_MIN 分钟没有变化；
#   5. 自动启动下一阶段后 START_MIN 分钟内没有进入运行状态。
#
#   bash colab/watchdog.sh [会话名，默认 max]
session="${1:-max}"
INTERVAL=${WATCHDOG_INTERVAL:-60}; MAX_FAILS=5; STALE_MIN=10; STUCK_MIN=40; START_MIN=15; CHECK_MIN=15
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
read -r -a colab <<< "${COLAB_BIN:-$HOME/.local/bin/colab}"; tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
logdir="${WATCHDOG_LOGDIR:-$HOME/.cache/pose69}"; log="$logdir/watchdog.log"; mkdir -p "$logdir"
note(){ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$log"; }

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

act(){
  reason="$1"
  note "action: $reason"
  # 先把最后的状态和会话日志取回本机留档，再关机。
  fetch_session_log && cp -f "$tmp/session.log" "$logdir/last_session.log"
  cp -f "$tmp/status.txt" "$logdir/last_status.txt" 2>/dev/null
  result=$(stop_all_l4)
  note "WATCHDOG ACTION: $reason | $result"
  exit 0
}

# 状态里的 task 行 -> 对应阶段；finish 由 calibrate / evaluate test / export 三步组成。
stage_of(){
  case "$1" in
    "train warmup"*) echo warmup;; "train distill"*) echo distill;; "train finetune"*) echo finetune;;
    "train quality"*) echo quality;; calibrate*|"evaluate test"*|export*) echo finish;; *) echo unknown;;
  esac
}
next_of(){ case "$1" in warmup) echo distill;; distill) echo finetune;; finetune) echo quality;; quality) echo finish;; *) echo "";; esac; }

# 等待远端写出本阶段的检查结果。成功返回 0，失败返回 1，超时返回 2。
wait_stage_check(){
  stage="$1"; deadline=$(( $(date +%s) + CHECK_MIN*60 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if fetch_session_log; then
      # 只看本阶段最后一次 "finished with exit code 0" 之后的内容。
      tail_part=$(awk -v s="train $stage" 'index($0,s) && index($0,"finished with exit code 0"){buf=""} {buf=buf $0 "\n"} END{printf "%s",buf}' "$tmp/session.log")
      if echo "$tail_part" | grep -q "Stage check:"; then
        if echo "$tail_part" | grep -q -E "FULL CHECK FAILED|Traceback"; then return 1; else return 0; fi
      fi
    fi
    sleep ${WATCHDOG_POLL:-30}
  done
  return 2
}

start_stage(){
  next="$1"
  if [ "$next" = finish ]; then script=colab/finish.py; else script="colab/train_$next.py"; fi
  note "starting $next in session $session ($script)"
  ( cd "$HERE" && nohup "${colab[@]}" exec -s "$session" --timeout 0 -f "$script" </dev/null >>"$logdir/exec_$next.log" 2>&1 & )
  deadline=$(( $(date +%s) + START_MIN*60 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    sleep ${WATCHDOG_POLL:-30}
    if timeout 120 "${colab[@]}" download -s "$session" /content/max_status.txt "$tmp/status.txt" >/dev/null 2>&1; then
      t=$(sed -n 's/^task: //p' "$tmp/status.txt"); p=$(sed -n 's/^process: //p' "$tmp/status.txt")
      if [ "$(stage_of "$t")" = "$next" ] && [ "$p" = running ]; then note "$next is running ($t)"; return 0; fi
    fi
  done
  return 1
}

fails=0; last_latest=""; last_change=$(date +%s)
note "watchdog started for session $session (auto-continue on success)"
while true; do
  if timeout 120 "${colab[@]}" download -s "$session" /content/max_status.txt "$tmp/status.txt" >/dev/null 2>&1; then
    fails=0
    proc=$(sed -n 's/^process: //p' "$tmp/status.txt")
    task=$(sed -n 's/^task: //p' "$tmp/status.txt")
    latest=$(sed -n 's/^latest: //p' "$tmp/status.txt")
    stamp=$(head -1 "$tmp/status.txt"); stage=$(stage_of "$task")
    if [ -n "$proc" ] && [ "$proc" != running ]; then
      if [ "$proc" != "exited 0" ]; then act "training process $proc ($task); latest: ${latest:0:200}"; fi
      if [ "$stage" = finish ]; then
        # finish 的三步之间会短暂出现 exited 0；只有 export 完成才算全部结束。
        if [[ "$task" == export* ]]; then act "all stages and finish (calibrate, evaluate test, export) completed"; fi
        sleep $INTERVAL; continue
      fi
      [ "$stage" = unknown ] && act "process exited 0 but the task is not recognised: $task"
      wait_stage_check "$stage"; rc=$?
      [ $rc -eq 1 ] && act "$stage finished but its stage check failed (see last_session.log)"
      [ $rc -eq 2 ] && act "$stage finished but no stage check result appeared within $CHECK_MIN min"
      note "$stage finished and its stage check passed"
      next=$(next_of "$stage")
      start_stage "$next" || act "$next did not start running within $START_MIN min"
      last_latest=""; last_change=$(date +%s); sleep $INTERVAL; continue
    fi
    age=$(( $(date +%s) - $(date -d "$stamp" +%s 2>/dev/null || date +%s) ))
    [ "$age" -gt $((STALE_MIN*60)) ] && act "status file not updated for $((age/60)) min (remote kernel may be stuck)"
    now=$(date +%s)
    if [ "$latest" != "$last_latest" ]; then last_latest="$latest"; last_change=$now
    elif [ $((now-last_change)) -gt $((STUCK_MIN*60)) ]; then act "no new training record for $(( (now-last_change)/60 )) min ($task)"; fi
  else
    fails=$((fails+1)); note "cannot read status ($fails/$MAX_FAILS)"
    if [ $fails -ge $MAX_FAILS ]; then
      if sl=$(timeout 120 "${colab[@]}" sessions 2>/dev/null) && ! printf '%s\n' "$sl" | grep -q "^\[$session\]"; then
        act "session $session is gone (time limit or disconnect)"
      fi
      act "status unreadable $fails times in a row"
    fi
  fi
  sleep $INTERVAL
done
