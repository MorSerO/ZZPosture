#!/usr/bin/env bash
# 看门狗离线测试：用假 Colab CLI 模拟各种情况，检查是否按规则关闭全部 L4 会话、读不到状态时是否不误停。
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"; pass=0; fail=0
run_case(){ # $1 名称, $2 初始化函数；期望：报告并关闭全部 L4 会话
  vm=$(mktemp -d); mkdir -p "$vm/content"; cp "$here/tests/fake_colab.sh" "$vm/fake_colab.sh"; export FAKE_VM="$vm" COLAB_BIN="bash $vm/fake_colab.sh"
  export WATCHDOG_LOGDIR="$vm/log" WATCHDOG_INTERVAL=1 WATCHDOG_POLL=1 WATCHDOG_DRIVE_WAIT_MIN=0
  printf '[max] gpu-l4-a | Hardware: L4 | Shape: Standard\n[other] gpu-l4-b | Hardware: L4 | Shape: Standard\n[prep] m-s | Hardware: CPU\n' > "$vm/sessions"
  $2 "$vm"; cp "$vm/sessions" "$vm/sessions.initial"
  timeout 60 bash "$here/colab/watchdog.sh" max > "$vm/out" 2>&1 &
  wd=$!
  wait $wd; ok=0
  grep -q "WATCHDOG ACTION" "$vm/log/watchdog.log" && { grep -q "stop max" "$vm/stopped" || ! grep -q "^\[max\]" "$vm/sessions.initial"; } && grep -q "stop other" "$vm/stopped"     && ! grep -q "stop prep" "$vm/stopped" && grep -q "all L4 sessions closed" "$vm/log/watchdog.log" && ok=1
  if [ $ok = 1 ]; then pass=$((pass+1)); echo "PASS $1"; else fail=$((fail+1)); echo "FAIL $1"; cat "$vm/log/watchdog.log"; fi
  rm -rf "$vm"
}
status(){ printf '%s\ntask: %s\nprocess: %s\ngpu: x\nlast drive sync: x\nlatest: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$2" "$3" "${4:-x}" > "$1/content/max_status.txt"; }
crashed(){ status "$1" "train pose69 (resume)" "exited 1" "ERROR boom"; }
gone(){ status "$1" "train pose69 (new)" running; touch "$1/fail_download"; grep -v '^\[max\]' "$1/sessions" > "$1/s"; mv "$1/s" "$1/sessions"; }
pose69_done(){ status "$1" "train pose69 (new)" "exited 0"; }
stale(){ printf '2026-01-01T00:00:00Z\ntask: train pose69 (new)\nprocess: running\ngpu: x\nlast drive sync: x\nlatest: y\n' > "$1/content/max_status.txt"; }
no_list(){ status "$1" "train pose69 (new)" running; touch "$1/fail_download" "$1/fail_sessions"; }
vm_nolist(){
  vm=$(mktemp -d); mkdir -p "$vm/content"; cp "$here/tests/fake_colab.sh" "$vm/fake_colab.sh"
  export FAKE_VM="$vm" COLAB_BIN="bash $vm/fake_colab.sh" WATCHDOG_LOGDIR="$vm/log" WATCHDOG_INTERVAL=1 WATCHDOG_POLL=1 WATCHDOG_DRIVE_WAIT_MIN=0
  printf '[max] gpu-l4-a | Hardware: L4
' > "$vm/sessions"; no_list "$vm"
  timeout 120 bash "$here/colab/watchdog.sh" max > /dev/null 2>&1
  if grep -q "WATCHDOG ACTION.*COULD NOT VERIFY" "$vm/log/watchdog.log" && ! grep -q "all L4 sessions closed" "$vm/log/watchdog.log"; then
    pass=$((pass+1)); echo "PASS session list unavailable -> reports could not verify"
  else fail=$((fail+1)); echo "FAIL session list unavailable"; cat "$vm/log/watchdog.log"; fi
  rm -rf "$vm"
}
empty_forever(){ status "$1" "train pose69 (new)" running; : > "$1/content/max_status.txt"; }
# 远端状态先是空的（或时间很旧），几秒后恢复正常：看门狗不应停机。
transient(){ # $1 名称, $2 初始化函数, $3 日志里应出现的提示
  vm=$(mktemp -d); mkdir -p "$vm/content"; cp "$here/tests/fake_colab.sh" "$vm/fake_colab.sh"
  export FAKE_VM="$vm" COLAB_BIN="bash $vm/fake_colab.sh" WATCHDOG_LOGDIR="$vm/log" WATCHDOG_INTERVAL=1 WATCHDOG_POLL=1 WATCHDOG_DRIVE_WAIT_MIN=0
  printf '[max] gpu-l4-a | Hardware: L4
' > "$vm/sessions"; $2 "$vm"
  timeout 60 bash "$here/colab/watchdog.sh" max > /dev/null 2>&1 &
  wd=$!; sleep 2; status "$vm" "train pose69 (new)" running "step 2"; sleep 6
  kill $wd 2>/dev/null; wait $wd 2>/dev/null
  if ! grep -q "WATCHDOG ACTION" "$vm/log/watchdog.log" && [ ! -f "$vm/stopped" ] && grep -q "$3" "$vm/log/watchdog.log"; then
    pass=$((pass+1)); echo "PASS $1"
  else fail=$((fail+1)); echo "FAIL $1"; cat "$vm/log/watchdog.log"; fi
  rm -rf "$vm"
}
empty_once(){ : > "$1/content/max_status.txt"; }
vm_nolist
transient "empty status once -> keeps running" empty_once "empty or incomplete"
transient "stale once, then fresh -> keeps running" stale "fresh status on re-read"
run_case "status empty every time -> stop" empty_forever stop
run_case "process crashed -> stop" crashed stop
run_case "session gone -> stop" gone stop
run_case "training done -> stop" pose69_done stop
run_case "status stale -> stop" stale stop
echo "passed $pass failed $fail"; [ $fail = 0 ]
