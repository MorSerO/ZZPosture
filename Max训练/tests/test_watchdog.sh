#!/usr/bin/env bash
# 看门狗离线测试：用假 Colab CLI 模拟四种情况，检查是否接下一阶段 / 是否关机。
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"; pass=0; fail=0
run_case(){ # $1 名称, $2 初始化函数, $3 期望 (next:<stage> | stop)
  vm=$(mktemp -d); mkdir -p "$vm/content"; cp "$here/tests/fake_colab.sh" "$vm/fake_colab.sh"; export FAKE_VM="$vm" COLAB_BIN="bash $vm/fake_colab.sh"
  export WATCHDOG_LOGDIR="$vm/log" WATCHDOG_INTERVAL=1 WATCHDOG_POLL=1
  printf '[max] gpu-l4-a | Hardware: L4 | Shape: Standard\n[other] gpu-l4-b | Hardware: L4 | Shape: Standard\n[prep] m-s | Hardware: CPU\n' > "$vm/sessions"
  $2 "$vm"; cp "$vm/sessions" "$vm/sessions.initial"
  timeout 60 bash "$here/colab/watchdog.sh" max > "$vm/out" 2>&1 &
  wd=$!
  if [[ "$3" == next:* ]]; then
    for i in $(seq 1 40); do grep -q "is running" "$vm/log/watchdog.log" 2>/dev/null && break; sleep 0.5; done
    kill $wd 2>/dev/null; wait $wd 2>/dev/null
    want=${3#next:}; ok=0
    grep -q "train_$want.py\|$want.py" "$vm/execs" 2>/dev/null && [ ! -f "$vm/stopped" ] && ok=1
  else
    wait $wd; ok=0
    grep -q "WATCHDOG ACTION" "$vm/log/watchdog.log" && { grep -q "stop max" "$vm/stopped" || ! grep -q "^\[max\]" "$vm/sessions.initial"; } && grep -q "stop other" "$vm/stopped" \
      && ! grep -q "stop prep" "$vm/stopped" && [ ! -f "$vm/execs" ] && grep -q "all L4 sessions closed" "$vm/log/watchdog.log" && ok=1
  fi
  if [ $ok = 1 ]; then pass=$((pass+1)); echo "PASS $1"; else fail=$((fail+1)); echo "FAIL $1"; cat "$vm/log/watchdog.log"; fi
  rm -rf "$vm"
}
status(){ printf '%s\ntask: %s\nprocess: %s\ngpu: x\nlast drive sync: x\nlatest: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$2" "$3" "${4:-x}" > "$1/content/max_status.txt"; }
ok_warmup(){ status "$1" "train warmup (new)" "exited 0"; printf '00Z train warmup (new) finished with exit code 0 | x\n00Z Stage check: {"x":1}\n' > "$1/content/max_session.log"; }
bad_check(){ status "$1" "train warmup (new)" "exited 0"; printf '00Z train warmup (new) finished with exit code 0 | x\n00Z Stage check: FULL CHECK FAILED: short\n' > "$1/content/max_session.log"; }
crashed(){ status "$1" "train distill (resume)" "exited 1" "ERROR boom"; }
gone(){ status "$1" "train distill (new)" running; touch "$1/fail_download"; grep -v '^\[max\]' "$1/sessions" > "$1/s"; mv "$1/s" "$1/sessions"; }
ok_quality(){ status "$1" "train quality (new)" "exited 0"; printf '00Z train quality (new) finished with exit code 0 | x\n00Z Stage check: {"x":1}\n' > "$1/content/max_session.log"; }
all_done(){ status "$1" "export" "exited 0"; }
stale(){ printf '2026-01-01T00:00:00Z\ntask: train distill (new)\nprocess: running\ngpu: x\nlast drive sync: x\nlatest: y\n' > "$1/content/max_status.txt"; }
no_list(){ status "$1" "train distill (new)" running; touch "$1/fail_download" "$1/fail_sessions"; }
vm_nolist(){
  vm=$(mktemp -d); mkdir -p "$vm/content"; cp "$here/tests/fake_colab.sh" "$vm/fake_colab.sh"
  export FAKE_VM="$vm" COLAB_BIN="bash $vm/fake_colab.sh" WATCHDOG_LOGDIR="$vm/log" WATCHDOG_INTERVAL=1 WATCHDOG_POLL=1
  printf '[max] gpu-l4-a | Hardware: L4
' > "$vm/sessions"; no_list "$vm"
  timeout 120 bash "$here/colab/watchdog.sh" max > /dev/null 2>&1
  if grep -q "WATCHDOG ACTION.*COULD NOT VERIFY" "$vm/log/watchdog.log" && ! grep -q "all L4 sessions closed" "$vm/log/watchdog.log"; then
    pass=$((pass+1)); echo "PASS session list unavailable -> reports could not verify"
  else fail=$((fail+1)); echo "FAIL session list unavailable"; cat "$vm/log/watchdog.log"; fi
  rm -rf "$vm"
}
vm_nolist
run_case "warmup ok -> distill starts" ok_warmup next:distill
run_case "quality ok -> finish starts" ok_quality next:finish
run_case "stage check failed -> stop" bad_check stop
run_case "process crashed -> stop" crashed stop
run_case "session gone -> stop" gone stop
run_case "finish done -> stop" all_done stop
run_case "status stale -> stop" stale stop
echo "passed $pass failed $fail"; [ $fail = 0 ]
