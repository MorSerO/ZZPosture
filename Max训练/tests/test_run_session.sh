#!/usr/bin/env bash
# run_session.sh 离线测试：用假 Colab CLI 模拟启动命令送达、丢失、日志读不到等情况。各情况同时跑。
here="$(cd "$(dirname "$0")/.." && pwd)"; root=$(mktemp -d); trap 'rm -rf "$root"' EXIT
cat > "$root/fake.sh" <<'FAKE'
#!/usr/bin/env bash
vm="$FAKE_VM"; cmd="$1"; shift; slog="$vm/session.log"
lost(){ echo "RuntimeError: Connection was lost."; [ "$1" = hang ] && exec sleep 300; exit 1; }
case "$cmd" in
  sessions) if [ -s "$vm/sessions" ]; then cat "$vm/sessions"; else echo "No active sessions found on server."; fi;;
  stop) echo "stop $2" >> "$vm/stopped"; : > "$vm/sessions";;
  download) [ -f "$vm/no_log" ] && exit 1; [ -f "$slog" ] && cp "$slog" "$4"; exit 0;;
  exec) f="${@: -1}"
    case "$f" in
      *setup.py) echo "SETUP COMPLETE in 1 min" >> "$slog"; [ "$CASE" = setup_hang ] && lost hang; echo "SETUP COMPLETE in 1 min";;
      *train.py) n=$(( $(cat "$vm/n" 2>/dev/null || echo 0) + 1 )); echo $n > "$vm/n"
        case "$CASE:$n" in
          resend:1|never:*) lost hang;;
          unreadable:*) touch "$vm/no_log"; lost hang;;
          started_lost:1) echo "Starting train pose69" >> "$slog"; lost hang;;
        esac
        echo "Starting train pose69" >> "$slog"; sleep 3; echo "finished with exit code 0";;
      *attach.py) echo "task: t | process: exited 0 | gpu: x";;
    esac;;
esac
FAKE
run(){ # 情况, 期望的发送次数, 期望日志里出现, 是否应关机(yes/no)
  local vm="$root/$1"; mkdir -p "$vm"; echo '[max] a | Hardware: L4' > "$vm/sessions"
  CASE=$1 FAKE_VM="$vm" COLAB_SH="$root/fake.sh" SESSION_LOGDIR="$vm" CLIENT_POLL=1 START_POLL=1 START_TRIES=3 SETUP_POLL=1 \
    timeout 50 bash "$here/colab/run_session.sh" max > "$vm/out" 2>&1; local rc=$? stopped=no
  [ -f "$vm/stopped" ] && stopped=yes
  if [ $rc != 124 ] && [ "$(cat "$vm/n")" = "$2" ] && grep -q "$3" "$vm/run_session.log" && [ $stopped = "$4" ]; then echo "PASS $1"
  else echo "FAIL $1 rc=$rc n=$(cat "$vm/n") stopped=$stopped"; cat "$vm/run_session.log"; fi
}
{ run normal 1 "training started" no & run resend 2 "training started" no & run never 2 "FAILED: training did not start (code 1)" yes &
  run unreadable 1 "FAILED: training did not start (code 2)" yes & run started_lost 1 "training started" no & run setup_hang 1 "training started" no & wait; } | tee "$root/result"
grep -q "attach #1" "$root/started_lost/client_attach_loop.log" && echo "PASS reattach after a lost client" | tee -a "$root/result" || echo "FAIL reattach" | tee -a "$root/result"
[ "$(grep -c PASS "$root/result")" = 7 ] && ! grep -q FAIL "$root/result"
