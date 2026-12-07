#!/usr/bin/env bash
# 测试用的假 Colab CLI：远端文件放在 $FAKE_VM，会话列表在 $FAKE_VM/sessions，exec 按 $FAKE_VM/exec_plan 写状态。
vm="$FAKE_VM"; cmd="$1"; shift
case "$cmd" in
  download) while [ $# -gt 0 ]; do case "$1" in -s) shift 2;; *) break;; esac; done
            [ -f "$vm/fail_download" ] && exit 1
            [ -f "$vm$1" ] && cp "$vm$1" "$2";;
  sessions) [ -f "$vm/fail_sessions" ] && exit 1; cat "$vm/sessions" 2>/dev/null;;
  stop)     n="$2"; echo "stop $n" >> "$vm/stopped"; grep -v "^\[$n\]" "$vm/sessions" > "$vm/s.tmp"; mv "$vm/s.tmp" "$vm/sessions";;
  exec)     f=""; while [ $# -gt 0 ]; do case "$1" in -f) f="$2"; shift 2;; *) shift;; esac; done
            echo "exec $f" >> "$vm/execs"
            stage=$(basename "$f" .py); stage=${stage#train_}
            task="train $stage (new)"; [ "$stage" = finish ] && task="calibrate"
            printf '%s\ntask: %s\nprocess: running\ngpu: x\nlast drive sync: never\nlatest: started %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$task" "$stage" > "$vm/content/max_status.txt";;
esac
exit 0
