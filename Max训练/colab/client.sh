# 供 run_session.sh 和 keep_attached.sh 用（source）。
# client_exec <远端脚本> <输出文件>：运行一次 colab exec 并等它返回。
# 连接断开后，CLI 有时打印 "Connection was lost" 却不退出，会让本机脚本一直干等；这里等一小会儿就结束它。
colab_sh="${COLAB_SH:-colab/colab.sh}"
client_exec(){
  local pid; : > "$2"
  bash "$colab_sh" exec -s "$session" --timeout 0 -f "$1" < /dev/null > "$2" 2>&1 & pid=$!
  client_wait "$pid" "$2"
}
client_wait(){
  while kill -0 "$1" 2>/dev/null; do
    sleep "${CLIENT_POLL:-5}"
    if grep -q "Connection was lost" "$2"; then sleep "${CLIENT_POLL:-5}"; kill "$1" 2>/dev/null; fi
  done
  wait "$1" 2>/dev/null; return 0
}
