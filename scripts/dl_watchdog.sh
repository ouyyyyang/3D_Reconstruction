#!/bin/sh
# 看门狗：监控 vggt_model.pt 下载。完成/长时间无进展/超时 都会退出并通知。
DST="external/vggt-mps/models/vggt_model.pt"
EXPECT=5026874952
last=-1; stall=0; elapsed=0
while :; do
  cur=$(stat -f%z "$DST" 2>/dev/null || echo 0)
  if [ "$cur" -ge "$EXPECT" ]; then echo "WATCHDOG: COMPLETE ${cur}"; exit 0; fi
  if [ "$cur" -le "$last" ]; then stall=$((stall + 60)); else stall=0; fi
  last=$cur
  echo "$(date +%H:%M:%S) cur=$((cur / 1024 / 1024))MB stall=${stall}s elapsed=$((elapsed / 60))min"
  if [ "$stall" -ge 1200 ]; then echo "WATCHDOG: STALLED >20min @ ${cur}"; exit 2; fi
  if [ "$elapsed" -ge 14400 ]; then echo "WATCHDOG: TIMEOUT 4h @ ${cur}"; exit 3; fi
  sleep 60; elapsed=$((elapsed + 60))
done
