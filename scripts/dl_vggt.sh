#!/bin/sh
# 健壮下载 VGGT-1B model.pt (~5.03GB)：断点续传 + 卡速自动重启 + HF/镜像轮换。
set -u
DST="external/vggt-mps/models/vggt_model.pt"
EXPECT=5026874952
URL_HF="https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
URL_MR="https://hf-mirror.com/facebook/VGGT-1B/resolve/main/model.pt"
mkdir -p "$(dirname "$DST")"
i=0
while :; do
  i=$((i + 1))
  CUR=$(stat -f%z "$DST" 2>/dev/null || echo 0)
  PCT=$(awk "BEGIN{printf \"%.1f\", $CUR*100/$EXPECT}")
  echo "[loop $i] $(date +%H:%M:%S) have ${CUR}/${EXPECT} (${PCT}%)"
  if [ "$CUR" -ge "$EXPECT" ]; then echo "DONE complete"; break; fi
  # 偶数轮用镜像，奇数轮用 HF（两者最终都走 xethub CDN，但调度/线路可能不同）
  if [ $((i % 2)) -eq 0 ]; then URL="$URL_MR"; else URL="$URL_HF"; fi
  echo "[loop $i] curl -> $URL"
  curl -L -C - --connect-timeout 30 \
       --speed-limit 2048 --speed-time 30 \
       --retry 5 --retry-delay 5 --retry-all-errors \
       -o "$DST" "$URL" || echo "[loop $i] curl exit $? (将续传重试)"
  sleep 3
done
SZ=$(stat -f%z "$DST" 2>/dev/null || echo 0)
echo "FINAL ${SZ} bytes"
if [ "$SZ" -ge "$EXPECT" ]; then echo "OK"; exit 0; else echo "INCOMPLETE"; exit 1; fi
