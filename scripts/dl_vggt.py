#!/usr/bin/env python3
"""下载 VGGT-1B 权重（hf_transfer 加速 + 重试 + 修正落地文件名）。
loader 期望 external/vggt-mps/models/vggt_model.pt。"""
import os, sys, time, shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

MODEL_DIR = Path("external/vggt-mps/models").resolve()
MODEL_DIR.mkdir(parents=True, exist_ok=True)
DST = MODEL_DIR / "vggt_model.pt"

if DST.exists() and DST.stat().st_size > 4_000_000_000:
    print(f"DONE already {DST} {DST.stat().st_size}", flush=True)
    sys.exit(0)

last = None
for attempt in range(1, 7):
    try:
        print(f"[attempt {attempt}] hf_hub_download facebook/VGGT-1B model.pt ...", flush=True)
        p = hf_hub_download(
            repo_id="facebook/VGGT-1B",
            filename="model.pt",
            local_dir=str(MODEL_DIR),
        )
        src = Path(p)
        if src.resolve() != DST:
            shutil.copy2(src, DST)
        sz = DST.stat().st_size
        print(f"DONE {DST} {sz} bytes (~{sz/1e9:.2f} GB)", flush=True)
        sys.exit(0)
    except Exception as e:
        last = e
        print(f"[attempt {attempt}] FAILED: {e}", flush=True)
        time.sleep(15)

print(f"ALL ATTEMPTS FAILED: {last}", flush=True)
sys.exit(1)
