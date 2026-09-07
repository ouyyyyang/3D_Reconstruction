#!/usr/bin/env python3
"""下载 ModelScope 数据集 CYM134/3D_cv（Co3D 子集，~1.4GB）到 data/3d_cv。
token 通过环境变量 MS_TOKEN 传入，不写进文件。"""
import os, sys
from pathlib import Path

DS = "CYM134/3D_cv"
LOCAL = str(Path(__file__).resolve().parents[1] / "data" / "3d_cv")
tok = os.environ.get("MS_TOKEN", "")

from modelscope.hub.api import HubApi
HubApi().login(tok)

ok = False
try:
    from modelscope.hub.snapshot_download import dataset_snapshot_download
    p = dataset_snapshot_download(DS, local_dir=LOCAL)
    print("DONE dataset_snapshot_download ->", p, flush=True)
    ok = True
except Exception as e:
    print("dataset_snapshot_download 失败:", repr(e), flush=True)

if not ok:
    try:
        from modelscope import dataset_snapshot_download
        p = dataset_snapshot_download(DS, local_dir=LOCAL)
        print("DONE (modelscope.dataset_snapshot_download) ->", p, flush=True)
        ok = True
    except Exception as e:
        print("备用下载也失败:", repr(e), flush=True)

sys.exit(0 if ok else 1)
