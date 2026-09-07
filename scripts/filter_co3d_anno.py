#!/usr/bin/env python3
"""把 Co3D 标注过滤到磁盘实有的序列，写到 CO3D_ANNO_3cat/（真文件，非软链）。
否则 co3d.py 会加载标注里全部 1800+ 序列、而磁盘只有 7 个 → 训练时崩。"""
import gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CO3D_DIR = ROOT / "data/3d_cv/CO3D_DIR"
ANNO_SRC = ROOT / "data/3d_cv/CO3D_ANNOTATION_DIR"
ANNO_DST = ROOT / "data/3d_cv/CO3D_ANNO_3cat"
ANNO_DST.mkdir(exist_ok=True)
CATS = ["teddybear", "hydrant", "toybus"]

for c in CATS:
    for s in ["train", "test"]:
        src = ANNO_SRC / f"{c}_{s}.jgz"
        anno = json.loads(gzip.open(src).read())
        kept = {}
        for seq, frames in anno.items():
            if not frames:
                continue
            fp = frames[0]["filepath"]                 # e.g. teddybear/<seq>/images/frame.jpg
            seq_dir = CO3D_DIR / Path(fp).parent.parent  # .../<seq>
            if (seq_dir / "images").is_dir():
                kept[seq] = frames
        dst = ANNO_DST / f"{c}_{s}.jgz"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        with gzip.open(dst, "wt") as f:
            json.dump(kept, f)
        print(f"{c}_{s}: {len(anno)} → 保留 {len(kept)} (磁盘实有)")

print("过滤完成 →", ANNO_DST)
