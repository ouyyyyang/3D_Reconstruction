#!/usr/bin/env python3
"""mesh_preview 风格(多角度彩色散点)对比图：默认冻结 vs 训练后 Dog 网格。
用法： viz_scatter.py [mesh1.ply:标签1] [mesh2.ply:标签2] ... --out xxx.png
不带参数则默认对比 Dog 冻结/训练后。"""
import sys, argparse
from pathlib import Path
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "train"))
from zhfont import setup as _zh; _zh()

ANGLES = [(0, 90), (60, 20), (-120, 20)]


def load_vc(p):
    m = o3d.io.read_triangle_mesh(p)
    V = np.asarray(m.vertices)
    C = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
    return V, (np.clip(C, 0, 1) if C is not None and len(C) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="*",
                    help="mesh.ply:标签 ；不填则默认 Dog 冻结/训练后对比")
    ap.add_argument("--out", default=str(ROOT / "outputs/dog/scatter_compare.png"))
    args = ap.parse_args()
    if not args.items:
        args.items = [
            f"{ROOT}/outputs/dog/mesh_dog_frozen/mesh.ply:原版VGGT(baseline)",
            f"{ROOT}/outputs/dog/mesh_dog_trained/mesh.ply:训练后 LoRA",
        ]
    rows = [(it.rsplit(":", 1)) for it in args.items]
    nR = len(rows)
    fig = plt.figure(figsize=(13, 4.2 * nR))
    for r, (path, label) in enumerate(rows):
        V, C = load_vc(path)
        n = min(45000, len(V)); idx = np.random.choice(len(V), n, replace=False) if len(V) > n else np.arange(len(V))
        Vc = V - np.median(V, 0)
        for c, (az, el) in enumerate(ANGLES):
            ax = fig.add_subplot(nR, 3, r * 3 + c + 1, projection="3d")
            ax.scatter(Vc[idx, 0], Vc[idx, 1], Vc[idx, 2], s=0.6,
                       c=C[idx] if C is not None else None)
            ax.view_init(elev=el, azim=az); ax.set_axis_off()
            if c == 0:
                ax.set_title(f"{label}  ({len(V)} 顶点)", fontsize=12, loc="left")
    fig.suptitle("微调前/后 Dog 重建 (多角度彩色散点)", y=0.99)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120); plt.close(fig)
    print(f"[viz] saved {args.out}")


if __name__ == "__main__":
    main()
