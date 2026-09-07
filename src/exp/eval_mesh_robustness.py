#!/usr/bin/env python3
"""网格级跨域纹理鲁棒性（Dog，有 GT mesh）。对 level 0..4：
  recon_one → make_pointcloud → make_mesh_tsdf → eval_geometry → 收集 Chamfer/F。
复用既有 CLI（subprocess 隔离 Open3D 崩溃）。单 level 失败不影响其余。

用法: python eval_mesh_robustness.py --adapter <pt|none> --tag frozen --out outputs/exp_v2/mesh_frozen.json
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
from texture_degrade import LEVELS

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv" / "bin" / "python")
GT = str(ROOT / "data/dog/data_image/dog_ground-truth/dog_ground-truth.ply")
ENV = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"}


def run(cmd, timeout=600):
    p = subprocess.run([PY] + cmd, cwd=str(ROOT), env=ENV,
                       capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout[-2000:], p.stderr[-1500:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_views", type=int, default=4)
    args = ap.parse_args()

    base = ROOT / "outputs/exp_v2/recon"; base.mkdir(parents=True, exist_ok=True)
    res = {"tag": args.tag, "n_views": args.n_views, "levels": [], "metrics": {}}

    for L in range(LEVELS + 1):
        stem = f"{args.tag}_L{L}"
        npz = base / f"{stem}.npz"; ply = base / f"{stem}.ply"
        meshdir = base / f"{stem}_mesh"; evaldir = base / f"{stem}_eval"
        m = {"chamfer": None, "F005": None, "F01": None, "verts": None}
        try:
            rc, so, se = run(["src/exp/recon_one.py", "--adapter", args.adapter,
                              "--level", str(L), "--n_views", str(args.n_views),
                              "--out", str(npz)], timeout=300)
            if rc != 0 or not npz.exists():
                print(f"[mesh L{L}] recon 失败\n{se}", flush=True); res["levels"].append(L); res["metrics"][str(L)] = m; continue
            rc, so, se = run(["src/make_pointcloud.py", "--vggt", str(npz),
                              "--out", str(ply), "--conf_percentile", "50"], timeout=300)
            rc, so, se = run(["src/make_mesh_tsdf.py", "--vggt", str(npz),
                              "--out_dir", str(meshdir), "--conf_percentile", "50",
                              "--depth_trunc_pct", "90"], timeout=300)
            meshfile = meshdir / "mesh.ply"
            if not meshfile.exists():
                print(f"[mesh L{L}] TSDF 空网格\n{se}", flush=True); res["levels"].append(L); res["metrics"][str(L)] = m; continue
            rc, so, se = run(["src/eval_geometry.py", "--pred", str(meshfile),
                              "--gt", GT, "--out_dir", str(evaldir), "--align", "both"], timeout=600)
            mj = evaldir / "metrics.json"
            if mj.exists():
                M = json.loads(mj.read_text())
                m["chamfer"] = M.get("sim_chamfer_L1"); m["F005"] = M.get("sim_F@0.05")
                m["F01"] = M.get("sim_F@0.1"); m["fitness"] = M.get("sim_registration_fitness")
            print(f"[mesh L{L}] tag={args.tag} chamfer={m['chamfer']} F@0.05={m['F005']}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[mesh L{L}] 超时", flush=True)
        except Exception as e:
            print(f"[mesh L{L}] 异常 {e}", flush=True)
        res["levels"].append(L); res["metrics"][str(L)] = m

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"[mesh] → {args.out}", flush=True)


if __name__ == "__main__":
    main()
