#!/usr/bin/env python3
"""尺度模糊的诚实再分析（副线）。检验前作"DTU held-out 尺度 6.488→0.122 = 解尺度模糊"。

证据链：
 1) DTU 所有 scan 的 cam.txt 深度区间是否恒定（depth_min/interval）。
 2) 每 scan 需要的尺度 = GT中位深度 / VGGT预测中位深度；其跨 scan 方差。
 3) **常数预测器基线**：仅用训练 scan 拟合一个全局 log 尺度常数，在 held-out 上的 |log| 误差。
    若 ≈ 前作 ScaleHead 的 0.122 → 证明 ScaleHead 只是"记住常数"，非图像内容推断。
 4) 若存在前作 ScaleHead 权重：看其各 scan 输出 exp(log_s) 的方差（≈0 即坐实输出常数）。

用法: python scale_constant_analysis.py --out outputs/exp_v2/scale_analysis.json
"""
import argparse, json, sys, glob, re
from pathlib import Path
import numpy as np
import torch
import robustness_common as rc
from dtu_data import DtuSeqs, DTU, read_cam, _cam_path


def dtu_depth_params():
    rows = {}
    for f in sorted(glob.glob(str(DTU / "*_cam.txt")))[:8]:
        txt = Path(f).read_text().split()
        # 末两个数 = depth_min depth_interval
        dm, di = float(txt[-2]), float(txt[-1])
        rows[Path(f).stem] = [dm, di]
    return rows


@torch.no_grad()
def scan_scale(model, scan, n_views=4, seed=0):
    """返回该 scan 的 (log(GT中位/pred中位), ScaleHead exp(log_s) 或 None)。"""
    import random
    ds = DtuSeqs(res=224, scans=[scan])
    imgs, deps, ext, intr, _, _ = ds.sample(n_views, rng=random.Random(seed))
    imgs = imgs.to(rc.DEV)
    pr = model(imgs)                       # base depth + (prior ScaleHead) log_s
    pred = pr["depth"].squeeze(0).squeeze(-1).cpu()   # (N,R,R)
    gt = deps                               # (N,R,R) mm
    m = gt > 0
    pred_med = float(pred[m].median()); gt_med = float(gt[m].median())
    log_scale = float(np.log(max(gt_med, 1e-6) / max(pred_med, 1e-6)))
    sh = float(pr["log_s"].mean().exp()) if "log_s" in pr else None
    return log_scale, sh, gt_med, pred_med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_views", type=int, default=4)
    args = ap.parse_args()

    params = dtu_depth_params()
    vals = np.array(list(params.values()))
    const_range = bool(np.allclose(vals, vals[0]))
    print(f"[scale] DTU 深度区间(depth_min,interval) 样本: {list(params.items())[:3]} ... "
          f"全部相同={const_range}", flush=True)

    model = rc.load_wrapper(adapter_pt=None)          # frozen base
    prior_head = Path("outputs/dtu_scale/scale_head.pt")
    has_head = prior_head.exists()
    if has_head:
        try:
            model.scale.load_state_dict(torch.load(prior_head, map_location="cpu"))
            print("[scale] 已载入前作 ScaleHead 权重", flush=True)
        except Exception as e:
            print("[scale] ScaleHead 载入失败:", e, flush=True); has_head = False

    alls = sorted(p.name for p in (DTU / "Depths").glob("scan*_train"))
    train_scans = [s for s in alls if s not in rc.DTU_EVAL_SCANS]
    eval_scans = rc.DTU_EVAL_SCANS

    per_scan = {}
    for s in alls:
        ls, sh, gtm, pm = scan_scale(model, s, args.n_views)
        per_scan[s] = {"log_scale_needed": ls, "scalehead_exp_log_s": sh,
                       "gt_median_mm": gtm, "pred_median": pm}
        print(f"  {s}: log_scale_needed={ls:.3f} GT_med={gtm:.1f}mm pred_med={pm:.3f} "
              f"ScaleHead_s={sh if sh is None else round(sh,3)}", flush=True)

    ls_all = np.array([per_scan[s]["log_scale_needed"] for s in alls])
    ls_train = np.array([per_scan[s]["log_scale_needed"] for s in train_scans])
    ls_eval = np.array([per_scan[s]["log_scale_needed"] for s in eval_scans])

    # 常数预测器：训练 scan 的平均 log_scale；held-out |log| 误差
    c = float(ls_train.mean())
    const_err_heldout = float(np.mean(np.abs(ls_eval - c)))

    # ScaleHead 输出方差（若有）
    sh_vals = [per_scan[s]["scalehead_exp_log_s"] for s in alls
               if per_scan[s]["scalehead_exp_log_s"] is not None]
    sh_std = float(np.std(sh_vals)) if sh_vals else None
    sh_mean = float(np.mean(sh_vals)) if sh_vals else None

    res = {
        "dtu_depth_params_sample": params,
        "dtu_depth_range_constant_across_scans": const_range,
        "log_scale_needed": {"all_std": float(ls_all.std()), "all_mean": float(ls_all.mean()),
                             "all_range": [float(ls_all.min()), float(ls_all.max())]},
        "constant_predictor": {"fit_log_scale_const": c,
                               "heldout_abs_log_error": const_err_heldout},
        "prior_scalehead": {"present": has_head, "exp_log_s_mean": sh_mean,
                            "exp_log_s_std": sh_std},
        "per_scan": per_scan,
        "interpretation": (
            "若 DTU 深度区间恒定 且 log_scale_needed 跨 scan 方差极小，则一个忽略图像的"
            "常数预测器即可达到与前作 ScaleHead 相当的 held-out 尺度误差 → 前作 6.488→0.122 "
            "实为'记住数据集常数'，而非'从图像内容推断尺度'。真正解尺度模糊需多尺度米制数据(本网无法下载)。"),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n[scale] log_scale_needed 跨 scan std={ls_all.std():.4f} "
          f"(≈0 即尺度恒定)", flush=True)
    print(f"[scale] 常数预测器 held-out |log| 误差={const_err_heldout:.4f} "
          f"(对比前作 ScaleHead 0.122)", flush=True)
    if sh_std is not None:
        print(f"[scale] 前作 ScaleHead exp(log_s) mean={sh_mean:.3f} std={sh_std:.4f} "
              f"(std≈0 → 输出常数)", flush=True)
    print(f"[scale] → {args.out}")


if __name__ == "__main__":
    main()
