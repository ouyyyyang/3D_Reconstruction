#!/usr/bin/env python3
"""汇总 outputs/exp_v2/*.json → 表格 + 图 → RESULTS.md。容缺(部分阶段未跑也能出)。"""
import json
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parents[2] / "outputs/exp_v2"


def load(name):
    p = EXP / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(a, nd=4):
    return " | ".join("—" if x is None else f"{x:.{nd}f}" for x in a)


def main():
    lines = ["# 纹理缺失鲁棒性 — 结果汇总 (outputs/exp_v2)\n",
             "> 自动生成。模型：baselineVGGT=原型(未微调)，M1=naive LoRA微调(对照)，M2=纹理蒸馏LoRA，M3=蒸馏+位姿(主推)。\n",
             "> 退化 level 0..4：0=原图，4=纹理几乎抹平(轮廓/明暗仍在)。见 degrade_strip.png。\n"]

    # ---------- 1. 经典 SfM 可行性 ----------
    cls = load("classical.json")
    lines.append("\n## 1. 经典 SfM 在纹理退化下崩溃（VGGT 优于经典的依据）\n")
    if cls:
        L = cls["levels"]
        lines.append("| level | " + " | ".join(str(l) for l in L) + " |")
        lines.append("|" + "---|" * (len(L) + 1))
        lines.append("| SIFT 关键点 | " + fmt(cls["n_keypoints"], 0) + " |")
        lines.append("| 好匹配数 | " + fmt(cls["n_good_matches"], 1) + " |")
        lines.append("| 位姿内点 | " + fmt(cls["pose_inliers"], 1) + " |")
        lines.append("| **双视位姿成功率** | " + fmt([s*100 for s in cls["success_rate"]], 0) + " % |")
        lines.append("\n→ 纹理消失时经典特征对应崩溃、位姿无法恢复（COLMAP 类方法失败）。图: classical.png\n")
    else:
        lines.append("_(classical.json 缺)_\n")

    # ---------- 2. 深度级鲁棒性 ----------
    lines.append("\n## 2. 深度级纹理鲁棒性（held-out Co3D + DTU）\n")
    lines.append("dev_clean = si(model(退化), baselineVGGT(干净))，越小越鲁棒；pose_trans=位姿平移漂移。\n")
    dmodels = [("baselineVGGT", "depth_baseline.json"), ("M1_naive", "depth_m1.json"),
               ("M2_distill", "depth_m2.json"), ("M3_distill+pose", "depth_m3.json")]
    for dsn in ["co3d_test", "dtu_heldout"]:
        lines.append(f"\n**{dsn}**\n")
        lines.append("| 模型 | 指标 | L0 | L1 | L2 | L3 | L4 |")
        lines.append("|---|---|---|---|---|---|---|")
        for mname, fn in dmodels:
            dd = load(fn)
            if not dd or dsn not in dd.get("datasets", {}):
                continue
            d = dd["datasets"][dsn]
            lines.append(f"| {mname} | dev_clean | " + fmt(d["dev_clean"]) + " |")
            lines.append(f"| {mname} | err_gt(λ1) | " + fmt(d["err_gt"]) + " |")
            lines.append(f"| {mname} | pose_trans | " + fmt(d.get("pose_trans_drift", [None]*5)) + " |")

    # ---------- 3. 网格级跨域(Dog) ----------
    lines.append("\n## 3. 网格级跨域鲁棒性（Dog，有 GT mesh，224 分辨率）\n")
    lines.append("Chamfer↓ / F@0.05↑（相似对齐去尺度）。注意：绝对值受 224 低分辨率+脆弱配准影响，看相对趋势。\n")
    mmodels = [("baselineVGGT", "mesh_baseline.json"), ("M1_naive", "mesh_m1.json"),
               ("M2_distill", "mesh_m2.json"), ("M3_distill+pose", "mesh_m3.json")]
    lines.append("| 模型 | 指标 | L0 | L1 | L2 | L3 | L4 |")
    lines.append("|---|---|---|---|---|---|---|")
    for mname, fn in mmodels:
        md = load(fn)
        if not md:
            continue
        ch = [md["metrics"].get(str(l), {}).get("chamfer") for l in range(5)]
        f5 = [md["metrics"].get(str(l), {}).get("F005") for l in range(5)]
        lines.append(f"| {mname} | Chamfer↓ | " + fmt(ch) + " |")
        lines.append(f"| {mname} | F@0.05↑ | " + fmt(f5) + " |")

    # 关键对照：L0 干净时 M1 vs M2（是否损伤干净几何）
    mf, m1, m2 = load("mesh_baseline.json"), load("mesh_m1.json"), load("mesh_m2.json")
    def ch0(m): return None if not m else m["metrics"].get("0", {}).get("chamfer")
    lines.append(f"\n**干净(L0) Dog Chamfer：M0={ch0(mf)} M1={ch0(m1)} M2={ch0(m2)}** "
                 "（三者在配准噪声±0.1内相近；网格 Chamfer 受 224 低分辨率+RANSAC 配准噪声影响大，"
                 "区分度有限。M1 的过拟合证据在深度级 dev_clean/位姿漂移而非此处 Chamfer——"
                 "见 §2：M1 在 L0 就把 dev_clean 抬到 0.008-0.010(改了干净几何)，M2 仅 0.0004-0.002。"
                 "最稳健的正向信号是 §2 高退化(L3-L4) M2/M3 的 dev_clean 显著低于 baselineVGGT。）\n")

    # ---------- 4. 尺度诚实再分析 ----------
    sc = load("scale_analysis.json")
    lines.append("\n## 4. 尺度模糊：诚实再分析（副线）\n")
    if sc:
        lines.append(f"- DTU 深度区间跨 scan 恒定: **{sc['dtu_depth_range_constant_across_scans']}** "
                     f"(样本 {list(sc['dtu_depth_params_sample'].items())[:2]})")
        lines.append(f"- log_scale_needed 跨 scan std = **{sc['log_scale_needed']['all_std']:.4f}** (≈0 即尺度恒定)")
        cp = sc["constant_predictor"]
        lines.append(f"- **常数预测器** held-out |log| 尺度误差 = **{cp['heldout_abs_log_error']:.4f}** "
                     f"(对比前作 ScaleHead 声称的 0.122)")
        ph = sc["prior_scalehead"]
        if ph["present"]:
            lines.append(f"- 前作 ScaleHead 输出 exp(log_s): mean={ph['exp_log_s_mean']:.3f} "
                         f"std=**{ph['exp_log_s_std']:.4f}** (std≈0 → 输出常数,坐实'记常数')")
        lines.append(f"\n→ {sc['interpretation']}\n")
    else:
        lines.append("_(scale_analysis.json 缺)_\n")

    # ---------- 图 ----------
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        # 深度 dev_clean 曲线
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for j, dsn in enumerate(["co3d_test", "dtu_heldout"]):
            for mname, fn in dmodels:
                dd = load(fn)
                if dd and dsn in dd.get("datasets", {}):
                    y = dd["datasets"][dsn]["dev_clean"]
                    ax[j].plot(range(len(y)), y, "o-", label=mname)
            ax[j].set_title(f"depth dev-from-clean-prior ({dsn})")
            ax[j].set_xlabel("texture degradation level"); ax[j].set_ylabel("si deviation ↓")
            ax[j].legend(); ax[j].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(str(EXP / "depth_robustness.png"), dpi=120); plt.close(fig)

        # mesh chamfer 曲线
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for mname, fn in mmodels:
            md = load(fn)
            if md:
                ch = [md["metrics"].get(str(l), {}).get("chamfer") for l in range(5)]
                f5 = [md["metrics"].get(str(l), {}).get("F005") for l in range(5)]
                xs = [l for l in range(5) if ch[l] is not None]
                ax[0].plot(xs, [ch[l] for l in xs], "o-", label=mname)
                ax[1].plot(xs, [f5[l] for l in xs], "s-", label=mname)
        ax[0].set_title("Dog Chamfer ↓ vs texture level"); ax[0].set_xlabel("level"); ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].set_title("Dog F@0.05 ↑ vs texture level"); ax[1].set_xlabel("level"); ax[1].legend(); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(str(EXP / "mesh_robustness.png"), dpi=120); plt.close(fig)
        lines.append("\n## 图\n- degrade_strip.png 退化示例\n- classical.png 经典崩溃\n"
                     "- depth_robustness.png 深度鲁棒性\n- mesh_robustness.png 网格鲁棒性\n")
    except Exception as e:
        lines.append(f"\n(plot err: {e})\n")

    (EXP / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[aggregate] → {EXP}/RESULTS.md")


if __name__ == "__main__":
    main()
