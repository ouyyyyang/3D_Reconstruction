"""
自制数据集 relative-scale 三方法散点对比: GT r3 (x) vs 预测 r3 (y)。
single-view base / base+MV / MV-LoRA(ours)。越贴近对角线 y=x 越准。
读 custom_baseline.json(单视角) + custom_mv_eval.json(base+MV, MV-LoRA)。
"""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = {r["id"]: r for r in json.load(open("/root/autodl-tmp/custom_baseline.json"))}
mv = {r["id"]: r for r in json.load(open("/root/autodl-tmp/custom_mv_eval.json"))}
clora = {}
import os as _os
if _os.path.exists("/root/autodl-tmp/custom_lora_eval.json"):
    clora = {r["id"]: r for r in json.load(open("/root/autodl-tmp/custom_lora_eval.json"))}
ids = [i for i in base if i in mv]
print(f"matched {len(ids)} objects")
gt = np.array([base[i]["gt_r3"] for i in ids])


def arr(d, i, k):
    v = d.get(i, {}).get(k)
    return v if v is not None else np.nan


single = np.array([arr(base, i, "pred_r3") for i in ids])
basemv = np.array([arr(mv, i, "base_mv_r3") for i in ids])
lora = np.array([arr(mv, i, "lora_r3") for i in ids])
clora_a = np.array([arr(clora, i, "clora_r3") for i in ids])

series = [(single, "single-view base", "#888888"),
          (basemv, "base + MultiView", "#4C9BE8"),
          (lora, "ABO-LoRA zero-shot (ours)", "#E84C4C"),
          (clora_a, "custom-LoRA (domain-adapt)", "#7BC47F")]

ncol = 4 if clora else 3
fig, axes = plt.subplots(1, ncol, figsize=(5 * ncol, 5.2))
series = series[:ncol]
for ax, (pred, title, col) in zip(axes, series):
    flat = gt < 0.2
    ax.scatter(gt[~flat], pred[~flat], s=20, c=col, alpha=0.65, label="thick (r3>=0.2)")
    ax.scatter(gt[flat], pred[flat], s=34, marker="D", edgecolor="k", linewidths=0.5, c=col, alpha=0.9, label="flat (r3<0.2)")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    med = np.nanmedian(np.abs(pred - gt))
    fmed = np.nanmedian(np.abs(pred[flat] - gt[flat]))
    ax.set_title(f"{title}\nr3_err_med={med:.3f}  (flat {fmed:.3f})", fontsize=11)
    ax.set_xlabel("GT r3 (thin/long)"); ax.set_ylabel("predicted r3")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
plt.suptitle("Custom dataset · relative-scale r3: predicted vs GT (100 objects, closer to dashed diagonal = better)", fontsize=12)
plt.tight_layout()
plt.savefig("/root/autodl-tmp/custom_scatter.png", dpi=120, bbox_inches="tight")
print("saved /root/autodl-tmp/custom_scatter.png")

print("\n== 汇总 (r3_err_med) ==")
for pred, title, _ in series:
    flat = gt < 0.2
    print(f"  {title:20s}: all={np.nanmedian(np.abs(pred-gt)):.4f}  flat={np.nanmedian(np.abs(pred[flat]-gt[flat])):.4f}  thick={np.nanmedian(np.abs(pred[~flat]-gt[~flat])):.4f}")
