import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/root/autodl-tmp/cv/abo/phase1/tex_eval_gt"
res = json.load(open(D + "/tex_eval_std.json"))
front, back = {0, 45, 315}, {135, 180, 225}
divs = sorted(r["gt_fb_div"] for r in res)
thr = divs[len(divs) // 2]
groups = {"ALL\n(n=%d)" % len(res): res,
          "Asymmetric\n(n=%d)" % sum(r["gt_fb_div"] >= thr for r in res): [r for r in res if r["gt_fb_div"] >= thr],
          "Symmetric\n(n=%d)" % sum(r["gt_fb_div"] < thr for r in res): [r for r in res if r["gt_fb_div"] < thr]}


def med(rs, k, az):
    return np.median([v[k] for r in rs for v in r["per"] if v["az"] in az])


fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, key, title, better in [(axes[0], "lpips", "LPIPS (lower=better)", "↓"),
                               (axes[1], "clip_i", "CLIP-I (higher=better)", "↑")]:
    x = np.arange(len(groups))
    fv = [med(rs, key, front) for rs in groups.values()]
    bv = [med(rs, key, back) for rs in groups.values()]
    ax.bar(x - 0.2, fv, 0.4, label="front (visible)", color="#4C9BE8")
    ax.bar(x + 0.2, bv, 0.4, label="back (hallucinated)", color="#E8884C")
    ax.set_xticks(x)
    ax.set_xticklabels(list(groups.keys()), fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8)
    for i, (a, b) in enumerate(zip(fv, bv)):
        ax.text(i - 0.2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + 0.2, b, f"{b:.3f}", ha="center", va="bottom", fontsize=7)
plt.suptitle("Hunyuan Paint texture: front vs back (standard metrics, GT-shape, n=40)\n"
             "CMMD(CLIP-MMD, lower=closer to GT): front-set 18.0  vs  back-set 21.7  (+21%)", fontsize=10)
plt.tight_layout()
plt.savefig(D + "/tex_summary_std.png", dpi=120, bbox_inches="tight")
print("saved", D + "/tex_summary_std.png")
