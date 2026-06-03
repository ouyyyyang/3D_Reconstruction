"""
自制数据集实验 最终综合: 四方法在 full-100 / 留出val-20 / 扁 / 厚 的 r3_err_med 对比表。
方法: 单视角base, base+MV, ABO-LoRA(零样本), custom-LoRA(域适应step400)。
输出 custom_final_report.json + 打印表。
"""
import json, numpy as np

base = {r["id"]: r for r in json.load(open("/root/autodl-tmp/custom_baseline.json"))}
mv = {r["id"]: r for r in json.load(open("/root/autodl-tmp/custom_mv_eval.json"))}
clora = {r["id"]: r for r in json.load(open("/root/autodl-tmp/custom_lora_eval.json"))}
split = json.load(open("/root/autodl-tmp/custom_split.json"))
valset = set(split["val"])
ids = [i for i in base if i in mv and i in clora]


def err(i, src, key):
    d = {"single": base, "basemv": mv, "abolora": mv, "clora": clora}[src]
    r = d.get(i, {})
    pred = r.get(key)
    if pred is None:
        return None
    return abs(pred - base[i]["gt_r3"])


METHODS = [("单视角 base", "single", "pred_r3"),
           ("base+MV", "basemv", "base_mv_r3"),
           ("ABO-LoRA 零样本", "abolora", "lora_r3"),
           ("custom-LoRA 域适应", "clora", "clora_r3")]
GROUPS = [("full-100", lambda i: True),
          ("留出val-20", lambda i: i in valset),
          ("val-扁(gt<0.2)", lambda i: i in valset and base[i]["gt_r3"] < 0.2),
          ("val-厚(gt>=0.2)", lambda i: i in valset and base[i]["gt_r3"] >= 0.2),
          ("全-扁(gt<0.2)", lambda i: base[i]["gt_r3"] < 0.2),
          ("全-厚(gt>=0.2)", lambda i: base[i]["gt_r3"] >= 0.2)]

report = {}
print(f"{'分组':<16}" + "".join(f"{m[0]:>18}" for m in METHODS))
for gname, gmask in GROUPS:
    gids = [i for i in ids if gmask(i)]
    row = {}
    cells = []
    for mname, src, key in METHODS:
        vals = [err(i, src, key) for i in gids]
        vals = [v for v in vals if v is not None]
        med = float(np.median(vals)) if vals else float("nan")
        row[mname] = {"r3_err_med": med, "n": len(vals)}
        cells.append(f"{med:.4f}(n{len(vals)})")
    report[gname] = row
    print(f"{gname:<16}" + "".join(f"{c:>18}" for c in cells))

json.dump(report, open("/root/autodl-tmp/custom_final_report.json", "w"), indent=2, ensure_ascii=False)
print("\nsaved custom_final_report.json")

# 胜率: ABO-LoRA vs base+MV (full-100)
win = sum(1 for i in ids if (err(i, "abolora", "lora_r3") or 9) < (err(i, "basemv", "base_mv_r3") or 9))
print(f"\nABO-LoRA 胜 base+MV: {win}/{len(ids)} 物体 (full-100)")
winflat = [i for i in ids if base[i]["gt_r3"] < 0.2]
winf = sum(1 for i in winflat if (err(i, "abolora", "lora_r3") or 9) < (err(i, "basemv", "base_mv_r3") or 9))
print(f"  扁物体: {winf}/{len(winflat)}")
print("DONE")
