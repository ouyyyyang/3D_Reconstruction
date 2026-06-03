"""
自制数据集 相对尺度 BASELINE: 基座 Hunyuan 单视角(无LoRA) → 生成网格 → r3(OBB薄轴比)误差 vs GT glb。
- cond = 单张视角图(默认 front_right.png, 45°); GT r3 从源 glb 的 OBB 算。
- r3 = 最薄边/最长边 (尺度/朝向无关)。incremental save + resume + 每物体容错。GPU。
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
import sys, json, glob, numpy as np, torch, trimesh
from PIL import Image
sys.path.insert(0, "./hy3dshape")
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

DATA = "/root/autodl-tmp/custom_unzip"
OUT = "/root/autodl-tmp/custom_baseline.json"
COND = "front_right.png"
BASE = "/root/autodl-tmp/cv/Hunyuan3D-2.1"


def load_concat(p):
    sc = trimesh.load(p, process=False)
    if isinstance(sc, trimesh.Scene):
        return trimesh.util.concatenate([g for g in sc.geometry.values()])
    return sc


def obb_r3(m):
    try:
        e = sorted(m.bounding_box_oriented.primitive.extents, reverse=True)
        return float(e[2] / e[0])
    except Exception:
        e = sorted((m.bounds[1] - m.bounds[0]), reverse=True)  # 退化用 AABB
        return float(e[2] / max(e[0], 1e-6))


model_glbs = sorted(glob.glob(DATA + "/**/model/*.glb", recursive=True))
if not model_glbs:  # 容错: 结构不同则找任意 glb
    model_glbs = sorted(glob.glob(DATA + "/**/*.glb", recursive=True))
print(f"found {len(model_glbs)} models", flush=True)

rows, done = [], set()
if os.path.exists(OUT):
    try:
        rows = json.load(open(OUT)); done = {r["id"] for r in rows}
        print(f"[resume] {len(done)} done", flush=True)
    except Exception:
        rows, done = [], set()

print("loading base Hunyuan pipeline...", flush=True)
pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(BASE)

for i, glbp in enumerate(model_glbs):
    mid = os.path.splitext(os.path.basename(glbp))[0]
    if mid in done:
        continue
    mdir = os.path.dirname(os.path.dirname(glbp))
    img = os.path.join(mdir, "image", COND)
    if not os.path.exists(img):
        cands = sorted(glob.glob(os.path.join(mdir, "image", "*.png")) + glob.glob(os.path.join(mdir, "*.png")))
        if not cands:
            print("no image", mid, flush=True)
            continue
        img = cands[0]
    try:
        gt_r3 = obb_r3(load_concat(glbp))
        # 白底抠图 → RGBA (同 abo_dit_prep.py: min(RGB)>245 视作背景置透明)
        arr = np.array(Image.open(img).convert("RGB"))
        nearwhite = arr.min(axis=2) > 245
        alpha = np.where(nearwhite, 0, 255).astype(np.uint8)
        if alpha.sum() < 255 * 100:
            alpha[:] = 255
        front = Image.fromarray(np.dstack([arr, alpha]), "RGBA")
        g = torch.Generator(device="cuda").manual_seed(1234)
        mesh = pipe(image=front, generator=g, octree_resolution=256, enable_pbar=False)[0]
        if mesh is None or len(getattr(mesh, "vertices", [])) == 0:
            pred, err = None, None
        else:
            pred = obb_r3(mesh); err = abs(pred - gt_r3)
        rows.append({"id": mid, "gt_r3": gt_r3, "pred_r3": pred, "err": err})
        print(f"[{i+1}/{len(model_glbs)}] {mid} gt_r3={gt_r3:.3f} pred={pred} err={err}", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"FAIL {mid}: {repr(e)[:90]}", flush=True)
    json.dump(rows, open(OUT, "w"), indent=2)
    torch.cuda.empty_cache()

ok = [r for r in rows if r.get("err") is not None]
errs = np.array([r["err"] for r in ok]) if ok else np.array([])
gts = np.array([r["gt_r3"] for r in ok]) if ok else np.array([])
print(f"\n==== 自制数据集 relative-scale BASELINE (基座Hunyuan单视角, n_success={len(ok)}/{len(rows)}) ====", flush=True)
if len(errs):
    print(f"  r3_err_med = {np.median(errs):.4f}   mean = {errs.mean():.4f}", flush=True)
    flat, thick = gts < 0.2, gts >= 0.2
    if flat.sum():
        print(f"  扁物体(gt_r3<0.2, n={int(flat.sum())}): r3_err_med = {np.median(errs[flat]):.4f}", flush=True)
    if thick.sum():
        print(f"  厚物体(n={int(thick.sum())}): r3_err_med = {np.median(errs[thick]):.4f}", flush=True)
print("DONE", flush=True)
