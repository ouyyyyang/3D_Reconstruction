"""
量化刻画 base Hunyuan3D 的"相对尺度(比例)"失败指纹 —— 三层一次跑齐:
层1 失败指纹: 60 val(有GT glb), 比例误差按 r2/r3 分轴 + 有符号偏差(是否系统性增厚) + 扁/厚分组。
层2 组件归因: 三域对比 ——
   rend  = base 在干净渲染图条件下生成 (DiT先验, in-domain; 含VAE解码)
   real  = base 在真实照片(rembg)条件下生成 (= rend + 条件域差)
   vrt   = GT mesh → VAE encode→decode round-trip (VAE表示极限, 不含DiT)
   → VAE极限(vrt) ≤ DiT先验(rend) ≤ 真实域(real), 看误差主要加在哪一段。
层3 例子: 扁物/厚物各导出 mesh + 数值。
纯前向, GPU2。
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
import sys, csv, glob, json, numpy as np, torch, trimesh
from PIL import Image
sys.path.insert(0, "./hy3dshape")
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from hy3dshape.surface_loaders import load_surface
from hy3dshape.models.autoencoders import SurfaceExtractors
from hy3dshape.rembg import BackgroundRemover

ROOT = "/root/autodl-tmp/cv/abo"
VAL = ROOT + "/dit_data/val"
GLB = ROOT + "/glb"
OUTD = ROOT + "/phase1/char_relative"
os.makedirs(OUTD + "/mesh", exist_ok=True)
SEED = 1234
NAN = float("nan")

sample = {r["3dmodel_id"]: r for r in csv.DictReader(open(ROOT + "/sample_2000.csv"))}
real = {r["3dmodel_id"]: r for r in csv.DictReader(open(ROOT + "/scale_dataset_clean.csv"))}


def load_concat(p):
    sc = trimesh.load(p, force="scene")
    return trimesh.util.concatenate([g for g in sc.geometry.values()])


def obb(m):
    return sorted(m.bounding_box_oriented.primitive.extents, reverse=True)


def ratios(d):
    return d[1] / d[0], d[2] / d[0]


vmids = sorted(os.path.basename(d) for d in glob.glob(VAL + "/*"))
objs = [m for m in vmids if m in sample and os.path.exists(os.path.join(GLB, sample[m]["path"]))]
print("val objs with GT glb:", len(objs), flush=True)

pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("/root/autodl-tmp/cv/Hunyuan3D-2.1")
vae = pipe.vae
vae.surface_extractor = SurfaceExtractors["mc"]()
rembg = BackgroundRemover()
print("pipe+vae+rembg ready", flush=True)


def gen(img, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = pipe(image=img, generator=g, octree_resolution=256, enable_pbar=False)
    m = out[0] if out else None
    if m is None or getattr(m, "vertices", None) is None or len(m.vertices) == 0:
        return None
    return ratios(obb(m)), m


def vae_rt(glbpath):
    mesh = load_concat(glbpath)
    surface, nmesh = load_surface(mesh, num_points=81920)
    flag = torch.zeros(surface.shape[0], surface.shape[1], 1)
    surface = torch.cat([surface, flag], dim=-1)
    dtype = next(vae.parameters()).dtype
    with torch.no_grad():
        lat = vae.encode(surface.to("cuda", dtype), sample_posterior=False)
        out = pipe._export(lat, output_type="trimesh", enable_pbar=False)
    rt = out[0] if isinstance(out, (list, tuple)) else out
    if rt is None or getattr(rt, "vertices", None) is None or len(rt.vertices) == 0:
        return None
    return ratios(obb(rt)), rt


# 层3: 挑前若干扁物/厚物导出 mesh
saved_flat, saved_thick = 0, 0

rows = []
for i, m in enumerate(objs):
    rec = {"id": m, "cat": sample[m].get("category", "")}
    glbp = os.path.join(GLB, sample[m]["path"])
    try:
        gmesh = load_concat(glbp)
        gr2, gr3 = ratios(obb(gmesh))
        rec["gt_r2"], rec["gt_r3"] = gr2, gr3
    except Exception as e:
        print(m, "gt fail", repr(e)[:50], flush=True)
        continue
    is_flat = gr3 < 0.2
    keep = (is_flat and saved_flat < 4) or ((not is_flat) and saved_thick < 4)

    meshes = {}
    try:
        rimg = Image.open(os.path.join(VAL, m, "render_cond", "000.png")).convert("RGBA")
        r = gen(rimg, SEED + i)
        if r:
            (rec["rend_r2"], rec["rend_r3"]), meshes["rend"] = r
    except Exception as e:
        print(m, "rend fail", repr(e)[:50], flush=True)
    if m in real and os.path.exists(real[m]["image"]):
        try:
            pimg = Image.open(real[m]["image"]).convert("RGB")
            r = gen(rembg(pimg.copy()), SEED + i)
            if r:
                (rec["real_r2"], rec["real_r3"]), meshes["real"] = r
        except Exception as e:
            print(m, "real fail", repr(e)[:50], flush=True)
    try:
        r = vae_rt(glbp)
        if r:
            (rec["vrt_r2"], rec["vrt_r3"]), meshes["vrt"] = r
    except Exception as e:
        print(m, "vrt fail", repr(e)[:50], flush=True)

    if keep:
        try:
            gmesh.export(f"{OUTD}/mesh/{m}_gt.glb")
            for tag, mm in meshes.items():
                mm.export(f"{OUTD}/mesh/{m}_{tag}.glb")
            if is_flat:
                saved_flat += 1
            else:
                saved_thick += 1
        except Exception:
            pass

    rows.append(rec)
    print(f"[{i+1}/{len(objs)}] {m} {rec['cat'][:14]:14s} flat={is_flat} "
          f"gt_r3={rec.get('gt_r3', NAN):.3f} rend_r3={rec.get('rend_r3', NAN):.3f} "
          f"real_r3={rec.get('real_r3', NAN):.3f} vrt_r3={rec.get('vrt_r3', NAN):.3f}", flush=True)
    json.dump(rows, open(OUTD + "/rows.json", "w"), indent=2)


# ===== 分析 =====
def signed(rec, dom, ax):
    k, g = f"{dom}_{ax}", f"gt_{ax}"
    if k in rec and g in rec:
        return rec[k] - rec[g]
    return None


def agg(rs, dom, label):
    s2 = [signed(r, dom, "r2") for r in rs if signed(r, dom, "r2") is not None]
    s3 = [signed(r, dom, "r3") for r in rs if signed(r, dom, "r3") is not None]
    prop = [(abs(signed(r, dom, "r2")) + abs(signed(r, dom, "r3"))) / 2
            for r in rs if signed(r, dom, "r2") is not None and signed(r, dom, "r3") is not None]
    if not prop:
        print(f"  {label:18s} [{dom}] n=0")
        return None
    out = dict(n=len(prop),
               prop_med=float(np.median(prop)), prop_mean=float(np.mean(prop)),
               r2_abs_med=float(np.median(np.abs(s2))), r3_abs_med=float(np.median(np.abs(s3))),
               r2_signed_mean=float(np.mean(s2)), r3_signed_mean=float(np.mean(s3)))
    print(f"  {label:18s} [{dom:4s}] n={out['n']:2d} | prop_med={out['prop_med']:.3f} | "
          f"r2|err|_med={out['r2_abs_med']:.3f} r3|err|_med={out['r3_abs_med']:.3f} | "
          f"r2_bias={out['r2_signed_mean']:+.3f} r3_bias={out['r3_signed_mean']:+.3f}")
    return out


flat = [r for r in rows if r.get("gt_r3", 1) < 0.2]
thick = [r for r in rows if r.get("gt_r3", 1) >= 0.2]
print(f"\n==== 成功率 ====")
for dom in ["rend", "real", "vrt"]:
    nok = sum(1 for r in rows if f"{dom}_r3" in r)
    print(f"  {dom}: {nok}/{len(rows)}")
print(f"\n==== 比例误差 (r3_bias>0 = 把薄轴预测得过厚=增厚) ====")
summary = {}
for grp_name, grp in [("ALL", rows), ("厚物体r3>=0.2", thick), ("扁物体r3<0.2", flat)]:
    print(f"-- {grp_name} (n={len(grp)}) --")
    summary[grp_name] = {}
    for dom in ["rend", "real", "vrt"]:
        summary[grp_name][dom] = agg(grp, dom, grp_name)
json.dump(summary, open(OUTD + "/summary.json", "w"), indent=2)
print(f"\nsaved {OUTD}/rows.json + summary.json + mesh/ ; flat_saved={saved_flat} thick_saved={saved_thick}", flush=True)
print("DONE", flush=True)
