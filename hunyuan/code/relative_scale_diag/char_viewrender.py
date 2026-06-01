"""
视角可观测性决定性实验: 把 GT mesh 从多个已知角度渲染, 分别喂 Hunyuan 生成, 看薄轴 r3 误差随视角怎么变。
假设(用户提出): 单视角下厚度不可观测→模型吐先验(回归均值)。若某些"能看到厚度"的视角 r3 误差骤降→实锤。
数据里 render_cond 是同一张真实照片复制24份(无真多视角), 故这里自己渲染 GT 出多视角。纯评估, GPU2。
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
os.environ["PYOPENGL_PLATFORM"] = "egl"
import sys, csv, json, numpy as np, torch, trimesh, pyrender
from PIL import Image
sys.path.insert(0, "./hy3dshape")
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

ROOT = "/root/autodl-tmp/cv/abo"
GLB = ROOT + "/glb"
OUTD = ROOT + "/phase1/char_relative"
SEED = 1234
sample = {r["3dmodel_id"]: r for r in csv.DictReader(open(ROOT + "/sample_2000.csv"))}
rows = json.load(open(OUTD + "/rows.json"))

# 挑物体: 6 个最扁(r3小, 单视角最易错) + 3 个厚(对照)
flat = sorted([r for r in rows if r.get("gt_r3", 1) < 0.2], key=lambda r: r["gt_r3"])[:6]
thick = sorted([r for r in rows if r.get("gt_r3", 1) >= 0.25], key=lambda r: -r["gt_r3"])[:3]
picks = flat + thick
print("picks:", [(r["id"], r["cat"][:12], round(r["gt_r3"], 3)) for r in picks], flush=True)

# 视角: (elev_deg, azim_deg)。frontal=正对(厚度沿视线,最模糊); oblique/side/top 逐渐暴露厚度
VIEWS = [("frontal", 5, 0), ("obliq45", 30, 45), ("side", 10, 90), ("top", 70, 0)]


def load_concat(p):
    sc = trimesh.load(p, force="scene")
    return trimesh.util.concatenate([g for g in sc.geometry.values()])


def normalize_mesh(mesh, scale=0.9):
    b = mesh.bounds
    c = (b[0] + b[1]) / 2
    span = (b[1] - b[0]).max()
    mesh.apply_translation(-c)
    mesh.apply_scale(2.0 * scale / span)
    return mesh


def obb(m):
    return sorted(m.bounding_box_oriented.primitive.extents, reverse=True)


def ratios(d):
    return d[1] / d[0], d[2] / d[0]


def look_at(eye, center=np.zeros(3), up=np.array([0., 1., 0.])):
    f = center - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4)
    M[:3, 0] = s
    M[:3, 1] = u
    M[:3, 2] = -f
    M[:3, 3] = eye
    return M


def render_view(mesh, elev, azim, dist=3.0, res=512):
    sc = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.5, 0.5, 0.5])
    sc.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
    e = np.radians(elev)
    a = np.radians(azim)
    eye = dist * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    pose = look_at(eye)
    cam = pyrender.PerspectiveCamera(yfov=np.pi / 4.0)
    sc.add(cam, pose=pose)
    sc.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=4.0), pose=pose)
    r = pyrender.OffscreenRenderer(res, res)
    color, depth = r.render(sc, flags=pyrender.RenderFlags.RGBA)
    r.delete()
    alpha = (depth > 0).astype(np.uint8) * 255
    rgba = np.dstack([color[..., :3], alpha])
    return Image.fromarray(rgba, "RGBA")


pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("/root/autodl-tmp/cv/Hunyuan3D-2.1")
print("pipe ready", flush=True)


def gen_r3(img, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = pipe(image=img, generator=g, octree_resolution=256, enable_pbar=False)
    m = out[0] if out else None
    if m is None or getattr(m, "vertices", None) is None or len(m.vertices) == 0:
        return None
    return ratios(obb(m))[1]  # r3


results = []
for idx, r in enumerate(picks):
    mid = r["id"]
    gt_r3 = r["gt_r3"]
    glbp = os.path.join(GLB, sample[mid]["path"])
    try:
        mesh = normalize_mesh(load_concat(glbp))
    except Exception as e:
        print(mid, "mesh fail", repr(e)[:50], flush=True)
        continue
    rec = {"id": mid, "cat": r["cat"], "gt_r3": gt_r3, "single_photo_r3": r.get("real_r3", r.get("rend_r3"))}
    per_view = {}
    for vname, elev, azim in VIEWS:
        try:
            img = render_view(mesh, elev, azim)
            img.save(f"{OUTD}/mesh/{mid}_view_{vname}.png")
            r3 = gen_r3(img, SEED + idx)
            per_view[vname] = r3
        except Exception as e:
            print(mid, vname, "fail", repr(e)[:60], flush=True)
            per_view[vname] = None
    rec["views"] = per_view
    vals = {k: v for k, v in per_view.items() if v is not None}
    if vals:
        errs = {k: abs(v - gt_r3) for k, v in vals.items()}
        best = min(errs, key=errs.get)
        rec["best_view"] = best
        rec["best_err"] = errs[best]
        rec["r3_spread"] = max(vals.values()) - min(vals.values())
    results.append(rec)
    sp = rec.get("single_photo_r3")
    sp_s = f"{sp:.3f}" if sp is not None else "NA"
    print(f"[{idx+1}/{len(picks)}] {mid} {r['cat'][:12]:12s} gt_r3={gt_r3:.3f} | "
          f"单照片={sp_s} | views=" + " ".join(f"{k}:{(v if v is not None else -1):.3f}" for k, v in per_view.items())
          + f" | best={rec.get('best_view')}({rec.get('best_err', -1):.3f}) spread={rec.get('r3_spread', -1):.3f}", flush=True)
    json.dump(results, open(OUTD + "/viewrender.json", "w"), indent=2)

# 汇总
print("\n==== 汇总: 厚度可观测性 ====", flush=True)
flat_res = [r for r in results if r["gt_r3"] < 0.2]
print("扁物体 (gt_r3<0.2):", flush=True)
for r in flat_res:
    sp = r.get("single_photo_r3")
    print(f"  {r['id']} gt={r['gt_r3']:.3f} 单照片err={abs((sp or 99)-r['gt_r3']):.3f} "
          f"最佳视角={r.get('best_view')} err={r.get('best_err', -1):.3f} 跨视角spread={r.get('r3_spread', -1):.3f}", flush=True)
print("\n判读: 若扁物'最佳视角err' << '单照片err' → 厚度从合适视角可恢复 → 单视角不可观测实锤, 多视角能解。", flush=True)
print("DONE", flush=True)
