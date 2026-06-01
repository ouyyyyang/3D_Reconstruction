"""
zero-shot 多视角 baseline: base DiT(未微调) + DinoImageEncoderMV, 同时喂4个视角(frontal/obliq45/side/top)生成, 测 r3。
目的(用户要求): 训练前必须先有 MV baseline。若 base 喂多视角 zero-shot 就解得好 → 不能直接训, 得重定目标; 若不好 → 这就是训练要超越的对照。
对比: 单视角 base(char_relative) vs 单视角最佳(char_viewrender) vs 本脚本 MV-zero-shot。
自定义 CFG 去噪(pipeline 不支持MV), uncond=zeros_like(cond)。纯评估, GPU2。
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
os.environ["PYOPENGL_PLATFORM"] = "egl"
import sys, csv, json, numpy as np, torch, trimesh, pyrender
from PIL import Image
sys.path.insert(0, "./hy3dshape")
from hy3dshape.utils import get_config_from_file, instantiate_from_config
from hy3dshape.pipelines import retrieve_timesteps

ROOT = "/root/autodl-tmp/cv/abo"
GLB = ROOT + "/glb"
OUTD = ROOT + "/phase1/char_relative"
SEED = 1234
sample = {r["3dmodel_id"]: r for r in csv.DictReader(open(ROOT + "/sample_2000.csv"))}
rows = json.load(open(OUTD + "/rows.json"))
viewj = {r["id"]: r for r in json.load(open(OUTD + "/viewrender.json"))}

flat = sorted([r for r in rows if r.get("gt_r3", 1) < 0.2], key=lambda r: r["gt_r3"])[:6]
thick = sorted([r for r in rows if r.get("gt_r3", 1) >= 0.25], key=lambda r: -r["gt_r3"])[:3]
picks = flat + thick
VIEWS = [("frontal", 5, 0), ("obliq45", 30, 45), ("side", 10, 90), ("top", 70, 0)]

print("building base DiT + MV conditioner (no LoRA)...", flush=True)
cfg = get_config_from_file("hy3dshape/configs/abo_dit_mv.yaml")
model = instantiate_from_config(cfg.model).cuda().eval()
pipe = model.pipeline
pipe.device = torch.device("cuda")
pipe.dtype = model.dtype
pipe.set_surface_extractor(None)
cond_model = model.cond_stage_model
print("ready; dtype", model.dtype, flush=True)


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
    e, a = np.radians(elev), np.radians(azim)
    eye = dist * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    pose = look_at(eye)
    sc.add(pyrender.PerspectiveCamera(yfov=np.pi / 4.0), pose=pose)
    sc.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=4.0), pose=pose)
    r = pyrender.OffscreenRenderer(res, res)
    color, depth = r.render(sc, flags=pyrender.RenderFlags.RGBA)
    r.delete()
    alpha = (depth > 0).astype(np.uint8) * 255
    return Image.fromarray(np.dstack([color[..., :3], alpha]), "RGBA")


@torch.no_grad()
def gen_mv(view_imgs, seed, gscale=5.0, num_steps=50):
    # 各视角过 image_processor 再堆成 [1, nv, 3, H, W]
    ts_imgs = []
    for v in view_imgs:
        o = pipe.image_processor(v)
        im = o["image"] if isinstance(o, dict) else o
        if im.dim() == 3:
            im = im[None]
        ts_imgs.append(im)
    mv = torch.stack(ts_imgs, dim=1).to("cuda")  # [1,nv,3,H,W]
    cond = cond_model(image=mv)
    cond_main = cond["main"] if isinstance(cond, dict) else cond
    uncond_main = torch.zeros_like(cond_main)
    cond_full = {"main": torch.cat([cond_main, uncond_main], dim=0)}

    sigmas = np.linspace(0, 1, num_steps)
    timesteps, _ = retrieve_timesteps(pipe.scheduler, num_steps, torch.device("cuda"), sigmas=sigmas)
    g = torch.Generator(device="cuda").manual_seed(seed)
    latents = pipe.prepare_latents(1, model.dtype, torch.device("cuda"), g)
    with torch.autocast(device_type="cuda"):
        for t in timesteps:
            lmi = torch.cat([latents] * 2)
            tt = t.expand(lmi.shape[0]).to(latents.dtype) / pipe.scheduler.config.num_train_timesteps
            npred = pipe.model(lmi, tt, cond_full, guidance=None)
            nc, nu = npred.chunk(2)
            npred = nu + gscale * (nc - nu)
            latents = pipe.scheduler.step(npred, t, latents).prev_sample
    out = pipe._export(latents, "trimesh", 1.01, 0.0, 8000, 256, None, enable_pbar=False)
    m = out[0] if isinstance(out, (list, tuple)) else out
    if m is None or getattr(m, "vertices", None) is None or len(m.vertices) == 0:
        return None
    return ratios(obb(m))[1]


results = []
for idx, r in enumerate(picks):
    mid = r["id"]
    gt_r3 = r["gt_r3"]
    try:
        mesh = normalize_mesh(load_concat(os.path.join(GLB, sample[mid]["path"])))
        views = [render_view(mesh, e, a) for _, e, a in VIEWS]
        mv_r3 = gen_mv(views, SEED + idx)
    except Exception as e:
        print(mid, "FAIL", repr(e)[:90], flush=True)
        continue
    sv = r.get("real_r3", r.get("rend_r3"))  # 单视角(真实照片)
    vj = viewj.get(mid, {})
    best_sv_err = vj.get("best_err")
    rec = {"id": mid, "cat": r["cat"], "gt_r3": gt_r3, "single_view_r3": sv,
           "mv_zeroshot_r3": mv_r3, "best_single_view_err": best_sv_err}
    results.append(rec)
    sv_err = abs((sv or 99) - gt_r3)
    mv_err = abs((mv_r3 or 99) - gt_r3)
    print(f"[{idx+1}/{len(picks)}] {mid} {r['cat'][:12]:12s} gt_r3={gt_r3:.3f} | "
          f"单视角={sv if sv else -1:.3f}(err{sv_err:.3f}) | "
          f"MV-zeroshot={mv_r3 if mv_r3 else -1:.3f}(err{mv_err:.3f}) | "
          f"单最佳视角err={best_sv_err if best_sv_err is not None else -1:.3f}", flush=True)
    json.dump(results, open(OUTD + "/mv_baseline.json", "w"), indent=2)

# 汇总
print("\n==== MV zero-shot baseline 汇总 ====", flush=True)
fl = [r for r in results if r["gt_r3"] < 0.2]


def med_err(rs, key):
    es = [abs(r[key] - r["gt_r3"]) for r in rs if r.get(key) is not None]
    return float(np.median(es)) if es else float("nan"), len(es)


for label, rs in [("ALL", results), ("扁物体", fl)]:
    sv_m, n1 = med_err(rs, "single_view_r3")
    mv_m, n2 = med_err(rs, "mv_zeroshot_r3")
    print(f"{label}(n={len(rs)}): 单视角 r3_err_med={sv_m:.3f} | MV-zeroshot r3_err_med={mv_m:.3f}", flush=True)
print("\n判读: MV-zeroshot << 单视角 → base喂多视角已能用(可能不需训/训只是polish); 若 MV-zeroshot 没好甚至更差 → base没学过多视角, 需LoRA微调教它融合(这才是贡献), 且这是训练的baseline。", flush=True)
print("DONE", flush=True)
