"""
自制-LoRA 选优: 模型只建1次, 20留出物体只渲1次(缓存), 逐 ckpt 换LoRA权重评 r3, 挑最优。
评 ckpt 100/200/300/400 (+热启动基线 ABO-750) 在留出20物体的 r3_err_med。GPU。
输出 custom_ckpt_select.json + 打印最优 ckpt。
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
os.environ["PYOPENGL_PLATFORM"] = "egl"
import sys, json, glob, numpy as np, torch, trimesh, pyrender
sys.path.insert(0, "./hy3dshape")
from hy3dshape.utils import get_config_from_file, instantiate_from_config
from hy3dshape.pipelines import retrieve_timesteps

VIEWS = [(15, 0), (15, 90), (20, 200), (75, 30)]
DATA = "/root/autodl-tmp/custom_unzip"
FTDIR = "/root/autodl-tmp/cv/Hunyuan3D-2.1-code/hy3dshape/output_folder/custom_ft/ckpt"
ABO = "/root/autodl-tmp/cv/Hunyuan3D-2.1-code/hy3dshape/output_folder/abo_mv_v1/ckpt/ckpt-step=00000750.ckpt"
CFG = "hy3dshape/configs/abo_dit_mv_train.yaml"
OUT = "/root/autodl-tmp/custom_ckpt_select.json"
IMG = 518


def look_at(cp, t=np.zeros(3), up=np.array([0, 1, 0.0])):
    f = t - cp; f /= np.linalg.norm(f); s = np.cross(f, up); s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[:3, 0] = s; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = cp; return M


def load_norm(p, scale=0.9):
    sc = trimesh.load(p, process=False)
    m = trimesh.util.concatenate([g for g in sc.geometry.values()]) if isinstance(sc, trimesh.Scene) else sc
    b = m.bounds; c = (b[0] + b[1]) / 2; s = (b[1] - b[0]).max()
    m.apply_translation(-c); m.apply_scale(2.0 * scale / max(s, 1e-6)); return m


def obb_r3(m):
    try:
        e = sorted(m.bounding_box_oriented.primitive.extents, reverse=True); return float(e[2] / e[0])
    except Exception:
        e = sorted((m.bounds[1] - m.bounds[0]), reverse=True); return float(e[2] / max(e[0], 1e-6))


def render4(mesh):
    ims = []
    for elev, azim in VIEWS:
        sc = pyrender.Scene(bg_color=[1, 1, 1], ambient_light=[0.5, 0.5, 0.5])
        sc.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
        e, a = np.radians(elev), np.radians(azim)
        eye = 2.8 * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
        pose = look_at(eye)
        sc.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=pose)
        sc.add(pyrender.DirectionalLight(intensity=4.0), pose=pose)
        r = pyrender.OffscreenRenderer(IMG, IMG); color, _ = r.render(sc); r.delete()
        x = torch.from_numpy(np.ascontiguousarray(color[..., :3])).float().permute(2, 0, 1) / 255.0
        ims.append((x - 0.5) / 0.5)
    return torch.stack(ims, 0)[None]


print("build MV model (once)...", flush=True)
cfg = get_config_from_file(CFG)
model = instantiate_from_config(cfg.model).cuda().eval()
model.pipeline.device = torch.device("cuda"); model.pipeline.dtype = model.dtype; model.pipeline.set_surface_extractor(None)
model.cond_stage_model.disable_drop = True


def load_lora(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    lora_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    model.model.load_state_dict(lora_sd, strict=False)
    return sum(1 for k in lora_sd if "lora" in k.lower())


@torch.no_grad()
def gen_r3(mv_img, seed, gscale=5.0, steps=50):
    dev = model.device; pipe = model.pipeline
    cond = model.cond_stage_model(image=mv_img.to(dev))
    cm = cond["main"] if isinstance(cond, dict) else cond
    cond_full = {"main": torch.cat([cm, torch.zeros_like(cm)], 0)}
    ts, _ = retrieve_timesteps(pipe.scheduler, steps, dev, sigmas=np.linspace(0, 1, steps))
    g = torch.Generator(device=dev).manual_seed(seed)
    lat = pipe.prepare_latents(1, model.dtype, dev, g)
    with torch.autocast(device_type="cuda"):
        for t in ts:
            lmi = torch.cat([lat] * 2)
            tt = t.expand(lmi.shape[0]).to(lat.dtype) / pipe.scheduler.config.num_train_timesteps
            npred = model.model(lmi, tt, cond_full, guidance=None)
            nc, nu = npred.chunk(2)
            lat = pipe.scheduler.step(nu + gscale * (nc - nu), t, lat).prev_sample
    out = pipe._export(lat, "trimesh", 1.01, 0.0, 8000, 256, None, enable_pbar=False)
    m = out[0] if isinstance(out, (list, tuple)) else out
    if m is None or getattr(m, "vertices", None) is None or len(m.vertices) == 0:
        return None
    return obb_r3(m)


# 20 留出物体: 渲4视角 + gt (缓存一次)
split = json.load(open("/root/autodl-tmp/custom_split.json"))
val_ids = split["val"]
glbmap = {os.path.splitext(os.path.basename(g))[0]: g for g in glob.glob(DATA + "/**/model/*.glb", recursive=True)}
print(f"caching {len(val_ids)} val objects (render4+gt)...", flush=True)
val_cache = []
for mid in val_ids:
    if mid not in glbmap:
        continue
    mesh = load_norm(glbmap[mid]); val_cache.append((mid, obb_r3(mesh), render4(mesh)))
print(f"cached {len(val_cache)} val objects", flush=True)

candidates = [("ABO-750(warmstart基线)", ABO)]
for s in [100, 200, 300, 400]:
    p = f"{FTDIR}/ckpt-step={s:08d}.ckpt"
    if os.path.exists(p):
        candidates.append((f"custom-step{s}", p))
last = f"{FTDIR}/last.ckpt"
if os.path.exists(last):
    candidates.append(("custom-last", last))

results = {}
for name, ckpt in candidates:
    nl = load_lora(ckpt)
    errs = []
    for i, (mid, gt, mv) in enumerate(val_cache):
        r3 = gen_r3(mv, 1234 + i)
        if r3 is not None:
            errs.append(abs(r3 - gt))
    med = float(np.median(errs)) if errs else float("nan")
    results[name] = {"ckpt": ckpt, "n": len(errs), "r3_err_med": med, "lora_tensors": nl}
    print(f"  {name:24s}: n={len(errs)} r3_err_med={med:.4f}", flush=True)
    json.dump(results, open(OUT, "w"), indent=2)

best = min((k for k in results if k != "ABO-750(warmstart基线)"), key=lambda k: results[k]["r3_err_med"])
print(f"\n★ 最优自制ckpt: {best} (r3_err_med={results[best]['r3_err_med']:.4f}, ckpt={results[best]['ckpt']})", flush=True)
print(f"  对比 ABO-750 零样本(留出20): {results['ABO-750(warmstart基线)']['r3_err_med']:.4f}", flush=True)
print("DONE", flush=True)
