"""
评估指定 LoRA ckpt 的 r3 (自制数据集)。env LORA_CKPT=<ckpt路径> 指定权重; 默认评全部100物体。
渲训练视角 4 张 → MV 条件 → 生成 → r3(OBB) 误差 vs GT。incremental+resume+容错。GPU。
用于 P4: 评自制-LoRA, 与 custom_mv_eval.json(base+MV/ABO-LoRA) + custom_baseline.json(单视角) 合并对比。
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
CKPT = os.environ.get("LORA_CKPT", "/root/autodl-tmp/cv/Hunyuan3D-2.1-code/hy3dshape/output_folder/custom_ft/ckpt/last.ckpt")
DATA = "/root/autodl-tmp/custom_unzip"
OUT = os.environ.get("LORA_EVAL_OUT", "/root/autodl-tmp/custom_lora_eval.json")
CFG = "hy3dshape/configs/abo_dit_mv_train.yaml"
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


print(f"build MV model, load LoRA: {CKPT}", flush=True)
cfg = get_config_from_file(CFG)
model = instantiate_from_config(cfg.model).cuda().eval()
model.pipeline.device = torch.device("cuda"); model.pipeline.dtype = model.dtype; model.pipeline.set_surface_extractor(None)
sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
lora_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
miss, unexp = model.model.load_state_dict(lora_sd, strict=False)
print(f"loaded {sum(1 for k in lora_sd if 'lora' in k.lower())} lora tensors (unexpected={len(unexp)})", flush=True)
model.cond_stage_model.disable_drop = True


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


glbs = sorted(glob.glob(DATA + "/**/model/*.glb", recursive=True))
split = json.load(open("/root/autodl-tmp/custom_split.json"))
valset = set(split["val"])
rows, done = [], set()
if os.path.exists(OUT):
    try:
        rows = json.load(open(OUT)); done = {r["id"] for r in rows}
        print(f"[resume] {len(done)} done", flush=True)
    except Exception:
        rows, done = [], set()

for i, glbp in enumerate(glbs):
    mid = os.path.splitext(os.path.basename(glbp))[0]
    if mid in done:
        continue
    try:
        mesh = load_norm(glbp); gt = obb_r3(mesh); mv = render4(mesh)
        r3 = gen_r3(mv, 1234 + i)
        rows.append({"id": mid, "is_val": mid in valset, "gt_r3": gt,
                     "clora_r3": r3, "clora_err": (abs(r3 - gt) if r3 is not None else None)})
        print(f"[{i+1}/{len(glbs)}] {mid} ({'val' if mid in valset else 'train'}) gt={gt:.3f} clora_err={rows[-1]['clora_err']}", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"FAIL {mid}: {repr(e)[:90]}", flush=True)
    json.dump(rows, open(OUT, "w"), indent=2)
    torch.cuda.empty_cache()


def med(mask):
    v = [r["clora_err"] for r in rows if r.get("clora_err") is not None and mask(r)]
    return (np.median(v), len(v)) if v else (float("nan"), 0)


print(f"\n==== 自制-LoRA r3 误差 (n={len(rows)}) ====", flush=True)
for lab, mk in [("全部", lambda r: True), ("留出val", lambda r: r["is_val"]), ("train(参考,in-sample)", lambda r: not r["is_val"]),
                ("val-扁 gt<0.2", lambda r: r["is_val"] and r["gt_r3"] < 0.2), ("val-厚 gt>=0.2", lambda r: r["is_val"] and r["gt_r3"] >= 0.2)]:
    m, n = med(mk); print(f"  {lab:24s}: n={n} r3_err_med={m:.4f}", flush=True)
print("DONE", flush=True)
