"""
自制数据集 相对尺度 多视角对比: base+MV(disable_adapter) vs MV-LoRA(ckpt-750), 100 物体。
- 从每个 glb 渲训练视角 [15/0,15/90,20/200,75/30] 4 张作 MV 条件(与训练/ABO评估一致, in-distribution)。
- 报 r3(OBB薄轴比) 误差: base+MV vs MV-LoRA, 整体/扁/厚分组。incremental + resume + 容错。GPU。
逻辑复刻 mv_gen_eval_callback._render4/_gen_r3 + mv_final_eval.py 的模型搭建/LoRA注入。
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
CKPT = "/root/autodl-tmp/cv/Hunyuan3D-2.1-code/hy3dshape/output_folder/abo_mv_v1/ckpt/ckpt-step=00000750.ckpt"
DATA = "/root/autodl-tmp/custom_unzip"
OUT = "/root/autodl-tmp/custom_mv_eval.json"
CFG = "hy3dshape/configs/abo_dit_mv_train.yaml"
IMG = 518


def look_at(cp, t=np.zeros(3), up=np.array([0, 1, 0.0])):
    f = t - cp; f /= np.linalg.norm(f); s = np.cross(f, up); s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[:3, 0] = s; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = cp; return M


def load_norm(p, scale=0.9):
    sc = trimesh.load(p, process=False)
    m = trimesh.util.concatenate([g for g in sc.geometry.values()]) if isinstance(sc, trimesh.Scene) else sc
    b = m.bounds; c = (b[0] + b[1]) / 2; s = (b[1] - b[0]).max()
    m.apply_translation(-c); m.apply_scale(2.0 * scale / max(s, 1e-6))
    return m


def obb_r3(m):
    try:
        e = sorted(m.bounding_box_oriented.primitive.extents, reverse=True)
        return float(e[2] / e[0])
    except Exception:
        e = sorted((m.bounds[1] - m.bounds[0]), reverse=True)
        return float(e[2] / max(e[0], 1e-6))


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
    return torch.stack(ims, 0)[None]  # [1,4,3,H,W]


print("build MV model...", flush=True)
cfg = get_config_from_file(CFG)
model = instantiate_from_config(cfg.model).cuda().eval()
model.pipeline.device = torch.device("cuda")
model.pipeline.dtype = model.dtype
model.pipeline.set_surface_extractor(None)
sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
lora_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
model.model.load_state_dict(lora_sd, strict=False)
nl = sum(1 for k in lora_sd if "lora" in k.lower())
print(f"loaded {nl} lora tensors", flush=True)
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


glbs = sorted(glob.glob(DATA + "/**/model/*.glb", recursive=True)) or sorted(glob.glob(DATA + "/**/*.glb", recursive=True))
print(f"found {len(glbs)} glbs", flush=True)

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
        mesh = load_norm(glbp)
        gt = obb_r3(mesh)
        mv = render4(mesh)
        with model.model.disable_adapter():
            r3b = gen_r3(mv, 1234 + i)
        r3l = gen_r3(mv, 1234 + i)
        rec = {"id": mid, "gt_r3": gt,
               "base_mv_r3": r3b, "base_mv_err": (abs(r3b - gt) if r3b is not None else None),
               "lora_r3": r3l, "lora_err": (abs(r3l - gt) if r3l is not None else None)}
        rows.append(rec)
        print(f"[{i+1}/{len(glbs)}] {mid} gt={gt:.3f} | base+MV={rec['base_mv_err']} | MV-LoRA={rec['lora_err']}", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"FAIL {mid}: {repr(e)[:90]}", flush=True)
    json.dump(rows, open(OUT, "w"), indent=2)
    torch.cuda.empty_cache()


def summ(key, label, mask=None):
    vals = [r[key] for r in rows if r.get(key) is not None and (mask is None or mask(r))]
    if not vals:
        print(f"  {label}: n=0", flush=True); return
    print(f"  {label}: n={len(vals)}  r3_err_med={np.median(vals):.4f}  mean={np.mean(vals):.4f}", flush=True)


print(f"\n==== 自制数据集 多视角对比 (n={len(rows)}) ====", flush=True)
summ("base_mv_err", "base+MV (before)         ")
summ("lora_err", "MV-LoRA (after, ours)    ")
print("  -- 扁物体 gt_r3<0.2 --", flush=True)
summ("base_mv_err", "base+MV  扁", lambda r: r["gt_r3"] < 0.2)
summ("lora_err", "MV-LoRA  扁", lambda r: r["gt_r3"] < 0.2)
print("  -- 厚物体 gt_r3>=0.2 --", flush=True)
summ("base_mv_err", "base+MV  厚", lambda r: r["gt_r3"] >= 0.2)
summ("lora_err", "MV-LoRA  厚", lambda r: r["gt_r3"] >= 0.2)
print("  单视角 base 参考: 见 custom_baseline.json (r3_err_med=0.0825)", flush=True)
print("DONE", flush=True)
