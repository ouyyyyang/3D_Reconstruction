"""
自制数据集 相对尺度 定性 panel: 选 N 个最扁物体, 4 列并排渲染 + 标 r3:
  GT | base 单视角(原生Hunyuan,喂1张渲染图) | base+MV(喂4视角,OOD) | MV-LoRA(ours,喂4视角)
含一斜视+一侧视(强调厚度)。复刻 relscale_compare.py, 数据换成自制 glb, 条件从 glb 渲训练视角。
out: /root/autodl-tmp/custom_panel/{panel.png, *.glb, custom_panel.json}。GPU。
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
os.environ["PYOPENGL_PLATFORM"] = "egl"
import sys, json, glob, gc, numpy as np, torch, trimesh, pyrender
from PIL import Image, ImageDraw
sys.path.insert(0, "./hy3dshape")
from hy3dshape.utils import get_config_from_file, instantiate_from_config
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline, retrieve_timesteps

VIEWS = [(15, 0), (15, 90), (20, 200), (75, 30)]
SHOW_VIEWS = [(15, 35), (5, 90)]
CKPT = "/root/autodl-tmp/cv/Hunyuan3D-2.1-code/hy3dshape/output_folder/abo_mv_v1/ckpt/ckpt-step=00000750.ckpt"
DATA = "/root/autodl-tmp/custom_unzip"
BASEJSON = "/root/autodl-tmp/custom_baseline.json"
OUT = "/root/autodl-tmp/custom_panel"
os.makedirs(OUT, exist_ok=True)
N_SHOW = 6
RES = 420
IMG = 518


def look_at(cp, t=np.zeros(3), up=np.array([0, 1, 0.0])):
    f = t - cp; f /= np.linalg.norm(f); s = np.cross(f, up); s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[:3, 0] = s; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = cp; return M


def load_norm(p, scale=0.9):
    sc = trimesh.load(p, process=False)
    m = trimesh.util.concatenate([g for g in sc.geometry.values()]) if isinstance(sc, trimesh.Scene) else sc
    m = m.copy(); b = m.bounds; c = (b[0] + b[1]) / 2; s = (b[1] - b[0]).max()
    m.apply_translation(-c); m.apply_scale(2.0 * scale / max(s, 1e-6)); return m


def obb_r3(m):
    try:
        e = sorted(m.bounding_box_oriented.primitive.extents, reverse=True); return float(e[2] / e[0])
    except Exception:
        e = sorted((m.bounds[1] - m.bounds[0]), reverse=True); return float(e[2] / max(e[0], 1e-6))


def render_rgba(m, elev, azim, dist=2.8, res=IMG):
    sc = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.5, 0.5, 0.5])
    sc.add(pyrender.Mesh.from_trimesh(m, smooth=False))
    e, a = np.radians(elev), np.radians(azim)
    eye = dist * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    pose = look_at(eye)
    sc.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=pose)
    sc.add(pyrender.DirectionalLight(intensity=4.0), pose=pose)
    r = pyrender.OffscreenRenderer(res, res); color, depth = r.render(sc, flags=pyrender.RenderFlags.RGBA); r.delete()
    alpha = (depth > 0).astype(np.uint8) * 255
    return Image.fromarray(np.dstack([color[..., :3], alpha]), "RGBA")


def render4_t(mesh):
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


def render_views(mesh, res=RES):
    mesh = load_norm_mesh_copy(mesh)
    tiles = []
    for elev, azim in SHOW_VIEWS:
        sc = pyrender.Scene(bg_color=[1, 1, 1], ambient_light=[0.6, 0.6, 0.6])
        sc.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
        e, a = np.radians(elev), np.radians(azim)
        eye = 2.8 * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
        sc.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=look_at(eye))
        sc.add(pyrender.DirectionalLight(intensity=4.0), pose=look_at(eye))
        sc.add(pyrender.DirectionalLight(intensity=2.5), pose=look_at(2.8 * np.array([np.sin(a + 0.9), 0.8, np.cos(a + 0.9)])))
        r = pyrender.OffscreenRenderer(res, res); color, _ = r.render(sc); r.delete()
        tiles.append(color[..., :3])
    return np.concatenate(tiles, axis=0)


def load_norm_mesh_copy(m):
    mm = m.copy(); b = mm.bounds; c = (b[0] + b[1]) / 2; s = (b[1] - b[0]).max()
    mm.apply_translation(-c); mm.apply_scale(2.0 * 0.9 / max(s, 1e-6)); return mm


def blank():
    return np.full((RES * len(SHOW_VIEWS), RES, 3), 240, np.uint8)


# 选最扁的 N 个 (从 baseline json 的 gt_r3)
base = json.load(open(BASEJSON))
cand_ids = [r["id"] for r in sorted(base, key=lambda r: r["gt_r3"])[:N_SHOW]]
glbmap = {os.path.splitext(os.path.basename(g))[0]: g for g in glob.glob(DATA + "/**/model/*.glb", recursive=True)}
cand = [(mid, glbmap[mid]) for mid in cand_ids if mid in glbmap]
print("selected flattest:", [m for m, _ in cand], flush=True)

rows = {m: {"id": m} for m, _ in cand}
cols = {m: {} for m, _ in cand}
gt_mesh = {}
for m, g in cand:
    gm = load_norm(g); gt_mesh[m] = gm
    rows[m]["gt_r3"] = obb_r3(gm)
    gm.export(f"{OUT}/{m}_gt.glb"); cols[m]["gt"] = render_views(gm)

# 阶段A: base 单视角(原生Hunyuan, 喂[15/0]渲染图)
print("load base single-image pipeline...", flush=True)
mono_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("/root/autodl-tmp/cv/Hunyuan3D-2.1")
for m, g in cand:
    try:
        front = render_rgba(gt_mesh[m], 15, 0)
        gg = torch.Generator(device="cuda").manual_seed(1234)
        mesh = mono_pipe(image=front, generator=gg, octree_resolution=256, enable_pbar=False)[0]
        if mesh is not None and len(getattr(mesh, "vertices", [])) > 0:
            rows[m]["mono_r3"] = obb_r3(mesh); mesh.export(f"{OUT}/{m}_mono.glb"); cols[m]["mono"] = render_views(mesh)
        else:
            rows[m]["mono_r3"] = None; cols[m]["mono"] = blank()
        print(f"[mono] {m} gt={rows[m]['gt_r3']:.3f} mono={rows[m]['mono_r3']}", flush=True)
    except Exception as e:
        rows[m]["mono_r3"] = None; cols[m]["mono"] = blank(); print("mono FAIL", m, repr(e)[:70], flush=True)
del mono_pipe; gc.collect(); torch.cuda.empty_cache()

# 阶段B: base+MV / MV-LoRA
print("build MV model...", flush=True)
cfg = get_config_from_file("hy3dshape/configs/abo_dit_mv_train.yaml")
model = instantiate_from_config(cfg.model).cuda().eval()
model.pipeline.device = torch.device("cuda"); model.pipeline.dtype = model.dtype; model.pipeline.set_surface_extractor(None)
sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
lora_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
model.model.load_state_dict(lora_sd, strict=False)
model.cond_stage_model.disable_drop = True
print(f"loaded {sum(1 for k in lora_sd if 'lora' in k.lower())} lora tensors", flush=True)


@torch.no_grad()
def gen_mesh(mv_img, seed, gscale=5.0, steps=50):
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
    mm = out[0] if isinstance(out, (list, tuple)) else out
    if mm is None or getattr(mm, "vertices", None) is None or len(mm.vertices) == 0:
        return None
    return mm


for i, (m, g) in enumerate(cand):
    mv = render4_t(gt_mesh[m])
    with model.model.disable_adapter():
        mb = gen_mesh(mv, 1234 + i)
    ml = gen_mesh(mv, 1234 + i)
    rows[m]["base_mv_r3"] = obb_r3(mb) if mb is not None else None
    rows[m]["lora_r3"] = obb_r3(ml) if ml is not None else None
    if mb is not None:
        mb.export(f"{OUT}/{m}_basemv.glb"); cols[m]["base"] = render_views(mb)
    else:
        cols[m]["base"] = blank()
    if ml is not None:
        ml.export(f"{OUT}/{m}_lora.glb"); cols[m]["lora"] = render_views(ml)
    else:
        cols[m]["lora"] = blank()
    print(f"[{i+1}/{len(cand)}] {m} gt={rows[m]['gt_r3']:.3f} mono={rows[m].get('mono_r3')} base+MV={rows[m]['base_mv_r3']} lora={rows[m]['lora_r3']}", flush=True)
    json.dump(list(rows.values()), open(f"{OUT}/custom_panel.json", "w"), indent=2)
    torch.cuda.empty_cache()


def fmt(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else "FAIL"


W = RES * 4
header = Image.new("RGB", (W, 40), (255, 255, 255)); d = ImageDraw.Draw(header)
for k, lab in enumerate(["GT", "base single-view (native)", "base + MultiView (OOD)", "MV-LoRA (ours)"]):
    d.text((k * RES + 10, 14), lab, fill=(180, 0, 0) if k == 3 else (0, 0, 0))
blocks = [np.asarray(header)]
for m, _ in cand:
    cap = Image.new("RGB", (W, 26), (255, 255, 255)); dd = ImageDraw.Draw(cap); r = rows[m]
    dd.text((6, 6), f"{m}  GT r3={r['gt_r3']:.3f} | single={fmt(r.get('mono_r3'))} | base+MV={fmt(r.get('base_mv_r3'))} | ours={fmt(r.get('lora_r3'))}", fill=(0, 0, 0))
    blocks.append(np.asarray(cap))
    blocks.append(np.concatenate([cols[m]["gt"], cols[m]["mono"], cols[m]["base"], cols[m]["lora"]], axis=1))
big = np.concatenate(blocks, axis=0)
Image.fromarray(big).save(f"{OUT}/panel.png")
print(f"saved {OUT}/panel.png ({big.shape[1]}x{big.shape[0]})", flush=True)
print("DONE", flush=True)
