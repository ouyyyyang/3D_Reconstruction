"""
相对尺度 定性对比图(4列公平版): 对若干 held-out 扁物体, 四列并排渲染并标注 r3:
  GT | base 单图(原生Hunyuan,喂正面1张) | base+多视角(喂4视角,OOD) | MV-LoRA(ours,喂4视角)
含一个强调厚度的侧视角。同时导出各 .glb。GPU0。
说明: 加 base单图 列是为公平对照 —— Hunyuan 原生即单图输入, 喂多视角属OOD;
      单图列才是原生基线, 用以证明"连原生单图也搞不定薄轴, 多视角LoRA修对了"。
out: /root/autodl-tmp/cv/abo/phase1/relscale_compare/{<id>_{gt,mono,base,lora}.glb, panel.png, relscale_compare.json}
"""
import os, sys, json, gc, numpy as np, torch, trimesh, pyrender
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
os.environ["PYOPENGL_PLATFORM"] = "egl"
from PIL import Image, ImageDraw
sys.path.insert(0, "./hy3dshape")
from hy3dshape.utils import get_config_from_file, instantiate_from_config
from hy3dshape.utils.mv_gen_eval_callback import MVGenEvalCallback
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline, retrieve_timesteps

CKPT = "/root/autodl-tmp/cv/Hunyuan3D-2.1-code/hy3dshape/output_folder/abo_mv_v1/ckpt/ckpt-step=00000750.ckpt"
VAL = "/root/autodl-tmp/cv/abo/dit_data/val"
OUT = "/root/autodl-tmp/cv/abo/phase1/relscale_compare"
os.makedirs(OUT, exist_ok=True)
N_SHOW = 5
RES = 420
SHOW_VIEWS = [(15, 35), (5, 90)]   # 斜视 + 侧视(强调厚度)


def look_at(cp, t=np.zeros(3), up=np.array([0, 1, 0.0])):
    f = t - cp; f /= np.linalg.norm(f); s = np.cross(f, up); s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[:3, 0] = s; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = cp; return M


def norm_mesh(m, scale=0.9):
    b = m.bounds; c = (b[0] + b[1]) / 2; s = (b[1] - b[0]).max()
    m = m.copy(); m.apply_translation(-c); m.apply_scale(2.0 * scale / max(s, 1e-6)); return m


def render_views(mesh, views=SHOW_VIEWS, res=RES):
    mesh = norm_mesh(mesh)
    tiles = []
    for elev, azim in views:
        sc = pyrender.Scene(bg_color=[1, 1, 1], ambient_light=[0.6, 0.6, 0.6])
        sc.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
        e, a = np.radians(elev), np.radians(azim)
        eye = 2.8 * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
        pose = look_at(eye)
        sc.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=pose)
        sc.add(pyrender.DirectionalLight(intensity=4.0), pose=pose)
        sc.add(pyrender.DirectionalLight(intensity=2.5), pose=look_at(2.8 * np.array([np.sin(a + 0.9), 0.8, np.cos(a + 0.9)])))
        r = pyrender.OffscreenRenderer(res, res); color, _ = r.render(sc); r.delete()
        tiles.append(color[..., :3])
    return np.concatenate(tiles, axis=0)


def obb_r3(m):
    e = sorted(m.bounding_box_oriented.primitive.extents, reverse=True)
    return e[2] / e[0]


def blank():
    return np.full((RES * len(SHOW_VIEWS), RES, 3), 240, np.uint8)


# ---- 选物体(用回调准备 mv 条件 + GT, 不需模型) ----
cb = MVGenEvalCallback(val_dir=VAL, glb_dir="/root/autodl-tmp/cv/abo/glb",
                       sample_csv="/root/autodl-tmp/cv/abo/sample_2000.csv",
                       n_objects=30, octree_resolution=256, seed=1234, image_size=518)
import csv
sample = {r["3dmodel_id"]: r for r in csv.DictReader(open("/root/autodl-tmp/cv/abo/sample_2000.csv"))}
cand = sorted(cb.objs, key=lambda o: o[2])[:N_SHOW]
print("selected (flattest):", [(m, round(r, 3)) for m, _, r in cand], flush=True)

rows = {m: {"id": m, "gt_r3": gr3} for m, _, gr3 in cand}
cols = {m: {} for m, _, _ in cand}   # 渲染列缓存
# GT 列 + 导出
for m, _, gr3 in cand:
    gt_mesh = MVGenEvalCallback._load_norm(os.path.join("/root/autodl-tmp/cv/abo/glb", sample[m]["path"]))
    gt_mesh.export(f"{OUT}/{m}_gt.glb")
    cols[m]["gt"] = render_views(gt_mesh)

# ================= 阶段A: base 单图(原生Hunyuan) =================
print("load base single-image pipeline...", flush=True)
mono_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("/root/autodl-tmp/cv/Hunyuan3D-2.1")
for m, _, gr3 in cand:
    try:
        front = Image.open(os.path.join(VAL, m, "render_mv", "000.png")).convert("RGBA")  # 正面1张(同多视角集里的一张)
        g = torch.Generator(device="cuda").manual_seed(1234)
        mesh = mono_pipe(image=front, generator=g, octree_resolution=256, enable_pbar=False)[0]
        r3 = obb_r3(mesh) if (mesh is not None and len(getattr(mesh, "vertices", [])) > 0) else None
        rows[m]["mono_r3"] = r3
        rows[m]["mono_err"] = abs(r3 - gr3) if r3 else None
        if mesh is not None and r3 is not None:
            mesh.export(f"{OUT}/{m}_mono.glb"); cols[m]["mono"] = render_views(mesh)
        else:
            cols[m]["mono"] = blank()
        print(f"[mono] {m} gt={gr3:.3f} mono={r3}", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); rows[m]["mono_r3"] = None; cols[m]["mono"] = blank()
        print("mono FAIL", m, repr(e)[:80], flush=True)
del mono_pipe; gc.collect(); torch.cuda.empty_cache()

# ================= 阶段B: base+多视角 / MV-LoRA =================
print("build MV model...", flush=True)
cfg = get_config_from_file("hy3dshape/configs/abo_dit_mv_train.yaml")
model = instantiate_from_config(cfg.model).cuda().eval()
model.pipeline.device = torch.device("cuda")
model.pipeline.dtype = model.dtype
model.pipeline.set_surface_extractor(None)
sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
lora_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
model.model.load_state_dict(lora_sd, strict=False)
print(f"loaded {sum(1 for k in lora_sd if 'lora' in k.lower())} lora tensors", flush=True)
model.cond_stage_model.disable_drop = True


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


for i, (m, mv, gr3) in enumerate(cand):
    with model.model.disable_adapter():
        mb = gen_mesh(mv, 1234 + i)
    ml = gen_mesh(mv, 1234 + i)
    r3b = obb_r3(mb) if mb is not None else None
    r3l = obb_r3(ml) if ml is not None else None
    rows[m]["base_r3"] = r3b; rows[m]["base_err"] = abs(r3b - gr3) if r3b else None
    rows[m]["lora_r3"] = r3l; rows[m]["lora_err"] = abs(r3l - gr3) if r3l else None
    if mb is not None: mb.export(f"{OUT}/{m}_base.glb")
    if ml is not None: ml.export(f"{OUT}/{m}_lora.glb")
    cols[m]["base"] = render_views(mb) if mb is not None else blank()
    cols[m]["lora"] = render_views(ml) if ml is not None else blank()
    print(f"[{i+1}/{len(cand)}] {m} gt={gr3:.3f} mono={rows[m].get('mono_r3')} base={r3b} lora={r3l}", flush=True)
    json.dump(list(rows.values()), open(f"{OUT}/relscale_compare.json", "w"), indent=2)

# ================= 合成 4 列 panel =================
def fmt(x): return f"{x:.3f}" if isinstance(x, (int, float)) else "FAIL"
W = RES * 4
header = Image.new("RGB", (W, 40), (255, 255, 255)); d = ImageDraw.Draw(header)
for k, lab, cx in [(0, "GT", 0), (1, "base single-image (native)", 1), (2, "base + MultiView (OOD)", 2), (3, "MV-LoRA (ours)", 3)]:
    d.text((cx * RES + 10, 14), lab, fill=(180, 0, 0) if k == 3 else (0, 0, 0))
blocks = [np.asarray(header)]
for m, _, gr3 in cand:
    cap = Image.new("RGB", (W, 26), (255, 255, 255)); dd = ImageDraw.Draw(cap)
    r = rows[m]
    dd.text((6, 6), f"{m}  GT r3={gr3:.3f}  |  mono(单图)={fmt(r.get('mono_r3'))}  |  base+MV={fmt(r.get('base_r3'))}  |  ours={fmt(r.get('lora_r3'))}", fill=(0, 0, 0))
    blocks.append(np.asarray(cap))
    blocks.append(np.concatenate([cols[m]["gt"], cols[m]["mono"], cols[m]["base"], cols[m]["lora"]], axis=1))
big = np.concatenate(blocks, axis=0)
Image.fromarray(big).save(f"{OUT}/panel.png")
print(f"saved {OUT}/panel.png ({big.shape[1]}x{big.shape[0]})", flush=True)
print("DONE", flush=True)
