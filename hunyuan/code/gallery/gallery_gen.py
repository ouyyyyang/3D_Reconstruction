"""
3D 模型结果 gallery + 绝对尺度可视化。GPU0。
对若干 ABO 物体(有 GT glb + 真实照片 + GT 尺寸):
  阶段1: 真实照片 -> shapegen 重建网格(.glb) + 预测绝对尺寸(冻结DINOv2+Head) + 几何多视角渲染
  阶段2: 对重建网格 Paint 上色 -> 带纹理网格 + 纹理多视角渲染
合成 gallery: 每行 [输入图 | 几何视角 | 纹理视角] + 标题(类别/预测尺寸 vs GT)。
out: /root/autodl-tmp/cv/abo/phase1/gallery/{<id>.glb, <id>_tex.glb, gallery.png, gallery.json}
"""
import os, sys, csv, json, time, numpy as np, torch
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PYOPENGL_PLATFORM"] = "egl"
import trimesh, pyrender
from PIL import Image, ImageDraw
import torch.nn as nn
import torchvision.transforms as T
sys.path.insert(0, "./hy3dshape")
sys.path.insert(0, "./hy3dpaint")
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from hy3dshape.rembg import BackgroundRemover

ROOT = "/root/autodl-tmp/cv/abo"
GLB = ROOT + "/glb"
OUT = ROOT + "/phase1/gallery"
os.makedirs(OUT, exist_ok=True)
HEAD_CKPT = "/root/autodl-tmp/cv/scale_module/runs/hy_B_frozen/best.pt"
RES = 384
VIEWS = [(20, 25), (20, 115), (20, 205), (25, 295)]   # turntable 4 视角(略抬高更显3D)
# 选体量饱满的3D家具(单视角重建成功率高);避开 LAMP/TABLE/VASE 等薄/对称物(单视角易塌成billboard)
WANT = ["CHAIR", "SOFA", "OTTOMAN", "STOOL_SEATING", "BED", "DRESSER"]
DO_PAINT = True


# ---------- 渲染 ----------
def look_at(cp, t=np.zeros(3), up=np.array([0, 1, 0.0])):
    f = t - cp; f /= np.linalg.norm(f); s = np.cross(f, up); s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[:3, 0] = s; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = cp; return M


def norm_mesh(m, scale=0.9):
    b = m.bounds; c = (b[0] + b[1]) / 2; s = (b[1] - b[0]).max()
    m = m.copy(); m.apply_translation(-c); m.apply_scale(2.0 * scale / max(s, 1e-6)); return m


def add_obj(sc, o, pose):
    if isinstance(o, trimesh.Scene):
        for n, g in o.geometry.items():
            try:
                L = o.graph.get(n)[0]
            except Exception:
                L = np.eye(4)
            try:
                sc.add(pyrender.Mesh.from_trimesh(g, smooth=False), pose=pose @ L)
            except Exception:
                pass
    else:
        sc.add(pyrender.Mesh.from_trimesh(o, smooth=False), pose=pose)


def render_row(mesh, res=RES, views=VIEWS):
    mesh = norm_mesh(mesh)
    tiles = []
    for elev, azim in views:
        sc = pyrender.Scene(bg_color=[1, 1, 1], ambient_light=[0.75, 0.75, 0.75])
        add_obj(sc, mesh, np.eye(4))
        e, a = np.radians(elev), np.radians(azim)
        eye = 2.8 * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
        pose = look_at(eye)
        sc.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=pose)
        sc.add(pyrender.DirectionalLight(intensity=4.0), pose=pose)
        # 补一盏从上方斜照的 fill light, 减轻无纹理网格背光面发黑
        fill = look_at(2.8 * np.array([np.sin(a + 0.9), 0.8, np.cos(a + 0.9)]))
        sc.add(pyrender.DirectionalLight(intensity=2.5), pose=fill)
        r = pyrender.OffscreenRenderer(res, res); color, _ = r.render(sc); r.delete()
        tiles.append(color[..., :3])
    return np.concatenate(tiles, axis=1)


def load_img_tile(path, res=RES):
    im = Image.open(path).convert("RGB").resize((res, res))
    return np.asarray(im)


# ---------- 绝对尺度 Head ----------
class Head(nn.Module):
    def __init__(s, d=1024):
        super().__init__(); s.net = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 1))
    def forward(s, x): return s.net(x).squeeze(-1)


# ---------- 选物体 ----------
gt = {r["3dmodel_id"]: r for r in csv.DictReader(open(ROOT + "/sample_2000.csv"))}
ph = {r["3dmodel_id"]: r for r in csv.DictReader(open(ROOT + "/scale_dataset_clean.csv"))}
picks = []
for c in WANT:
    for m in gt:
        if gt[m]["category"] == c and m in ph and \
           os.path.exists(os.path.join(GLB, gt[m]["path"])) and os.path.exists(ph[m]["image"]):
            picks.append(m); break
print("picks:", [(m, gt[m]["category"]) for m in picks], flush=True)

# ---------- 阶段1: shapegen + 尺寸 + 几何渲染 ----------
print("load shapegen...", flush=True)
shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("/root/autodl-tmp/cv/Hunyuan3D-2.1")
enc = shape.conditioner.main_image_encoder
head = Head(1024).cuda().eval()
head.load_state_dict(torch.load(HEAD_CKPT, map_location="cuda")["head"])
tf = T.Compose([T.Resize(294), T.CenterCrop(294), T.ToTensor()])
rembg = BackgroundRemover()

recs = {}
for m in picks:
    try:
        t = time.time()
        img = Image.open(ph[m]["image"]).convert("RGB")
        # 预测绝对尺寸
        with torch.no_grad():
            x = tf(img).unsqueeze(0).cuda()
            feat = enc(x, value_range=(0, 1))[:, 0].float()
            pred_m = float(torch.exp(head(feat)))
        gt_m = float(ph[m]["max_dim_m"])
        # shapegen —— 预处理同 char_relative(已验证): RGB 载入 -> rembg 抠图得正确 alpha
        rgba = rembg(img.copy())   # img 为 RGB; rembg 返回带前景 alpha 的 RGBA
        mesh = shape(image=rgba, octree_resolution=256)[0]
        mesh.export(f"{OUT}/{m}.glb")
        geom = render_row(mesh)
        recs[m] = {"cat": gt[m]["category"], "pred_m": pred_m, "gt_m": gt_m,
                   "rel": abs(pred_m - gt_m) / gt_m, "img": ph[m]["image"], "geom": geom}
        print(f"OK shape {m} {gt[m]['category']} pred={pred_m:.3f}m gt={gt_m:.3f}m ({time.time()-t:.0f}s)", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print("shape FAIL", m, repr(e)[:100], flush=True)
    json.dump({k: {kk: vv for kk, vv in v.items() if kk != "geom"} for k, v in recs.items()},
              open(f"{OUT}/gallery.json", "w"), indent=2)

# 释放 shapegen 显存
del shape, enc, head
torch.cuda.empty_cache()

# ---------- 阶段2: Paint 上色 + 纹理渲染 ----------
tex_rows = {}
if DO_PAINT:
    try:
        from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
        try:
            from torchvision_fix import apply_fix; apply_fix()
        except Exception:
            pass
        conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
        conf.multiview_pretrained_path = "/root/autodl-tmp/cv/Hunyuan3D-2.1"
        conf.realesrgan_ckpt_path = "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
        conf.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
        conf.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"
        paint = Hunyuan3DPaintPipeline(conf)
        print("paint loaded", flush=True)
        for m in list(recs.keys()):
            try:
                t = time.time()
                outp = f"{OUT}/{m}_tex.obj"
                paint(mesh_path=f"{OUT}/{m}.glb", image_path=recs[m]["img"], output_mesh_path=outp)
                texglb = outp.replace(".obj", ".glb")
                tex_mesh = trimesh.load(texglb if os.path.exists(texglb) else outp, process=False)
                tex_rows[m] = render_row(tex_mesh)
                print(f"OK paint {m} ({time.time()-t:.0f}s)", flush=True)
            except Exception as e:
                import traceback; traceback.print_exc(); print("paint FAIL", m, repr(e)[:100], flush=True)
    except Exception as e:
        print("paint pipeline load FAIL:", repr(e)[:150], flush=True)

# ---------- 合成 gallery ----------
order = [m for m in picks if m in recs]
if order:
    rows_img = []
    for m in order:
        r = recs[m]
        tile_in = load_img_tile(r["img"])
        parts = [tile_in, r["geom"]]
        if m in tex_rows:
            parts.append(tex_rows[m])
        row = np.concatenate(parts, axis=1)
        # 标题条
        cap = Image.new("RGB", (row.shape[1], 30), (255, 255, 255))
        d = ImageDraw.Draw(cap)
        d.text((6, 8), f"{r['cat']}  |  pred size {r['pred_m']:.2f} m  (GT {r['gt_m']:.2f} m, err {r['rel']*100:.0f}%)"
                       f"   |  [input | reconstructed geometry{' | textured' if m in tex_rows else ''}]", fill=(0, 0, 0))
        rows_img.append(np.asarray(cap)); rows_img.append(row)
    big = np.concatenate(rows_img, axis=0)
    Image.fromarray(big).save(f"{OUT}/gallery.png")
    print(f"saved {OUT}/gallery.png ({big.shape[1]}x{big.shape[0]})", flush=True)
print("DONE", flush=True)
