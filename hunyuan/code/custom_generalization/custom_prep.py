"""
自制数据集 → MV 训练格式预处理。每物体:
  - 渲 4 训练视角 [15/0,15/90,20/200,75/30] (RGBA) → render_mv/{000-003}.png  (同 mv_render_data.py)
  - 采 15万表面点+法向 → geo_data/<id>_surface.npz {random_surface[N,6], sharp_surface[32,6]}  (同 abo_dit_prep.py)
80 训 / 20 留出 (seed42)。输出 /root/autodl-tmp/custom_dit_data/{train,val}/<id>/。GPU(EGL渲染)。
"""
import os
os.environ["PYOPENGL_PLATFORM"] = "egl"
import glob, json, random, numpy as np, trimesh, pyrender
from PIL import Image

DATA = "/root/autodl-tmp/custom_unzip"
OUT = "/root/autodl-tmp/custom_dit_data"
VIEWS = [(15, 0), (15, 90), (20, 200), (75, 30)]
SPLIT_JSON = "/root/autodl-tmp/custom_split.json"


def look_at(cp, t=np.zeros(3), up=np.array([0, 1, 0.0])):
    f = t - cp; f /= np.linalg.norm(f); s = np.cross(f, up); s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[:3, 0] = s; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = cp; return M


def load_concat(p):
    sc = trimesh.load(p, process=False)
    return trimesh.util.concatenate([g for g in sc.geometry.values()]) if isinstance(sc, trimesh.Scene) else sc


def normalize_mesh(m, scale=0.9):
    b = m.bounds; c = (b[0] + b[1]) / 2; s = (b[1] - b[0]).max()
    m.apply_translation(-c); m.apply_scale(2.0 * scale / max(s, 1e-6)); return m


def render_rgba(m, elev, azim, dist=2.8, res=512):
    sc = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.5, 0.5, 0.5])
    sc.add(pyrender.Mesh.from_trimesh(m, smooth=False))
    e, a = np.radians(elev), np.radians(azim)
    eye = dist * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    pose = look_at(eye)
    sc.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=pose)
    sc.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=4.0), pose=pose)
    r = pyrender.OffscreenRenderer(res, res); color, depth = r.render(sc, flags=pyrender.RenderFlags.RGBA); r.delete()
    alpha = (depth > 0).astype(np.uint8) * 255
    return Image.fromarray(np.dstack([color[..., :3], alpha]), "RGBA")


def surface_npz(m, n=150000):
    pts, fidx = m.sample(n, return_index=True)
    nrm = m.face_normals[fidx]
    rs = np.concatenate([pts, nrm], axis=1).astype(np.float32)
    return rs, rs[:32].copy()


glbs = sorted(glob.glob(DATA + "/**/model/*.glb", recursive=True))
ids = [os.path.splitext(os.path.basename(g))[0] for g in glbs]
gmap = dict(zip(ids, glbs))
rng = random.Random(42)
order = ids[:]; rng.shuffle(order)
val_ids = set(order[:20]); train_ids = set(order[20:])
json.dump({"train": sorted(train_ids), "val": sorted(val_ids)}, open(SPLIT_JSON, "w"), indent=2)
print(f"split: {len(train_ids)} train / {len(val_ids)} val -> {SPLIT_JSON}", flush=True)

ok = fail = skip = 0
for mid in ids:
    split = "val" if mid in val_ids else "train"
    d = os.path.join(OUT, split, mid)
    if os.path.exists(os.path.join(d, "render_mv", "003.png")) and os.path.exists(os.path.join(d, "geo_data", f"{mid}_surface.npz")):
        skip += 1
        continue
    try:
        m = normalize_mesh(load_concat(gmap[mid]))
        os.makedirs(os.path.join(d, "render_mv"), exist_ok=True)
        os.makedirs(os.path.join(d, "geo_data"), exist_ok=True)
        for vi, (e, a) in enumerate(VIEWS):
            render_rgba(m, e, a).save(os.path.join(d, "render_mv", f"{vi:03d}.png"))
        rs, ss = surface_npz(m)
        np.savez(os.path.join(d, "geo_data", f"{mid}_surface.npz"), random_surface=rs, sharp_surface=ss)
        ok += 1
        if ok % 20 == 0:
            print(f"  prepped {ok} (skip {skip} fail {fail})", flush=True)
    except Exception as ex:
        fail += 1
        print("FAIL", mid, repr(ex)[:70], flush=True)
print(f"DONE ok={ok} skip={skip} fail={fail}", flush=True)
