"""
为多视角LoRA微调准备数据: 给每个训练物体的GT mesh渲4个视角(覆盖能看到厚度的角度), 存 render_mv/{000-003}.png (RGBA)。
4视角=front/side/back-ish/top, 保证至少一个能观测到薄轴厚度。跳过损坏glb。GPU2(EGL渲染)。
"""
import os
os.environ["PYOPENGL_PLATFORM"] = "egl"
import glob, numpy as np, trimesh, pyrender
from PIL import Image

TRAIN = "/root/autodl-tmp/cv/abo/dit_data/train"
GLB = "/root/autodl-tmp/cv/abo/glb"
VIEWS = [(15, 0), (15, 90), (20, 200), (75, 30)]  # (elev,azim): 正/侧/后偏/俯


def load_concat(p):
    sc = trimesh.load(p, process=False)
    if isinstance(sc, trimesh.Scene):
        return trimesh.util.concatenate([g for g in sc.geometry.values()])
    return sc


def normalize_mesh(m, scale=0.9):
    b = m.bounds
    c = (b[0] + b[1]) / 2
    s = (b[1] - b[0]).max()
    m.apply_translation(-c)
    m.apply_scale(2.0 * scale / max(s, 1e-6))
    return m


def look_at(cp, t=np.zeros(3), up=np.array([0, 1, 0.0])):
    f = t - cp; f /= np.linalg.norm(f); s = np.cross(f, up); s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[:3, 0] = s; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = cp; return M


def render_rgba(m, elev, azim, dist=2.8, res=512):
    sc = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.5, 0.5, 0.5])
    sc.add(pyrender.Mesh.from_trimesh(m, smooth=False))
    e, a = np.radians(elev), np.radians(azim)
    eye = dist * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    pose = look_at(eye)
    sc.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=pose)
    sc.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=4.0), pose=pose)
    r = pyrender.OffscreenRenderer(res, res)
    color, depth = r.render(sc, flags=pyrender.RenderFlags.RGBA)
    r.delete()
    alpha = (depth > 0).astype(np.uint8) * 255
    return Image.fromarray(np.dstack([color[..., :3], alpha]), "RGBA")


ids = sorted(os.path.basename(d) for d in glob.glob(TRAIN + "/*"))
ok = fail = skip = 0
for i, mid in enumerate(ids):
    outdir = os.path.join(TRAIN, mid, "render_mv")
    if os.path.exists(os.path.join(outdir, "003.png")):
        skip += 1
        continue
    cand = glob.glob(os.path.join(GLB, "*", mid + ".glb"))
    if not cand:
        fail += 1
        continue
    try:
        m = normalize_mesh(load_concat(cand[0]))
        os.makedirs(outdir, exist_ok=True)
        for vi, (e, a) in enumerate(VIEWS):
            render_rgba(m, e, a).save(os.path.join(outdir, f"{vi:03d}.png"))
        ok += 1
    except Exception as ex:
        fail += 1
        print("FAIL", mid, repr(ex)[:60], flush=True)
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{len(ids)} ok={ok} fail={fail} skip={skip}", flush=True)
print(f"DONE ok={ok} fail={fail} skip={skip}", flush=True)
