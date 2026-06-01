"""
纹理质量量化(标准指标版): painted(GT形状+Hunyuan纹理) vs GT(GT形状+GT纹理), 同形状同姿态逐视角配对。
标准指标(不自创):
  配对: LPIPS(主, alexnet) / PSNR / SSIM / CLIP-I(CLIP图像特征余弦)
  分布: CMMD(CLIP-MMD, 小样本稳, Jayasumana2024; 正面集 vs GT正面集, 背面同理)
正面=输入可见, 背面=不可见幻想; 并按对称性(GT正背CLIP差异)分组。GPU2。
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PYOPENGL_PLATFORM"] = "egl"
import csv, json, glob, numpy as np, torch, trimesh, pyrender, lpips, open_clip
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

ROOT = "/root/autodl-tmp/cv/abo"
GLB = ROOT + "/glb"
D = ROOT + "/phase1/tex_eval_gt"
gt = {r["3dmodel_id"]: r for r in csv.DictReader(open(ROOT + "/sample_2000.csv"))}
dev = "cuda"

lpips_fn = lpips.LPIPS(net="alex").to(dev).eval()
clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
clip_model = clip_model.to(dev).eval()
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)


def to_t(rgb):  # uint8 HxWx3 -> [1,3,H,W] in [0,1]
    return torch.from_numpy(np.ascontiguousarray(rgb)).float().permute(2, 0, 1)[None].to(dev) / 255.0


@torch.no_grad()
def lpips_d(a, b):
    x = to_t(a) * 2 - 1
    y = to_t(b) * 2 - 1
    return float(lpips_fn(torch.nn.functional.interpolate(x, 256), torch.nn.functional.interpolate(y, 256)))


@torch.no_grad()
def clip_feat(rgb):
    x = torch.nn.functional.interpolate(to_t(rgb), 224)
    x = (x - CLIP_MEAN) / CLIP_STD
    f = clip_model.encode_image(x)
    return f[0]


def clip_i(a, b):
    fa, fb = clip_feat(a), clip_feat(b)
    return float(torch.cosine_similarity(fa, fb, dim=0))


def cmmd(X, Y, sigma=10.0, scale=1000.0):  # X,Y: [n,d] CLIP feats (official CMMD)
    x = torch.stack(X); y = torch.stack(Y)
    g = 1.0 / (2 * sigma ** 2)
    def k(a, b):
        d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return torch.exp(-g * d2)
    return float(scale * (k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()))


# ---- 渲染(同 tex_eval_v2) ----
def norm_T(o):
    b = o.bounds; c = (b[0] + b[1]) / 2; s = 2.0 / max((b[1] - b[0]).max(), 1e-6)
    T = np.eye(4); T[:3, :3] *= s; T[:3, 3] = -c * s; return T


def Ry(deg):
    a = np.radians(deg); R = np.eye(4)
    R[0, 0] = np.cos(a); R[0, 2] = np.sin(a); R[2, 0] = -np.sin(a); R[2, 2] = np.cos(a); return R


def look_at(cp, t=np.zeros(3), up=np.array([0, 1, 0.0])):
    f = t - cp; f /= np.linalg.norm(f); s = np.cross(f, up); s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[:3, 0] = s; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = cp; return M


CAM = look_at(np.array([0, 2.6 * np.sin(np.radians(12)), 2.6 * np.cos(np.radians(12))]))


def add_obj(sc, o, W):
    if isinstance(o, trimesh.Scene):
        for n, g in o.geometry.items():
            try:
                L = o.graph.get(n)[0]
            except Exception:
                L = np.eye(4)
            try:
                sc.add(pyrender.Mesh.from_trimesh(g, smooth=False), pose=W @ L)
            except Exception:
                pass
    else:
        sc.add(pyrender.Mesh.from_trimesh(o, smooth=False), pose=W)


def render(o, N, az, res=384):
    sc = pyrender.Scene(bg_color=[1, 1, 1], ambient_light=[0.6, 0.6, 0.6])
    add_obj(sc, o, Ry(az) @ N)
    sc.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=CAM)
    sc.add(pyrender.DirectionalLight(intensity=3.5), pose=CAM)
    r = pyrender.OffscreenRenderer(res, res); color, _ = r.render(sc); r.delete()
    return color[..., :3]


def ucrop(a, b):
    m = ((a < 245).any(2)) | ((b < 245).any(2))
    if m.sum() < 50:
        return a, b
    ys, xs = np.where(m)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], b[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def prep(a, b):
    g, t = ucrop(a, b)
    g = np.asarray(Image.fromarray(np.ascontiguousarray(g)).resize((256, 256)))
    t = np.asarray(Image.fromarray(np.ascontiguousarray(t)).resize((256, 256)))
    return g, t


AZ = [0, 45, 90, 135, 180, 225, 270, 315]
front_az, back_az = {0, 45, 315}, {135, 180, 225}
results = []
clip_painted_front, clip_gt_front, clip_painted_back, clip_gt_back = [], [], [], []

for p in sorted(glob.glob(D + "/*.glb")):
    mid = os.path.splitext(os.path.basename(p))[0]
    if mid not in gt:
        continue
    try:
        painted = trimesh.load(p, process=False)
        gtm = trimesh.load(os.path.join(GLB, gt[mid]["path"]), process=False)
        Np, Ng = norm_T(painted), norm_T(gtm)
        per = []
        gt_renders = {}
        for az in AZ:
            gi = render(painted, Np, az)
            ti = render(gtm, Ng, az)
            g, t = prep(gi, ti)
            per.append({"az": az, "psnr": float(psnr_fn(t, g, data_range=255)),
                        "ssim": float(ssim_fn(t, g, channel_axis=2, data_range=255)),
                        "lpips": lpips_d(g, t), "clip_i": clip_i(g, t)})
            gt_renders[az] = t
            cf_p, cf_t = clip_feat(g), clip_feat(t)
            if az in front_az:
                clip_painted_front.append(cf_p); clip_gt_front.append(cf_t)
            if az in back_az:
                clip_painted_back.append(cf_p); clip_gt_back.append(cf_t)
        gt_fb = 1 - clip_i(gt_renders[0], gt_renders[180])  # 对称性: GT正背差异
        results.append({"id": mid, "cat": gt[mid]["category"], "gt_fb_div": gt_fb, "per": per})
        f = per[0]; bk = next(x for x in per if x["az"] == 180)
        print(f"{mid} {gt[mid]['category'][:11]:11s} sym_div={gt_fb:.3f} | 正面 LPIPS={f['lpips']:.3f} PSNR={f['psnr']:.1f} SSIM={f['ssim']:.3f} CLIPI={f['clip_i']:.3f}"
              f" || 背面 LPIPS={bk['lpips']:.3f} PSNR={bk['psnr']:.1f} SSIM={bk['ssim']:.3f} CLIPI={bk['clip_i']:.3f}", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print("FAIL", mid, repr(e)[:70], flush=True)
    json.dump(results, open(D + "/tex_eval_std.json", "w"), indent=2)


def summ(rs, label):
    print(f"\n-- {label} (n={len(rs)}) --", flush=True)
    for k in ["lpips", "psnr", "ssim", "clip_i"]:
        fv = [v[k] for r in rs for v in r["per"] if v["az"] in front_az]
        bv = [v[k] for r in rs for v in r["per"] if v["az"] in back_az]
        print(f"  {k:7s}: 正面={np.median(fv):.3f}  背面={np.median(bv):.3f}", flush=True)


print("\n==== 标准指标: 正面(可见) vs 背面(幻想) ====", flush=True)
summ(results, "ALL")
divs = sorted(r["gt_fb_div"] for r in results)
thr = divs[len(divs) // 2] if divs else 0.1
summ([r for r in results if r["gt_fb_div"] >= thr], "非对称物体(背面幻想最有意义)")
summ([r for r in results if r["gt_fb_div"] < thr], "对称/扁物体(背面≈正面)")
print(f"\n(对称性阈值 sym_div={thr:.3f})", flush=True)
print(f"\n==== CMMD(CLIP-MMD, 越低越接近GT分布) ====", flush=True)
print(f"  正面集: {cmmd(clip_painted_front, clip_gt_front):.2f}   背面集: {cmmd(clip_painted_back, clip_gt_back):.2f}", flush=True)
print("DONE", flush=True)
