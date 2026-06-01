"""
扩样本: 再给约25个物体的GT形状上色(跨类别, 含非对称物体), 追加到 tex_eval_gt/(复用已有5个)。
跳过已上色的 + 损坏glb。GPU2。
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PYOPENGL_PLATFORM"] = "egl"
import sys, csv, time
sys.path.insert(0, "./hy3dpaint")
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
try:
    from torchvision_fix import apply_fix
    apply_fix()
except Exception:
    pass

ROOT = "/root/autodl-tmp/cv/abo"
GLB = ROOT + "/glb"
OUT = ROOT + "/phase1/tex_eval_gt"
os.makedirs(OUT, exist_ok=True)
gt = {r["3dmodel_id"]: r for r in csv.DictReader(open(ROOT + "/sample_2000.csv"))}
ph = {r["3dmodel_id"]: r for r in csv.DictReader(open(ROOT + "/scale_dataset_clean.csv"))}
DONE = {"B07B4MR6YG", "B072LXZ641", "B076VF4KRN", "B07RVBMJB8", "B07BMTXRR1"}
# 含非对称(CABINET/DRESSER/SOFA/DESK/HEADBOARD/ELECTRIC_FAN)+对称/扁(RUG/PILLOW/WALL_ART/OTTOMAN/TABLE/LAMP/CHAIR)
CATS = ["CHAIR", "SOFA", "CABINET", "DRESSER", "DESK", "LAMP", "TABLE",
        "RUG", "PILLOW", "WALL_ART", "OTTOMAN", "HEADBOARD"]
PER = 3

picks = []
for c in CATS:
    cnt = 0
    for m, r in gt.items():
        if cnt >= PER:
            break
        if r["category"] == c and m not in DONE and m in ph and \
           os.path.exists(os.path.join(GLB, r["path"])) and os.path.exists(ph[m]["image"]) and \
           not os.path.exists(f"{OUT}/{m}.glb"):
            picks.append(m)
            cnt += 1
print(f"picks {len(picks)}:", [(m, gt[m]['category']) for m in picks], flush=True)

conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
conf.multiview_pretrained_path = "/root/autodl-tmp/cv/Hunyuan3D-2.1"
conf.realesrgan_ckpt_path = "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
conf.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
conf.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"
paint = Hunyuan3DPaintPipeline(conf)
print("paint loaded", flush=True)

ok = 0
for m in picks:
    try:
        t = time.time()
        out = f"{OUT}/{m}.obj"
        paint(mesh_path=os.path.join(GLB, gt[m]["path"]), image_path=ph[m]["image"], output_mesh_path=out)
        ok += 1
        print(f"OK {m} {gt[m]['category']} ({time.time()-t:.0f}s)", flush=True)
    except Exception as e:
        print(f"FAIL {m} {gt[m]['category']} {repr(e)[:70]}", flush=True)
print(f"DONE ok={ok}/{len(picks)}", flush=True)
