"""
给 GT 形状上色: Paint(mesh=GT glb, image=真实照片) → "GT形状+Hunyuan纹理"。
后续与 "GT形状+GT纹理" 同形状同姿态逐视角比 → 纯隔离纹理质量(正面可见 vs 背面幻想)。
6个代表类别物体(有GT glb+真实照片)。GPU2。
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
WANT = ["CHAIR", "SOFA", "RUG", "LAMP", "TABLE", "PILLOW"]

picks = []
for c in WANT:
    for m in gt:
        if gt[m]["category"] == c and m in ph and \
           os.path.exists(os.path.join(GLB, gt[m]["path"])) and os.path.exists(ph[m]["image"]):
            picks.append(m)
            break
print("picks:", [(m, gt[m]["category"]) for m in picks], flush=True)

conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
conf.multiview_pretrained_path = "/root/autodl-tmp/cv/Hunyuan3D-2.1"
conf.realesrgan_ckpt_path = "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
conf.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
conf.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"
paint = Hunyuan3DPaintPipeline(conf)
print("paint loaded", flush=True)

for m in picks:
    try:
        t = time.time()
        out = f"{OUT}/{m}.obj"
        paint(mesh_path=os.path.join(GLB, gt[m]["path"]), image_path=ph[m]["image"], output_mesh_path=out)
        print(f"OK {m} {gt[m]['category']} ({time.time()-t:.0f}s) -> {out.replace('.obj', '.glb')}", flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(m, "FAIL", repr(e)[:120], flush=True)
print("DONE", flush=True)
