#!/bin/sh
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT" || exit 1
PY=.venv/bin/python
export PYTORCH_ENABLE_MPS_FALLBACK=1
GT=data/dog/data_image/dog_ground-truth/dog_ground-truth.ply
IMG=data/dog/data_image/Dog_RGB
set -e
echo "=== 1) VGGT 推理: 冻结 ==="
$PY src/run_vggt_lora.py --image_dir $IMG --out outputs/dog/vggt/pred_dog_frozen.npz --num_views 4
echo "=== 2) VGGT 推理: 训练后(载 Co3D adapter) ==="
$PY src/run_vggt_lora.py --image_dir $IMG --out outputs/dog/vggt/pred_dog_trained.npz --num_views 4 --adapter outputs/lora_run_real
echo "=== 3) TSDF mesh ==="
$PY src/make_mesh_tsdf.py --vggt outputs/dog/vggt/pred_dog_frozen.npz  --out_dir outputs/dog/mesh_dog_frozen  >/dev/null 2>&1
$PY src/make_mesh_tsdf.py --vggt outputs/dog/vggt/pred_dog_trained.npz --out_dir outputs/dog/mesh_dog_trained >/dev/null 2>&1
echo "=== 4) 渲染 ==="
$PY src/render_views.py --in outputs/dog/mesh_dog_frozen/mesh.ply  --out outputs/dog/mesh_dog_frozen/render.png  --kind mesh >/dev/null 2>&1
$PY src/render_views.py --in outputs/dog/mesh_dog_trained/mesh.ply --out outputs/dog/mesh_dog_trained/render.png --kind mesh >/dev/null 2>&1
echo "=== 5) Chamfer (vs Dog GT mesh) ==="
$PY src/eval_geometry.py --pred outputs/dog/mesh_dog_frozen/mesh.ply  --gt $GT --out_dir outputs/dog/eval/dog_frozen  --align both 2>/dev/null | grep -E "fitness|chamfer|scale_factor|scale_err" | sed 's/^/[frozen] /'
$PY src/eval_geometry.py --pred outputs/dog/mesh_dog_trained/mesh.ply --gt $GT --out_dir outputs/dog/eval/dog_trained --align both 2>/dev/null | grep -E "fitness|chamfer|scale_factor|scale_err" | sed 's/^/[trained] /'
echo "=== 6) 合并对比图 ==="
$PY - <<'PYEOF'
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.image as mpimg, json
fig,ax=plt.subplots(2,1,figsize=(13,7))
for a,(tag,name) in zip(ax,[("frozen","冻结 VGGT"),("trained","训练后 LoRA")]):
    a.imshow(mpimg.imread(f"outputs/dog/mesh_dog_{tag}/render.png")); a.axis("off")
    m=json.load(open(f"outputs/dog/eval/dog_{tag}/metrics.json"))
    a.set_title(f"{name}  Chamfer={m['sim_chamfer_L1']:.3f}  F@0.05={m['sim_F@0.05']:.3f}",fontsize=12)
fig.suptitle("Dog 4视角重建: 冻结 vs 训练后 (TSDF mesh, vs GT)",y=0.99)
fig.tight_layout(); fig.savefig("outputs/dog/dog_recon_compare.png",dpi=120)
print("saved outputs/dog/dog_recon_compare.png")
PYEOF
echo "=== DONE ==="
