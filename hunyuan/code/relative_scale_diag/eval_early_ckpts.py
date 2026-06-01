import os, sys, csv, glob, json, numpy as np, torch, trimesh
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HY3DGEN_MODELS"] = "/root/autodl-tmp/cv"
sys.path.insert(0, "./hy3dshape")
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from PIL import Image
from peft import LoraConfig, get_peft_model

CKPT_DIR = "/root/autodl-tmp/cv/Hunyuan3D-2.1-code/hy3dshape/output_folder/abo_lora_overnight/ckpt"
STEPS = [1000, 2000, 3000, 5000, 37000]   # early region (dense) + reproduce known negative
GLB = "/root/autodl-tmp/cv/abo/glb"
VAL = "/root/autodl-tmp/cv/abo/dit_data/val"
N = 16
SEED0 = 1234
OUT = "/root/autodl-tmp/cv/Hunyuan3D-2.1-code/eval_early_ckpts.json"
sample = {r["3dmodel_id"]: r for r in csv.DictReader(open("/root/autodl-tmp/cv/abo/sample_2000.csv"))}


def load_concat(p):
    sc = trimesh.load(p, force="scene")
    return trimesh.util.concatenate([g for g in sc.geometry.values()])


def obb(m):
    return sorted(m.bounding_box_oriented.primitive.extents, reverse=True)


def ratios(d):
    return d[1] / d[0], d[2] / d[0]


vmids = [os.path.basename(d) for d in glob.glob(VAL + "/*")]
picks = []
for m in vmids:
    if m in sample and os.path.exists(os.path.join(GLB, sample[m]["path"])):
        picks.append(m)
    if len(picks) >= N:
        break
print("eval objects:", len(picks), flush=True)

pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("/root/autodl-tmp/cv/Hunyuan3D-2.1")

gt_r = {}
for m in picks:
    try:
        gt_r[m] = ratios(obb(load_concat(os.path.join(GLB, sample[m]["path"]))))
    except Exception as e:
        print("gt fail", m, repr(e)[:60], flush=True)
picks = [m for m in picks if m in gt_r]
print("usable picks:", len(picks), flush=True)


def gen_obb(m):
    img = Image.open(os.path.join(VAL, m, "render_cond", "000.png")).convert("RGBA")
    g = torch.Generator(device="cuda").manual_seed(SEED0 + picks.index(m))
    out = pipe(image=img, generator=g, enable_pbar=False)
    if not out or out[0] is None:
        return None
    mesh = out[0]
    if getattr(mesh, "vertices", None) is None or len(mesh.vertices) == 0:
        return None
    return obb(mesh)


def run(tag):
    errs = []
    nsucc = 0
    for m in picks:
        try:
            ob = gen_obb(m)
            if ob is None:
                print(tag, "no-mesh", m, flush=True)
                continue
            pr = ratios(ob)
            gr = gt_r[m]
            errs.append((abs(gr[0] - pr[0]) + abs(gr[1] - pr[1])) / 2)
            nsucc += 1
        except Exception as e:
            print(tag, "gen fail", m, repr(e)[:80], flush=True)
    arr = np.array(errs) if errs else np.array([np.nan])
    med, mn = float(np.nanmedian(arr)), float(np.nanmean(arr))
    print(f"[{tag}] succ={nsucc}/{len(picks)} aspect-err median={med:.3f} mean={mn:.3f}", flush=True)
    return {"tag": tag, "succ": nsucc, "n": len(picks), "median": med, "mean": mn}


results = []
print("=== BASE (stock DiT) ===", flush=True)
results.append(run("BASE"))
json.dump(results, open(OUT, "w"), indent=2)

lc = LoraConfig(r=16, lora_alpha=16, target_modules=["to_q", "to_k", "to_v", "out_proj"])
pipe.model = get_peft_model(pipe.model, lc)
pipe.model = pipe.model.to("cuda")
pipe.model.eval()

for step in STEPS:
    ckpt = os.path.join(CKPT_DIR, f"ckpt-step={step:08d}.ckpt")
    if not os.path.exists(ckpt):
        print("missing", ckpt, flush=True)
        continue
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    lora_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    pipe.model.load_state_dict(lora_sd, strict=False)
    nlora = sum(1 for k in lora_sd if "lora" in k.lower())
    print(f"=== LoRA step {step} (loaded {nlora} lora tensors) ===", flush=True)
    results.append(run(f"LoRA-{step}"))
    json.dump(results, open(OUT, "w"), indent=2)

print("\n==== SUMMARY ====", flush=True)
for r in results:
    print(f"{r['tag']:>12}: succ {r['succ']}/{r['n']}  median {r['median']:.3f}  mean {r['mean']:.3f}", flush=True)
