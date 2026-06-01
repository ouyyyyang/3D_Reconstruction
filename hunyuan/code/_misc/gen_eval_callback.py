"""
在训练过程中做"生成式评估"的回调：每 N 个优化步，用当前 LoRA 权重生成若干固定 val 物体的 mesh，
统计 (1) 生成成功率(没崩) (2) 比例误差中位数(aspect-ratio err)。

这是上一夜训练翻车的核心教训——FM loss 全程 flat，看不出模型在崩，必须用生成结果做早停/选 ckpt 的依据。
通过 config 的 callbacks 段挂载，不改 main.py。
"""
import os
import csv
import glob
import numpy as np
import torch
import trimesh
from PIL import Image
import pytorch_lightning as pl


class GenEvalCallback(pl.Callback):
    def __init__(
        self,
        val_dir="/root/autodl-tmp/cv/abo/dit_data/val",
        glb_dir="/root/autodl-tmp/cv/abo/glb",
        sample_csv="/root/autodl-tmp/cv/abo/sample_2000.csv",
        n_objects=6,
        every_n_steps=200,
        octree_resolution=256,
        seed=1234,
        log_path=None,
        eval_at_start=True,
    ):
        super().__init__()
        self.every = every_n_steps
        self.octree = octree_resolution
        self.seed = seed
        self.log_path = log_path
        self.eval_at_start = eval_at_start
        self._did_start = False

        sample = {r["3dmodel_id"]: r for r in csv.DictReader(open(sample_csv))}
        vmids = sorted(os.path.basename(d) for d in glob.glob(val_dir + "/*"))
        self.objs = []  # (id, img_path, gt_ratios)
        for m in vmids:
            if len(self.objs) >= n_objects:
                break
            if m not in sample:
                continue
            glb = os.path.join(glb_dir, sample[m]["path"])
            img = os.path.join(val_dir, m, "render_cond", "000.png")
            if not (os.path.exists(glb) and os.path.exists(img)):
                continue
            try:
                gr = self._ratios(self._obb(self._load(glb)))
            except Exception:
                continue
            self.objs.append((m, img, gr))
        print(f"[GenEval] tracking {len(self.objs)} fixed val objects, eval every {self.every} steps", flush=True)

    @staticmethod
    def _load(p):
        sc = trimesh.load(p, force="scene")
        return trimesh.util.concatenate([g for g in sc.geometry.values()])

    @staticmethod
    def _obb(m):
        return sorted(m.bounding_box_oriented.primitive.extents, reverse=True)

    @staticmethod
    def _ratios(d):
        return d[1] / d[0], d[2] / d[0]

    @torch.no_grad()
    def _eval(self, pl_module, step):
        pipe = pl_module.pipeline
        pipe.device = pl_module.device
        pipe.dtype = pl_module.dtype
        was_training = pl_module.training
        pl_module.eval()
        prev_drop = getattr(pl_module.cond_stage_model, "disable_drop", False)
        pl_module.cond_stage_model.disable_drop = True

        errs, nsucc = [], 0
        for i, (m, imgp, gr) in enumerate(self.objs):
            try:
                img = Image.open(imgp).convert("RGBA")
                g = torch.Generator(device="cuda").manual_seed(self.seed + i)
                with torch.amp.autocast(device_type="cuda"):
                    out = pipe(image=img, generator=g, octree_resolution=self.octree, enable_pbar=False)
                mesh = out[0] if out else None
                if mesh is None or getattr(mesh, "vertices", None) is None or len(mesh.vertices) == 0:
                    continue
                pr = self._ratios(self._obb(mesh))
                errs.append((abs(gr[0] - pr[0]) + abs(gr[1] - pr[1])) / 2)
                nsucc += 1
            except Exception as e:
                print(f"[GenEval] gen fail {m}: {repr(e)[:80]}", flush=True)

        pl_module.cond_stage_model.disable_drop = prev_drop
        if was_training:
            pl_module.train()

        med = float(np.median(errs)) if errs else float("nan")
        mean = float(np.mean(errs)) if errs else float("nan")
        line = f"[GenEval] step={step} succ={nsucc}/{len(self.objs)} aspect_med={med:.4f} aspect_mean={mean:.4f}"
        print(line, flush=True)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        try:
            pl_module.log("gen/succ", float(nsucc), prog_bar=True, rank_zero_only=True)
            pl_module.log("gen/aspect_med", med if errs else 1.0, prog_bar=True, rank_zero_only=True)
        except Exception:
            pass

    def on_train_start(self, trainer, pl_module):
        # step 0: 记录起点(基本等于 base，因为 lora_B 零初始化)
        if self.eval_at_start and trainer.global_rank == 0 and not self._did_start:
            self._did_start = True
            self._eval(pl_module, 0)

    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
        if trainer.global_rank != 0:
            return
        step = trainer.global_step
        if step > 0 and step % self.every == 0:
            self._eval(pl_module, step)
