"""
多视角训练的 gen-eval 回调: 每 N 步对固定 K 个 val 物体, 用其4个渲染视角经 MV 条件生成 mesh,
测 成功率(不崩) + 薄轴 r3 误差。用它选 ckpt(而非信 FM loss)——整夜崩坏的核心教训。
生成逻辑同 mv_baseline(自定义CFG, uncond=zeros)。
"""
import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import csv, glob, numpy as np, torch, trimesh, pyrender
from PIL import Image
import pytorch_lightning as pl
from hy3dshape.pipelines import retrieve_timesteps

VIEWS = [(15, 0), (15, 90), (20, 200), (75, 30)]


def _look_at(cp, t=np.zeros(3), up=np.array([0, 1, 0.0])):
    f = t - cp; f /= np.linalg.norm(f); s = np.cross(f, up); s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[:3, 0] = s; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = cp; return M


_CAM = _look_at(np.array([0, 2.8 * np.sin(np.radians(15)), 2.8 * np.cos(np.radians(15))]))


class MVGenEvalCallback(pl.Callback):
    def __init__(self, val_dir, glb_dir, sample_csv, n_objects=6, every_n_steps=200,
                 octree_resolution=256, seed=1234, image_size=518, log_path=None, eval_at_start=True):
        super().__init__()
        self.every = every_n_steps
        self.octree = octree_resolution
        self.seed = seed
        self.image_size = image_size
        self.log_path = log_path
        self.eval_at_start = eval_at_start
        self._did_start = False
        self._last_eval_step = -1
        sample = {r["3dmodel_id"]: r for r in csv.DictReader(open(sample_csv))}
        vmids = sorted(os.path.basename(d) for d in glob.glob(val_dir + "/*"))
        self.objs = []  # (id, mv_img_cpu[1,4,3,H,W], gt_r3)
        for m in vmids:
            if len(self.objs) >= n_objects:
                break
            if m not in sample:
                continue
            glbp = os.path.join(glb_dir, sample[m]["path"])
            if not os.path.exists(glbp):
                continue
            try:
                mesh = self._load_norm(glbp)
                gr3 = self._obb_r3(mesh)
                mv = self._render4(mesh)
                self.objs.append((m, mv, gr3))
            except Exception as e:
                print("[MVGenEval] prep fail", m, repr(e)[:50], flush=True)
        print(f"[MVGenEval] tracking {len(self.objs)} val objects, every {self.every} steps", flush=True)

    @staticmethod
    def _load_norm(p, scale=0.9):
        sc = trimesh.load(p, process=False)
        m = trimesh.util.concatenate([g for g in sc.geometry.values()]) if isinstance(sc, trimesh.Scene) else sc
        b = m.bounds; c = (b[0] + b[1]) / 2; s = (b[1] - b[0]).max()
        m.apply_translation(-c); m.apply_scale(2.0 * scale / max(s, 1e-6))
        return m

    @staticmethod
    def _obb_r3(m):
        e = sorted(m.bounding_box_oriented.primitive.extents, reverse=True)
        return e[2] / e[0]

    def _render4(self, mesh):
        ims = []
        for elev, azim in VIEWS:
            sc = pyrender.Scene(bg_color=[1, 1, 1], ambient_light=[0.5, 0.5, 0.5])
            sc.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
            e, a = np.radians(elev), np.radians(azim)
            eye = 2.8 * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
            pose = _look_at(eye)
            sc.add(pyrender.PerspectiveCamera(yfov=np.pi / 4), pose=pose)
            sc.add(pyrender.DirectionalLight(intensity=4.0), pose=pose)
            r = pyrender.OffscreenRenderer(self.image_size, self.image_size)
            color, _ = r.render(sc); r.delete()
            x = torch.from_numpy(np.ascontiguousarray(color[..., :3])).float().permute(2, 0, 1) / 255.0
            ims.append((x - 0.5) / 0.5)  # [-1,1]
        return torch.stack(ims, 0)[None]  # [1,4,3,H,W]

    @torch.no_grad()
    def _gen_r3(self, pl_module, mv_img, seed, gscale=5.0, steps=50):
        dev = pl_module.device
        pipe = pl_module.pipeline
        cond = pl_module.cond_stage_model(image=mv_img.to(dev))
        cm = cond["main"] if isinstance(cond, dict) else cond
        cond_full = {"main": torch.cat([cm, torch.zeros_like(cm)], 0)}
        sigmas = np.linspace(0, 1, steps)
        ts, _ = retrieve_timesteps(pipe.scheduler, steps, dev, sigmas=sigmas)
        g = torch.Generator(device=dev).manual_seed(seed)
        lat = pipe.prepare_latents(1, pl_module.dtype, dev, g)
        with torch.autocast(device_type="cuda"):
            for t in ts:
                lmi = torch.cat([lat] * 2)
                tt = t.expand(lmi.shape[0]).to(lat.dtype) / pipe.scheduler.config.num_train_timesteps
                npred = pl_module.model(lmi, tt, cond_full, guidance=None)
                nc, nu = npred.chunk(2)
                lat = pipe.scheduler.step(nu + gscale * (nc - nu), t, lat).prev_sample
        out = pipe._export(lat, "trimesh", 1.01, 0.0, 8000, self.octree, None, enable_pbar=False)
        m = out[0] if isinstance(out, (list, tuple)) else out
        if m is None or getattr(m, "vertices", None) is None or len(m.vertices) == 0:
            return None
        return self._obb_r3(m)

    @torch.no_grad()
    def _eval(self, pl_module, step):
        was_train = pl_module.training
        pl_module.eval()
        prev_drop = getattr(pl_module.cond_stage_model, "disable_drop", False)
        pl_module.cond_stage_model.disable_drop = True
        errs, nsucc = [], 0
        for i, (m, mv, gr3) in enumerate(self.objs):
            try:
                r3 = self._gen_r3(pl_module, mv, self.seed + i)
                if r3 is None:
                    continue
                errs.append(abs(r3 - gr3))
                nsucc += 1
            except Exception as e:
                print(f"[MVGenEval] gen fail {m}: {repr(e)[:60]}", flush=True)
        pl_module.cond_stage_model.disable_drop = prev_drop
        if was_train:
            pl_module.train()
        med = float(np.median(errs)) if errs else float("nan")
        line = f"[MVGenEval] step={step} succ={nsucc}/{len(self.objs)} r3_err_med={med:.4f}"
        print(line, flush=True)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        try:
            pl_module.log("mvgen/succ", float(nsucc), prog_bar=True, rank_zero_only=True)
            pl_module.log("mvgen/r3_err", med if errs else 1.0, prog_bar=True, rank_zero_only=True)
        except Exception:
            pass

    def on_train_start(self, trainer, pl_module):
        if self.eval_at_start and trainer.global_rank == 0 and not self._did_start:
            self._did_start = True
            self._eval(pl_module, 0)

    def on_train_batch_end(self, trainer, pl_module, *a, **k):
        step = trainer.global_step
        # grad-accum 下 global_step 在 N 个 microbatch 内不变 → 去重, 每个优化步只评一次
        if trainer.global_rank == 0 and step > 0 and step % self.every == 0 and step != self._last_eval_step:
            self._last_eval_step = step
            self._eval(pl_module, step)
