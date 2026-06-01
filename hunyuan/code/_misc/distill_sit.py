"""
条件对齐·退化不变性自蒸馏 (B 方案, 渲染-only 数据可用形态)。

teacher = base 模型(关 LoRA adapter) 在干净渲染图条件下的速度场 v_base(z_t,t,clean) —— 比例锚点。
student = LoRA 在"退化增广后的渲染图"条件下的速度场 v_theta(z_t,t,aug)。
loss = ‖v_student − stopgrad(v_teacher)‖² , 二者共享同一 (x0,t,z_t) → 噪声地板相消 → 高SNR + 锚定防塌缩。

设计动机见诊断: FM逐步loss对条件SNR极低(matched≈shuffled, 全t段Δ≈0), 直接FM微调会被噪声驱动塌缩;
蒸馏把"条件诱导的速度差"单独拎出来当目标, 信噪比大幅提升, 且 teacher 是 base 自己→不会练崩。
"""
import torch
import torch.nn.functional as F
from .flow_matching_sit import Diffuser


def _gauss_kernel1d(sigma, ksize, device, dtype):
    half = (ksize - 1) / 2.0
    x = torch.arange(ksize, device=device, dtype=dtype) - half
    k = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


class DistillDiffuser(Diffuser):
    def __init__(self, *args, distill_cfg=None, **kwargs):
        super().__init__(*args, **kwargs)
        dc = distill_cfg or {}
        self.aug_bright = dc.get("bright", 0.3)      # ±0.3
        self.aug_contrast = dc.get("contrast", 0.3)  # 1±0.3
        self.aug_sat = dc.get("sat", 0.4)            # 1±0.4
        self.aug_blur_p = dc.get("blur_p", 0.7)
        self.aug_blur_sigma = dc.get("blur_sigma", 1.5)
        self.aug_noise = dc.get("noise", 0.05)
        self.aug_downscale_p = dc.get("downscale_p", 0.5)
        self.aug_downscale_min = dc.get("downscale_min", 0.4)  # 最低降到 0.4x 分辨率再放回
        self.fm_anchor_w = dc.get("fm_anchor_w", 0.0)  # 可选: 加一点朝GT的FM锚定
        print(f"[Distill] aug(bright±{self.aug_bright},contrast±{self.aug_contrast},"
              f"sat±{self.aug_sat},blur_p{self.aug_blur_p},noise{self.aug_noise}) "
              f"fm_anchor_w={self.fm_anchor_w}", flush=True)

    def _blur(self, x, sigma):
        ksize = 7
        k1 = _gauss_kernel1d(sigma, ksize, x.device, x.dtype)
        C = x.shape[1]
        kh = k1.view(1, 1, ksize, 1).repeat(C, 1, 1, 1)
        kw = k1.view(1, 1, 1, ksize).repeat(C, 1, 1, 1)
        pad = ksize // 2
        x = F.conv2d(x, kh, padding=(pad, 0), groups=C)
        x = F.conv2d(x, kw, padding=(0, pad), groups=C)
        return x

    @torch.no_grad()
    def augment(self, img):
        # img: 已归一化 (mean=std=0.5) → 还原到 [0,1]
        x = img * 0.5 + 0.5
        B = x.shape[0]
        dev = x.device
        # brightness
        x = x * (1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * self.aug_bright)
        # contrast
        m = x.mean(dim=(2, 3), keepdim=True)
        x = (x - m) * (1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * self.aug_contrast) + m
        # saturation
        gray = x.mean(1, keepdim=True)
        x = gray + (x - gray) * (1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * self.aug_sat)
        x = x.clamp(0, 1)
        # downscale-upscale (模拟真实照片有效分辨率/细节损失)
        if torch.rand(1).item() < self.aug_downscale_p:
            H, W = x.shape[-2:]
            s = self.aug_downscale_min + torch.rand(1).item() * (1 - self.aug_downscale_min)
            h2, w2 = max(8, int(H * s)), max(8, int(W * s))
            x = F.interpolate(x, size=(h2, w2), mode="bilinear", align_corners=False)
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False).clamp(0, 1)
        # blur
        if torch.rand(1).item() < self.aug_blur_p:
            sigma = 0.4 + torch.rand(1).item() * self.aug_blur_sigma
            x = self._blur(x, sigma).clamp(0, 1)
        # noise
        if self.aug_noise > 0:
            x = (x + torch.randn_like(x) * (torch.rand(1).item() * self.aug_noise)).clamp(0, 1)
        return (x - 0.5) / 0.5

    def forward(self, batch):
        img = batch.get("image")
        mask = batch.get("mask")
        img_aug = self.augment(img)

        prev_drop = getattr(self.cond_stage_model, "disable_drop", False)
        self.cond_stage_model.disable_drop = True  # 蒸馏要确定性条件, 关掉随机drop
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ctx_clean = self.cond_stage_model(image=img, text=None, mask=mask)
                ctx_aug = self.cond_stage_model(image=img_aug, text=None, mask=mask)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                latents = self.first_stage_model.encode(batch[self.first_stage_key], sample_posterior=True)
                latents = self.z_scale_factor * latents
        self.cond_stage_model.disable_drop = prev_drop

        # 共享 (x0, t, xt, ut)
        t, x0, x1 = self.transport.sample(latents)
        t, xt, ut = self.transport.path_sampler.plan(t, x0, x1)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                with self.model.disable_adapter():  # 关 LoRA = teacher(base)
                    v_teacher = self.model(xt, t, contexts=ctx_clean)
            v_student = self.model(xt, t, contexts=ctx_aug)  # 开 LoRA = student
            distill = ((v_student - v_teacher.detach()) ** 2).reshape(v_student.shape[0], -1).mean()
            loss = distill
            if self.fm_anchor_w > 0:
                fm = ((v_student - ut) ** 2).reshape(v_student.shape[0], -1).mean()
                loss = distill + self.fm_anchor_w * fm
        return loss
