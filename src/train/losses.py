#!/usr/bin/env python3
"""尺度/几何监督损失（损失函数设计项）。

输入约定（均 torch.Tensor）：
  pred_depth : (B,S,H,W,1) 或 (B,S,H,W)  —— 模型 depth_cal
  gt_depth   : 同上                       —— 真值深度
  mask       : (B,S,H,W) bool/float       —— 有效像素（GT>0 ∧ 高置信）
  pred_pts/gt_pts : (B,S,H,W,3)            —— 3D 点（可选）

设计动机：
  L_si      尺度不变 → 学形状，不受尺度影响（Co3D 也能用）
  L_metric  绝对 L1  → 训 ScaleHead 输出真实米制（仅 DTU 米制真值用）→ 解尺度模糊
  L_pts     点对齐
  L_consist 跨视角尺度一致 → 治"视角越多越乱"
  L_grad    深度梯度一致 → 表面更平滑
"""
import torch

EPS = 1e-6


def _flat(d):
    return d[..., 0] if (d.dim() == 5 and d.shape[-1] == 1) else d


def _prep(pred, gt, mask):
    pred, gt = _flat(pred), _flat(gt)
    m = mask.bool() if mask.dtype != torch.bool else mask
    m = m & torch.isfinite(pred) & torch.isfinite(gt) & (gt > 0)
    return pred, gt, m


def si_log_loss(pred, gt, mask, lam=0.5):
    """scale-invariant log 深度损失（Eigen）。"""
    pred, gt, m = _prep(pred, gt, mask)
    if m.sum() < 10:
        return pred.new_tensor(0.0, requires_grad=True)
    d = torch.log(pred.clamp_min(EPS)) - torch.log(gt.clamp_min(EPS))
    d = d[m]
    return (d ** 2).mean() - lam * (d.mean() ** 2)


def metric_l1(pred, gt, mask):
    """绝对米制 L1（只在有米制真值的数据如 DTU 上加权）。"""
    pred, gt, m = _prep(pred, gt, mask)
    if m.sum() < 10:
        return pred.new_tensor(0.0, requires_grad=True)
    return (pred[m] - gt[m]).abs().mean()


def metric_scale_global(pred, gt, mask):
    """全局米制尺度损失（DTU 用）：把预测深度的整体尺度对齐到 GT 米制。
    用 log 域均值差，不依赖逐像素对齐 → 契合 ScaleHead 是全局标量、且 DTU 深度是裁剪区。"""
    pred, gt, m = _prep(pred, gt, mask)
    if m.sum() < 10:
        return pred.new_tensor(0.0, requires_grad=True)
    lp = torch.log(pred[m].mean().clamp_min(EPS))
    lg = torch.log(gt[m].mean().clamp_min(EPS))
    return (lp - lg).abs()


def point_l1(pred_pts, gt_pts, mask):
    pred_pts = pred_pts.reshape(-1, 3)
    gt_pts = gt_pts.reshape(-1, 3)
    m = mask.reshape(-1).bool()
    m = m & torch.isfinite(pred_pts).all(-1) & torch.isfinite(gt_pts).all(-1)
    if m.sum() < 10:
        return pred_pts.new_tensor(0.0, requires_grad=True)
    return (pred_pts[m] - gt_pts[m]).abs().sum(-1).mean()


def scale_consistency(pred, gt, mask):
    """各视角隐含尺度 = median(pred/gt)，惩罚跨视角方差 → 尺度一致。"""
    pred, gt, m = _prep(pred, gt, mask)
    B, S = pred.shape[0], pred.shape[1]
    ratios = []
    for b in range(B):
        for s in range(S):
            mm = m[b, s]
            if mm.sum() < 10:
                continue
            ratios.append((pred[b, s][mm] / gt[b, s][mm].clamp_min(EPS)).median())
    if len(ratios) < 2:
        return pred.new_tensor(0.0, requires_grad=True)
    return torch.stack(ratios).var()


def grad_loss(pred, gt, mask):
    """深度水平/垂直一阶差一致。"""
    pred, gt, m = _prep(pred, gt, mask)
    def g(x):
        return (x[..., 1:, :] - x[..., :-1, :]).abs(), (x[..., :, 1:] - x[..., :, :-1]).abs()
    pgx, pgy = g(pred); ggx, ggy = g(gt)
    mx = m[..., 1:, :] & m[..., :-1, :]
    my = m[..., :, 1:] & m[..., :, :-1]
    if mx.sum() + my.sum() < 10:
        return pred.new_tensor(0.0, requires_grad=True)
    lx = (pgx - ggx).abs()[mx].mean() if mx.sum() > 0 else 0.0
    ly = (pgy - ggy).abs()[my].mean() if my.sum() > 0 else 0.0
    return lx + ly


class ScaleGeoLoss(torch.nn.Module):
    """总损失。is_metric=该样本是否有米制真值（DTU=True, Co3D=False）。"""
    def __init__(self, w_si=1.0, w_metric=1.0, w_pts=0.5,
                 w_consist=0.2, w_grad=0.1, metric_mode="global"):
        super().__init__()
        self.w = dict(si=w_si, metric=w_metric, pts=w_pts,
                      consist=w_consist, grad=w_grad)
        self.metric_mode = metric_mode   # "global"(DTU,尺度匹配) 或 "l1"(逐像素对齐数据)

    def forward(self, pred_depth, gt_depth, mask,
                pred_pts=None, gt_pts=None, is_metric=False):
        out = {}
        out["si"] = si_log_loss(pred_depth, gt_depth, mask)
        out["consist"] = scale_consistency(pred_depth, gt_depth, mask)
        out["grad"] = grad_loss(pred_depth, gt_depth, mask)
        if is_metric:
            out["metric"] = (metric_scale_global(pred_depth, gt_depth, mask)
                             if self.metric_mode == "global"
                             else metric_l1(pred_depth, gt_depth, mask))
        else:
            out["metric"] = pred_depth.new_tensor(0.0)
        out["pts"] = (point_l1(pred_pts, gt_pts, mask)
                      if (pred_pts is not None and gt_pts is not None)
                      else pred_depth.new_tensor(0.0))
        total = sum(self.w[k] * out[k] for k in self.w)
        out["total"] = total
        log = {k: float(v.detach()) if torch.is_tensor(v) else float(v)
               for k, v in out.items()}
        return total, log


if __name__ == "__main__":
    # 自测：随机张量，验证形状/无 nan/可反传
    torch.manual_seed(0)
    B, S, H, W = 1, 3, 32, 40
    # 注意：requires_grad_ 要在算术之后调，否则 pd 是非叶子，.grad 不填充
    pd = (torch.rand(B, S, H, W, 1) * 5 + 0.5).requires_grad_(True)
    gt = torch.rand(B, S, H, W) * 5 + 0.5
    mk = torch.rand(B, S, H, W) > 0.3
    pp = torch.rand(B, S, H, W, 3).requires_grad_(True)
    gp = torch.rand(B, S, H, W, 3)
    crit = ScaleGeoLoss()
    tot, parts = crit(pd, gt, mk, pp, gp, is_metric=True)
    tot.backward()
    ok = (bool(torch.isfinite(tot)) and pd.grad is not None
          and bool(torch.isfinite(pd.grad).all()))
    print("parts =", {k: round(v, 5) for k, v in parts.items()})
    print("pd.grad ok =", ok, " pp.grad ok =",
          pp.grad is not None and bool(torch.isfinite(pp.grad).all()))
    print("SELFTEST", "PASS" if ok else "FAIL")
