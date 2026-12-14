# -*- coding: utf-8 -*-
"""CTM 条件驱动的可变形重采样（对齐用）。

resample_feature : 用 CTM 预测的逐位置偏移对特征做可变形重采样。
    kernel_size=1（当前配置）→ 逐位置单点采样的纯流场 warp：零偏移时【精确恒等】，
        已对齐的样本不会被动到（不像 k>1 那样无条件做均值模糊）；
    kernel_size>1 → k×k 个采样点取算术平均，零偏移时即为均值模糊，仅供可变形
        聚合式融合使用，不适合做对齐。

（历史上的 AuxDetectHead + 逐样本的 t1/t2 选步已废弃删除；当前 CTM 的监督见
  hybrid_encoder.EfficientFusionEncoder.get_ctm_losses。）
"""
# Vendored from the CTM reference implementation -- see legacy/README.md.
import torch
import torch.nn.functional as F


def _grid_coord(H, W, device):
    y, x = torch.meshgrid(torch.linspace(-1, 1, H, device=device),
                          torch.linspace(-1, 1, W, device=device), indexing="ij")
    return torch.stack([x, y], dim=-1)                    # [H, W, 2]


def resample_feature(feat, offset, kernel_size=1):
    """用预测的偏移对特征重采样（kernel_size=1 时即逐位置单点采样的纯流场 warp）。

    kernel_size=1：N=1，grid = base + offset。零偏移时 grid 正好落在像素中心，双线性
    权重为 (1,0) → 【精确恒等】，已对齐的样本不受任何模糊影响。
    kernel_size>1：N=k^2 个采样点取算术平均。零偏移时 k=3 的 9 点正好铺满 3x3 邻域 →
    等价于均值模糊（【非恒等】，无条件低通 RGB 特征），只适合可变形聚合式融合。

    feat:   [B, C, H, W]  待对齐特征
    offset: [B, 2N, H, W]  每位置 N 个核采样点的 (dx, dy)（归一化单位；可跨尺度插值）
    Returns: [B, C, H, W]  对齐后特征
    """
    B, C, H, W = feat.shape
    device = feat.device
    N = kernel_size * kernel_size
    px = 2.0 / max(W - 1, 1)
    if offset.shape[-2:] != (H, W):
        offset = F.interpolate(offset, size=(H, W), mode="bilinear", align_corners=True)
    half = (kernel_size - 1) / 2.0
    ko = []
    for i in range(kernel_size):
        for j in range(kernel_size):
            ko.append([j - half, i - half])
    ko = torch.tensor(ko, dtype=torch.float32, device=device).view(1, N, 1, 1, 2) * px
    base = _grid_coord(H, W, device).view(1, H, W, 2)
    out = None
    for n in range(N):
        dx = offset[:, 2 * n, :, :].unsqueeze(-1)
        dy = offset[:, 2 * n + 1, :, :].unsqueeze(-1)
        grid = base + ko[:, n] + torch.cat([dx, dy], dim=-1)
        grid = grid.clamp(-1.0, 1.0)
        s = F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=True)
        out = s if out is None else out + s
    return out / N
