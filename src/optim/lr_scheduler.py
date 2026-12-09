"""余弦退火学习率（带线性 warmup），epoch 粒度。

为什么不用 torch 自带的 CosineAnnealingLR：
  1) T_max 必须等于总轮数，而本仓库的 epoches 写在多个配置里（72 / 120 / 1），
     写死在共享 include 里必然对不上；这里 T_max 由 YAMLConfig 自动传入 epoches。
  2) 没有 warmup：大 batch + 大 lr 从第 0 轮就满速，前期容易抖；这里先线性升 5 轮。
  3) 本仓库 optimizer 有 4 个参数组（backbone / encoder-wd / decoder-wd / 其余），
     下限用"比例"而不是绝对 lr，才能保持 backbone:head = 1:5 的比例不变。
"""
import math

import torch
from torch.optim import lr_scheduler as _torch_lrs

from src.core import register


__all__ = ['CosineAnnealingWarmupLR']


_BaseScheduler = getattr(_torch_lrs, 'LRScheduler', _torch_lrs._LRScheduler)


@register
class CosineAnnealingWarmupLR(_BaseScheduler):
    """linearly warm up for `warmup_epochs`, then cosine-anneal to `eta_min_ratio * base_lr`.

    Args:
        optimizer:        优化器（可多参数组，各组按自身 base_lr 等比缩放）
        total_epochs:     总轮数；None/0 时由 YAMLConfig 自动填 epoches
        warmup_epochs:    线性 warmup 的轮数（超过总轮数时自动收缩）
        eta_min_ratio:    结束时 lr 相对初始值的比例（0.01 = 1%）
        warmup_start_ratio: warmup 起始 lr 相对初始值的比例
        last_epoch:       由基类管理（resume 时从 checkpoint 恢复）
    """

    def __init__(self, optimizer, total_epochs=None, warmup_epochs=5,
                 eta_min_ratio=0.01, warmup_start_ratio=0.0, last_epoch=-1):
        self.total_epochs = int(total_epochs) if total_epochs else -1
        self.warmup_epochs = max(int(warmup_epochs), 0)
        self.eta_min_ratio = float(eta_min_ratio)
        self.warmup_start_ratio = float(warmup_start_ratio)

        # 总轮数比 warmup 还短（例如 1 轮的冒烟）时，退化为"全程满速 + 余弦"
        if self.total_epochs > 0:
            self.warmup_epochs = min(self.warmup_epochs, max(self.total_epochs - 1, 0))

        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        e = self.last_epoch
        w = self.warmup_epochs

        # 阶段 1：线性 warmup（e = 0 时不用满速 lr）
        if w > 0 and e < w:
            t = float(e + 1) / float(w)
            factor = self.warmup_start_ratio + (1.0 - self.warmup_start_ratio) * t
            return [b * factor for b in self.base_lrs]

        # 阶段 2：余弦退火
        if self.total_epochs > w:
            span = max(self.total_epochs - w, 1)
            p = min(max((e - w) / float(span), 0.0), 1.0)
        else:
            p = 0.0
        cos = 0.5 * (1.0 + math.cos(math.pi * p))
        factor = self.eta_min_ratio + (1.0 - self.eta_min_ratio) * cos
        return [b * factor for b in self.base_lrs]

    def extra_repr(self):
        return ('total_epochs=%d, warmup_epochs=%d, eta_min_ratio=%g'
                % (self.total_epochs, self.warmup_epochs, self.eta_min_ratio))
