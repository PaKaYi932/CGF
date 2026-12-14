"""Cosine-annealed learning rate with linear warmup, stepped per epoch.

why not torch's own CosineAnnealingLR:
  1) T_max must equal the total epoch count, and `epoches` differs per config
     (72 / 120 / 1), so a hard-coded value in a shared include never matches;
     here YAMLConfig passes `epoches` in as total_epochs instead
  2) it has no warmup, so a big batch and a big lr go full speed from epoch 0
  3) the optimizer has four param groups (backbone / encoder-wd / decoder-wd /
     rest) and the floor is a ratio, which keeps backbone:head = 1:5 intact
"""
import math

import torch
from torch.optim import lr_scheduler as _torch_lrs

from src.core import register


__all__ = ['CosineAnnealingWarmupLR']


_BaseScheduler = getattr(_torch_lrs, 'LRScheduler', _torch_lrs._LRScheduler)


@register
class CosineAnnealingWarmupLR(_BaseScheduler):
    """linear warmup for `warmup_epochs`, then cosine annealing down to `eta_min_ratio * base_lr`.

    Args:
        optimizer: per-group scaling, each group anneals from its own base_lr
        total_epochs: total epochs; YAMLConfig fills in `epoches` when None/0
        warmup_epochs: length of the linear warmup, shrunk if the run is shorter
        eta_min_ratio: final lr as a fraction of the initial lr (0.01 = 1%)
        warmup_start_ratio: first lr as a fraction of the initial lr
        last_epoch: managed by the base class, restored from a checkpoint on resume
    """

    def __init__(self, optimizer, total_epochs=None, warmup_epochs=5,
                 eta_min_ratio=0.01, warmup_start_ratio=0.0, last_epoch=-1):
        self.total_epochs = int(total_epochs) if total_epochs else -1
        self.warmup_epochs = max(int(warmup_epochs), 0)
        self.eta_min_ratio = float(eta_min_ratio)
        self.warmup_start_ratio = float(warmup_start_ratio)

        # run shorter than warmup (a 1-epoch smoke test, say) => full lr plus cosine
        if self.total_epochs > 0:
            self.warmup_epochs = min(self.warmup_epochs, max(self.total_epochs - 1, 0))

        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        e = self.last_epoch
        w = self.warmup_epochs

        # phase 1: linear warmup, so e = 0 does not start at full lr
        if w > 0 and e < w:
            t = float(e + 1) / float(w)
            factor = self.warmup_start_ratio + (1.0 - self.warmup_start_ratio) * t
            return [b * factor for b in self.base_lrs]

        # phase 2: cosine anneal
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
