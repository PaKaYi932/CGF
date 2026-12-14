
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from src.core import register


__all__ = ['AdamW', 'SGD', 'Adam', 'MultiStepLR', 'CosineAnnealingLR', 'OneCycleLR', 'LambdaLR',
           'MultiScheduler']


SGD = register(optim.SGD)
Adam = register(optim.Adam)
AdamW = register(optim.AdamW)


MultiStepLR = register(lr_scheduler.MultiStepLR)
CosineAnnealingLR = register(lr_scheduler.CosineAnnealingLR)
OneCycleLR = register(lr_scheduler.OneCycleLR)
LambdaLR = register(lr_scheduler.LambdaLR)


@register
class MultiScheduler:
    """Manages two independent learning-rate schedules on one optimizer.

    The detection params (global scheduler, e.g. MultiStepLR) and the CTM
    params (dedicated cosine-anneal with warmup, per the CTM paper) are kept
    in separate param groups and stepped by different rules.

    Args:
        optimizer:      the shared AdamW optimizer
        global_scheduler: scheduler applied to the non-CTM param groups
        ctm_group_lr:   the initial lr recorded on the CTM param group
        total_steps:    total scheduler steps (epochs) for the cosine anneal
        warmup_steps:   linear warmup steps before cosine decay
        eta_min:        floor for the CTM lr (decay-to-zero target)
    """
    def __init__(self, optimizer, global_scheduler, ctm_group_lr=5e-4,
                 total_steps=72, warmup_steps=5, eta_min=0.0):
        self.optimizer = optimizer
        # global_scheduler is a config dict from YAML (nested under lr_scheduler).
        # Build it directly — the generic create() path drops kwargs for
        # schema-only entries (e.g. MultiStepLR) so we construct by hand.
        if isinstance(global_scheduler, dict):
            gs_cfg = dict(global_scheduler)
            gs_type = gs_cfg.pop('type', 'MultiStepLR')
            if gs_type == 'MultiStepLR':
                self.global_scheduler = lr_scheduler.MultiStepLR(
                    optimizer,
                    milestones=gs_cfg.get('milestones', [1000]),
                    gamma=gs_cfg.get('gamma', 0.1),
                )
            elif gs_type == 'CosineAnnealingLR':
                self.global_scheduler = lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=gs_cfg.get('T_max', total_steps),
                    eta_min=gs_cfg.get('eta_min', 0.0),
                )
            else:
                raise ValueError(f"MultiScheduler: unsupported global_scheduler type {gs_type}")
        else:
            self.global_scheduler = global_scheduler
        self.ctm_group_lr = ctm_group_lr
        self.ctm_eta_min = eta_min
        self.total_steps = max(total_steps - warmup_steps, 1)
        self.warmup_steps = warmup_steps
        self.step_count = 0

        # Locate the CTM param group: the one whose lr == ctm_group_lr
        # when CTM is no longer its own group this lookup fails, so fall back to a pure
        # global scheduler; never treat another group as the CTM group just because its lr
        # happens to equal ctm_group_lr, or warmup+cosine would hit the whole model
        self.ctm_group_idx = None
        for i, pg in enumerate(optimizer.param_groups):
            if pg.get('_ctm_group', False):
                self.ctm_group_idx = i
                break
        if self.ctm_group_idx is None:
            # legacy configs matched by lr; only trust that if the group holds CTM params
            print('[MultiScheduler] 未找到独立 CTM 参数组 ⇒ 退化为全局调度器（CTM 与其它模块同 lr）')

        if self.ctm_group_idx is not None:
            # start epoch 0 at the warmup lr: the scheduler only steps at the end of an
            # epoch, so epoch 0 would otherwise run at full lr and warmup would begin by dropping
            self._set_ctm_lr(self._warmup_lr(0))

    def _warmup_lr(self, s):
        """lr for the s-th warmup epoch: s=0 -> base/(w+1), s=w -> base."""
        if self.warmup_steps <= 0:
            return self.ctm_group_lr
        return self.ctm_group_lr * float(s + 1) / float(self.warmup_steps + 1)

    def _set_ctm_lr(self, lr):
        if self.ctm_group_idx is None:          # no separate CTM group, leave every lr alone
            return
        self.optimizer.param_groups[self.ctm_group_idx]['lr'] = lr

    def step(self):
        # Global scheduler steps non-CTM groups
        self.global_scheduler.step()

        # CTM schedule: linear warmup then cosine anneal to eta_min
        if self.ctm_group_idx is None:          # fallback mode: global scheduler only
            return
        self.step_count += 1
        s = self.step_count
        if s <= self.warmup_steps:
            lr = self._warmup_lr(s)                       # s=1..w: keep ramping to base
        else:
            t = (s - self.warmup_steps) / self.total_steps
            t = min(t, 1.0)
            cos = 0.5 * (1 + math.cos(math.pi * t))       # cosine anneal
            lr = self.ctm_eta_min + (self.ctm_group_lr - self.ctm_eta_min) * cos
        self._set_ctm_lr(lr)

    def get_last_lr(self):
        # current lr of every optimizer group (including the CTM warmup start), for startup logging
        return [pg['lr'] for pg in self.optimizer.param_groups]

    def state_dict(self):
        return {
            'global': self.global_scheduler.state_dict(),
            'step_count': self.step_count,
            'ctm_group_idx': self.ctm_group_idx,
        }

    def load_state_dict(self, state):
        self.global_scheduler.load_state_dict(state['global'])
        self.step_count = state.get('step_count', 0)
        # ctm_group_idx is deliberately not restored: it indexes the param groups of the
        # run that wrote the checkpoint and may now point at a completely different group
        # (backbone, say), which would pull warmup+cosine onto it. grouping always follows
        # the live optimizer
