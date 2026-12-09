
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
        # ★ CTM 已不再单独分组时，这里会找不到 —— 那就【退化成纯全局调度器】。
        #   （绝不能因为"其余参数组的 lr 恰好也等于 ctm_group_lr"就把那一组当成 CTM 组，
        #     否则 warmup+cosine 会被施加到整个模型上。）
        self.ctm_group_idx = None
        for i, pg in enumerate(optimizer.param_groups):
            if pg.get('_ctm_group', False):
                self.ctm_group_idx = i
                break
        if self.ctm_group_idx is None:
            # 兼容旧配置：按 lr 匹配，但仅当该组【只含 CTM 参数】时才认（保守起见直接跳过）
            print('[MultiScheduler] 未找到独立 CTM 参数组 ⇒ 退化为全局调度器（CTM 与其它模块同 lr）')

        if self.ctm_group_idx is not None:
            # epoch 0 从 warmup 起点起步（调度器是在每个 epoch 结束时才 step 的，
            # 若不在这里压低，epoch 0 会用满速 lr，warmup 就变成"先满速再回落"）
            self._set_ctm_lr(self._warmup_lr(0))

    def _warmup_lr(self, s):
        """线性 warmup 的第 s 个 epoch 的 lr：s=0 → base/(w+1)，s=w → base。"""
        if self.warmup_steps <= 0:
            return self.ctm_group_lr
        return self.ctm_group_lr * float(s + 1) / float(self.warmup_steps + 1)

    def _set_ctm_lr(self, lr):
        if self.ctm_group_idx is None:          # 没有独立 CTM 组 ⇒ 不干预任何 lr
            return
        self.optimizer.param_groups[self.ctm_group_idx]['lr'] = lr

    def step(self):
        # Global scheduler steps non-CTM groups
        self.global_scheduler.step()

        # CTM schedule: linear warmup then cosine anneal to eta_min
        if self.ctm_group_idx is None:          # 退化模式：只走全局调度器
            return
        self.step_count += 1
        s = self.step_count
        if s <= self.warmup_steps:
            lr = self._warmup_lr(s)                       # s=1..w：继续线性升到 base
        else:
            t = (s - self.warmup_steps) / self.total_steps
            t = min(t, 1.0)
            cos = 0.5 * (1 + math.cos(math.pi * t))       # cosine anneal
            lr = self.ctm_eta_min + (self.ctm_group_lr - self.ctm_eta_min) * cos
        self._set_ctm_lr(lr)

    def get_last_lr(self):
        # 返回优化器各组的当前 lr（含 CTM 组的 warmup 起点），便于启动时打印核对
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
        # ★ 不恢复 ctm_group_idx：旧 ckpt 里存的是旧分组下的下标，新配置下可能指向
        #   完全不同的参数组（例如 backbone），恢复会把 warmup+cosine 误施加到那一组。
        #   分组情况一律由当前 optimizer 决定。
