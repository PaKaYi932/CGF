# -*- coding: utf-8 -*-
"""决定性实验：eval 时那条裁剪到底是帮忙还是帮倒忙？

训练时错位是【合成的】（25~40 px，且 scale 分量永远开着）；
val 时是真实配对（几乎没错位）。所以要看：
  ① readout 在真实配对上的平均 |Δ| 是多少 px（若远大于 0 ⇒ 有系统偏差）
  ② 把预测的裁剪【真施加】上去，跨模态结构相关性（梯度 NCC）是升还是降
     —— 用与 vis_align_demo 同一套口径（共同有效区、分位数归一化）
若 ② 降 ⇒ eval 时裁剪有害，直接解释"对齐模块越训越好、检测越训越差"。
"""
import os
import sys
import glob
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from torch.utils.data import DataLoader, Subset

ROOT = os.environ.get('CGF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from src.core import YAMLConfig                                    # noqa: E402

CFG = 'configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml'
O = 'output/gmdetr_r50vd_6x_align_flir_X_train3'
N = int(os.environ.get('AB_N', '24'))
CKPT = os.environ.get('AB_CKPT', 'checkpoint0038.pth')      # 默认取 mAP 最高的那轮
if not os.path.isabs(CKPT):
    CKPT = os.path.join(O, CKPT)
print('ckpt = %s' % os.path.basename(CKPT))

cfg = YAMLConfig(CFG)
model, enc = cfg.model, cfg.model.encoder
ctm = enc.ctm_aligner
_sd = torch.load(CKPT, map_location='cpu', weights_only=False)
_sd = _sd.get('model', _sd)
_cur = model.state_dict()
model.load_state_dict({k: v for k, v in _sd.items() if k in _cur and _cur[k].shape == v.shape},
                      strict=False)

vd = cfg.val_dataloader
print('val 集大小 = %d' % len(vd.dataset))


def gm(x):
    g = x[0].mean(0, keepdim=True)
    gx = torch.zeros_like(g); gy = torch.zeros_like(g)
    gx[..., :, 1:-1] = (g[..., :, 2:] - g[..., :, :-2]) * 0.5
    gy[..., 1:-1, :] = (g[..., 2:, :] - g[..., :-2, :]) * 0.5
    return (gx * gx + gy * gy).sqrt()[0]


def ncc(a, b, m):
    va, vb = a[m], b[m]
    if va.numel() < 256:
        return float('nan')
    va = va - va.mean(); vb = vb - vb.mean()
    d = float(va.norm() * vb.norm())
    return float((va * vb).sum()) / d if d > 1e-9 else float('nan')


model.eval()
# ★ 必须是 True：_ctm_edge_bnd（施加实际用的四条边值）只在施加分支里赋值；
#   而 backbone 的 pre-hook 抓的是【骨干输入】= 未裁剪的原始配对，所以拿到的仍是 raw。
enc.ctm_align_before_fuse = True
CAP = {}
model.backbone.register_forward_pre_hook(
    lambda m, i: CAP.__setitem__('p', (i[0].detach().clone(), i[1].detach().clone())))
loader = DataLoader(Subset(vd.dataset, list(range(N))), batch_size=1, shuffle=False,
                    num_workers=0, collate_fn=vd.collate_fn)

ACC = {'raw': [], 'crp': []}
mags, res = [], []
for _i, item in enumerate(loader):
    ir0, rgb0 = item[0], item[1]
    try:
        with torch.no_grad():
            model(ir0, rgb0, None)
    except Exception:
        pass
    b4 = getattr(enc, '_ctm_edge_bnd', None)
    if b4 is None or 'p' not in CAP:
        continue
    Sm = float(getattr(enc, '_ctm_edge_S', 0.0))
    st = 8
    s_ir, s_rgb = CAP['p']
    Wi = int(s_ir.shape[-1])
    ir = s_ir.float(); rgb = s_rgb.float()
    e = b4[0].detach().cpu().numpy().astype(np.float64)          # [左x,上y,右x,下y] 格
    mag = float(np.abs(e).mean()) * st
    mags.append(mag)
    pa = np.array([e[0], e[2], e[1], e[3]]) * st                  # 像素
    wr, wi, geo = type(ctm)._align_windows_irfix(
        rgb, ir, *[torch.tensor([v], dtype=torch.float32) for v in pa], Wi)
    # 共同有效区：两档都有效 + 去掉边界
    ox = float(geo['or'][0][0]); ex = ox + float(geo['Lr'][0][0])
    oy = float(geo['or'][0][1]); ey = oy + float(geo['Lr'][0][1])
    m = torch.ones(Wi, Wi, dtype=torch.bool)
    if ox > 0: m[:, :int(round(ox * Wi / max(ex - ox, 1)))] = False
    if ex > Wi: m[:, int(round((Wi - ox) * Wi / max(ex - ox, 1))):] = False
    if oy > 0: m[:int(round(oy * Wi / max(ey - oy, 1))), :] = False
    if ey > Wi: m[int(round((Wi - oy) * Wi / max(ey - oy, 1))):, :] = False
    m[:4] = False; m[-4:] = False; m[:, :4] = False; m[:, -4:] = False
    gi = gm(ir)
    ACC['raw'].append(ncc(gi, gm(rgb), m))
    ACC['crp'].append(ncc(gi, gm(wr), m))
    res.append((mag, ACC['raw'][-1], ACC['crp'][-1]))

print('\n  #    |Δ|均值(px)   NCC(不裁)  NCC(裁后)   ΔNCC')
for k, (mg, a, b) in enumerate(res[:16]):
    print('  #%-3d %10.2f %10.4f %10.4f %+8.4f' % (k, mg, a, b, b - a))
raw = np.array([r[1] for r in res], float)
crp = np.array([r[2] for r in res], float)
ok = ~(np.isnan(raw) | np.isnan(crp))
print('\n== 汇总（n=%d，有效 %d）==' % (len(res), int(ok.sum())))
print('  readout 在【真实配对】上的平均 |Δ| = %.2f px   (中位 %.2f)'
      % (float(np.mean(mags)), float(np.median(mags))))
print('  NCC  不裁 = %.4f    裁后 = %.4f    ΔNCC = %+.4f'
      % (float(np.nanmean(raw)), float(np.nanmean(crp)), float(np.nanmean(crp - raw))))
print('  裁后更差的样本比例 = %.2f  (%d/%d)'
      % (float(np.mean(crp[ok] < raw[ok])), int((crp[ok] < raw[ok]).sum()), int(ok.sum())))
print('\n  判据：若 平均|Δ| 远大于 0（真实配对应该≈0）且 ΔNCC<0 ⇒ eval 时裁剪有害')
print('AB_DONE')
