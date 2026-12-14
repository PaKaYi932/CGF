# -*- coding: utf-8 -*-
"""inspect the alignment quality of a trained model, and why the implemented boundary values
drift so far from the ones the model asks for.

alignment quality is the misalignment left after windowing:
    mis(q) = [ d(oi + q*Li/S) - (oi - or) - q*((dR impl) - (dL impl))/S ] * S/Li
with dL and dR the boundary values the operator actually implements, oi - or and
oi + Li - or - Lr, not the raw values the model produced.

the feasible region of _align_windows_edges gives Li <= S + min(0, dR) - max(0, dL), smaller than
the current min(S, S + dR - dL); both columns are printed so the drift source is visible.

usage: python tools/eval_align_quality.py [ckpt.pth] [--img]
"""
import glob
import re
import hashlib
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = os.environ.get('CGF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from src.core import YAMLConfig                                    # noqa: E402

CFG = 'configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml'
O = 'output/gmdetr_r50vd_6x_align_flir_X_train3'
N = int(os.environ.get('EVAL_N', '12'))
WANT_IMG = '--img' in sys.argv
NAMES = ['左 x', '上 y', '右 x', '下 y']

# ═══════════════════════════════════════════════════════════════════════
# weights are configured here only: no CLI flag, no env var, no automatic newest pick
# ═══════════════════════════════════════════════════════════════════════
CKPT = 'checkpoint0065.pth'          # a bare name resolves inside the output dir
_ign = [a for a in sys.argv[1:] if not a.startswith('--')]
if _ign:
    print('!! 已忽略命令行参数 %s —— 权重只能由文件顶部的 CKPT 配置' % _ign)
if not str(CKPT).strip():
    print('!! 文件顶部 CKPT 为空，请显式写死，例如 CKPT = "checkpoint0065.pth"')
    raise SystemExit(1)
_raw = str(CKPT).strip().strip('"').strip("'")
_c = [_raw]
if not os.path.isabs(_raw):
    _c += [os.path.join(ROOT, _raw), os.path.join(O, _raw), os.path.join(O, os.path.basename(_raw))]
    if _raw.isdigit():
        _c.append(os.path.join(O, 'checkpoint%04d.pth' % int(_raw)))
CKPT = next((os.path.abspath(p) for p in _c if os.path.isfile(p)), None)
if CKPT is None:
    print('!! 找不到权重 %r；可用（mtime 新→旧）：' % _raw)
    for p in sorted(glob.glob(os.path.join(O, 'checkpoint*.pth')),
                    key=os.path.getmtime, reverse=True)[:12]:
        print('   %-24s %s' % (os.path.basename(p),
                               time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(p)))))
    raise SystemExit(1)
_m = re.search(r'checkpoint(\d+)\.pth$', os.path.basename(CKPT))
_EPNAME = int(_m.group(1)) if _m else None
_st = os.stat(CKPT)
_h = hashlib.md5()
with open(CKPT, 'rb') as _fh:
    for _b in iter(lambda: _fh.read(1 << 22), b''):
        _h.update(_b)
print('== checkpoint ==')
print('   file  : %s' % os.path.basename(CKPT))
print('   path  : %s' % CKPT)
print('   epoch : %s (文件名) ' % ('?' if _EPNAME is None else _EPNAME))
print('   size  : %.1f MB   mtime: %s' % (_st.st_size / 1e6,
      time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(_st.st_mtime))))
print('   md5   : %s' % _h.hexdigest())

cfg = YAMLConfig(CFG)
model, enc = cfg.model, cfg.model.encoder
ctm = enc.ctm_aligner
dl = cfg.train_dataloader
_sd = torch.load(CKPT, map_location='cpu', weights_only=False)
_ep = _sd.get('last_epoch', _sd.get('epoch', '?')) if isinstance(_sd, dict) else '?'
_sd = _sd.get('model', _sd)
_cur = model.state_dict()
_keep = {k: v for k, v in _sd.items() if k in _cur and _cur[k].shape == v.shape}
model.load_state_dict(_keep, strict=False)
print('  epoch=%s  载入 %d/%d 键' % (_ep, len(_keep), len(_cur)))


def geo_int(S, dL, dR, fixed):
    """mirror the per-axis rounding of _align_windows_edges; fixed=True uses the upper Li bound."""
    S = float(S)
    if fixed:
        Li = max(2.0, min(S, S + min(0.0, dR) - max(0.0, dL)))
    else:
        Li = max(2.0, min(S, S + dR - dL))
    oi_lo = max(0.0, dL)
    oi_hi = min(S - Li, S - Li + dR)
    if oi_hi < oi_lo:
        Li = max(2.0, S - oi_lo)
        oi_hi = min(S - Li, S - Li + dR)
    oi = min(max(dL, oi_lo), max(oi_lo, oi_hi))
    Lr = max(2.0, Li - (dR - dL))
    Li_i = int(max(2, min(S, round(Li))))
    oi_i = int(max(0, min(S - Li_i, round(oi))))
    Lr_i = int(max(2, min(S, round(Lr))))
    or_i = int(max(0, min(S - Lr_i, round(oi - dL))))
    return oi_i, Li_i, or_i, Lr_i


def geo_real(S, dL, dR, dT, dB):
    z = torch.zeros(1, 1, int(S), int(S))
    e = [torch.tensor([float(v)], dtype=torch.float32) for v in (dL, dR, dT, dB)]
    return type(ctm)._align_windows_edges(z, z, *e, int(S))[2]


def mis_max(o, L, dL, dR, t, s, S):
    q = np.linspace(0.0, float(S), 129)
    ui = o + q * L / float(S)
    mis = (t + s * ui) - dL - q * (dR - dL) / float(S)
    return float(np.abs(mis * (float(S) / max(L, 1e-6))).max())


model.train()
enc.ctm_align_before_fuse = True
loader = DataLoader(Subset(dl.dataset, list(range(N))), batch_size=1, shuffle=False,
                    num_workers=0, collate_fn=dl.collate_fn)

P, G, C, BND, IDE, REAL = [], [], [], [], [], []
RES = {'zero': [], 'ideal': [], 'pred': []}
RESF = {'zero': [], 'ideal': [], 'pred': []}
MIRROR_OK = [0, 0]
PER, CROP, BYPASS, FIRST = [], 0, 0, None

for (ir0, rgb0, _t0) in loader:
    tg = [{'boxes': torch.tensor([[0.5, 0.5, 0.2, 0.2]]), 'labels': torch.tensor([0]),
           'image_id': torch.tensor([0])}]
    try:
        with torch.no_grad():
            model(ir0, rgb0, tg)
    except Exception:
        pass
    w = getattr(enc, '_ctm_win', None)
    e4, g4 = getattr(enc, '_ctm_edge', None), getattr(enc, '_ctm_edge_gt', None)
    c4, b4 = getattr(enc, '_ctm_edge_cen', None), getattr(enc, '_ctm_edge_bnd', None)
    cw = getattr(enc, '_ctm_crop_win', None)
    if w is None or e4 is None or b4 is None:
        print('  !! 缺 _ctm_win/_ctm_edge/_ctm_edge_bnd')
        break
    CROP += int(cw is not None); BYPASS += int(cw is None)
    Sm = float(getattr(enc, '_ctm_edge_S', 0.0))
    st = float(w['stride']); W, H = float(w['W']), float(w['H'])
    tx = float(w['dpx'][0]) * W / (st * float(w['B'][1][0]))
    sx = 1.0 - float(w['A'][1][0]) / float(w['B'][1][0])
    ty = float(w['dpy'][0]) * H / (st * float(w['B'][0][0]))
    sy = 1.0 - float(w['A'][0][0]) / float(w['B'][0][0])
    ide = np.array([tx, ty, tx + sx * Sm, ty + sy * Sm])
    prd = b4[0].detach().cpu().numpy().astype(np.float64)

    def _res(edges, fixed):
        dL, dR, dT, dB = edges[0], edges[2], edges[1], edges[3]
        g = geo_real(Sm, dL, dR, dT, dB)
        m0 = geo_int(Sm, dL, dR, fixed=False)
        m1 = geo_int(Sm, dT, dB, fixed=False)
        MIRROR_OK[0] += int(abs(float(g['oi'][0][0]) - m0[0]) < 1e-6 and
                            abs(float(g['Li'][0][0]) - m0[1]) < 1e-6 and
                            abs(float(g['or'][0][0]) - m0[2]) < 1e-6 and
                            abs(float(g['Lr'][0][0]) - m0[3]) < 1e-6)
        MIRROR_OK[1] += 1
        f0 = geo_int(Sm, dL, dR, fixed=fixed)
        f1 = geo_int(Sm, dT, dB, fixed=fixed)
        _a = (f0[0] - f0[2], f0[0] + f0[1] - f0[2] - f0[3])
        _b = (f1[0] - f1[2], f1[0] + f1[1] - f1[2] - f1[3])
        return (max(mis_max(f0[0], f0[1], _a[0], _a[1], tx, sx, Sm),
                    mis_max(f1[0], f1[1], _b[0], _b[1], ty, sy, Sm)), _a, _b)

    r_z, _, _ = _res([0.0, 0.0, 0.0, 0.0], False)
    r_i, _, _ = _res(ide, False)
    r_p, a_p, b_p = _res(prd, False)
    f_z, _, _ = _res([0.0, 0.0, 0.0, 0.0], True)
    f_i, _, _ = _res(ide, True)
    f_p, _, _ = _res(prd, True)
    RES['zero'].append(r_z); RES['ideal'].append(r_i); RES['pred'].append(r_p)
    RESF['zero'].append(f_z); RESF['ideal'].append(f_i); RESF['pred'].append(f_p)
    PER.append((r_z, r_i, r_p, f_i, f_p, cw is not None))
    P.append(e4[0].detach().cpu().numpy()); G.append(g4[0].detach().cpu().numpy())
    C.append(c4[0].detach().cpu().numpy()); BND.append(prd); IDE.append(ide)
    REAL.append(np.array([a_p[0], b_p[0], a_p[1], b_p[1]]))
    if FIRST is None:
        FIRST = dict(ir=ir0.clone(), rgb=rgb0.clone(), st=st, W=W, H=H, ide=ide, prd=prd)

if not P:
    sys.exit(1)
P, G, C = np.stack(P), np.stack(G), np.stack(C)
BND, IDE, REAL = np.stack(BND), np.stack(IDE), np.stack(REAL)

print('\n== ① 读数口径（loss_ctm_edge 监督的那一堆）单位=格，1 格=%d px ==' % int(FIRST['st']))
print('  %-5s %11s %11s %8s %7s %7s' % ('边', 'pred(质心)', 'gt(质心)', 'MAE', 'corr', 'slope'))
for k in range(4):
    p, g = P[:, k], G[:, k]
    cor = float(np.corrcoef(p, g)[0, 1]) if p.std() > 1e-9 and g.std() > 1e-9 else 0.0
    sl = float(np.polyfit(g, p, 1)[0]) if g.std() > 1e-9 else 0.0
    print('  %-5s %+11.2f %+11.2f %8.2f %7.2f %7.2f'
          % (NAMES[k], p.mean(), g.mean(), np.abs(p - g).mean(), cor, sl))
_e, _ga = np.abs(P - G).mean(), np.abs(G).mean()
print('  ALL: 质心口径 err=%.3f  gt_abs=%.3f  ratio=%.3f（零预测=%.3f；1.0=完全没学到）'
      % (_e, _ga, _e / _ga, _ga))
print('  死区 |读数|<0.5 格 = %.1f%%' % (100.0 * float((np.abs(P) < 0.5).mean())))

print('\n== ② 施加口径 ==')
print('  %-5s %11s %11s %11s %11s' % ('边', '模型给', '算子实现', 'ideal', '|给−实现|'))
for k in range(4):
    print('  %-5s %+11.2f %+11.2f %+11.2f %11.2f'
          % (NAMES[k], BND[:, k].mean(), REAL[:, k].mean(), IDE[:, k].mean(),
             np.abs(BND[:, k] - REAL[:, k]).mean()))
print('  ALL: |给−实现| = %.3f 格（%.1f px）  ← 算子的取整/可行性兜底吃掉了这么多'
      % (np.abs(BND - REAL).mean(), np.abs(BND - REAL).mean() * FIRST['st']))
print('  ALL: |实现−ideal| = %.3f 格    |zero−ideal| = %.3f 格'
      % (np.abs(REAL - IDE).mean(), np.abs(IDE).mean()))
print('  ★ 外推放大：质心 err %.3f → 边界(给) %.3f = %.2f×'
      % (_e, np.abs(BND - IDE).mean(), np.abs(BND - IDE).mean() / max(_e, 1e-9)))
print('  ★ 镜像函数与真算子一致 %d/%d' % (MIRROR_OK[0], MIRROR_OK[1]))

print('\n== ③ 对齐效果：取窗后残差场 |mis| 最大值 ==')
print('  %-14s %14s %14s' % ('取窗方案', '现算子(格/px)', '修正Li(格/px)'))
for nm, key in (('zero 不校正', 'zero'), ('ideal 理想边值', 'ideal'), ('pred 模型读数', 'pred')):
    a = float(np.mean(RES[key])); b = float(np.mean(RESF[key]))
    print('  %-14s %14s %14s' % (nm, '%.3f / %.1f' % (a, a * FIRST['st']),
                                 '%.3f / %.1f' % (b, b * FIRST['st'])))
_z, _i, _p = (float(np.mean(RES[k])) for k in ('zero', 'ideal', 'pred'))
_fz, _fi, _fp = (float(np.mean(RESF[k])) for k in ('zero', 'ideal', 'pred'))
print('  现算子 : pred/zero = %.3f    ideal 地板 = %.3f 格' % (_p / max(_z, 1e-9), _i))
print('  修正Li : pred/zero = %.3f    ideal 地板 = %.3f 格' % (_fp / max(_fz, 1e-9), _fi))
print('  取窗发生 %d 次，旁路 %d 次（%d%%）'
      % (CROP, BYPASS, 100 * BYPASS // max(CROP + BYPASS, 1)))
print('  逐样本 zero→ideal→pred（现算子） / ideal→pred（修正Li）：')
for _i2, (a, b, c, fi_, fp_, d) in enumerate(PER):
    print('    #%-2d  %.2f → %.2f → %.2f   |  %.2f → %.2f %s'
          % (_i2, a, b, c, fi_, fp_, '' if d else '  ← 旁路'))

if WANT_IMG and FIRST:
    try:
        import torch.nn.functional as Fn
        from torchvision.utils import save_image
        f = FIRST
        Hi, Wi = int(f['H']), int(f['W'])
        ir = Fn.interpolate(f['ir'], size=(Hi, Wi), mode='bilinear', align_corners=False)
        rgb = Fn.interpolate(f['rgb'], size=(Hi, Wi), mode='bilinear', align_corners=False)
        ix = np.array([f['ide'][0], f['ide'][2], f['ide'][1], f['ide'][3]]) * f['st']
        px = np.array([f['prd'][0], f['prd'][2], f['prd'][1], f['prd'][3]]) * f['st']
        z = torch.zeros(1)
        wr_i, wi_i, _ = type(ctm)._align_windows_edges(rgb, ir, *[torch.tensor([v]) for v in ix], Wi)
        wr_p, wi_p, _ = type(ctm)._align_windows_edges(rgb, ir, *[torch.tensor([v]) for v in px], Wi)
        wr_z, wi_z, _ = type(ctm)._align_windows_edges(rgb, ir, z, z, z, z, Wi)

        def _n(x):
            x = x[0].mean(0, keepdim=True)
            return (x - x.min()) / (x.max() - x.min() + 1e-6)

        def _gm(x):
            """gradient magnitude: across modalities only structure is comparable"""
            g = x[0].mean(0, keepdim=True)
            gx = torch.zeros_like(g); gy = torch.zeros_like(g)
            gx[..., :, 1:-1] = (g[..., :, 2:] - g[..., :, :-2]) * 0.5
            gy[..., 1:-1, :] = (g[..., 2:, :] - g[..., :-2, :]) * 0.5
            m = (gx * gx + gy * gy).sqrt()
            return m / (m.max() + 1e-6)

        g1 = torch.stack([_n(ir), _n(rgb), _n(wr_z), _n(wr_i), _n(wr_p)], 0).float()
        o1 = os.path.join(O, 'align_compare.png')
        save_image(g1, o1, nrow=5)

        def _ov(wi_, wr_):
            z0 = torch.zeros_like(_gm(wi_))
            return torch.cat([_gm(wi_), _gm(wr_), z0], 0)     # R = IR, G = RGB, so misalignment shows up as split red and green

        g2 = torch.stack([_ov(wi_z, wr_z), _ov(wi_i, wr_i), _ov(wi_p, wr_p)], 0).float()
        o2 = os.path.join(O, 'align_overlay.png')
        save_image(g2, o2, nrow=3)
        print('\n== ④ 对照图 ==\n  %s  （左→右：IR / RGB原始 / 不校正 / 理想边值 / 模型读数）'
              '\n  %s  （梯度幅值叠加 R=IR G=RGB：不校正 / 理想边值 / 模型读数；越灰=越齐，红绿分叉=错位）'
              % (o1, o2))
    except Exception as _e2:
        print('\n  （导出图失败：%s）' % _e2)
print('\nEVAL_ALIGN_DONE')
