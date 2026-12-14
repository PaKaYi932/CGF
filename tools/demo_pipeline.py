#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""single-image walk-through: the training synthesis, the predicted shift, then the applied warp.

facts this tool is built on: in train mode the model first upscales the input to F x F at random
(640 -> 672, say) and synthesises on that frame, with the IR window centred at [M, M+A) and the
RGB window the same size but offset by (dpx, dpy); both are resized back to F x F, with
M = c1*stride + 1 = 25, A = F - 2M and m = F/A. between the windows the relation is a pure
translation plus one common upscale, so phase correlation is exact on the windows and inaccurate
on the resized frames, whose fields of view differ. enc._ctm_shift is this sample's exact offset
in F-frame pixels, enc._ctm_shift_gt_cells the training label.

usage: python tools/demo_pipeline.py -c <cfg> -r <ckpt> --dpx 16 --dpy -8 --device cpu --out demo_out
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src.core import YAMLConfig


# ----------------------------------------------------------------- forced RNG
class ForceShift(object):
    def __init__(self, B, dpx, dpy):
        self.B, self.dpx, self.dpy = B, dpx, dpy

    def __enter__(self):
        self._ri, self._rd = torch.randint, torch.rand
        B = self.B
        sx, sy = (1 if self.dpx >= 0 else 0), (1 if self.dpy >= 0 else 0)

        def randint(a, b, size, **kw):
            if tuple(size) == (B, 2):
                dev = kw.get('device', 'cpu')
                if int(a) == 0 and int(b) == 2:
                    return torch.tensor([[sx, sy]] * B, dtype=torch.long, device=dev)
                return torch.tensor([[max(1, abs(int(self.dpx))), max(1, abs(int(self.dpy)))]],
                                    dtype=torch.long, device=dev).expand(B, 2).contiguous()
            return self._ri(a, b, size, **kw)

        def rand(*size, **kw):
            if tuple(size) == (B, 2):
                return torch.zeros(B, 2, device=kw.get('device', 'cpu'))
            return self._rd(*size, **kw)

        torch.randint, torch.rand = randint, rand
        return self

    def __exit__(self, *a):
        torch.randint, torch.rand = self._ri, self._rd
        return False


class RecInterp(object):
    """record the input and output of 4-D interpolate, to capture the model's internal upscale."""

    def __enter__(self):
        self._f = torch.nn.functional.interpolate
        self.calls = []
        f_orig = self._f

        def wrapped(input, size=None, scale_factor=None, mode='nearest', align_corners=None,
                    recompute_scale_factor=None, antialias=False):
            out = f_orig(input, size=size, scale_factor=scale_factor, mode=mode,
                         align_corners=align_corners,
                         recompute_scale_factor=recompute_scale_factor, antialias=antialias)
            if input.dim() == 4 and size is not None and not torch.is_tensor(size) \
                    and len(tuple(size)) == 2:
                self.calls.append((input.detach().clone(), out.detach().clone(),
                                   tuple(int(v) for v in size)))
            return out

        torch.nn.functional.interpolate = wrapped
        return self

    def __exit__(self, *a):
        torch.nn.functional.interpolate = self._f
        return False


# ----------------------------------------------------------------- helpers
def grey(x):
    g = x.mean(dim=1, keepdim=True)
    return ((g - g.mean()) / (g.std() + 1e-6))[0, 0]


def edge01(x):
    g = grey(x)[None, None]
    gx = torch.zeros_like(g); gy = torch.zeros_like(g)
    gx[..., :, 1:-1] = g[..., :, 2:] - g[..., :, :-2]
    gy[..., 1:-1, :] = g[..., 2:, :] - g[..., :-2, :]
    e = torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)[0, 0]
    return (e / (e.max() + 1e-9)).detach().cpu().numpy()


def pc_px(a, b):
    ea = np.abs(grey(a).detach().cpu().numpy())
    eb = np.abs(grey(b).detach().cpu().numpy())
    A, B = np.fft.rfft2(ea), np.fft.rfft2(eb)
    R = A * np.conj(B); R /= (np.abs(R) + 1e-9)
    c = np.fft.irfft2(R, s=ea.shape)
    H, W = ea.shape
    y, x = np.unravel_index(int(np.argmax(c)), c.shape)
    y = int(y) - H if y > H // 2 else int(y)
    x = int(x) - W if x > W // 2 else int(x)
    return np.array([x, y], float), float(c.max()) / (float(np.median(np.abs(c))) + 1e-9)


def shift_px(x, dx, dy):
    B, C, H, W = x.shape
    gx = torch.arange(W, dtype=x.dtype, device=x.device)
    gy = torch.arange(H, dtype=x.dtype, device=x.device)
    nx = ((2.0 * gx + 1.0) / W - 1.0)[None, None, :] - 2.0 * dx / W
    ny = ((2.0 * gy + 1.0) / H - 1.0)[None, :, None] - 2.0 * dy / H
    grid = torch.stack([nx.expand(B, H, W), ny.expand(B, H, W)], -1)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)


def overlay(ax, a, b, title):
    e_a, e_b = edge01(a), edge01(b)
    ax.imshow(np.clip(np.stack([e_a, e_b, np.zeros_like(e_a)], -1) * 1.5, 0, 1),
              interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=8.5)


def draw_boxes(ax, boxes):
    for cx, cy, w, h in boxes:
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False,
                               edgecolor='#00ff00', lw=1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', '--config',
                    default='configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_warp_restore.yml')
    ap.add_argument('-r', '--ckpt', default=None)
    ap.add_argument('--dpx', type=int, default=16, help='合成：RGB 窗向右偏移 px（符号即方向）')
    ap.add_argument('--dpy', type=int, default=-8)
    ap.add_argument('--sample', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default='demo_out')
    ap.add_argument('--same-modal', dest='same_modal', action='store_true', default=True,
                    help='IR 与 RGB 用同一张图（默认开）⇒ 相位相关残差精确，便于判 warp 方向')
    ap.add_argument('--cross-modal', dest='same_modal', action='store_false',
                    help='用真实跨模态对（残差测量不可靠，仅供看外观）')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)

    cfg = YAMLConfig(args.config)
    model = cfg.model.to(dev)
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location='cpu')
        sd = sd.get('model', sd.get('ema', sd))
        miss, unexp = model.load_state_dict(sd, strict=False)
        print('载入 %s：缺 %d / 多 %d' % (os.path.basename(args.ckpt), len(miss), len(unexp)))
    enc, ctm = model.encoder, model.encoder.ctm_aligner
    stride = float(getattr(ctm, 'stride', 8))

    ir0 = rgb0 = tg = None
    for (a, b, c) in cfg.val_dataloader:
        ir0 = a[args.sample:args.sample + 1].to(dev)
        rgb0 = b[args.sample:args.sample + 1].to(dev)
        tg = c[args.sample]
        break
    if args.same_modal:
        rgb0 = ir0.clone()                     # same content, so the only misalignment comes from the synthesis
        print('[模式] same-modal：IR 与 RGB 使用同一张图，仅由合成造成错位（残差测量精确）')
    tgt = {'boxes': tg['boxes'].clone(), 'labels': tg['labels'].clone()}

    cap = {}
    h1 = model.backbone.register_forward_pre_hook(
        lambda m, a: cap.setdefault('synth', (a[0].clone(), a[1].clone())) or None)
    h2 = ctm.register_forward_pre_hook(
        lambda m, a: cap.setdefault('feat', (a[0].clone(), a[1].clone())) or None)

    model.train()
    rec = RecInterp()
    with ForceShift(ir0.shape[0], args.dpx, args.dpy), rec:
        model(ir0, rgb0, [tgt])
    h1.remove(); h2.remove()
    model.eval()

    syn_ir, syn_rgb = cap['synth']
    f_rgb, f_ir = cap['feat']
    k = ctm.final_shift_cells()
    k = k.detach().float().cpu().numpy()[0] if k is not None else np.zeros(2)
    label = enc._ctm_shift_gt_cells.detach().float().cpu().numpy()[0]
    boxes = tgt['boxes'].detach().cpu().numpy()

    # ---- locate the model's internal upscale and keep that frame ----
    in_hw = int(ir0.shape[-1])
    frame_ir = frame_rgb = None
    tgt_hw = tuple(syn_ir.shape[-2:])
    for (inp, outp, sz) in rec.calls:
        if tuple(inp.shape[-2:]) == (in_hw, in_hw) and tuple(outp.shape[-2:]) == tgt_hw:
            if frame_ir is None:
                frame_ir = outp
            elif frame_rgb is None:
                frame_rgb = outp
                break
    if frame_ir is None or frame_rgb is None:
        frame_ir, frame_rgb = ir0, rgb0
    HF, WF = int(frame_ir.shape[-2]), int(frame_ir.shape[-1])

    # ---- take windows on that frame with the formula from rtdetr.py ----
    dmax = int(getattr(enc, 'ctm_shift_cells', (1, 3))[1]) * int(stride)
    M = dmax + 1
    A = min(HF - 2 * M, HF - 2 * dmax)
    dpx_eff = float(enc._ctm_shift[0, 0]) * (WF - 1) / 2.0
    dpy_eff = float(enc._ctm_shift[0, 1]) * (HF - 1) / 2.0
    dpx_i = int(max(-M, min(M, round(dpx_eff))))
    dpy_i = int(max(-M, min(M, round(dpy_eff))))
    ox = min(max(0, M + dpx_i), max(0, WF - A))
    oy = min(max(0, M + dpy_i), max(0, HF - A))
    w_ir = frame_ir[:, :, M:M + A, M:M + A]
    w_rgb = frame_rgb[:, :, oy:oy + A, ox:ox + A]
    m = float(HF) / float(A)
    _chk = F.interpolate(w_ir, size=(HF, WF), mode='bilinear', align_corners=False)
    _dchk = float((_chk - syn_ir).abs().max())
    print('\n[合成] 放大帧 %dx%d  M=%d  窗 %dx%d  偏移(%+d,%+d) px  m=%.4f'
          % (HF, WF, M, A, A, dpx_i, dpy_i, m))
    print('[自检] 重放窗 resize 回去 vs 模型实收合成图  max|Δ| = %.2e  %s'
          % (_dchk, '✓ 与训练合成逐位一致' if _dchk < 1e-4 else '✗ 几何重放有误'))

    s0, sg0 = pc_px(w_rgb, w_ir)
    k_px = k * stride / m
    s_k, sgk = pc_px(shift_px(w_rgb, k_px[0], k_px[1]), w_ir)
    s_mk, sgm = pc_px(shift_px(w_rgb, -k_px[0], -k_px[1]), w_ir)
    ok = (np.abs(s_k).max() < 2.0) and (np.abs(s_mk).max() > 1.4 * np.abs(s0).max())

    print('\n================ 全流程数值链 ================')
    print('① 合成窗偏移        = (%+d, %+d) px  ⇒ RGB 内容位移 d = (%+d, %+d) px'
          % (dpx_i, dpy_i, -dpx_i, -dpy_i))
    print('② 实测残余(未 warp) = (%+.1f, %+.1f) px [%.1fσ]  ← 应与 ① 一致' % (s0[0], s0[1], sg0))
    print('③ 训练标签(应为修正)= (%+.2f, %+.2f) 格' % (label[0], label[1]))
    print('④ 模块预测 k        = (%+.2f, %+.2f) 格 = (%+.1f, %+.1f) px(帧内)' % (k[0], k[1], k_px[0], k_px[1]))
    print('   k − 标签         = (%+.2f, %+.2f) 格' % (k[0] - label[0], k[1] - label[1]))
    print('⑤ warp 施加后残余：')
    print('   未 warp = (%+.1f, %+.1f) px [%.1fσ]' % (s0[0], s0[1], sg0))
    print('   warp(k) = (%+.1f, %+.1f) px [%.1fσ]   ← 应≈0' % (s_k[0], s_k[1], sgk))
    print('   warp(−k)= (%+.1f, %+.1f) px [%.1fσ]   ← 应更大' % (s_mk[0], s_mk[1], sgm))
    print('⑥ 结论：预测 %s ；warp 方向 %s'
          % ('正确 ✓' if np.abs(k - label).max() < 0.6 else '偏差偏大 ✗',
             '正确 ✓' if ok else '可疑 ✗'))
    print('==============================================\n')

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4), dpi=125)
    axes[0][0].imshow(np.clip(grey(syn_ir).detach().cpu().numpy(), -2, 2) * .25 + .5, cmap='gray')
    draw_boxes(axes[0][0], boxes)
    axes[0][0].set_title('(1) IR input to the model\n[synth: centered window] + GT boxes', fontsize=8.5)
    axes[0][1].imshow(np.clip(grey(syn_rgb).detach().cpu().numpy(), -2, 2) * .25 + .5, cmap='gray')
    draw_boxes(axes[0][1], boxes)
    axes[0][1].set_title('(2) RGB input to the model\n[synth: window offset %+d,%+d px]' % (dpx_i, dpy_i),
                         fontsize=8.5)
    for a_ in (axes[0][0], axes[0][1]):
        a_.set_xticks([]); a_.set_yticks([])
    txt = ('mode: %s\n\n'
           'STEP 1  SYNTHESIS (identical to training)\n'
           '  enlarged frame %dx%d,  M=%d,  window %dx%d\n'
           '  RGB window offset dpx,dpy = (%+d, %+d) px\n'
           '  => RGB content displaced  d = (%+d, %+d) px\n'
           '  resize factor m = %.4f\n'
           '  self-check vs model input: max|d| = %.1e\n\n'
           'STEP 2  MEASURE (phase corr. on the windows)\n'
           '  residual before warp = (%+.1f, %+.1f) px [%.1f]\n\n'
           'STEP 3  MODULE PREDICTION (C3 cells)\n'
           '  label (gt, = correction) = (%+.2f, %+.2f)\n'
           '  k = final_shift_cells()  = (%+.2f, %+.2f)\n'
           '  k - label                = (%+.2f, %+.2f)\n'
           '  k in frame px            = (%+.1f, %+.1f)\n\n'
           'STEP 4  WARP APPLIED\n'
           '  no warp  resid = (%+.1f, %+.1f) px [%.1f]\n'
           '  warp(k)  resid = (%+.1f, %+.1f) px [%.1f]  <- ~0\n'
           '  warp(-k) resid = (%+.1f, %+.1f) px [%.1f]  <- grows\n\n'
           '=> prediction %s ;  warp direction %s'
           % ('same image for IR and RGB (residual measurable)' if args.same_modal
              else 'real cross-modal pair (residual NOT reliable)',
              HF, WF, M, A, A, dpx_i, dpy_i, -dpx_i, -dpy_i, m, _dchk,
              s0[0], s0[1], sg0, label[0], label[1], k[0], k[1],
              k[0] - label[0], k[1] - label[1], k_px[0], k_px[1],
              s0[0], s0[1], sg0, s_k[0], s_k[1], sgk, s_mk[0], s_mk[1], sgm,
              'OK' if np.abs(k - label).max() < 0.6 else 'OFF',
              'CORRECT' if ok else 'SUSPECT'))
    axes[0][2].axis('off')
    axes[0][2].text(0.0, 1.0, txt, va='top', ha='left', fontsize=8.0, family='monospace')

    overlay(axes[1][0], w_ir, w_rgb,
            '(3) windows BEFORE warp\nresid = (%+.1f, %+.1f) px' % (s0[0], s0[1]))
    overlay(axes[1][1], w_ir, shift_px(w_rgb, k_px[0], k_px[1]),
            '(4) AFTER warp(k)  [what the model applies]\nresid = (%+.1f, %+.1f) px'
            % (s_k[0], s_k[1]))
    overlay(axes[1][2], w_ir, shift_px(w_rgb, -k_px[0], -k_px[1]),
            '(5) AFTER warp(-k)  [the wrong way]\nresid = (%+.1f, %+.1f) px'
            % (s_mk[0], s_mk[1]))
    fig.suptitle('full pipeline: training-identical synthesis -> module prediction -> warp'
                 '   |   red=IR edges, green=RGB edges, yellow=aligned   |   %s'
                 % (os.path.basename(args.ckpt) if args.ckpt else 'random init'), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    p = os.path.join(args.out, 'demo_pipeline.png')
    fig.savefig(p); plt.close(fig)
    print('图已保存：%s' % p)


if __name__ == '__main__':
    main()
