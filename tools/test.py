# -*- coding: utf-8 -*-
"""CTM 位移估计诊断工具（对应当前流程：CrossModalGeomAttn + 纯几何读数）

输出五类信息：

A) 位移预测（核心）
   · 真值（--shift 换算成"格"）vs 预测的【总位移】，误差（格 / 像素）
   · 逐轮收敛：4 轮里总位移怎么走
   · 【5x5 逐区域位移场】：每个区域各自预测了多少、置信度多少、哪些被过滤丢掉
   · 过滤汇总过程：**无权重** median / MAD（与模块内部一致）/ 保留比例 / 加权平均复算校验
B) 响应图
   · 每轮的完整互匹配响应图（IR / RGB 两侧），分区统计（每块独立 softmax ⇒ 各自有峰）
C) 思考步骤
   · 逐轮的：总位移、区域离散度、保留比例、方向头判定
D) 逐 token 对应置信度图
   · ctm._attn_map_ir / _attn_map_rgb（[B,1,Hc,Wc] 列质量图）与输入对并排
   · 数值摘要：max / 熵 / 峰值位置（格）
E) "机制判据" --scan（最重要）
   · 把 RGB 的 C3 特征整体 roll k 格（两个方向网格都 roll k）；roll(+k) ⇔ 真值 d = −k 格
   · 理想：预测 vs −k 的斜率 ≈ +1、相关 ≈ +1（阈值 |slope−1|<=0.3 且 corr>=0.9）
   · 逐轴 PASS / FAIL

用法（-c/-r 与仓库其它入口一致）:
  python tools/test.py -c <cfg> -r <ckpt> [--ir .. --rgb ..] [--shift 8,-16]
  python tools/test.py -c <cfg> -r <ckpt> --scan 0,2,-2,5,-5
"""

# STATUS: PAPER — single-image inference and synthetic-misalignment diagnostics.
# ---------------------------------------------------------------------------
# Loads one checkpoint, runs one IR/RGB pair and reports: detections, the offset field,
# per-token correspondence maps and region-wise statistics. --shift dx,dy injects a known
# misalignment so the estimated displacement can be checked against it.
# ---------------------------------------------------------------------------
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.core import YAMLConfig

CLASSES = {}
X_NAME = {0: '0', 1: 'L', 2: 'R'}          # dx 轴：0=无 1=负(左) 2=正(右)
Y_NAME = {0: '0', 1: 'U', 2: 'D'}          # dy 轴：0=无 1=负(上) 2=正(下)


def class_names(cfg):
    try:
        import json
        ann = cfg.yaml_cfg['val_dataloader']['dataset']['ann_file']
        return {int(c['id']): str(c['name']) for c in json.load(open(ann))['categories']}
    except Exception:
        return {}


def build(cfg_path, ckpt, device='cuda'):
    cfg = YAMLConfig(cfg_path)
    model = cfg.model.to(device).eval()
    enc = model.encoder
    with torch.no_grad():                                   # 预热 lazy 参数
        pyr = [torch.randn(1, c, s, s, device=device) for c, s in ((512, 80), (1024, 40), (2048, 20))]
        enc(pyr, [t.clone() for t in pyr])
    if ckpt and os.path.exists(ckpt):
        sd = torch.load(ckpt, map_location=device, weights_only=False)
        sd = sd.get('model', sd)
        cur = model.state_dict()
        keep, bad = {}, []                                  # bad: 名字在 ckpt 里但形状/键不匹配
        for k, v in sd.items():
            if k in cur and cur[k].shape == v.shape:
                keep[k] = v
            else:
                bad.append(k)
        missing, unexpected = model.load_state_dict(keep, strict=False)
        # 容错报告：CTM 分支被重写过 ⇒ 缺键/多键是预期内的，不许中断
        print('ckpt %s：%d/%d 张量形状匹配（CTM %d 个）'
              % (os.path.basename(ckpt), len(keep), len(sd),
                 len([k for k in keep if 'ctm_aligner' in k])))
        if len(keep) != len(sd):
            ctm_bad = [k for k in bad if 'ctm_aligner' in k]
            print('  形状不匹配未载入 %d 个（CTM %d 个）%s'
                  % (len(bad), len(ctm_bad), ('，例：' + ', '.join(bad[:3])) if bad else ''))
        if missing:
            _m = [k for k in missing if 'ctm_aligner' in k]
            print('  模型缺权 %d 个（CTM %d 个；模块已重写，属预期）%s'
                  % (len(missing), len(_m), ('，例：' + ', '.join(sorted(missing)[:3])) if missing else ''))
        if unexpected:
            print('  模型多权 %d 个（ckpt 里有、当前模型没有）' % len(unexpected))
    return cfg, model, enc


def load_img(path, size):
    img = Image.open(path).convert('RGB').resize((size, size), Image.BILINEAR)
    return img, T.ToTensor()(img).unsqueeze(0)


def synth(x_ir, x_rgb, dpx, dpy, M):
    """训练同款合成：IR 基准窗口 + RGB 偏移窗口，一起 resize 回原尺寸。"""
    H, W = x_ir.shape[2], x_ir.shape[3]
    Hc, Wc = H - 2 * M, W - 2 * M
    ir = x_ir[..., M:M + Hc, M:M + Wc]
    rgb = x_rgb[..., M + dpy:M + dpy + Hc, M + dpx:M + dpx + Wc]
    return (F.interpolate(ir, size=(H, W), mode='bilinear', align_corners=False),
            F.interpolate(rgb, size=(H, W), mode='bilinear', align_corners=False))


def boxes_on(ax, np_img, boxes, labels, scores, title, color='lime'):
    ax.imshow(np_img)
    ax.set_title(title, fontsize=9)
    ax.axis('off')
    for (x1, y1, x2, y2), lb, sc in zip(boxes, labels, scores):
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=1.3))
        ax.text(x1, max(y1 - 3, 8), '%s %.2f' % (CLASSES.get(int(lb), str(int(lb))), sc),
                color=color, fontsize=6, va='bottom')


def soft_argmax(m):
    p = m / (m.sum() + 1e-12)
    H, W = m.shape
    xs = torch.arange(W, device=m.device, dtype=torch.float32).view(1, W)
    ys = torch.arange(H, device=m.device, dtype=torch.float32).view(H, 1)
    return float((p * xs).sum()), float((p * ys).sum())


def conc_of(v):
    p = (v / (v.sum() + 1e-12)).reshape(-1)
    return 0.0 if p.numel() <= 1 else float(1 - (-(p * torch.log(p + 1e-12)).sum() / np.log(p.numel())))


def map_stats(m, name):
    """[H,W] 列质量图 → dict（max / 归一化熵 / 峰值位置，单位=格）。"""
    m = m.float()
    tot = float(m.sum()) + 1e-12
    p = (m / tot).reshape(-1)
    ent = float(-(p * (p + 1e-12).log()).sum() / np.log(p.numel()))
    px, py = soft_argmax(m)
    return {'name': name, 'shape': tuple(m.shape), 'max': float(m.max()),
            'mean': float(m.mean()), 'entropy': ent, 'peak': (px, py)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', '-c', default='configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train2.yml')
    ap.add_argument('--checkpoint', '-r', default='')
    ap.add_argument('--ir', default='datasets/align_flir/images/data_ir/FLIR_02000.jpeg')
    ap.add_argument('--rgb', default='datasets/align_flir/images/data_rgb/FLIR_02000.jpeg')
    ap.add_argument('--size', type=int, default=640)
    ap.add_argument('--shift', default='0,0', help='合成错位 dx,dy（px）；真值 = (dx,dy)/stride 格')
    ap.add_argument('--random-shift', action='store_true')
    ap.add_argument('--scan', default='', help='机制判据：逗号分隔的 roll 格数（|k|<=5），如 0,2,-2,5,-5')
    ap.add_argument('--threshold', type=float, default=0.4)
    ap.add_argument('--topk', type=int, default=5)
    ap.add_argument('--out', default='')
    ap.add_argument('--scan-ktol', type=float, default=5.0, help='--scan 允许的最大 |k|（格；默认 5，模块 max_step=6）')
    ap.add_argument('--slope-tol', type=float, default=0.3, help='--scan 斜率容差：|slope-1|<=tol 为 PASS')
    ap.add_argument('--corr-min', type=float, default=0.9, help='--scan 相关阈值：corr>=该值为 PASS')
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg, model, enc = build(args.config, args.checkpoint, dev)
    global CLASSES
    CLASSES = class_names(cfg)
    ctm = enc.ctm_aligner
    is_shiftnet = hasattr(ctm, '_shift_disp_cells')
    S = args.size
    cells = getattr(enc, 'ctm_shift_cells', (1, 3))
    stride = int(enc.feat_strides[enc.ctm_level])
    dmin, dmax = int(cells[0]) * stride, int(cells[1]) * stride
    M = dmax + 1
    if args.random_shift:
        rng = np.random.RandomState(0)
        p = float(getattr(enc, 'ctm_shift_prob', 2 / 3))

        def ax_():
            if rng.rand() < p:
                mg = int(rng.randint(dmin, dmax + 1))
                return mg if rng.rand() < 0.5 else -mg
            return 0
        dpx, dpy = ax_(), ax_()
    else:
        dpx, dpy = [int(v) for v in args.shift.split(',')]
    dpx, dpy = int(np.clip(dpx, -dmax, dmax)), int(np.clip(dpy, -dmax, dmax))
    cls_x = 0 if dpx == 0 else (1 if dpx < 0 else 2)
    cls_y = 0 if dpy == 0 else (1 if dpy < 0 else 2)
    gt_cells = (dpx / stride, dpy / stride)

    _, x_ir = load_img(args.ir, S)
    _, x_rgb = load_img(args.rgb, S)
    ir, rgb = synth(x_ir.to(dev), x_rgb.to(dev), dpx, dpy, M)

    # ---------------- 0) 配置 ----------------
    print('\n=== 0) 模型配置 ===')
    print('  模块类型 = %s' % type(ctm).__name__)
    print('  ctm_level=%d (stride %d)  输入特征 %d 通道' % (enc.ctm_level, stride, ctm.in_channels))
    if is_shiftnet:
        print('  rounds=%d  region_px=%d → rp=%d 格  G=%d  R=%d 区  attn_grid=%d'
              % (ctm.rounds, ctm.region_px, ctm.rp, ctm.G, ctm.G * ctm.G, ctm.attn_grid))
        print('  q_scope=%s  q_win=%d  logit_gain=%.1f  pe_scale=%.4f  filter_k=%.2f'
              % (getattr(ctm, 'q_scope', 'n/a'), getattr(ctm, 'q_win', -1),
                 float(getattr(ctm, 'attn_gain', getattr(ctm, 'logit_gain', torch.tensor(0.0)))),
                 float(getattr(ctm, 'pe_scale', float('nan'))),
                 float(getattr(ctm, 'filter_k', float('nan')))))
    else:
        print('  n_blocks=%d  points_per_block=%d  n_points=%d' %
              (ctm.n_blocks, ctm.points_per_block, ctm.n_points))
        print('  PE=%s  pe_scale=%.4f' % (ctm.positional_embedding_type, float(ctm.pe_scale)))
    # 新模块（CrossModalGeomAttn）专属超参
    if hasattr(ctm, 'd_k'):
        _extra = []
        for _k, _f in (('shift_dmax', '%.2f'), ('soft_max', '%.2f'), ('lam_floor', '%.2f'),
                       ('max_step', '%.2f')):
            _v = getattr(ctm, _k, None)
            if _v is not None:
                _extra.append('%s=' % _k + (_f % float(_v)))
        print('  d_k=%d  q_stride=%d  ' % (ctm.d_k, ctm.q_stride) + '  '.join(_extra))
    else:
        print('  （该模块无 d_k / q_stride / max_step / lam_floor / cls_thr 字段）')

    # ---------------- 1) 检测 ----------------
    ctm.keep_attn_maps = True
    with torch.no_grad():
        outs = model(ir, rgb)
        res = cfg.postprocessor(outs, torch.tensor([[S, S]], device=dev))[0]
        # ★ cropwin：预测框在【对齐后帧】，反变换回原帧再画/再评
        enc0 = getattr(getattr(model, 'module', model), 'encoder', None)
        if enc0 is not None and getattr(enc0, '_ctm_crop_win', None) is not None:
            res['boxes'] = enc0.cropwin_inverse_boxes(res['boxes'], 0, float(S), float(S))
    ctm.keep_attn_maps = False

    # ★ 快照：必须在 --scan 之前。--scan 会重跑 enc(...)，把所有 _shift_*/_attn_* 缓冲
    #   覆盖成 roll 的那一趟；不在这里 clone，下面的控制台和所有图都会变成 scan 的最后一趟。
    snap = {}
    if is_shiftnet:
        R_all = ctm._shift_regions.clone()                       # v1: [B,R,T,2] / cropalign: [B,R,2]
        C_all = ctm._shift_conf.clone()                          # v1: [B,R,T]   / cropalign: [B,R]
        _rl = R_all[0, :, -1, :] if R_all.dim() == 4 else R_all[0]
        _cl = C_all[0, :, -1] if C_all.dim() == 3 else C_all[0]
        _ra = getattr(ctm, '_resid_all', None)
        _ra = None if _ra is None else _ra.detach().clone()
        snap = {
            'disp_cells': ctm._shift_disp_cells.clone(),         # [B,2]
            'disp_px': ctm._shift_disp_px.clone(),
            'regions': R_all,
            'regions_last': _rl.clone(),                         # [R,2]
            'conf_last': _cl.clone(),                            # [R]
            'keep': ctm._shift_keep.clone(),                     # [B,R]
            'disp_all': ctm._shift_disp_all.clone(),             # [B,2,T]
            'resid_all': _ra,
            'flow_w': getattr(ctm, '_flow_w', None),
            'flow_d1': getattr(ctm, '_flow_d1', None),
            'flow_d2': getattr(ctm, '_flow_d2', None),
            'agree': getattr(ctm, '_region_agree', None),
            'lam': getattr(ctm, '_region_lam', None),
            'sharp1': getattr(ctm, '_sharp_lam1', None),
            'sharp2': getattr(ctm, '_sharp_lam2', None),
        }
    _maps_ir_s = getattr(ctm, '_attn_maps_ir_all', [])
    _maps_rgb_s = getattr(ctm, '_attn_maps_rgb_all', [])
    snap['amap_ir'] = None if getattr(ctm, '_attn_map_ir', None) is None \
        else ctm._attn_map_ir.detach().clone()          # 末轮 [B,1,Hc,Wc]
    snap['amap_rgb'] = None if getattr(ctm, '_attn_map_rgb', None) is None \
        else ctm._attn_map_rgb.detach().clone()
    snap['map_ir_last'] = None if not _maps_ir_s else _maps_ir_s[-1].detach().clone()
    snap['map_rgb_last'] = None if not _maps_rgb_s else _maps_rgb_s[-1].detach().clone()
    snap['n_rounds'] = len(_maps_ir_s) or int(getattr(ctm, 'rounds', 1))

    keep = res['scores'] >= args.threshold
    boxes = res['boxes'][keep].cpu().numpy()
    labels = res['labels'][keep].cpu().numpy()
    scores = res['scores'][keep].cpu().numpy()
    print('\n=== 1) 检测（阈值 %.2f）===' % args.threshold)
    print('  框数 %d；按类：%s' % (len(boxes),
          {CLASSES.get(int(k), str(int(k))): int((labels == k).sum()) for k in np.unique(labels)} or '无'))

    # ---------------- 2) 位移预测 ----------------
    print('\n=== 2) 位移预测（核心；以下全部读【主前向 --shift 那一趟】的快照）===')
    print('  合成错位 dx=%d dy=%d px  →  真值 = (%+.2f, %+.2f) 格' % (dpx, dpy, gt_cells[0], gt_cells[1]))
    g = ctm.G if is_shiftnet else 1
    if is_shiftnet:
        d = snap['disp_cells'][0]
        print('  预测总位移 = (%+.3f, %+.3f) 格 = (%+.2f, %+.2f) px'
              % (d[0], d[1], d[0] * stride, d[1] * stride))
        print('  误差 = (%.3f, %.3f) 格 / 平均 %.2f px   （恒预测 0 的基线 = %.1f px）'
              % (abs(d[0] - gt_cells[0]), abs(d[1] - gt_cells[1]),
                 float((d - torch.tensor(gt_cells, device=dev)).abs().mean()) * stride,
                 0.7 * (dmin + dmax) / 2))
        R = snap['regions_last']                             # [R,2]
        C = snap['conf_last']                                # [R]
        K = snap['keep'][0]                                  # [R]
        print('  逐区域（%d 个）：位移离散度=%.3f 格   置信度 %.3f~%.3f   保留 %d/%d'
              % (R.shape[0], float(R.std(0).mean()), float(C.min()), float(C.max()),
                 int(K.sum()), R.shape[0]))
        print('  5x5 区域位移场（dx 格）：')
        for i in range(g):
            print('    ' + ' '.join('%+6.2f' % v for v in R[i * g:(i + 1) * g, 0].tolist()))
        print('  5x5 区域位移场（dy 格）：')
        for i in range(g):
            print('    ' + ' '.join('%+6.2f' % v for v in R[i * g:(i + 1) * g, 1].tolist()))
        print('  5x5 过滤掩码（1=保留）：')
        for i in range(g):
            print('    ' + ' '.join('%6d' % int(v) for v in K[i * g:(i + 1) * g].tolist()))
        print('  逐轮总位移（格）：' + '  '.join(
            '(%+.2f,%+.2f)' % (a, b) for a, b in snap['disp_all'][0].t().tolist()))

    # ------------- 2b) 汇总统计复算（无权重 median / MAD，与模块一致）-------------
    if is_shiftnet:
        _v = snap['regions_last'].to(torch.float32)                          # [R,2]
        _med = _v.median(dim=0).values                                       # [R,2]→[2]
        _dev = (_v - _med.unsqueeze(0)).abs().sum(-1)                        # [R]
        _mad = _dev.median()
        _k = (_dev <= _mad * float(ctm.filter_k) + 1e-3).float()
        _w = snap['conf_last'].to(torch.float32) * _k
        _sw = float(_w.sum())
        _d_re = (_v * _w.unsqueeze(-1)).sum(0) / max(_sw, 1e-6)
        _d_mod = snap['disp_cells'][0]
        _d_use = _d_re if _sw > 1e-6 else _med
        _dd = float((_d_use - _d_mod).abs().max())
        print('  ---- 2b) 跨区域汇总复算（无权重 median / MAD；置信度只用于最后加权平均）----')
        print('  无权重 median = (%+.3f, %+.3f) 格；无权重 MAD = %.3f 格；filter_k=%.2f'
              % (_med[0], _med[1], _mad, ctm.filter_k))
        print('  逐区域偏离=%.3f~%.3f 格  复算保留 %d/%d（模块 %d/%d）'
              % (float(_dev.min()), float(_dev.max()), int(_k.sum()), _k.numel(),
                 int(snap['keep'][0].sum()), snap['keep'].shape[1]))
        print('  复算加权平均 = (%+.3f, %+.3f) 格  vs  模块输出 = (%+.3f, %+.3f) 格  |Δ|max=%.2e  → %s'
              % (_d_use[0], _d_use[1], _d_mod[0], _d_mod[1], _dd,
                 '一致' if _dd < 1e-4 else '【不一致，检查过滤/加权口径】'))
        if getattr(ctm, 'lam_floor', None) is not None:
            print('  兜底分支（保留数=0 时用中位数）本次%s触发' % ('【会】' if _sw <= 1e-6 else '不会'))

    # ---------------- 3) 响应图 ----------------
    print('\n=== 3) 响应图（读主前向 --shift 那一趟）===')
    ni = int(snap['n_rounds'])
    A_ir, A_rgb = ctm._attn_rgb_all[0], ctm._attn_ir_all[0]      # [L, T]
    for t in range(min(ni, A_ir.shape[-1])):
        a = A_ir[:, t].reshape(ctm.attn_grid, ctm.attn_grid)
        print('  round %d  响应图 IR [%dx%d]  浓度=%.6f  峰位=(%.1f, %.1f)'
              % (t, ctm.attn_grid, ctm.attn_grid, conc_of(a), *soft_argmax(a)))
    print('  （浓度 0=完全均匀；峰位=soft-argmax，均匀图必然落在图心）')
    maps_ir = [m[0, 0] for m in ctm._attn_maps_ir_all] if ctm._attn_maps_ir_all else []
    maps_rgb = [m[0, 0] for m in ctm._attn_maps_rgb_all] if ctm._attn_maps_rgb_all else []

    # ---------------- 4) 逐 token 对应置信度图 ----------------
    print('\n=== 4) 逐 token 对应置信度图（ctm._attn_map_ir / _attn_map_rgb）===')
    print('  每张图 = 注意力【列质量】：该模态每个 token 被对方模态（按 query 可信度加权）读到的概率质量')
    map_stats_ir = map_stats_rgb = None
    if snap['amap_ir'] is None or snap['amap_rgb'] is None:
        print('  ⚠ 当前模块（%s）没有 _attn_map_ir/_attn_map_rgb，跳过本节的图与摘要'
              % type(ctm).__name__)
    else:
        map_stats_ir = map_stats(snap['amap_ir'][0, 0], 'IR (IR token read by RGB queries)')
        map_stats_rgb = map_stats(snap['amap_rgb'][0, 0], 'RGB (RGB token read by IR queries)')
        for st in (map_stats_ir, map_stats_rgb):
            print('  %-38s [%dx%d]  max=%.3e  均值=%.3e  归一化熵=%.4f  峰位=(%.2f, %.2f) 格'
                  % (st['name'], st['shape'][0], st['shape'][1], st['max'], st['mean'],
                     st['entropy'], st['peak'][0], st['peak'][1]))
        print('  （熵 1.0 = 质量摊平（无对应关系）；熵越低、max 越突出 ⇒ 对应越集中）')
        print('  峰位单位=格（该层 %dx%d 特征图，stride %d）' % (map_stats_ir['shape'][0],
              map_stats_ir['shape'][1], stride))

    # ---------------- 5) 机制判据：--scan ----------------
    scan = None
    if args.scan:
        ks = [int(v) for v in args.scan.split(',')]
        _over = [k for k in ks if abs(k) > args.scan_ktol]
        if _over:
            print('  ⚠ --scan 含 |k|>%.0f 的档位 %s：超过模块 max_step（%s 格/轮）后必然饱和，'
                  '已剔除（可用 --scan-ktol 调整）'
                  % (args.scan_ktol, _over, getattr(ctm, 'max_step', 'n/a')))
            ks = [k for k in ks if abs(k) <= args.scan_ktol]
        if len(ks) > 8:
            print('  ⚠ --scan 档位 %d 个 > 8，只取前 8 个（每档要跑一整趟前向）' % len(ks))
            ks = ks[:8]
        print('\n=== 5) 机制判据 --scan：把 RGB 的 C%d 特征整体 roll k 格（测试所画的两轴网格都 roll k）==='
              % enc.ctm_level)
        print('  roll(+k) 等价于合成错位 d = −k 格（模块预测的是"把 RGB 搬回去"的位移）⇒ 期望预测 = −k')
        preds = []
        with torch.no_grad():
            fb_ir, fb_rgb = model.backbone(ir, rgb)
            for k in ks:
                rr = [t.clone() for t in fb_rgb]
                rr[enc.ctm_level] = torch.roll(rr[enc.ctm_level], shifts=(k, k), dims=(-2, -1))
                enc(fb_ir, rr)
                if is_shiftnet:
                    preds.append([float(ctm._shift_disp_cells[0, 0]), float(ctm._shift_disp_cells[0, 1])])
                else:
                    preds.append([float('nan'), float('nan')])
        p = np.array(preds)                                     # [K,2]
        exp = np.array([-float(k) for k in ks])                 # 真值（格）
        print('  %-12s %s' % ('roll k', ' '.join('%+8d' % k for k in ks)))
        print('  %-12s %s' % ('真值 −k', ' '.join('%+8.2f' % v for v in exp)))
        print('  %-12s %s' % ('预测 dx', ' '.join('%+8.3f' % v for v in p[:, 0].tolist())))
        print('  %-12s %s' % ('预测 dy', ' '.join('%+8.3f' % v for v in p[:, 1].tolist())))
        scan = {'ks': ks, 'pred': p, 'exp': exp, 'res': {}}
        for axis, nm in ((0, 'dx'), (1, 'dy')):
            y = p[:, axis]
            good = len(ks) > 2 and float(np.nanstd(y)) > 1e-9
            if good:
                slope = float(np.polyfit(exp, y, 1)[0])
                corr = float(np.corrcoef(y, exp)[0, 1])
                ok = (abs(slope - 1.0) <= args.slope_tol) and (corr >= args.corr_min)
                msg = ('斜率=%+.4f（理想 +1.000）  相关=%+.4f（理想 +1.000）  → %s'
                       % (slope, corr, 'PASS' if ok else 'FAIL'))
            else:
                slope, corr, ok = float('nan'), float('nan'), False
                msg = '预测几乎恒定（std≈0）→ 读数对平移无响应  → FAIL'
            scan['res'][nm] = (slope, corr, ok)
            print('  [%s] %s' % (nm, msg))
        print('  判据：|slope−1| <= %.2f 且 corr >= %.2f（--slope-tol / --corr-min 可调）'
              % (args.slope_tol, args.corr_min))
        print('  注：回归量用真值 −k（横轴=真值、纵轴=预测；斜率为负才说明符号接反）')

    # ---------------- 6) 结论 ----------------
    print('\n=== 6) 结论 ===')
    if is_shiftnet:
        d = snap['disp_cells'][0]
        err_px = float((d - torch.tensor(gt_cells, device=dev)).abs().mean()) * stride
        print('  位移误差 %.2f px（恒预测 0 的基线 %.1f px）→ %s'
              % (err_px, 0.7 * (dmin + dmax) / 2, '有信号' if err_px < 0.8 * 0.7 * (dmin + dmax) / 2 else '无信号'))
        print('  区域一致性：保留 %d/%d，离散度 %.3f 格'
              % (int(snap['keep'][0].sum()), ctm.G * ctm.G, float(snap['regions_last'].std(0).mean())))
        if snap.get('agree') is not None:
            print('  query 共识（_region_agree）%.3f~%.3f   λ（_region_lam）%.3f~%.3f'
                  % (float(snap['agree'].min()), float(snap['agree'].max()),
                     float(snap['lam'].min()), float(snap['lam'].max())))
        if snap.get('resid_all') is not None:
            _rav = snap['resid_all']
            _rav = _rav[0, :, -1, :] if _rav.dim() == 4 else _rav[0]
            print('  末轮残差 |r| 均值 %.3f 格 / 最大 %.3f 格' % (
                float(_rav.abs().mean()), float(_rav.abs().max())))
    if map_stats_ir is not None:
        print('  对应置信度图：IR max=%.3e 熵=%.4f 峰=(%.1f,%.1f) ｜ RGB max=%.3e 熵=%.4f 峰=(%.1f,%.1f)'
              % (map_stats_ir['max'], map_stats_ir['entropy'], map_stats_ir['peak'][0], map_stats_ir['peak'][1],
                 map_stats_rgb['max'], map_stats_rgb['entropy'], map_stats_rgb['peak'][0], map_stats_rgb['peak'][1]))
    else:
        print('  对应置信度图：当前模块未提供')
    if scan is not None:
        for nm in ('dx', 'dy'):
            sl, co, ok = scan['res'][nm]
            print('  读数对平移的响应 %s：斜率 %+.4f（理想 +1.0，vs 真值 −k）相关 %+.4f → %s'
                  % (nm, sl, co, 'PASS' if ok else 'FAIL'))

    # ---- 出图前重跑一次主前向（--shift 那一趟，不 roll）：_attn_maps_*_all 只在
    #      keep_attn_maps=True 时累积，且会被 --scan 覆盖；这里重新取回主前向的响应图，
    #      保证图里的响应图/置信度图与第 2 节的位移快照来自同一趟前向。----
    if is_shiftnet:
        ctm.keep_attn_maps = True
        with torch.no_grad():
            model(ir, rgb)
        ctm.keep_attn_maps = False
        _maps_ir_s = getattr(ctm, '_attn_maps_ir_all', [])
        _maps_rgb_s = getattr(ctm, '_attn_maps_rgb_all', [])
        snap['amap_ir'] = None if getattr(ctm, '_attn_map_ir', None) is None \
            else ctm._attn_map_ir.detach().clone()
        snap['amap_rgb'] = None if getattr(ctm, '_attn_map_rgb', None) is None \
            else ctm._attn_map_rgb.detach().clone()
        snap['map_ir_last'] = None if not _maps_ir_s else _maps_ir_s[-1].detach().clone()
        snap['map_rgb_last'] = None if not _maps_rgb_s else _maps_rgb_s[-1].detach().clone()
        # ★ 长度必须与 ni 一致：re-run 之后 _maps_*_s 是【全部轮】，直接全取；
        #   拿不到就退化成最后一张，并把 ni 跟着改小，否则图2 会 mp[t] 越界。
        _mi = [m[0, 0] for m in _maps_ir_s]
        _mr = [m[0, 0] for m in _maps_rgb_s]
        if not _mi and snap['map_ir_last'] is not None:
            _mi = [snap['map_ir_last'][0, 0]]
        if not _mr and snap['map_rgb_last'] is not None:
            _mr = [snap['map_rgb_last'][0, 0]]
        _nm = min(len(_mi), len(_mr))
        maps_ir, maps_rgb = _mi[:_nm], _mr[:_nm]
        ni = _nm or ni
        if _maps_ir_s:
            print('  （出图前重跑主前向：响应图/置信度图取自 --shift 那一趟，与第 2 节位移快照同源）')

    # ---------------- 7) 出图（全部用第 1 步的快照，与第 2 节控制台同源）----------------
    out = args.out or 'output/align_viz/%s_d%+d_%+d.png' % (
        os.path.splitext(os.path.basename(args.ir))[0], dpx, dpy)
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    ir_np = ir[0].permute(1, 2, 0).cpu().numpy()
    rgb_np = rgb[0].permute(1, 2, 0).cpu().numpy()
    g = ctm.G if is_shiftnet else 1

    # 图1：检测 + 位移场
    fig = plt.figure(figsize=(13, 8.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], hspace=0.22, wspace=0.12)
    boxes_on(fig.add_subplot(gs[0, 0]), ir_np, boxes, labels, scores, 'IR + detections')
    boxes_on(fig.add_subplot(gs[0, 1]), rgb_np, boxes, labels, scores,
             'RGB + detections (dx=%d dy=%d)' % (dpx, dpy))
    if is_shiftnet:
        R = snap['regions_last'].reshape(g, g, 2).cpu().numpy()
        for c, (nm, idx) in enumerate((('dx (cells)', 0), ('dy (cells)', 1))):
            ax = fig.add_subplot(gs[0, 2 + c])
            im = ax.imshow(R[:, :, idx], cmap='coolwarm')
            ax.set_title('per-region %s' % nm, fontsize=9)
            for i in range(g):                                   # 数值直接写进格子 → 与控制台逐格对数
                for j in range(g):
                    ax.text(j, i, '%+.2f' % R[i, j, idx], ha='center', va='center', fontsize=6)
            plt.colorbar(im, ax=ax, fraction=0.046)
        ax = fig.add_subplot(gs[1, 0])
        im = ax.imshow(snap['conf_last'].reshape(g, g).cpu().numpy(), cmap='viridis')
        ax.set_title('region confidence', fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax = fig.add_subplot(gs[1, 1])
        ax.imshow(snap['keep'][0].reshape(g, g).cpu().numpy(), cmap='gray')
        ax.set_title('keep mask (1=kept, %d/%d)' % (int(snap['keep'][0].sum()), g * g), fontsize=9)
    if maps_ir:
        for c, (mp, nm) in enumerate(((maps_ir, 'response IR'), (maps_rgb, 'response RGB'))):
            ax = fig.add_subplot(gs[1, 2 + c])
            im = ax.imshow(mp[-1].cpu().numpy(), cmap='magma')
            ax.set_title('%s (last round)' % nm, fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046)
    if is_shiftnet:
        _d0 = snap['disp_cells'][0]
        fig.suptitle('%s | %s | displacement (gt=%+.2f,%+.2f cells | pred=%+.3f,%+.3f cells)'
                     % (os.path.basename(args.ir), type(ctm).__name__,
                        gt_cells[0], gt_cells[1], _d0[0], _d0[1]), fontsize=11)
    else:
        fig.suptitle('%s | %s | displacement (gt=%+.2f,%+.2f cells)'
                     % (os.path.basename(args.ir), type(ctm).__name__, gt_cells[0], gt_cells[1]), fontsize=11)
    out1 = out
    fig.savefig(out1, dpi=110, bbox_inches='tight')
    plt.close(fig)

    # 图2：思考步骤
    if maps_ir:
        fig2 = plt.figure(figsize=(1.9 * ni + 2.0, 6.4))
        gs2 = fig2.add_gridspec(3, ni, height_ratios=[1.0, 1.0, 0.9], hspace=0.36, wspace=0.07)
        for r, (mp, nm) in enumerate(((maps_ir, 'response IR'), (maps_rgb, 'response RGB'))):
            for t in range(min(ni, len(mp))):
                ax = fig2.add_subplot(gs2[r, t])
                ax.imshow(mp[t].cpu().numpy(), cmap='magma')
                ax.set_title('r%d' % t, fontsize=7)
                ax.axis('off')
        axp = fig2.add_subplot(gs2[2, :])
        if is_shiftnet:
            D = snap['disp_all'][0]                        # [2,T]
            axp.plot(range(D.shape[1]), D[0].cpu().numpy(), 'o-', label='pred dx (cells)')
            axp.plot(range(D.shape[1]), D[1].cpu().numpy(), 's-', label='pred dy (cells)')
        axp.axhline(gt_cells[0], color='gray', ls=':', label='gt dx')
        axp.axhline(gt_cells[1], color='gray', ls='--', label='gt dy')
        axp.set_xlabel('round'); axp.set_ylabel('cells')
        axp.legend(fontsize=7, ncol=2); axp.grid(alpha=0.3)
        axp.set_title('per-round displacement (should converge to gt)', fontsize=9)
        fig2.suptitle('%s | dx=%d dy=%d | thinking steps: responses per round'
                      % (os.path.basename(args.ir), dpx, dpy), fontsize=11)
        out2 = os.path.splitext(out)[0] + '_steps.png'
        fig2.savefig(out2, dpi=110, bbox_inches='tight')
        plt.close(fig2)
    else:
        out2 = out

    # 图3：逐 token 对应置信度图（替换已删除的辅助检测头）
    if map_stats_ir is not None:
        a_ir = snap['amap_ir'][0, 0].float().cpu().numpy()
        a_rgb = snap['amap_rgb'][0, 0].float().cpu().numpy()
        fig3 = plt.figure(figsize=(13.4, 7.4))
        gs3 = fig3.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.3, wspace=0.16)
        for c, (im_np, nm, st) in enumerate((
                (ir_np, 'IR input', map_stats_ir),
                (None, 'IR confidence map [Hc,Wc]', map_stats_ir),
                (rgb_np, 'RGB input', map_stats_rgb),
                (None, 'RGB confidence map [Hc,Wc]', map_stats_rgb))):
            ax = fig3.add_subplot(gs3[0, c])
            if im_np is not None:
                ax.imshow(im_np); ax.set_title(nm, fontsize=9); ax.axis('off')
            else:
                mm = a_ir if st is map_stats_ir else a_rgb
                im = ax.imshow(mm, cmap='magma')
                ax.set_title('%s | max=%.2e Hnorm=%.3f peak=(%.1f,%.1f)'
                             % (nm, st['max'], st['entropy'], st['peak'][0], st['peak'][1]), fontsize=8)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046)
        # 左下：逐 query 位移估计（本模块专属诊断）
        axq = fig3.add_subplot(gs3[1, :2])
        if snap.get('flow_d1') is not None:
            f1 = snap['flow_d1'][0]; f2 = snap['flow_d2'][0]         # [R,Q,2]
            fw = snap['flow_w'][0]                                   # [R,Q]
            Dq = (0.5 * (f1 - f2)).reshape(-1, 2).cpu().numpy()
            wq = fw.reshape(-1).cpu().numpy()
            sel = wq > float(np.quantile(wq, 0.9)) if wq.size else np.zeros(0, bool)
            Rl = snap['regions_last'].cpu().numpy()
            axq.scatter(Rl[:, 0], Rl[:, 1], s=42, marker='s', c='tab:gray',
                        label='region estimate (%d regions)' % Rl.shape[0])
            if sel.any():
                axq.scatter(Dq[sel, 0], Dq[sel, 1], s=6, alpha=0.45, c='tab:red',
                            label='per-query P (top 10%% weight, n=%d)' % int(sel.sum()))
            if is_shiftnet:
                axq.scatter([gt_cells[0]], [gt_cells[1]], s=90, marker='*', c='k', label='gt')
            axq.axhline(0, color='gray', lw=0.6); axq.axvline(0, color='gray', lw=0.6)
            axq.set_xlabel('dx (cells)'); axq.set_ylabel('dy (cells)')
            axq.legend(fontsize=6); axq.grid(alpha=0.3)
            axq.set_title('per-query vs per-region displacement', fontsize=9)
        else:
            axq.axis('off')
            axq.text(0.5, 0.5, 'no per-query flow buffers\n(_flow_d1/_flow_d2/_flow_w absent)',
                     ha='center', va='center', fontsize=8)
        # 右下：逐区域一致性 / λ / 锐度热图
        axr = fig3.add_subplot(gs3[1, 2:])
        if snap.get('agree') is not None:
            ag = snap['agree'][0].reshape(g, g).cpu().numpy()
            im = axr.imshow(ag, cmap='cividis')
            axr.set_title('region query-consensus (agree=%.3f~%.3f)'
                          % (float(snap['agree'].min()), float(snap['agree'].max())), fontsize=9)
            for i in range(g):
                for j in range(g):
                    axr.text(j, i, '%.2f' % ag[i, j], ha='center', va='center', fontsize=6)
            plt.colorbar(im, ax=axr, fraction=0.046)
        else:
            axr.axis('off')
        fig3.suptitle('per-token correspondence confidence (attn column mass) + per-region diagnostics',
                      fontsize=11)
        out3 = os.path.splitext(out)[0] + '_confmap.png'
        fig3.savefig(out3, dpi=110, bbox_inches='tight')
        plt.close(fig3)
    else:
        out3 = out

    print('\n图已保存：\n  %s（检测 + 位移场快照）\n  %s（思考步骤）\n  %s（对应置信度图 + 逐区域诊断）'
          % (out1, out2, out3))


if __name__ == '__main__':
    main()
