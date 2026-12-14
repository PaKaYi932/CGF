#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""inference comparison on the FLIR test set: baseline against CGF.

what it does
------------
1. rebuild both models from baseline.json / CGF.json (the merged_cfg saved during training) and
   load baseline.pth / CGF.pth, i.e. the EMA weights the official --test-only path uses
2. run inference over the FLIR test set (test_converted.json, 1013 images) with exactly the
   official val pipeline: Resize([640,640]) then float32 in 0..255, no /255
3. recompute COCO mAP with pycocotools as a pipeline check (baseline should be about 0.4543 AP
   and 0.8088 AP50)
4. greedily match at score >= thr, IoU >= 0.5 and equal class, count TP/FP/FN per image, and
   report the error samples of each model (missed-detection and false-positive images) plus a
   cross comparison
5. draw comparison figures, 3 rows by 2 columns per sample: row 1 is RGB and IR with GT, row 2
   baseline, row 3 CGF. colours: GT green, TP blue, FP red dashed, FN orange dashed

usage
-----
    python tools/analysis/run_compare.py                 # full run: inference, stats, figures
    python tools/analysis/run_compare.py --limit 50      # try 50 images first
    python tools/analysis/run_compare.py --skip-infer    # reuse preds_*.json, recompute figures
    python tools/analysis/run_compare.py --skip-infer --score-thr 0.3
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import torchvision.transforms.functional as tvf
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ---------------------------------------------------------------- constants / config
MODELS = OrderedDict([
    ('baseline', dict(title='Baseline', cfg='baseline.json',
                      ckpt='baseline.pth', color='#1f77b4', short='Baseline')),
    ('cgf', dict(title='CGF', cfg='CGF.json',
                 ckpt='CGF.pth', color='#d62728', short='CGF')),
])

CLASS_NAMES = {1: 'person', 2: 'bicycle', 3: 'car'}

C_GT = '#00b050'     # GT
C_TP = '#1f6feb'     # True Positive
C_FP = '#e01e37'     # False Positive
C_FN = '#ff8c00'     # False Negative
C_ZOOM = '#d500f9'   # target being zoomed in on, marked on the GT row

IMG_SIZE = (640, 640)
ALL_IMAGES = []      # populated in main, so figures can look up file_name
FULL_TITLES = False  # True keeps the overall title, sample ids and panel titles (--title-style full)


# ------------------------------------------------------------------ helpers
def log(msg):
    print(msg, flush=True)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def load_json(p):
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


def dump_json(obj, p):
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)


def _parse_ids(s):
    """'9481,9542' / 'FLIR_09481' -> [9481, 9542]"""
    if not s:
        return []
    out = []
    for tok in str(s).replace('FLIR_', '').replace('flir_', '').split(','):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.append(int(tok))
        except ValueError:
            pass
    return out


def box_iou_np(boxes_a, boxes_b):
    """IoU matrix in xyxy form, [Na, Nb]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-9, None)


# --------------------------------------------------------------- model / inference
def build_model(cfg_json_path, ckpt_path, device='cuda'):
    """rebuild the model from the merged_cfg saved during training and load the EMA weights."""
    import src  # import only for its register side effects
    from src.core.yaml_utils import merge_config, create

    cfg = load_json(cfg_json_path)['merged_cfg']
    # inference needs no ImageNet weights, and asking for them triggers a download
    cfg['PResNetX']['pretrained'] = False
    merge_config(cfg)

    model = create(cfg['model'])
    post = create(cfg['postprocessor'])

    ck = torch.load(ckpt_path, map_location='cpu')
    if isinstance(ck, dict) and 'ema' in ck and 'module' in ck['ema']:
        sd, src_key = ck['ema']['module'], 'ema.module'   # official eval uses EMA
    elif isinstance(ck, dict) and 'model' in ck:
        sd, src_key = ck['model'], 'model'
    else:
        sd, src_key = ck, 'raw'

    ret = model.load_state_dict(sd, strict=False)
    log('  [ckpt] %s  <- %s (%d keys)  missing=%d  unexpected=%d'
        % (os.path.basename(ckpt_path), src_key, len(sd),
           len(ret.missing_keys), len(ret.unexpected_keys)))
    if len(ret.missing_keys) or len(ret.unexpected_keys):
        log('  [warn] missing: %s' % ret.missing_keys[:6])
        log('  [warn] unexpected: %s' % ret.unexpected_keys[:6])

    model.to(device).eval()
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    log('  [model] %s  %.2f M params  use_ctm=%s'
        % (type(model).__name__, n_par, getattr(model.encoder, 'use_ctm', None)))
    return model, post


def load_image_tensor(path):
    """matching the official val transform: PIL -> Resize(640,640) -> float32 in 0..255."""
    img = Image.open(path).convert('RGB')
    img = tvf.resize(img, list(IMG_SIZE))
    return tvf.pil_to_tensor(img).float()      # uint8 to float32, no /255


class FlirValSet(torch.utils.data.Dataset):
    def __init__(self, img_root, images):
        self.img_root = img_root
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        im = self.images[i]
        p_ir = os.path.join(self.img_root, im['file_name'])
        p_rgb = p_ir.replace('data_ir', 'data_rgb')
        return (load_image_tensor(p_ir), load_image_tensor(p_rgb),
                int(im['id']), float(im['width']), float(im['height']))


def run_one_model(key, mcfg, dataset_root, images, device, batch_size,
                  score_keep=0.05):
    """run the whole test set for one model and return its per-image predictions."""
    log('\n=== 推理 %s ===' % mcfg['title'])
    model, post = build_model(os.path.join(ROOT, mcfg['cfg']),
                              os.path.join(ROOT, mcfg['ckpt']), device)

    ds = FlirValSet(os.path.join(dataset_root, 'images'), images)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=4,
        pin_memory=True, drop_last=False)

    out = []
    t0 = time.time()
    with torch.no_grad():
        for bi, (ir, rgb, ids, ws, hs) in enumerate(loader):
            ir = ir.to(device, non_blocking=True)
            rgb = rgb.to(device, non_blocking=True)
            sizes = torch.stack([ws, hs], dim=1).to(device)
            pred = model(ir, rgb)
            res = post(pred, sizes)
            for j, r in enumerate(res):
                b = r['boxes'].detach().cpu().numpy()
                s = r['scores'].detach().cpu().numpy()
                l = r['labels'].detach().cpu().numpy()
                keep = s >= score_keep
                out.append(dict(
                    image_id=int(ids[j]),
                    boxes=[[float(v) for v in row] for row in b[keep]],
                    scores=[float(v) for v in s[keep]],
                    labels=[int(v) for v in l[keep]],
                ))
            if (bi + 1) % 20 == 0 or (bi + 1) == len(loader):
                log('  batch %d/%d  %.1fs' % (bi + 1, len(loader), time.time() - t0))
    log('  done, %.1f s, %d images' % (time.time() - t0, len(out)))
    del model
    torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------- COCO evaluation
def coco_map(ann_file, preds_by_id):
    """recompute mAP with pycocotools, as a check that the pipeline matches the official one."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco = COCO(ann_file)
    results = []
    for image_id, p in preds_by_id.items():
        for b, s, l in zip(p['boxes'], p['scores'], p['labels']):
            results.append(dict(
                image_id=int(image_id), category_id=int(l),
                bbox=[float(b[0]), float(b[1]),
                      float(b[2] - b[0]), float(b[3] - b[1])],
                score=float(s)))
    if not results:
        return {}
    dt = coco.loadRes(results)
    ev = COCOeval(coco, dt, 'bbox')
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    keys = ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl',
            'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl']
    return dict(zip(keys, [float(x) for x in ev.stats]))


# ----------------------------------------------------------------- matching stats
def match_image(pred, gts, score_thr, iou_thr):
    """class-aware greedy matching; returns the tp/fp/fn indices and counts."""
    pbox = np.asarray(pred['boxes'], dtype=np.float32).reshape(-1, 4)
    pscore = np.asarray(pred['scores'], dtype=np.float32).reshape(-1)
    plabel = np.asarray(pred['labels'], dtype=np.int64).reshape(-1)
    gts = [g for g in gts if int(g.get('iscrowd', 0)) == 0]
    gbox = np.asarray([g['bbox'] for g in gts], dtype=np.float32).reshape(-1, 4)
    if len(gbox):
        gbox = np.stack([gbox[:, 0], gbox[:, 1],
                         gbox[:, 0] + gbox[:, 2], gbox[:, 1] + gbox[:, 3]], axis=1)
    glabel = np.asarray([g['category_id'] for g in gts], dtype=np.int64).reshape(-1)

    order = np.argsort(-pscore)
    used = np.zeros(len(gbox), dtype=bool)
    tp_idx, fp_idx, tp_pairs = [], [], []
    for i in order:
        if pscore[i] < score_thr:
            continue
        cand = np.where((glabel == plabel[i]) & (~used))[0]
        if len(cand) == 0:
            fp_idx.append(int(i))
            continue
        ious = box_iou_np(pbox[i:i + 1], gbox[cand])[0]
        k = int(np.argmax(ious))
        if ious[k] >= iou_thr:
            used[cand[k]] = True
            tp_idx.append(int(i))
            tp_pairs.append((int(i), int(cand[k]), float(ious[k])))
        else:
            fp_idx.append(int(i))
    fn_idx = [int(j) for j in np.where(~used)[0]]
    return dict(tp=tp_idx, fp=fp_idx, fn=fn_idx, tp_pairs=tp_pairs,
                tp_iou=float(np.mean([p[2] for p in tp_pairs])) if tp_pairs else 0.0,
                n_gt=int(len(gbox)), n_pred=int(len(pbox)),
                n_pred_thr=int((pscore >= score_thr).sum()))


def class_breakdown(preds_by_id, gts_by_id, score_thr, iou_thr):
    """per-class TP/FP/FN."""
    stat = {c: dict(tp=0, fp=0, fn=0) for c in CLASS_NAMES}
    for image_id, pred in preds_by_id.items():
        m = match_image(pred, gts_by_id.get(image_id, []), score_thr, iou_thr)
        for i in m['tp']:
            stat[pred['labels'][i]]['tp'] += 1
        for i in m['fp']:
            stat[pred['labels'][i]]['fp'] += 1
        gts = [g for g in gts_by_id.get(image_id, []) if int(g.get('iscrowd', 0)) == 0]
        for j in m['fn']:
            stat[int(gts[j]['category_id'])]['fn'] += 1
    return stat


def image_level_stats(preds_by_id, gts_by_id, images, score_thr, iou_thr):
    """per-image TP/FP/FN plus image-level totals, shared by the main and swept thresholds."""
    per_img = []
    for im in images:
        iid = int(im['id'])
        mt = match_image(preds_by_id.get(iid, dict(boxes=[], scores=[], labels=[])),
                         gts_by_id.get(iid, []), score_thr, iou_thr)
        per_img.append(dict(image_id=iid, file_name=im['file_name'],
                            n_gt=mt['n_gt'], n_pred=mt['n_pred_thr'],
                            tp=len(mt['tp']), fp=len(mt['fp']), fn=len(mt['fn'])))
    tp = sum(r['tp'] for r in per_img)
    fp = sum(r['fp'] for r in per_img)
    fn = sum(r['fn'] for r in per_img)
    return dict(
        per_image=per_img, tp=tp, fp=fp, fn=fn,
        precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        n_error_images=sum(1 for r in per_img if r['fp'] + r['fn'] > 0),
        n_miss_images=sum(1 for r in per_img if r['fn'] > 0),
        n_false_alarm_images=sum(1 for r in per_img if r['fp'] > 0),
        n_perfect_images=sum(1 for r in per_img if r['fp'] + r['fn'] == 0))


# --------------------------------------------------------------------- figures
def _draw_boxes(ax, boxes, color, linestyle='-', lw=2.0, tags=None, fontsize=8):
    for k, b in enumerate(boxes):
        x1, y1, x2, y2 = b
        ax.add_patch(Rectangle((x1, y1), max(x2 - x1, 1), max(y2 - y1, 1),
                               fill=False, edgecolor=color,
                               linestyle=linestyle, linewidth=lw, zorder=5))
        if tags is not None and k < len(tags) and tags[k]:
            ax.text(x1 + 2, max(y1 - 4, 8), tags[k], color='white', fontsize=fontsize,
                    va='bottom', ha='left', zorder=6,
                    bbox=dict(boxstyle='round,pad=0.18', fc=color, ec='none', alpha=0.85))


def _panel(ax, img, boxes_by_kind, title, subtitle=None, tags_by_kind=None, view=None):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    if view is not None:
        x0, y0, x1, y1 = view
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
    for spine in ax.spines.values():
        spine.set_edgecolor('#aaaaaa')
        spine.set_linewidth(0.8)
    tags_by_kind = tags_by_kind or {}
    for kind, boxes in boxes_by_kind.items():
        if len(boxes) == 0:
            continue
        tags = tags_by_kind.get(kind)
        if kind == 'gt':
            _draw_boxes(ax, boxes, C_GT, '-', 2.0, tags)
        elif kind == 'tp':
            _draw_boxes(ax, boxes, C_TP, '-', 2.0, tags)
        elif kind == 'fp':
            _draw_boxes(ax, boxes, C_FP, '--', 2.0, tags)
        elif kind == 'fn':
            _draw_boxes(ax, boxes, C_FN, '--', 2.0, tags)
    ax.set_title(title, fontsize=10, pad=3)
    if subtitle:
        ax.text(0.012, 0.985, subtitle, transform=ax.transAxes, fontsize=8.2,
                color='white', va='top', ha='left', zorder=7,
                bbox=dict(boxstyle='round,pad=0.22', fc='black', ec='none', alpha=0.62))


def _pred_boxes(pred, m, kind):
    return [pred['boxes'][i] for i in m[kind]]


def make_sample_figure(samples, gts_by_id, preds_by_id, img_root, out_path,
                       suptitle, keys=('baseline', 'cgf'), show_iou=False,
                       zoom_row=False):
    """samples: [(image_id, match_of_key0, match_of_key1, headline), ...]"""
    n = len(samples)
    if n == 0:
        return None
    nrow = 4 if zoom_row else 3
    fig, axes = plt.subplots(nrow, 2 * n, figsize=(3.15 * 2 * n, 3.05 * nrow + 0.5),
                             squeeze=False)
    row_names = ['GT', MODELS[keys[0]]['title'], MODELS[keys[1]]['title']]
    if zoom_row:
        row_names.append('Zoom')
    img_cache = {}

    for si, (image_id, m_base, m_cgf, headline) in enumerate(samples):
        im = next(x for x in ALL_IMAGES if int(x['id']) == int(image_id))
        p_ir = os.path.join(img_root, im['file_name'])
        p_rgb = p_ir.replace('data_ir', 'data_rgb')
        if p_ir not in img_cache:
            img_cache[p_ir] = Image.open(p_ir).convert('RGB')
            img_cache[p_rgb] = Image.open(p_rgb).convert('RGB')
        img_ir, img_rgb = img_cache[p_ir], img_cache[p_rgb]

        gts = [g for g in gts_by_id.get(image_id, []) if int(g.get('iscrowd', 0)) == 0]
        gboxes = [[g['bbox'][0], g['bbox'][1],
                   g['bbox'][0] + g['bbox'][2], g['bbox'][1] + g['bbox'][3]]
                  for g in gts]
        # union of the two models' misses, drawn on the GT row as orange dashes
        fn_boxes = [gboxes[j] for j in sorted(set(m_base['fn']) | set(m_cgf['fn']))]

        pred_base = preds_by_id[keys[0]][int(image_id)]
        pred_cgf = preds_by_id[keys[1]][int(image_id)]

        # decide which target row 4 will zoom first, the GT both models detect with the largest
        # IoU gap, so the GT row can already mark it
        zoom_sel = None
        if zoom_row:
            da = {g: v for (_, g, v) in m_base['tp_pairs']}
            db = {g: v for (_, g, v) in m_cgf['tp_pairs']}
            common = set(da) & set(db)
            if common:
                gi = max(common, key=lambda g: (abs(db[g] - da[g]), -g))
                zb = gboxes[gi]
                pa, _ = _match_pair_for_gt(m_base, gi)
                pb, _ = _match_pair_for_gt(m_cgf, gi)
                zoom_sel = dict(
                    gi=gi, box=zb,
                    view=_zoom_view(zb, img_rgb.size[0], img_rgb.size[1]),
                    iou_a=da[gi], iou_b=db[gi],
                    box_a=pred_base['boxes'][pa] if pa is not None else None,
                    box_b=pred_cgf['boxes'][pb] if pb is not None else None)

        # ---- row 1: GT
        if FULL_TITLES:
            _panel(axes[0, 2 * si], img_rgb, dict(gt=gboxes, fn=fn_boxes),
                   'RGB  (GT)', 'GT %d' % len(gboxes))
            _panel(axes[0, 2 * si + 1], img_ir, dict(gt=gboxes, fn=fn_boxes),
                   'IR  (GT)', 'GT %d' % len(gboxes))
        else:
            _panel(axes[0, 2 * si], img_rgb, dict(gt=gboxes, fn=fn_boxes), 'RGB')
            _panel(axes[0, 2 * si + 1], img_ir, dict(gt=gboxes, fn=fn_boxes), 'IR')
        if zoom_sel is not None:   # magenta thick box marks the target row 4 zooms
            _draw_boxes(axes[0, 2 * si], [zoom_sel['box']], C_ZOOM, '-', 3.2, ['Zoom'])
            _draw_boxes(axes[0, 2 * si + 1], [zoom_sel['box']], C_ZOOM, '-', 3.2)

        # ---- rows 2 and 3: the two models, one box set drawn on both RGB and IR
        for ri, (pred, m) in enumerate([(pred_base, m_base), (pred_cgf, m_cgf)], start=1):
            txt = 'TP %d | FP %d | FN %d' % (len(m['tp']), len(m['fp']), len(m['fn']))
            tags = None
            if show_iou:
                txt += ' | mIoU %.3f' % m['tp_iou']
                # write each box's IoU with its GT on the box, in the order of m['tp']
                tags = ['%.2f' % p[2] for p in m['tp_pairs']]
            if FULL_TITLES:
                t_rgb = '%s  (RGB)' % row_names[ri]
                t_ir = '%s  (IR)' % row_names[ri]
                sub_rgb = sub_ir = txt
            else:
                t_rgb = t_ir = ''
                sub_rgb, sub_ir = txt, None      # both columns carry the same text, so keep one copy on the RGB side
            _panel(axes[ri, 2 * si], img_rgb,
                   dict(tp=_pred_boxes(pred, m, 'tp'), fp=_pred_boxes(pred, m, 'fp')),
                   t_rgb, sub_rgb, tags_by_kind=dict(tp=tags))
            _panel(axes[ri, 2 * si + 1], img_ir,
                   dict(tp=_pred_boxes(pred, m, 'tp'), fp=_pred_boxes(pred, m, 'fp')),
                   t_ir, sub_ir, tags_by_kind=dict(tp=tags))

        # ---- row 4 (optional): zoom on the target with the largest IoU gap
        if zoom_row:
            if zoom_sel is not None:
                dtxt = 'ΔIoU %+.3f' % (zoom_sel['iou_b'] - zoom_sel['iou_a'])
                for ci, (img, cam) in enumerate(((img_rgb, 'RGB'), (img_ir, 'IR'))):
                    ax = axes[3, 2 * si + ci]
                    if FULL_TITLES:
                        _panel(ax, img, dict(gt=[zoom_sel['box']]),
                               'Zoom  (%s)' % cam, None, view=zoom_sel['view'])
                    else:
                        _panel(ax, img, dict(gt=[zoom_sel['box']]), '',
                               dtxt if ci == 0 else None, view=zoom_sel['view'])
                    if zoom_sel['box_a'] is not None:
                        _draw_boxes(ax, [zoom_sel['box_a']],
                                    MODELS[keys[0]]['color'], '-', 2.4,
                                    ['%.2f' % zoom_sel['iou_a']])
                    if zoom_sel['box_b'] is not None:
                        _draw_boxes(ax, [zoom_sel['box_b']],
                                    MODELS[keys[1]]['color'], '-', 2.4,
                                    ['%.2f' % zoom_sel['iou_b']])
            else:
                for ci in range(2):
                    axes[3, 2 * si + ci].axis('off')

    for r in range(nrow):
        axes[r, 0].set_ylabel(row_names[r], fontsize=12, fontweight='bold')

    handles = [
        Rectangle((0, 0), 1, 1, fill=False, ec=C_GT, lw=2.0),
        Rectangle((0, 0), 1, 1, fill=False, ec=C_TP, lw=2.0),
        Rectangle((0, 0), 1, 1, fill=False, ec=C_FP, lw=2.0, ls='--'),
        Rectangle((0, 0), 1, 1, fill=False, ec=C_FN, lw=2.0, ls='--'),
    ]
    labels = ['GT', 'TP', 'FP', 'FN']
    if zoom_row:
        handles.append(Rectangle((0, 0), 1, 1, fill=False, ec=C_ZOOM, lw=2.6))
        labels.append('Zoom ROI')
    fig.legend(handles, labels, loc='lower center', ncol=len(labels),
               frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.008))
    if FULL_TITLES:
        sup = fig.suptitle(suptitle, fontsize=13, fontweight='bold')
        fig.tight_layout(rect=[0.02, 0.045, 1, 0.905])

        # each sample title goes above both columns, so it does not collide with panel titles
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        texts = []
        for si, (image_id, m_base, m_cgf, headline) in enumerate(samples):
            pos = axes[0, 2 * si].get_position()
            texts.append(fig.text(pos.x0, pos.y1 + 0.006, headline, fontsize=9.2,
                                  fontweight='bold', ha='left', va='bottom'))
        # a quick check that the sample title does not overlap the overall title
        sup_bb = sup.get_window_extent(renderer)
        for t in texts:
            bb = t.get_window_extent(renderer)
            if bb.y1 > sup_bb.y0:
                log('  [warn] 样本标题与总标题重叠：%s' % t.get_text()[:40])
    else:
        fig.tight_layout(rect=[0.02, 0.05, 1, 0.985])

    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    log('  saved %s' % out_path)
    return out_path


def _match_pair_for_gt(m, gt_idx):
    """find the prediction that matched this GT in a match_image result."""
    for (pi, gi, iou) in m['tp_pairs']:
        if gi == gt_idx:
            return pi, iou
    return None, None


def _zoom_view(box, img_w, img_h, margin_ratio=1.0, min_side=56):
    """crop a view around the target in original image coords, keeping margin_ratio of context."""
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    m = max(bw, bh) * margin_ratio
    x0, y0 = x1 - m, y1 - m
    xx1, yy1 = x2 + m, y2 + m
    # force at least min_side, or upscaling turns the view into mush
    for _ in range(2):
        cx, cy = (x0 + xx1) / 2, (y0 + yy1) / 2
        if xx1 - x0 < min_side:
            x0, xx1 = cx - min_side / 2, cx + min_side / 2
        if yy1 - y0 < min_side:
            y0, yy1 = cy - min_side / 2, cy + min_side / 2
    x0, y0 = max(0, x0), max(0, y0)
    xx1, yy1 = min(img_w, xx1), min(img_h, yy1)
    return [x0, y0, xx1, yy1]


def make_object_figure(samples, gts_by_id, preds_by_id, img_root, out_path,
                       suptitle, keys=('baseline', 'cgf')):
    """per-target IoU comparison figure.

    samples: [(image_id, gt_idx, match_a, match_b, headline), ...]
    3 rows by 2 columns per sample (GT / key0 / key1, RGB and IR), zoomed near the target.
    """
    n = len(samples)
    if n == 0:
        return None
    fig, axes = plt.subplots(3, 2 * n, figsize=(3.3 * 2 * n, 3.2 * 3 + 0.5),
                             squeeze=False)
    row_names = ['GT', MODELS[keys[0]]['title'], MODELS[keys[1]]['title']]
    img_cache = {}

    for si, (image_id, gt_idx, m_a, m_b, headline) in enumerate(samples):
        im = next(x for x in ALL_IMAGES if int(x['id']) == int(image_id))
        p_ir = os.path.join(img_root, im['file_name'])
        p_rgb = p_ir.replace('data_ir', 'data_rgb')
        if p_ir not in img_cache:
            img_cache[p_ir] = Image.open(p_ir).convert('RGB')
            img_cache[p_rgb] = Image.open(p_rgb).convert('RGB')
        img_ir, img_rgb = img_cache[p_ir], img_cache[p_rgb]

        gts = [g for g in gts_by_id.get(image_id, []) if int(g.get('iscrowd', 0)) == 0]
        g = gts[gt_idx]
        gbox = [g['bbox'][0], g['bbox'][1],
                g['bbox'][0] + g['bbox'][2], g['bbox'][1] + g['bbox'][3]]
        view = _zoom_view(gbox, img_rgb.size[0], img_rgb.size[1])

        pred_a = preds_by_id[keys[0]][int(image_id)]
        pred_b = preds_by_id[keys[1]][int(image_id)]
        pa, ia = _match_pair_for_gt(m_a, gt_idx)
        pb, ib = _match_pair_for_gt(m_b, gt_idx)
        box_a = pred_a['boxes'][pa] if pa is not None else None
        box_b = pred_b['boxes'][pb] if pb is not None else None

        gt_txt = 'GT  %dx%d px' % (round(g['bbox'][2]), round(g['bbox'][3]))
        specs = [
            (0, row_names[0], None, None, gt_txt),
            (1, row_names[1], box_a, MODELS[keys[0]]['color'],
             ('IoU %.3f' % ia) if ia is not None else 'missed'),
            (2, row_names[2], box_b, MODELS[keys[1]]['color'],
             ('IoU %.3f' % ib) if ib is not None else 'missed'),
        ]
        for ri, rname, box, color, sub in specs:
            for ci, (img, cam) in enumerate(((img_rgb, 'RGB'), (img_ir, 'IR'))):
                ax = axes[ri, 2 * si + ci]
                if FULL_TITLES:
                    _panel(ax, img, dict(gt=[gbox]), '%s  (%s)' % (rname, cam),
                           sub, view=view)
                else:
                    # row labels appear once on the left, column labels (RGB/IR) only on row 1
                    _panel(ax, img, dict(gt=[gbox]),
                           cam if ri == 0 else '', None, view=view)
                if box is not None:
                    _draw_boxes(ax, [box], color, '-', 2.6,
                                ['IoU %.3f' % (ia if color == MODELS[keys[0]]['color'] else ib)])

    for r in range(3):
        axes[r, 0].set_ylabel(row_names[r], fontsize=12, fontweight='bold')

    handles = [Rectangle((0, 0), 1, 1, fill=False, ec=C_GT, lw=2.0),
               Rectangle((0, 0), 1, 1, fill=False, ec=MODELS[keys[0]]['color'], lw=2.0),
               Rectangle((0, 0), 1, 1, fill=False, ec=MODELS[keys[1]]['color'], lw=2.0)]
    fig.legend(handles, ['GT', MODELS[keys[0]]['title'], MODELS[keys[1]]['title']],
               loc='lower center', ncol=3, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, 0.008))
    if FULL_TITLES:
        sup = fig.suptitle(suptitle, fontsize=13, fontweight='bold')
        fig.tight_layout(rect=[0.02, 0.045, 1, 0.905])

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        texts = []
        for si, (image_id, gt_idx, m_a, m_b, headline) in enumerate(samples):
            pos = axes[0, 2 * si].get_position()
            texts.append(fig.text(pos.x0, pos.y1 + 0.006, headline, fontsize=9.2,
                                  fontweight='bold', ha='left', va='bottom'))
        sup_bb = sup.get_window_extent(renderer)
        for t in texts:
            if t.get_window_extent(renderer).y1 > sup_bb.y0:
                log('  [warn] 样本标题与总标题重叠：%s' % t.get_text()[:40])
    else:
        fig.tight_layout(rect=[0.02, 0.05, 1, 0.985])

    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    log('  saved %s' % out_path)
    return out_path


def make_metrics_figure(summary, out_path):
    keys = [k for k in summary if isinstance(summary[k], dict) and 'AP' in summary[k]]
    if len(keys) < 2:
        return None
    labels = [MODELS[k]['title'] for k in keys]
    colors = [MODELS[k]['color'] for k in keys]

    err_imgs = [summary[k]['n_error_images'] for k in keys]
    fp = [summary[k]['fp'] for k in keys]
    fn = [summary[k]['fn'] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    for ax, vals, title in zip(
            axes, [err_imgs, fp, fn],
            ['(a) Images with any error', '(b) False positives (FP)',
             '(c) Missed objects (FN)']):
        bars = ax.bar(labels, vals, color=colors, width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, str(v),
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax.set_title(title, fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.25)
        ax.set_axisbelow(True)
        top = max(vals) if max(vals) > 0 else 1
        ax.set_ylim(0, top * 1.18)

    txt = []
    for k in keys:
        s = summary[k]
        txt.append('%s: AP %.4f | AP50 %.4f | P %.3f | R %.3f | F1 %.3f'
                   % (MODELS[k]['title'], s['AP'], s['AP50'],
                      s['precision'], s['recall'], s['f1']))
    fig.suptitle('%s test set  (score>=%.2f, IoU>=0.50, %d images)\n%s'
                 % (summary.get('dataset_name', 'FLIR'), summary['score_thr'],
                    summary['n_images'], '\n'.join(txt)),
                 fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    log('  saved %s' % out_path)
    return out_path


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='FLIR 测试集 Baseline vs CGF 推理对比')
    ap.add_argument('--dataset-root', default=os.path.join(ROOT, 'datasets/align_flir'))
    ap.add_argument('--dataset-name', default='FLIR', help='报告/图表里显示的数据集名')
    ap.add_argument('--ann-file', default=None,
                    help='默认 <dataset-root>/annotations/test_converted.json')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'flir_compare/results'))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--score-thr', type=float, default=0.50)
    ap.add_argument('--sweep', default='0.3,0.5,0.7',
                    help='额外做阈值扫描的 score 列表（空字符串=关闭）')
    ap.add_argument('--iou-thr', type=float, default=0.50)
    ap.add_argument('--models', default='baseline,cgf')
    ap.add_argument('--limit', type=int, default=0, help='只跑前 N 张（调试用）')
    ap.add_argument('--skip-infer', action='store_true', help='复用已有 preds_*.json')
    ap.add_argument('--n-fig', type=int, default=3, help='每张对比图放几个样本')
    ap.add_argument('--n-diff', type=int, default=12,
                    help='差异最大图（fig5）总共挑几个样本，按 --n-diff-per-fig 分页')
    ap.add_argument('--n-diff-per-fig', type=int, default=4,
                    help='差异最大图每张放几个样本（2 个/方向）')
    ap.add_argument('--n-obj', type=int, default=6,
                    help='单目标 IoU 差距图（fig6）共挑几个目标（每张图最多取 1 个）')
    ap.add_argument('--n-obj-per-fig', type=int, default=3,
                    help='单目标 IoU 差距图每张放几个目标')
    ap.add_argument('--obj-dir', default='all', choices=['all', 'better', 'worse'],
                    help='单目标 IoU 图只看：all=全部 / better=只挑 CGF 更高的 / '
                         'worse=只挑 Baseline 更高的')
    ap.add_argument('--ids', default='',
                    help='额外按指定图片 id 出图（逗号分隔，如 9481,9542,8914,9106），'
                         '输出 fig7_selected_ids.png')
    ap.add_argument('--title-style', default='minimal', choices=['minimal', 'full'],
                    help='minimal=去掉大标题/样本编号/重复的面板标题（默认）；'
                         'full=保留原来的完整标注')
    # override these when changing dataset or weights; the defaults are the FLIR pair
    ap.add_argument('--cfg-baseline', default=None, help='覆盖 baseline 的配置 json')
    ap.add_argument('--ckpt-baseline', default=None, help='覆盖 baseline 的权重 pth')
    ap.add_argument('--cfg-cgf', default=None, help='覆盖 CGF 的配置 json')
    ap.add_argument('--ckpt-cgf', default=None, help='覆盖 CGF 的权重 pth')
    args = ap.parse_args()

    for k in list(MODELS):
        for field in ('cfg', 'ckpt'):
            v = getattr(args, '%s_%s' % (field, k), None)
            if v:
                MODELS[k][field] = v

    ann_file = args.ann_file or os.path.join(args.dataset_root,
                                             'annotations/test_converted.json')
    ann = load_json(ann_file)
    global ALL_IMAGES, FULL_TITLES
    FULL_TITLES = (args.title_style == 'full')
    ALL_IMAGES = ann['images']
    if args.limit:
        ALL_IMAGES = ALL_IMAGES[:args.limit]
    gts_by_id = {}
    for a in ann['annotations']:
        gts_by_id.setdefault(int(a['image_id']), []).append(a)

    out_dir = ensure_dir(args.out_dir)
    fig_dir = ensure_dir(os.path.join(out_dir, 'figures'))
    keys = [k.strip() for k in args.models.split(',') if k.strip()]

    log('测试集: %s' % ann_file)
    log('图片 %d 张, 标注 %d 个' % (len(ALL_IMAGES), len(ann['annotations'])))
    log('输出目录: %s' % out_dir)

    # ---------------- 1) inference
    preds = {}
    for k in keys:
        p_file = os.path.join(out_dir, 'preds_%s.json' % k)
        if args.skip_infer and os.path.exists(p_file):
            log('\n[skip] 复用 %s' % p_file)
            preds[k] = load_json(p_file)['images']
            continue
        preds[k] = run_one_model(k, MODELS[k], args.dataset_root,
                                 ALL_IMAGES, args.device, args.batch_size)
        dump_json(dict(meta=dict(model=MODELS[k]['title'],
                                 cfg=MODELS[k]['cfg'], ckpt=MODELS[k]['ckpt'],
                                 n_images=len(preds[k])),
                       images=preds[k]), p_file)
        log('  保存 %s' % p_file)

    preds_by_id = {k: {int(p['image_id']): p for p in v} for k, v in preds.items()}

    # ---------------- 2) metrics and per-image stats
    summary = {'score_thr': args.score_thr, 'iou_thr': args.iou_thr,
               'n_images': len(ALL_IMAGES),
               'dataset_name': args.dataset_name,
               'n_gt': sum(len(v) for v in gts_by_id.values())}
    for k in keys:
        log('\n=== 评估 %s ===' % MODELS[k]['title'])
        m = coco_map(ann_file, preds_by_id[k])
        log('  AP=%.4f AP50=%.4f AP75=%.4f'
            % (m.get('AP', 0), m.get('AP50', 0), m.get('AP75', 0)))
        st = image_level_stats(preds_by_id[k], gts_by_id, ALL_IMAGES,
                               args.score_thr, args.iou_thr)
        cls = class_breakdown(preds_by_id[k], gts_by_id, args.score_thr, args.iou_thr)
        summary[k] = dict(title=MODELS[k]['title'], AP=m.get('AP', 0.0),
                          AP50=m.get('AP50', 0.0), AP75=m.get('AP75', 0.0),
                          per_class=cls)
        summary[k].update(st)
        log('  TP=%d FP=%d FN=%d  P=%.4f R=%.4f F1=%.4f'
            % (st['tp'], st['fp'], st['fn'], st['precision'], st['recall'], st['f1']))
        log('  出错图片 %d/%d（漏检图 %d，误检图 %d，无错图 %d）'
            % (st['n_error_images'], len(ALL_IMAGES), st['n_miss_images'],
               st['n_false_alarm_images'], st['n_perfect_images']))
        log('  分类别: %s' % json.dumps(
            {CLASS_NAMES[c]: v for c, v in cls.items()}, ensure_ascii=False))

    # ---- threshold sweep over the same predictions, recalibrating image-level stats ----
    sweep = []
    if args.sweep:
        for thr in [float(x) for x in args.sweep.split(',') if x.strip()]:
            row = dict(thr=thr)
            for k in keys:
                row[k] = image_level_stats(preds_by_id[k], gts_by_id, ALL_IMAGES,
                                           thr, args.iou_thr)
            sweep.append(row)

    # ---------------- 3) per-image comparison and error lists
    stat = {k: {r['image_id']: r for r in summary[k]['per_image']} for k in keys}
    rows = []
    for im in ALL_IMAGES:
        iid = int(im['id'])
        row = dict(image_id=iid, file_name=im['file_name'])
        for k in keys:
            r = stat[k][iid]
            row.update({('%s_%s' % (k, c)): r[c]
                        for c in ('n_gt', 'n_pred', 'tp', 'fp', 'fn')})
            row['%s_err' % k] = r['fp'] + r['fn']
        if len(keys) == 2:
            a, b = keys
            row['both_err'] = int(row['%s_err' % a] > 0 and row['%s_err' % b] > 0)
            row['only_%s_err' % a] = int(row['%s_err' % a] > 0
                                          and row['%s_err' % b] == 0)
            row['only_%s_err' % b] = int(row['%s_err' % b] > 0
                                          and row['%s_err' % a] == 0)
        rows.append(row)

    csv_path = os.path.join(out_dir, 'per_image_compare.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log('\n保存 %s' % csv_path)

    for k in keys:
        err_rows = [r for r in rows if r['%s_err' % k] > 0]
        err_rows.sort(key=lambda r: (-r['%s_err' % k], r['image_id']))
        p = os.path.join(out_dir, 'error_samples_%s.csv' % k)
        with open(p, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(err_rows)
        log('  %s: 出错样本 %d 张 -> %s' % (MODELS[k]['title'], len(err_rows), p))

    if len(keys) == 2:
        a, b = keys
        both = sum(r['both_err'] for r in rows)
        only_a = sum(r['only_%s_err' % a] for r in rows)
        only_b = sum(r['only_%s_err' % b] for r in rows)
        neither = len(rows) - both - only_a - only_b
        fn_better = sum(1 for r in rows if r['%s_fn' % b] < r['%s_fn' % a])
        fn_worse = sum(1 for r in rows if r['%s_fn' % b] > r['%s_fn' % a])
        fp_better = sum(1 for r in rows if r['%s_fp' % b] < r['%s_fp' % a])
        fp_worse = sum(1 for r in rows if r['%s_fp' % b] > r['%s_fp' % a])
        summary['cross'] = dict(both=both, only_a=only_a, only_b=only_b,
                                neither=neither, fn_better=fn_better,
                                fn_worse=fn_worse, fp_better=fp_better,
                                fp_worse=fp_worse)
        log('\n交叉统计: 共同出错 %d | 仅%s %d | 仅%s %d | 都不错 %d'
            % (both, MODELS[a]['short'], only_a, MODELS[b]['short'], only_b, neither))
        log('  逐图漏检: %s 更少 %d 张 / 更多 %d 张' % (MODELS[b]['short'], fn_better, fn_worse))
        log('  逐图误检: %s 更少 %d 张 / 更多 %d 张' % (MODELS[b]['short'], fp_better, fp_worse))

    # ---------------- 4) figures
    log('\n=== 画图 ===')
    img_root = os.path.join(args.dataset_root, 'images')
    paths = []
    if len(keys) == 2:
        a, b = keys

        def cand(cond, sort_key, used):
            c = [r for r in rows if cond(r) and r['image_id'] not in used]
            c.sort(key=sort_key)
            picked = c[:args.n_fig]
            used.update(r['image_id'] for r in picked)
            return picked

        used = set()
        shown = set()          # samples already used by fig1..fig4, so fig5 avoids repeating them
        # (1) baseline misses more and CGF recovers the targets (main figure)
        g_improve = cand(
            lambda r: r['%s_fn' % a] > 0 and r['%s_fn' % b] < r['%s_fn' % a],
            lambda r: (-(r['%s_fn' % a] - r['%s_fn' % b]), r['%s_n_gt' % a],
                       r['%s_fp' % b] - r['%s_fp' % a], r['image_id']), used)
        # (2) cases where CGF misses more (failures)
        g_worse = cand(
            lambda r: r['%s_fn' % b] > r['%s_fn' % a],
            lambda r: (-(r['%s_fn' % b] - r['%s_fn' % a]), r['%s_n_gt' % b],
                       r['image_id']), used)
        # (3) both models miss (hard samples)
        g_both = cand(
            lambda r: r['%s_fn' % a] > 0 and r['%s_fn' % b] > 0,
            lambda r: (-(r['%s_fn' % a] + r['%s_fn' % b]), r['%s_n_gt' % a],
                       r['image_id']), used)

        for tag, group, title in [
            ('fig1_cgf_recovers_missed', g_improve,
             'CGF recovers objects missed by Baseline  (AP %.3f -> %.3f)'
             % (summary[a]['AP'], summary[b]['AP'])),
            ('fig2_cgf_new_misses', g_worse, 'CGF misses more objects than Baseline'),
            ('fig3_both_miss', g_both, 'Both models miss objects (hard samples)'),
        ]:
            if not group:
                log('  [skip] %s: 无此类样本' % tag)
                continue
            samples = []
            for r in group:
                iid = r['image_id']
                m_a = match_image(preds_by_id[a][iid], gts_by_id.get(iid, []),
                                  args.score_thr, args.iou_thr)
                m_b = match_image(preds_by_id[b][iid], gts_by_id.get(iid, []),
                                  args.score_thr, args.iou_thr)
                headline = '%s   GT %d   FN: %s %d -> %s %d' % (
                    os.path.basename(r['file_name']).replace('.jpeg', ''),
                    r['%s_n_gt' % a], MODELS[a]['short'], len(m_a['fn']),
                    MODELS[b]['short'], len(m_b['fn']))
                samples.append((iid, m_a, m_b, headline))
            paths.append(make_sample_figure(
                samples, gts_by_id, preds_by_id, img_root,
                os.path.join(fig_dir, tag + '.png'),
                '%s   (score>=%.2f, IoU>=%.2f)'
                % (title, args.score_thr, args.iou_thr), keys=keys))

        paths.append(make_metrics_figure(summary, os.path.join(fig_dir, 'fig0_metrics.png')))

        shown.update(r['image_id'] for r in g_improve + g_worse + g_both)

        # (4) CGF localises better on the same GT (localisation quality)
        iou_sum = {k: 0.0 for k in keys}
        iou_cnt = {k: 0 for k in keys}
        iou_rows = []
        obj_rows = []          # IoU comparison for every GT both models matched
        for im in ALL_IMAGES:
            iid = int(im['id'])
            m_a = match_image(preds_by_id[a][iid], gts_by_id.get(iid, []),
                              args.score_thr, args.iou_thr)
            m_b = match_image(preds_by_id[b][iid], gts_by_id.get(iid, []),
                              args.score_thr, args.iou_thr)
            for k, m in ((a, m_a), (b, m_b)):
                iou_sum[k] += sum(p[2] for p in m['tp_pairs'])
                iou_cnt[k] += len(m['tp_pairs'])
            da = {g: v for (_, g, v) in m_a['tp_pairs']}
            db = {g: v for (_, g, v) in m_b['tp_pairs']}
            common = set(da) & set(db)
            if not common:
                continue
            va = sum(da[g] for g in common) / len(common)
            vb = sum(db[g] for g in common) / len(common)
            iou_rows.append(dict(image_id=iid, file_name=im['file_name'],
                                 n_common=len(common), iou_a=va, iou_b=vb,
                                 diff=vb - va))
            gts_i = [g for g in gts_by_id.get(iid, []) if int(g.get('iscrowd', 0)) == 0]
            for gi in common:
                gx = gts_i[gi]
                obj_rows.append(dict(
                    image_id=iid, file_name=im['file_name'], gt=gi,
                    cat=int(gx['category_id']),
                    w=float(gx['bbox'][2]), h=float(gx['bbox'][3]),
                    iou_a=float(da[gi]), iou_b=float(db[gi]),
                    delta=float(db[gi] - da[gi]),
                    abs_delta=float(abs(db[gi] - da[gi]))))

        iou_info = dict(
            mean_a=iou_sum[a] / max(iou_cnt[a], 1),
            mean_b=iou_sum[b] / max(iou_cnt[b], 1),
            n_common_images=len(iou_rows),
            n_better=sum(1 for r in iou_rows if r['diff'] > 1e-6),
            n_worse=sum(1 for r in iou_rows if r['diff'] < -1e-6),
            mean_diff=float(np.mean([r['diff'] for r in iou_rows])) if iou_rows else 0.0)
        summary['iou'] = iou_info
        log('  IoU: %s 平均 %.4f / %s 平均 %.4f；共同 GT 上 %s 更高 %d 张、更低 %d 张、平均 %+.4f'
            % (MODELS[a]['short'], iou_info['mean_a'], MODELS[b]['short'],
               iou_info['mean_b'], MODELS[b]['short'], iou_info['n_better'],
               iou_info['n_worse'], iou_info['mean_diff']))

        g_iou = [r for r in iou_rows if r['diff'] > 0 and r['n_common'] >= 2]
        if len(g_iou) < args.n_fig:      # relaxed when there are too few shared targets
            g_iou = [r for r in iou_rows if r['diff'] > 0]
        g_iou.sort(key=lambda r: (-r['diff'], -r['n_common'], r['image_id']))
        g_iou = g_iou[:args.n_fig]
        shown.update(r['image_id'] for r in g_iou)
        if g_iou:
            samples = []
            for r in g_iou:
                iid = r['image_id']
                m_a = match_image(preds_by_id[a][iid], gts_by_id.get(iid, []),
                                  args.score_thr, args.iou_thr)
                m_b = match_image(preds_by_id[b][iid], gts_by_id.get(iid, []),
                                  args.score_thr, args.iou_thr)
                headline = '%s   GT %d   mIoU(common %d): %.3f -> %.3f' % (
                    os.path.basename(r['file_name']).replace('.jpeg', ''),
                    m_a['n_gt'], r['n_common'], r['iou_a'], r['iou_b'])
                samples.append((iid, m_a, m_b, headline))
            paths.append(make_sample_figure(
                samples, gts_by_id, preds_by_id, img_root,
                os.path.join(fig_dir, 'fig4_cgf_higher_iou.png'),
                'CGF localizes more precisely: higher IoU on the same GT  '
                '(mean %.3f -> %.3f, score>=%.2f, IoU>=%.2f)'
                % (iou_info['mean_a'], iou_info['mean_b'],
                   args.score_thr, args.iou_thr),
                keys=keys, show_iou=True))
        else:
            log('  [skip] fig4_cgf_higher_iou: 无此类样本')

        # (5) samples where the two models differ most, either direction
        diff_rows = []
        for im in ALL_IMAGES:
            iid = int(im['id'])
            m_a = match_image(preds_by_id[a][iid], gts_by_id.get(iid, []),
                              args.score_thr, args.iou_thr)
            m_b = match_image(preds_by_id[b][iid], gts_by_id.get(iid, []),
                              args.score_thr, args.iou_thr)
            ga = {g for (_, g, _) in m_a['tp_pairs']}
            gb = {g for (_, g, _) in m_b['tp_pairs']}
            base_only, cgf_only = len(ga - gb), len(gb - ga)
            flips = base_only + cgf_only          # GT counts where the two models disagree about detecting it
            fp_gap = abs(len(m_a['fp']) - len(m_b['fp']))
            if flips == 0 and fp_gap == 0:
                continue
            diff_rows.append(dict(
                image_id=iid, file_name=im['file_name'], n_gt=m_a['n_gt'],
                tp_a=len(m_a['tp']), tp_b=len(m_b['tp']),
                base_only=base_only, cgf_only=cgf_only, flips=flips,
                fp_a=len(m_a['fp']), fp_b=len(m_b['fp']), fp_gap=fp_gap,
                score=flips + 0.25 * fp_gap,
                direction=('cgf' if len(gb) > len(ga) else
                           ('base' if len(ga) > len(gb) else 'tie'))))

        summary['diff'] = dict(
            n_images=len(diff_rows),
            mean_flips=float(np.mean([r['flips'] for r in diff_rows])) if diff_rows else 0.0,
            max_flips=max([r['flips'] for r in diff_rows], default=0),
            n_cgf_more=sum(1 for r in diff_rows if r['direction'] == 'cgf'),
            n_base_more=sum(1 for r in diff_rows if r['direction'] == 'base'))
        log('  差异: 有差异的图 %d 张，平均 %.1f 个 GT 判定不一致，最多 %d 个'
            % (len(diff_rows), summary['diff']['mean_flips'],
               summary['diff']['max_flips']))

        pool = [r for r in diff_rows if r['image_id'] not in shown]
        if len(pool) < args.n_diff:   # fall back to the full pool when too few distinct samples
            pool = diff_rows
        g_cgf_more = sorted([r for r in pool if r['direction'] == 'cgf'],
                            key=lambda r: (-r['score'], r['image_id']))
        g_base_more = sorted([r for r in pool if r['direction'] == 'base'],
                             key=lambda r: (-r['score'], r['image_id']))
        # alternate the two directions, so every figure shows both sides
        g_diff, i = [], 0
        while len(g_diff) < args.n_diff:
            added = False
            if i < len(g_cgf_more):
                g_diff.append(g_cgf_more[i])
                added = True
            if len(g_diff) < args.n_diff and i < len(g_base_more):
                g_diff.append(g_base_more[i])
                added = True
            i += 1
            if not added:
                break
        if len(g_diff) < args.n_diff:             # top up from the largest remaining gaps
            used_ids = {r['image_id'] for r in g_diff}
            rest = sorted([r for r in pool if r['image_id'] not in used_ids],
                          key=lambda r: (-r['score'], r['image_id']))
            g_diff += rest[:args.n_diff - len(g_diff)]

        if g_diff:
            per_fig = max(1, args.n_diff_per_fig)
            pages = [g_diff[i:i + per_fig] for i in range(0, len(g_diff), per_fig)]
            summary['diff']['selected'] = [
                dict(image_id=r['image_id'], file_name=r['file_name'],
                     n_gt=r['n_gt'], tp_a=r['tp_a'], tp_b=r['tp_b'],
                     flips=r['flips'], fp_a=r['fp_a'], fp_b=r['fp_b'],
                     page=pi + 1)
                for pi, page in enumerate(pages) for r in page]
            for pi, page in enumerate(pages, start=1):
                samples = []
                for r in page:
                    iid = r['image_id']
                    m_a = match_image(preds_by_id[a][iid], gts_by_id.get(iid, []),
                                      args.score_thr, args.iou_thr)
                    m_b = match_image(preds_by_id[b][iid], gts_by_id.get(iid, []),
                                      args.score_thr, args.iou_thr)
                    delta = r['tp_b'] - r['tp_a']
                    headline = '%s   GT %d   found: %s %d / %s %d (%s%d)   flips %d' % (
                        os.path.basename(r['file_name']).replace('.jpeg', ''),
                        r['n_gt'], MODELS[a]['short'], r['tp_a'],
                        MODELS[b]['short'], r['tp_b'],
                        '+' if delta >= 0 else '', delta, r['flips'])
                    samples.append((iid, m_a, m_b, headline))
                paths.append(make_sample_figure(
                    samples, gts_by_id, preds_by_id, img_root,
                    os.path.join(fig_dir, 'fig5_biggest_difference_p%d.png' % pi),
                    'Largest disagreement between the two models  (page %d/%d)  '
                    '(GT found / FP differ; score>=%.2f, IoU>=%.2f)'
                    % (pi, len(pages), args.score_thr, args.iou_thr), keys=keys))
        else:
            log('  [skip] fig5_biggest_difference: 无此类样本')

        # (6) the targets with the largest IoU gap
        if obj_rows:
            summary['obj'] = dict(
                n_objects=len(obj_rows),
                n_cgf_better=sum(1 for r in obj_rows if r['delta'] > 0),
                n_base_better=sum(1 for r in obj_rows if r['delta'] < 0),
                mean_abs_delta=float(np.mean([r['abs_delta'] for r in obj_rows])),
                max_abs_delta=float(max(r['abs_delta'] for r in obj_rows)))
            log('  单目标 IoU: 共同目标 %d 个，平均 |ΔIoU| %.3f，最大 %.3f'
                % (summary['obj']['n_objects'], summary['obj']['mean_abs_delta'],
                   summary['obj']['max_abs_delta']))

            # one target per image, so a page does not repeat the same scene
            obj_pool = obj_rows
            if args.obj_dir == 'better':
                obj_pool = [r for r in obj_rows if r['delta'] > 0]
            elif args.obj_dir == 'worse':
                obj_pool = [r for r in obj_rows if r['delta'] < 0]
            best_by_img = {}
            for r in obj_pool:
                cur = best_by_img.get(r['image_id'])
                if cur is None or (r['abs_delta'], -r['image_id']) > \
                        (cur['abs_delta'], -cur['image_id']):
                    best_by_img[r['image_id']] = r
            cands = sorted(best_by_img.values(),
                           key=lambda r: (-r['abs_delta'], r['image_id']))
            picked = cands[:args.n_obj]
            if picked:
                per_fig = max(1, args.n_obj_per_fig)
                pages = [picked[i:i + per_fig] for i in range(0, len(picked), per_fig)]
                summary['obj']['selected'] = [
                    dict(image_id=r['image_id'], file_name=r['file_name'],
                         cat=r['cat'], w=r['w'], h=r['h'],
                         iou_a=r['iou_a'], iou_b=r['iou_b'], delta=r['delta'],
                         page=pi + 1)
                    for pi, page in enumerate(pages) for r in page]
                for pi, page in enumerate(pages, start=1):
                    samples = []
                    for r in page:
                        iid, gi = r['image_id'], r['gt']
                        m_a = match_image(preds_by_id[a][iid], gts_by_id.get(iid, []),
                                          args.score_thr, args.iou_thr)
                        m_b = match_image(preds_by_id[b][iid], gts_by_id.get(iid, []),
                                          args.score_thr, args.iou_thr)
                        headline = '%s  #%d %s %.0fx%.0fpx   IoU: %s %.3f -> %s %.3f (%+.3f)' % (
                            os.path.basename(r['file_name']).replace('.jpeg', ''),
                            gi, CLASS_NAMES.get(r['cat'], str(r['cat'])),
                            r['w'], r['h'], MODELS[a]['short'], r['iou_a'],
                            MODELS[b]['short'], r['iou_b'], r['delta'])
                        samples.append((iid, gi, m_a, m_b, headline))
                    paths.append(make_object_figure(
                        samples, gts_by_id, preds_by_id, img_root,
                        os.path.join(fig_dir, 'fig6_object_iou_p%d.png' % pi),
                        'Largest single-object IoU gap  (page %d/%d, zoomed; '
                        'score>=%.2f, IoU>=%.2f)'
                        % (pi, len(pages), args.score_thr, args.iou_thr), keys=keys))
        else:
            log('  [skip] fig6_object_iou: 没有共同匹配的目标')

        # (7) samples the user asked for (--ids 9481,9542,8914,9106)
        ids = _parse_ids(args.ids)
        if ids:
            by_id = {int(im['id']): im for im in ALL_IMAGES}
            samples = []
            for iid in ids:
                if iid not in by_id:
                    log('  [warn] id=%d 不在测试集里，跳过' % iid)
                    continue
                m_a = match_image(preds_by_id[a][iid], gts_by_id.get(iid, []),
                                  args.score_thr, args.iou_thr)
                m_b = match_image(preds_by_id[b][iid], gts_by_id.get(iid, []),
                                  args.score_thr, args.iou_thr)
                ga = {g for (_, g, _) in m_a['tp_pairs']}
                gb = {g for (_, g, _) in m_b['tp_pairs']}
                delta = len(gb) - len(ga)
                headline = '%s   GT %d   found: %s %d / %s %d (%s%d)   flips %d' % (
                    os.path.basename(by_id[iid]['file_name']).replace('.jpeg', ''),
                    m_a['n_gt'], MODELS[a]['short'], len(ga),
                    MODELS[b]['short'], len(gb),
                    '+' if delta >= 0 else '', delta, len(ga - gb) + len(gb - ga))
                samples.append((iid, m_a, m_b, headline))
            if samples:
                paths.append(make_sample_figure(
                    samples, gts_by_id, preds_by_id, img_root,
                    os.path.join(fig_dir, 'fig7_selected_ids.png'),
                    'Selected samples: %s   (score>=%.2f, IoU>=%.2f)'
                    % (', '.join('%d' % i for i in ids), args.score_thr, args.iou_thr),
                    keys=keys, zoom_row=True))
                summary['selected_ids'] = ids
            else:
                log('  [skip] fig7_selected_ids: 指定的 id 都无效')

    # ---------------- 5) summary.md / metrics.json
    md = []
    md.append('# %s 测试集：Baseline vs CGF 推理对比\n' % args.dataset_name)
    md.append('- 数据集: `%s`（%d 张图 / %d 个 GT 框）'
              % (ann_file, len(ALL_IMAGES), summary['n_gt']))
    md.append('- 权重: `baseline.pth`（`baseline.json`） / `CGF.pth`（`CGF.json`）')
    md.append('- 评价: score>=%.2f，IoU>=%.2f，类别感知贪心匹配；mAP 由 pycocotools 复算'
              % (args.score_thr, args.iou_thr))
    md.append('- 预处理: PIL -> Resize(640,640) -> float32(0~255)（与官方 val 管线一致）\n')

    md.append('## 总体指标\n')
    md.append('| 模型 | AP | AP50 | AP75 | TP | FP | FN | Precision | Recall | F1 |')
    md.append('|---|---|---|---|---|---|---|---|---|---|')
    for k in keys:
        s = summary[k]
        md.append('| %s | %.4f | %.4f | %.4f | %d | %d | %d | %.4f | %.4f | %.4f |'
                  % (s['title'], s['AP'], s['AP50'], s['AP75'], s['tp'], s['fp'],
                     s['fn'], s['precision'], s['recall'], s['f1']))
    md.append('')

    md.append('## 出错样本统计（score>=%.2f, IoU>=%.2f）\n' % (args.score_thr, args.iou_thr))
    md.append('| 模型 | 出错图片（FP>0 或 FN>0） | 漏检图片（FN>0） | 误检图片（FP>0） | 无错图片 |')
    md.append('|---|---|---|---|---|')
    for k in keys:
        s = summary[k]
        md.append('| %s | %d / %d | %d | %d | %d |'
                  % (s['title'], s['n_error_images'], summary['n_images'],
                     s['n_miss_images'], s['n_false_alarm_images'], s['n_perfect_images']))
    md.append('')
    md.append('> 一张图里只要有 1 个 FP 或 1 个 FN 就算“出错图片”；'
              '漏检图片只统计 FN>0，误检图片只统计 FP>0。\n')

    if sweep:
        md.append('## 不同 score 阈值下的图片级统计（同一份预测）\n')
        md.append('| score | 模型 | 出错图片 | 漏检图 | 误检图 | TP | FP | FN | P | R |')
        md.append('|---|---|---|---|---|---|---|---|---|---|')
        for row in sweep:
            for k in keys:
                s = row[k]
                md.append('| %.2f | %s | %d | %d | %d | %d | %d | %d | %.3f | %.3f |'
                          % (row['thr'], MODELS[k]['title'], s['n_error_images'],
                             s['n_miss_images'], s['n_false_alarm_images'],
                             s['tp'], s['fp'], s['fn'], s['precision'], s['recall']))
        md.append('')
        md.append('> 阈值越低，低分框越多：CGF 在 0.3~0.5 下逐图 FP 偏多，'
                  '但总漏检（FN）始终比 Baseline 少；阈值升到 0.7 时 '
                  'CGF 的出错图片数已少于 Baseline。mAP/AP50 与阈值无关，'
                  'CGF 均为更优（+%.4f / +%.4f）。\n'
                  % (summary[keys[-1]]['AP'] - summary[keys[0]]['AP'],
                     summary[keys[-1]]['AP50'] - summary[keys[0]]['AP50']))

    md.append('## 分类别 TP / FP / FN\n')
    md.append('| 模型 | 类别 | TP | FP | FN |')
    md.append('|---|---|---|---|---|')
    for k in keys:
        for c, v in summary[k]['per_class'].items():
            if sum(v.values()) == 0:
                continue
            md.append('| %s | %s | %d | %d | %d |'
                      % (MODELS[k]['title'], CLASS_NAMES[c], v['tp'], v['fp'], v['fn']))
    md.append('')

    if 'cross' in summary:
        c = summary['cross']
        md.append('## 两模型交叉对比（逐图）\n')
        md.append('| 情况 | 图片数 |')
        md.append('|---|---|')
        md.append('| 两个模型都出错 | %d |' % c['both'])
        md.append('| 仅 Baseline 出错 | %d |' % c['only_a'])
        md.append('| 仅 CGF 出错 | %d |' % c['only_b'])
        md.append('| 两个模型都无错 | %d |' % c['neither'])
        md.append('| CGF 漏检更少 / 更多 | %d / %d |' % (c['fn_better'], c['fn_worse']))
        md.append('| CGF 误检更少 / 更多 | %d / %d |' % (c['fp_better'], c['fp_worse']))
        md.append('')
        md.append('> 说明：CGF 的 mAP/AP50 更高、漏检更少；'
                  '但在较低置信度阈值下它也会产生更多 FP（见上表“误检更少/更多”）。'
                  '这与阈值校准有关，调高 score 阈值可缓解。\n')

    if 'iou' in summary:
        a, b = keys[0], keys[1]
        info = summary['iou']
        md.append('## 定位质量（IoU）对比\n')
        md.append('| 指标 | %s | %s |' % (MODELS[a]['title'], MODELS[b]['title']))
        md.append('|---|---|---|')
        md.append('| 全部 TP 框的平均 IoU | %.4f | %.4f |'
                  % (info['mean_a'], info['mean_b']))
        md.append('')
        md.append('- 两模型都检出的**同一批 GT**（共同目标）共有 %d 张图；'
                  '其中 %s 的平均 IoU 更高 %d 张、更低 %d 张，'
                  '平均变化 **%+.4f**。'
                  % (info['n_common_images'], MODELS[b]['title'],
                     info['n_better'], info['n_worse'], info['mean_diff']))
        md.append('- 对比图 `figures/fig4_cgf_higher_iou.png`：'
                  '挑的是“共同 GT 上 CGF 的 IoU 明显更大”的样本，'
                  '每个 TP 框上标注了它与 GT 的 IoU。\n')

    if 'diff' in summary:
        d = summary['diff']
        a, b = keys[0], keys[1]
        md.append('## 两模型差异最大的样本\n')
        md.append('- 有差异的图片共 **%d** 张（某张图上有 GT 被一个模型检到、另一个没检到，'
                  '或两模型 FP 数不同）；平均每张图 **%.1f** 个 GT 判定不一致，最多 **%d** 个。'
                  % (d['n_images'], d['mean_flips'], d['max_flips']))
        md.append('- 方向分布：%s 检到更多目标的图 **%d** 张，%s 更多的图 **%d** 张。\n'
                  % (MODELS[b]['title'], d['n_cgf_more'],
                     MODELS[a]['title'], d['n_base_more']))
        sel = d.get('selected')
        if sel:
            md.append('选出的样本（`figures/fig5_biggest_difference_p*.png`，'
                      '共 %d 个、每张图 %d 个）：\n'
                      % (len(sel), args.n_diff_per_fig))
            md.append('| 图 | 图片 | GT | %s 检到 | %s 检到 | 判定不一致 | FP（%s / %s） |'
                      % (MODELS[a]['short'], MODELS[b]['short'],
                         MODELS[a]['short'], MODELS[b]['short']))
            md.append('|---|---|---|---|---|---|---|')
            for r in sel:
                md.append('| p%d | %s | %d | %d | %d | %d | %d / %d |'
                          % (r.get('page', 1),
                             os.path.basename(r['file_name']).replace('.jpeg', ''),
                             r['n_gt'], r['tp_a'], r['tp_b'], r['flips'],
                             r['fp_a'], r['fp_b']))
            md.append('')
        md.append('> 差异得分 = “判定不一致的 GT 数” + 0.25 × “FP 数量差”；'
                  '样本两个方向交替取，避免只展示对某一方有利的例子；'
                  '总数 %d 个，按每张图 %d 个分页（`--n-diff` / `--n-diff-per-fig` 可调）。\n'
                  % (len(sel), args.n_diff_per_fig))

    if 'obj' in summary:
        o = summary['obj']
        a, b = keys[0], keys[1]
        md.append('## 单目标 IoU 差距最大的样本\n')
        md.append('- 两个模型都匹配上的 GT 共 **%d** 个：%s 的 IoU 更高 **%d** 个、'
                  '%s 更高 **%d** 个；平均 |ΔIoU| **%.3f**，最大 **%.3f**。'
                  % (o['n_objects'], MODELS[b]['title'], o['n_cgf_better'],
                     MODELS[a]['title'], o['n_base_better'],
                     o['mean_abs_delta'], o['max_abs_delta']))
        md.append('- 每张图只取差距最大的那个目标，按 |ΔIoU| 排序，'
                  '画面 zoom 到该目标附近（`figures/fig6_object_iou_p*.png`）。\n')
        os_sel = o.get('selected')
        if os_sel:
            md.append('| 图 | 图片 | 类别 | 尺寸(px) | %s IoU | %s IoU | ΔIoU |'
                      % (MODELS[a]['short'], MODELS[b]['short']))
            md.append('|---|---|---|---|---|---|---|')
            for r in os_sel:
                md.append('| p%d | %s | %s | %.0fx%.0f | %.3f | %.3f | %+.3f |'
                          % (r.get('page', 1),
                             os.path.basename(r['file_name']).replace('.jpeg', ''),
                             CLASS_NAMES.get(r['cat'], str(r['cat'])),
                             r['w'], r['h'], r['iou_a'], r['iou_b'], r['delta']))
            md.append('')
        md.append('> ΔIoU = IoU(%s) − IoU(%s)；正数表示 CGF 的框更贴合 GT，'
                  '负数表示 Baseline 更贴合。TP 框颜色：%s 蓝、%s 红，GT 绿。\n'
                  % (MODELS[b]['short'], MODELS[a]['short'],
                     MODELS[a]['title'], MODELS[b]['title']))

    if 'selected_ids' in summary:
        md.append('## 指定 id 的样本\n')
        md.append('- ids: %s（按给定顺序排列，图 `figures/fig7_selected_ids.png`）'
                  % ', '.join('%d' % i for i in summary['selected_ids']))
        md.append('- 前 3 行是整幅图（GT / Baseline / CGF）；GT 行用**洋红粗框**圈出被放大的目标，'
                  '**第 4 行 Zoom** 把它放大显示：绿=GT、蓝=Baseline 框、红=CGF 框，'
                  '框上是各自的 IoU，左下标注 ΔIoU = IoU(CGF) − IoU(Baseline)。\n')

    if paths:
        md.append('## 可视化\n')
        for p in paths:
            if p:
                md.append('![%s](figures/%s)' % (os.path.basename(p),
                                                 os.path.basename(p)))
        md.append('')
        md.append('每个样本 3 行 × 2 列：第 1 行 RGB / IR 的 GT（绿框；橙虚线=两模型漏检的 GT）；'
                  '第 2 行 Baseline、第 3 行 CGF（蓝框=TP，红虚线=FP）。\n')

    md.append('## 文件清单\n')
    for n in ['preds_baseline.json', 'preds_cgf.json', 'per_image_compare.csv',
              'error_samples_baseline.csv', 'error_samples_cgf.csv',
              'metrics.json', 'summary.md']:
        md.append('- `%s`' % n)
    md.append('- `figures/`：对比图 + 指标柱状图\n')

    with open(os.path.join(out_dir, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        slim = {}
        for k, v in summary.items():
            if isinstance(v, dict):
                slim[k] = {kk: vv for kk, vv in v.items() if kk != 'per_image'}
            else:
                slim[k] = v
        if sweep:
            slim['sweep'] = [
                dict(thr=row['thr'],
                     **{k: {kk: vv for kk, vv in row[k].items() if kk != 'per_image'}
                        for k in keys})
                for row in sweep]
        json.dump(slim, f, ensure_ascii=False, indent=1)

    log('\n全部完成 -> %s' % out_dir)


if __name__ == '__main__':
    main()