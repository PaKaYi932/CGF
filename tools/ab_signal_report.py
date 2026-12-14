# -*- coding: utf-8 -*-
"""summarise best-epoch COCO mAP across alignment-signal ablation runs in one output_dir.

meant for the workflow where ctm_mod_signals in train3.yml is edited and training rerun into the
same output_dir: log.txt accumulates per run, a new run showing up as an epoch going backwards,
with every line carrying meta_ctm_mod_signals.

usage:
    python tools/ab_signal_report.py                 # only runs with a signal tag
    python tools/ab_signal_report.py --all           # include older untagged runs
    python tools/ab_signal_report.py --dir output/xxx
    python tools/ab_signal_report.py --csv result.csv

protocol: per run take the largest test_coco_eval_bbox[0], the best mAP, not the last epoch.
"""
import argparse
import csv
import json
import os
import sys

DEFAULT_DIR = 'output/gmdetr_r50vd_6x_align_flir_X_train3'
SIGNAL_ORDER = ('dx', 'dy', 'lam1', 'lam2', 'agree', 'lam')
NOISE = 0.007          # spread across runs of the same recipe, measured at about 0.7 mAP


def load_rows(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def split_runs(rows):
    runs, cur = [], []
    for r in rows:
        if cur and r.get('epoch', 0) <= cur[-1].get('epoch', 0):
            runs.append(cur)
            cur = []
        cur.append(r)
    if cur:
        runs.append(cur)
    return runs


def fmt_signals(sig):
    if sig is None:
        return '? (旧 run)'
    if len(sig) == 0:
        return 'none'
    return ','.join(sig)


def summarize(run, idx):
    rows = [r for r in run if 'test_coco_eval_bbox' in r]
    if not rows:
        return None
    best = max(rows, key=lambda r: r['test_coco_eval_bbox'][0])
    b = best['test_coco_eval_bbox']
    sig = gate = None
    for r in reversed(rows):
        if 'meta_ctm_mod_signals' in r:
            sig = r['meta_ctm_mod_signals']
        if 'meta_ctm_use_gate' in r:
            gate = r['meta_ctm_use_gate']
        if sig is not None and gate is not None:
            break
    return {
        'run': idx,
        'tagged': sig is not None,
        'signals': sig,
        'sig_str': fmt_signals(sig),
        'gate': gate,
        'gate_str': ('gate' if gate is True else 'no-gate' if gate is False else '?'),
        'ep0': rows[0].get('epoch'),
        'ep1': rows[-1].get('epoch'),
        'best_ep': best.get('epoch'),
        'mAP': b[0], 'mAP50': b[1], 'mAP75': b[2],
        'last_ep': rows[-1].get('epoch'),
        'last_mAP': rows[-1]['test_coco_eval_bbox'][0],
        'ctm_disp': rows[-1].get('train_loss_ctm_disp'),
        'n': len(rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=DEFAULT_DIR, help='run 的输出目录（默认 train3）')
    ap.add_argument('--all', action='store_true', help='连没有 meta_ctm_mod_signals 的旧 run 一起列')
    ap.add_argument('--csv', default=None, help='可选：把汇总表写成 csv')
    args = ap.parse_args()

    log = os.path.join(args.dir, 'log.txt')
    if not os.path.isfile(log):
        print('[missing] %s' % log)
        return 1
    rows = load_rows(log)
    if not rows:
        print('[empty] %s' % log)
        return 1

    runs = split_runs(rows)
    sums = [s for s in (summarize(r, i) for i, r in enumerate(runs)) if s is not None]
    tagged = [s for s in sums if s['tagged']]
    if args.all:
        shown = sums
    elif tagged:
        shown = tagged
    else:
        shown = sums[-1:]
        print('（log 里还没有带 meta_ctm_mod_signals 的新 run，先显示最后一个 run；'
              '加 --all 可看全部历史）\n')

    if not shown:
        print('没有可汇总的 run')
        return 1

    full = [s for s in shown if s['signals'] is not None
            and set(s['signals']) == set(SIGNAL_ORDER)]
    base = full[0] if full else shown[0]

    for s in shown:
        print('[run%02d] ep%3s..%-3s best_ep=%3s  mAP=%.4f  mAP50=%.4f  mAP75=%.4f  '
              'last_ep=%3s last_mAP=%.4f  ctm_disp=%s  signals=%s  gate=%s'
              % (s['run'], s['ep0'], s['ep1'], s['best_ep'], s['mAP'], s['mAP50'],
                 s['mAP75'], s['last_ep'], s['last_mAP'],
                 'n/a' if s['ctm_disp'] is None else '%.3f' % s['ctm_disp'],
                 s['sig_str'], s['gate_str']))

    print('\n| run | signals / gate | epochs | best ep | mAP | mAP50 | mAP75 | ΔmAP vs %s | last mAP |'
          % ('run%02d' % base['run'] if base is not None else '-'))
    print('|---|---|---|---|---|---|---|---|---|')
    for s in shown:
        dm = '-' if s is base else '%+.4f' % (s['mAP'] - base['mAP'])
        print('| run%02d | %s / %s | %s-%s | %s | %.4f | %.4f | %.4f | %s | %.4f |'
              % (s['run'], s['sig_str'], s['gate_str'], s['ep0'], s['ep1'], s['best_ep'],
                 s['mAP'], s['mAP50'], s['mAP75'], dm, s['last_mAP']))
    print('\n注：同配方 run 间散布约 %.3f mAP；|ΔmAP| < %.3f 不能下结论。'
          % (NOISE, NOISE))
    if any(s['signals'] is None for s in shown):
        print('    “?” = 该 run 早于 ctm_mod_signals 日志字段，无法确认信号子集。')

    if args.csv:
        with open(args.csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['run', 'signals', 'gate', 'epoch_start', 'epoch_end', 'best_epoch',
                        'mAP', 'mAP50', 'mAP75', 'delta_mAP_vs_base',
                        'last_epoch', 'last_mAP', 'ctm_disp'])
            for s in shown:
                w.writerow([s['run'], s['sig_str'], s['gate_str'], s['ep0'], s['ep1'], s['best_ep'],
                            '%.6f' % s['mAP'], '%.6f' % s['mAP50'], '%.6f' % s['mAP75'],
                            '' if s is base else '%.6f' % (s['mAP'] - base['mAP']),
                            s['last_ep'], '%.6f' % s['last_mAP'],
                            '' if s['ctm_disp'] is None else '%.6f' % s['ctm_disp']])
        print('csv -> %s' % args.csv)
    return 0


if __name__ == '__main__':
    sys.exit(main())
