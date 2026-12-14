# -*- coding: utf-8 -*-
"""paired A/B on one checkpoint, flipping only ctm_align_before_fuse and reading COCO mAP.

  ON  = crop by the alignment result, the eval behaviour of the current run
  OFF = the bypass, exactly the same pipeline as the no-alignment baseline

weights are EMA, the source of test_coco_eval_bbox in the training log, so the protocol matches;
logged values sit alongside as a self-check, and a mismatch means the two protocols differ.
"""
import os
import sys
import time
import hashlib

import numpy as np
import torch

ROOT = os.environ.get('CGF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from src.core import YAMLConfig                                          # noqa: E402
from src.solver import DetSolver                                         # noqa: E402
from src.solver.det_engine import evaluateX, set_ctm_fuse_align          # noqa: E402
from src.data import get_coco_api_from_dataset                           # noqa: E402

CFG = 'configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml'
O = 'output/gmdetr_r50vd_6x_align_flir_X_train3'

# change only this: the checkpoint to evaluate, a bare name inside the output dir
CKPTS = ['checkpoint0038.pth', 'checkpoint0071.pth']

# values measured in log.txt, for the self-check only
LOGREF = {'checkpoint0038.pth': [0.4489, 0.8201, 0.4118],
          'checkpoint0071.pth': [0.4418, 0.8104, 0.3954]}
BASELINE = [0.4540, 0.8280, 0.4170]      # the no-alignment baseline supplied by the user

KEYS = ['mAP', 'mAP50', 'mAP75', 'mAP_s', 'mAP_m', 'mAP_l',
        'mAR1', 'mAR10', 'mAR100', 'mAR_s', 'mAR_m', 'mAR_l']

# (label, apply the crop, use the IR-fixed operator); ON-edges is the old operator training
# used, cropping IR and RGB together, which reproduces the logged self-check, while ON-irfix is
# the current ctm_ir_fixed=True, moving RGB only and zero-filling
MODES = [('ON-edges', True, False), ('ON-irfix', True, True), ('OFF', False, False)]


def md5(p, chunk=1 << 20):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def main():
    cfg = YAMLConfig(CFG)
    solver = DetSolver(cfg)
    t0 = time.time()
    solver.eval()                       # setup(): model/criterion/postprocessor/ema + val loader
    print('[setup] %.1fs  device=%s  use_ema=%s  clip_max_norm=%s'
          % (time.time() - t0, solver.device, cfg.use_ema, cfg.clip_max_norm))

    base_ds = get_coco_api_from_dataset(solver.val_dataloader.dataset)
    vl = solver.val_dataloader
    print('[val] n=%d  batch=%d  iters=%d' % (len(vl.dataset), vl.batch_size, len(vl)))

    # force the switch on every forward, and record the mean of the four applied boundary values
    MODE = [True]
    IRFIX = [False]
    AMAG = []

    def _pre(m, i):
        set_ctm_fuse_align(m, MODE[0])
        if hasattr(m.encoder, 'ctm_ir_fixed'):
            m.encoder.ctm_ir_fixed = IRFIX[0]

    solver.ema.module.register_forward_pre_hook(_pre)
    solver.ema.module.encoder.register_forward_hook(
        lambda m, i, o: AMAG.append(float(m._ctm_edge_bnd.abs().mean()) * 8.0)
        if getattr(m, '_ctm_edge_bnd', None) is not None else None)

    print('[op] yml 载入时 ctm_ir_fixed=%s（本次 A/B 会强制覆盖）'
          % getattr(solver.ema.module.encoder, 'ctm_ir_fixed', 'N/A'))

    out = {}
    for name in CKPTS:
        p = name if os.path.isabs(name) else os.path.join(O, name)
        if not os.path.exists(p):
            print('!! 缺文件 %s' % p)
            continue
        st = os.stat(p)
        state = torch.load(p, map_location='cpu', weights_only=False)
        solver.load_state_dict(state)
        print('\n===== %s  (%d B, %s, md5 %s) =====' % (
            name, st.st_size, time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(st.st_mtime)),
            md5(p)))
        print('  ckpt last_epoch=%s   has_ema=%s' % (state.get('last_epoch'), 'ema' in state))
        out[name] = {}
        for tag, on, irfix in MODES:
            MODE[0] = bool(on)
            IRFIX[0] = bool(irfix)
            AMAG.clear()
            set_ctm_fuse_align(solver.model, on)
            set_ctm_fuse_align(solver.ema.module, on)
            solver.model.encoder.ctm_ir_fixed = bool(irfix)
            solver.ema.module.encoder.ctm_ir_fixed = bool(irfix)
            t1 = time.time()
            with torch.no_grad():
                stats, _ = evaluateX(solver.ema.module, solver.criterion, solver.postprocessor,
                                     vl, base_ds, solver.device, None)
            b = [float(x) for x in stats['coco_eval_bbox']]
            out[name][tag] = b
            ad = float(np.mean(AMAG)) if AMAG else float('nan')
            print('  %-9s mAP=%.4f mAP50=%.4f mAP75=%.4f mAR100=%.4f  |Δ|均=%.2fpx  (%.0fs)'
                  % (tag, b[0], b[1], b[2], b[8], ad, time.time() - t1))

    print('\n\n================ 汇总 ================')
    for name in out:
        for tag, _, _ in MODES:
            b = out[name][tag]
            print('%-22s %-9s' % (name, tag) + ''.join('%-9.4f' % x for x in b[:3]))
        for a, b_ in [('ON-edges', 'OFF'), ('ON-irfix', 'OFF'), ('ON-irfix', 'ON-edges')]:
            if a in out[name] and b_ in out[name]:
                d = np.array(out[name][b_][:3]) - np.array(out[name][a][:3])
                print('%-22s %-9s' % ('  Δ(%s − %s)' % (b_, a), '') + ''.join('%+9.4f' % x for x in d))
        ref = LOGREF.get(name)
        for tag in ('ON-edges', 'ON-irfix'):
            if ref and tag in out[name]:
                e = np.array(out[name][tag][:3]) - np.array(ref)
                print('%-22s %-9s' % ('  selfcheck(%s−log)' % tag, '') + ''.join('%+9.4f' % x for x in e))
        if 'OFF' in out[name]:
            db = np.array(out[name]['OFF'][:3]) - np.array(BASELINE)
            print('%-22s %-9s' % ('  OFF−基线', '') + ''.join('%+9.4f' % x for x in db))
    print('\n判据：selfcheck(ON-edges−log)≈0 ⇒ 本工具与训练评估同口径；')
    print('      然后看 Δ(OFF − ON-edges)：=eval 时裁剪扣掉的 mAP。')
    print('ABMAP_DONE')


main()
