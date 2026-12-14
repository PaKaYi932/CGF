'''
by lyuwenyu
modified for multispectral by yimingshaw
'''
# Modified for CGF (2026) -- see NOTICE.

# STATUS: PAPER.
# ---------------------------------------------------------------------------
# DetSolver wraps the config into train/val loops.
#   fit / val  : single-image entry (tools/train.py).
#   fitX / valX: paired IR+RGB entry (tools/train_X.py) — this is the one used by CGF.
# ---------------------------------------------------------------------------
import os
import time 
import json
import datetime

import torch 

from src.misc import dist
from src.data import get_coco_api_from_dataset

from .solver import BaseSolver
from .det_engine import (train_one_epoch, evaluate, train_one_epoch_X, evaluateX,
                         set_ctm_fuse_align)


class DetSolver(BaseSolver):

    def _maybe_save_best(self, epoch, test_stats):
        """overwrite output_dir/best.pth whenever AP improves (rank0 only, weights only).

        saves the copy used for evaluation -- EMA when enabled, else de_parallel(model) --
        under both 'model' and 'ema' keys so `--test-only -r best.pth` reproduces directly.
        """
        if not self.output_dir:
            return
        bbox = (test_stats or {}).get('coco_eval_bbox')
        if not bbox:
            return
        ap = float(bbox[0])
        if not hasattr(self, '_best_ap'):
            self._best_ap = None
        if self._best_ap is not None and ap <= self._best_ap:
            return
        self._best_ap = ap

        module = self.ema.module if self.ema is not None else dist.de_parallel(self.model)
        weights = module.state_dict()
        state = {
            'model': weights,
            'epoch': int(epoch),
            'coco_eval_bbox': list(bbox),
            'note': 'best-AP weights only (EMA if use_ema); no optimizer/lr_scheduler',
        }
        if self.ema is not None:
            state['ema'] = self.ema.state_dict()   # shares storage with 'model'
        path = self.output_dir / 'best.pth'
        dist.save_on_master(state, path)
        print('  \u2605 [best] AP=%.4f @epoch %d  \u2192 %s' % (ap, epoch, path))

    def fit(self, ):
        print("Start training")
        self.train()

        args = self.cfg 
        
        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('number of params:', n_parameters)

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
        # best_stat = {'coco_eval_bbox': 0, 'coco_eval_masks': 0, 'epoch': -1, }
        best_stat = {'epoch': -1, }

        start_time = time.time()
        for epoch in range(self.last_epoch + 1, args.epoches):
            if dist.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            train_stats = train_one_epoch(
                self.model, self.criterion, self.train_dataloader, self.optimizer, self.device, epoch,
                args.clip_max_norm, print_freq=args.log_step, ema=self.ema, scaler=self.scaler)

            self.lr_scheduler.step()
            
            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'checkpoint.pth']
                # extra checkpoint before LR drop and every 100 epochs
                if (epoch + 1) % args.checkpoint_step == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist.save_on_master(self.state_dict(epoch), checkpoint_path)

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module, self.criterion, self.postprocessor, self.val_dataloader, base_ds, self.device, self.output_dir
            )

            # TODO 
            for k in test_stats.keys():
                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]
            print('best_stat: ', best_stat)
            self._maybe_save_best(epoch, test_stats)


            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'test_{k}': v for k, v in test_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}

            if self.output_dir and dist.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                    self.output_dir / "eval" / name)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))


    def val(self, ):
        self.eval()

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
        
        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
                self.val_dataloader, base_ds, self.device, self.output_dir)
                
        if self.output_dir:
            dist.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")
        
        return

    def fitX(self, ):
        print("Start training")
        self.train()

        args = self.cfg

        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('number of params:', n_parameters)

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
        # best_stat = {'coco_eval_bbox': 0, 'coco_eval_masks': 0, 'epoch': -1, }
        best_stat = {'epoch': -1, }

        start_time = time.time()
        # alignment hand-over schedule (ctm_pretrain_epochs = 15): for the first _pre
        # epochs the aligner only observes -- every parameter still trains on detection
        # plus displacement loss, but pre-fusion alignment stays off, so the alignment
        # cannot disturb the detection path; from epoch _pre on the estimate is applied
        # to the ctm_level features before fusion.
        # read it from yaml_cfg: YAMLConfig only exposes a fixed set of keys as attributes
        _raw_cfg = getattr(args, 'yaml_cfg', None) or {}
        _pre = int(getattr(args, 'ctm_pretrain_epochs', None)
                   or _raw_cfg.get('ctm_pretrain_epochs', 0) or 0)
        _enc0 = getattr(dist.de_parallel(self.model), 'encoder', None)
        _ctm0 = getattr(_enc0, 'ctm_aligner', None)
        # synthetic misalignment magnitude decays linearly:
        # [start cells, end cells, start epoch, end epoch]
        _enc_cfg = _raw_cfg.get('EfficientFusionEncoder', {}) or {}
        _sched = getattr(args, 'ctm_shift_sched', None) or _enc_cfg.get('ctm_shift_sched')
        if _sched is not None:
            if len(_sched) != 4:
                raise ValueError('ctm_shift_sched 需要 4 个数：'
                                 '[起始格, 结束格, 起始轮, 结束轮]，收到 %r' % (_sched,))
            _sched = [float(v) for v in _sched]
        _disp_w0 = float(getattr(_enc0, 'ctm_disp_loss_weight', 1.0))
        _disp_stop = int(getattr(_enc0, 'ctm_disp_loss_stop', -1))
        _disp_cur = None
        _cells0 = tuple(float(v) for v in getattr(_enc0, 'ctm_shift_cells', (1, 3)))
        _prob0 = float(getattr(_enc0, 'ctm_shift_prob', 0.0))
        _cells_cur = _cells0
        print('  ★ 对齐配置自检：ctm_type=%s  ctm_level=%s  align_before_fuse(初始)=%s  '
              'gt_feature_scale=%s  region_px=%s  Dmax=%s  rounds=%s  '
              'mod_signals=%s  use_gate=%s'
              % (type(_ctm0).__name__ if _ctm0 is not None else None,
                 getattr(_enc0, 'ctm_level', None),
                 getattr(_enc0, 'ctm_align_before_fuse', None),
                 getattr(_enc0, 'ctm_gt_feature_scale', None),
                 getattr(_ctm0, 'region_px', None), getattr(_ctm0, 'shift_dmax', None),
                 getattr(_ctm0, 'rounds', None),
                 list(getattr(_enc0, 'ctm_mod_signals', ()) or ()),
                 bool(getattr(_enc0, 'ctm_use_gate', True))))
        _use_ctm = bool(getattr(_enc0, 'use_ctm', False))
        print('  ★ CTM 开关：use_ctm=%s  ctm_aligner=%s'
              % (_use_ctm, type(_ctm0).__name__ if _ctm0 is not None else None))
        if 'use_ctm' in _raw_cfg:
            print('  ⚠ 顶层 use_ctm=%r 不会生效：必须写在 EfficientFusionEncoder: 下面'
                  % (_raw_cfg.get('use_ctm'),))
        _misplaced = [k for k in ('ctm_level', 'ctm_type', 'ctm_use_gate', 'ctm_use_film',
                                  'ctm_mod_signals', 'ctm_mod_levels', 'ctm_align_levels',
                                  'ctm_align_warp_rgb', 'ctm_align_mode')
                      if k in _raw_cfg]
        if _misplaced:
            print('  ⚠ 这些键写在顶层、不会生效，请移到 EfficientFusionEncoder: 下：%s'
                  % ', '.join(_misplaced))
        _synth = bool(getattr(_enc0, 'ctm_synth_shift_on', False))
        print('  ★ 合成错位：ctm_synth_shift=%s ⇒ %s'
              % (getattr(_enc0, 'ctm_synth_shift', '?'),
                 'ON（随机裁窗 + RGB 偏移）' if _synth else 'OFF（输入原封不动）'))
        if _synth and not _use_ctm:
            print('  ⚠ 只抖动、不补偿：合成错位会持续降质且没有对齐分支可救'
                  '（这是对照臂，别当主模型）')
        if _use_ctm and not _synth:
            print('  ⚠ 有对齐模块但没有合成错位：位移监督目标恒为 0，对齐头学不到东西')
        if _sched is not None:
            print('  ★ 错位幅度调度：epoch %d 起 %.2f 格 → epoch %d 起 %.2f 格（线性）'
                  % (int(_sched[2]), _sched[0], int(_sched[3]), _sched[1]))
        if _disp_stop >= 0 or abs(_disp_w0 - 1.0) > 1e-9:
            print('  ★ 位移损失：总权重 %.2f%s'
                  % (_disp_w0, ('，epoch %d 起停止（只记日志）' % _disp_stop)
                     if _disp_stop >= 0 else ''))
        print('  ★ a@V 融合前增强：enhance=%s  levels=%s（残差 + 零初始化）'
              % (bool(getattr(_enc0, 'ctm_xfer_enhance', False)),
                 list(getattr(_enc0, 'ctm_xfer_enh_levels', ()) or ())))
        print('  ★ A2 融合上下文：fuse_ctx=%s  levels=%s  ch=%s  signals=%s'
              % (bool(getattr(_enc0, 'ctm_fuse_ctx', False)),
                 list(getattr(_enc0, 'ctm_fuse_ctx_levels', ()) or ()),
                 getattr(_enc0, 'ctm_fuse_ctx_ch', None),
                 list(getattr(_enc0, 'ctm_fuse_ctx_signals', ()) or ())))
        if _use_ctm:
            if _pre < 0:
                print('  ★ 对齐接入计划：ctm_pretrain_epochs=%d ⇒ 不接管，'
                      '全程按 yml 的 ctm_align_before_fuse=%s'
                      % (_pre, bool(getattr(_enc0, 'ctm_align_before_fuse', True))))
            else:
                print('  ★ 对齐接入计划：epoch 0..%d 只观测几何（不 warp/不门控，'
                      'FiLM 与 A2 上下文仍生效）；epoch %d 起施加几何 warp'
                      % (_pre - 1, _pre) if _pre > 0 else
                      '  ★ 对齐接入计划：ctm_pretrain_epochs=0 ⇒ 从第 0 轮起就施加几何 warp')
        else:
            print('  ★ 对齐接入计划：use_ctm=False ⇒ 全程不对齐、不调制、也不合成错位')

        # record the effective config and seed, and tag every log line with them:
        # checkpoints only hold model/optimizer/ema/date/last_epoch, so once a config
        # changes there is no way to tell which recipe produced a given best result
        _seed_v = os.environ.get('GM_SEED', _raw_cfg.get('seed', None))
        _cfg_path = os.environ.get('GM_CONFIG', '')
        print('  ★ 本轮标识：seed=%s  config=%s' % (_seed_v, os.path.basename(_cfg_path) or '(未知)'))
        try:
            if self.output_dir:
                os.makedirs(str(self.output_dir), exist_ok=True)
                import json as _json
                with open(os.path.join(str(self.output_dir), 'config_used.json'), 'w',
                          encoding='utf-8') as _f:
                    _json.dump({'seed': _seed_v, 'config_path': _cfg_path,
                                'merged_cfg': _raw_cfg}, _f, ensure_ascii=False,
                               indent=1, default=str)
                print('  ★ 有效配置已存档：%s/config_used.json'
                      % str(self.output_dir))
        except Exception as _e:
            print('  ⚠ 配置存档失败（忽略，不影响训练）：%r' % _e)
        _meta = {}
        try:
            _meta = {
                'seed': _seed_v,
                'config': os.path.basename(_cfg_path) or None,
                'ctm_level': getattr(_enc0, 'ctm_level', None),
                'ctm_align_levels': list(getattr(_enc0, 'ctm_align_levels', ()) or ()),
                'ctm_align_pad': getattr(_enc0, 'ctm_align_pad', None),
                'ctm_align_before_fuse': bool(getattr(_enc0, 'ctm_align_before_fuse', False)),
                'ctm_pretrain_epochs': _pre,
                'ctm_region_px': getattr(_ctm0, 'region_px', None),
                'ctm_mod_signals': list(getattr(_enc0, 'ctm_mod_signals', ()) or ()),
                'ctm_gate_signals': list(getattr(_enc0, 'ctm_gate_signals', ()) or ()),
                'ctm_use_film': bool(getattr(_enc0, 'ctm_use_film', True)),
                'ctm_use_gate': bool(getattr(_enc0, 'ctm_use_gate', True)),
                'ctm_fuse_ctx': bool(getattr(_enc0, 'ctm_fuse_ctx', False)),
                'ctm_fuse_ctx_ch': getattr(_enc0, 'ctm_fuse_ctx_ch', None),
                'ctm_fuse_ctx_levels': list(getattr(_enc0, 'ctm_fuse_ctx_levels', ()) or ()),
                'ctm_xfer_enhance': bool(getattr(_enc0, 'ctm_xfer_enhance', False)),
                'ctm_xfer_enh_levels': list(getattr(_enc0, 'ctm_xfer_enh_levels', ()) or ()),
                'ctm_fuse_ctx_signals': list(getattr(_enc0, 'ctm_fuse_ctx_signals', ()) or ()),
                'ctm_synth_shift': getattr(_enc0, 'ctm_synth_shift', None),
                'ctm_synth_shift_on': bool(getattr(_enc0, 'ctm_synth_shift_on', False)),
                'ctm_shift_cells': list(getattr(_enc0, 'ctm_shift_cells', ()) or ()),
                'ctm_shift_dmax': getattr(_ctm0, 'shift_dmax', None),
                'ctm_gt_feature_scale': bool(getattr(_enc0, 'ctm_gt_feature_scale', False)),
                'batch_size': (self.cfg.yaml_cfg.get('train_dataloader', {}) or {}).get('batch_size'),
                'epoches': getattr(args, 'epoches', None),
            }
        except Exception as _e:
            print('  ⚠ 日志标识字段生成失败（忽略）：%r' % _e)

        _cur_fuse = None
        for epoch in range(self.last_epoch + 1, args.epoches):
            if dist.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            # total displacement-loss weight and its stop epoch, pushed to the encoder
            # so the engine can multiply by it directly
            if _enc0 is not None and _use_ctm:
                _deff = 0.0 if (_disp_stop >= 0 and epoch >= _disp_stop) else _disp_w0
                if _disp_cur is None or abs(_deff - _disp_cur) > 1e-9:
                    _disp_cur = _deff
                    for _mm in (self.model, getattr(self.ema, 'module', None)):
                        _ee = getattr(dist.de_parallel(_mm), 'encoder', None)
                        if _ee is not None:
                            _ee._ctm_disp_w_eff = _deff
                    print('  ★ [位移损失] epoch %d：权重 = %.2f%s'
                          % (epoch, _deff,
                             '（已停止，仅记录）' if _deff == 0 else ''))

            # linear decay of the synthetic misalignment magnitude (training augmentation only)
            if _sched is not None and _use_ctm and _enc0 is not None:
                _a, _b, _e0, _e1 = _sched
                _t = (0.0 if _e1 <= _e0
                      else min(max((epoch - _e0) / (_e1 - _e0), 0.0), 1.0))
                _mag = _a + (_b - _a) * _t
                _ratio = (_mag / _a) if _a > 1e-6 else 1.0
                _new = (max(_cells0[0] * _ratio, 0.0), max(_mag, 0.0))
                _stride = int(_enc0.feat_strides[_enc0.ctm_level])
                _on = int(round(_new[1] * _stride)) >= 1
                if abs(_new[1] - _cells_cur[1]) > 1e-4:
                    _cells_cur = _new
                    for _mm in (self.model, getattr(self.ema, 'module', None)):
                        _ee = getattr(dist.de_parallel(_mm), 'encoder', None)
                        if _ee is not None:
                            _ee.ctm_shift_cells = _new
                            _ee.ctm_shift_prob = _prob0 if _on else 0.0
                    print('  ★ [错位幅度] epoch %d：ctm_shift_cells=[%.2f, %.2f] 格'
                          '（合成 %s）'
                          % (epoch, _new[0], _new[1], 'ON' if _on else 'OFF'))

            # alignment hand-over switch; model and ema.module must agree or train and eval disagree
            if _pre < 0:
                _fuse_on = None          # <0 means 'do not take over', keep the yml value
            else:
                _fuse_on = epoch >= _pre
            if _use_ctm and _fuse_on is not None and _fuse_on != _cur_fuse:
                _cur_fuse = _fuse_on
                _n = set_ctm_fuse_align(self.model, _fuse_on)
                if self.ema is not None:
                    _n += set_ctm_fuse_align(self.ema.module, _fuse_on)
                print('  ★ [对齐接入] epoch %d：ctm_align_before_fuse = %s（%s；已同步 %d 个模块）'
                      % (epoch, _fuse_on,
                         '对齐结果开始作用于 ctm_level 层（当前 C3）再送融合' if _fuse_on
                         else '对齐模块只观测、不介入检测路径', _n))


            train_stats = train_one_epoch_X(
                self.model, self.criterion, self.train_dataloader, self.optimizer, self.device, epoch,
                args.clip_max_norm, print_freq=args.log_step, ema=self.ema, scaler=self.scaler)

            self.lr_scheduler.step()

            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'checkpoint.pth']
                # extra checkpoint before LR drop and every 100 epochs
                if (epoch + 1) % args.checkpoint_step == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist.save_on_master(self.state_dict(epoch), checkpoint_path)

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluateX(
                module, self.criterion, self.postprocessor, self.val_dataloader, base_ds, self.device, self.output_dir
            )

            # TODO
            for k in test_stats.keys():
                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]
            print('best_stat: ', best_stat)
            self._maybe_save_best(epoch, test_stats)

            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         **{f'test_{k}': v for k, v in test_stats.items()},
                         **{f'meta_{k}': v for k, v in _meta.items()},
                         'epoch': epoch,
                         'n_parameters': n_parameters}

            if self.output_dir and dist.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                       self.output_dir / "eval" / name)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))

    def valX(self, ):
        self.eval()

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluateX(module, self.criterion, self.postprocessor,
                                              self.val_dataloader, base_ds, self.device, self.output_dir)

        if self.output_dir:
            dist.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")

        return