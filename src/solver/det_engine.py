"""
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
https://github.com/facebookresearch/detr/blob/main/engine.py

by lyuwenyu

modified for multispectral by yimingshaw
"""
# Modified for CGF (2026) -- see NOTICE.

# STATUS: PAPER — training/evaluation loops used by both entries.
# ---------------------------------------------------------------------------
# Engine for the detector.
#   train_one_epoch / evaluate   : single-image path (upstream RT-DETR).
#   train_one_epochX / evaluateX : paired IR+RGB path, i.e. what CGF uses. A batch is
#                                  (ir, rgb, targets); the model is called as model(ir, rgb).
# ---------------------------------------------------------------------------

import math
import os
import sys
import pathlib
from typing import Iterable

import torch
import torch.amp 

from src.data import CocoEvaluator
from src.misc import (MetricLogger, SmoothedValue, reduce_dict, dist)


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = kwargs.get('print_freq', 10)
    
    ema = kwargs.get('ema', None)
    scaler = kwargs.get('scaler', None)

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets)
            
            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets)

            loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        else:
            outputs = model(samples, targets)
            loss_dict = criterion(outputs, targets)
            
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            optimizer.step()
        
        # ema 
        if ema is not None:
            ema.update(model)

        loss_dict_reduced = reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"],
                             ctm_lr=optimizer.param_groups[-1]["lr"])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def ctm_grad_norm(model):
    """gradient norm of the CTM branch; shows whether clip_max_norm flattens it."""
    ctm = getattr(getattr(dist.de_parallel(model), 'encoder', None), 'ctm_aligner', None)
    if ctm is None:
        return 0.0
    sq = 0.0
    for p in ctm.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().pow(2).sum())
    return sq ** 0.5




def set_ctm_fuse_align(model: torch.nn.Module, on: bool):
    """runtime switch: apply the alignment result to the ctm_level features before fusion.

    returns how many objects were updated, which confirms model and ema.module stay in sync.
    """
    enc = getattr(dist.de_parallel(model), 'encoder', None)
    if enc is not None and hasattr(enc, 'ctm_align_before_fuse'):
        enc.ctm_align_before_fuse = bool(on)
        return 1
    return 0


def train_one_epoch_X(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('ctm_grad_norm', SmoothedValue(window_size=1, fmt='{value:.3f}'))
    metric_logger.add_meter('total_grad_norm', SmoothedValue(window_size=1, fmt='{value:.1f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = kwargs.get('print_freq', 10)

    ema = kwargs.get('ema', None)
    scaler = kwargs.get('scaler', None)

    for samples, samples1, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device)
        samples1 = samples1.to(device)

        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        ctm_diag = {}                       # CTM diagnostics only (weight 0), logged not optimised
        _gn = _ctm_gn = 0.0                 # gradient-norm diagnostics, stay 0 when clipping is off
        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, samples1, targets)

            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets)
                # ---- CTM alignment supervision (synthetic mild misalignment) ----
                ctm_losses = outputs.get('ctm_losses', {})
                _w_disp = float(getattr(getattr(dist.de_parallel(model), 'encoder', None),
                                        '_ctm_disp_w_eff', 1.0))
                ctm_weight_dict = {
                    'loss_ctm_disp': _w_disp,           # displacement regression (main signal)
                    'loss_ctm_disp_region': 0.5 * _w_disp,   # per-region displacement regression
                    'loss_ctm_vreg': 1.0,               # V regulariser, its own weight applied inside
                    'loss_ctm_dense': 0.0,               # off: measured useless and prone to diverging
                    'ctm_disp_err_px': 0.0,
                'ctm_disp_err_px_t0': 0.0,         # diagnostic: displacement error of round 1 (px)
                    'ctm_disp_err_x': 0.0,             # diagnostic: mean absolute error on dx (px)
                    'ctm_disp_err_y': 0.0,             # diagnostic: mean absolute error on dy (px)
                    'ctm_disp_acc_axis': 0.0,           # diagnostic: sign agreement of both axes
                    'ctm_disp_keep': 0.0,               # diagnostic: fraction of regions kept after filtering
                'ctm_gate_align_mean': 0.0,         # diagnostic: mean reliability gate r (1 = full aligned RGB)
                'ctm_film_gamma_mean': 0.0,         # diagnostic: mean FiLM gamma (1 = identity)
                'ctm_film_gamma_std': 0.0,          # diagnostic: per-channel std of FiLM gamma (0 = uniform)
                'ctm_film_beta_std': 0.0,           # diagnostic: per-channel std of FiLM beta (0 = no offset)
                # per-level (l0/l1/l2) variants: every key must be registered, since an
                # unregistered key would be treated as a real loss with weight 1.0
                'ctm_gate_align_mean_l0': 0.0, 'ctm_gate_align_mean_l1': 0.0,
                'ctm_gate_align_mean_l2': 0.0,
                'ctm_film_gamma_mean_l0': 0.0, 'ctm_film_gamma_mean_l1': 0.0,
                'ctm_film_gamma_mean_l2': 0.0,
                'ctm_film_gamma_std_l0': 0.0, 'ctm_film_gamma_std_l1': 0.0,
                'ctm_film_gamma_std_l2': 0.0,
                'ctm_film_beta_std_l0': 0.0, 'ctm_film_beta_std_l1': 0.0,
                'ctm_film_beta_std_l2': 0.0,
                    'ctm_crop_cells': 0.0,             # diagnostic: mean cumulative cropped cells
                    'ctm_sync_norm': 0.0,               # diagnostic: ||s_t|| at the last step (is the recurrence collapsing)
                    'ctm_r_action': 0.0,                # diagnostic: r of the action EMA (->1 means the query is frozen)
                    'ctm_logit_scale': 0.0,            # diagnostic: attention gain exp(logit_scale)
                    'ctm_pe_scale': 0.0,               # diagnostic: positional-encoding scale
                    'ctm_attn_conc': 0.0,               # diagnostic: attention concentration (0 = uniform)
                    'ctm_attn_sharp': 0.0,              # diagnostic: attention sharpness (0 = uniform, readout forced to 0)
                    'ctm_geom_lam': 0.0,                # diagnostic: contraction factor lambda from the position term
                    'ctm_geom_conf': 0.0,               # diagnostic: region confidence
                    'ctm_geom_inlier': 0.0,             # diagnostic: fraction of inlier queries per region
                    'ctm_logit_gain': 0.0,              # diagnostic: attention temperature
                    'ctm_c3_delta_abs': 0.0,   # diagnostic: mean magnitude of the FPN fourth path (0 = unused)
                }
                for k, v in ctm_losses.items():
                    w = ctm_weight_dict.get(k, 1.0)
                    if w > 0.0:
                        loss_dict[k] = v * w
                    else:
                        ctm_diag[k] = v.detach()        # weight 0, so pure diagnostic

            loss = sum(loss_dict.values())
            scaler.scale(loss).backward()

            if max_norm > 0:
                scaler.unscale_(optimizer)
                _ctm_gn = ctm_grad_norm(model)
                _gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        else:
            outputs = model(samples, samples1, targets)
            loss_dict = criterion(outputs, targets)
            # ---- CTM alignment supervision (synthetic mild misalignment) ----
            ctm_losses = outputs.get('ctm_losses', {})
            _w_disp = float(getattr(getattr(dist.de_parallel(model), 'encoder', None),
                                    '_ctm_disp_w_eff', 1.0))
            ctm_weight_dict = {
                'loss_ctm_disp': _w_disp,           # displacement regression (main signal)
                'loss_ctm_disp_region': 0.5 * _w_disp,   # per-region displacement regression
                'loss_ctm_dense': 0.0,               # off: measured useless and prone to diverging
                'ctm_disp_err_px': 0.0,
                'ctm_disp_err_px_t0': 0.0,         # diagnostic: displacement error of round 1 (px)
                'ctm_disp_err_x': 0.0,             # diagnostic: mean absolute error on dx (px)
                'ctm_disp_err_y': 0.0,             # diagnostic: mean absolute error on dy (px)
                'ctm_disp_acc_axis': 0.0,           # diagnostic: sign agreement of both axes
                'ctm_disp_keep': 0.0,               # diagnostic: fraction of regions kept after filtering
                'ctm_gate_align_mean': 0.0,         # diagnostic: mean reliability gate r (1 = full aligned RGB)
                'ctm_film_gamma_mean': 0.0,         # diagnostic: mean FiLM gamma (1 = identity)
                'ctm_film_gamma_std': 0.0,          # diagnostic: per-channel std of FiLM gamma (0 = uniform)
                'ctm_film_beta_std': 0.0,           # diagnostic: per-channel std of FiLM beta (0 = no offset)
                # per-level (l0/l1/l2) variants: every key must be registered, since an
                # unregistered key would be treated as a real loss with weight 1.0
                'ctm_gate_align_mean_l0': 0.0, 'ctm_gate_align_mean_l1': 0.0,
                'ctm_gate_align_mean_l2': 0.0,
                'ctm_film_gamma_mean_l0': 0.0, 'ctm_film_gamma_mean_l1': 0.0,
                'ctm_film_gamma_mean_l2': 0.0,
                'ctm_film_gamma_std_l0': 0.0, 'ctm_film_gamma_std_l1': 0.0,
                'ctm_film_gamma_std_l2': 0.0,
                'ctm_film_beta_std_l0': 0.0, 'ctm_film_beta_std_l1': 0.0,
                'ctm_film_beta_std_l2': 0.0,
                'ctm_crop_cells': 0.0,             # diagnostic: mean cumulative cropped cells
                'ctm_sync_norm': 0.0,               # diagnostic: ||s_t|| at the last step (is the recurrence collapsing)
                'ctm_r_action': 0.0,                # diagnostic: r of the action EMA (->1 means the query is frozen)
                'ctm_logit_scale': 0.0,            # diagnostic: attention gain exp(logit_scale)
                'ctm_pe_scale': 0.0,               # diagnostic: positional-encoding scale
                'ctm_attn_conc': 0.0,               # diagnostic: attention concentration (0 = uniform)
                'ctm_attn_sharp': 0.0,              # diagnostic: attention sharpness (0 = uniform, readout forced to 0)
                'ctm_geom_lam': 0.0,                # diagnostic: contraction factor lambda from the position term
                'ctm_geom_conf': 0.0,               # diagnostic: region confidence
                'ctm_geom_inlier': 0.0,             # diagnostic: fraction of inlier queries per region
                'ctm_logit_gain': 0.0,              # diagnostic: attention temperature
                'ctm_c3_delta_abs': 0.0,   # diagnostic: mean magnitude of the FPN fourth path (0 = unused)
            }
            for k, v in ctm_losses.items():
                w = ctm_weight_dict.get(k, 1.0)
                if w > 0.0:
                    loss_dict[k] = v * w
                else:
                    ctm_diag[k] = v.detach()        # weight 0, so pure diagnostic

            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()

            if max_norm > 0:
                _ctm_gn = ctm_grad_norm(model)
                _gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            optimizer.step()

        # ema
        if ema is not None:
            ema.update(model)

        loss_dict_reduced = reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        ctm_diag_reduced = reduce_dict(ctm_diag) if ctm_diag else {}
        metric_logger.update(loss=loss_value, **loss_dict_reduced, **ctm_diag_reduced)
        # gradient diagnostics: global norm before clipping, plus the CTM branch norm
        # CTM has no separate param group any more, so only the global lr is logged
        metric_logger.update(total_grad_norm=float(_gn), ctm_grad_norm=float(_ctm_gn))
        metric_logger.update(lr=optimizer.param_groups[-1]["lr"])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, postprocessors, data_loader, base_ds, device, output_dir):
    model.eval()
    criterion.eval()

    metric_logger = MetricLogger(delimiter="  ")
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    iou_types = postprocessors.iou_types
    coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    panoptic_evaluator = None
    # if 'panoptic' in postprocessors.keys():
    #     panoptic_evaluator = PanopticEvaluator(
    #         data_loader.dataset.ann_file,
    #         data_loader.dataset.ann_folder,
    #         output_dir=os.path.join(output_dir, "panoptic_eval"),
    #     )

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # with torch.autocast(device_type=str(device)):
        #     outputs = model(samples)

        outputs = model(samples)

        # loss_dict = criterion(outputs, targets)
        # weight_dict = criterion.weight_dict
        # # reduce losses over all GPUs for logging purposes
        # loss_dict_reduced = reduce_dict(loss_dict)
        # loss_dict_reduced_scaled = {k: v * weight_dict[k]
        #                             for k, v in loss_dict_reduced.items() if k in weight_dict}
        # loss_dict_reduced_unscaled = {f'{k}_unscaled': v
        #                               for k, v in loss_dict_reduced.items()}
        # metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
        #                      **loss_dict_reduced_scaled,
        #                      **loss_dict_reduced_unscaled)
        # metric_logger.update(class_error=loss_dict_reduced['class_error'])

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)        
        results = postprocessors(outputs, orig_target_sizes)
        # results = postprocessors(outputs, targets)

        # if 'segm' in postprocessors.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        # if panoptic_evaluator is not None:
        #     res_pano = postprocessors["panoptic"](outputs, target_sizes, orig_target_sizes)
        #     for i, target in enumerate(targets):
        #         image_id = target["image_id"].item()
        #         file_name = f"{image_id:012d}.png"
        #         res_pano[i]["image_id"] = image_id
        #         res_pano[i]["file_name"] = file_name
        #     panoptic_evaluator.update(res_pano)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
    if panoptic_evaluator is not None:
        panoptic_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    # panoptic_res = None
    # if panoptic_evaluator is not None:
    #     panoptic_res = panoptic_evaluator.summarize()
    
    stats = {}
    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()
            
    # if panoptic_res is not None:
    #     stats['PQ_all'] = panoptic_res["All"]
    #     stats['PQ_th'] = panoptic_res["Things"]
    #     stats['PQ_st'] = panoptic_res["Stuff"]

    return stats, coco_evaluator

@torch.no_grad()
def evaluateX(model: torch.nn.Module, criterion: torch.nn.Module, postprocessors, data_loader, base_ds, device,
             output_dir):
    model.eval()
    criterion.eval()

    metric_logger = MetricLogger(delimiter="  ")
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    iou_types = postprocessors.iou_types
    coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    panoptic_evaluator = None
    # if 'panoptic' in postprocessors.keys():
    #     panoptic_evaluator = PanopticEvaluator(
    #         data_loader.dataset.ann_file,
    #         data_loader.dataset.ann_folder,
    #         output_dir=os.path.join(output_dir, "panoptic_eval"),
    #     )

    for samples, samples1, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        samples1 = samples1.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # with torch.autocast(device_type=str(device)):
        #     outputs = model(samples)

        outputs = model(samples, samples1)

        # loss_dict = criterion(outputs, targets)
        # weight_dict = criterion.weight_dict
        # # reduce losses over all GPUs for logging purposes
        # loss_dict_reduced = reduce_dict(loss_dict)
        # loss_dict_reduced_scaled = {k: v * weight_dict[k]
        #                             for k, v in loss_dict_reduced.items() if k in weight_dict}
        # loss_dict_reduced_unscaled = {f'{k}_unscaled': v
        #                               for k, v in loss_dict_reduced.items()}
        # metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
        #                      **loss_dict_reduced_scaled,
        #                      **loss_dict_reduced_unscaled)
        # metric_logger.update(class_error=loss_dict_reduced['class_error'])

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors(outputs, orig_target_sizes)
        # results = postprocessors(outputs, targets)

        # if 'segm' in postprocessors.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        # if panoptic_evaluator is not None:
        #     res_pano = postprocessors["panoptic"](outputs, target_sizes, orig_target_sizes)
        #     for i, target in enumerate(targets):
        #         image_id = target["image_id"].item()
        #         file_name = f"{image_id:012d}.png"
        #         res_pano[i]["image_id"] = image_id
        #         res_pano[i]["file_name"] = file_name
        #     panoptic_evaluator.update(res_pano)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
    if panoptic_evaluator is not None:
        panoptic_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    # panoptic_res = None
    # if panoptic_evaluator is not None:
    #     panoptic_res = panoptic_evaluator.summarize()

    stats = {}
    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

    # if panoptic_res is not None:
    #     stats['PQ_all'] = panoptic_res["All"]
    #     stats['PQ_th'] = panoptic_res["Things"]
    #     stats['PQ_st'] = panoptic_res["Stuff"]

    return stats, coco_evaluator

