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
    """CTM 分支的梯度范数：用来判断全局 clip_max_norm 是否把这一小段梯度压没了。"""
    ctm = getattr(getattr(dist.de_parallel(model), 'encoder', None), 'ctm_aligner', None)
    if ctm is None:
        return 0.0
    sq = 0.0
    for p in ctm.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().pow(2).sum())
    return sq ** 0.5




def set_ctm_fuse_align(model: torch.nn.Module, on: bool):
    """运行期开关：融合前是否把 ctm_level 层（=C5）按对齐结果裁窗后写回。

    返回实际被设置的对象数（用于确认 model 与 ema.module 两边都同步了）。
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
        # for i in range(samples.shape[0]):
        #     img_tensor = samples[i]  # 获取单个图像的Tensor表示
        #     img_pil = TF.to_pil_image(img_tensor)  # 将Tensor转换为PIL图像
        #
        #     # 显示图像
        #     img_pil.show()
        #
        #     # 可选：如果希望每个图像保存到不同的文件中，可以在保存文件名中使用索引
        #     img_pil.save(f'./image0_{i}.png')
        # for i in range(samples1.shape[0]):
        #     img_tensor = samples1[i]  # 获取单个图像的Tensor表示
        #     img_pil = TF.to_pil_image(img_tensor)  # 将Tensor转换为PIL图像
        #
        #     # 显示图像
        #     img_pil.show()
        #
        #     # 可选：如果希望每个图像保存到不同的文件中，可以在保存文件名中使用索引
        #     img_pil.save(f'./image1_{i}.png')

        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        ctm_diag = {}                       # CTM 纯诊断量（权重 0）：只进日志
        _gn = _ctm_gn = 0.0                 # 梯度范数诊断（无裁剪时保持 0）
        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, samples1, targets)

            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets)
                # ---- CTM 对齐监督（合成微不对齐）----
                ctm_losses = outputs.get('ctm_losses', {})
                _w_disp = float(getattr(getattr(dist.de_parallel(model), 'encoder', None),
                                        '_ctm_disp_w_eff', 1.0))
                ctm_weight_dict = {
                    'loss_ctm_disp': _w_disp,           # 位移回归（主监督）
                    'loss_ctm_disp_region': 0.5 * _w_disp,   # 逐区域位移回归
                    'loss_ctm_vreg': 1.0,               # V 正则（权重在内部已乘）
                    'loss_ctm_dense': 0.0,               # 纯诊断：实测无益且会发散，关掉（代码保留）
                    'ctm_disp_err_px': 0.0,
                'ctm_disp_err_px_t0': 0.0,         # 纯诊断：第 1 轮位移误差（像素）
                    'ctm_disp_err_x': 0.0,             # 纯诊断：dx 轴平均绝对误差（像素）
                    'ctm_disp_err_y': 0.0,             # 纯诊断：dy 轴平均绝对误差（像素）
                    'ctm_disp_acc_axis': 0.0,           # 纯诊断：两轴方向符号正确率
                    'ctm_disp_keep': 0.0,               # 纯诊断：过滤后保留的区域比例
                'ctm_gate_align_mean': 0.0,         # 纯诊断：融合级可靠性门控 r 均值（1=完整使用对齐后 RGB 证据）
                'ctm_film_gamma_mean': 0.0,         # 纯诊断：FiLM γ 均值（1=恒等）
                'ctm_film_gamma_std': 0.0,          # 纯诊断：FiLM γ 逐通道标准差（0=均匀）
                'ctm_film_beta_std': 0.0,           # 纯诊断：FiLM β 逐通道标准差（0=无偏置）
                # ★ 分层（C3/C4）版本：所有层都登记，避免未登记的键被当成权重 1.0 的损失
                'ctm_gate_align_mean_l0': 0.0, 'ctm_gate_align_mean_l1': 0.0,
                'ctm_gate_align_mean_l2': 0.0,
                'ctm_film_gamma_mean_l0': 0.0, 'ctm_film_gamma_mean_l1': 0.0,
                'ctm_film_gamma_mean_l2': 0.0,
                'ctm_film_gamma_std_l0': 0.0, 'ctm_film_gamma_std_l1': 0.0,
                'ctm_film_gamma_std_l2': 0.0,
                'ctm_film_beta_std_l0': 0.0, 'ctm_film_beta_std_l1': 0.0,
                'ctm_film_beta_std_l2': 0.0,
                    'ctm_crop_cells': 0.0,             # 纯诊断：平均累计裁掉多少格（对齐量）
                    'ctm_sync_norm': 0.0,               # 纯诊断：末步 ‖s_t‖（递推是否塌缩）
                    'ctm_r_action': 0.0,                # 纯诊断：action EMA 的 r（→1 = query 冻结）
                    'ctm_logit_scale': 0.0,            # 纯诊断：注意力增益 exp(logit_scale)
                    'ctm_pe_scale': 0.0,               # 纯诊断：位置编码尺度
                    'ctm_attn_conc': 0.0,               # 纯诊断：注意力集中度（0=均匀）
                    'ctm_attn_sharp': 0.0,              # 纯诊断：注意力锐度（0=完全均匀 ⇒ 读数必为 0）
                    'ctm_geom_lam': 0.0,                # 纯诊断：位置项投影估出的收缩系数 λ
                    'ctm_geom_conf': 0.0,               # 纯诊断：区域置信度
                    'ctm_geom_inlier': 0.0,             # 纯诊断：区域内 query 共识比例
                    'ctm_logit_gain': 0.0,              # 纯诊断：注意力温度
                    'ctm_c3_delta_abs': 0.0,   # 纯诊断：FPN 第四路偏置项 Δ 的平均幅度（≈0 = 该路未被使用）
                }
                for k, v in ctm_losses.items():
                    w = ctm_weight_dict.get(k, 1.0)
                    if w > 0.0:
                        loss_dict[k] = v * w
                    else:
                        ctm_diag[k] = v.detach()        # 权重 0 → 纯诊断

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
            # ---- CTM 对齐监督（合成微不对齐）----
            ctm_losses = outputs.get('ctm_losses', {})
            _w_disp = float(getattr(getattr(dist.de_parallel(model), 'encoder', None),
                                    '_ctm_disp_w_eff', 1.0))
            ctm_weight_dict = {
                'loss_ctm_disp': _w_disp,           # 位移回归（主监督）
                'loss_ctm_disp_region': 0.5 * _w_disp,   # 逐区域位移回归
                'loss_ctm_dense': 0.0,               # 纯诊断：实测无益且会发散，关掉（代码保留）
                'ctm_disp_err_px': 0.0,
                'ctm_disp_err_px_t0': 0.0,         # 纯诊断：第 1 轮位移误差（像素）
                'ctm_disp_err_x': 0.0,             # 纯诊断：dx 轴平均绝对误差（像素）
                'ctm_disp_err_y': 0.0,             # 纯诊断：dy 轴平均绝对误差（像素）
                'ctm_disp_acc_axis': 0.0,           # 纯诊断：两轴方向符号正确率
                'ctm_disp_keep': 0.0,               # 纯诊断：过滤后保留的区域比例
                'ctm_gate_align_mean': 0.0,         # 纯诊断：融合级可靠性门控 r 均值（1=完整使用对齐后 RGB 证据）
                'ctm_film_gamma_mean': 0.0,         # 纯诊断：FiLM γ 均值（1=恒等）
                'ctm_film_gamma_std': 0.0,          # 纯诊断：FiLM γ 逐通道标准差（0=均匀）
                'ctm_film_beta_std': 0.0,           # 纯诊断：FiLM β 逐通道标准差（0=无偏置）
                # ★ 分层（C3/C4）版本：所有层都登记，避免未登记的键被当成权重 1.0 的损失
                'ctm_gate_align_mean_l0': 0.0, 'ctm_gate_align_mean_l1': 0.0,
                'ctm_gate_align_mean_l2': 0.0,
                'ctm_film_gamma_mean_l0': 0.0, 'ctm_film_gamma_mean_l1': 0.0,
                'ctm_film_gamma_mean_l2': 0.0,
                'ctm_film_gamma_std_l0': 0.0, 'ctm_film_gamma_std_l1': 0.0,
                'ctm_film_gamma_std_l2': 0.0,
                'ctm_film_beta_std_l0': 0.0, 'ctm_film_beta_std_l1': 0.0,
                'ctm_film_beta_std_l2': 0.0,
                'ctm_crop_cells': 0.0,             # 纯诊断：平均累计裁掉多少格（对齐量）
                'ctm_sync_norm': 0.0,               # 纯诊断：末步 ‖s_t‖（递推是否塌缩）
                'ctm_r_action': 0.0,                # 纯诊断：action EMA 的 r（→1 = query 冻结）
                'ctm_logit_scale': 0.0,            # 纯诊断：注意力增益 exp(logit_scale)
                'ctm_pe_scale': 0.0,               # 纯诊断：位置编码尺度
                'ctm_attn_conc': 0.0,               # 纯诊断：注意力集中度（0=均匀）
                'ctm_attn_sharp': 0.0,              # 纯诊断：注意力锐度（0=完全均匀 ⇒ 读数必为 0）
                'ctm_geom_lam': 0.0,                # 纯诊断：位置项投影估出的收缩系数 λ
                'ctm_geom_conf': 0.0,               # 纯诊断：区域置信度
                'ctm_geom_inlier': 0.0,             # 纯诊断：区域内 query 共识比例
                'ctm_logit_gain': 0.0,              # 纯诊断：注意力温度
                'ctm_c3_delta_abs': 0.0,   # 纯诊断：FPN 第四路偏置项 Δ 的平均幅度（≈0 = 该路未被使用）
            }
            for k, v in ctm_losses.items():
                w = ctm_weight_dict.get(k, 1.0)
                if w > 0.0:
                    loss_dict[k] = v * w
                else:
                    ctm_diag[k] = v.detach()        # 权重 0 → 纯诊断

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
        # 梯度诊断：全局范数（裁剪前）与 CTM 分支范数
        # ★ CTM 已无独立参数组（optimizer.yml 里已删），所以只记录全局 lr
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

