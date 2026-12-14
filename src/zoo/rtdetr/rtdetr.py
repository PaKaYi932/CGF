"""by lyuwenyu
"""
# Modified for CGF (2026) -- see NOTICE.

import torch 
import torch.distributed as tdist
import torch.nn as nn 
import torch.nn.functional as F 

import numpy as np 

from src.core import register


__all__ = ['RTDETR', 'RTDETRX']


def _pick_multi_scale(multi_scale, device):
    """多尺度训练：在所有 rank 上取【同一个】输入尺寸。

    SyncBN（以及任何基于集合通信的层）要求各 rank 本轮的空间尺寸一致。
    原本靠"各 rank 种子相同 + 每轮抽样次数相同"隐式保证，一旦某处多/少消耗
    一次 RNG 就会在集合通信上卡死（hang，不报错）。这里把 rank0 抽到的尺寸
    广播出去，把隐式前提变成显式保证。
    · 各 rank 本已同步时，广播结果与各自抽样完全一致 ⇒ 数值行为不变；
    · 非分布式或进程组未初始化时，退化为本地抽样。
    """
    sz = int(np.random.choice(multi_scale))
    if tdist.is_available() and tdist.is_initialized():
        _t = torch.tensor([sz], device=device, dtype=torch.long)
        tdist.broadcast(_t, src=0)
        sz = int(_t.item())
    return sz


@register
class RTDETR(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder', ]

    def __init__(self, backbone: nn.Module, encoder, decoder, multi_scale=None):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder
        self.multi_scale = multi_scale
        
    def forward(self, x, targets=None):
        if self.multi_scale and self.training:
            sz = _pick_multi_scale(self.multi_scale, x.device)
            x = F.interpolate(x, size=[sz, sz])
            
        x = self.backbone(x)
        x = self.encoder(x)        
        x = self.decoder(x, targets)

        return x
    
    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self 


@register
class RTDETRX(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder', ]

    def __init__(self, backbone: nn.Module, encoder, decoder, multi_scale=None):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder
        self.multi_scale = multi_scale

    def forward(self, x, x1, targets=None):
        if self.multi_scale and self.training:
            sz = _pick_multi_scale(self.multi_scale, x.device)
            x = F.interpolate(x, size=[sz, sz])
            x1 = F.interpolate(x1, size=[sz, sz])

        # ---- 图像级合成偏移（偏移裁剪窗口）；监督目标 = 带符号 (dx,dy) 像素位移 ----
        _B = x1.shape[0]
        self.encoder._ctm_shift = torch.zeros(_B, 2, device=x1.device)
        self.encoder._ctm_shift_gt_cells = torch.zeros(_B, 2, device=x1.device)
        # ★ 合成错位由 encoder.ctm_synth_shift_on 统一决定（auto = 跟随 use_ctm）。
        #   use_ctm=False 时默认不合成：否则模型被喂进它没有能力补偿的随机错位，
        #   "不对齐"基线就不干净（数据分布与标签都被人为改动过）。
        if (self.training and getattr(self.encoder, 'ctm_synth_shift_on', False)
                and getattr(self.encoder, 'ctm_shift_prob', 0.0) > 0):
            _H, _W = x1.shape[2], x1.shape[3]
            _p = float(self.encoder.ctm_shift_prob)                     # 每轴"有位移"的概率（2/3 → 每轴 3 类平衡）
            # 幅度以"CTM 输入层的格"为单位（格 = feat_strides[ctm_level] 像素）
            _c0, _c1 = getattr(self.encoder, 'ctm_shift_cells', (1, 3))
            _stride = int(self.encoder.feat_strides[self.encoder.ctm_level])
            # ★ 按【像素】四舍五入，而不是 int(格)×stride：
            #   后者让 0.5 格 → 0，亚格幅度直接消失；整数格时两者结果相同。
            _dmin = int(round(float(_c0) * _stride))
            _dmax = int(round(float(_c1) * _stride))
            if _dmax < _dmin:
                _dmax = _dmin                                          # 防御：区间写反/衰减越界
            _mag = torch.randint(_dmin, _dmax + 1, (_B, 2), device=x1.device)   # 每轴独立幅度
            # 每轴独立：P(0)=1-p, P(±)=p/2
            _sh = torch.rand(_B, 2, device=x1.device) < _p              # [B,2] 每轴是否位移
            _sign = torch.randint(0, 2, (_B, 2), device=x1.device).float() * 2 - 1   # {-1,+1}
            _sgn = torch.where(_sh, _sign, torch.zeros_like(_sign))     # [B,2] ∈ {-1,0,+1}
            _dp = _sgn * _mag                                          # [B,2] (dx,dy) 像素，可同时非零（对角）
            self.encoder._ctm_shift = torch.stack([_dp[:, 0] * 2.0 / max(_W - 1, 1),
                                                   _dp[:, 1] * 2.0 / max(_H - 1, 1)], dim=1)
            self.encoder._ctm_shift_px = _dp.abs()                      # 真实位移（像素）
            # 带符号位移（单位 = CTM 输入层的格）：新模块的位移回归目标
            # ---- 用【偏移裁剪窗口】制造错位（取代 grid_sample 平移）----
            # IR 用基准窗口；RGB 用起点偏移 (dx,dy) 的【同尺寸】窗口；之后两者一起 resize：
            # 两者走【完全相同】的重采样路径（一次整数裁剪 + 一次 bilinear resize）
            # → 无插值/模糊不对称；也无填充/复制/接缝（窗口都在图像内部，是自然裁剪）
            _M = _dmax + 1                                             # 边距：保证偏移窗口仍落在图像内
            _Hc, _Wc = _H - 2 * _M, _W - 2 * _M                        # 裁剪窗口尺寸

            # ★ 可选（ctm_crop_skip_unsafe）：若【固定窗】会丢掉或切开任何目标，
            #   本样本就【整个跳过合成】——不裁、不位移 ⇒ 图像与标签原封不动，位移标签=0。
            #   目的：取窗不再损伤目标；同时零位移样本变多（测试时真值本来就≈0，更利于校准）。
            #   注意：随机数已经抽完才做判定（被跳过的样本只是丢弃抽到的值）⇒ 随机流与基线一致。
            _safe = None
            if bool(getattr(self.encoder, 'ctm_crop_skip_unsafe', False)) and targets is not None:
                _safe = torch.ones(_B, dtype=torch.bool, device=x1.device)
                for _b, _t in enumerate(targets):
                    _bb = _t.get('boxes', None)
                    if _bb is None or _bb.numel() == 0:
                        continue
                    _ccx = _bb[:, 0] * _W; _ccy = _bb[:, 1] * _H
                    _xx1 = _ccx - _bb[:, 2] * _W / 2; _xx2 = _ccx + _bb[:, 2] * _W / 2
                    _yy1 = _ccy - _bb[:, 3] * _H / 2; _yy2 = _ccy + _bb[:, 3] * _H / 2
                    _lost = ~((_ccx > _M) & (_ccx < _M + _Wc) & (_ccy > _M) & (_ccy < _M + _Hc))
                    _cut = (_xx1 < _M) | (_xx2 > _M + _Wc) | (_yy1 < _M) | (_yy2 > _M + _Hc)
                    if bool(_lost.any()) or bool(_cut.any()):
                        _safe[_b] = False
                if bool(_safe.all()):
                    _safe = None                       # 整个 batch 都安全 ⇒ 走原路径，零额外开销
                else:
                    _dp = _dp * _safe[:, None].to(_dp.dtype)          # 会伤到目标的样本：位移清零
                    self.encoder._ctm_shift = torch.stack(
                        [_dp[:, 0] * 2.0 / max(_W - 1, 1),
                         _dp[:, 1] * 2.0 / max(_H - 1, 1)], dim=1)
                    self.encoder._ctm_shift_px = _dp.abs()
            # 带符号位移（单位 = CTM 输入层的格）：新模块的位移回归目标
            # ★ 标签必须按 resize 放大倍率换算：裁剪(Wc)→resize(W) ⇒ 位移 ×(W/Wc)、×(H/Hc)
            if getattr(self.encoder, 'ctm_gt_feature_scale', False):
                self.encoder._ctm_shift_gt_cells = torch.stack(
                    [_dp[:, 0] * (float(_W) / float(_Wc)),
                     _dp[:, 1] * (float(_H) / float(_Hc))], dim=1) / float(_stride)
            else:
                self.encoder._ctm_shift_gt_cells = _dp / float(_stride)
            _dpx = _dp[:, 0].long().clamp(-_M, _M)
            _dpy = _dp[:, 1].long().clamp(-_M, _M)
            if _safe is None:
                _ir = x[..., _M:_M + _Hc, _M:_M + _Wc]                 # IR：基准窗口
                _rgb = torch.empty(_B, x1.shape[1], _Hc, _Wc, device=x1.device, dtype=x1.dtype)
                for _b in range(_B):                                   # RGB：逐样本偏移窗口
                    _oy, _ox = _M + int(_dpy[_b]), _M + int(_dpx[_b])
                    _rgb[_b] = x1[_b, :, _oy:_oy + _Hc, _ox:_ox + _Wc]
                # 一起 resize 回原尺寸（同路径 → 各尺度严格 2x）
                x = F.interpolate(_ir, size=(_H, _W), mode='bilinear', align_corners=False).contiguous()
                x1 = F.interpolate(_rgb, size=(_H, _W), mode='bilinear', align_corners=False).contiguous()
            else:
                # ★ 逐样本：安全的照旧裁窗+resize；被判"会伤到目标"的保持全幅（不裁、不位移）
                _x_o = torch.empty_like(x); _x1_o = torch.empty_like(x1)
                for _b in range(_B):
                    if bool(_safe[_b]):
                        _x_o[_b] = F.interpolate(
                            x[_b:_b + 1, :, _M:_M + _Hc, _M:_M + _Wc],
                            size=(_H, _W), mode='bilinear', align_corners=False).contiguous()
                        _oy, _ox = _M + int(_dpy[_b]), _M + int(_dpx[_b])
                        _x1_o[_b] = F.interpolate(
                            x1[_b:_b + 1, :, _oy:_oy + _Hc, _ox:_ox + _Wc],
                            size=(_H, _W), mode='bilinear', align_corners=False).contiguous()
                    else:
                        _x_o[_b] = x[_b]
                        _x1_o[_b] = x1[_b]
                x, x1 = _x_o, _x1_o
            # 3) GT 框同步裁剪（原地修改 → engine 里 criterion/denoising 用的是裁剪后坐标）
            if targets is not None:
                for _bi, _tgt in enumerate(targets):
                    if _safe is not None and not bool(_safe[_bi]):
                        continue                                       # ★ 本样本没裁 ⇒ 标签原封不动
                    _bx = _tgt.get('boxes', None)
                    if _bx is None or _bx.numel() == 0:
                        continue
                    # 裁剪(原点 _M, 尺寸 _Hc/_Wc) 后缩放回 (_H,_W)：u_new=(u*W-M)/Wc，w_new=w*W/Wc
                    _cx = (_bx[:, 0] * _W - _M) / _Wc
                    _cy = (_bx[:, 1] * _H - _M) / _Hc
                    _bw = _bx[:, 2] * _W / _Wc
                    _bh = _bx[:, 3] * _H / _Hc
                    _keep = (_cx > 0) & (_cx < 1) & (_cy > 0) & (_cy < 1)
                    _cx, _cy, _bw, _bh = _cx[_keep], _cy[_keep], _bw[_keep], _bh[_keep]
                    _x1n = (_cx - _bw / 2).clamp(0, 1); _x2n = (_cx + _bw / 2).clamp(0, 1)
                    _y1n = (_cy - _bh / 2).clamp(0, 1); _y2n = (_cy + _bh / 2).clamp(0, 1)
                    _tgt['boxes'] = torch.stack([(_x1n + _x2n) / 2, (_y1n + _y2n) / 2,
                                                 (_x2n - _x1n), (_y2n - _y1n)], dim=1)
                    _tgt['labels'] = _tgt['labels'][_keep]
                # ★ 目标区域掩码（逐 cell，CTM 输入层分辨率）：
                #   逐区域位移损失只在这些区域上计算（避免无纹理区被迫"编造"位移）
                _st_m = int(self.encoder.feat_strides[self.encoder.ctm_level])
                _Sm = max(_H // _st_m, 1)
                _Wm = max(_W // _st_m, 1)
                _om = torch.zeros(_B, _Sm, _Wm, device=x.device)
                for _bi, _tgt in enumerate(targets):
                    _bb = _tgt.get('boxes', None)
                    if _bb is None or _bb.numel() == 0:
                        continue
                    _x1 = ((_bb[:, 0] - _bb[:, 2] / 2) * _Wm).floor().clamp(0, _Wm - 1)
                    _x2 = ((_bb[:, 0] + _bb[:, 2] / 2) * _Wm).ceil().clamp(0, _Wm - 1)
                    _y1 = ((_bb[:, 1] - _bb[:, 3] / 2) * _Sm).floor().clamp(0, _Sm - 1)
                    _y2 = ((_bb[:, 1] + _bb[:, 3] / 2) * _Sm).ceil().clamp(0, _Sm - 1)
                    for _j in range(_bb.shape[0]):
                        _om[_bi, int(_y1[_j]):int(_y2[_j]) + 1,
                            int(_x1[_j]):int(_x2[_j]) + 1] = 1.0
                self.encoder._ctm_obj_mask = _om

        x, x1 = self.backbone(x, x1)

        x = self.encoder(x, x1)

        _c3 = getattr(self.encoder, 'ctm_c3_pending', None)
        x = self.decoder(x, targets, c3=_c3)


        # ---- 收集 CTM 对齐监督损失（合成微不对齐）----
        if self.training and hasattr(self.encoder, 'get_ctm_losses'):
            _ctm = self.encoder.get_ctm_losses()
            if _ctm:
                x['ctm_losses'] = _ctm

        return x

    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self