"""by lyuwenyu

model assembly for the single-image and paired (IR+RGB) detectors.

RTDETR is the upstream single-image path. RTDETRX is the one CGF uses: it takes (ir, rgb),
synthesises a training-time misalignment by shifting the RGB crop window and passes the
signed displacement target to the encoder, where get_ctm_losses consumes it. switches that
select the behaviour: ctm_synth_shift (on for CGF), ctm_shift_prob (0.7), ctm_shift_cells
((1, 3)), ctm_gt_feature_scale (true), ctm_crop_skip_unsafe (false).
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
    """multi-scale training: every rank must use the same input size for this iteration.

    SyncBN and any collective op require matching spatial sizes across ranks. that used to
    hold implicitly (same seed, same number of draws), and one extra or missing RNG draw
    would hang the collectives without raising. broadcasting rank0's size makes the
    assumption explicit; when the ranks were already in sync the value is identical, and
    without an initialised process group it falls back to local sampling.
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

        # ---- image-level synthetic offset, built by shifting the crop window; the target
        # is the signed (dx, dy) pixel displacement ----
        _B = x1.shape[0]
        self.encoder._ctm_shift = torch.zeros(_B, 2, device=x1.device)
        self.encoder._ctm_shift_gt_cells = torch.zeros(_B, 2, device=x1.device)
        # ctm_synth_shift_on decides this (auto = follow use_ctm). with use_ctm=False nothing
        # is synthesised by default, else the model is fed random misalignment it cannot
        # compensate and the no-alignment baseline is no longer clean
        if (self.training and getattr(self.encoder, 'ctm_synth_shift_on', False)
                and getattr(self.encoder, 'ctm_shift_prob', 0.0) > 0):
            _H, _W = x1.shape[2], x1.shape[3]
            _p = float(self.encoder.ctm_shift_prob)                     # per-axis shift probability (2/3 balances 3 classes/axis)
            # magnitude is in CTM-input-layer cells (1 cell = feat_strides[ctm_level] px)
            _c0, _c1 = getattr(self.encoder, 'ctm_shift_cells', (1, 3))
            _stride = int(self.encoder.feat_strides[self.encoder.ctm_level])
            # round in pixels rather than int(cells) * stride: the latter maps 0.5 cells to 0
            # and silently drops sub-cell magnitudes; identical for integer cell counts
            _dmin = int(round(float(_c0) * _stride))
            _dmax = int(round(float(_c1) * _stride))
            if _dmax < _dmin:
                _dmax = _dmin                                          # guard: reversed interval or decay overshoot
            _mag = torch.randint(_dmin, _dmax + 1, (_B, 2), device=x1.device)   # per-axis magnitude
            # independent per axis: P(0) = 1-p, P(+/-) = p/2
            _sh = torch.rand(_B, 2, device=x1.device) < _p              # [B,2], does each axis shift
            _sign = torch.randint(0, 2, (_B, 2), device=x1.device).float() * 2 - 1   # {-1,+1}
            _sgn = torch.where(_sh, _sign, torch.zeros_like(_sign))     # [B,2] in {-1,0,+1}
            _dp = _sgn * _mag                                          # [B,2] (dx,dy) px, both axes may be non-zero
            self.encoder._ctm_shift = torch.stack([_dp[:, 0] * 2.0 / max(_W - 1, 1),
                                                   _dp[:, 1] * 2.0 / max(_H - 1, 1)], dim=1)
            self.encoder._ctm_shift_px = _dp.abs()                      # actual displacement in px
            # signed displacement in CTM-input-layer cells: the regression target of the new modules
            # ---- build the misalignment by shifting the crop window, not by translating with
            # grid_sample: IR takes the reference window, RGB takes a same-sized window offset by
            # (dx, dy), and both are resized together, so the two modalities follow exactly the
            # same resampling path (one integer crop plus one bilinear resize) -- no interpolation
            # asymmetry, no padding, no seams, because both windows stay inside the image ----
            _M = _dmax + 1                                             # margin keeping the offset window inside the image
            _Hc, _Wc = _H - 2 * _M, _W - 2 * _M                        # crop window size

            # optional (ctm_crop_skip_unsafe): if the fixed window would drop or cut a target,
            # skip synthesis for that sample entirely -- no crop, no shift, so image and labels
            # are untouched and the displacement label is 0. this stops windowing from harming
            # targets and adds zero-displacement samples, which helps calibration because the
            # test-time truth is itself near 0. note the RNG draws already happened, so the
            # random stream matches the baseline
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
                    _safe = None                       # whole batch is safe, so the original path runs with no overhead
                else:
                    _dp = _dp * _safe[:, None].to(_dp.dtype)          # zero the shift for samples that would lose a target
                    self.encoder._ctm_shift = torch.stack(
                        [_dp[:, 0] * 2.0 / max(_W - 1, 1),
                         _dp[:, 1] * 2.0 / max(_H - 1, 1)], dim=1)
                    self.encoder._ctm_shift_px = _dp.abs()
            # signed displacement in CTM-input-layer cells: the regression target of the new modules
            # the label must be rescaled by the resize factor: crop(Wc) -> resize(W) multiplies
            # the displacement by W/Wc and H/Hc
            if getattr(self.encoder, 'ctm_gt_feature_scale', False):
                self.encoder._ctm_shift_gt_cells = torch.stack(
                    [_dp[:, 0] * (float(_W) / float(_Wc)),
                     _dp[:, 1] * (float(_H) / float(_Hc))], dim=1) / float(_stride)
            else:
                self.encoder._ctm_shift_gt_cells = _dp / float(_stride)
            _dpx = _dp[:, 0].long().clamp(-_M, _M)
            _dpy = _dp[:, 1].long().clamp(-_M, _M)
            if _safe is None:
                _ir = x[..., _M:_M + _Hc, _M:_M + _Wc]                 # IR: reference window
                _rgb = torch.empty(_B, x1.shape[1], _Hc, _Wc, device=x1.device, dtype=x1.dtype)
                for _b in range(_B):                                   # RGB: per-sample offset window
                    _oy, _ox = _M + int(_dpy[_b]), _M + int(_dpx[_b])
                    _rgb[_b] = x1[_b, :, _oy:_oy + _Hc, _ox:_ox + _Wc]
                # resize both back along the same path, so every level scales by exactly 2x
                x = F.interpolate(_ir, size=(_H, _W), mode='bilinear', align_corners=False).contiguous()
                x1 = F.interpolate(_rgb, size=(_H, _W), mode='bilinear', align_corners=False).contiguous()
            else:
                # per sample: safe ones get crop + resize, unsafe ones keep the full frame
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
            # 3) crop the GT boxes the same way, in place, so criterion/denoising see cropped coords
            if targets is not None:
                for _bi, _tgt in enumerate(targets):
                    if _safe is not None and not bool(_safe[_bi]):
                        continue                                       # sample was not cropped, labels untouched
                    _bx = _tgt.get('boxes', None)
                    if _bx is None or _bx.numel() == 0:
                        continue
                    # crop (origin _M, size _Hc/_Wc) then rescale to (_H,_W): u_new = (u*W - M)/Wc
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
                # target-region mask at CTM-input-layer resolution: the per-region displacement
                # loss is computed only there, so textureless regions are not forced to invent one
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


        # ---- collect the CTM alignment losses (synthetic mild misalignment) from the encoder ----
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