# -*- coding: utf-8 -*-
"""CrossModalCropAlign -- cross-modal alignment by iterative cropping.

not used by the four released configs; ctm_type: cropalign selects it. every round takes an
offset window from the original feature map at the accumulated shift and resizes it back, the
same operation the image-level synthesis performs. that keeps the shape and the region grid
fixed instead of shrinking G from 5 to 4, and makes each round a pure function of (original map,
cum_k). the cost is an upscale by m = S/(S - |cum_k|), so that round's readout must be divided
by m to return to original cells.

the head outputs [B,2] normalised to [0,1] as n = 0.5 + d_cells/(2*Dmax), with the inverse
d_cells = (n - 0.5)*2*Dmax, so Dmax is the largest offset in cells. feedback re-crops an integer
window (IR from max(0,k), RGB from max(0,-k), both L = S - |k| wide) and resizes both back, so
the pair stays aligned and the shape is preserved; q/k are reprojected each round because the
crop acts on the original C3 features, the closest thing to cropping before feature extraction.
supervision needs no reset logic: round t reads a residual offset while emitting the cumulative
estimate out_t = cum_k_t + r_t, so the target is always gt itself (r_t is effectively supervised
against gt - cum_k_t). gt is never passed in; get_ctm_losses converts the normalised output.

the geometric readout matches v1: a full bidirectional cross-modal attention matrix, the shift as
the attention-weighted expectation of the centred cell coordinates (linear, O(rp) gradients),
per-query confidence from sharpness times cross-query agreement, lambda solved from the
position-term projection, and a two-level robust consensus across regions.
"""

# STATUS: OPTIONAL — alternative aligner, selected with ctm_type: 'cropalign'.
# Not used by the four released configs; kept for the ablation studies.
# ---------------------------------------------------------------------------
# Cross-modal iterative alignment implemented as integer-cell *cropping*: every round takes a
# shifted window from the original feature map and resizes it back, so the grid shape stays
# constant. The head outputs a normalised [B,2] displacement.
# ---------------------------------------------------------------------------
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import CustomRotationalEmbedding


class CrossModalCropAlign(nn.Module):
    def __init__(self,
                 in_channels,
                 d_input,
                 heads=8,
                 dropout=0.0,
                 rounds=4,                # iterative rounds: predict the residual, crop, repeat
                 region_px=128,           # region side in px; 128 at stride 8 = 16x16 cells
                 stride=8,                # feature stride, converting between cells and pixels
                 shift_dmax=3.0,          # largest allowed offset in cells, the scale of the [0,1] normalisation
                 d_k=64,                  # q/k projection width
                 q_stride=2,              # query sampling stride, must divide rp
                 use_xfer=False,          # also compute a@V cross-modal correspondence features, for fusion
                 partition2=False,        # second partitioning on a half-region offset grid:
                 # 8x8 at the top-left then rp steps, giving (G+1)^2 regions of 1/4 (corner),
                 # 1/2 (edge) and 1 (interior) size. their a@V is concatenated with the original
                 # on the channel axis by query position, so the xfer width goes dv -> 2*dv while
                 # the readout is untouched
                 d_v=64,                  # value width of a@V, per direction
                 logit_gain=2.0,          # attention temperature
                 filter_k=2.5,            # cross-region outlier filtering at k*MAD
                 v_reg_edge=1.0,          # V regulariser: weight of the edge-concentration penalty
                 v_reg_spread=0.5,        # V regulariser: weight of the spatial-concentration penalty
                 v_reg_tau=4.0,           # tolerated concentration (1 = fully uniform, 4 = four times that)
                 v_reg_border=0.0625,     # border band width as a fraction of the short side
                 lam_floor=0.5,           # lower clamp for the lambda contraction
                 soft_max=None,           # soft bound on the output in cells, default 10*Dmax
                 #   tanh limits the value before normalisation, because a plain clamp has zero
                 #   gradient exactly where it saturates, and full saturation would leave the
                 #   module with no gradient at all. the scale must not be small: tanh compresses
                 #   by about x^3/(3*s^2), so s = 3*Dmax loses 3.7% (a 0.7 px bias at |d| = 3)
                 #   while s = 10*Dmax loses only 0.33% (about 0.08 px)
                 crop_max=None,           # per-round crop bound in cells, default 2*Dmax
                 #   a crop is irreversible, so it must stay tighter than the output, or readout
                 pe='custom-rotational',
                 **kwargs):               # swallow leftover keys from older configs (cls_thr, n_classes, ...)
        super().__init__()
        self.in_channels = in_channels
        self.d_input = d_input
        self.heads = heads
        self.rounds = int(rounds)
        self.iterations = int(rounds)          # compatibility with the old attribute name
        self.region_px = int(region_px)
        self.stride = int(stride)
        self.shift_dmax = float(shift_dmax)
        self.d_k = int(d_k)
        # multi-head: d_k splits over the heads (heads=1 is bit-identical to the old single head)
        self.heads = max(1, int(heads))
        if self.d_k % self.heads != 0:
            raise ValueError('d_k=%d 不能被 heads=%d 整除' % (self.d_k, self.heads))
        self.d_head = self.d_k // self.heads
        self.q_stride = max(1, int(q_stride))
        self.use_xfer = bool(use_xfer)
        self.d_v = int(d_v)
        self.partition2 = bool(partition2)      # second-partition switch, off by default so it can be reverted
        self._xfer_r2i, self._xfer_i2r = None, None
        self._obj_mask = None              # [B,S,S] target mask, injected by the encoder every frame
        self._region_obj_mask_list = []    # per-round [B,G,G]
        self.filter_k = float(filter_k)
        self.v_reg_edge = float(v_reg_edge)
        self.v_reg_spread = float(v_reg_spread)
        self.v_reg_tau = float(v_reg_tau)
        self.v_reg_border = float(v_reg_border)
        self.lam_floor = float(lam_floor)
        self.soft_max = float(soft_max) if soft_max else 10.0 * self.shift_dmax
        self.crop_max = float(crop_max) if crop_max else 2.0 * self.shift_dmax
        self.positional_embedding_type = pe
        self.keep_attn_maps = False
        self._force_attn = None                # debug hook: inject a known attention map to verify the readout geometry

        # each modality gets its own q/k projection, recomputed on the cropped features every
        self.q_rgb_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.k_rgb_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.q_ir_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.k_ir_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        # V is built only with use_xfer, so old checkpoint keys are unchanged
        if self.use_xfer:
            # a plain linear projection with no LayerNorm: LN would normalise every token to a
            # constant norm, so the per-position energy map of V would become constant and any
            # regulariser based on that distribution (edge, concentration) would stop working
            self.v_rgb_proj = nn.Linear(d_input, self.d_v)
            if self.partition2:
                # the second partitioning gets its own v projection, while q/k stay shared because
                # where to look should not depend on the partitioning, only what to carry does.
                self.v_ir_proj2 = nn.Linear(d_input, self.d_v)
                self.v_rgb_proj2 = nn.Linear(d_input, self.d_v)
            self.v_ir_proj = nn.Linear(d_input, self.d_v)

        self.pe = CustomRotationalEmbedding(in_channels) if pe == 'custom-rotational' else None
        self.pe_scale = nn.Parameter(torch.tensor(1.0))
        # attention temperature: after LN, <q,k>/sqrt(d_k) has std about 1 and needs about 2 to
        self.attn_gain = nn.Parameter(torch.tensor(float(logit_gain)))

    # ============================ helpers ============================
    def _add_pe(self, f):
        """add the coordinate code to the feature map, with energy aligned to the content. after
        cropping the numbering starts at 0, so both modalities share one aligned frame and PE."""
        if self.pe is None:
            return f
        pe = self.pe(f)
        if pe.shape[-2:] != f.shape[-2:]:
            pe = F.interpolate(pe, size=f.shape[-2:], mode='bilinear', align_corners=False)
        pe = pe / (pe.pow(2).mean().sqrt() + 1e-6) * (f.pow(2).mean().sqrt() + 1e-6)
        return f + self.pe_scale * pe

    @staticmethod
    def _rms_norm_region(t):
        """[N, Q, dv] -> normalise every region on its own to unit RMS (N = B*R per region)."""
        rms = t.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
        return t / (rms + 1e-6)

    def _partition2_xfer(self, fr, fi, S, rp):
        """bidirectional a@V on the second partitioning, aligned to the original grid by query position.

        boundaries are 0, rp/2, rp/2 + rp, ..., S, so each axis has S//rp + 1 spans and the
        (G+1)^2 regions come in only three sizes: rp/2 x rp/2 (the 4 corners, a quarter of the
        area), rp/2 x rp and rp x rp/2 (edges, half), and rp x rp (interior, full).

        both partitionings put their query centres on the same positions (even cells at stride
        q_stride, centre +0.5) and each region covers one contiguous rectangle of the query grid,
        so the result can be written back per block, position-aligned with _tile_query, and
        concatenated on the channel axis.

        returns (r2i, i2r), each [B, d_v, QS, QS] with QS = S // q_stride.
        """
        B, C, Hs, Ws = fr.shape
        qs = max(1, int(self.q_stride))
        QS = S // qs
        half = rp // 2
        G = S // rp
        bd = [0] + [half + rp * k for k in range(G)] + [S]      # G+1 boundaries

        out = [fr.new_zeros(B, self.d_v, QS, QS), fr.new_zeros(B, self.d_v, QS, QS)]

            # sort into the three (h, w) classes and compute each once
        groups = {}
        for j in range(len(bd) - 1):
            for i in range(len(bd) - 1):
                h, w = bd[j + 1] - bd[j], bd[i + 1] - bd[i]
                groups.setdefault((h, w), []).append((bd[j], bd[i]))

        scale = self.d_head ** -0.5
        logit_scale = self.attn_gain.clamp(min=0.05)

        for (h, w), cells in groups.items():
            n = len(cells)
            cr = torch.stack([fr[:, :, y:y + h, x:x + w] for y, x in cells], 0)
            ci = torch.stack([fi[:, :, y:y + h, x:x + w] for y, x in cells], 0)
            cr = cr.reshape(n * B, -1, h * w).transpose(1, 2)     # [nB, hw, C]
            ci = ci.reshape(n * B, -1, h * w).transpose(1, 2)
            N = n * B

            qr = self.q_rgb_proj(cr)
            qi = self.q_ir_proj(ci)
            kr = self.k_rgb_proj(cr)
            ki = self.k_ir_proj(ci)
            ihh = list(range(0, h, qs))
            iww = list(range(0, w, qs))
            qh, qw = len(ihh), len(iww)
            idx = torch.as_tensor([y * w + x for y in ihh for x in iww], device=fr.device)
            q1s, q2s = qr[:, idx], qi[:, idx]                     # [nB, Q, d_k]

            q1 = q1s.reshape(N, qh * qw, self.heads, self.d_head).transpose(1, 2)
            q2 = q2s.reshape(N, qh * qw, self.heads, self.d_head).transpose(1, 2)
            k1 = ki.reshape(N, h * w, self.heads, self.d_head).transpose(1, 2)
            k2 = kr.reshape(N, h * w, self.heads, self.d_head).transpose(1, 2)
            a1 = torch.softmax(((q1 * logit_scale) @ k1.transpose(-1, -2)) * scale, dim=-1)
            a2 = torch.softmax(((q2 * logit_scale) @ k2.transpose(-1, -2)) * scale, dim=-1)

            # the second partitioning uses its own v projection, falling back to the shared one
            v_ir = getattr(self, 'v_ir_proj2', self.v_ir_proj)(ci)
            v_rgb = getattr(self, 'v_rgb_proj2', self.v_rgb_proj)(cr)
            o1 = self._rms_norm_region(self._mha(a1.detach(), v_ir))
            o2 = self._rms_norm_region(self._mha(a2.detach(), v_rgb))
            o1 = o1.reshape(n, B, qh, qw, self.d_v).permute(1, 4, 0, 2, 3)
            o2 = o2.reshape(n, B, qh, qw, self.d_v).permute(1, 4, 0, 2, 3)

            for k, (y, x) in enumerate(cells):
                r0, c0 = y // qs, x // qs
                out[0][:, :, r0:r0 + qh, c0:c0 + qw] = o1[:, :, k]
                out[1][:, :, r0:r0 + qh, c0:c0 + qw] = o2[:, :, k]
        return out[0], out[1]

    def _region_obj_mask(self, cum_k, S, G, rp):
        """shift and scale the per-cell target mask by this round's window, then pool to [B,G,G].

        the window rule matches _align_windows, with IR start = max(0, cum_k), because GT boxes are
        defined in the IR (label) frame to begin with.
        """
        m = getattr(self, '_obj_mask', None)
        if m is None:
            return None
        B = m.shape[0]
        kk = int(math.ceil(float(cum_k.abs().max().item())))
        L = int(min(S, max(S - kk, 2)))
        lim = S - L
        out = m.new_zeros(B, G, G)
        # the mask may sit on the _H//stride grid, so normalise to this round's S first
        if m.shape[-1] != S or m.shape[-2] != S:
            if not getattr(self, '_mask_size_warned', False):
                print('  ⚠ [obj_mask] 掩码 %s → 特征图 %d，按最近邻重采样'
                      % (tuple(m.shape[-2:]), S))
                self._mask_size_warned = True
            m = F.interpolate(m.unsqueeze(1), size=(S, S), mode='nearest')[:, 0]
        for b in range(B):
            ky = max(-lim, min(lim, int(round(float(cum_k[b, 1])))))
            kx = max(-lim, min(lim, int(round(float(cum_k[b, 0])))))
            iy0, ix0 = max(0, ky), max(0, kx)
            sub = m[b:b + 1, iy0:iy0 + L, ix0:ix0 + L].unsqueeze(1)   # [1,1,L,L]
            if sub.shape[-1] != S:
                sub = F.interpolate(sub, size=(S, S), mode='nearest')
            sub = F.adaptive_max_pool2d(sub, (G, G))                   # [1,1,G,G]
            out[b] = (sub[0, 0] > 0.5).to(m.dtype)
        return out

    def _v_reg_loss(self, *maps):
        """spatial regulariser on V: keep its energy off the border and out of a few spots.

        e = ||V(x)||_2 is the per-position energy. the edge term is
        relu(mean(e_border)/mean(e) - 1), penalising a border above average; the concentration
        term is relu(IPR - tau) with IPR = N*sum(p^2) and p = e/sum(e), where 1 means uniform.
        both only punish excess, so a structured response is never flattened.
        """
        total = None
        for m in maps:
            if m is None:
                continue
            e = m.pow(2).mean(1)                       # [B,H,W]
            H, W = e.shape[-2], e.shape[-1]
            b = max(1, int(round(min(H, W) * self.v_reg_border)))
            if H > 2 * b and W > 2 * b:
                mask = e.new_ones(e.shape)
                mask[..., b:H - b, b:W - b] = 0.0
                edge = (e * mask).sum() / (mask.sum() + 1e-6)
            else:
                edge = e.mean()
            l_edge = F.relu(edge / (e.mean() + 1e-6) - 1.0)
            p = e.flatten(1)
            p = p / (p.sum(1, keepdim=True) + 1e-6)
            ipr = (p * p).sum(1) * (H * W)             # 1 = fully uniform
            # log form: 0 while ipr <= tau, then slow growth (a linear relu reaches hundreds)
            l_spread = F.relu(torch.log(ipr / max(self.v_reg_tau, 1e-6)
                                        + 1e-6)).mean()
            term = self.v_reg_edge * l_edge + self.v_reg_spread * l_spread
            total = term if total is None else total + term
        if total is None:
            return None
        return total / max(len([m for m in maps if m is not None]), 1)

    def _mha(self, a, v):
        """a: [N,h,Q,ST] (or [N,Q,ST] single-head), v: [N,ST,dv] -> [N,Q,dv].

        multi-head splits v into h segments of dv/h, computes a_h@v_h per head and concatenates on
        the channel axis, as in standard MHA; single-head or non-divisible falls back to a@v.
        """
        dv = v.shape[-1]
        if a.dim() == 3 or self.heads == 1 or (dv % self.heads) != 0:
            return (a if a.dim() == 3 else a.mean(1)) @ v
        n, dh = v.shape[0], dv // self.heads
        vh = v.reshape(n, v.shape[1], self.heads, dh).transpose(1, 2)
        o = a @ vh
        return o.transpose(1, 2).reshape(n, o.shape[2], dv)

    @staticmethod
    def _tile_query(t, B, R, G, rq, dv):
        """[B*R, rq*rq, dv] -> [B, dv, G*rq, G*rq]: tile the regions back into space."""
        t = t.reshape(B, R, rq, rq, dv).permute(0, 4, 1, 2, 3)
        t = t.reshape(B, dv, G, G, rq, rq).permute(0, 1, 2, 4, 3, 5)
        return t.reshape(B, dv, G * rq, G * rq)

    @staticmethod
    def _to_tokens(x, G, rp):
        """[B,C,Hc,Wc] -> [B, G*G, rp*rp, C], region index = row*G + col, row-major inside."""
        B, C, Hc, Wc = x.shape
        t = x.reshape(B, C, G, rp, G, rp).permute(0, 2, 4, 3, 5, 1)
        return t.reshape(B, G * G, rp * rp, C)

    @staticmethod
    def _align_windows(base_rgb, base_ir, cum_k, S):
        """take an offset window from the original map at the accumulated shift, then resize back;
        the same operation the synthesis performs.

        IR window start = max(0, cum_k) and RGB start = max(0, -cum_k), because b = a - d means the
        RGB window moves back by d relative to the IR one, with a common length L = S -
        max_b|cum_k| over the batch; both are resized back to (S, S). so the two windows correspond
        element-wise (an integer crop and a common upscale both preserve correspondence), the shape
        and region grid stay fixed (no more 25 -> 16), and each round is a pure function of
        (original map, cum_k), so errors do not accumulate and runs are reproducible.

        returns (rgb_win, ir_win, L), both [B,C,S,S].
        """
        B = base_rgb.shape[0]
        kk = int(math.ceil(float(cum_k.abs().max().item())))     # cum_k = 0 gives kk = 0 and L = S, so no pointless upscale
        L = int(min(S, max(S - kk, 2)))
        lim = S - L
        rgbs, irs = [], []
        for b in range(B):
            ky = max(-lim, min(lim, int(round(float(cum_k[b, 1])))))
            kx = max(-lim, min(lim, int(round(float(cum_k[b, 0])))))
            iy0, ix0 = max(0, ky), max(0, kx)
            jy0, jx0 = max(0, -ky), max(0, -kx)
            irs.append(base_ir[b:b + 1, :, iy0:iy0 + L, ix0:ix0 + L])
            rgbs.append(base_rgb[b:b + 1, :, jy0:jy0 + L, jx0:jx0 + L])
        wr = F.interpolate(torch.cat(rgbs, 0), size=(S, S), mode='bilinear', align_corners=False)
        wi = F.interpolate(torch.cat(irs, 0), size=(S, S), mode='bilinear', align_corners=False)
        return wr, wi, L

    def _norm_from_cells(self, d_cells):
        """cells -> [0,1], tanh-limited first so the gradient never vanishes."""
        d = self.soft_max * torch.tanh(d_cells / self.soft_max)
        return (0.5 + d / (2.0 * self.shift_dmax)).clamp(0.0, 1.0)

    def _cells_from_norm(self, n):
        """[0,1] -> cells, the inverse of _norm_from_cells, for the loss and tools."""
        return (n - 0.5) * (2.0 * self.shift_dmax)

    # ============================ forward ============================
    # ---- interface used by pre-fusion alignment, called by hybrid_encoder after CTM ----
    def final_shift_cells(self, t=None):
        """continuous total estimate of round t (the last by default) in signed cells, for the
        pre-fusion warp.

        unlike final_crop_cells, a crop needs integers while a warp accepts fractional shifts, so
        the continuous value lets the residual come along (one cell is 8 px at C3, so rounding may
        leave up to 4 px behind). the bound is crop_max = 2*Dmax, so a broken prediction cannot
        push the whole image away.
        """
        if not hasattr(self, '_disp_norm_all'):
            return None
        _t = -1 if t is None else int(t)
        d = self.cells_from_norm(self._disp_norm_all[:, :, _t])
        return d.clamp(-self.crop_max, self.crop_max)

    def final_crop_cells(self, S=None, t=None):
        """total estimate of the last round -> integer cells, the crop actually applied.

        uses out_T = cum_T + r_T rather than cum_T: the module reports the total shift, which is
        closest to the truth, while cum_T is only the rounded previous readout and lags by a cell.
        a crop is integral, so round it, then bound by lim = S - 2*rp so the window stays >= 2*rp.
        """
        if not hasattr(self, '_disp_norm_all'):
            return None
        _t = -1 if t is None else int(t)
        k = self.cells_from_norm(self._disp_norm_all[:, :, _t]).round()      # [B,2]
        if S is not None:
            lim = float(max(int(S) - 2 * int(getattr(self, 'rp', 1)), 1))
            k = k.clamp(-lim, lim)
        return k

    def align_pair(self, f_rgb, f_ir, cum_k):
        """crop both feature maps by cum_k ([B,2] integer cells) and resize back, keeping the shape.

        the relationship matches the module internals: IR window start = max(0, cum_k), RGB start =
        max(0, -cum_k), length L = S - max_b|cum_k|, both resized to (S, S), so they correspond
        element-wise and the shape is preserved. returns (rgb_aligned, ir_aligned, L); with
        cum_k = 0 the inputs come back untouched, with no pointless resample.
        """
        assert f_rgb.shape == f_ir.shape, 'align_pair 需要两路特征形状一致'
        S = int(f_rgb.shape[-1])
        if cum_k is None or float(cum_k.abs().max()) < 0.5:
            return f_rgb, f_ir, S
        return self._align_windows(f_rgb, f_ir, cum_k.float(), S)

    def forward(self, f_rgb, f_ir):
        """return [B,2] = (dx, dy) normalised to [0,1], where 0.5 means no shift."""
        B, C = f_rgb.shape[0], f_rgb.shape[1]
        dev = f_rgb.device
        rp_cfg = max(1, int(round(float(self.region_px) / float(self.stride))))

        # original map truncated to G*rp, kept for the whole forward; rounds crop from it
        _Hb, _Wb = int(f_rgb.shape[2]), int(f_rgb.shape[3])
        rp = max(1, min(rp_cfg, _Hb, _Wb))
        G = max(1, min(_Hb // rp, _Wb // rp))
        self._grid_g = int(G)          # number of regions per side, for diagnostics and per-region statistics
        Hc = Wc = G * rp
        S = Hc
        self.rp, self.G, self.attn_grid, self.S = rp, G, S, rp * rp
        base_rgb = f_rgb[:, :, :S, :S]
        base_ir = f_ir[:, :, :S, :S]
        R, ST = G * G, rp * rp
        self._attn_maps_ir_all, self._attn_maps_rgb_all = [], []

        cum_k = torch.zeros(B, 2, device=dev)            # integer crop already applied, in original cells
        disp_norm, region_norm, crop_all, resid_all = [], [], [], []
        self._region_obj_mask_list = []
        mag_all, L_all = [], []
        _regions_all, _conf_all = [], []          # per-round region quantities are recorded, since injection may want round 1
        logit_scale = self.attn_gain.clamp(min=0.05)
        qs = list(range(0, rp, self.q_stride))
        rq = len(qs)
        Q = rq * rq
            # index of the same-position values: queries are a q_stride sample of the key grid,
        _qidx = torch.as_tensor([_y * rp + _x for _y in qs for _x in qs],
                                device=dev, dtype=torch.long)
        idx = torch.as_tensor(qs, device=dev, dtype=torch.long)
        hh = torch.arange(rp, device=dev, dtype=torch.float32) + 0.5
        gbar = hh.mean()
        gc = hh - gbar
        gcx, gcy = gc.repeat(rp), gc.repeat_interleave(rp)
        qsub = torch.as_tensor(qs, device=dev, dtype=torch.float32) + 0.5 - gbar
        pv = torch.stack([qsub.repeat(rq), qsub.repeat_interleave(rq)], -1)
        pv2 = (pv * pv).sum(-1)
        scale = self.d_head ** -0.5        # standard multi-head scaling (= d_k^-0.5 when heads=1)

        for t in range(self.rounds):
            # ---- (B) crop an offset window from the original map and resize it back ----
            wr, wi, L_win = self._align_windows(base_rgb, base_ir, cum_k, S)
            mag = float(S) / float(L_win)                # upscale factor: the readout must be divided by it to get original cells back
            mag_all.append(mag)
            L_all.append(L_win)

            fr = self._add_pe(wr)
            fi = self._add_pe(wi)
            q_rgb = self.q_rgb_proj(self._to_tokens(fr, G, rp).reshape(B * R, ST, -1))
            k_rgb = self.k_rgb_proj(self._to_tokens(fr, G, rp).reshape(B * R, ST, -1))
            q_ir = self.q_ir_proj(self._to_tokens(fi, G, rp).reshape(B * R, ST, -1))
            k_ir = self.k_ir_proj(self._to_tokens(fi, G, rp).reshape(B * R, ST, -1))
            qr_s = q_rgb.reshape(B * R, rp, rp, self.d_k)[:, idx][:, :, idx].reshape(B * R, Q, -1)
            qi_s = q_ir.reshape(B * R, rp, rp, self.d_k)[:, idx][:, :, idx].reshape(B * R, Q, -1)

            # full bidirectional attention matrix, multi-head, per region, softmax inside
            _N = B * R
            q1 = qr_s.reshape(_N, Q, self.heads, self.d_head).transpose(1, 2)
            q2 = qi_s.reshape(_N, Q, self.heads, self.d_head).transpose(1, 2)
            k1 = k_ir.reshape(_N, ST, self.heads, self.d_head).transpose(1, 2)
            k2 = k_rgb.reshape(_N, ST, self.heads, self.d_head).transpose(1, 2)
            l1 = ((q1 * logit_scale) @ k1.transpose(-1, -2)) * scale   # [N,h,Q,ST]
            l2 = ((q2 * logit_scale) @ k2.transpose(-1, -2)) * scale
            a1 = torch.softmax(l1, dim=-1)
            a2 = torch.softmax(l2, dim=-1)
            if self._force_attn is not None:
                _fa = self._force_attn
                if isinstance(_fa[0], torch.Tensor):
                    a1, a2 = _fa
                elif _fa[t] is not None:
                    a1, a2 = _fa[t]
            # average the per-head distributions; linearity makes this the same as averaging
            a1m = a1.mean(1) if a1.dim() == 4 else a1
            a2m = a2.mean(1) if a2.dim() == 4 else a2

            # ---- a@V: carry the other modality's matching content over, last round only since that
            #   a is used detached here, so the geometric readout is not polluted by the fusion
            #   loss, while the v projection does see it because it carries content, not geometry
            if self.use_xfer and t == self.rounds - 1:
                with torch.no_grad():
                    _a1d, _a2d = a1, a2
                _v_ir = self.v_ir_proj(self._to_tokens(fi, G, rp).reshape(B * R, ST, -1))
                _v_rgb = self.v_rgb_proj(self._to_tokens(fr, G, rp).reshape(B * R, ST, -1))
                _vq1, _vq2 = _v_ir[:, _qidx], _v_rgb[:, _qidx]   # diagnostics and the regulariser only
                _at1, _at2 = self._mha(_a1d, _v_ir), self._mha(_a2d, _v_rgb)
                # what fusion gets is a@V itself, with no extra value residual. normalise per region
                # before concatenating: every region (one row of N) is scaled to unit RMS, which
                # removes the scale difference between regions (the checkerboard) at the cost of
                _o1 = self._rms_norm_region(_at1)
                _o2 = self._rms_norm_region(_at2)
                self._xfer_r2i = self._tile_query(_o1, B, R, G, rq, self.d_v)
                self._xfer_i2r = self._tile_query(_o2, B, R, G, rq, self.d_v)
                if self.partition2:
                    # a@V of the second partitioning, position-aligned per query point and
                    # concatenated on the channel axis, giving [B, 2*d_v, QS, QS]; the readout
                    _p2r, _p2i = self._partition2_xfer(fr, fi, S, rp)
                    self._xfer_r2i = torch.cat([self._xfer_r2i, _p2r], dim=1)
                    self._xfer_i2r = torch.cat([self._xfer_i2r, _p2i], dim=1)
                # the V tile is always kept, because the V regulariser needs its gradient
                self._xferv_r2i = self._tile_query(_vq1, B, R, G, rq, self.d_v)
                self._xferv_i2r = self._tile_query(_vq2, B, R, G, rq, self.d_v)
                if self.keep_attn_maps:      # diagnostics: also split out a@V
                    self._xfera_r2i = self._tile_query(_at1, B, R, G, rq, self.d_v)
                    self._xfera_i2r = self._tile_query(_at2, B, R, G, rq, self.d_v)

            # pure geometry: attention-weighted expectation of the centred cells
            d1 = torch.stack([a1m @ gcx, a1m @ gcy], -1)
            d2 = torch.stack([a2m @ gcx, a2m @ gcy], -1)
            Dp = 0.5 * (d1 - d2)

            # ---- per-query confidence (detached) ----
            with torch.no_grad():
                a1d, a2d = a1m.detach(), a2m.detach()
                if self.keep_attn_maps:
                    # keep the raw attention a of the last round, [B, R, Q, ST], i.e. Q = 64 queries
                    # per region over ST = rp*rp keys, for diagnostics only
                    self._attn_cur1 = a1d.reshape(B, R, Q, ST)
                    self._attn_cur2 = a2d.reshape(B, R, Q, ST)
                sh1 = ((ST * a1d.pow(2).sum(-1)) - 1.0) / (ST - 1.0)
                sh2 = ((ST * a2d.pow(2).sum(-1)) - 1.0) / (ST - 1.0)
                sh1, sh2 = sh1.clamp(0.0, 1.0), sh2.clamp(0.0, 1.0)
                Dd = Dp.detach()
                medx = Dd[..., 0].median(dim=-1, keepdim=True).values
                medy = Dd[..., 1].median(dim=-1, keepdim=True).values
                dev_ = (Dd[..., 0] - medx).abs() + (Dd[..., 1] - medy).abs()
                mad = dev_.median(dim=-1, keepdim=True).values
                inl = 1.0 / (1.0 + (dev_ / (mad + 1e-3)).pow(2))
                wt = sh1 * sh2 * inl
                den = wt.sum(-1, keepdim=True)
                wb = wt / (den + 1e-6)
                conf = wt.mean(-1)
                ok = (den[:, 0] > 1e-6).float().unsqueeze(-1)
                lam1 = (wb * sh1).sum(-1)
                lam2 = (wb * sh2).sum(-1)
                num = (wt * ((d1.detach() + d2.detach()) * pv).sum(-1)).sum(-1)
                dlam = 2.0 * (wt * pv2).sum(-1)
                lam = torch.where(dlam > 1e-6, num / dlam.clamp(min=1e-6),
                                  torch.ones_like(num)).clamp(self.lam_floor, 1.0)
            # divide by the upscale factor: the readout lives in the upscaled frame
            r_j = (0.5 * ((wb.unsqueeze(-1) * d1).sum(1) - (wb.unsqueeze(-1) * d2).sum(1))
                   / lam.unsqueeze(-1) * ok).reshape(B, R, 2) / mag

            # ---- two-level robust consensus across regions (unweighted median and MAD) ----
            med = r_j.median(dim=1).values
            devr = (r_j - med.unsqueeze(1)).abs().sum(-1)
            madr = devr.median(dim=1).values
            keep = (devr <= madr.unsqueeze(1) * self.filter_k + 1e-3).float()
            wr_ = conf.reshape(B, R) * keep
            sw = wr_.sum(1, keepdim=True)
            r_t = (r_j * wr_.unsqueeze(-1)).sum(1) / sw.clamp_min(1e-6)
            r_t = torch.where(sw > 1e-6, r_t, med)

            # output = cumulative best estimate in original cells, reset built in
            out_cells = cum_k + r_t
            disp_norm.append(self._norm_from_cells(out_cells))
            region_norm.append(self._norm_from_cells(cum_k.unsqueeze(1) + r_j))
            _om = self._region_obj_mask(cum_k, S, G, rp)
            if _om is not None:
                self._region_obj_mask_list.append(_om)

            # ---- per-round bookkeeping ----
            self._shift_keep = keep
            self._shift_conf = conf.reshape(B, R)
            self._region_agree = (wb * inl).sum(-1).reshape(B, R)
            self._region_lam = lam.reshape(B, R)
            self._sharp_lam1 = lam1.reshape(B, R)
            self._sharp_lam2 = lam2.reshape(B, R)
            self._shift_regions = out_cells.unsqueeze(1) + (r_j - r_t.unsqueeze(1))
            _regions_all.append(self._shift_regions.clone())     # every round is kept, so injection can pick one
            _conf_all.append(self._shift_conf.clone())
            self._disp_cells = out_cells
            self._resid_cells = r_t
            crop_all.append(cum_k.clone())
            resid_all.append(r_t.clone())          # residual readout of this round, in original cells, upscale factor removed

            # ---- per-token diagnostic maps (column mass) ----
            col1 = (wb.unsqueeze(-1) * a1d).sum(1)
            col2 = (wb.unsqueeze(-1) * a2d).sum(1)

            def _asm(col):
                return col.reshape(B, G, G, rp, rp).permute(0, 1, 3, 2, 4).reshape(B, 1, S, S)

            self._attn_map_ir = _asm(col1)
            self._attn_map_rgb = _asm(col2)
            if t == 0:
                self._attn_rgb_all = col1.reshape(B, S * S, 1)
                self._attn_ir_all = col2.reshape(B, S * S, 1)
            if self.keep_attn_maps:
                self._attn_maps_ir_all.append(self._attn_map_ir)
                self._attn_maps_rgb_all.append(self._attn_map_rgb)

            # ---- accumulate the crop for the next round (integer cells, bounded so L >= 2*rp) ----
            if t < self.rounds - 1:
                k_int = (self.crop_max * torch.tanh(r_t / self.crop_max)).detach().round()
                lim = float(max(S - 2 * rp, 1))
                k_int = torch.stack([(cum_k[:, 0] + k_int[:, 0]).clamp(-lim, lim) - cum_k[:, 0],
                                     (cum_k[:, 1] + k_int[:, 1]).clamp(-lim, lim) - cum_k[:, 1]], -1)
                cum_k = cum_k + k_int

        # ---- summary, keeping the old interface shape for tools and logs ----
        self._disp_norm_all = torch.stack(disp_norm, -1)               # normalised, [B,2,T]
        self._shift_regions_all, self._shift_conf_all = _regions_all, _conf_all   # per-round region quantities
        self._region_norm_list = region_norm                           # list[[B,R_t,2]]
        self._crop_acc_all = torch.stack(crop_all, -1)                 # [B,2,T], crop already applied before each round
        self._resid_all = torch.stack(resid_all, -1)                   # [B,2,T], per-round residual in original cells
        self._win_L_all = torch.tensor(L_all, device=dev)              # [T], window length per round
        self._mag_all = torch.tensor(mag_all, device=dev)              # [T], upscale factor S/L per round
        self._disp_cells_all = torch.stack(
            [self._cells_from_norm(n) for n in disp_norm], -1)         # [B,2,T], converted back to cells
        # old name, kept for compatibility
        self._shift_disp_all = self._disp_cells_all
        self._shift_disp_cells = self._disp_cells_all[..., -1]
        self._shift_disp_px = self._shift_disp_cells * self.stride
        self._misalign_out = disp_norm[-1]
        return disp_norm[-1]                                           # [B,2] ∈ [0,1]

    # ============================ public interface ============================
    @property
    def logit_gain(self):
        """compatibility alias (read only): the temperature applied to q, where the old
        modules used exp(logit_gain)."""
        return self.attn_gain

    @property
    def align_info(self):
        return {'disp_norm': self._misalign_out,          # normalised output, [B,2] in [0,1]
                'disp_cells': self._shift_disp_cells, 'disp_px': self._shift_disp_px,
                'disp_cells_all': self._disp_cells_all, 'disp_norm_all': self._disp_norm_all,
                'crop_acc': self._crop_acc_all,           # cumulative crop applied before each round
                'resid_cells_all': self._resid_all,       # [B,2,T] per-round residual readout in original cells
                'win_L': self._win_L_all, 'mag': self._mag_all,
                'disp_regions': self._shift_regions, 'conf': self._shift_conf,
                'disp_regions_all': getattr(self, '_shift_regions_all', None),
                'conf_all': getattr(self, '_shift_conf_all', None),
                'keep': self._shift_keep, 'lam': self._region_lam,
                'region_agree': self._region_agree,
                'sharp1': self._sharp_lam1, 'sharp2': self._sharp_lam2,
                'resid_cells': self._resid_cells,
                'attn_r2i': getattr(self, '_attn_cur1', None),
                'attn_i2r': getattr(self, '_attn_cur2', None),
                'xfer_r2i': getattr(self, '_xfer_r2i', None),
                'xfer_i2r': getattr(self, '_xfer_i2r', None),
                'xfer_v_r2i': getattr(self, '_xferv_r2i', None),
                'xfer_v_i2r': getattr(self, '_xferv_i2r', None),
                'xfer_a_r2i': getattr(self, '_xfera_r2i', None),
                'xfer_a_i2r': getattr(self, '_xfera_i2r', None)}

    def cells_from_norm(self, n):
        """for external conversion: [0,1] -> cells."""
        return self._cells_from_norm(n)
