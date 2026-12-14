# -*- coding: utf-8 -*-
"""CrossModalGeomAttn -- purely geometric attention-based displacement estimation.

not used by the four released configs; ctm_type: geomattn selects it. unlike ctm_aligner and
ctm_shiftnet there is no single query and no response peak: every region builds the full
bidirectional cross-modal attention matrix, each modality attending to the other, and the shift is
the attention-weighted expectation of the centred grid coordinates of the other modality's tokens,
so uniform attention gives exactly 0 instead of a jumpy prediction.

because the readout is linear in the attention weights (gradient magnitude O(rp), not squeezed
through a softmax over thousands of tokens) it actually trains. after warping d1 ~ d - s and
d2 ~ s - d, so r = (d1 - d2)/2 = d - s is a residual fixed-point iteration whose sign flips for
free between the two directions.

two degeneracies are handled explicitly: attention contraction (A = (1-lambda)U + lambda*P scales
the readout by lambda, corrected by a purely geometric sharpness normalisation) and background
tokens diluting the mean (weighted by sharpness times cross-query agreement rather than uniformly).
the grid is 25 regions of 16x16 cells at region_px 128 and stride 8, each predicting its own shift
every round.

the aggregate is a two-level robust consensus: centre and scale from unweighted median and MAD,
because a weighted median would be dominated by the most confident region and collapse the MAD,
with confidence used only in the final average. there is no prediction head and no V: the 6
direction logits are a thresholding of the final shift, so cross entropy is just a well-conditioned
reparameterisation of the regression objective, and the existing engine/criterion interfaces work
unchanged. the public attributes match ctm_shiftnet, so hybrid_encoder, rtdetr, criterion,
det_engine and the tools need no changes.
"""

# STATUS: OPTIONAL — alternative aligner, selected with ctm_type: 'geomattn'.
# Not used by the four released configs; kept for the ablation studies.
# ---------------------------------------------------------------------------
# Pure geometric attention estimator. For every region it builds the full bi-directional
# cross-modal attention matrix and reads the displacement as the expectation of the centred
# cell coordinates; the residual is iterated as s <- s + (d1 - d2) / 2.
# ---------------------------------------------------------------------------
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import CustomRotationalEmbedding


class CrossModalGeomAttn(nn.Module):
    def __init__(self,
                 in_channels,
                 d_input,
                 heads=8,                 # kept for interface compatibility; the geometric readout is single-head
                 dropout=0.0,
                 rounds=4,                # iterative rounds: predict a shift, warp, repeat
                 region_px=128,           # region side in px; 128 at stride 8 = 16x16 cells
                 stride=8,                # feature stride, cells to pixels
                 pe='custom-rotational',
                 d_k=64,                  # q/k projection width (low rank; there is no V)
                 q_stride=2,              # query sampling stride, must divide rp to keep the query grid symmetric
                 logit_gain=2.0,          # attention temperature, multiplied onto the normalised q
                 filter_k=2.5,            # cross-region outlier filter: drop regions beyond k*MAD
                 max_step=20.0,           # soft per-round cap on the residual in cells, a guard not a prior
                                         # at training shifts of 3 cells or less tanh attenuates at most
                                         # 1.5% (about 0.36 px), so it stays transparent. it must
                                         # be a tanh not a clamp: a hard clamp has zero gradient
                                         # where it saturates, and the module would lock up
                 lam_floor=0.5,           # lower bound on the lambda un-contraction, so unreliable lambda cannot amplify noise
                 dense_sigma=1.0,         # gaussian width of the dense-correspondence target, in cells
                 **kwargs):               # swallow leftover q_scope/q_win/conf_temp keys from old yml files
        super().__init__()
        self.in_channels = in_channels
        self.d_input = d_input
        self.heads = heads
        self.rounds = int(rounds)
        self.iterations = int(rounds)          # compatibility with the old interface (tools print iterations)
        self.region_px = int(region_px)
        self.stride = int(stride)
        self.d_k = int(d_k)
        self.q_stride = max(1, int(q_stride))
        self.filter_k = float(filter_k)
        self.max_step = float(max_step)
        self.lam_floor = float(lam_floor)
        self.dense_sigma = float(dense_sigma)
        self._dense_loss = None
        self.positional_embedding_type = pe
        self.keep_attn_maps = False
        # debug hook: inject a known attention map (a1,a2)[M,Q,S] to verify the readout geometry
        # separately from how well attention was learned, i.e. check the algebra and signs alone
        self._force_attn = None

        # ---- per-modality q/k projections, not shared; there is no V ----
        # explicit nn.Linear(d_input, d_k) rather than nn.LazyLinear: before the first forward a
        # LazyLinear is an UninitializedParameter with numel 0, while the optimizer is already built
        # from model.parameters(), so AdamW would create its state at size 0 and break once the
        # parameter materialises, and state_dict would be misaligned too. d_input is known anyway
        self.q_rgb_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.k_rgb_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.q_ir_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.k_ir_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))

        # ---- positional encoding: without a coordinate code, tokens with identical content are
        #      indistinguishable and the aperture problem leaves the correspondence ambiguous ----
        self.pe = CustomRotationalEmbedding(in_channels) if pe == 'custom-rotational' else None
        self.pe_scale = nn.Parameter(torch.tensor(1.0))

        # ---- attention temperature ----
        # after LayerNorm <q,k>/sqrt(d_k) has std about 1, so over S = 256 keys the softmax is
        # nearly uniform (sharpness about 0.007) and the readout is squashed to 0.007*delta,
        # barely moving between rounds. std about 2 gives sharpness about 0.3, sharp enough
        # without saturating, hence the 2.0 init. the parameter is deliberately named attn_gain,
        # not logit_gain: the old modules also carry a scalar logit_gain meaning exp(logit_gain),
        # and the same name and shape would silently overwrite it (an old ckpt had exp(.)=144.5)
        self.attn_gain = nn.Parameter(torch.tensor(float(logit_gain)))

    # ============================ helpers ============================
    def _add_pe(self, f):
        """add the coordinate code to the feature map, energy-aligned to the content."""
        if self.pe is None:
            return f
        pe = self.pe(f)
        if pe.shape[-2:] != f.shape[-2:]:
            pe = F.interpolate(pe, size=f.shape[-2:], mode='bilinear', align_corners=False)
        pe = pe / (pe.pow(2).mean().sqrt() + 1e-6) * (f.pow(2).mean().sqrt() + 1e-6)
        return f + self.pe_scale * pe

    @staticmethod
    def _to_tokens(x, G, rp):
        """[B,C,Hc,Wc] -> [B, G*G, rp*rp, C], region index = row*G + col, row-major inside."""
        B, C, Hc, Wc = x.shape
        t = x.reshape(B, C, G, rp, G, rp).permute(0, 2, 4, 3, 5, 1)     # [B,G,G,rp,rp,C]
        return t.reshape(B, G * G, rp * rp, C)

    @staticmethod
    def _warp(kv, shift, rp):
        """translate token content: output[u] = input[u - shift], per region, border fill.
        coordinates use cell centres, cell i centring at i + 0.5 and normalised to [-1,1].
        kv: [M, rp*rp, d], shift: [M,2] in cells -> [M, rp*rp, d]."""
        M, S, d = kv.shape
        x = kv.reshape(M, rp, rp, d).permute(0, 3, 1, 2)                # [M,d,rp,rp]
        lin = torch.linspace(-1.0 + 1.0 / rp, 1.0 - 1.0 / rp, rp,
                             device=kv.device, dtype=torch.float32)
        base = torch.stack(torch.meshgrid(lin, lin, indexing='ij')[::-1], dim=-1)   # (x,y)
        s = shift.reshape(M, 1, 1, 2).to(torch.float32) * (2.0 / rp)
        grid = (base.unsqueeze(0) - s).expand(M, rp, rp, 2).to(x.dtype)
        out = F.grid_sample(x, grid, mode='bilinear', padding_mode='border',
                            align_corners=False)
        return out.permute(0, 2, 3, 1).reshape(M, S, d)

    # ============================ forward ============================
    def forward(self, f_rgb, f_ir, gt_shift=None):
        """gt_shift: [B,2] signed ground-truth shift in cells, from the synthetic misalignment in
        rtdetr at training time. when given, an extra dense-correspondence CE is computed."""
        B, C, H, W = f_rgb.shape
        dev = f_rgb.device
        # region grid: region_px / stride gives rp cells, G rounded, pixels cropped
        rp = max(1, int(round(float(self.region_px) / float(self.stride))))
        rp = min(rp, int(H), int(W))
        G = max(1, min(int(H) // rp, int(W) // rp))
        Hc = Wc = G * rp
        S = rp * rp
        R = G * G
        self.rp, self.G, self.attn_grid, self.S = rp, G, Hc, S

        qs = list(range(0, rp, self.q_stride))
        rq = len(qs)
        Q = rq * rq
        idx = torch.as_tensor(qs, device=dev, dtype=torch.long)

        # ---- tokens and projection; warping in projection space commutes and saves 4x compute ----
        tk_r = self._to_tokens(self._add_pe(f_rgb[:, :, :Hc, :Wc]), G, rp).reshape(B * R, S, -1)
        tk_i = self._to_tokens(self._add_pe(f_ir[:, :, :Hc, :Wc]), G, rp).reshape(B * R, S, -1)
        q_rgb = self.q_rgb_proj(tk_r)                                   # [B*R,S,dk]
        k_rgb = self.k_rgb_proj(tk_r)
        q_ir = self.q_ir_proj(tk_i)
        k_ir = self.k_ir_proj(tk_i)

        # centred grid coordinates of the keys, row-major; uniform attention reads 0
        h = torch.arange(rp, device=dev, dtype=torch.float32) + 0.5   # cell centre
        gbar = h.mean()                                               # = rp/2
        gc = h - gbar
        gcx = gc.repeat(rp)                     # column coordinate
        gcy = gc.repeat_interleave(rp)          # row coordinate
        # the query's own centred position in the key frame (p - gbar), used to estimate lambda
        qsub = torch.as_tensor(qs, device=dev, dtype=torch.float32) + 0.5 - gbar
        pv = torch.stack([qsub.repeat(rq), qsub.repeat_interleave(rq)], -1)     # [Q,2]
        pv2 = (pv * pv).sum(-1)                                                 # [Q]
        scale = self.d_k ** -0.5

        # ---- buffers ----
        # the displacement quantities must be assembled per round with append + torch.stack, not
        # preallocated with torch.zeros and slice-assigned: an in-place write into a non-leaf breaks
        # the graph and the gradient dies right there, leaving loss_ctm_disp/loss_ctm_disp_region
        # without gradients. the attention maps are detached diagnostics, so preallocation is fine
        self._attn_rgb_all = torch.zeros(B, Hc * Wc, self.rounds, device=dev)
        self._attn_ir_all = torch.zeros(B, Hc * Wc, self.rounds, device=dev)
        self._attn_maps_ir_all, self._attn_maps_rgb_all = [], []
        _L_shift, _L_conf, _L_resid, _L_disp = [], [], [], []
        _L_s1, _L_s2, _L_lam = [], [], []
        self._region_agree = torch.zeros(B, R, device=dev)
        self._shift_keep = torch.ones(B, R, device=dev)

        gain = self.attn_gain.clamp(min=0.05)
        shift = torch.zeros(B * R, 2, device=dev)       # cumulative shift in cells
        ce_list = []
        for t in range(self.rounds):
            # ---- feedback: translate the RGB q/k by the current cumulative shift ----
            kr = self._warp(k_rgb, shift, rp)
            qr = self._warp(q_rgb, shift, rp)
            # query sampling: both directions use the same points, for comparability
            qr_s = qr.reshape(B * R, rp, rp, self.d_k)[:, idx][:, :, idx].reshape(B * R, Q, -1)
            qi_s = q_ir.reshape(B * R, rp, rp, self.d_k)[:, idx][:, :, idx].reshape(B * R, Q, -1)
            # ---- full bidirectional attention matrices ----
            l1 = ((qr_s * gain) @ k_ir.transpose(1, 2)) * scale          # [M,Q,S] logits
            l2 = ((qi_s * gain) @ kr.transpose(1, 2)) * scale
            a1 = torch.softmax(l1, dim=-1)
            a2 = torch.softmax(l2, dim=-1)
            if self._force_attn is not None:                    # acceptance/debug: inject a known attention map
                a1, a2 = self._force_attn
            # dense correspondence supervision: optional, needs a GT shift in training
            if gt_shift is not None and self.training and self.dense_sigma > 0.0:
                _res = gt_shift.reshape(B, 1, 2) - shift.reshape(B, R, 2)     # [B,R,2] residual of this round
                # dir1: an RGB query reads IR, match at query + residual; dir2: the reverse, minus
                _t1 = self._dense_target(_res, rp, qs).reshape(-1, Q, S)
                _t2 = self._dense_target(-_res, rp, qs).reshape(-1, Q, S)
                _ce = 0.5 * (-(_t1 * torch.log_softmax(l1, -1)).sum(-1).mean()
                             - (_t2 * torch.log_softmax(l2, -1)).sum(-1).mean())
                ce_list.append(_ce)
            # pure geometry: attention-weighted expectation of the centred cells
            # with centred coordinates d_p = lambda_p*(p + delta - gbar), where delta is this round's
            # residual d - s, and the position term p - gbar cancels inside d1 - d2, so the result is
            # the shift each query proposes on its own. note d1 + d2 = 2*lambda*(p - gbar) holds only
            # the position term, so |d1 + d2| must not be read as a cross-direction consistency
            # criterion, which was the old mistaken intuition
            d1 = torch.stack([a1 @ gcx, a1 @ gcy], -1)                  # [M,Q,2]
            d2 = torch.stack([a2 @ gcx, a2 @ gcy], -1)
            Dp = 0.5 * (d1 - d2)                                        # [M,Q,2]

            # per-query confidence, all detached: the weights are statistics
            with torch.no_grad():
                a1d, a2d = a1.detach(), a2.detach()
                sh1 = ((S * a1d.pow(2).sum(-1)) - 1.0) / (S - 1.0)      # sharpness: 0 = uniform, 1 = one-hot
                sh2 = ((S * a2d.pow(2).sum(-1)) - 1.0) / (S - 1.0)
                sh1, sh2 = sh1.clamp(0.0, 1.0), sh2.clamp(0.0, 1.0)
                # cross-query consensus: a global shift means every query's D_p agrees, so queries
                # that deviate from the median (degenerate texture, a match clipped at the border)
                # are softly down-weighted, which also removes their positional bias
                Dd = Dp.detach()
                medx = Dd[..., 0].median(dim=-1, keepdim=True).values
                medy = Dd[..., 1].median(dim=-1, keepdim=True).values
                dev = (Dd[..., 0] - medx).abs() + (Dd[..., 1] - medy).abs()
                mad = dev.median(dim=-1, keepdim=True).values
                inl = 1.0 / (1.0 + (dev / (mad + 1e-3)).pow(2))         # soft inlier weight in (0,1]
                w = sh1 * sh2 * inl                                     # [M,Q]
                den = w.sum(-1, keepdim=True)
                wb = w / (den + 1e-6)                                   # normalised, so only relative confidence matters
                conf = w.mean(-1)                                       # [M] region confidence in [0,1]
                ok = (den[:, 0] > 1e-6).float().unsqueeze(-1)           # [M,1]
                lam1 = (wb * sh1).sum(-1)                               # weighted mean sharpness, for diagnostics
                lam2 = (wb * sh2).sum(-1)
                # ---- exact lambda estimate, purely geometric, with no heuristic ----
                # the position term d1 + d2 = 2*lambda*(p - gbar) lies along the known direction
                # (p - gbar), so weighted least squares solves lambda directly. clipped or
                # degenerate queries have sharpness about 0 and hence w about 0, so they drop out.
                # D/lambda then cancels the contraction exactly (old code guessed from sharpness)
                num = (w * ((d1.detach() + d2.detach()) * pv).sum(-1)).sum(-1)
                dlam = 2.0 * (w * pv2).sum(-1)
                lam = torch.where(dlam > 1e-6, num / dlam.clamp(min=1e-6),
                                  torch.ones_like(num))
                lam = lam.clamp(self.lam_floor, 1.0)   # lower bound prevents overshoot and noise amplification, see the constructor note
            # region residual = weighted mean of the per-query estimates, un-contracted
            # with lambda < 1 the iteration s <- s + lambda*(d - s) converges monotonically and
            # without bias, so cancelling lambda brings round one close to the truth. the bound
            # (lam_floor 0.5, so at most 2x) matters because lambda is unreliable early while
            # the raw readout is small, so a 5x un-contraction turned an 11 px error into 21 px
            r = 0.5 * ((wb.unsqueeze(-1) * d1).sum(1) - (wb.unsqueeze(-1) * d2).sum(1))
            r = r / lam.unsqueeze(-1) * ok
            if self.max_step > 0:                                   # garbage guard that should not fire in practice; soft clipping keeps the gradient alive
                r = self.max_step * torch.tanh(r / self.max_step)    # soft clipping, gradient non-zero everywhere
            shift = shift + r                                           # residual accumulation
            shift_v = shift.reshape(B, R, 2)
            conf_v = conf.reshape(B, R)

            # ---- per-round record, appended then stacked; see the note at the buffers ----
            _L_shift.append(shift_v)
            _L_conf.append(conf_v)
            _L_resid.append(r.reshape(B, R, 2))
            _L_s1.append(lam1.reshape(B, R))
            _L_s2.append(lam2.reshape(B, R))
            _L_lam.append(lam.reshape(B, R))
            if t == self.rounds - 1:
                self._region_agree = (wb * inl).sum(-1).reshape(B, R)   # weighted inlier ratio, for diagnostics
                self._flow_w = w.reshape(B, R, Q)
                self._flow_d1 = d1.reshape(B, R, Q, 2)
                self._flow_d2 = d2.reshape(B, R, Q, 2)

            # ---- two-level robust consensus across regions: unweighted median and MAD ----
            med = shift_v.median(dim=1).values                          # [B,2]
            devr = (shift_v - med.unsqueeze(1)).abs().sum(-1)           # [B,R]
            mad = devr.median(dim=1).values                             # [B]
            keep = (devr <= mad.unsqueeze(1) * self.filter_k + 1e-3).float()
            wr = conf_v * keep
            sw = wr.sum(1, keepdim=True)
            d_fin = (shift_v * wr.unsqueeze(-1)).sum(1) / sw.clamp_min(1e-6)
            # fall back to the median when no majority of regions agrees
            d_fin = torch.where(sw > 1e-6, d_fin, med)
            _L_disp.append(d_fin)
            self._shift_keep = keep

            # diagnostic maps: confidence-weighted column mass per token
            with torch.no_grad():
                col1 = (wb.unsqueeze(-1) * a1d).sum(1)                  # IR tokens being read
                col2 = (wb.unsqueeze(-1) * a2d).sum(1)                  # RGB tokens being read

            def _asm(col):
                return col.reshape(B, G, G, rp, rp).permute(0, 1, 3, 2, 4).reshape(B, 1, Hc, Wc)

            self._attn_map_ir = _asm(col1)
            self._attn_map_rgb = _asm(col2)
            self._attn_rgb_all[..., t] = col1.reshape(B, Hc * Wc)
            self._attn_ir_all[..., t] = col2.reshape(B, Hc * Wc)
            if self.keep_attn_maps:
                self._attn_maps_ir_all.append(self._attn_map_ir)
                self._attn_maps_rgb_all.append(self._attn_map_rgb)

        # ---- outputs, in exactly the old shape and meaning ----
        self._dense_loss = torch.stack(ce_list).mean() if ce_list else None
        self._shift_disp_all = torch.stack(_L_disp, -1)                 # [B,2,T]
        self._shift_regions = torch.stack(_L_shift, 2)                  # [B,R,T,2]
        self._shift_conf = torch.stack(_L_conf, 1)                      # [B,R,T]
        self._resid_all = torch.stack(_L_resid, 2)                      # [B,R,T,2]
        # diagnostics keep the last round only, and are detached anyway
        self._region_lam = _L_lam[-1].detach()
        self._sharp_lam1 = _L_s1[-1].detach()
        self._sharp_lam2 = _L_s2[-1].detach()
        self._shift_disp_cells = self._shift_disp_all[..., -1]          # final total shift, [B,2] in cells
        self._shift_disp_px = self._shift_disp_cells * self.stride      # [B,2] in pixels
        # the module output is these two offsets in pixels, signed so that RGB moves onto IR
        return self._shift_disp_px

    # ============================ public interface ============================
    @property
    def logit_gain(self):
        """compatibility alias (read only). the semantics differ from the old modules, which used
        exp(logit_gain); here it is the temperature applied directly to q. deliberately not a
        Parameter and with no same-named state_dict key, so old ckpts cannot overwrite it."""
        return self.attn_gain

    @property
    def align_info(self):
        """alignment information of the last step: column-mass maps, per-region shifts,
        confidence and agreement, filter mask, final shift."""
        return {'attn_rgb': self._attn_rgb_all[..., -1], 'attn_ir': self._attn_ir_all[..., -1],
                'attn_rgb_all': self._attn_rgb_all, 'attn_ir_all': self._attn_ir_all,
                'disp_cells': self._shift_disp_cells, 'disp_px': self._shift_disp_px,
                'disp_regions': self._shift_regions[..., -1, :], 'conf': self._shift_conf[..., -1],
                'keep': self._shift_keep, 'disp_all': self._shift_disp_all,
                'resid_all': self._resid_all, 'region_agree': self._region_agree,
                'lam': self._region_lam, 'sharp1': self._sharp_lam1, 'sharp2': self._sharp_lam2}