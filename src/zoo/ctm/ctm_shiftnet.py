# -*- coding: utf-8 -*-
"""CrossModalShiftNet -- iterative cross-modal displacement estimation.

not used by the four released configs; ctm_type: shiftnet selects it. unlike ctm_aligner it
drops the synchronisation state and reads the shift straight from attention: each modality pools
its features and projects a single q, so q is spatially independent and reused across every
region and round, while only the tokens being read move. features are cut into G x G regions of
region_px pixels, and each region predicts its own shift from the mutual-match response of the
bidirectional attention: a soft-argmax peak offset gives a residual shift through a learnable
gain and bias, and confidence is the attention concentration.

every round warps the features by the current shift and reads again. a final filter takes a
weighted median across regions, drops those beyond k*MAD, and averages the rest by confidence to
get the total shift. a parallel discrete head (2 axes x 3 classes) keeps the interface the old
pipeline expects and gives the gradients a better-conditioned target.
"""

# STATUS: OPTIONAL — alternative aligner, selected with ctm_type: 'shiftnet'.
# Not used by the four released configs; kept for the ablation studies.
# ---------------------------------------------------------------------------
# Iterative displacement estimator: a single global query per modality, per-region soft-argmax
# of the cross-modal attention peak, residual warping between rounds, and a robust
# (median / MAD) aggregation of the per-region estimates.
# ---------------------------------------------------------------------------
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import CustomRotationalEmbedding


class CrossModalShiftNet(nn.Module):
    def __init__(self,
                 in_channels,
                 d_input,
                 heads=8,
                 dropout=0.0,
                 rounds=4,              # iterative rounds: predict a shift, warp, repeat
                 region_px=128,         # region side in px; 128 at stride 8 = 16x16 cells
                 stride=8,              # stride of the input feature level, to convert cells into pixels
                 n_classes=6,           # outputs of the discrete direction head (2 axes x 3 classes)
                 pe='custom-rotational',
                 align_label_smooth=0.05,
                 q_scope='center',      # how q is taken: 'center' uses the region's centre window as a template
                                         # 'region' and 'global' pool instead and are shift invariant
                 q_win=2,               # centre window radius for 'center' (2 gives 5x5)
                 conf_temp=1.0,         # softmax temperature of the soft-argmax (below 1 is sharper)
                 filter_k=2.5,          # outlier filter: drop regions beyond k*MAD
                 ):
        super().__init__()
        self.in_channels = in_channels
        self.d_input = d_input
        self.rounds = int(rounds)
        self.iterations = int(rounds)          # compatibility with the old interface (tools print iterations)
        self.region_px = int(region_px)
        self.stride = int(stride)
        self.n_classes = int(n_classes)
        self.align_label_smooth = align_label_smooth
        self.q_scope = q_scope
        self.q_win = int(q_win)
        self.conf_temp = float(conf_temp)
        self.filter_k = float(filter_k)
        self.positional_embedding_type = pe
        self.keep_attn_maps = False

        # --- per-modality kv and q projections, not shared ---
        self.kv_rgb_proj = nn.Sequential(nn.LazyLinear(d_input))
        self.kv_ir_proj = nn.Sequential(nn.LazyLinear(d_input))
        self.q_rgb_proj = nn.Sequential(nn.LazyLinear(d_input), nn.ReLU(inplace=True),
                                        nn.LazyLinear(d_input))
        self.q_ir_proj = nn.Sequential(nn.LazyLinear(d_input), nn.ReLU(inplace=True),
                                       nn.LazyLinear(d_input))
        # --- bidirectional cross-modal attention: q is fixed, only the read tokens are warped ---
        self.cross_rgb2ir = nn.MultiheadAttention(d_input, heads, dropout, batch_first=True)
        self.cross_ir2rgb = nn.MultiheadAttention(d_input, heads, dropout, batch_first=True)
        # positional encoding on the token values only, so responses carry position
        self.pe = CustomRotationalEmbedding(in_channels) if pe == 'custom-rotational' else None
        self.pe_scale = nn.Parameter(torch.tensor(1.0))
        # --- learnable gain on the attention logits, and it is required: at init attention is
        # nearly uniform (measured ctm_attn_conc about 1e-6), so the soft-argmax lands dead
        # centre and the shift is always 0. scaling q up lifts the logit spread to O(1), which
        # lets attention peak at the best-matching content
        self.logit_gain = nn.Parameter(torch.tensor(5.0))    # exp(5) ≈ 148
        # learnable linear map from the peak offset to a shift, starting at identity
        self.shift_gain = nn.Parameter(torch.ones(2))
        self.shift_bias = nn.Parameter(torch.zeros(2))
        # discrete direction head (2 axes x 3 classes), fed by the shift statistics
        self.dir_head = nn.Sequential(nn.LazyLinear(64), nn.ReLU(inplace=True),
                                      nn.LazyLinear(n_classes))

    # ------------------------- helpers -------------------------
    def _add_pe(self, f):
        """add the coordinate code to the feature map, energy-aligned to the content."""
        if self.pe is None:
            return f
        pe = self.pe(f)
        if pe.shape[-2:] != f.shape[-2:]:
            pe = F.interpolate(pe, size=f.shape[-2:], mode='bilinear', align_corners=False)
        pe = pe / (pe.pow(2).mean().sqrt() + 1e-6) * (f.pow(2).mean().sqrt() + 1e-6)
        return f + self.pe_scale * pe

    def _to_tokens(self, x, G, rp):
        """[B,C,Hc,Wc] -> [B, G*G, rp*rp, C], region index = row*G + col, row-major inside."""
        B, C, Hc, Wc = x.shape
        t = x.reshape(B, C, G, rp, G, rp).permute(0, 2, 4, 3, 5, 1)     # [B,G,G,rp,rp,C]
        return t.reshape(B, G * G, rp * rp, C)

    def _warp(self, kv, shift):
        """translate the token content in cells: kv [B,R,S,d], shift [B,R,2] -> same shape.
        per-region grid_sample with border fill; a positive shift moves content forwards."""
        B, R, S, d = kv.shape
        rp = self.rp
        x = kv.reshape(B * R, rp, rp, d).permute(0, 3, 1, 2)            # [B*R, d, rp, rp]
        lin = torch.linspace(-1.0 + 1.0 / rp, 1.0 - 1.0 / rp, rp, device=kv.device)
        base = torch.stack(torch.meshgrid(lin, lin, indexing='ij')[::-1], dim=-1)   # (x,y)
        s = shift.reshape(B * R, 2).view(-1, 1, 1, 2) * (2.0 / rp)
        grid = (base.unsqueeze(0) - s).expand(B * R, rp, rp, 2)
        out = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)
        return out.permute(0, 2, 3, 1).reshape(B, R, S, d)

    @staticmethod
    def _wmedian(v, w):
        """weighted median. v,w: [B,N] -> [B]."""
        idx = torch.argsort(v, dim=1)
        vs, ws = v.gather(1, idx), w.gather(1, idx)
        cw = ws.cumsum(1)
        hit = (cw >= 0.5 * cw[:, -1:]).float().argmax(1, keepdim=True)
        return vs.gather(1, hit)[:, 0]

    def _soft_peak(self, a):
        """a: [B*R, rp, rp] response maps -> in-region peak (x,y) in cells and concentration."""
        rp = a.shape[-1]
        p = a.reshape(a.shape[0], -1)
        p = torch.softmax(p / self.conf_temp, dim=-1)
        lin = torch.arange(rp, device=a.device, dtype=torch.float32)
        cx = (p * lin.repeat(rp)).sum(-1)                    # x, the column direction
        cy = (p * lin.repeat_interleave(rp)).sum(-1)         # y, the row direction
        conc = 1.0 - (-(p * torch.log(p + 1e-12)).sum(-1) / math.log(rp * rp))
        return cx, cy, conc

    # ------------------------- forward -------------------------
    def forward(self, f_rgb, f_ir):
        B, C, H, W = f_rgb.shape
        rp = max(1, int(round(float(self.region_px) / self.stride)))
        G = max(1, min(H, W) // rp)
        Hc, Wc = G * rp, G * rp
        fr, fi = f_rgb[:, :, :Hc, :Wc], f_ir[:, :, :Hc, :Wc]
        self.rp, self.G, self.attn_grid = rp, G, Hc      # attn_grid is what the tools reshape with
        R, S = G * G, rp * rp

        # tokens and kv projection, positional code on the token values only
        kv_rgb = self.kv_rgb_proj(self._to_tokens(self._add_pe(fr), G, rp).reshape(B, R * S, -1)
                                  ).reshape(B, R, S, -1)
        kv_ir = self.kv_ir_proj(self._to_tokens(self._add_pe(fi), G, rp).reshape(B, R * S, -1)
                                ).reshape(B, R, S, -1)

        # ---- q comes from projecting the input features with no position term, so it is
        # ---- spatially independent and reusable across regions, computed once from the
        # ---- original features so it stays fixed while only the read tokens warp.
        # ---- 'region' pools each region's own content, since matching is local
        if self.q_scope == 'center':
            # position anchoring: the region centre w x w window is the template, and the question
            # is where it lands in the other modality, which makes the offset shift-sensitive
            _c = rp // 2
            _w = self.q_win
            tk_rgb = self._to_tokens(fr, G, rp).reshape(B, R, rp, rp, -1)
            tk_ir = self._to_tokens(fi, G, rp).reshape(B, R, rp, rp, -1)
            q_rgb = self.q_rgb_proj(tk_rgb[:, :, _c - _w:_c + _w + 1, _c - _w:_c + _w + 1, :].mean((2, 3)))
            q_ir = self.q_ir_proj(tk_ir[:, :, _c - _w:_c + _w + 1, _c - _w:_c + _w + 1, :].mean((2, 3)))
        elif self.q_scope == 'region':
            q_rgb = self.q_rgb_proj(self._to_tokens(fr, G, rp).mean(2))       # [B, R, d]
            q_ir = self.q_ir_proj(self._to_tokens(fi, G, rp).mean(2))
        else:
            q_rgb = self.q_rgb_proj(F.adaptive_avg_pool2d(fr, 1).flatten(1)).unsqueeze(1).expand(B, R, -1)
            q_ir = self.q_ir_proj(F.adaptive_avg_pool2d(fi, 1).flatten(1)).unsqueeze(1).expand(B, R, -1)

        # ---- buffers ----
        dev = f_rgb.device
        self._attn_rgb_all = torch.empty(B, Hc * Wc, self.rounds, device=dev)
        self._attn_ir_all = torch.empty(B, Hc * Wc, self.rounds, device=dev)
        self._shift_disp_all = torch.empty(B, 2, self.rounds, device=dev)        # per-round cumulative shift in cells
        self._shift_regions = torch.empty(B, R, self.rounds, 2, device=dev)      # per-round, per-region shift in cells
        self._shift_conf = torch.empty(B, R, self.rounds, device=dev)            # per-round, per-region confidence
        self._shift_keep = torch.empty(B, R, device=dev)                        # last round's filter mask
        self._attn_maps_ir_all, self._attn_maps_rgb_all = [], []

        _g = self.logit_gain.exp()
        q1 = (q_rgb * _g).reshape(B * R, 1, -1)
        q2 = (q_ir * _g).reshape(B * R, 1, -1)
        kvi = kv_ir.reshape(B * R, S, -1)
        shift = torch.zeros(B, R, 2, device=dev)        # cumulative shift in cells, moving RGB onto IR
        logits_all = []
        for t in range(self.rounds):
            kvr = self._warp(kv_rgb, shift).reshape(B * R, S, -1)           # feedback: warp RGB by the current shift
            _, w1 = self.cross_rgb2ir(q1, kvi, kvi, average_attn_weights=False, need_weights=True)
            _, w2 = self.cross_ir2rgb(q2, kvr, kvr, average_attn_weights=False, need_weights=True)
            a_ri = w1.mean(1)[:, 0].reshape(B * R, rp, rp)   # q_rgb reads the IR region
            a_ir = w2.mean(1)[:, 0].reshape(B * R, rp, rp)   # q_ir reads the warped RGB region
            # mutual match: both directions respond here, so it is a bidirectional correspondence
            score = (a_ri / (a_ri.amax(dim=(1, 2), keepdim=True) + 1e-12)) * \
                    (a_ir / (a_ir.amax(dim=(1, 2), keepdim=True) + 1e-12))
            cx, cy, conc = self._soft_peak(score)                            # [B*R]
            off = torch.stack([cx - (rp - 1) / 2.0, cy - (rp - 1) / 2.0], -1)  # peak relative to the region centre
            d_res = off * self.shift_gain + self.shift_bias                  # [B*R,2] through a learnable gain and bias
            shift = shift + d_res.reshape(B, R, 2)                           # accumulate, residual style
            self._shift_regions[..., t, :] = shift
            self._shift_conf[..., t] = conc.reshape(B, R)
            if self.keep_attn_maps:
                self._attn_maps_ir_all.append(a_ri.reshape(B, 1, G, rp, G, rp)
                                              .permute(0, 1, 2, 4, 3, 5).reshape(B, 1, Hc, Wc))
                self._attn_maps_rgb_all.append(a_ir.reshape(B, 1, G, rp, G, rp)
                                               .permute(0, 1, 2, 4, 3, 5).reshape(B, 1, Hc, Wc))
            # last round's full map, [B,1,Hc,Wc]: the aux detection head and the test tools read it
            self._attn_map_ir = a_ri.reshape(B, 1, G, rp, G, rp).permute(0, 1, 2, 4, 3, 5).reshape(B, 1, Hc, Wc)
            self._attn_map_rgb = a_ir.reshape(B, 1, G, rp, G, rp).permute(0, 1, 2, 4, 3, 5).reshape(B, 1, Hc, Wc)
            self._attn_rgb_all[..., t] = a_ri.reshape(B, R, rp, rp).permute(0, 1, 3, 2).reshape(B, Hc * Wc)
            self._attn_ir_all[..., t] = a_ir.reshape(B, R, rp, rp).permute(0, 1, 3, 2).reshape(B, Hc * Wc)
            # ---- filter and aggregate every tick, for step-wise supervision and observation ----
            med = torch.stack([self._wmedian(shift[..., 0], conc.reshape(B, R)),
                               self._wmedian(shift[..., 1], conc.reshape(B, R))], -1)   # [B,2]
            dev_ = (shift - med.unsqueeze(1)).abs().sum(-1)                  # [B,R]
            mad = self._wmedian(dev_, conc.reshape(B, R))
            keep = (dev_ <= mad.unsqueeze(1) * self.filter_k + 1e-3).float()  # [B,R]
            w = conc.reshape(B, R) * keep
            d_fin = (shift * w.unsqueeze(-1)).sum(1) / (w.sum(1, keepdim=True) + 1e-6)   # [B,2]
            self._shift_disp_all[:, :, t] = d_fin
            self._shift_keep = keep
            # ---- discrete head, fed by the aggregated shift, its spread and the keep ratio ----
            wm = w.sum(1, keepdim=True) / R
            disp_ = (shift * w.unsqueeze(-1)).sum(1) / (w.sum(1, keepdim=True) + 1e-6)
            spread = ((shift - disp_.unsqueeze(1)).abs() * w.unsqueeze(-1)).sum(1) / \
                     (w.sum(1, keepdim=True) + 1e-6)
            logits_all.append(self.dir_head(torch.cat([d_fin, spread, wm], -1)))       # [B,6]

        self._shift_disp_cells = self._shift_disp_all[..., -1]               # final total shift, [B,2] in cells
        self._shift_disp_px = self._shift_disp_cells * self.stride           # [B,2] in pixels
        predictions = torch.stack(logits_all, -1)                           # [B,6,rounds]
        certainties = torch.stack([
            self._disp_certainty(predictions[:, :, t]) for t in range(self.rounds)], -1)
        self._misalign_all = predictions
        return predictions, certainties, self._shift_disp_px

    @staticmethod
    def _disp_certainty(z):
        """[B, n_classes] -> [B,2] as (normalised entropy, 1 - entropy), as in the reference."""
        p = torch.softmax(z, dim=-1)
        ne = -(p * torch.log(p + 1e-12)).sum(-1) / math.log(z.shape[-1])
        return torch.stack([ne, 1 - ne], -1)

    # ------------------------- public interface -------------------------
    def align_step_confidence(self, logits=None):
        z = self._misalign_all if logits is None else logits
        B, C, T = z.shape
        p = torch.softmax(z.permute(0, 2, 1).reshape(-1, C), dim=-1)
        ne = -(p * torch.log(p + 1e-12)).sum(-1) / math.log(C)
        return (1.0 - ne).reshape(B, T)

    @property
    def align_info(self):
        """alignment information of the last step: response maps, per-region shifts and
        confidences, filter mask, final shift."""
        return {'attn_rgb': self._attn_rgb_all[..., -1], 'attn_ir': self._attn_ir_all[..., -1],
                'attn_rgb_all': self._attn_rgb_all, 'attn_ir_all': self._attn_ir_all,
                'disp_cells': self._shift_disp_cells, 'disp_px': self._shift_disp_px,
                'disp_regions': self._shift_regions[..., -1, :], 'conf': self._shift_conf[..., -1],
                'keep': self._shift_keep, 'disp_all': self._shift_disp_all}
