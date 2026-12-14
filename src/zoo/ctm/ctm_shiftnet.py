# -*- coding: utf-8 -*-
"""CrossModalShiftNet —— 跨模态【迭代位移估计】（替代"同步表征版 CTM"）

与 ctm_aligner.py（保留未动）的区别（按需求）：
  1. **不再使用 synchronisation**（成对乘积 + EMA），读数直接来自注意力。
  2. **q 由输入特征的投影直接得到**：每个模态把自己的特征【全局池化】后投影成一个 q 向量。
     因此 q **与空间无关** ⇒ 同一个 q 可以复用到所有区域、所有轮（**每轮不变**）。
     两个模态各用【自己的】投影（q_rgb / q_ir 不共享）。
  3. 特征图按 `region_px` **像素**切成 G×G 个区域（region_px=128；640 输入 @stride8 →
     region = 16×16 = 256 token，G = 5，共 25 个区域）。**每个区域各自预测自己的位移**。
  4. 得到注意力后**直接从注意力预测位移**：区域内双向注意力的【互匹配响应】
     （q_rgb 读 IR 区域 × q_ir 读 RGB 区域）做 soft-argmax →
     峰位相对区域中心的偏移 = 该区域的位移残差（可学习 gain/bias 微调）。
     置信度 = 注意力集中度（1 − 归一化熵）。
  5. **位移传回**：按预测位移对特征做平移（逐区域 grid_sample，border 填充），
     进入下一轮（残差式精修），共 `rounds` 轮。q 不变，只有被读的 token 在动。
  6. **过滤 + 汇总**：所有区域、最后一轮的位移 →
     以【加权中位数】为基准，偏差 > k·MAD 的区域判为离群并丢弃 →
     剩余区域按置信度加权平均 → **输出总位移**（格 / 像素）。
  7. 另并行一个离散方向头（2×3 类，读数头输入 = 汇总后的位移统计量）：
     保持与旧管线（`_ctm_logits`、CE 损失、`acc` 判据、工具）的接口兼容，
     也给梯度提供条件更好的监督。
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
                 rounds=4,              # 迭代轮数（每轮：预测位移 → warp → 下一轮）
                 region_px=128,         # 区域边长（像素）：128 → @stride8 = 16×16 格
                 stride=8,              # 输入特征层的 stride（用来把"格"换算成像素）
                 n_classes=6,           # 离散方向头输出（2 轴 × 3 类）
                 pe='custom-rotational',
                 align_label_smooth=0.05,
                 q_scope='center',      # q 的取法：'center'=区域【中心窗口】内容当模板（位置锚定，推荐）
                                        #   'region'=区域均值；'global'=整图均值（后两者平移不变，读不出位移）
                 q_win=2,               # 'center' 模式下的中心窗口半径（2 → 5x5）
                 conf_temp=1.0,         # soft-argmax 的 softmax 温度（<1 更尖）
                 filter_k=2.5,          # 离群过滤：偏差 > k·MAD 丢
                 ):
        super().__init__()
        self.in_channels = in_channels
        self.d_input = d_input
        self.rounds = int(rounds)
        self.iterations = int(rounds)          # 兼容旧接口（工具会打印 iterations）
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

        # --- 每个模态自己的 kv 投影与 q 投影（不共享）---
        self.kv_rgb_proj = nn.Sequential(nn.LazyLinear(d_input))
        self.kv_ir_proj = nn.Sequential(nn.LazyLinear(d_input))
        self.q_rgb_proj = nn.Sequential(nn.LazyLinear(d_input), nn.ReLU(inplace=True),
                                        nn.LazyLinear(d_input))
        self.q_ir_proj = nn.Sequential(nn.LazyLinear(d_input), nn.ReLU(inplace=True),
                                       nn.LazyLinear(d_input))
        # --- 双向跨模态注意力（q 固定，被读的 token 每轮被 warp）---
        self.cross_rgb2ir = nn.MultiheadAttention(d_input, heads, dropout, batch_first=True)
        self.cross_ir2rgb = nn.MultiheadAttention(d_input, heads, dropout, batch_first=True)
        # --- 位置编码：只作用于 token 值，让注意力响应本身带位置信息 ---
        self.pe = CustomRotationalEmbedding(in_channels) if pe == 'custom-rotational' else None
        self.pe_scale = nn.Parameter(torch.tensor(1.0))
        # --- 注意力 logit 的可学习增益 ---
        # 必须有：否则初始化时注意力近似均匀（实测 ctm_attn_conc≈1e-6），
        # soft-argmax 必然落在区域正中心 → 预测位移恒为 0，模块退化成输出常数。
        # 放大 q 把 logit 展布抬到 O(1)，注意力才会在"内容最匹配的位置"出峰。
        self.logit_gain = nn.Parameter(torch.tensor(5.0))    # exp(5) ≈ 148
        # --- 从"注意力峰位偏移"到"位移"的可学习线性映射（只解决符号/尺度，初值恒等）---
        self.shift_gain = nn.Parameter(torch.ones(2))
        self.shift_bias = nn.Parameter(torch.zeros(2))
        # --- 离散方向头（2 轴 × 3 类），输入 = 汇总位移的统计量 ---
        self.dir_head = nn.Sequential(nn.LazyLinear(64), nn.ReLU(inplace=True),
                                      nn.LazyLinear(n_classes))

    # ------------------------- 工具 -------------------------
    def _add_pe(self, f):
        """把坐标码加到特征图上（能量对齐到内容，避免坐标码淹没内容）。"""
        if self.pe is None:
            return f
        pe = self.pe(f)
        if pe.shape[-2:] != f.shape[-2:]:
            pe = F.interpolate(pe, size=f.shape[-2:], mode='bilinear', align_corners=False)
        pe = pe / (pe.pow(2).mean().sqrt() + 1e-6) * (f.pow(2).mean().sqrt() + 1e-6)
        return f + self.pe_scale * pe

    def _to_tokens(self, x, G, rp):
        """[B,C,Hc,Wc] → [B, G*G, rp*rp, C]（区域索引 = 行*G + 列，区域内行主序）。"""
        B, C, Hc, Wc = x.shape
        t = x.reshape(B, C, G, rp, G, rp).permute(0, 2, 4, 3, 5, 1)     # [B,G,G,rp,rp,C]
        return t.reshape(B, G * G, rp * rp, C)

    def _warp(self, kv, shift):
        """按【格】为单位平移 token 内容：kv [B,R,S,d]，shift [B,R,2] → 同形状。
        逐区域 grid_sample，边界 border 填充。正 shift = 把内容往正方向搬。"""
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
        """加权中位数。v,w: [B,N] → [B]。"""
        idx = torch.argsort(v, dim=1)
        vs, ws = v.gather(1, idx), w.gather(1, idx)
        cw = ws.cumsum(1)
        hit = (cw >= 0.5 * cw[:, -1:]).float().argmax(1, keepdim=True)
        return vs.gather(1, hit)[:, 0]

    def _soft_peak(self, a):
        """a: [B*R, rp, rp] 响应图 → 区域内峰位 (x,y)（格）与集中度 [B*R]。"""
        rp = a.shape[-1]
        p = a.reshape(a.shape[0], -1)
        p = torch.softmax(p / self.conf_temp, dim=-1)
        lin = torch.arange(rp, device=a.device, dtype=torch.float32)
        cx = (p * lin.repeat(rp)).sum(-1)                    # x（列）
        cy = (p * lin.repeat_interleave(rp)).sum(-1)         # y（行）
        conc = 1.0 - (-(p * torch.log(p + 1e-12)).sum(-1) / math.log(rp * rp))
        return cx, cy, conc

    # ------------------------- 前向 -------------------------
    def forward(self, f_rgb, f_ir):
        B, C, H, W = f_rgb.shape
        rp = max(1, int(round(float(self.region_px) / self.stride)))
        G = max(1, min(H, W) // rp)
        Hc, Wc = G * rp, G * rp
        fr, fi = f_rgb[:, :, :Hc, :Wc], f_ir[:, :, :Hc, :Wc]
        self.rp, self.G, self.attn_grid = rp, G, Hc      # attn_grid 给工具 reshape 用
        R, S = G * G, rp * rp

        # ---- token + kv 投影（位置编码只加在 token 值上）----
        kv_rgb = self.kv_rgb_proj(self._to_tokens(self._add_pe(fr), G, rp).reshape(B, R * S, -1)
                                  ).reshape(B, R, S, -1)
        kv_ir = self.kv_ir_proj(self._to_tokens(self._add_pe(fi), G, rp).reshape(B, R * S, -1)
                                ).reshape(B, R, S, -1)

        # ---- q：由输入特征投影直接得到，【无位置项】⇒ 与空间无关、可复用到所有区域；
        #      用【原始】特征算一次 ⇒ 每轮不变（只有被读的 token 每轮被 warp）。
        #      scope='region'：每个区域用【自己区域】的内容池化（匹配才是局部的，位移才读得出）；
        #      scope='global'：整图池化成一个 q（实测位移响应只有 0.04 格，几乎读不出，仅作对比）。
        if self.q_scope == 'center':
            # ★ 位置锚定：取【区域中心 w×w 窗口】的内容当模板 → 去对方模态找它落在哪，
            #   偏移量才是对平移敏感的（区域均值 / 整图均值都是平移不变的，读不出位移）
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

        # ---- 缓冲 ----
        dev = f_rgb.device
        self._attn_rgb_all = torch.empty(B, Hc * Wc, self.rounds, device=dev)
        self._attn_ir_all = torch.empty(B, Hc * Wc, self.rounds, device=dev)
        self._shift_disp_all = torch.empty(B, 2, self.rounds, device=dev)        # 逐轮累计位移（格）
        self._shift_regions = torch.empty(B, R, self.rounds, 2, device=dev)      # 逐轮逐区域（格）
        self._shift_conf = torch.empty(B, R, self.rounds, device=dev)            # 逐轮逐区域置信度
        self._shift_keep = torch.empty(B, R, device=dev)                        # 末轮过滤掩码
        self._attn_maps_ir_all, self._attn_maps_rgb_all = [], []

        _g = self.logit_gain.exp()
        q1 = (q_rgb * _g).reshape(B * R, 1, -1)
        q2 = (q_ir * _g).reshape(B * R, 1, -1)
        kvi = kv_ir.reshape(B * R, S, -1)
        shift = torch.zeros(B, R, 2, device=dev)        # 累计位移（格）：把 RGB 搬到与 IR 对齐
        logits_all = []
        for t in range(self.rounds):
            kvr = self._warp(kv_rgb, shift).reshape(B * R, S, -1)           # 反馈：按当前位移 warp RGB
            _, w1 = self.cross_rgb2ir(q1, kvi, kvi, average_attn_weights=False, need_weights=True)
            _, w2 = self.cross_ir2rgb(q2, kvr, kvr, average_attn_weights=False, need_weights=True)
            a_ri = w1.mean(1)[:, 0].reshape(B * R, rp, rp)   # q_rgb 读 IR 区域
            a_ir = w2.mean(1)[:, 0].reshape(B * R, rp, rp)   # q_ir 读（已 warp 的）RGB 区域
            # 互匹配响应：两个方向都在同一位置响应 ⇒ 该位置是双向对应点
            score = (a_ri / (a_ri.amax(dim=(1, 2), keepdim=True) + 1e-12)) * \
                    (a_ir / (a_ir.amax(dim=(1, 2), keepdim=True) + 1e-12))
            cx, cy, conc = self._soft_peak(score)                            # [B*R]
            off = torch.stack([cx - (rp - 1) / 2.0, cy - (rp - 1) / 2.0], -1)  # 峰位相对区域中心
            d_res = off * self.shift_gain + self.shift_bias                  # [B*R,2]（可学习 gain/bias）
            shift = shift + d_res.reshape(B, R, 2)                           # 累计（残差式）
            self._shift_regions[..., t, :] = shift
            self._shift_conf[..., t] = conc.reshape(B, R)
            if self.keep_attn_maps:
                self._attn_maps_ir_all.append(a_ri.reshape(B, 1, G, rp, G, rp)
                                              .permute(0, 1, 2, 4, 3, 5).reshape(B, 1, Hc, Wc))
                self._attn_maps_rgb_all.append(a_ir.reshape(B, 1, G, rp, G, rp)
                                               .permute(0, 1, 2, 4, 3, 5).reshape(B, 1, Hc, Wc))
            # 最后一轮的完整图（[B,1,Hc,Wc]）：辅助检测头 / 测试工具直接读这两个
            self._attn_map_ir = a_ri.reshape(B, 1, G, rp, G, rp).permute(0, 1, 2, 4, 3, 5).reshape(B, 1, Hc, Wc)
            self._attn_map_rgb = a_ir.reshape(B, 1, G, rp, G, rp).permute(0, 1, 2, 4, 3, 5).reshape(B, 1, Hc, Wc)
            self._attn_rgb_all[..., t] = a_ri.reshape(B, R, rp, rp).permute(0, 1, 3, 2).reshape(B, Hc * Wc)
            self._attn_ir_all[..., t] = a_ir.reshape(B, R, rp, rp).permute(0, 1, 3, 2).reshape(B, Hc * Wc)
            # ---- 过滤 + 汇总（每个 tick 都算，便于逐步监督/观察）----
            med = torch.stack([self._wmedian(shift[..., 0], conc.reshape(B, R)),
                               self._wmedian(shift[..., 1], conc.reshape(B, R))], -1)   # [B,2]
            dev_ = (shift - med.unsqueeze(1)).abs().sum(-1)                  # [B,R]
            mad = self._wmedian(dev_, conc.reshape(B, R))
            keep = (dev_ <= mad.unsqueeze(1) * self.filter_k + 1e-3).float()  # [B,R]
            w = conc.reshape(B, R) * keep
            d_fin = (shift * w.unsqueeze(-1)).sum(1) / (w.sum(1, keepdim=True) + 1e-6)   # [B,2]
            self._shift_disp_all[:, :, t] = d_fin
            self._shift_keep = keep
            # ---- 离散方向头（输入 = 汇总位移 + 离散度 + 保留比例）----
            wm = w.sum(1, keepdim=True) / R
            disp_ = (shift * w.unsqueeze(-1)).sum(1) / (w.sum(1, keepdim=True) + 1e-6)
            spread = ((shift - disp_.unsqueeze(1)).abs() * w.unsqueeze(-1)).sum(1) / \
                     (w.sum(1, keepdim=True) + 1e-6)
            logits_all.append(self.dir_head(torch.cat([d_fin, spread, wm], -1)))       # [B,6]

        self._shift_disp_cells = self._shift_disp_all[..., -1]               # [B,2] 最终总位移（格）
        self._shift_disp_px = self._shift_disp_cells * self.stride           # [B,2] 像素
        predictions = torch.stack(logits_all, -1)                           # [B,6,rounds]
        certainties = torch.stack([
            self._disp_certainty(predictions[:, :, t]) for t in range(self.rounds)], -1)
        self._misalign_all = predictions
        return predictions, certainties, self._shift_disp_px

    @staticmethod
    def _disp_certainty(z):
        """[B, n_classes] → [B,2]（归一化熵, 1−熵），与原版 compute_certainty 同形式。"""
        p = torch.softmax(z, dim=-1)
        ne = -(p * torch.log(p + 1e-12)).sum(-1) / math.log(z.shape[-1])
        return torch.stack([ne, 1 - ne], -1)

    # ------------------------- 对外接口 -------------------------
    def align_step_confidence(self, logits=None):
        z = self._misalign_all if logits is None else logits
        B, C, T = z.shape
        p = torch.softmax(z.permute(0, 2, 1).reshape(-1, C), dim=-1)
        ne = -(p * torch.log(p + 1e-12)).sum(-1) / math.log(C)
        return (1.0 - ne).reshape(B, T)

    @property
    def align_info(self):
        """对齐信息（最后一步）：响应图、逐区域位移与置信度、过滤掩码、最终位移。"""
        return {'attn_rgb': self._attn_rgb_all[..., -1], 'attn_ir': self._attn_ir_all[..., -1],
                'attn_rgb_all': self._attn_rgb_all, 'attn_ir_all': self._attn_ir_all,
                'disp_cells': self._shift_disp_cells, 'disp_px': self._shift_disp_px,
                'disp_regions': self._shift_regions[..., -1, :], 'conf': self._shift_conf[..., -1],
                'keep': self._shift_keep, 'disp_all': self._shift_disp_all}
