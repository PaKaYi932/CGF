# -*- coding: utf-8 -*-
"""CrossModalCropAlign —— 跨模态【裁剪式迭代对齐】

与 ctm_geomattn.py（v1：grid_sample 连续 warp 反馈）的区别（按需求）：
  0. **每轮都从【原始特征图】按累计位移取偏移窗，再 resize 回原尺寸**（与合成同构）：
     形状与区域网格恒定（不会因为裁剪把 G 从 5 打到 4）；每轮输入是 (原始图, cum_k) 的纯函数。
     代价：内容被放大 m = S/(S−|cum_k|) 倍，第 t 轮的读数必须除以 m 才换回【原始格】。
  1. **输出头只输出位移** `[B,2]`，归一化到 **[0,1]**（有符号位移的仿射映射，0.5 = 零位移）：
         n = 0.5 + d_cells / (2*Dmax)          Dmax = 允许的最大偏移（格），默认 3
     反向：d_cells = (n − 0.5) * 2 * Dmax
  2. **反馈 = 整数格偏移窗 + resize 回原尺寸**（与合成同一套操作）：IR 从 max(0,k) 起、
     RGB 从 max(0,−k) 起，取 L = S−|k| 的窗，再一起 resize 回 S ⇒ 得到**对齐且形状不变**的特征。
  3. **逐轮重新投影 q/k**：裁剪作用在**原始 C3 特征**上（最贴近"先裁图再提特征"），
     所以每一轮的 q/k 投影都要在裁剪后的特征上重算。
  4. **监督信号按位移重置**：第 t 轮的输入已经被裁掉 `cum_k_t` 格 ⇒ 该轮读数必然是
     【剩余偏移】；但模块输出的是"累计最优总估计" `out_t = cum_k_t + r_t`，
     所以监督目标始终是 gt 本身，而"重置"已经内含在结构里
     （r_t 的目标 = gt − cum_k_t，就是被重置过的监督信号）。
  5. 不传 gt 进模块：监督完全由 get_ctm_losses 用模块输出的归一化值反算回格来做。

几何读数部分与 v1 完全一致（已验证精确）：
  双向完整跨模态注意力矩阵 → 位移 = 注意力对【居中】格坐标的期望（线性通路，梯度 O(rp)）；
  逐 query 可信度 = 锐度×锐度×跨 query 共识；λ 由位置项投影精确解出；跨区域两级鲁棒共识。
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
                 rounds=4,                # 迭代轮数：预测残差 → 裁剪对齐 → 下一轮
                 region_px=128,           # 区域边长（像素）；128 @stride8 = 16×16 格
                 stride=8,                # 特征层 stride（格 ↔ 像素）
                 shift_dmax=3.0,          # 允许的最大偏移（格）：归一化 [0,1] 的标度
                 d_k=64,                  # q/k 投影维度
                 q_stride=2,              # query 抽样步长（须整除 rp）
                 use_xfer=False,          # ★ 是否计算 a@V 的跨模态对应特征（融合用）
                 partition2=False,        # ★ 第二套区域划分（半区偏移网格）：
                                          #   左上角 8×8 + 其余按 rp 铺 ⇒ (G+1)² 个区域，
                                          #   尺寸为 1/4(角) / 1/2(边) / 1(内部) 三种。
                                          #   各自的 a@V 按 query 位置与原来的拼在通道维
                                          #   ⇒ xfer 宽度 dv → 2*dv。位移读数【不受影响】。
                 d_v=64,                  # ★ a@V 的 value 维度（每方向）
                 logit_gain=2.0,          # 注意力温度
                 filter_k=2.5,            # 跨区域离群过滤 k·MAD
                 v_reg_edge=1.0,          # ★ V 正则：边缘聚集惩罚权重
                 v_reg_spread=0.5,        # ★ V 正则：空间集中惩罚权重
                 v_reg_tau=4.0,           # ★ 允许的集中度（1 = 完全均匀；4 = 允许 4 倍）
                 v_reg_border=0.0625,     # ★ 边缘带宽度（占短边的比例）
                 lam_floor=0.5,           # λ 反收缩下限
                 soft_max=None,           # 输出软界（格）；默认 10*Dmax。
                                          #   归一化前先 tanh 软限幅：纯 clamp 在被截断处梯度为 0，
                                          #   若整体饱和则 loss→模块梯度全 0、模块永久锁死。
                                          #   ★ 标度不能取小：tanh 的压缩量 ≈ x³/(3·s²)，在 |x|≤Dmax 内
                                          #   s=3·Dmax 时压缩 3.7%（|d|=3 就有 0.7px 的不可消除偏置），
                                          #   s=10·Dmax 时只有 0.33%（≈0.08px）。
                 crop_max=None,           # 单轮裁剪上限（格）；默认 2*Dmax。
                                          #   裁剪不可逆 ⇒ 必须比输出更紧：不能因为读数噪声把图裁掉一大块
                 pe='custom-rotational',
                 **kwargs):               # 容忍配置里遗留的旧参数（cls_thr/n_classes/...）
        super().__init__()
        self.in_channels = in_channels
        self.d_input = d_input
        self.heads = heads
        self.rounds = int(rounds)
        self.iterations = int(rounds)          # 兼容旧接口
        self.region_px = int(region_px)
        self.stride = int(stride)
        self.shift_dmax = float(shift_dmax)
        self.d_k = int(d_k)
        # ★ 多头：d_k 按 heads 拆分（heads=1 时与旧的单头逐位一致）
        self.heads = max(1, int(heads))
        if self.d_k % self.heads != 0:
            raise ValueError('d_k=%d 不能被 heads=%d 整除' % (self.d_k, self.heads))
        self.d_head = self.d_k // self.heads
        self.q_stride = max(1, int(q_stride))
        self.use_xfer = bool(use_xfer)
        self.d_v = int(d_v)
        self.partition2 = bool(partition2)      # 第二套划分开关（默认关，可回退）
        self._xfer_r2i, self._xfer_i2r = None, None
        self._obj_mask = None              # [B,S,S] 目标掩码（由 encoder 每帧注入）
        self._region_obj_mask_list = []    # 每轮 [B,G,G]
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
        self._force_attn = None                # 调试钩子：注入已知注意力（验收读数几何用）

        # 每个模态【自己的】q / k 投影（每轮在裁剪后的特征上重算）；没有 V
        self.q_rgb_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.k_rgb_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.q_ir_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.k_ir_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        # ★ 只有开启 use_xfer 才建 V（默认不建 ⇒ 老权重 keys 不变）
        if self.use_xfer:
            # ★ 纯线性投影，【不加 LayerNorm】：
            #   LN 会把每个 token 的模长归一成常数 ⇒ V 的逐位置能量图恒为常数，
            #   基于能量分布的正则（边缘/集中）就完全失效。
            self.v_rgb_proj = nn.Linear(d_input, self.d_v)
            if self.partition2:
                # ★ 第二套划分独立的 v 投影：q/k 仍共享（"看哪里"应与划分无关），
                #   只有"搬什么内容"按划分特化。代价：2×(d_input×d_v + d_v) 参数。
                self.v_ir_proj2 = nn.Linear(d_input, self.d_v)
                self.v_rgb_proj2 = nn.Linear(d_input, self.d_v)
            self.v_ir_proj = nn.Linear(d_input, self.d_v)

        self.pe = CustomRotationalEmbedding(in_channels) if pe == 'custom-rotational' else None
        self.pe_scale = nn.Parameter(torch.tensor(1.0))
        # 注意力温度：LN 后 <q,k>/sqrt(d_k) 的 std≈1，需要 std≈2 才有足够锐度
        self.attn_gain = nn.Parameter(torch.tensor(float(logit_gain)))

    # ============================ 工具 ============================
    def _add_pe(self, f):
        """坐标码加到特征图上（能量对齐到内容）。裁剪后从 0 开始编号 ⇒ 两个模态
        在同一【对齐坐标系】里，PE 一致。"""
        if self.pe is None:
            return f
        pe = self.pe(f)
        if pe.shape[-2:] != f.shape[-2:]:
            pe = F.interpolate(pe, size=f.shape[-2:], mode='bilinear', align_corners=False)
        pe = pe / (pe.pow(2).mean().sqrt() + 1e-6) * (f.pow(2).mean().sqrt() + 1e-6)
        return f + self.pe_scale * pe

    @staticmethod
    def _rms_norm_region(t):
        """[N, Q, dv] → 每个区域单独归一到单位 RMS（N = B·R 逐区域）。"""
        rms = t.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
        return t / (rms + 1e-6)

    def _partition2_xfer(self, fr, fi, S, rp):
        """第二套划分（半区偏移网格）上的双向 a@V，按 query 位置对齐到原网格。

        区域边界：0, rp/2, rp/2+rp, ..., S  ⇒ 每轴 (S//rp + 1) 段 ⇒ (G+1)² 个区域，
        尺寸只有三种：rp/2 × rp/2（4 个角，1/4 面积）、rp/2 × rp、rp × rp/2（边，1/2）、
        rp × rp（内部，1）。

        关键：两套划分的 query 中心都落在同一组位置上（stride=q_stride 的偶数格，
        中心 +0.5），且每个区域在 query 网格上占一个【连续矩形块】⇒ 可以直接按块写回，
        与原 _tile_query 的结果逐位置对齐，通道维 concat 即可。

        返回 (r2i, i2r)，各 [B, d_v, QS, QS]，QS = S // q_stride。
        """
        B, C, Hs, Ws = fr.shape
        qs = max(1, int(self.q_stride))
        QS = S // qs
        half = rp // 2
        G = S // rp
        bd = [0] + [half + rp * k for k in range(G)] + [S]      # G+1 个边界

        out = [fr.new_zeros(B, self.d_v, QS, QS), fr.new_zeros(B, self.d_v, QS, QS)]

        # 按 (h, w) 归类，三类各算一次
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

            # ★ 第二套划分用自己的 v 投影（不存在时回退到共享的，兼容旧 ckpt）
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
        """把逐 cell 的目标掩码按本轮的窗口平移/缩放，池化成 [B,G,G]。

        窗口规则与 _align_windows 完全一致（IR 窗起点 = max(0,cum_k)），
        因为 GT 框本来就定义在 IR（= 标签）坐标系里。
        """
        m = getattr(self, '_obj_mask', None)
        if m is None:
            return None
        B = m.shape[0]
        kk = int(math.ceil(float(cum_k.abs().max().item())))
        L = int(min(S, max(S - kk, 2)))
        lim = S - L
        out = m.new_zeros(B, G, G)
        # 掩码可能是在 _H//stride 的网格上算的；先归一到本轮的 S，再按窗裁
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
        """V 的空间正则：① 能量别堆在边缘 ② 别只集中在少数位置。

        e = ‖V(x)‖_2（逐位置能量）。
        ① 边缘项：relu(mean(e_边缘带)/mean(e) − 1) —— 边缘高于平均才罚；
        ② 集中项：relu(IPR − tau)，IPR = N·Σp²，p = e/Σe（1 = 完全均匀）。
        两项都只惩罚"过度"，不会把有结构的响应压成均匀。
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
            ipr = (p * p).sum(1) * (H * W)             # 1 = 完全均匀
            # 对数形式：ipr ≤ tau 时为 0，超过后缓慢增长（线性 relu 会到几百）
            l_spread = F.relu(torch.log(ipr / max(self.v_reg_tau, 1e-6)
                                        + 1e-6)).mean()
            term = self.v_reg_edge * l_edge + self.v_reg_spread * l_spread
            total = term if total is None else total + term
        if total is None:
            return None
        return total / max(len([m for m in maps if m is not None]), 1)

    def _mha(self, a, v):
        """a:[N,h,Q,ST]（或单头 [N,Q,ST]），v:[N,ST,dv] → [N,Q,dv]。

        多头：v 拆成 h 段（每段 dv/h），逐头 a_h@v_h，最后沿通道拼接（标准 MHA）。
        单头 / 不可整除时退化为 a@v。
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
        """[B*R, rq*rq, dv] → [B, dv, G*rq, G*rq]：把 25 个区域的 query 结果拼回空间。"""
        t = t.reshape(B, R, rq, rq, dv).permute(0, 4, 1, 2, 3)
        t = t.reshape(B, dv, G, G, rq, rq).permute(0, 1, 2, 4, 3, 5)
        return t.reshape(B, dv, G * rq, G * rq)

    @staticmethod
    def _to_tokens(x, G, rp):
        """[B,C,Hc,Wc] → [B, G*G, rp*rp, C]（区域号 = 行*G + 列，区域内行主序）。"""
        B, C, Hc, Wc = x.shape
        t = x.reshape(B, C, G, rp, G, rp).permute(0, 2, 4, 3, 5, 1)
        return t.reshape(B, G * G, rp * rp, C)

    @staticmethod
    def _align_windows(base_rgb, base_ir, cum_k, S):
        """★ (B) 每轮都从【原始特征图】按累计位移取偏移窗，再 resize 回原尺寸。

        对齐关系（与合成完全同一套）：IR 窗起点 = max(0,cum_k)，RGB 窗起点 = max(0,−cum_k)
        （因为 b = a − d：RGB 窗要比 IR 窗整体往回挪 d），窗长 L = S − max_b|cum_k|（batch 内统一），
        两窗一起 resize 回 (S,S)。于是：
          · 两窗内容逐元素对应（整数裁剪 + 同倍率放大都不破坏对应关系）
          · 形状恒定 ⇒ 区域网格恒定（不再 25→16）
          · 每轮输入是 (原始图, cum_k) 的【纯函数】⇒ 不累积误差、可复现
        返回 (rgb_win, ir_win, L)，两者均为 [B,C,S,S]。
        """
        B = base_rgb.shape[0]
        kk = int(math.ceil(float(cum_k.abs().max().item())))     # cum_k=0 ⇒ kk=0 ⇒ L=S，不做无谓放大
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
        """格 → [0,1]。先 tanh 软限幅（梯度处处非 0），再做仿射归一化。"""
        d = self.soft_max * torch.tanh(d_cells / self.soft_max)
        return (0.5 + d / (2.0 * self.shift_dmax)).clamp(0.0, 1.0)

    def _cells_from_norm(self, n):
        """[0,1] → 格（_norm_from_cells 的逆，供损失/工具换算）。"""
        return (n - 0.5) * (2.0 * self.shift_dmax)

    # ============================ 前向 ============================
    # ---- 供"融合前对齐"使用的接口（hybrid_encoder 在 CTM 之后调用）----
    def final_shift_cells(self, t=None):
        """第 t 轮（默认最后一轮）【总估计】的连续值（格，带符号）—— 给“融合前 warp”用。

        与 final_crop_cells 的区别：裁剪只能整数格所以要 round；warp 支持分数位移，
        直接用连续值才能把残差一起吃（C3 上 1 格 = 8px，取整会白留最多 4px）。
        限幅用 crop_max（= 2*Dmax），防止模块预测崩掉时把整图推走。
        """
        if not hasattr(self, '_disp_norm_all'):
            return None
        _t = -1 if t is None else int(t)
        d = self.cells_from_norm(self._disp_norm_all[:, :, _t])
        return d.clamp(-self.crop_max, self.crop_max)

    def final_crop_cells(self, S=None, t=None):
        """最后一轮的【总估计】→ 整数格（对齐要用的裁剪量），单位 = 本层格。

        · 用最后一轮的 out_T = cum_T + r_T（而不是 cum_T）：模块报的就是"总位移"，
          最接近真值；cum_T 只是上一轮读数的取整，会滞后一格。
        · 只能裁整数格 ⇒ 四舍五入；再按 lim = S - 2*rp 限幅，保证窗长 ≥ 2*rp。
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
        """按 cum_k（[B,2] 整数格）裁窗对齐两路特征，并 resize 回原尺寸（形状不变）。

        对齐关系与模块内部完全同一套：IR 窗起点 = max(0,cum_k)，RGB 窗起点 = max(0,-cum_k)，
        窗长 L = S - max_b|cum_k|，两窗一起 resize 回 (S,S) ⇒ 逐元素对应且形状不变。
        返回 (rgb_aligned, ir_aligned, L)。cum_k = 0 时返回原特征（不做无谓的 resample）。
        """
        assert f_rgb.shape == f_ir.shape, 'align_pair 需要两路特征形状一致'
        S = int(f_rgb.shape[-1])
        if cum_k is None or float(cum_k.abs().max()) < 0.5:
            return f_rgb, f_ir, S
        return self._align_windows(f_rgb, f_ir, cum_k.float(), S)

    def forward(self, f_rgb, f_ir):
        """返回 [B,2] = (dx, dy) 归一化到 [0,1]（0.5 = 零位移）。"""
        B, C = f_rgb.shape[0], f_rgb.shape[1]
        dev = f_rgb.device
        rp_cfg = max(1, int(round(float(self.region_px) / float(self.stride))))

        # ---- 原始（截断到 G×rp 的）特征图：全程保留，每轮从它取偏移窗 ----
        _Hb, _Wb = int(f_rgb.shape[2]), int(f_rgb.shape[3])
        rp = max(1, min(rp_cfg, _Hb, _Wb))
        G = max(1, min(_Hb // rp, _Wb // rp))
        self._grid_g = int(G)          # 每边区域数（诊断/逐区域统计用）
        Hc = Wc = G * rp
        S = Hc
        self.rp, self.G, self.attn_grid, self.S = rp, G, S, rp * rp
        base_rgb = f_rgb[:, :, :S, :S]
        base_ir = f_ir[:, :, :S, :S]
        R, ST = G * G, rp * rp
        self._attn_maps_ir_all, self._attn_maps_rgb_all = [], []

        cum_k = torch.zeros(B, 2, device=dev)            # 已经应用掉的整数裁剪（原始格）
        disp_norm, region_norm, crop_all, resid_all = [], [], [], []
        self._region_obj_mask_list = []
        mag_all, L_all = [], []
        _regions_all, _conf_all = [], []          # ★ 逐轮记录区域级量（注入可能要取第 1 轮）
        logit_scale = self.attn_gain.clamp(min=0.05)
        qs = list(range(0, rp, self.q_stride))
        rq = len(qs)
        Q = rq * rq
        # ★ 同位置 value 的索引：query 是 key 网格的 q_stride 抽样，行主序铺平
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
        scale = self.d_head ** -0.5        # 多头标准缩放（heads=1 时 = d_k^-0.5）

        for t in range(self.rounds):
            # ---- (B) 从原始图取偏移窗 + resize 回原尺寸 ⇒ 形状恒定、网格恒定 ----
            wr, wi, L_win = self._align_windows(base_rgb, base_ir, cum_k, S)
            mag = float(S) / float(L_win)                # 放大倍率：读数要除以它才换回原始格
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

            # ---- 双向完整注意力矩阵（多头、分区域、区域内 softmax）----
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
            # ★ 头平均分布（= 逐头期望的平均；线性性 ⇒ 两者完全等价）
            a1m = a1.mean(1) if a1.dim() == 4 else a1
            a2m = a2.mean(1) if a2.dim() == 4 else a2

            # ---- ★ a@V：把另一模态的对应内容搬过来（只算最后一轮，供融合）----
            #   a 用 detach 版本 ⇒ 几何读数/偏移预测不被融合损失污染；
            #   v 投影吃检测损失（它是"内容"，不是几何）。
            if self.use_xfer and t == self.rounds - 1:
                with torch.no_grad():
                    _a1d, _a2d = a1, a2
                _v_ir = self.v_ir_proj(self._to_tokens(fi, G, rp).reshape(B * R, ST, -1))
                _v_rgb = self.v_rgb_proj(self._to_tokens(fr, G, rp).reshape(B * R, ST, -1))
                _vq1, _vq2 = _v_ir[:, _qidx], _v_rgb[:, _qidx]   # 仅诊断/正则用
                _at1, _at2 = self._mha(_a1d, _v_ir), self._mha(_a2d, _v_rgb)
                # ★ 注入融合的就是 a@V 本身（不再加 value 残差）。
                #   拼接【前】逐区域归一化：每个区域（N 的一行）各自单位 RMS，
                #   消掉区域间的尺度差（棋盘格）；代价是丢掉"该区内容强弱"。
                _o1 = self._rms_norm_region(_at1)
                _o2 = self._rms_norm_region(_at2)
                self._xfer_r2i = self._tile_query(_o1, B, R, G, rq, self.d_v)
                self._xfer_i2r = self._tile_query(_o2, B, R, G, rq, self.d_v)
                if self.partition2:
                    # ★ 第二套划分（半区偏移网格）的 a@V，按 query 位置逐点对齐后
                    #   在通道维拼接 ⇒ [B, 2*d_v, QS, QS]。位移读数完全不受影响。
                    _p2r, _p2i = self._partition2_xfer(fr, fi, S, rp)
                    self._xfer_r2i = torch.cat([self._xfer_r2i, _p2r], dim=1)
                    self._xfer_i2r = torch.cat([self._xfer_i2r, _p2i], dim=1)
                # V 的拼接图【总是】保留：它要参与 V 正则（需要梯度）
                self._xferv_r2i = self._tile_query(_vq1, B, R, G, rq, self.d_v)
                self._xferv_i2r = self._tile_query(_vq2, B, R, G, rq, self.d_v)
                if self.keep_attn_maps:      # 诊断：另外拆出 a@V
                    self._xfera_r2i = self._tile_query(_at1, B, R, G, rq, self.d_v)
                    self._xfera_i2r = self._tile_query(_at2, B, R, G, rq, self.d_v)

            # ---- 纯几何位移：注意力对【居中】格坐标的期望 ----
            d1 = torch.stack([a1m @ gcx, a1m @ gcy], -1)
            d2 = torch.stack([a2m @ gcx, a2m @ gcy], -1)
            Dp = 0.5 * (d1 - d2)

            # ---- 逐 query 可信度（detach）----
            with torch.no_grad():
                a1d, a2d = a1m.detach(), a2m.detach()
                if self.keep_attn_maps:
                    # ★ 保留【最后一轮】的原始注意力 a：[B, R, Q, ST]
                    #   （每区 Q=64 个 query、ST=rp*rp 个 key；只给诊断用）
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
            # ★ 除以放大倍率：读数在放大后的坐标系里，换回【原始格】
            r_j = (0.5 * ((wb.unsqueeze(-1) * d1).sum(1) - (wb.unsqueeze(-1) * d2).sum(1))
                   / lam.unsqueeze(-1) * ok).reshape(B, R, 2) / mag

            # ---- 跨区域两级鲁棒共识（无权重 median/MAD）----
            med = r_j.median(dim=1).values
            devr = (r_j - med.unsqueeze(1)).abs().sum(-1)
            madr = devr.median(dim=1).values
            keep = (devr <= madr.unsqueeze(1) * self.filter_k + 1e-3).float()
            wr_ = conf.reshape(B, R) * keep
            sw = wr_.sum(1, keepdim=True)
            r_t = (r_j * wr_.unsqueeze(-1)).sum(1) / sw.clamp_min(1e-6)
            r_t = torch.where(sw > 1e-6, r_t, med)

            # ---- 输出 = 累计最优总估计（原始格；内含"按位移重置监督"）----
            out_cells = cum_k + r_t
            disp_norm.append(self._norm_from_cells(out_cells))
            region_norm.append(self._norm_from_cells(cum_k.unsqueeze(1) + r_j))
            _om = self._region_obj_mask(cum_k, S, G, rp)
            if _om is not None:
                self._region_obj_mask_list.append(_om)

            # ---- 逐轮记录 ----
            self._shift_keep = keep
            self._shift_conf = conf.reshape(B, R)
            self._region_agree = (wb * inl).sum(-1).reshape(B, R)
            self._region_lam = lam.reshape(B, R)
            self._sharp_lam1 = lam1.reshape(B, R)
            self._sharp_lam2 = lam2.reshape(B, R)
            self._shift_regions = out_cells.unsqueeze(1) + (r_j - r_t.unsqueeze(1))
            _regions_all.append(self._shift_regions.clone())     # ★ 逐轮留痕（注入取轮次用）
            _conf_all.append(self._shift_conf.clone())
            self._disp_cells = out_cells
            self._resid_cells = r_t
            crop_all.append(cum_k.clone())
            resid_all.append(r_t.clone())          # 本轮残差读数（原始格，放大倍率已除掉）

            # ---- 逐 token 诊断图（列质量）----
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

            # ---- 累计裁剪 → 下一轮（整数格；上限保住 L ≥ 2×rp）----
            if t < self.rounds - 1:
                k_int = (self.crop_max * torch.tanh(r_t / self.crop_max)).detach().round()
                lim = float(max(S - 2 * rp, 1))
                k_int = torch.stack([(cum_k[:, 0] + k_int[:, 0]).clamp(-lim, lim) - cum_k[:, 0],
                                     (cum_k[:, 1] + k_int[:, 1]).clamp(-lim, lim) - cum_k[:, 1]], -1)
                cum_k = cum_k + k_int

        # ---- 汇总（形状与旧接口保持兼容，供工具/日志读）----
        self._disp_norm_all = torch.stack(disp_norm, -1)               # [B,2,T] 归一化
        self._shift_regions_all, self._shift_conf_all = _regions_all, _conf_all   # ★ 逐轮区域量
        self._region_norm_list = region_norm                           # list[[B,R_t,2]]
        self._crop_acc_all = torch.stack(crop_all, -1)                 # [B,2,T] 每轮前已应用的累计裁剪
        self._resid_all = torch.stack(resid_all, -1)                   # [B,2,T] 逐轮残差（原始格）
        self._win_L_all = torch.tensor(L_all, device=dev)              # [T] 每轮窗长
        self._mag_all = torch.tensor(mag_all, device=dev)              # [T] 每轮放大倍率 S/L
        self._disp_cells_all = torch.stack(
            [self._cells_from_norm(n) for n in disp_norm], -1)         # [B,2,T] 反算回格
        # 兼容旧名字
        self._shift_disp_all = self._disp_cells_all
        self._shift_disp_cells = self._disp_cells_all[..., -1]
        self._shift_disp_px = self._shift_disp_cells * self.stride
        self._misalign_out = disp_norm[-1]
        return disp_norm[-1]                                           # [B,2] ∈ [0,1]

    # ============================ 对外接口 ============================
    @property
    def logit_gain(self):
        """兼容别名（只读）：直接乘在 q 上的温度本身（旧模块是 exp(logit_gain)）。"""
        return self.attn_gain

    @property
    def align_info(self):
        return {'disp_norm': self._misalign_out,          # 归一化输出 [B,2] ∈ [0,1]
                'disp_cells': self._shift_disp_cells, 'disp_px': self._shift_disp_px,
                'disp_cells_all': self._disp_cells_all, 'disp_norm_all': self._disp_norm_all,
                'crop_acc': self._crop_acc_all,           # 每轮前已应用的累计裁剪
                'resid_cells_all': self._resid_all,       # [B,2,T] 逐轮残差读数（原始格）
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
        """外部换算用：[0,1] → 格。"""
        return self._cells_from_norm(n)
