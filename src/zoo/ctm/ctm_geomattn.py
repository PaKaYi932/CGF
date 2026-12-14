# -*- coding: utf-8 -*-
"""CrossModalGeomAttn —— 跨模态【纯几何注意力位移估计】

与 ctm_aligner.py（旧同步表征版，保留未动）/ ctm_shiftnet.py（单 q 峰位版，保留未动）的区别：

  1. **不再用单 q、不再用响应峰位**。每个区域算【完整的双向跨模态注意力矩阵】：
        A1[p,q] = softmax_q( <q^rgb_p , k^ir_q> / sqrt(d_k) )     # RGB 每个 token 当 query 去读 IR
        A2[p,q] = softmax_q( <q^ir_p  , k^rgb_q> / sqrt(d_k) )    # IR  每个 token 当 query 去读 RGB
     两个模态【各出一组 query】互相读（A 的答案）。

  2. **纯几何读数**（B 的答案）：位移 = 注意力对【对方 token 格坐标】的期望。
     先让 key 坐标居中（g_c(q) = g(q) − mean_q g(q)），于是
        d_p = Σ_q A[p,q] · g_c(q)          # 每个 query 的位移估计（格），线性于 A
        d_dir = Σ_p w_p d_p / Σ_p w_p      # 区域内按"可信度"加权平均
     均匀注意力 ⇒ d ≡ 0（不管 query 怎么抽样），退化解是"输出 0"，不会乱跳。
     关键：∂d_p/∂A[p,q] = g_c(q)，量级 O(rp)=16，是**线性**通路；
     旧版梯度要穿 softmax 再穿若干层（≈1/L=1/1600），这才是旧机制训练不动的根因。

  3. **两个方向天然反号**：warp 后 d1 ≈ d − s、d2 ≈ s − d，
        r_t = (d1 − d2)/2 = d − s_t ，  s_{t+1} = s_t + r_t
     是残差式不动点迭代（单轮只收敛 λ 也能在 T 轮里攒起来），
     并且 |d1 + d2| 就是白送的一致性置信度。

  4. **两个必须处理的退化**（不处理就是"预测恒 0 / 恒 0.21 格"）：
     (a) 温度收缩：A = (1−λ)U + λP ⇒ 读数被压成 λ·Δ。用纯几何的锐度归一化修：
             sharp_p = (S·Σ_q A² − 1)/(S−1) ∈ [0,1]（0=均匀，1=one-hot）
             λ_dir = Σ_p w̄_p sharp_p ，d_dir /= clamp(λ_dir, sharp_floor, 1)
     (b) 背景 token 拖零（区域比物体大 ⇒ 区域内大半是天空/路面）：
         不用等权平均，用 w_p = sharp1_p · sharp2_p · agree_p 加权。

  5. **分区域逻辑保留**：region_px=128 @stride8 → 16×16=256 key/区域，G=5 共 25 区，
     每区各自出自己的位移；warp 后进入下一轮。

  6. **汇总（C 的答案）**：最后对 25 个区域做两级鲁棒共识，输出整图唯一 (dx,dy)：
     区域中心/尺度用【无权重】median / MAD（加权中位数会被最高置信区域主导 ⇒ MAD 塌缩 ⇒
     内点集反过来，这是旧实现的 bug），置信度只用于最后的加权平均。
     "大多数区域能对齐 ⇒ 整体能对齐" 就落实在 keep 掩码 + 兜底中位数上。

  7. **没有预测头**：6 类 logits 由 d_final 解析阈值化得到（纯几何），
     CE 只是回归损失的良态重参数化，与 engine/criterion 的现有接口完全兼容。
     没有 V（纯几何读数用不到 value），没有辅助检测头。

对外属性/接口与 ctm_shiftnet.py **完全一致**，因此 hybrid_encoder / rtdetr / criterion /
det_engine / tools 一律不用改：
    iterations, stride, pe_scale, keep_attn_maps, align_info,
    ★ forward 返回 [B,2] = (dx, dy)，单位=像素
    _attn_map_ir, _attn_map_rgb, _attn_maps_ir_all, _attn_maps_rgb_all,
    _attn_rgb_all, _attn_ir_all, _shift_disp_cells, _shift_disp_px, _shift_disp_all,
    _shift_regions, _shift_conf, _shift_keep
新增诊断（供 tools / 验收脚本）：
    _flow_d1, _flow_d2, _flow_w, _region_agree, _sharp_lam1, _sharp_lam2, _resid_all, _S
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
                 heads=8,                 # 保留（实际为单头几何读数，不使用多头）
                 dropout=0.0,
                 rounds=4,                # 迭代轮数：预测位移 → warp → 下一轮
                 region_px=128,           # 区域边长（像素）；128 @stride8 = 16×16 格
                 stride=8,                # 特征层 stride（格 → 像素）
                 pe='custom-rotational',
                 d_k=64,                  # q/k 投影维度（低秩；V 不存在）
                 q_stride=2,              # query 抽样步长（必须整除 rp，保证 query 网格对称）
                 logit_gain=2.0,          # 注意力温度（乘在 LayerNorm 后的 q 上）
                 filter_k=2.5,            # 跨区域离群过滤：偏差 > k·MAD 丢
                 max_step=20.0,           # 单轮残差软上限（格）：只是数值保险，不是先验。
                                         # 训练位移 ≤3 格 ⇒ tanh 衰减 ≤1.5%（≈0.36px），透明；
                                         # ★ 必须 tanh 软截断而不是 clamp：硬 clamp 在被截断处梯度恰为 0，
                                         #   若所有区域都被截断，loss→模块的梯度整体为 0，模块永久锁死
                                         #   （实测未训练时末轮 |r| 最大正好顶到上限，说明截断经常触发）。
                 lam_floor=0.5,           # λ 反收缩的下限：λ 估计不可靠时不放大噪声（见下）
                 dense_sigma=1.0,         # 稠密对应监督的高斯目标宽度（格）
                 **kwargs):               # 容忍旧 yml 里遗留的 q_scope/q_win/conf_temp 等
        super().__init__()
        self.in_channels = in_channels
        self.d_input = d_input
        self.heads = heads
        self.rounds = int(rounds)
        self.iterations = int(rounds)          # 兼容旧接口（工具会打印 iterations）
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
        # 调试钩子：注入已知注意力 (a1,a2)[M,Q,S] 用于验收"读数几何"是否正确
        # （把未知量从"注意力学得好不好"里摘出去，单独验线性代数/符号/汇总）
        self._force_attn = None

        # ---- 每个模态【自己的】q / k 投影（不共享）；没有 V ----
        # ★ 用显式 nn.Linear(d_input, d_k) 而不是 nn.LazyLinear：
        #   LazyLinear 在第一次 forward 之前是 UninitializedParameter（numel=0），
        #   而优化器是在 forward 之前就按 model.parameters() 建好的 ⇒
        #   AdamW 的 state 会按 size-0 建出来，materialize 之后就废了；
        #   state_dict 也会跟着错位。d_input 本来就有，没必要 lazy。
        self.q_rgb_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.k_rgb_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.q_ir_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))
        self.k_ir_proj = nn.Sequential(nn.Linear(d_input, self.d_k), nn.LayerNorm(self.d_k))

        # ---- 位置编码：只有加了坐标码，内容相同的 token 才可区分，
        #      否则局部内容（"孔径问题"）会让对应点完全不唯一。两模态共用同一坐标码。----
        self.pe = CustomRotationalEmbedding(in_channels) if pe == 'custom-rotational' else None
        self.pe_scale = nn.Parameter(torch.tensor(1.0))

        # ---- 注意力温度 ----
        # LayerNorm 之后 <q,k>/sqrt(d_k) 的 std ≈ 1，softmax 在 S=256 个 key 上几乎均匀
        # （锐度 λ≈0.007），读数被压成 0.007·Δ ⇒ 逐轮几乎不动。
        # 取 std ≈ 2 时 λ≈0.3，既有足够锐度又没饱和，故 init = 2.0。
        # ★ 参数名故意叫 attn_gain 而不是 logit_gain：旧模块（ctm_aligner/ctm_shiftnet）
        #   也有一个标量 logit_gain，但语义是 exp(logit_gain)。同名同形状 ⇒ 加载旧 ckpt 时
        #   会被静默覆盖、语义错位（实测旧 ckpt 里 exp(·)=144.5，直接把温度拉到 5 倍）。
        self.attn_gain = nn.Parameter(torch.tensor(float(logit_gain)))

    # ============================ 工具 ============================
    def _add_pe(self, f):
        """把坐标码加到特征图上（能量对齐到内容，避免坐标码淹没内容）。"""
        if self.pe is None:
            return f
        pe = self.pe(f)
        if pe.shape[-2:] != f.shape[-2:]:
            pe = F.interpolate(pe, size=f.shape[-2:], mode='bilinear', align_corners=False)
        pe = pe / (pe.pow(2).mean().sqrt() + 1e-6) * (f.pow(2).mean().sqrt() + 1e-6)
        return f + self.pe_scale * pe

    @staticmethod
    def _to_tokens(x, G, rp):
        """[B,C,Hc,Wc] → [B, G*G, rp*rp, C]（区域索引 = 行*G + 列，区域内行主序）。"""
        B, C, Hc, Wc = x.shape
        t = x.reshape(B, C, G, rp, G, rp).permute(0, 2, 4, 3, 5, 1)     # [B,G,G,rp,rp,C]
        return t.reshape(B, G * G, rp * rp, C)

    @staticmethod
    def _warp(kv, shift, rp):
        """平移 token 内容：output[u] = input[u − shift]（逐区域 grid_sample，边界 border）。
        坐标系用【格中心】：格 i 的中心 = i + 0.5，归一化到 [-1,1]。
        kv: [M, rp*rp, d]，shift: [M,2]（格）→ [M, rp*rp, d]。"""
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

    # ============================ 前向 ============================
    def forward(self, f_rgb, f_ir, gt_shift=None):
        """gt_shift: [B,2] 带符号真值位移（格），训练时由 rtdetr 的合成错位给出；
        给了就额外算一个【稠密对应】CE（存到 self._dense_loss），不给则跳过。"""
        B, C, H, W = f_rgb.shape
        dev = f_rgb.device
        # ---- 区域网格：region_px / stride → rp 格；G 取整（多余像素裁掉，两模态同裁）----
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

        # ---- token + 投影（warp 在【投影空间】做：线性投影与插值可交换，且省 4 倍算力）----
        tk_r = self._to_tokens(self._add_pe(f_rgb[:, :, :Hc, :Wc]), G, rp).reshape(B * R, S, -1)
        tk_i = self._to_tokens(self._add_pe(f_ir[:, :, :Hc, :Wc]), G, rp).reshape(B * R, S, -1)
        q_rgb = self.q_rgb_proj(tk_r)                                   # [B*R,S,dk]
        k_rgb = self.k_rgb_proj(tk_r)
        q_ir = self.q_ir_proj(tk_i)
        k_ir = self.k_ir_proj(tk_i)

        # ---- key 的【居中】格坐标（行主序），均匀注意力 ⇒ 读数恒 0 ----
        h = torch.arange(rp, device=dev, dtype=torch.float32) + 0.5   # 格中心
        gbar = h.mean()                                               # = rp/2
        gc = h - gbar
        gcx = gc.repeat(rp)                     # 列坐标
        gcy = gc.repeat_interleave(rp)          # 行坐标
        # query 自身在 key 坐标系里的居中位置向量 (p − ḡ)：用于精确估计收缩系数 λ
        qsub = torch.as_tensor(qs, device=dev, dtype=torch.float32) + 0.5 - gbar
        pv = torch.stack([qsub.repeat(rq), qsub.repeat_interleave(rq)], -1)     # [Q,2]
        pv2 = (pv * pv).sum(-1)                                                 # [Q]
        scale = self.d_k ** -0.5

        # ---- 缓冲 ----
        # ★ 位移相关的量必须用【逐轮 append + torch.stack】组装，不能 torch.zeros 预分配后切片赋值：
        #   对 requires_grad=False 的叶子做 in-place 写入不会建图，梯度会在这一步断掉
        #   （那样 loss_ctm_disp/loss_ctm_disp_region 依旧得不到梯度，等于没修）。
        #   注意力图是 detach 出来的诊断量，用预分配数组无所谓。
        self._attn_rgb_all = torch.zeros(B, Hc * Wc, self.rounds, device=dev)
        self._attn_ir_all = torch.zeros(B, Hc * Wc, self.rounds, device=dev)
        self._attn_maps_ir_all, self._attn_maps_rgb_all = [], []
        _L_shift, _L_conf, _L_resid, _L_disp = [], [], [], []
        _L_s1, _L_s2, _L_lam = [], [], []
        self._region_agree = torch.zeros(B, R, device=dev)
        self._shift_keep = torch.ones(B, R, device=dev)

        gain = self.attn_gain.clamp(min=0.05)
        shift = torch.zeros(B * R, 2, device=dev)       # 累计位移（格）
        ce_list = []
        for t in range(self.rounds):
            # ---- 反馈：把 RGB 的 q/k 按当前累计位移平移（output[u] = in[u − shift]）----
            kr = self._warp(k_rgb, shift, rp)
            qr = self._warp(q_rgb, shift, rp)
            # ---- query 抽样（两个方向用【同一批】格点，才能逐点比一致性）----
            qr_s = qr.reshape(B * R, rp, rp, self.d_k)[:, idx][:, :, idx].reshape(B * R, Q, -1)
            qi_s = q_ir.reshape(B * R, rp, rp, self.d_k)[:, idx][:, :, idx].reshape(B * R, Q, -1)
            # ---- 双向完整注意力矩阵 ----
            l1 = ((qr_s * gain) @ k_ir.transpose(1, 2)) * scale          # [M,Q,S] logits
            l2 = ((qi_s * gain) @ kr.transpose(1, 2)) * scale
            a1 = torch.softmax(l1, dim=-1)
            a2 = torch.softmax(l2, dim=-1)
            if self._force_attn is not None:                    # 验收/调试：注入已知注意力
                a1, a2 = self._force_attn
            # ---- 稠密对应监督（可选，只在给了真值位移且处于训练态时算）----
            if gt_shift is not None and self.training and self.dense_sigma > 0.0:
                _res = gt_shift.reshape(B, 1, 2) - shift.reshape(B, R, 2)     # [B,R,2] 本轮残差
                # dir1：RGB query 读 IR，对应点在 query + 残差；dir2：IR query 读 RGB，对应点在 query − 残差
                _t1 = self._dense_target(_res, rp, qs).reshape(-1, Q, S)
                _t2 = self._dense_target(-_res, rp, qs).reshape(-1, Q, S)
                _ce = 0.5 * (-(_t1 * torch.log_softmax(l1, -1)).sum(-1).mean()
                             - (_t2 * torch.log_softmax(l2, -1)).sum(-1).mean())
                ce_list.append(_ce)
            # ---- 纯几何位移：注意力对【居中】格坐标的期望 ----
            # 居中坐标下 d_p = λ_p·(p + Δ − ḡ)（Δ = 本轮残差 d − s），
            # 位置项 p − ḡ 在 d1 − d2 里【自动消掉】，于是
            #     D_p = (d1_p − d2_p)/2 = λ_p·Δ
            # 就是"每个 query 自己给出的位移估计"。注意 d1+d2 = 2λ(p−ḡ) 只含位置项，
            # 所以【不能】用 |d1+d2| 当跨方向一致性判据（那是旧版错误的直觉）。
            d1 = torch.stack([a1 @ gcx, a1 @ gcy], -1)                  # [M,Q,2]
            d2 = torch.stack([a2 @ gcx, a2 @ gcy], -1)
            Dp = 0.5 * (d1 - d2)                                        # [M,Q,2]

            # ---- 逐 query 可信度（全部 detach：权重是鲁棒统计量，梯度只走 Dp）----
            with torch.no_grad():
                a1d, a2d = a1.detach(), a2.detach()
                sh1 = ((S * a1d.pow(2).sum(-1)) - 1.0) / (S - 1.0)      # 锐度: 0=均匀 1=one-hot
                sh2 = ((S * a2d.pow(2).sum(-1)) - 1.0) / (S - 1.0)
                sh1, sh2 = sh1.clamp(0.0, 1.0), sh2.clamp(0.0, 1.0)
                # 跨 query 共识：整体位移 ⇒ 所有 query 的 D_p 应当一致。
                # 偏离中位数的 query（纹理退化 / 对应点越界被边界截断）软降权。
                # 这一项同时顶掉了"越界 query 造成的位置偏置"：越界 query 必然离群。
                Dd = Dp.detach()
                medx = Dd[..., 0].median(dim=-1, keepdim=True).values
                medy = Dd[..., 1].median(dim=-1, keepdim=True).values
                dev = (Dd[..., 0] - medx).abs() + (Dd[..., 1] - medy).abs()
                mad = dev.median(dim=-1, keepdim=True).values
                inl = 1.0 / (1.0 + (dev / (mad + 1e-3)).pow(2))         # 软内点权重 ∈(0,1]
                w = sh1 * sh2 * inl                                     # [M,Q]
                den = w.sum(-1, keepdim=True)
                wb = w / (den + 1e-6)                                   # 归一化 ⇒ 只比相对可信度
                conf = w.mean(-1)                                       # [M] 区域置信度 ∈[0,1]
                ok = (den[:, 0] > 1e-6).float().unsqueeze(-1)           # [M,1]
                lam1 = (wb * sh1).sum(-1)                               # 加权平均锐度（诊断）
                lam2 = (wb * sh2).sum(-1)
                # ---- 收缩系数 λ 的【精确】估计（纯几何，无任何启发式）----
                # 位置项 d1+d2 = 2λ(p−ḡ) 落在【已知方向】(p−ḡ) 上 ⇒ 加权最小二乘直接解出
                #   λ = Σ w <d1+d2, p−ḡ> / (2 Σ w |p−ḡ|²)
                # 边界截断/退化的 query 锐度≈0 ⇒ w≈0 自动出局，不污染 λ 估计。
                # 得到 λ 后 D/λ 就【完全抵消】收缩（旧做法靠 sqrt(锐度) 猜 λ，会过冲）。
                num = (w * ((d1.detach() + d2.detach()) * pv).sum(-1)).sum(-1)
                dlam = 2.0 * (w * pv2).sum(-1)
                lam = torch.where(dlam > 1e-6, num / dlam.clamp(min=1e-6),
                                  torch.ones_like(num))
                lam = lam.clamp(self.lam_floor, 1.0)   # 下界防过冲/防放大噪声，见构造函数注释
            # ---- 区域残差 = 逐 query 估计的加权平均，再按 λ 反收缩 ----
            # λ<1 时残差迭代 s←s+λ(d−s) 单调收敛无偏；这里抵消掉 λ 让首轮就接近真值。
            # λ 的下界（lam_floor，默认 0.5 ⇒ 最多反收缩 2 倍）：注意力还没学会时 λ 估计不可靠，
            # 此时 raw 读数本身也很小，硬除以一个小 λ 只会把噪声放大（实测锐度 0.019 ⇒ λ≈0.14，
            # 若按 λ 反收缩 5 倍，初始化误差会从 11px 劣化到 21px）。宁可欠冲（迭代会补）。
            r = 0.5 * ((wb.unsqueeze(-1) * d1).sum(1) - (wb.unsqueeze(-1) * d2).sum(1))
            r = r / lam.unsqueeze(-1) * ok
            if self.max_step > 0:                                   # 垃圾保护（正常永不触发），
                r = self.max_step * torch.tanh(r / self.max_step)    # 软截断，梯度处处非 0
            shift = shift + r                                           # 残差式累计
            shift_v = shift.reshape(B, R, 2)
            conf_v = conf.reshape(B, R)

            # ---- 逐轮记录（append，最后 stack；见"缓冲"处注释）----
            _L_shift.append(shift_v)
            _L_conf.append(conf_v)
            _L_resid.append(r.reshape(B, R, 2))
            _L_s1.append(lam1.reshape(B, R))
            _L_s2.append(lam2.reshape(B, R))
            _L_lam.append(lam.reshape(B, R))
            if t == self.rounds - 1:
                self._region_agree = (wb * inl).sum(-1).reshape(B, R)   # 加权内点比例（诊断）
                self._flow_w = w.reshape(B, R, Q)
                self._flow_d1 = d1.reshape(B, R, Q, 2)
                self._flow_d2 = d2.reshape(B, R, Q, 2)

            # ---- 跨区域两级鲁棒共识：中心/尺度用【无权重】median/MAD ----
            med = shift_v.median(dim=1).values                          # [B,2]
            devr = (shift_v - med.unsqueeze(1)).abs().sum(-1)           # [B,R]
            mad = devr.median(dim=1).values                             # [B]
            keep = (devr <= mad.unsqueeze(1) * self.filter_k + 1e-3).float()
            wr = conf_v * keep
            sw = wr.sum(1, keepdim=True)
            d_fin = (shift_v * wr.unsqueeze(-1)).sum(1) / sw.clamp_min(1e-6)
            # 没有多数区域成立时（注意力全散 / 全被过滤）兜底用中位数
            d_fin = torch.where(sw > 1e-6, d_fin, med)
            _L_disp.append(d_fin)
            self._shift_keep = keep

            # ---- 诊断图：置信度加权的【列质量】（每个 token 被对方读到的质量）----
            with torch.no_grad():
                col1 = (wb.unsqueeze(-1) * a1d).sum(1)                  # [M,S] IR  token 被读
                col2 = (wb.unsqueeze(-1) * a2d).sum(1)                  # [M,S] RGB token 被读

            def _asm(col):
                return col.reshape(B, G, G, rp, rp).permute(0, 1, 3, 2, 4).reshape(B, 1, Hc, Wc)

            self._attn_map_ir = _asm(col1)
            self._attn_map_rgb = _asm(col2)
            self._attn_rgb_all[..., t] = col1.reshape(B, Hc * Wc)
            self._attn_ir_all[..., t] = col2.reshape(B, Hc * Wc)
            if self.keep_attn_maps:
                self._attn_maps_ir_all.append(self._attn_map_ir)
                self._attn_maps_rgb_all.append(self._attn_map_rgb)

        # ---- 输出（与旧模块完全同形/同义）----
        self._dense_loss = torch.stack(ce_list).mean() if ce_list else None
        self._shift_disp_all = torch.stack(_L_disp, -1)                 # [B,2,T]
        self._shift_regions = torch.stack(_L_shift, 2)                  # [B,R,T,2]
        self._shift_conf = torch.stack(_L_conf, 1)                      # [B,R,T]
        self._resid_all = torch.stack(_L_resid, 2)                      # [B,R,T,2]
        # 诊断量只留末轮（且本来就 detach）
        self._region_lam = _L_lam[-1].detach()
        self._sharp_lam1 = _L_s1[-1].detach()
        self._sharp_lam2 = _L_s2[-1].detach()
        self._shift_disp_cells = self._shift_disp_all[..., -1]          # [B,2] 最终总位移（格）
        self._shift_disp_px = self._shift_disp_cells * self.stride      # [B,2] 像素 (dx,dy)
        # ★ 模块的输出就是这两个偏移（单位=像素，符号=把 RGB 搬到与 IR 对齐所需的偏移）
        return self._shift_disp_px

    # ============================ 对外接口 ============================
    @property
    def logit_gain(self):
        """兼容别名（只读）。注意语义与旧模块【不同】：旧模块是 exp(logit_gain)，
        这里是直接乘在 q 上的温度本身。刻意不做成 Parameter/不留同名 state_dict 键，
        避免旧 ckpt 静默覆盖（见构造函数注释）。"""
        return self.attn_gain

    @property
    def align_info(self):
        """对齐信息（最后一步）：注意力列质量图、逐区域位移/置信度/一致性、过滤掩码、最终位移。"""
        return {'attn_rgb': self._attn_rgb_all[..., -1], 'attn_ir': self._attn_ir_all[..., -1],
                'attn_rgb_all': self._attn_rgb_all, 'attn_ir_all': self._attn_ir_all,
                'disp_cells': self._shift_disp_cells, 'disp_px': self._shift_disp_px,
                'disp_regions': self._shift_regions[..., -1, :], 'conf': self._shift_conf[..., -1],
                'keep': self._shift_keep, 'disp_all': self._shift_disp_all,
                'resid_all': self._resid_all, 'region_agree': self._region_agree,
                'lam': self._region_lam, 'sharp1': self._sharp_lam1, 'sharp2': self._sharp_lam2}