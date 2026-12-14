# -*- coding: utf-8 -*-
"""对齐信息注入：融合级可靠性门控（①） + 全局 FiLM（②）。

★ 本机制【取代】此前的 1×1 卷积注入，也【取代】v1 的"空间门控混合 warp 前后特征"。
  对齐信息只经 (a) 融合级可靠性门控 r、(b) 全局 FiLM 的 γ/β 进入网络。

★ 为什么不再混合 x_raw / x_aligned（方案 A）
  旧写法 x = (1-g)·f1 + g·Samp(f1, d)，两个操作数是【同一模态、同一张量】的两次采样，
  不构成"两个独立测量"，g 在数学上等于"执行百分之几的位移"：
    · 小位移一阶展开 x = f1 − g·(d·∇f1) ⇒ 位移被悄悄缩放到 g·d，而位移损失监督的仍是 d；
    · 有限位移下等价于沿位移方向的运动模糊，|H|² = 1 − 4g(1-g)sin²(ωd/2)；
      g=0.5、|d|=1 格时 Nyquist 分量被完全抵消 ⇒ C3（小目标层）的高频被吃掉；
    · 边界 zeros 填充时"无数据(0)"被混进来 ⇒ 亮度为 1−g 的暗带，不是"部分可信"；
    · ∂x/∂g = Samp(f1,d) − f1 ∝ |d| ⇒ d≈0 处门控零梯度；且 g 能读到 dx,dy，
      可以学成"|d| 大处关掉对齐"，与置信门控语义相反，而损失不阻止。
  现在的分工：
    · 几何【只做硬 warp】：x1 = Samp(f1, d)，上报位移 = 实际执行的位移；
    · 门控【只作用于特征幅值】：r 乘在已对齐的 RGB 特征上，完全不接触位移。

  ① 融合级可靠性门控（方案 A；只在"该层真的做了 warp"的 RGB 支路建）
       r = sigmoid(Conv3x3(可靠性条件图)) ∈ (0,1)^{1×S×S}
       x1 ← r ⊙ FiLM(Samp(f1, d))            # 随后与 f0 在 FPN/PAN 的 concat 处融合
     · 语义 = "此处 RGB 证据有多可信"：在两个【独立测量】(RGB 证据 / IR 证据)之间分配信任，
       而不是在两次采样之间插值；不改变任何几何量，因此没有 ghosting、没有边界半透明。
     · 输入只取可靠性量（agree / lam / lam1 / lam2），看不到 dx,dy ⇒ 无法退化成"取消对齐"。
     · 初始化 bias=4.0 ⇒ r≈0.982（起始≈把 RGB 证据完整送进融合，不打断检测路径）。
     · ctm_use_gate=False ⇒ 不建门控参数、r 恒为 1（纯硬对齐 + FiLM），
       与改造前 ctm_use_gate=False 的行为【逐位一致】，可直接续训/对照。
  ② 全局 FiLM（光照/不确定性调制范式，条件换成"对齐状态"）
       z = [mean,std](选中通道) ⊕ [lam1-lam2 方向不对称, |d|峰值]
       (γ,β) = MLP(z)；x ← γ⊙x + β                  # 逐样本、逐通道
       输出层 ~N(0,1e-3)、bias=0 ⇒ 起始 γ≈1、β≈0（≈恒等，接入不打断检测路径）
     · ctm_use_film=False ⇒ 不建 FiLM 参数、x 原样返回（可单关 FiLM 而保留门控 r）。

★ 信号消融开关（ctm_mod_signals）：
  逐区域条件共有 6 个量，可用 ctm_mod_signals 只选其中一部分送进网络。
    · 默认（None）= 全部 6 个：dx, dy, lam1, lam2, agree, lam
    · ['dx', 'dy'] = 只保留几何位移（消融第一组）
    · []           = 不送任何对齐信息（FiLM 恒等、无门控 = 纯硬 warp）
  门控可见通道 = 选中信号 ∩ RELIABILITY_SIGNALS（几何位移 dx,dy 永远不进门的输入）；
  两者无交集时门控自动不建（例如 ctm_mod_signals=['dx','dy']），此时等效于"无门控硬对齐"。
  通道顺序恒为 SIGNAL_ORDER 的子序列，因此不同消融组里同名量的通道位置一致。

  条件（逐区域，来自 CrossModalCropAlign.align_info，全部 detach）
    · dx/Dmax, dy/Dmax  位移（几何量，归一化）
    · lam1 / lam2       双向方向置信（RGB→IR / IR→RGB 的注意力锐度，O(1)）
    · agree             内点一致度 Σ wb·inl
    · lam               几何读数收缩系数 ∈ [floor, 1]
"""

# STATUS: PAPER — built by EfficientFusionEncoder when alignment is enabled.
# ---------------------------------------------------------------------------
# How the alignment result is injected into the network: a fusion-level reliability gate and
# a global FiLM. The gate only rescales the magnitude of the already-warped RGB features, so
# it never changes the geometry; the FiLM modulates channels from the same reliability signals.
# ---------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

# 规范顺序：所有消融组都按这个顺序取子集，保证同名量通道位置不变
SIGNAL_ORDER = ('dx', 'dy', 'lam1', 'lam2', 'agree', 'lam')
COND_CH = len(SIGNAL_ORDER)          # 全量通道数（兼容旧引用）
VEC_DIM = 2 * COND_CH + 2            # 全量 FiLM 条件维度（兼容旧引用）
# ★ 门控允许看见的通道：只保留"可靠性"量，几何位移（dx,dy）排除在外。
#   理由：门控一旦能读到位移，就能学成"位移大处关掉对齐"，与"证据可信度"语义相反，
#   而且与位移回归损失互相抵消（g 与 d 不可辨识）。
RELIABILITY_SIGNALS = ('lam1', 'lam2', 'agree', 'lam')


def normalize_signals(signals):
    """把配置里的信号子集规范成 SIGNAL_ORDER 的子序列（去重、固定顺序）。

    signals: None | str | list/tuple
        None            -> 全量 6 个
        'dx,dy' / 'dx dy' -> ['dx', 'dy']
        []              -> 空（不送任何对齐信息）
    """
    if signals is None:
        return tuple(SIGNAL_ORDER)
    if isinstance(signals, str):
        s = signals.replace(',', ' ').replace(';', ' ')
        signals = [v for v in s.split() if v]
    if not isinstance(signals, (list, tuple)):
        raise TypeError('ctm_mod_signals 必须是 str/list/tuple/None，收到 %r' % (signals,))
    chosen = set()
    for v in signals:
        k = str(v).strip().lower()
        if k in ('lambda', 'λ'):
            k = 'lam'
        elif k in ('lambda1', 'λ1'):
            k = 'lam1'
        elif k in ('lambda2', 'λ2'):
            k = 'lam2'
        if k not in SIGNAL_ORDER:
            raise ValueError('未知对齐信号 %r；可选 %s' % (v, list(SIGNAL_ORDER)))
        chosen.add(k)
    return tuple(k for k in SIGNAL_ORDER if k in chosen)


def build_cond_maps(cond, signals, R, size, ratio=1.0, dmax=3.5):
    """把选中的逐区域条件上采样成本层分辨率（双线性，软过渡）⇒ [B,C,S,S]。

    cond: dict，至少含 'dxdy' [B,R,2]；按 signals 取 'lam1'/'lam2'/'agree'/'lam'。
    FiLM 与门控共用本函数，保证两者看到的是同一份条件图（口径一致）。
    """
    d = cond['dxdy']
    B, R = int(d.shape[0]), int(d.shape[1])
    G = int(round(R ** 0.5))
    if G * G != R:
        raise ValueError('区域数 R=%d 不是完全平方数，无法还原成 G×G 网格' % R)
    size = int(size)
    signals = tuple(signals)
    if not signals:
        return d.new_zeros(B, 0, size, size)

    # ★ 与旧实现保持完全相同的运算顺序：先乘 ratio、再双线性上采样、最后除 dmax。
    #   这样 ctm_mod_signals=全量 时与改造前【逐位一致】（torch.equal=True）；
    #   若改成"插值后乘 ratio/dmax"，数学上等价，但 float 舍入会差 ~1e-7。
    d2 = d.reshape(B, G, G, 2).permute(0, 3, 1, 2).contiguous() * float(ratio)
    chans = []
    for name in signals:
        if name == 'dx':
            t = F.interpolate(d2[:, 0:1], size=(size, size), mode='bilinear',
                              align_corners=False) / float(dmax)
        elif name == 'dy':
            t = F.interpolate(d2[:, 1:2], size=(size, size), mode='bilinear',
                              align_corners=False) / float(dmax)
        else:
            t = F.interpolate(cond[name].reshape(B, 1, G, G), size=(size, size),
                              mode='bilinear', align_corners=False)
        chans.append(t)
    return torch.cat(chans, dim=1)


class AlignModulateNet(nn.Module):
    """全局 FiLM：对齐状态 → 逐样本、逐通道的 (γ, β)。

    ★ 只做 FiLM，不再混合特征（几何对齐由调用方硬 warp 完成）。
    """

    def __init__(self, dim, dmax=3.5, hid=64, signals=None, use_film=True):
        super().__init__()
        self.dim = int(dim)
        self.dmax = float(max(dmax, 1e-6))
        self.signals = normalize_signals(signals)
        self.cond_ch = len(self.signals)
        self.has_dir = ('lam1' in self.signals and 'lam2' in self.signals)
        self.has_disp = ('dx' in self.signals and 'dy' in self.signals)
        # 条件向量 = [mean,std]×通道 + 方向不对称(可选) + 位移峰值(可选)
        self.vec_dim = 2 * self.cond_ch + int(self.has_dir) + int(self.has_disp)

        # 全局 FiLM（无信号 或 ctm_use_film=False 时整条 FiLM 不建，forward 走恒等）
        self.use_film = bool(use_film) and self.cond_ch > 0
        self.film = None
        if self.use_film:
            self.film = nn.Sequential(nn.Linear(self.vec_dim, hid), nn.ReLU(inplace=True),
                                      nn.Linear(hid, 2 * self.dim))
            # ★ 输出层用【微小非零】而非全零：全零会让下层梯度恒为 0（饿死）；
            #   1e-3 量级既保证起始 ≈ 恒等（|Δγ| ~ 1e-3），又让所有层立刻可训。
            nn.init.normal_(self.film[-1].weight, std=1e-3)
            nn.init.zeros_(self.film[-1].bias)
        self.last_film = None

    def extra_repr(self):
        return 'dim=%d, signals=%s, cond_ch=%d, vec_dim=%d, film=%s' % (
            self.dim, list(self.signals), self.cond_ch, self.vec_dim,
            'on' if self.use_film else 'off')

    def cond_maps(self, cond, R, size, ratio=1.0):
        """把选中的逐区域条件上采样成本层分辨率 ⇒ [B,C,S,S]（见 build_cond_maps）。"""
        return build_cond_maps(cond, self.signals, R, size, ratio, self.dmax)

    def cond_vec(self, maps, R):
        """全局条件向量：[mean,std]×选中通道 + 方向不对称(可选) + 位移峰值(可选)。"""
        B, C, S, _ = maps.shape
        G = int(round(int(R) ** 0.5))
        x = F.interpolate(maps, size=(G, G), mode='area').reshape(B, C, -1)
        mu, sd = x.mean(-1), x.std(-1)
        parts = [mu, sd]
        if self.has_dir:
            i1, i2 = self.signals.index('lam1'), self.signals.index('lam2')
            parts.append((x[:, i1] - x[:, i2]).mean(-1, keepdim=True))
        if self.has_disp:
            i0, i1 = self.signals.index('dx'), self.signals.index('dy')
            peak = x[:, [i0, i1]].abs().amax(dim=1).amax(dim=-1, keepdim=True)
            parts.append(peak)
        return torch.cat(parts, dim=1)

    def forward(self, x, cond, size, R, ratio=1.0):
        """返回 FiLM 调制后的特征（不含任何几何操作、不含任何混合）。

        cond: dict，逐区域条件（建议已 detach）；见 build_cond_maps。
        无信号 或 ctm_use_film=False 时恒等返回。
        """
        if not self.use_film:
            self.last_film = None
            return x
        maps = self.cond_maps(cond, R, size, ratio)
        vec = self.cond_vec(maps, R)
        dg, b = self.film(vec).chunk(2, dim=-1)
        gamma, beta = 1.0 + torch.tanh(dg), torch.tanh(b)
        self.last_film = (gamma.detach(), beta.detach())
        return gamma[..., None, None] * x + beta[..., None, None]


class AlignReliabilityGate(nn.Module):
    """融合级可靠性门控 r ∈ (0,1)^{1×S×S}：加权【对齐后 RGB 证据】进入融合的权重。

    语义（这是真正的"门控"）：同一坐标上存在两个独立测量 —— 已对齐的 RGB 证据
    （Samp(f1,d)）与 IR 证据（f0）。r 决定此处把多少 RGB 证据交给融合卷积，
    r→0 即"此处 RGB 不可用/不可信，只用 IR"。

    与旧"空间门控"的差别（见文件头）：
      · 不接触几何：r 只乘特征，不改位移；上报位移 = 实际执行的位移（可辨识）。
      · 输入只有可靠性量（agree/lam/lam1/lam2），看不到 dx,dy ⇒ 不能"取消对齐"。
      · 不做两次采样的插值 ⇒ 无 ghosting、无 ∝|d| 的零梯度区、无边界暗带。
    """

    def __init__(self, dim, signals, gate_bias=4.0, hid=16, dmax=3.5):
        super().__init__()
        _sig = tuple(s for s in SIGNAL_ORDER if s in set(signals))
        if not _sig:
            raise ValueError('AlignReliabilityGate 至少需要一个可靠性通道，收到 %r' % (signals,))
        self.dim = int(dim)
        self.dmax = float(max(dmax, 1e-6))
        self.signals = _sig
        self.cond_ch = len(self.signals)
        self.gate_bias = float(gate_bias)
        self.gate = nn.Sequential(nn.Conv2d(self.cond_ch, hid, 3, padding=1, bias=True),
                                  nn.ReLU(inplace=True),
                                  nn.Conv2d(hid, 1, 1, bias=True))
        nn.init.normal_(self.gate[0].weight, std=1e-3)
        nn.init.zeros_(self.gate[0].bias)
        nn.init.normal_(self.gate[2].weight, std=1e-3)
        with torch.no_grad():
            self.gate[2].bias.fill_(self.gate_bias)
        self.last_gate = None

    def extra_repr(self):
        return 'dim=%d, gate_signals=%s, bias=%.2f' % (
            self.dim, list(self.signals), self.gate_bias)

    def forward(self, cond, size, R, ratio=1.0):
        """返回 r [B,1,S,S] ∈ (0,1)；bias=4.0 初始化 ⇒ r≈0.982。"""
        maps = build_cond_maps(cond, self.signals, R, size, ratio, self.dmax)
        r = torch.sigmoid(self.gate(maps))
        self.last_gate = r.detach()
        return r

class AlignContextNet(nn.Module):
    """把逐区域对齐状态变成【融合用的上下文特征】：A → GN → 1×1(K→ch) → SiLU。

    与另外两条注入通道的区别：
      · FiLM 给的是全图一个 γ/β（无空间性）；
      · 门控 r 给的是 1 个逐像素标量（只有"信多少"）；
      · 这里保留 K 个通道（位移、|d|、λ1/λ2/agree/λ），让融合卷积能看见
        "这块内容是从哪搬来的、对应关系为什么不可信"。
    输出通道 ch 只是给融合层增加一条"证据流"，不要求与特征同宽。
    输入全部来自已 detach 的 cond，因此检测损失不会经这里回传到对齐模块。
    """

    def __init__(self, signals, ch=32, dmax=3.5):
        super().__init__()
        self.signals = normalize_signals(signals)
        self.dmax = float(max(dmax, 1e-6))
        self.has_mag = ('dx' in self.signals and 'dy' in self.signals)
        k = len(self.signals) + int(self.has_mag)
        if k == 0:
            raise ValueError('AlignContextNet 至少需要一个信号通道')
        self.in_ch = int(k)
        self.out_ch = int(ch)
        # ★ 用 GroupNorm 而不是 BatchNorm：
        #   ① 本模块在预热期（对齐不生效）完全不执行 ⇒ BN 的 running stats 不积累，
        #      切换那一轮会多一次"统计突变"；GN 无 running stats，train/eval 一致。
        #   ② groups=1 = 7 个通道一起归一化，保留 λ1/λ2/|d| 之间的相对幅度关系。
        self.norm = nn.GroupNorm(1, self.in_ch)
        self.proj = nn.Conv2d(self.in_ch, self.out_ch, 1, bias=True)
        self.last_a = None      # 最近一次前向的输入 A（[B,K,S,S]，诊断用）
        self.last_ctx = None    # 最近一次前向的输出（[B,out_ch,S,S]）
        # ★ 微小非零初始化：全零会让这 out_ch 个通道的梯度恒为 0（饿死），
        #   1e-3 量级既保证起始 ≈ 0（不打断检测路径）又能立刻开始学。
        nn.init.normal_(self.proj.weight, std=1e-3)
        nn.init.zeros_(self.proj.bias)

    def extra_repr(self):
        return 'signals=%s, in_ch=%d, out_ch=%d' % (
            list(self.signals), self.in_ch, self.out_ch)

    def forward(self, cond, size, R, ratio=1.0):
        maps = build_cond_maps(cond, self.signals, R, size, ratio, self.dmax)
        parts = [maps]
        if self.has_mag:
            i0, i1 = self.signals.index('dx'), self.signals.index('dy')
            parts.append((maps[:, i0:i0 + 1] ** 2 + maps[:, i1:i1 + 1] ** 2).sqrt())
        a = torch.cat(parts, dim=1)
        self.last_a = a.detach()
        out = F.silu(self.proj(self.norm(a)))
        self.last_ctx = out.detach()
        return out

class AttnTransferProj(nn.Module):
    """把两路 a@V 的对应特征压成融合上下文：[B,2*dv,S,S] → GN → 1×1 → [B,ch,S,S]。

    输入是 a@V（在拼接前按区域做过 RMS 归一化）：即"从对应位置搬来的"
    另一模态内容（RGB 位置上的 IR / IR 位置上的 RGB），区域间尺度已统一。
    两个方向拼起来再压到 ch 通道，注入 FPN/PAN 的 concat —— 与 A2 的接口完全一致，
    因此两者可以通过 ctm_fuse_src 直接 A/B。

    ★ a 在模块侧已经 detach，所以这里只有 v 投影和本投影吃检测损失，
      几何读数/偏移预测不会被融合损失污染。
    """

    def __init__(self, dv=64, ch=32):
        super().__init__()
        self.dv = int(dv)
        self.out_ch = int(ch)
        # ★ 按方向分组归一化：concat 的前 dv 通道 = RGB<-IR，后 dv = IR<-RGB。
        #   两者的内容能量本来就不同（IR 特征整体比 RGB 亮且 RGB 有长尾），
        #   联合归一化会让能量低的那一路被系统性压制。groups=2 ⇒ 各 64 通道独立。
        self.norm = nn.GroupNorm(2, 2 * self.dv)
        self.proj = nn.Conv2d(2 * self.dv, self.out_ch, 1, bias=True)
        nn.init.normal_(self.proj.weight, std=1e-3)
        nn.init.zeros_(self.proj.bias)

    def extra_repr(self):
        return 'dv=%d, out_ch=%d' % (self.dv, self.out_ch)

    def forward(self, x):
        return F.silu(self.proj(self.norm(x)))
