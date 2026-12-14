# -*- coding: utf-8 -*-
"""how the alignment result enters the network: a fusion-level reliability gate plus FiLM.

this replaces both the earlier 1x1 conv injection and the v1 spatial gate that blended a
modality with itself before and after warping. alignment now arrives only as (a) the gate r
and (b) the gamma/beta of a global FiLM.

blending x = (1-g)*f1 + g*Samp(f1, d) was dropped because it mixes two samples of the same
tensor, so g means 'what fraction of the shift to apply' rather than 'how much to trust': it
silently rescales the shift to g*d, blurs along d (which cancels C3's high frequency at
g=0.5, |d|=1 cell), and has zero gradient at d = 0. geometry therefore does a hard warp only,
and the gate only rescales the already-aligned RGB evidence.

switches and the values the paper uses: ctm_use_gate (True, r starts near 0.982),
ctm_use_film (True, gamma near 1 and beta near 0 at init), ctm_mod_signals (None = all six of
dx, dy, lam1, lam2, agree, lam). the gate only ever sees signals in RELIABILITY_SIGNALS and
never dx/dy, so it cannot learn to cancel the alignment.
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

# canonical order: every ablation group takes a subsequence, so a name keeps its channel slot
SIGNAL_ORDER = ('dx', 'dy', 'lam1', 'lam2', 'agree', 'lam')
COND_CH = len(SIGNAL_ORDER)          # full channel count, kept for old references
VEC_DIM = 2 * COND_CH + 2            # full FiLM condition width, kept for old references
# channels the gate may see: reliability measures only, with the geometry excluded. a gate
# that could read the shift would learn to switch alignment off where the shift is large, the
# opposite of 'trust', and would cancel the regression loss (g and d become unidentifiable)
RELIABILITY_SIGNALS = ('lam1', 'lam2', 'agree', 'lam')


def normalize_signals(signals):
    """normalise a configured signal subset into a subsequence of SIGNAL_ORDER.

    signals: None | str | list/tuple
        None              -> all six
        'dx,dy' / 'dx dy' -> ['dx', 'dy']
        []                -> empty, i.e. no alignment information at all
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
    """upsample the selected per-region condition to this level, bilinearly, as [B,C,S,S].

    cond holds at least 'dxdy' [B,R,2], plus lam1/lam2/agree/lam as requested.
    FiLM and the gate both go through here, so they always see the same condition maps.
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

    # keep exactly the old operation order: scale by ratio, upsample bilinearly, then divide by
    # dmax. with all signals selected this is bit-identical to the previous implementation
    # (torch.equal); interpolating first and dividing later differs only by ~1e-7 of rounding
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
    """global FiLM: alignment state -> per-sample, per-channel (gamma, beta).

    FiLM only; no feature mixing and no geometry, which the caller has already applied.
    """

    def __init__(self, dim, dmax=3.5, hid=64, signals=None, use_film=True):
        super().__init__()
        self.dim = int(dim)
        self.dmax = float(max(dmax, 1e-6))
        self.signals = normalize_signals(signals)
        self.cond_ch = len(self.signals)
        self.has_dir = ('lam1' in self.signals and 'lam2' in self.signals)
        self.has_disp = ('dx' in self.signals and 'dy' in self.signals)
        # condition vector = [mean, std] per channel, plus an optional direction asymmetry and peak
        self.vec_dim = 2 * self.cond_ch + int(self.has_dir) + int(self.has_disp)

        # global FiLM; with no signals or ctm_use_film=False forward is identity
        self.use_film = bool(use_film) and self.cond_ch > 0
        self.film = None
        if self.use_film:
            self.film = nn.Sequential(nn.Linear(self.vec_dim, hid), nn.ReLU(inplace=True),
                                      nn.Linear(hid, 2 * self.dim))
            # the output layer starts at a small non-zero value instead of zero, because exact
            # zeros would leave the gradient of every layer below at zero. 1e-3 keeps the start
            # near identity (|d gamma| around 1e-3) while making all layers trainable at once
            nn.init.normal_(self.film[-1].weight, std=1e-3)
            nn.init.zeros_(self.film[-1].bias)
        self.last_film = None

    def extra_repr(self):
        return 'dim=%d, signals=%s, cond_ch=%d, vec_dim=%d, film=%s' % (
            self.dim, list(self.signals), self.cond_ch, self.vec_dim,
            'on' if self.use_film else 'off')

    def cond_maps(self, cond, R, size, ratio=1.0):
        """upsample the selected per-region condition to this level as [B,C,S,S]; see build_cond_maps."""
        return build_cond_maps(cond, self.signals, R, size, ratio, self.dmax)

    def cond_vec(self, maps, R):
        """global condition vector: [mean, std] per selected channel, plus the optional extras."""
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
        """return the FiLM-modulated features, with no geometry and no mixing.

        cond is the per-region condition dict, preferably already detached; see build_cond_maps.
        returns x unchanged when there are no signals or ctm_use_film is False.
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
    """fusion-level reliability gate r in (0,1), weighting the aligned RGB evidence.

    this is a gate in the real sense: at one location there are two independent measurements,
    the aligned RGB evidence Samp(f1, d) and the IR evidence f0, and r decides how much of the
    RGB evidence reaches the fusion conv, so r -> 0 means 'RGB is unavailable or untrusted
    here, use IR only'.

    differences from the old spatial gate: it never touches geometry, since r only scales
    features and the reported shift stays the applied shift; its inputs are reliability measures
    only (agree, lam, lam1, lam2) and never dx/dy, so it cannot cancel the alignment; and it
    interpolates nothing, so there is no ghosting, no region of vanishing gradient and no dark
    border band.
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
        """return r [B,1,S,S] in (0,1); bias=4.0 means r is about 0.982 at init."""
        maps = build_cond_maps(cond, self.signals, R, size, ratio, self.dmax)
        r = torch.sigmoid(self.gate(maps))
        self.last_gate = r.detach()
        return r

class AlignContextNet(nn.Module):
    """turn the per-region alignment state into a fusion context: A -> GN -> 1x1(K -> ch) -> SiLU.

    unlike the other two injection paths this one keeps K channels (shift, |d|, lam1/lam2,
    agree, lam), so the fusion conv can see where the content was moved from and why the
    correspondence is unreliable; FiLM gives one gamma/beta for the whole image and the gate
    gives a single scalar per pixel. the ch output channels are one more evidence stream, not a
    width that has to match the features. the input comes from the detached cond, so the
    detection loss never reaches the aligner through this path.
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
        # GroupNorm rather than BatchNorm: this module does not run at all during warmup, while
        # alignment is off, so BN's running stats would never accumulate and switching on would
        # add a statistics jump; GN has no running stats and behaves the same in train and eval.
        # groups=1 normalises the seven channels together, preserving the relative magnitudes of
        # lam1, lam2 and |d|
        self.norm = nn.GroupNorm(1, self.in_ch)
        self.proj = nn.Conv2d(self.in_ch, self.out_ch, 1, bias=True)
        self.last_a = None      # input A of the last forward ([B,K,S,S]), for diagnostics
        self.last_ctx = None    # output of the last forward ([B,out_ch,S,S])
        # small non-zero init: exact zeros would leave the gradient of all out_ch channels at
        # zero (starvation). 1e-3 starts near 0, so the detection path is undisturbed, and is
        # trainable immediately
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
    """squeeze the two a@V correspondences into a fusion context: [B,2*dv,S,S] -> GN -> 1x1 -> ch.

    the input is a@V, RMS-normalised per region before concatenation, i.e. the other modality's
    content carried over from the matching location (IR at RGB positions and vice versa) with a
    common scale across regions. both directions are concatenated and squeezed to ch, then
    injected into the FPN/PAN concat, the same interface A2 uses, so the two can be compared
    directly through ctm_fuse_src.

    a is already detached on the module side, so only the v projection and this projection see
    the detection loss and the geometric readout is never polluted by the fusion objective.
    """

    def __init__(self, dv=64, ch=32):
        super().__init__()
        self.dv = int(dv)
        self.out_ch = int(ch)
        # normalise per direction: the first dv channels of the concat are RGB<-IR and the last dv
        # are IR<-RGB. their content energies differ (IR is brighter overall, RGB has a long tail),
        # so joint normalisation would systematically suppress the weaker direction. groups=2 keeps
        # 64 channels independent per direction
        self.norm = nn.GroupNorm(2, 2 * self.dv)
        self.proj = nn.Conv2d(2 * self.dv, self.out_ch, 1, bias=True)
        nn.init.normal_(self.proj.weight, std=1e-3)
        nn.init.zeros_(self.proj.bias)

    def extra_repr(self):
        return 'dv=%d, out_ch=%d' % (self.dv, self.out_ch)

    def forward(self, x):
        return F.silu(self.proj(self.norm(x)))
