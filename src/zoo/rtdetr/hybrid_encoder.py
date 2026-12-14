'''by lyuwenyu
'''
# Modified for CGF (2026) -- see NOTICE.

# STATUS: PAPER — reached by the four released configs.
# ---------------------------------------------------------------------------
# RT-DETR hybrid encoder plus the CGF cross-modal fusion path.
#   HybridEncoder          : stock RT-DETR encoder (TransformerEncoder + FPN/PAN), kept for
#                            the upstream COCO configs and for reference.
#   EfficientFusionEncoder : the encoder used by this work. It runs cross-modal alignment on
#                            one feature level (C3 by default, stride 8), feeds the aligned
#                            features into the FPN/PAN, and exposes the alignment losses
#                            through get_ctm_losses().
# Switches (config block of the same name; value used in the paper in brackets):
#   use_ctm          build the alignment branch          [True for CGF, False for baseline]
#   ctm_type         which aligner to instantiate        [unset -> ctm_aligner.py]
#   ctm_rounds       internal refinement iterations       [1]
#   ctm_level        encoder level to align               [0 = C3]
#   ctm_xfer_enhance pre-fusion enhancement through a@V   [true]
#   ctm_synth_shift  synthesise misalignment (diagnostic) [False]
# ---------------------------------------------------------------------------

import copy
import math
import torch 
import torch.nn as nn 
import torch.nn.functional as F 

from .utils import get_activation
from .box_ops import generalized_box_iou

from src.core import register


__all__ = ['HybridEncoder', 'EfficientFusionEncoder']



class ConvNormLayer(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in, 
            ch_out, 
            kernel_size, 
            stride, 
            padding=(kernel_size-1)//2 if padding is None else padding, 
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class RepVggBlock(nn.Module):
    def __init__(self, ch_in, ch_out, act='relu'):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
        self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        if hasattr(self, 'conv'):
            y = self.conv(x)
        else:
            y = self.conv1(x) + self.conv2(x)

        return self.act(y)

    def convert_to_deploy(self):
        if not hasattr(self, 'conv'):
            self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv.weight.data = kernel
        self.conv.bias.data = bias 
        # self.__delattr__('conv1')
        # self.__delattr__('conv2')

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch: ConvNormLayer):
        if branch is None:
            return 0, 0
        kernel = branch.conv.weight
        running_mean = branch.norm.running_mean
        running_var = branch.norm.running_var
        gamma = branch.norm.weight
        beta = branch.norm.bias
        eps = branch.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class CSPRepLayer(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_blocks=3,
                 expansion=1.0,
                 bias=None,
                 act="silu"):
        super(CSPRepLayer, self).__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.bottlenecks = nn.Sequential(*[
            RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
        ])
        if hidden_channels != out_channels:
            self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
        else:
            self.conv3 = nn.Identity()

    def forward(self, x):
        x_1 = self.conv1(x)
        x_1 = self.bottlenecks(x_1)
        x_2 = self.conv2(x)
        return self.conv3(x_1 + x_2)


# transformer
class TransformerEncoderLayer(nn.Module):
    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu",
                 normalize_before=False):
        super().__init__()
        self.normalize_before = normalize_before

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation) 

    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        residual = src
        if self.normalize_before:
            src = self.norm1(src)
        q = k = self.with_pos_embed(src, pos_embed)
        src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

        src = residual + self.dropout1(src)
        if not self.normalize_before:
            src = self.norm1(src)

        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)
        return src


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

        if self.norm is not None:
            output = self.norm(output)

        return output


@register
class HybridEncoder(nn.Module):
    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward = 1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size

        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides
        
        # channel projection
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            self.input_proj.append(
                nn.Sequential(
                    nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden_dim)
                )
            )

        # encoder transformer
        encoder_layer = TransformerEncoderLayer(
            hidden_dim, 
            nhead=nhead,
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            activation=enc_act)

        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
        ])

        # top-down fpn
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
            )

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)
                # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        '''
        '''
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
        # encoder
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

                memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()
                # print([x.is_contiguous() for x in proj_feats ])

        # broadcasting and fusion
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
            inner_outs[0] = feat_high
            upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
            inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](torch.concat([upsample_feat, feat_low], dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_high], dim=1))
            outs.append(out)

        return outs

def greedy_template_batch(gt, T=24, move=0.01, rot_deg=0.5, scale=0.0025):
    """greedy action labels for the inverse problem: given a GT similarity transform
    (tx, ty, th, sx, sy, each [B]), start from (0, 0, 0, 1, 1) and at every step pick the
    action whose increment minimises the error to GT.

    plain argmin: no ordering bias, no masked scaling, no explicit stop threshold, no
    anti-oscillation term. action 10 (delta 0) ends the sequence naturally, because once the
    residual is at most step/2 any move overshoots and argmin picks the stop action.

    Args:
        gt: (tx, ty, th, sx, sy), each [B], in normalised coords / radians / scale from 1
    Returns:
        actions: [B, T] action ids per step (0..10, 10 = stop)
    """
    B = gt[0].shape[0]
    device = gt[0].device
    g = torch.stack(gt, dim=1).float()                      # [B, 5]
    state = torch.zeros(B, 5, device=device)
    state[:, 3] = 1.0
    state[:, 4] = 1.0
    r0 = math.radians(rot_deg)
    deltas = torch.tensor([
        [move, 0.0, 0.0, 0.0, 0.0],        # 0 move left
        [-move, 0.0, 0.0, 0.0, 0.0],       # 1 move right
        [0.0, move, 0.0, 0.0, 0.0],        # 2 move up
        [0.0, -move, 0.0, 0.0, 0.0],       # 3 move down
        [0.0, 0.0, -r0, 0.0, 0.0],         # 4 rotate clockwise
        [0.0, 0.0, r0, 0.0, 0.0],          # 5 rotate counter-clockwise
        [0.0, 0.0, 0.0, -scale, 0.0],      # 6 shrink x
        [0.0, 0.0, 0.0, scale, 0.0],       # 7 grow x
        [0.0, 0.0, 0.0, 0.0, -scale],      # 8 shrink y
        [0.0, 0.0, 0.0, 0.0, scale],       # 9 grow y
        [0.0, 0.0, 0.0, 0.0, 0.0],         # 10 stop
    ], device=device)                                        # [11, 5]
    actions = []
    stopped = torch.zeros(B, dtype=torch.bool, device=device)
    for t in range(T):
        cand = state.unsqueeze(1) + deltas.unsqueeze(0)      # [B, 11, 5]
        err = (cand - g.unsqueeze(1)).abs().sum(dim=2)       # [B, 11]
        best = err.argmin(dim=1)                             # [B]
        # stop semantics: once a sample stops, every later step is forced to stop
        best = torch.where(stopped, torch.tensor(10, device=device), best)
        actions.append(best)
        stopped = stopped | (best == 10)
        state = cand.gather(1, best.unsqueeze(1).unsqueeze(2).expand(B, 1, 5)).squeeze(1)
    return torch.stack(actions, dim=1)                       # [B, T]

@register
class EfficientFusionEncoder(nn.Module):
    # num_classes is shared in from the top-level config so it cannot drift from criterion/decoder
    __share__ = ['num_classes']
    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward=1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_size=None,
                 # ============ CTM alignment branch: switches that are actually read ============
                 use_ctm=False,                # build the cross-modal alignment branch
                  ctm_synth_shift='auto',       # synthetic misalignment, decoupled from use_ctm
                  #   'auto' follows use_ctm; 'on' always synthesises (with use_ctm off that is a
                  #   jitter nothing can compensate); 'off' never does (with use_ctm on the head
                  #   then gets no shift supervision)
                 ctm_level=1,                  # encoder level the aligner reads: 0=C3 1=C4 2=C5
                 ctm_pe='none',                # positional encoding used by the aligner:
                 #   none (paper default) / custom-rotational / learnable-fourier
                 ctm_iterations=8,             # internal recurrence steps
                 ctm_synch_size=64,            # width of the synchronisation state (out and action)
                 ctm_shift_prob=0.7,           # per-axis probability of synthesising a shift
                 ctm_shift_cells=(1, 3),      # synthetic shift magnitude, in CTM-level cells:
                 #   per axis |d| is uniform in [min, max] cells with independent sign, so
                 #   1..3 cells with mean 2; at ctm_level=1 (C4, stride 16) that is 16..48 px
                 # ---- alignment supervision: two heads with 3 classes each (dx: left/0/right,
                 #      dy: up/0/down), trained per iteration with cross entropy ----
                 ctm_type='aligner',           # which aligner to build
                 #   'aligner' = synchronisation CTM, which is what the released configs get
                 #   because they leave ctm_type unset; also 'shiftnet' / 'geomattn' / 'cropalign'
                 ctm_rounds=4,                 # refinement rounds: predict, warp, repeat
                 ctm_region_px=128,            # region side in px; 128 at stride 8 = 16x16 cells
                 ctm_blocks=4,                 # split C3 into 2x2 blocks, each treated like a C4
                 ctm_points=64,                # 64 points per block on an 8x8 grid, 256 in total
                 # ---- purely geometric attention shift estimation (ctm_type='geomattn') ----
                 ctm_dk=64,                    # q/k projection width (no V: geometry needs no value)
                 ctm_q_stride=2,               # query sampling stride, must divide rp
                 ctm_logit_gain=2.0,           # attention temperature; too low flattens the readout
                 ctm_filter_k=2.5,             # outlier filter: drop regions beyond k*MAD
                 ctm_max_step=20.0,             # per-round residual cap in cells (guard, not a prior)
                 ctm_cls_thr=0.5,              # threshold in cells for the 6-class discretisation
                 ctm_dense_sigma=1.0,          # gaussian width for dense correspondence, 0 = off
                 ctm_shift_dmax=None,           # cropalign: shift scale in cells for the [0,1] map
                 ctm_detach_feat=True,         # detach the aligner input from the backbone
                 ctm_align_before_fuse=False,  # apply the alignment to the ctm_level features before fusion
                 #   false keeps the old behaviour where the alignment is a side branch only
                 ctm_gt_feature_scale=True,    # convert the synthetic label into true feature cells
                 #   without this the label is off by 8.5% at C3 and by 25%+ at C5
                 ctm_align_levels=(0,),        # levels aligned before fusion; only RGB is warped
                 ctm_mod_levels=None,          # levels that get modulation, defaults to align levels
                 #   levels outside ctm_align_levels only get FiLM (no gate, no warp). the
                 #   default aligns C3 only: shallowest, largest share of the shift, most
                 #   sensitive to small objects
                 ctm_mod_signals=None,         # subset of alignment signals fed to the modulator
                 #   none = all six (dx, dy, lam1, lam2, agree, lam); [dx, dy] keeps only
                 #   geometry (first ablation); [] sends nothing, so FiLM is identity and
                 #   the gate stays fully open
                  ctm_fuse_ctx=False,           # A2: concat an alignment context into FPN/PAN
                  ctm_fuse_ctx_ch=32,           # width of that context after GN, 1x1 and SiLU
                  ctm_fuse_ctx_signals=None,    # signals A2 uses, independent of ctm_mod_signals
                  #   none follows ctm_mod_signals; |d| is appended automatically with dx and dy
                  ctm_fuse_ctx_levels=None,    # scales A2 is injected into
                  #   none = every level, [0] = C3 only; unselected levels get no module,
                  #   no extra channels and no concat
                  ctm_fuse_src='a2',            # source of the fusion context
                  #   'a2' = scalar alignment state (dx, dy, |d|, lam1, lam2, agree, lam)
                  #   'attn' = the cross-modal a@V content (forces q_stride=1, turns FiLM
                  #   off and enables ctm_fuse_ctx)
                  ctm_fuse_attn_dv=64,          # 'attn' mode: width of V per direction
                  ctm_c3_inject='encoder',      # where the C3 bias enters: before or after input_proj
                  #   'decoder' injects after input_proj, i.e. past the 1x1 conv and BN
                  ctm_c3_residual=False,        # C3 residual bias added after the FPN output
                  #   u1 = 1x1([RGB<-IR content, IR features]) and u2 = 1x1([IR<-RGB content,
                  #   RGB features]), delta = 1x1([u1, u2]) added back to the FPN C3 output;
                  #   the last layer is zero-initialised, so training starts at the baseline
                  ctm_partition2=False,         # second partitioning on a half-region offset grid
                  #   corner 1/4, edge 1/2 and interior 1 sized attention are computed, then
                  #   concatenated on the channel axis with the original a@V, so xfer widens
                  #   from dv to 2*dv; the readout and losses still use the (G x G) grid
                  ctm_xfer_enhance=True,        # enhance each modality with a@V before fusion
                  #   rgb' = conv([rgb, rgb<-ir]) and ir' = conv([ir, ir<-rgb]), independent
                  #   of ctm_fuse_src, so it also works when the context uses a2
                  ctm_xfer_enh_levels=(0,),     # levels the enhancement applies to, C3 by default
                  ctm_attn_heads=1,             # cross-modal attention heads; must divide d_k
                  ctm_detach_backbone=True,     # detach backbone features before the aligner
                  #   true decouples them, so the alignment loss cannot reach the backbone;
                  #   false lets gradients from the v branch flow back into it
                  ctm_disp_loss_weight=1.0,     # overall multiplier on every displacement loss
                  #   (loss_ctm_disp is 1.0 and loss_ctm_disp_region 0.5, both scaled by this)
                  ctm_disp_loss_stop=-1,        # epoch to zero the displacement loss; -1 never stops
                  #   from there the weight is 0 and the values are only logged
                  ctm_v_reg=0.0,                # total weight of the V regulariser, 0 = off
                  ctm_v_reg_edge=1.0,           # edge-concentration penalty term
                  ctm_v_reg_spread=0.5,         # spatial-concentration penalty term
                  ctm_v_reg_tau=4.0,            # tolerated concentration (1 = fully uniform)
                  ctm_v_reg_border=0.0625,      # border band width as a fraction of the short side
                  ctm_use_gate=True,            # fusion-level reliability gate on warped RGB
                  #   true: r = sigmoid(conv(reliability maps)) weights the aligned RGB
                  #   evidence only, r starting near 0.982, with the shift untouched and raw
                  #   features never blended; false: no gate parameters and r is 1. true adds
                  #   parameters, so it needs training from scratch
                  ctm_use_film=True,            # global FiLM on both branches (region mode)
                  #   (gamma, beta) = MLP(alignment condition) and x <- gamma*x + beta,
                  #   starting near identity; false builds no parameters and returns x
                  #   unchanged. independent of ctm_use_gate, but it changes the parameter
                  #   count, so it also needs training from scratch
                 ctm_align_pad='zeros',        # fill for the side shifted out: zeros or border
                 ctm_crop_skip_unsafe=False,  # skip synthesis when the window would harm a target
                 ctm_inject_round='last',      # round whose readout is injected: 'last' or 'first'
                 #   the number of rounds the module runs still comes from ctm_rounds
                 ctm_align_warp_rgb=False,     # region mode: warp RGB into the IR frame
                 #   f1_w = Samp(f1, flow); f1' = f1_w + Conv([f1, f1_w, cw*f0, U]); IR stays
                 #   put; f0' = f0 + Conv([f0, cw*f1_w, U])
                 ctm_align_mode='warp',        # how the alignment enters before fusion
                 #   'crop' = crop an integer window for both modalities and resize (old, and
                 #   isomorphic to the synthesis and the module); 'warp' = warp RGB only with
                 #   black fill and leave IR bit-exact; 'region' = hard-warp RGB by the region
                 #   flow plus FiLM and the fusion-level gate r, cropping and shifting nothing
                 #   and leaving the labels untouched
                 num_classes=80,               # injected through __share__; 3 for FLIR
                 ):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_size = eval_size

        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        # ---- CTM configuration: only the keys actually read below ----
        self.use_ctm = use_ctm
        # synthetic misalignment is decoupled from use_ctm (auto follows it)
        _ss = ctm_synth_shift
        if isinstance(_ss, bool):
            _ss = 'on' if _ss else 'off'
        _ss = str(_ss).lower()
        if _ss not in ('auto', 'on', 'off'):
            raise ValueError('ctm_synth_shift 必须是 auto/on/off（或 bool），收到 %r'
                             % (ctm_synth_shift,))
        self.ctm_synth_shift = _ss
        self.ctm_synth_shift_on = bool(use_ctm) if _ss == 'auto' else (_ss == 'on')
        self.ctm_shift_prob = ctm_shift_prob          # read by rtdetr.forward: shift probability
        self.ctm_shift_cells = ctm_shift_cells        # read by rtdetr.forward: magnitude in cells
        self.ctm_detach_feat = bool(ctm_detach_feat)
        self.ctm_align_before_fuse = bool(ctm_align_before_fuse)
        self.ctm_align_levels = tuple(int(v) for v in ctm_align_levels)
        self.ctm_mod_levels = tuple(int(v) for v in
                                   (ctm_mod_levels if ctm_mod_levels else ctm_align_levels))
        # alignment-signal ablation: normalise into a subsequence of SIGNAL_ORDER
        from src.zoo.ctm.align_modulate import normalize_signals
        self.ctm_mod_signals = normalize_signals(ctm_mod_signals)
        self.ctm_align_pad = str(ctm_align_pad)
        self.ctm_crop_skip_unsafe = bool(ctm_crop_skip_unsafe)
        self.ctm_align_mode = str(ctm_align_mode)
        self.ctm_inject_round = str(ctm_inject_round)
        self.ctm_align_warp_rgb = bool(ctm_align_warp_rgb)
        self.ctm_use_gate = bool(ctm_use_gate)
        self.ctm_use_film = bool(ctm_use_film)
        # fusion-context source: 'a2' (scalars) or 'attn' (the a@V content)
        self.ctm_fuse_src = str(ctm_fuse_src).lower()
        if self.ctm_fuse_src not in ('a2', 'attn'):
            raise ValueError("ctm_fuse_src 只能是 'a2' / 'attn'，收到 %r"
                             % (ctm_fuse_src,))
        self.ctm_fuse_attn_dv = int(ctm_fuse_attn_dv)
        self.ctm_xfer_enhance = bool(ctm_xfer_enhance) and bool(use_ctm)
        self.ctm_partition2 = bool(ctm_partition2) and bool(use_ctm)
        if self.ctm_partition2 and not self.ctm_xfer_enhance \
                and not (self.ctm_fuse_ctx if hasattr(self, 'ctm_fuse_ctx') else False):
            print('  \u26a0 ctm_partition2=True 但没有任何消费者（xfer 增强/A2 上下文都没开），已自动关闭')
            self.ctm_partition2 = False
        if self.ctm_partition2 and self.ctm_fuse_src == 'attn':
            raise ValueError('ctm_partition2 与 ctm_fuse_src=attn 不兼容：'
                             'AttnTransferProj 只接受 d_v 通道，尚未支持拼接后的 2*d_v')
        if ctm_xfer_enh_levels is None:
            _enh_lv = (0,)
        else:
            _enh_lv = tuple(sorted({int(v) for v in ctm_xfer_enh_levels}))
            _bad = [v for v in _enh_lv if not (0 <= v < len(in_channels))]
            if _bad:
                raise ValueError('ctm_xfer_enh_levels 越界 %r（共 %d 层）'
                                 % (_bad, len(in_channels)))
        self.ctm_xfer_enh_levels = _enh_lv
        self.ctm_detach_backbone = bool(ctm_detach_backbone)
        self.ctm_disp_loss_weight = float(ctm_disp_loss_weight)
        self.ctm_disp_loss_stop = int(ctm_disp_loss_stop)
        self._ctm_disp_w_eff = self.ctm_disp_loss_weight   # effective weight, refreshed by the solver
        self.ctm_v_reg = float(ctm_v_reg)
        self.ctm_v_reg_edge = float(ctm_v_reg_edge)
        self.ctm_v_reg_spread = float(ctm_v_reg_spread)
        self.ctm_v_reg_tau = float(ctm_v_reg_tau)
        self.ctm_v_reg_border = float(ctm_v_reg_border)
        # without CTM there is no alignment state to inject; 'attn' enables it implicitly
        self.ctm_fuse_ctx = (bool(ctm_fuse_ctx) or self.ctm_fuse_src == 'attn') \
            and bool(use_ctm)
        if self.ctm_fuse_src == 'attn' and self.ctm_fuse_ctx:
            self.ctm_use_film = False      # a@V and FiLM are never used together
        self.ctm_fuse_ctx_ch = int(ctm_fuse_ctx_ch)
        self.ctm_fuse_ctx_signals = ()      # A channels actually used, resolved at build time
        if ctm_fuse_ctx_levels is None:
            _ctx_lv = tuple(range(len(in_channels)))
        else:
            _ctx_lv = tuple(sorted({int(v) for v in ctm_fuse_ctx_levels}))
            _bad = [v for v in _ctx_lv if not (0 <= v < len(in_channels))]
            if _bad:
                raise ValueError('ctm_fuse_ctx_levels 越界 %r（共 %d 层）'
                                 % (_bad, len(in_channels)))
        self.ctm_fuse_ctx_levels = _ctx_lv
        self.ctm_gt_feature_scale = bool(ctm_gt_feature_scale)

        # channel projection
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            self.input_proj.append(
                nn.Sequential(
                    nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden_dim)
                )
            )
        self.input_proj_1 = nn.ModuleList()
        for in_channel in in_channels:
            self.input_proj_1.append(
                nn.Sequential(
                    nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden_dim)
                )
            )

        # ---- alignment modulators for ctm_align_mode='region' ----
        #   (1) global FiLM, one per branch (IR and RGB); (2) a fusion-level reliability gate,
        #   built only on the RGB branch of a level that really warps. the 1x1 conv injection is
        #   gone, and so is the old spatial gate that blended a modality with itself before and
        #   after warping: geometry now only does a hard warp, so the reported shift is the shift
        #   that was applied, and the gate only decides how much aligned RGB evidence enters
        #   FPN/PAN -- 'which modality is trustworthy here', not 'how much to shrink the shift'
        self.ctm_mod_0, self.ctm_mod_1, self.ctm_gate_1 = None, None, None
        self.ctm_gate_signals = ()
        if str(ctm_align_mode) == 'region' and use_ctm:
            from src.zoo.ctm.align_modulate import (AlignModulateNet,
                                                    AlignReliabilityGate,
                                                    RELIABILITY_SIGNALS)
            _dmax_mod = (float(ctm_shift_dmax) if ctm_shift_dmax
                         else float(max(ctm_shift_cells)))
            self.ctm_mod_0, self.ctm_mod_1 = nn.ModuleDict(), nn.ModuleDict()
            self.ctm_gate_1 = nn.ModuleDict()
            _warp_lv = set(int(v) for v in self.ctm_align_levels)
            # the gate may only see channels that are both modulation signals and reliability
            # measures; dx and dy never reach it, so it cannot learn to switch alignment off
            # where the shift is large, which is what made the old g and d unidentifiable
            self.ctm_gate_signals = tuple(s for s in self.ctm_mod_signals
                                          if s in RELIABILITY_SIGNALS)
            for _lvl in self.ctm_mod_levels:
                # IR geometry never moves, so only FiLM; RGB gets weighted evidence only
                # where this level actually warps
                _warp_here_lvl = bool(ctm_align_warp_rgb) and (int(_lvl) in _warp_lv)
                self.ctm_mod_0[str(int(_lvl))] = AlignModulateNet(
                    hidden_dim, dmax=_dmax_mod, signals=self.ctm_mod_signals,
                    use_film=self.ctm_use_film)
                self.ctm_mod_1[str(int(_lvl))] = AlignModulateNet(
                    hidden_dim, dmax=_dmax_mod, signals=self.ctm_mod_signals,
                    use_film=self.ctm_use_film)
                if _warp_here_lvl and self.ctm_use_gate and self.ctm_gate_signals:
                    self.ctm_gate_1[str(int(_lvl))] = AlignReliabilityGate(
                        hidden_dim, self.ctm_gate_signals, dmax=_dmax_mod)

        # ---- shared CTM: reads the deep input and outputs per-position refined features ----
        self.ctm_aligner = None
        # internal rounds come from ctm_rounds; which round is injected is ctm_inject_round
        _rounds = int(ctm_rounds)
        if use_ctm and ctm_type == 'cropalign':
            # crop-based iterative alignment: outputs [B,2] normalised shift and feeds
            # back an integer-cell crop, the same operation the synthesis uses
            from src.zoo.ctm.ctm_crop_align import CrossModalCropAlign
            _dmax = float(ctm_shift_dmax) if ctm_shift_dmax else float(max(ctm_shift_cells))
            self.ctm_aligner = CrossModalCropAlign(
                in_channels=hidden_dim,
                d_input=hidden_dim,
                heads=ctm_attn_heads,       # cross-modal attention heads
                dropout=dropout,
                rounds=_rounds,
                region_px=ctm_region_px,
                stride=int(feat_strides[ctm_level]),
                shift_dmax=_dmax,
                d_k=ctm_dk,
                # spread queries over the whole cell grid whenever a@V is needed, i.e. for
                # an 'attn' context or for pre-fusion enhancement
                q_stride=(1 if (self.ctm_xfer_enhance
                                or (self.ctm_fuse_ctx and self.ctm_fuse_src == 'attn'))
                          else ctm_q_stride),
                use_xfer=(self.ctm_xfer_enhance
                          or (self.ctm_fuse_ctx and self.ctm_fuse_src == 'attn')),
                d_v=self.ctm_fuse_attn_dv,
                partition2=self.ctm_partition2,
                logit_gain=ctm_logit_gain,
                filter_k=ctm_filter_k,
                v_reg_edge=ctm_v_reg_edge,
                v_reg_spread=ctm_v_reg_spread,
                v_reg_tau=ctm_v_reg_tau,
                v_reg_border=ctm_v_reg_border,
            )
        elif use_ctm and ctm_type == 'geomattn':
            # purely geometric estimation: a full bidirectional cross-modal attention matrix
            # per region, with the shift read as the attention-weighted expectation of the
            # centred cell coordinates (a linear path, so gradients cost O(rp)); the residual
            # iterates s <- s + (d1 - d2)/2, with no V, no prediction head and no aux head
            from src.zoo.ctm.ctm_geomattn import CrossModalGeomAttn
            self.ctm_aligner = CrossModalGeomAttn(
                in_channels=hidden_dim,
                d_input=hidden_dim,
                heads=ctm_attn_heads,       # cross-modal attention heads
                dropout=dropout,
                rounds=_rounds,
                region_px=ctm_region_px,
                stride=int(feat_strides[ctm_level]),
                d_k=ctm_dk,
                q_stride=ctm_q_stride,
                logit_gain=ctm_logit_gain,
                filter_k=ctm_filter_k,
                max_step=ctm_max_step,
                cls_thr=ctm_cls_thr,
                dense_sigma=ctm_dense_sigma,
            )
        elif use_ctm and ctm_type == 'shiftnet':
            # no synchronisation state: q comes straight from projecting the input features
            # and stays fixed across rounds, each region predicts its own shift, the shift warps
            # the features for the next round, and a final filter aggregates the total
            from src.zoo.ctm.ctm_shiftnet import CrossModalShiftNet
            self.ctm_aligner = CrossModalShiftNet(
                in_channels=hidden_dim,
                d_input=hidden_dim,
                heads=ctm_attn_heads,       # cross-modal attention heads
                dropout=dropout,
                rounds=ctm_rounds,
                region_px=ctm_region_px,
                stride=int(feat_strides[ctm_level]),
            )
        elif use_ctm:
            from src.zoo.ctm.ctm_aligner import ContinuousThoughtMachine
            self.ctm_aligner = ContinuousThoughtMachine(
                in_channels=hidden_dim,
                iterations=ctm_iterations,
                d_model=256,
                d_input=hidden_dim,
                heads=nhead,
                n_synch_out=ctm_synch_size,
                n_synch_action=ctm_synch_size,
                synapse_depth=4,
                memory_length=8,
                deep_nlms=True,
                memory_hidden_dims=64,
                do_layernorm_nlm=False,
                backbone_type='none',
                positional_embedding_type=ctm_pe,   # both modalities share one frame, so one code
                dropout=dropout,
                dropout_nlm=None,
                neuron_select_type='random-pairing',
                n_random_pairing_self=0,
                n_blocks=ctm_blocks,
                points_per_block=ctm_points,
            )

        self.num_classes = num_classes

        # ---- dedicated projection for the aligner ----
        # the fusion input_proj is shaped by the detection loss (semantic, discriminative), while
        # alignment needs a correspondence-friendly representation (local structure, modality
        # agnostic); sharing one would stop the alignment objective from shaping its own input.
        #   f_ctm = ctm_proj(backbone_C3.detach()); ctm_proj is trained by the alignment loss only.
        # the detached input keeps the alignment loss off the backbone, and detection never uses it
        self.ctm_proj_0, self.ctm_proj_1 = None, None
        if self.ctm_aligner is not None:
            # GroupNorm rather than BN: this head is trained by the alignment loss alone and
            # adapts jointly with the module, while BN's running-stat warmup plus batch coupling
            # caused an early re-adaptation spike (measured +1.4 px at epoch 5); same param count
            _gn_groups = 32 if hidden_dim % 32 == 0 else 16
            self.ctm_proj_0 = nn.Sequential(
                nn.Conv2d(in_channels[ctm_level], hidden_dim, kernel_size=1, bias=False),
                nn.GroupNorm(_gn_groups, hidden_dim))
            self.ctm_proj_1 = nn.Sequential(
                nn.Conv2d(in_channels[ctm_level], hidden_dim, kernel_size=1, bias=False),
                nn.GroupNorm(_gn_groups, hidden_dim))

        # ---- MSFI: per-modality transformer encoding, written back into proj_feats[enc_ind] ----
        encoder_layer = TransformerEncoderLayer(
            hidden_dim, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation=enc_act)
        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
            for _ in range(len(use_encoder_idx))])
        self.encoder_1 = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
            for _ in range(len(use_encoder_idx))])

        # ---- the level the aligner reads, C4(s16) by default. a 16 px synthetic shift is only
        #      0.5 cells at C5(s32), 1 cell at C4 and 2 cells at C3, so the signal strengthens as
        #      the level gets shallower (regression probe: 3.48 px at C3, 4.32 at C4, 8.11 at C5,
        #      against a 5.35 constant-zero baseline). full C4 is 2*40*40 = 3200 tokens at 65k
        #      MAC/token for kv_proj, which is still acceptable ----
        assert 0 <= ctm_level < len(in_channels), 'ctm_level 越界: %r' % ctm_level
        self.ctm_level = ctm_level

        # ---- pre-fusion cross-modal enhancement: one 1x1 per modality, shared across levels ----
        self.ctm_xfer_enh = None
        if self.ctm_xfer_enhance:
            # residual branch: feat' = feat + branch([feat, a@V]), where the branch is a plain
            # Conv+SiLU with zero initialisation and no BN. its output starts at exactly 0, so
            # this is the identity at the start and cannot disturb detection, and SiLU'(0) = 0.5
            # means the gradient is not amplified by 1/sqrt(var+eps) the way BN amplifies it
            _enh_in = hidden_dim + self.ctm_fuse_attn_dv * (2 if self.ctm_partition2 else 1)
            self.ctm_xfer_enh = nn.ModuleDict({
                'rgb': nn.Sequential(nn.Conv2d(_enh_in, hidden_dim, 1), nn.SiLU()),
                'ir': nn.Sequential(nn.Conv2d(_enh_in, hidden_dim, 1), nn.SiLU())})
            for _k in ('rgb', 'ir'):
                nn.init.zeros_(self.ctm_xfer_enh[_k][0].weight)
                nn.init.zeros_(self.ctm_xfer_enh[_k][0].bias)

        # ---- C3 cross-modal bias (three injection points, 'fpn' by default) ----
        #   the three-step bias delta is identical for every variant, and u1/u2 are kept:
        #     u1 = 1x1([ RGB<-IR corresponding content ; IR content at this position ]) -> C
        #     u2 = 1x1([ IR<-RGB corresponding content ; RGB content at this position ]) -> C
        #     delta = 1x1([ u1 ; u2 ])                                                  -> C
        #   only the last step differs between variants:
        #   'fpn'     = delta becomes the fourth input of the FPN concat and goes straight into
        #               the CSP block, with no concat+1x1 against proj(z0) or the FPN C3, so no
        #               'fuse' module is built
        #   'encoder' = old variant, fuse = 1x1([C3, delta]) after the FPN output and before
        #               input_proj
        #   'decoder' = old variant too, but the decoder fuses after input_proj
        #   the channel budget differs (fpn widens C3's block by hidden_dim), so switching
        #   variants needs training from scratch rather than resuming
        self.ctm_c3_residual = bool(ctm_c3_residual) and bool(use_ctm)
        self.ctm_c3_res = None
        self.ctm_c3_inject = str(ctm_c3_inject).lower()
        if self.ctm_c3_inject not in ('fpn', 'encoder', 'decoder'):
            raise ValueError("ctm_c3_inject 只能是 'fpn' / 'encoder' / 'decoder'，收到 %r"
                             % (ctm_c3_inject,))
        # fpn variant: the bias joins the concat inside the FPN block, so its input grows by hidden_dim
        self.ctm_c3_fpn = bool(self.ctm_c3_residual and self.ctm_c3_inject == 'fpn')
        self.ctm_c3_pending = None      # decoder variant: delta waiting to be fused
        self._ctm_fpn_delta = None      # fpn variant: this frame's bias [B,C,S,S] for the fourth path
        if self.ctm_c3_residual:
            _xch = self.ctm_fuse_attn_dv * (2 if self.ctm_partition2 else 1)
            _u_in = _xch + hidden_dim
            # three steps shared by all variants, each one Conv1x1 -> SiLU
            self.ctm_c3_res = nn.ModuleDict({
                # u1: [RGB<-IR corresponding content, IR content here]
                'u1': nn.Sequential(nn.Conv2d(_u_in, hidden_dim, 1), nn.SiLU()),
                # u2: [IR<-RGB corresponding content, RGB content here]
                'u2': nn.Sequential(nn.Conv2d(_u_in, hidden_dim, 1), nn.SiLU()),
                # δ = 1x1([u1, u2])
                'out': nn.Sequential(nn.Conv2d(2 * hidden_dim, hidden_dim, 1), nn.SiLU()),
            })
            if not self.ctm_c3_fpn:
                # only the old variants need the extra 1x1 that re-fuses the bias with C3:
                #   fuse = 1x1([C3, δ]) → C3
                self.ctm_c3_res['fuse'] = nn.Sequential(
                    nn.Conv2d(2 * hidden_dim, hidden_dim, 1), nn.SiLU())
            else:
                # fpn variant: delta goes through no fusion conv at all, it is the fourth input.
                # only the final 1x1 of delta is zero-initialised, so training starts with
                # delta == 0 and a constantly zero fourth path, exactly the three-path baseline;
                # SiLU'(0) = 0.5 keeps the gradient neither zero nor BN-amplified, while u1/u2
                # keep their default init because they are delta's internal construction
                nn.init.zeros_(self.ctm_c3_res['out'][0].weight)
                nn.init.zeros_(self.ctm_c3_res['out'][0].bias)

        # ---- A2: alignment state to fusion context, one module per level ----
        self.ctm_ctx_1 = None
        self.ctm_xfer_proj = None
        if self.ctm_fuse_ctx and self.ctm_fuse_src == 'attn':
            # a@V content -> ch channels, the same width as A2 to keep the A/B clean; one
            # projection shared by every level
            from src.zoo.ctm.align_modulate import AttnTransferProj
            self.ctm_xfer_proj = AttnTransferProj(self.ctm_fuse_attn_dv,
                                                  ch=self.ctm_fuse_ctx_ch)
        elif self.ctm_fuse_ctx:
            from src.zoo.ctm.align_modulate import AlignContextNet, normalize_signals
            _ctx_sig = (normalize_signals(ctm_fuse_ctx_signals)
                        if ctm_fuse_ctx_signals is not None else self.ctm_mod_signals)
            if not _ctx_sig:
                raise ValueError('ctm_fuse_ctx=True 但 A2 没有任何信号可用'
                                 '（检查 ctm_fuse_ctx_signals / ctm_mod_signals）')
            self.ctm_fuse_ctx_signals = tuple(_ctx_sig)
            _dmax_ctx = (float(ctm_shift_dmax) if ctm_shift_dmax
                         else float(max(ctm_shift_cells)))
            self.ctm_ctx_1 = nn.ModuleDict({
                str(_i): AlignContextNet(_ctx_sig, ch=self.ctm_fuse_ctx_ch,
                                         dmax=_dmax_ctx)
                for _i in self.ctm_fuse_ctx_levels})

        # top-down fpn
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _i in range(len(in_channels) - 1, 0, -1):
            self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
            # this FPN step consumes level (_i - 1)
            _c = (self.ctm_fuse_ctx_ch
                  if (self.ctm_fuse_ctx and (_i - 1) in self.ctm_fuse_ctx_levels) else 0)
            # fpn variant: the C3 bias is the fourth path of this block's concat, so the input
            # grows by hidden_dim, and only where (_i - 1) == 0, the step that consumes C3. a@V
            # is full resolution only at C3 and the other levels have no bias, so they must not
            # widen. changing the channel budget breaks old checkpoint shapes, so train afresh
            _d = (hidden_dim if (self.ctm_c3_fpn and (_i - 1) == 0) else 0)
            self.fpn_blocks.append(
                CSPRepLayer(hidden_dim * 3 + _c + _d, hidden_dim, round(3 * depth_mult),
                            act=act, expansion=expansion)
            )

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _i in range(len(in_channels) - 1):
            self.downsample_convs.append(
                ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            # this PAN step consumes level (_i + 1)
            _c = (self.ctm_fuse_ctx_ch
                  if (self.ctm_fuse_ctx and (_i + 1) in self.ctm_fuse_ctx_levels) else 0)
            self.pan_blocks.append(
                CSPRepLayer(hidden_dim * 3 + _c, hidden_dim, round(3 * depth_mult),
                            act=act, expansion=expansion)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        if self.eval_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_size[1] // stride, self.eval_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)
                # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        '''
        '''
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    # ============ forward: projection -> alignment -> MSFI -> FPN/PAN ============
    def _ctm_cond_region(self, lvl):
        """bidirectional alignment condition per region, detached, as a dict.

        dxdy is [B,R,2] in raw cells (x, y), with lam1/lam2/agree/lam [B,R]. lam1 and lam2 are
        directional confidences from cross-modal attention sharpness (RGB->IR and IR->RGB),
        agree = sum(wb * inl) counts inlier agreement, and lam contracts the geometric readout
        (larger means more trustworthy). ctm_mod_signals decides which of them reach the net.
        """
        if self.ctm_aligner is None:
            return None
        info = getattr(self.ctm_aligner, 'align_info', None) or {}
        if str(getattr(self, 'ctm_inject_round', 'last')) == 'first':
            _dr = info.get('disp_regions_all')
            if _dr:
                d = _dr[0]
            else:
                d = info.get('disp_regions')
        else:
            d = info.get('disp_regions')
        if d is None:
            return None
        B, R = d.shape[0], d.shape[1]
        o = torch.ones(B, R, device=d.device, dtype=d.dtype)

        def _f(t):
            return t.detach().reshape(B, R) if torch.is_tensor(t) else o

        return {
            'dxdy': d.detach(),
            'lam1': _f(info.get('sharp1')),
            'lam2': _f(info.get('sharp2')),
            'agree': _f(info.get('region_agree')),
            'lam': _f(info.get('lam')),
        }

    def _ctm_pick_round(self, fn, *args):
        """call final_shift_cells or final_crop_cells for the round ctm_inject_round selects,
        tolerating implementations whose signature has no t argument."""
        if str(getattr(self, 'ctm_inject_round', 'last')) == 'first':
            try:
                return fn(*args, t=0)
            except TypeError:
                pass
        return fn(*args)

    def _ctm_region_fields(self, lvl, ref):
        """lift the module's region-level alignment state to this level's resolution.

        returns (U, flow, cw), or (None, None, None) when it is unavailable.
        U    is [B,3,S,S] = [dx/Dmax, dy/Dmax, conf] upsampled bilinearly into a soft map.
        flow is [B,2,S,S] in this level's cells, constant inside a region.
        cw   is [B,1,S,S] region confidence, used to weight cross-modal content.
        convention: Samp(x, flow) computes out(i) = x(i - flow), as in _warp_rgb.
        """
        info = getattr(self.ctm_aligner, 'align_info', None) or {}
        d_reg = info.get('disp_regions', None)          # [B,R,2] in raw cells (x, y)
        conf = info.get('conf', None)                   # [B,R] ∈ [0,1]
        if str(getattr(self, 'ctm_inject_round', 'last')) == 'first':
            _dr_all, _cf_all = info.get('disp_regions_all', None), info.get('conf_all', None)
            if _dr_all:                                  # take round 1's region quantities
                d_reg = _dr_all[0]
                conf = _cf_all[0] if _cf_all else conf
        if d_reg is None or conf is None:
            return None, None, None
        B, R, _ = d_reg.shape
        G = int(round(R ** 0.5))
        S = int(ref.shape[-1])
        ratio = float(self.feat_strides[self.ctm_level]) / float(self.feat_strides[lvl])
        d = d_reg.reshape(B, G, G, 2).permute(0, 3, 1, 2).contiguous() * float(ratio)
        c = conf.reshape(B, 1, G, G).contiguous()
        dmax = max(float(getattr(self.ctm_aligner, 'shift_dmax', 1.0)), 1e-6)
        U = torch.cat([d / dmax, c], dim=1)                                          # [B,3,G,G]
        U = F.interpolate(U, size=(S, S), mode='bilinear', align_corners=False)
        flow = F.interpolate(d, size=(S, S), mode='bilinear', align_corners=False)   # smooth flow, no seams
        cw = F.interpolate(c, size=(S, S), mode='bilinear', align_corners=False)     # smooth confidence
        # all three are detached: the injection only reads the alignment state, so the detection
        # loss must not flow back into the aligner, which is driven by the regression loss alone;
        # the injection convs themselves are still trained by the detection loss
        return U.detach(), flow.detach(), cw.detach()

    @staticmethod
    def _ctm_sample_by_flow(x, flow):
        """sample x by the flow field: out(i) = x(i - flow), bilinear with zero padding.

        flow is geometry only and receives no gradient.
        """
        B, C, H, W = x.shape
        dev, dt = x.device, x.dtype
        gx = torch.arange(W, device=dev, dtype=dt)
        gy = torch.arange(H, device=dev, dtype=dt)
        nx = ((2.0 * gx + 1.0) / float(W) - 1.0).view(1, 1, W).expand(B, H, W)
        ny = ((2.0 * gy + 1.0) / float(H) - 1.0).view(1, H, 1).expand(B, H, W)
        fx = flow[:, 0].detach()
        fy = flow[:, 1].detach()
        grid = torch.stack([nx - 2.0 * fx / float(W), ny - 2.0 * fy / float(H)], dim=-1)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

    def _warp_rgb(self, x, shift_cells, pad='zeros'):
        """translate the content of x ([B,C,H,W]) by shift_cells, in this level's cells.

        convention: out(i) = in(i - shift), so shift > 0 moves content right and down. with
        align_corners=False the index maps to (2*idx+1)/S - 1 and the whole grid is offset by
        2*shift/S. whatever leaves the frame is filled by grid_sample: zeros (default) or border.
        """
        B, C, H, W = x.shape
        dev, dt = x.device, x.dtype
        gx = torch.arange(W, device=dev, dtype=dt)
        gy = torch.arange(H, device=dev, dtype=dt)
        nx = ((2.0 * gx + 1.0) / float(W) - 1.0).view(1, 1, W).expand(B, H, W)
        ny = ((2.0 * gy + 1.0) / float(H) - 1.0).view(1, H, 1).expand(B, H, W)
        sx = shift_cells[:, 0].view(B, 1, 1)          # x, the column direction
        sy = shift_cells[:, 1].view(B, 1, 1)          # y, the row direction
        grid = torch.stack([nx - 2.0 * sx / float(W), ny - 2.0 * sy / float(H)], dim=-1)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode=pad, align_corners=False)

    def forward(self, feats0, feats1):
        """dual-branch fusion forward (RGB is proj_feats_1, IR is proj_feats_0).

        projects both branches, runs ctm_aligner on the ctm_level features, then MSFI, then
        FPN/PAN. ctm_align_before_fuse=False disables only the geometric warp and the gate, so
        in region mode FiLM and the A2 context keep training during warmup; True warps RGB by
        the module's final estimate into the IR frame, where the labels already live, so IR
        stays bit-exact and no label changes. only content moves, with no crop and no rescale,
        so semantics and effective stride are preserved. the shift is a discrete estimate with
        no gradient through it, so the aligner is driven by the regression loss alone.
        """

        assert len(feats0) == len(self.in_channels)
        assert len(feats1) == len(self.in_channels)
        # ---- project both backbone outputs (IR -> proj_feats_0, RGB -> proj_feats_1) ----
        proj_feats_0 = [self.input_proj[i](feat0) for i, feat0 in enumerate(feats0)]
        proj_feats_1 = [self.input_proj_1[i](feat1) for i, feat1 in enumerate(feats1)]

        self._ctm_ctx = {}      # A2: this frame's alignment context per level, empty when off




        if self.use_ctm and self.ctm_aligner is not None:
            # read the ctm_level 1x1 features and feed them to the aligner, whose output is
            # (dx, dy) in pixels. the aligner has its own projection: its input is the detached
            # backbone feature, so the alignment loss stays off the backbone, while ctm_proj
            # itself is not detached and is trained by the alignment loss alone
            if getattr(self, 'ctm_proj_0', None) is not None:
                # ctm_detach_backbone=False lets alignment and v-branch gradients reach the backbone
                _bb_ir = feats0[self.ctm_level]
                _bb_rgb = feats1[self.ctm_level]
                if self.ctm_detach_backbone:
                    _bb_ir, _bb_rgb = _bb_ir.detach(), _bb_rgb.detach()
                _f_ir = self.ctm_proj_0(_bb_ir)
                _f_rgb = self.ctm_proj_1(_bb_rgb)
            else:
                _f_rgb = proj_feats_1[self.ctm_level]
                _f_ir = proj_feats_0[self.ctm_level]
                if getattr(self, 'ctm_detach_feat', False):
                    _f_rgb, _f_ir = _f_rgb.detach(), _f_ir.detach()
            _kw = {}
            if hasattr(self.ctm_aligner, 'dense_sigma'):
                _kw['gt_shift'] = getattr(self, '_ctm_shift_gt_cells', None)
            # aligner output: [B,2] = (dx, dy) in pixels
            self.ctm_aligner._obj_mask = getattr(self, '_ctm_obj_mask', None)
            self._ctm_disp_px = self.ctm_aligner(_f_rgb, _f_ir, **_kw)
            self._ctm_align_info = self.ctm_aligner.align_info

            # ---- 2.6 align before fusion: warp RGB only, black fill, IR bit-exact ----
            # why only RGB: detection labels are anchored on the IR crop window
            # (_cx = (bx*W - _M)/Wc in the synthesis), so the IR frame is the label frame.
            # leaving IR alone keeps labels, anchors and scale priors valid and loses no target;
            # only RGB is translated, and whatever leaves the frame goes black, which reads as
            # 'no corresponding data here'. the shift converts per level by physical size,
            # k_L = k * stride_ctm / stride_L, kept fractional so the residual survives. it
            # comes from the module's own readout, final_shift_cells(), gated by
            # ctm_align_before_fuse. there is no GT pre-alignment: warmup disables geometry only,
            # while FiLM and the A2 context keep acting. note the aligner still reads unwarped
            # features, so its supervision is unchanged
            _sh, _src = None, None
            # clear last step's leftover diagnostics (crop mode uses _ctm_fuse_crop/_ctm_fuse_L)
            self._ctm_fuse_shift, self._ctm_fuse_src = None, None
            self._ctm_fuse_crop, self._ctm_fuse_L = None, None
            # the modulator diagnostics must be cleared too, otherwise the ones left by the
            # dummy forward in setup(), run while ctm_align_before_fuse still had its yml value,
            # would be re-reported every step and look like the gate and FiLM stayed active
            for _md in (self.ctm_mod_0, self.ctm_mod_1, self.ctm_gate_1):
                if _md is not None:
                    for _m in _md.values():
                        _m.last_film = None
                        _m.last_gate = None
            # ctm_align_before_fuse gates only the geometric warp and the gate; in region mode
            # FiLM and the A2 context always act, warmup included, so switching the alignment on
            # does not add a second jolt from FiLM or ctx suddenly activating
            if (self.ctm_align_before_fuse
                    or str(getattr(self, 'ctm_align_mode', 'warp')) == 'region'):
                _mode = str(getattr(self, 'ctm_align_mode', 'warp'))
                if _mode == 'region' and self.ctm_mod_0 is not None:
                    # ---- region mode: hard geometric warp, plus FiLM, plus the fusion-level gate ----
                    #   f1_a(i) = f1(i - flow), a single resampling with no blending at all
                    #   f1' = r * FiLM(f1_a) and f0' = FiLM(f0), where r in (0,1) is predicted
                    #   from reliability measures only, i.e. 'how far to trust RGB evidence here'
                    _did = False
                    _warp_rgb_on = bool(getattr(self, 'ctm_align_warp_rgb', False))
                    _warped = False
                    _gated = False
                    _flow_mean = None
                    _warp_lvls = set(int(v) for v in self.ctm_align_levels)
                    for _lvl in self.ctm_mod_levels:
                        _f0, _f1 = proj_feats_0[_lvl], proj_feats_1[_lvl]
                        _U, _flow, _cw = self._ctm_region_fields(_lvl, _f0)
                        if _U is None:
                            continue
                        # (1) the region flow moves RGB into the IR frame: f1_a(i) = f1(i - flow)
                        _f1_a = _f1
                        _warp_here = (_warp_rgb_on and (int(_lvl) in _warp_lvls)
                                      and bool(self.ctm_align_before_fuse))
                        if _warp_here and float(_flow.abs().max()) > 1e-3:
                            _f1_a = self._ctm_sample_by_flow(_f1, _flow)
                            _warped = True
                            _flow_mean = (_flow.mean(dim=(2, 3)) if _flow_mean is None
                                          else _flow_mean)
                        _k = str(int(_lvl))
                        # bidirectional alignment condition per region, all detached back to the aligner
                        _cond = self._ctm_cond_region(_lvl)
                        if _cond is not None:
                            _R = int(_cond['dxdy'].shape[1])
                            _ratio = (float(self.feat_strides[self.ctm_level])
                                      / float(self.feat_strides[_lvl]))
                            _S = int(_f0.shape[-1])
                            # modulation only, no injection: IR = FiLM(f0), RGB = r * FiLM(warped f1)
                            proj_feats_0[_lvl] = self.ctm_mod_0[_k](_f0, _cond, _S, _R, _ratio)
                            _f1m = self.ctm_mod_1[_k](_f1_a, _cond, _S, _R, _ratio)
                            # (2) fusion-level reliability gate: weights aligned RGB evidence, not geometry
                            if (_warp_here and self.ctm_gate_1 is not None
                                    and _k in self.ctm_gate_1):
                                _f1m = _f1m * self.ctm_gate_1[_k](_cond, _S, _R, _ratio)
                                _gated = True
                            proj_feats_1[_lvl] = _f1m
                        else:
                            proj_feats_0[_lvl] = _f0
                            proj_feats_1[_lvl] = _f1_a
                        _did = True
                    if _did:
                        self._ctm_fuse_src = ('region' + ('+warp_rgb' if _warped else '')
                                              + ('+gate' if _gated else ''))
                    else:
                        self._ctm_fuse_src = 'region(no-op)'
                    if _flow_mean is not None:
                        self._ctm_fuse_shift = _flow_mean.detach()
                    self._ctm_fuse_levels = list(self.ctm_align_levels)
                elif _mode == 'crop' and hasattr(self.ctm_aligner, 'align_pair'):
                    # ---- crop injection, the old behaviour: integer-cell window for both branches,
                    #      then resize back. this is the same operation as the module's readout and
                    #      the image-level synthesis. known cost: IR moves too, so the label frame is
                    #      disturbed, and the second resample scales by m = S/L (1.039 at |k|=3,
                    #      S=80), so the effective stride goes from 8 to 8.31 while labels and
                    #      anchors still assume 8
                    _st_ctm = float(self.feat_strides[self.ctm_level])
                    for _lvl in self.ctm_align_levels:
                        _S = int(proj_feats_1[_lvl].shape[-1])
                        _kk = None
                        if hasattr(self.ctm_aligner, 'final_crop_cells'):
                            _kk = self._ctm_pick_round(self.ctm_aligner.final_crop_cells, _S)
                        if _kk is None or float(_kk.abs().max()) < 0.5:
                            continue
                        _wr, _wi, _Lw = self.ctm_aligner.align_pair(
                            proj_feats_1[_lvl], proj_feats_0[_lvl], _kk)
                        proj_feats_1[_lvl], proj_feats_0[_lvl] = _wr, _wi
                        self._ctm_fuse_crop, self._ctm_fuse_L = _kk.detach(), int(_Lw)
                        self._ctm_fuse_shift = _kk.detach()          # kept for tools reading the old name
                        self._ctm_fuse_src = 'crop'
                        self._ctm_fuse_levels = list(self.ctm_align_levels)
                    if self._ctm_fuse_src is None:
                        self._ctm_fuse_src = 'crop(no-op)'
                else:
                    # ---- current implementation: warp RGB only, IR bit-exact ----
                    if hasattr(self.ctm_aligner, 'final_shift_cells'):
                        _sh = self._ctm_pick_round(self.ctm_aligner.final_shift_cells)
                    _src = 'readout'
                    if _sh is not None and float(_sh.abs().max()) > 1e-3:
                        _st_ctm = float(self.feat_strides[self.ctm_level])
                        for _lvl in self.ctm_align_levels:
                            _ratio = _st_ctm / float(self.feat_strides[_lvl])
                            proj_feats_1[_lvl] = self._warp_rgb(proj_feats_1[_lvl], _sh * _ratio,
                                                                pad=self.ctm_align_pad)
                        self._ctm_fuse_shift = _sh.detach()
                        self._ctm_fuse_src = _src
                        self._ctm_fuse_levels = list(self.ctm_align_levels)


        # ---- 2.7 A2: alignment context per level, consumed by the FPN/PAN concat ----
        # only meaningful when the alignment really happened, otherwise A describes an alignment
        # that never took place, which hands the net a false prior -- what the first N epochs
        # would otherwise see
        if self.ctm_fuse_ctx:
            if self.ctm_fuse_src == 'attn':
                # a@V: corresponding content of both branches -> upsample -> squeeze to ch -> inject
                _info_x = getattr(self.ctm_aligner, 'align_info', None) or {}
                _x1, _x2 = _info_x.get('xfer_r2i'), _info_x.get('xfer_i2r')
                if _x1 is not None and _x2 is not None:
                    for _lvl in self.ctm_fuse_ctx_levels:
                        _Sc = int(proj_feats_0[_lvl].shape[-1])
                        _a = F.interpolate(_x1, size=(_Sc, _Sc), mode='bilinear',
                                           align_corners=False)
                        _b = F.interpolate(_x2, size=(_Sc, _Sc), mode='bilinear',
                                           align_corners=False)
                        self._ctm_ctx[_lvl] = self.ctm_xfer_proj(
                            torch.cat([_a, _b], dim=1))
            else:
                _cond_c = self._ctm_cond_region(self.ctm_level)
                if _cond_c is not None:
                    _Rc = int(_cond_c['dxdy'].shape[1])
                    for _lvl in self.ctm_fuse_ctx_levels:
                        _Sc = int(proj_feats_0[_lvl].shape[-1])
                        _rc = (float(self.feat_strides[self.ctm_level])
                               / float(self.feat_strides[_lvl]))
                        self._ctm_ctx[_lvl] = self.ctm_ctx_1[str(_lvl)](
                            _cond_c, _Sc, _Rc, _rc)

        # ---- 2.8 pre-fusion cross-modal enhancement (residual form) ----
        #   rgb' = rgb + branch([rgb, rgb<-ir])
        #   ir'  = ir  + branch([ir,  ir<-rgb])
        #   zero-initialised branches, so training starts exactly as if there were no enhancement
        if self.ctm_xfer_enh is not None:
            if getattr(self, '_ctm_enh_dbg', False):
                self._xfer_enh_d = {}
            _info_e = getattr(self.ctm_aligner, 'align_info', None) or {}
            _xe1, _xe2 = _info_e.get('xfer_r2i'), _info_e.get('xfer_i2r')
            if _xe1 is not None and _xe2 is not None:
                for _lvl in self.ctm_xfer_enh_levels:
                    _Se = int(proj_feats_0[_lvl].shape[-1])
                    _ea = F.interpolate(_xe1, size=(_Se, _Se), mode='bilinear',
                                        align_corners=False)
                    _eb = F.interpolate(_xe2, size=(_Se, _Se), mode='bilinear',
                                        align_corners=False)
                    _d1 = self.ctm_xfer_enh['rgb'](
                        torch.cat([proj_feats_1[_lvl], _ea], dim=1))
                    _d2 = self.ctm_xfer_enh['ir'](
                        torch.cat([proj_feats_0[_lvl], _eb], dim=1))
                    proj_feats_1[_lvl] = proj_feats_1[_lvl] + _d1
                    proj_feats_0[_lvl] = proj_feats_0[_lvl] + _d2
                    if getattr(self, '_ctm_enh_dbg', False):
                        self._xfer_enh_d[_lvl] = (_d1.detach(), _d2.detach())

        # ---- 2.5 MSFI: per-modality transformer refinement on the already aligned pair ----
        if self.num_encoder_layers > 0:
            for i, enc_i in enumerate(self.use_encoder_idx):
                h, w = proj_feats_0[enc_i].shape[2:]
                src0 = proj_feats_0[enc_i].flatten(2).permute(0, 2, 1)   # IR, stays put
                src1 = proj_feats_1[enc_i].flatten(2).permute(0, 2, 1)   # RGB, already aligned
                if self.training or self.eval_size is None:
                    pos = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src0.device)
                else:
                    pos = getattr(self, f'pos_embed{enc_i}', None).to(src0.device)
                m0 = self.encoder[i](src0, pos_embed=pos)
                proj_feats_0[enc_i] = m0.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()
                m1 = self.encoder_1[i](src1, pos_embed=pos)
                proj_feats_1[enc_i] = m1.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # ---- 2.9 C3 cross-modal bias for ctm_c3_inject='fpn' ----
        #   u1 = SiLU(1x1([ RGB<-IR content ; IR content here ]))
        #   u2 = SiLU(1x1([ IR<-RGB content ; RGB content here ]))
        #   delta = SiLU(1x1([ u1 ; u2 ])), the bias term itself
        # u1 and u2 are kept exactly as in the old variants: the bias is still learned from the
        # pair (corresponding content, own-modality content). only the last step differs, since
        # the old variants also ran fuse = 1x1([C3, delta]) to blend the bias with proj(z0),
        # while here delta is the fourth FPN path unchanged. dropping that fuse matters because
        # one 1x1 then had to decide both how much delta and how much C3 to keep, entangled with
        # the rest of the detection loss and not identifiable; instead the CSP block now competes
        # across three plus one paths per channel. C3 only, since a@V is full resolution only
        # there (see ctm_xfer_enh_levels), and the zero-initialised 'out' means the start is
        # exactly the three-path baseline
        self._ctm_fpn_delta = None
        if self.ctm_c3_fpn:
            _info_d = getattr(self.ctm_aligner, 'align_info', None) or {}
            _xd_r, _xd_i = _info_d.get('xfer_r2i'), _info_d.get('xfer_i2r')
            if _xd_r is not None and _xd_i is not None:
                # target size is the C3 projection feature, which varies with multi_scale
                _Hd, _Wd = proj_feats_0[0].shape[-2:]
                _sd_r = F.interpolate(_xd_r, size=(_Hd, _Wd), mode='bilinear',
                                      align_corners=False)
                _sd_i = F.interpolate(_xd_i, size=(_Hd, _Wd), mode='bilinear',
                                      align_corners=False)
                # u1: 'IR content at RGB positions' x 'IR at IR positions' (proj_feats_0 is IR)
                _ud_1 = self.ctm_c3_res['u1'](
                    torch.concat([_sd_r, proj_feats_0[0]], dim=1))
                # u2: 'RGB content at IR positions' x 'RGB at RGB positions' (proj_feats_1 is RGB)
                _ud_2 = self.ctm_c3_res['u2'](
                    torch.concat([_sd_i, proj_feats_1[0]], dim=1))
                self._ctm_fpn_delta = self.ctm_c3_res['out'](
                    torch.concat([_ud_1, _ud_2], dim=1))

        # ---- 3. static FPN + PAN fusion (concat + CSP), unchanged from the MSFI stage ----
        inner_outs = [proj_feats_1[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats_1[idx - 1]
            feat_low_1 = proj_feats_0[idx - 1]
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh

            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='nearest')
            _ins = [upsample_feat, feat_low, feat_low_1]
            if self.ctm_fuse_ctx and (idx - 1) in self.ctm_fuse_ctx_levels:
                _A = self._ctm_ctx.get(idx - 1)
                if _A is None:
                    _A = feat_low.new_zeros(feat_low.shape[0], self.ctm_fuse_ctx_ch,
                                            feat_low.shape[2], feat_low.shape[3])
                _ins.append(_A)
            # fourth path: the C3 cross-modal bias, present only at the C3 step and matched by
            # the in_channels budget in __init__. the concat order is
            # [upsample ; RGB ; IR] + (A2 ctx) + (bias) and must follow that budget, or the
            # shapes will not line up
            if self.ctm_c3_fpn and (idx - 1) == 0:
                _D = self._ctm_fpn_delta
                if _D is None:
                    # zero-fill when a@V is unavailable (use_xfer off, or a degenerate module),
                    # because the channel count has to stay constant; zero is what the
                    # zero-initialised branch would output, i.e. 'this path says nothing'
                    _D = feat_low.new_zeros(feat_low.shape[0], self.hidden_dim,
                                            feat_low.shape[2], feat_low.shape[3])
                elif _D.shape[-2:] != feat_low.shape[-2:]:
                    _D = F.interpolate(_D, size=feat_low.shape[-2:], mode='bilinear',
                                       align_corners=False)
                _ins.append(_D)
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](
                torch.concat(_ins, dim=1))
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height_0 = inner_outs[idx + 1]
            feat_height_1 = proj_feats_0[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            _ins = [downsample_feat, feat_height_0, feat_height_1]
            if self.ctm_fuse_ctx and (idx + 1) in self.ctm_fuse_ctx_levels:
                _A = self._ctm_ctx.get(idx + 1)
                if _A is None:
                    _A = feat_height_1.new_zeros(
                        feat_height_1.shape[0], self.ctm_fuse_ctx_ch,
                        feat_height_1.shape[2], feat_height_1.shape[3])
                _ins.append(_A)
            out = self.pan_blocks[idx](torch.concat(_ins, dim=1))
            outs.append(out)

        # ---- 3.5 old injection points for the C3 bias (ctm_c3_inject 'encoder' or 'decoder') ----
        #   u1, u2 and delta are exactly as in 2.9; only the last step differs, since these
        #   variants run fuse = 1x1([C3, delta]) to blend the bias with proj(z0) again, while
        #   2.9 feeds delta in unchanged as the fourth FPN path. the 'fpn' variant never reaches
        #   here, or the same level would be injected twice.
        #   u1 = 1x1([xfer_r2i, IR@C3])  : IR content at RGB positions x IR content at IR positions
        #   u2 = 1x1([xfer_i2r, RGB@C3]) : RGB content at IR positions x RGB at RGB positions
        if self.ctm_c3_res is not None and not self.ctm_c3_fpn:
            _ai = getattr(self.ctm_aligner, 'align_info', None) or {}
            _xr, _xi = _ai.get('xfer_r2i'), _ai.get('xfer_i2r')
            if _xr is not None and _xi is not None:
                _H0, _W0 = outs[0].shape[-2:]
                _sr = F.interpolate(_xr, size=(_H0, _W0), mode='bilinear', align_corners=False)
                _si = F.interpolate(_xi, size=(_H0, _W0), mode='bilinear', align_corners=False)
                _u1 = self.ctm_c3_res['u1'](torch.concat([_sr, proj_feats_0[0]], dim=1))
                _u2 = self.ctm_c3_res['u2'](torch.concat([_si, proj_feats_1[0]], dim=1))
                _d = self.ctm_c3_res['out'](torch.concat([_u1, _u2], dim=1))
                if self.ctm_c3_inject == 'decoder':
                    # hand it to the decoder, which fuses after input_proj (1x1 conv + BN), so the
                    # bias is not re-normalised by BN
                    self.ctm_c3_pending = {'delta': _d, 'fuse': self.ctm_c3_res['fuse']}
                else:
                    # concat + Conv1x1 + SiLU fusion, which is the default before input_proj
                    self.ctm_c3_pending = None
                    outs[0] = self.ctm_c3_res['fuse'](torch.concat([outs[0], _d], dim=1))

        # sanitise the encoder outputs so NaN cannot poison the decoder
        for i, o in enumerate(outs):
            if not torch.isfinite(o).all():
                print(f"  ⚠️ CTM-debug: encoder.outs[{i}] 含 NaN/Inf (nan={torch.isnan(o).sum().item()}) → 已消毒")
                outs[i] = torch.nan_to_num(o, nan=0.0)
        return outs

    def get_ctm_losses(self):
        """alignment supervision: displacement regression, compared in cells.

        the module outputs [B,2] in [0,1] (0.5 = no shift), so d_cells = (n - 0.5) * 2 * Dmax.
        a round's input features are already cropped by cum_k_t cells, which makes that round's
        readout the residual offset, yet the module reports the cumulative best estimate
        out_t = cum_k_t + r_t, so the target is always gt itself and the reset-by-displacement
        bookkeeping is built into the structure (r_t is effectively supervised against
gt - cum_k_t).

          loss_ctm_disp        whole-shift SmoothL1, averaged over the T rounds
          loss_ctm_disp_region per-region SmoothL1, per round since the grids differ

        diagnostics (weight 0): the ctm_* keys returned below.
        """
        losses = {}
        if not self.use_ctm or self.ctm_aligner is None:
            return losses
        ctm = self.ctm_aligner
        if not hasattr(ctm, '_disp_norm_all'):
            # ---- fallback for the older modules (ctm_geomattn v1, ctm_shiftnet), whose output
            # is a displacement in pixels; kept so ctm_type can be switched back for A/B, since
            # those modules would otherwise get no alignment supervision at all
            if not hasattr(self, '_ctm_shift_gt_cells') or not hasattr(ctm, '_shift_disp_px'):
                return losses
            _st = float(getattr(ctm, 'stride', 1))
            _gt_px = self._ctm_shift_gt_cells * _st
            _d_px = ctm._shift_disp_px
            losses['loss_ctm_disp'] = F.smooth_l1_loss(_d_px, _gt_px)
            _reg = ctm._shift_regions[..., -1, :] * _st
            losses['loss_ctm_disp_region'] = F.smooth_l1_loss(
                _reg, _gt_px.unsqueeze(1).expand_as(_reg))
            with torch.no_grad():
                losses['ctm_disp_err_px'] = (_d_px - _gt_px).abs().mean()
                losses['ctm_disp_acc_axis'] = (
                    (_d_px > 0).float() == (_gt_px > 0).float()).float().mean()
                losses['ctm_disp_keep'] = ctm._shift_keep.mean()
            return losses
        # fpn variant diagnostic: mean magnitude of the bias. near 0 and not growing means the
        # fourth path is unused and the CSP block degenerates to the three-path baseline, while a
        # rise over epochs means the net relies more and more on the other modality's content at
        # that position. it must sit outside the v_reg branch, which does not run when v_reg is
        # 0, and before the early return when there is no synthetic shift, so it stays visible
        _dl = getattr(self, '_ctm_fpn_delta', None)
        if _dl is not None:
            losses['ctm_c3_delta_abs'] = _dl.detach().abs().mean()

        # V regulariser: keep V's energy off the border and away from a few concentrated spots
        if ctm is not None and float(getattr(self, 'ctm_v_reg', 0.0)) > 0:
            _x1 = getattr(ctm, '_xferv_r2i', None)
            _x2 = getattr(ctm, '_xferv_i2r', None)
            if _x1 is not None or _x2 is not None:
                _vr = ctm._v_reg_loss(_x1, _x2)
                if _vr is not None:
                    losses['loss_ctm_vreg'] = float(self.ctm_v_reg) * _vr

        if not hasattr(self, '_ctm_shift_gt_cells'):
            return losses
        stride = float(getattr(ctm, 'stride', 1))
        gt = self._ctm_shift_gt_cells                                  # [B,2] cells, signed
        # recover cells from the module's normalised output, the same source as the printed values
        cells = ctm.cells_from_norm(ctm._disp_norm_all)                # [B,2,T]
        losses['loss_ctm_disp'] = F.smooth_l1_loss(
            cells, gt.unsqueeze(-1).expand_as(cells))
        rl = getattr(ctm, '_region_norm_list', None)
        if rl:
            # only over regions covered by a target box (rl and _region_obj_mask_list per round)
            _oml = getattr(ctm, '_region_obj_mask_list', None) or []
            per = []
            for _i, rn in enumerate(rl):                              # rn: [B,R_t,2]
                rc = ctm.cells_from_norm(rn)
                _e = F.smooth_l1_loss(rc, gt.unsqueeze(1).expand_as(rc),
                                      reduction='none').mean(-1)      # [B,R]
                if _i < len(_oml) and _oml[_i] is not None:
                    # [B,G,G] -> [B,R] in row-major order, matching the region order of region_norm
                    _w = _oml[_i].reshape(_e.shape[0], -1).to(_e.dtype)
                    if _w.shape[1] != _e.shape[1]:
                        _w = None
                if _i < len(_oml) and _oml[_i] is not None and _w is not None:
                    _num = (_e * _w).sum(-1)                          # [B]
                    _den = _w.sum(-1)                                 # [B]
                    _ok = _den > 0
                    per.append((_num[_ok] / _den[_ok]).mean() if bool(_ok.any())
                               else _num.new_zeros(()))
                else:
                    per.append(_e.mean())
            losses['loss_ctm_disp_region'] = torch.stack(per).mean()

        with torch.no_grad():
            last = cells[..., -1]
            losses['ctm_disp_err_px'] = (last - gt).abs().mean() * stride
            if cells.shape[-1] > 1:      # diagnostic: round-1 error, the cost of injecting round 1
                losses['ctm_disp_err_px_t0'] = (cells[..., 0] - gt).abs().mean() * stride
            losses['ctm_disp_err_x'] = (last[:, 0] - gt[:, 0]).abs().mean() * stride
            losses['ctm_disp_err_y'] = (last[:, 1] - gt[:, 1]).abs().mean() * stride
            losses['ctm_disp_acc_axis'] = (
                (last > 0).float() == (gt > 0).float()).float().mean()
            losses['ctm_disp_keep'] = ctm._shift_keep.mean()
            _ca = getattr(ctm, '_crop_acc_all', None)
            if _ca is not None:
                losses['ctm_crop_cells'] = _ca.abs().mean()            # cumulative cells cropped
            _shp = getattr(ctm, '_sharp_lam1', None)
            if _shp is not None:
                losses['ctm_attn_sharp'] = _shp.mean()
                losses['ctm_geom_lam'] = ctm._region_lam.mean()
                losses['ctm_geom_conf'] = ctm._shift_conf.mean()
                losses['ctm_geom_inlier'] = ctm._region_agree.mean()
            _lg = getattr(ctm, 'attn_gain', None)
            if _lg is not None:
                losses['ctm_logit_gain'] = _lg.detach()
            _psc = getattr(ctm, 'pe_scale', None)
            if _psc is not None:
                losses['ctm_pe_scale'] = _psc.detach()
            _att = getattr(ctm, '_attn_rgb_all', None)
            if _att is not None:
                _L = _att.shape[1]
                _p = _att / (_att.sum(dim=1, keepdim=True) + 1e-12)
                losses['ctm_attn_conc'] = (
                    1.0 - (-(_p * torch.log(_p + 1e-12)).sum(dim=1) / math.log(_L))).mean()

            # modulator diagnostics (weight 0): gate_align_mean is the mean of the fusion-level
            # reliability gate r, i.e. the average weight of aligned RGB evidence, so a fall means
            # the net is using less of it; film_gamma_* is the per-channel FiLM scale (starts at 1
            # with std about 0.001) and film_beta_std the per-channel offset (starts at 0)
            _gts, _gms, _bms = [], [], []
            for _md in (getattr(self, 'ctm_mod_0', None), getattr(self, 'ctm_mod_1', None), getattr(self, 'ctm_gate_1', None)):
                if _md is None:
                    continue
                for _m in _md.values():
                    if getattr(_m, 'last_gate', None) is not None:
                        _gts.append(_m.last_gate.float().mean().detach())
                    if getattr(_m, 'last_film', None) is not None:
                        _gms.append(_m.last_film[0].float())
                        _bms.append(_m.last_film[1].float())
            if _gts:
                losses['ctm_gate_align_mean'] = torch.stack(_gts).mean()
            if _gms:
                _G, _B = torch.stack(_gms), torch.stack(_bms)
                losses['ctm_film_gamma_mean'] = _G.mean()
                losses['ctm_film_gamma_std'] = _G.std()
                losses['ctm_film_beta_std'] = _B.std()

            # per-level statistics, since a cross-level average hides which level is moving
            for _lv in (getattr(self, 'ctm_mod_levels', None) or ()):
                _lv = int(_lv)
                _key = str(_lv)
                _gs, _Gl, _Bl = [], [], []
                for _md in (getattr(self, 'ctm_mod_0', None), getattr(self, 'ctm_mod_1', None), getattr(self, 'ctm_gate_1', None)):
                    if _md is None or _key not in _md:
                        continue
                    _m = _md[_key]
                    if getattr(_m, 'last_gate', None) is not None:
                        _gs.append(_m.last_gate.float().mean().detach())
                    if getattr(_m, 'last_film', None) is not None:
                        _Gl.append(_m.last_film[0].float())
                        _Bl.append(_m.last_film[1].float())
                if _gs:
                    losses['ctm_gate_align_mean_l%d' % _lv] = torch.stack(_gs).mean()
                if _Gl:
                    _GG, _BB = torch.stack(_Gl), torch.stack(_Bl)
                    losses['ctm_film_gamma_mean_l%d' % _lv] = _GG.mean()
                    losses['ctm_film_gamma_std_l%d' % _lv] = _GG.std()
                    losses['ctm_film_beta_std_l%d' % _lv] = _BB.std()
        return losses
