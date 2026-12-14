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
    """纯贪心反推动作标签（最简单版本）：给定 GT 相似变换（tx,ty,th,sx,sy 各 [B]），
    从 (0,0,0,1,1) 出发，每步选使"状态+动作增量→GT"误差最小的动作。

    纯贪心 argmin：无顺序偏置、无屏蔽缩放、无显式 STOP 阈值、无互逆振荡强制。
    STOP(idx 10, delta=0) 提供自然终结——当 residual ≤ step/2 时，任何一步移动都会
    overshoot，argmin 自然选 STOP。因此不会再有 2→3→2→3 横跳（那是 A=10 无 STOP 时的产物）。

    Args:
        gt: (tx, ty, th, sx, sy) 各 [B]（归一化坐标/弧度/比例；sx/sy 从 1 起）
    Returns:
        actions: [B, T] 每步动作 id（0..10，10=STOP）
    """
    B = gt[0].shape[0]
    device = gt[0].device
    g = torch.stack(gt, dim=1).float()                      # [B, 5]
    state = torch.zeros(B, 5, device=device)
    state[:, 3] = 1.0
    state[:, 4] = 1.0
    r0 = math.radians(rot_deg)
    deltas = torch.tensor([
        [move, 0.0, 0.0, 0.0, 0.0],        # 0 左移
        [-move, 0.0, 0.0, 0.0, 0.0],       # 1 右移
        [0.0, move, 0.0, 0.0, 0.0],        # 2 上移
        [0.0, -move, 0.0, 0.0, 0.0],       # 3 下移
        [0.0, 0.0, -r0, 0.0, 0.0],         # 4 顺时针
        [0.0, 0.0, r0, 0.0, 0.0],          # 5 逆时针
        [0.0, 0.0, 0.0, -scale, 0.0],      # 6 水平缩
        [0.0, 0.0, 0.0, scale, 0.0],       # 7 水平放
        [0.0, 0.0, 0.0, 0.0, -scale],      # 8 垂直缩
        [0.0, 0.0, 0.0, 0.0, scale],       # 9 垂直放
        [0.0, 0.0, 0.0, 0.0, 0.0],         # 10 结束
    ], device=device)                                        # [11, 5]
    actions = []
    stopped = torch.zeros(B, dtype=torch.bool, device=device)
    for t in range(T):
        cand = state.unsqueeze(1) + deltas.unsqueeze(0)      # [B, 11, 5]
        err = (cand - g.unsqueeze(1)).abs().sum(dim=2)       # [B, 11]
        best = err.argmin(dim=1)                             # [B]
        # STOP 终止语义：一旦某样本 STOP，后续步强制 STOP（STOP 后不应再出现动作）
        best = torch.where(stopped, torch.tensor(10, device=device), best)
        actions.append(best)
        stopped = stopped | (best == 10)
        state = cand.gather(1, best.unsqueeze(1).unsqueeze(2).expand(B, 1, 5)).squeeze(1)
    return torch.stack(actions, dim=1)                       # [B, T]

@register
class EfficientFusionEncoder(nn.Module):
    # num_classes 由顶层配置共享进来（与 criterion / decoder 同一个值，避免写死后漂移）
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
                 # ============ CTM 对齐分支：真正被读取的开关 ============
                 use_ctm=False,                # 是否启用 CTM 对齐分支
                  ctm_synth_shift='auto',       # ★ 合成错位开关，与 use_ctm 解耦：
                                                #   'auto'(默认)= 跟随 use_ctm（开则合成/关则不合）
                                                #   'on'  = 强制合成（use_ctm=False 时 = 只抖动不补偿）
                                                #   'off' = 不合成（use_ctm=True 时对齐头没有位移监督）
                 ctm_level=1,                  # CTM 读哪一层特征：0=C3(s8) 1=C4(s16) 2=C5(s32)
                 ctm_pe='none',                # CTM 位置编码: none(论文视觉默认) / custom-rotational / learnable-fourier
                 ctm_iterations=8,             # CTM 内部迭代步数（"思考"步数）
                 ctm_synch_size=64,            # 同步表征维度（out/action 各 64）
                 ctm_shift_prob=0.7,           # 训练时按此概率对 RGB 合成微不对齐（标签=是否平移）
                 ctm_shift_cells=(1, 3),      # 合成错位幅度（单位：CTM 输入层的【格】）：
                                              #   每轴 |d| 在 [min,max] 格内均匀、符号独立
                                              #   → 最小 1 格 / 最大 3 格 / 平均 2 格
                                              #   ctm_level=1(C4, stride16) → 16~48px，均值 32px
                 # ---- 对齐监督：双头 3 类方向（dx: 左/0/右, dy: 上/0/下），逐步 CrossEntropy ----
                 ctm_type='aligner',           # 'aligner'=旧的同步表征版 CTM；'shiftnet'=新的迭代位移估计
                 ctm_rounds=4,                 # shiftnet：迭代轮数（预测位移→warp→下一轮）
                 ctm_region_px=128,            # shiftnet：区域边长（像素）；128 @stride8 = 16x16 格
                 ctm_blocks=4,                 # C3 按 2x2 切 4 块（每块按一个 C4 处理，1600 token/块）
                 ctm_points=64,                # 每块均匀网格取 64 个神经点（8x8），4 块共 256
                 # ---- 纯几何注意力位移估计（ctm_type='geomattn'）----
                 ctm_dk=64,                    # q/k 投影维度（无 V：纯几何读数用不到 value）
                 ctm_q_stride=2,               # query 抽样步长（须整除 rp，保证 query 网格对称）
                 ctm_logit_gain=2.0,           # 注意力温度；太小 ⇒ 注意力近均匀 ⇒ 读数≈0
                 ctm_filter_k=2.5,             # 跨区域离群过滤：偏差 > k·MAD 丢
                 ctm_max_step=20.0,             # 单轮残差上限（格）：垃圾保护，非先验
                 ctm_cls_thr=0.5,              # 纯几何离散化成 6 类 logits 的阈值（格）
                 ctm_dense_sigma=1.0,          # 稠密对应监督的高斯目标宽度（格）；0 = 关闭
                 ctm_shift_dmax=None,           # cropalign：归一化 [0,1] 的位移标度（格）；None=取 ctm_shift_cells 上限
                 ctm_detach_feat=True,         # 喂给 CTM 的特征 detach（不让对齐损失回传骨干）
                 ctm_align_before_fuse=False,  # ★ 把 ctm_level 层（=C5）按 CTM 的裁剪切窗对齐后
                                               #   再送去 MSFI/融合（False = 旧行为：CTM 只是旁路）
                 ctm_gt_feature_scale=True,    # ★ 合成标签按 resize 放大倍率换算成【特征层真实位移】
                                               #   （原来漏了这一步：C3 差 8.5%、C5 能差 25%+）
                 ctm_align_levels=(0,),        # ★ 融合前对齐【哪几层】：只 warp RGB、IR 逐位不动
                 ctm_mod_levels=None,          # ★ 施加【调制】的层（默认=ctm_align_levels）；
                                               #   不在 ctm_align_levels 里的层只做 FiLM（无门控/warp）
                                               #   默认只对齐 C3（最浅、位移占比最大、小目标最敏感）
                 ctm_mod_signals=None,         # ★ 送进调制器的【对齐信号】子集（消融开关）：
                                               #   None = 全量 6 个（dx,dy,lam1,lam2,agree,lam）
                                               #   [dx,dy] = 只保留几何位移（消融第一组）
                                               #   []      = 不送任何对齐信息（FiLM 恒等、门控全开）
                  ctm_fuse_ctx=False,           # ★ A2：把对齐状态做成 ch 通道上下文，concat 进 FPN/PAN 融合
                  ctm_fuse_ctx_ch=32,           #   该上下文的通道数（GN→1×1→SiLU 后的宽度）
                  ctm_fuse_ctx_signals=None,    # ★ A2 用哪些量（独立于 FiLM/门控的 ctm_mod_signals）：
                                                #   None = 跟随 ctm_mod_signals（默认）
                                                #   [dx,dy] / [lam1,lam2,agree,lam] / 全量 ...
                                                #   ★ |d| 会随 dx&dy 自动追加一个通道
                  ctm_fuse_ctx_levels=None,    # ★ A2 注入到哪几个尺度：
                                                #   None = 全部层（默认）；[0] = 只 C3
                                                #   未选中的层不建模块、不加宽、不 concat
                  ctm_fuse_src='a2',            # ★ 融合上下文来源：
                                                #   'a2'   = 标量对齐状态（dx/dy/|d|/λ1/λ2/agree/λ）
                                                #   'attn' = 跨模态 a@V 的对应内容（自动 q_stride=1、
                                                #            自动关 FiLM、自动打开 ctm_fuse_ctx）
                  ctm_fuse_attn_dv=64,          # 'attn' 模式：V 的维度（每方向）
                  ctm_c3_inject='encoder',      # ★ 注入位置：encoder = input_proj 之前（默认）/
                                                #   decoder = input_proj 之后（绕过 1×1+BN）
                  ctm_c3_residual=False,        # ★ C3 残差偏置（FPN 输出之后注入）：
                                                #   u1 = 1x1([RGB<-IR 内容, IR 特征])、u2 = 1x1([IR<-RGB 内容, RGB 特征])，
                                                #   out = 1x1([u1,u2]) 后【残差加】到 FPN 输出的 C3。
                                                #   末层零初始化 ⇒ 开训精确等于基线。
                  ctm_partition2=False,         # ★ 第二套区域划分（半区偏移网格）：
                                                #   角 1/4、边 1/2、内部 1 三种尺寸各算一次注意力，
                                                #   与原来的 a@V 按位置拼在通道维 ⇒ xfer 宽 dv→2*dv。
                                                #   位移读数/损失仍只用原来的 (G×G) 分区。
                  ctm_xfer_enhance=True,        # ★ 用 a@V 在【融合前】增强各模态特征：
                                                #   rgb' = conv([rgb, rgb<-ir])
                                                #   ir'  = conv([ir,  ir<-rgb])
                                                #   与 ctm_fuse_src 无关（ctx 用 a2 也生效）
                  ctm_xfer_enh_levels=(0,),     # ★ 增强作用在哪几层（默认只 C3）
                  ctm_attn_heads=1,             # ★ CTM 跨模态注意力的头数（d_k 须可被整除）
                  ctm_detach_backbone=True,     # ★ 对齐模块输入是否 detach 骨干特征：
                                                #   True  = 解耦（对齐损失不回传骨干）
                                                #   False = 放开（v 分支梯度可进骨干）
                  ctm_disp_loss_weight=1.0,     # ★ 所有位移损失的总倍率
                                                #   （loss_ctm_disp=1.0 / loss_ctm_disp_region=0.5 再乘它）
                  ctm_disp_loss_stop=-1,        # ★ 从第几轮起停止位移损失（权重置 0，只记日志）
                                                #   -1 = 不停止
                  ctm_v_reg=0.0,                # ★ V 正则总权重（0 = 关）
                  ctm_v_reg_edge=1.0,           #   边缘聚集惩罚分量
                  ctm_v_reg_spread=0.5,         #   空间集中惩罚分量
                  ctm_v_reg_tau=4.0,            #   允许的集中度（1=完全均匀）
                  ctm_v_reg_border=0.0625,      #   边缘带宽度（占短边比例）
                  ctm_use_gate=True,            # ★ 融合级可靠性门控开关（region 模式、被 warp 的 RGB 支路）：
                                               #   True  = r=sigmoid(conv(可靠性条件图))，只加权"对齐后 RGB 证据"
                                               #           进入 FPN/PAN 融合（r 初始≈0.982；不改位移、不混合原始特征）
                                               #   False = 不建门控参数，r 恒为 1（纯硬 warp + FiLM）
                                               #   ★ True 会新增参数量，必须从零训练；False 与改造前逐位一致
                  ctm_use_film=True,            # ★ 全局 FiLM 开关（region 模式、两条支路）：
                                               #   True  = (γ,β)=MLP(对齐条件)，x ← γ·x+β（起始≈恒等）
                                               #   False = 不建 FiLM 参数、x 原样返回（可单关 FiLM 保留门控）
                                               #   ★ 与 ctm_use_gate 相互独立；改它会改变参数量，需从零训练
                 ctm_align_pad='zeros',        # ★ 移出画面那一侧的填充：zeros=黑边（默认）/ border=复制边缘
                 ctm_crop_skip_unsafe=False,  # ★ 合成的固定窗若会丢/切开目标 ⇒ 该样本跳过裁剪
                 ctm_inject_round='last',      # ★ 注入取【哪一轮】读数：'last'=最后一轮 / 'first'=第 1 轮
                                               #   （模块内部迭代轮数仍由 ctm_rounds 决定）
                 ctm_align_warp_rgb=False,     # ★ region 模式下：把 RGB 用【区域流场】对齐进 IR 坐标系
                                               #   f1_w = Samp(f1,flow)；f1' = f1_w + Conv([f1, f1_w, cw·f0, U])
                                               #   IR 不动；f0' = f0 + Conv([f0, cw·f1_w, U])
                 ctm_align_mode='warp',        # ★ 融合前注入方式：
                                               #   'crop'  =按整数格裁窗对齐【两路】再 resize（旧行为，与合成/模块同构）
                                               #   'warp'  =只 warp RGB（黑边填充），IR 逐位不动
                                              #   'region'=区域级隐式对齐：硬 warp RGB（区域流场）+ FiLM
                                              #       + 融合级可靠性门控 r（只加权对齐后 RGB 证据）
                                               #   （不裁不位移、标签原封不动；默认关，便于 A/B 对照）
                 num_classes=80,               # 类别数（顶层配置 __share__ 注入，FLIR=3）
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

        # ---- CTM 配置（只保留真正被引用的项）----
        self.use_ctm = use_ctm
        # ★ 合成错位：与 use_ctm 解耦（auto = 跟随 use_ctm）
        _ss = ctm_synth_shift
        if isinstance(_ss, bool):
            _ss = 'on' if _ss else 'off'
        _ss = str(_ss).lower()
        if _ss not in ('auto', 'on', 'off'):
            raise ValueError('ctm_synth_shift 必须是 auto/on/off（或 bool），收到 %r'
                             % (ctm_synth_shift,))
        self.ctm_synth_shift = _ss
        self.ctm_synth_shift_on = bool(use_ctm) if _ss == 'auto' else (_ss == 'on')
        self.ctm_shift_prob = ctm_shift_prob          # rtdetr.forward 读：合成偏移概率
        self.ctm_shift_cells = ctm_shift_cells        # rtdetr.forward 读：合成错位幅度（格）
        self.ctm_detach_feat = bool(ctm_detach_feat)
        self.ctm_align_before_fuse = bool(ctm_align_before_fuse)
        self.ctm_align_levels = tuple(int(v) for v in ctm_align_levels)
        self.ctm_mod_levels = tuple(int(v) for v in
                                   (ctm_mod_levels if ctm_mod_levels else ctm_align_levels))
        # ★ 对齐信号消融：规范化成 SIGNAL_ORDER 的子序列（None = 全量 6 个）
        from src.zoo.ctm.align_modulate import normalize_signals
        self.ctm_mod_signals = normalize_signals(ctm_mod_signals)
        self.ctm_align_pad = str(ctm_align_pad)
        self.ctm_crop_skip_unsafe = bool(ctm_crop_skip_unsafe)
        self.ctm_align_mode = str(ctm_align_mode)
        self.ctm_inject_round = str(ctm_inject_round)
        self.ctm_align_warp_rgb = bool(ctm_align_warp_rgb)
        self.ctm_use_gate = bool(ctm_use_gate)
        self.ctm_use_film = bool(ctm_use_film)
        # ★ 融合上下文来源：'a2'（标量）或 'attn'（a@V 内容）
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
        self._ctm_disp_w_eff = self.ctm_disp_loss_weight   # 有效权重（solver 每轮更新）
        self.ctm_v_reg = float(ctm_v_reg)
        self.ctm_v_reg_edge = float(ctm_v_reg_edge)
        self.ctm_v_reg_spread = float(ctm_v_reg_spread)
        self.ctm_v_reg_tau = float(ctm_v_reg_tau)
        self.ctm_v_reg_border = float(ctm_v_reg_border)
        # ★ 没有 CTM 就没有对齐状态可注入；attn 模式隐含开启
        self.ctm_fuse_ctx = (bool(ctm_fuse_ctx) or self.ctm_fuse_src == 'attn') \
            and bool(use_ctm)
        if self.ctm_fuse_src == 'attn' and self.ctm_fuse_ctx:
            self.ctm_use_film = False      # ★ a@V 与 FiLM 不同时用
        self.ctm_fuse_ctx_ch = int(ctm_fuse_ctx_ch)
        self.ctm_fuse_ctx_signals = ()      # 实际使用的 A 通道（build 时解析）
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

        # ---- ctm_align_mode='region' 的对齐信息调制器 ----
        #   ① 全局 FiLM（两路：IR + RGB）  ② 融合级可靠性门控（只建在"该层真的 warp 了"的 RGB 支路）
        #   ★ 已取消 1×1 卷积注入；也取消了"混合 warp 前后同一模态特征"的旧空间门控：
        #     几何只做硬 warp（上报位移 = 实际执行的位移），门控只决定对齐后 RGB 证据
        #     进入 FPN/PAN 融合的权重 ⇒ 语义是"哪个模态的证据可信"，不是"位移打几折"。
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
            # ★ 门控可见通道 = 调制信号 ∩ 可靠性量：几何位移 dx,dy 永不进门的输入，
            #   因此门控无法学成"位移大处关掉对齐"（这正是旧版 g 与 d 不可辨识的根源）。
            self.ctm_gate_signals = tuple(s for s in self.ctm_mod_signals
                                          if s in RELIABILITY_SIGNALS)
            for _lvl in self.ctm_mod_levels:
                # IR 支路几何不动 ⇒ 只有 FiLM；RGB 支路只有【该层做 warp】才有"对齐后证据"可加权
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

        # ---- 共享 CTM：读【深层输入】（原 MSFI 的输入）→ 逐位置精化特征（MSFI 同形输出）----
        self.ctm_aligner = None
        # 模块内部迭代轮数 = ctm_rounds；注入取第几轮由 ctm_inject_round 单独控制
        _rounds = int(ctm_rounds)
        if use_ctm and ctm_type == 'cropalign':
            # 裁剪式迭代对齐：输出 [B,2] 归一化位移；反馈用整数格【裁剪】(与合成同一套操作)
            from src.zoo.ctm.ctm_crop_align import CrossModalCropAlign
            _dmax = float(ctm_shift_dmax) if ctm_shift_dmax else float(max(ctm_shift_cells))
            self.ctm_aligner = CrossModalCropAlign(
                in_channels=hidden_dim,
                d_input=hidden_dim,
                heads=ctm_attn_heads,       # ★ 跨模态注意力头数
                dropout=dropout,
                rounds=_rounds,
                region_px=ctm_region_px,
                stride=int(feat_strides[ctm_level]),
                shift_dmax=_dmax,
                d_k=ctm_dk,
                # ★ 只要需要 a@V（attn 上下文 或 融合前增强）就把 query 铺满整格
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
            # 纯几何注意力位移估计：每区域完整【双向】跨模态注意力矩阵；
            # 位移 = 注意力对居中格坐标的期望（线性通路，梯度 O(rp)）；
            # 残差迭代 s←s+(d1−d2)/2；无 V、无预测头、无辅助头。
            from src.zoo.ctm.ctm_geomattn import CrossModalGeomAttn
            self.ctm_aligner = CrossModalGeomAttn(
                in_channels=hidden_dim,
                d_input=hidden_dim,
                heads=ctm_attn_heads,       # ★ 跨模态注意力头数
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
            # 新模块：不再用同步表征；q 由输入特征投影直接得到且每轮不变；逐区域预测位移；
            # 位移回传 warp 特征后进入下一轮；最后过滤汇总出总位移。
            from src.zoo.ctm.ctm_shiftnet import CrossModalShiftNet
            self.ctm_aligner = CrossModalShiftNet(
                in_channels=hidden_dim,
                d_input=hidden_dim,
                heads=ctm_attn_heads,       # ★ 跨模态注意力头数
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
                positional_embedding_type=ctm_pe,   # 位置编码（同一模块作用于两路 → 同坐标架共用位置码）
                dropout=dropout,
                dropout_nlm=None,
                neuron_select_type='random-pairing',
                n_random_pairing_self=0,
                n_blocks=ctm_blocks,
                points_per_block=ctm_points,
            )

        self.num_classes = num_classes

        # ---- 对齐模块【专属投影】----
        # 融合用的 input_proj 由检测损失训练（语义/判别友好）；对齐需要"对应关系友好"的
        # 表示（局部结构、模态无关）。共用会让对齐目标无法塑造自己的输入表示，故分开：
        #   f_ctm = ctm_proj( backbone_C3.detach() )，ctm_proj 只由对齐损失训练；
        # 输入 detach ⇒ 对齐损失不回传骨干（隔离不变）；检测/融合路径不经它。
        self.ctm_proj_0, self.ctm_proj_1 = None, None
        if self.ctm_aligner is not None:
            # ★ 用 GroupNorm（不用 BN）：该头只由对齐损失训练、且与模块联合适配，
            #   BN 的 running-stats 预热 + batch 耦合会在早期造成再调整尖峰（实测 epoch5 +1.4px）。
            #   参数量与 BN 相同（weight/bias 各 hidden_dim）。
            _gn_groups = 32 if hidden_dim % 32 == 0 else 16
            self.ctm_proj_0 = nn.Sequential(
                nn.Conv2d(in_channels[ctm_level], hidden_dim, kernel_size=1, bias=False),
                nn.GroupNorm(_gn_groups, hidden_dim))
            self.ctm_proj_1 = nn.Sequential(
                nn.Conv2d(in_channels[ctm_level], hidden_dim, kernel_size=1, bias=False),
                nn.GroupNorm(_gn_groups, hidden_dim))

        # ---- MSFI：逐模态 transformer 编码（深层 per-modality self-attention，写回 proj_feats[enc_ind]）----
        encoder_layer = TransformerEncoderLayer(
            hidden_dim, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation=enc_act)
        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
            for _ in range(len(use_encoder_idx))])
        self.encoder_1 = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
            for _ in range(len(use_encoder_idx))])

        # ---- CTM 读取的层：默认 C4(s16)。16px 合成错位在 C5(s32) 只有 0.5 格、
        #      C4 是 1 格、C3 是 2 格；位移信息随层变浅而增强（回归探针：
        #      C3 3.48px / C4 4.32 / C5 8.11，恒零基线 5.35）。
        #      C4 全量 token = 2*40*40 = 3200，kv_proj 65k MAC/token，仍可接受 ----
        assert 0 <= ctm_level < len(in_channels), 'ctm_level 越界: %r' % ctm_level
        self.ctm_level = ctm_level

        # ---- 融合前跨模态增强：两个模态各一个 1×1（层间共享）----
        self.ctm_xfer_enh = None
        if self.ctm_xfer_enhance:
            # 残差分支：feat' = feat + branch([feat, a@V])
            #   ★ 零初始化（纯 Conv+SiLU，不带 BN）：初始输出恒为 0 ⇒ 等价恒等，
            #     不扰动检测路径；且 SiLU'(0)=0.5 ⇒ 梯度不会像 BN 那样被
            #     1/sqrt(var+eps) 放大。
            _enh_in = hidden_dim + self.ctm_fuse_attn_dv * (2 if self.ctm_partition2 else 1)
            self.ctm_xfer_enh = nn.ModuleDict({
                'rgb': nn.Sequential(nn.Conv2d(_enh_in, hidden_dim, 1), nn.SiLU()),
                'ir': nn.Sequential(nn.Conv2d(_enh_in, hidden_dim, 1), nn.SiLU())})
            for _k in ('rgb', 'ir'):
                nn.init.zeros_(self.ctm_xfer_enh[_k][0].weight)
                nn.init.zeros_(self.ctm_xfer_enh[_k][0].bias)

        # ---- ★ C3 跨模态偏置项（三种注入位置，默认 'fpn'）----
        #   偏置项 δ 的三段式在三种口径下【完全相同】（u1/u2 保留）：
        #     u1 = 1×1([ RGB←IR 的对应内容 ; IR 本位置内容 ]) → C
        #     u2 = 1×1([ IR←RGB 的对应内容 ; RGB 本位置内容 ]) → C
        #     δ  = 1×1([ u1 ; u2 ])                          → C     ← 这就是偏置项
        #   口径只差"δ 最后怎么进网络"：
        #   'fpn'     = 作为 FPN 三路 concat 的【第四路】输入：δ 直接进 CSP 块，
        #               【不再和 proj(z0) / FPN 输出的 C3 做 concat+1×1】⇒ 不建 'fuse'
        #   'encoder' = 旧口径：fuse=1×1([C3, δ]) → C3，FPN 输出之后、input_proj 之前
        #   'decoder' = 旧口径：同上，交给 decoder 在 input_proj（1×1+BN）之后做
        #   ★ 三种口径的通道预算不同（fpn 会给 C3 的 fpn_block 加 hidden_dim 输入通道）
        #     ⇒ 切换必须从零训练，不能续训旧 ckpt
        self.ctm_c3_residual = bool(ctm_c3_residual) and bool(use_ctm)
        self.ctm_c3_res = None
        self.ctm_c3_inject = str(ctm_c3_inject).lower()
        if self.ctm_c3_inject not in ('fpn', 'encoder', 'decoder'):
            raise ValueError("ctm_c3_inject 只能是 'fpn' / 'encoder' / 'decoder'，收到 %r"
                             % (ctm_c3_inject,))
        # ★ fpn 模式：偏置项在 FPN 块内部参与 concat ⇒ 该块的输入通道要 + hidden_dim
        self.ctm_c3_fpn = bool(self.ctm_c3_residual and self.ctm_c3_inject == 'fpn')
        self.ctm_c3_pending = None      # decoder 注入模式下，待融合的 delta
        self._ctm_fpn_delta = None      # fpn 注入模式：本帧偏置项 [B,C,S,S]，供 FPN 第四路
        if self.ctm_c3_residual:
            _xch = self.ctm_fuse_attn_dv * (2 if self.ctm_partition2 else 1)
            _u_in = _xch + hidden_dim
            # 三段式（三种口径共用）：每一级都是 Conv1x1 → SiLU
            self.ctm_c3_res = nn.ModuleDict({
                # u1: [RGB<-IR 的对应内容, IR 本位置内容]
                'u1': nn.Sequential(nn.Conv2d(_u_in, hidden_dim, 1), nn.SiLU()),
                # u2: [IR<-RGB 的对应内容, RGB 本位置内容]
                'u2': nn.Sequential(nn.Conv2d(_u_in, hidden_dim, 1), nn.SiLU()),
                # δ = 1x1([u1, u2])
                'out': nn.Sequential(nn.Conv2d(2 * hidden_dim, hidden_dim, 1), nn.SiLU()),
            })
            if not self.ctm_c3_fpn:
                # 旧口径才需要"偏置 × C3 再融一次"的 1×1：
                #   fuse = 1x1([C3, δ]) → C3
                self.ctm_c3_res['fuse'] = nn.Sequential(
                    nn.Conv2d(2 * hidden_dim, hidden_dim, 1), nn.SiLU())
            else:
                # fpn 口径：δ 不参与任何"与原特征融合"的卷积，直接当第四路输入。
                # ★ 只把 δ 的末层 1×1 零初始化 ⇒ 训练起点 δ≡0、第四路恒为 0，
                #   严格等价于三路基线；u1/u2 保持默认初始化（它们是 δ 的内部构造）。
                #   SiLU'(0)=0.5 ⇒ 梯度既不为 0 也不被 BN 放大。
                nn.init.zeros_(self.ctm_c3_res['out'][0].weight)
                nn.init.zeros_(self.ctm_c3_res['out'][0].bias)

        # ---- A2：对齐状态 → 融合上下文（逐层各一个）----
        self.ctm_ctx_1 = None
        self.ctm_xfer_proj = None
        if self.ctm_fuse_ctx and self.ctm_fuse_src == 'attn':
            # a@V 内容 → 压到 ch 通道（与 A2 同宽，方便 A/B）；各层共享同一个投影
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
            # FPN 这一步消费的是第 (_i - 1) 层
            _c = (self.ctm_fuse_ctx_ch
                  if (self.ctm_fuse_ctx and (_i - 1) in self.ctm_fuse_ctx_levels) else 0)
            # ★ fpn 注入模式：C3 的偏置项是该块 concat 的第四路 ⇒ 输入通道 + hidden_dim。
            #   只有 (_i-1)==0（即消费 C3 的那一级）加；a@V 只在 C3 有满分辨率，
            #   其它层没有偏置项，不能跟着加宽。
            #   ★ 通道预算一旦改变，旧 ckpt 的该块权重形状不再匹配 ⇒ 必须从零训练。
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
            # PAN 这一步消费的是第 (_i + 1) 层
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

    # ============ 前向：3 个阶段（投影 → CTM 对齐判定 → MSFI → FPN/PAN）============
    def _ctm_cond_region(self, lvl):
        """双向对齐条件（逐区域，detach），返回 dict：

        dxdy [B,R,2]（原始格，x/y）、lam1/lam2/agree/lam [B,R]。
        lam1/lam2 = 由跨模态注意力锐度得到的【方向置信】（RGB→IR / IR→RGB），
        agree = Σ wb·inl（内点一致度），lam = 几何读数收缩系数（越大越可信）。
        ★ 具体哪些量真正送进网络由 ctm_mod_signals 决定（见 AlignModulateNet）。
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
        """按 ctm_inject_round 取轮次调用 final_shift_cells / final_crop_cells（兼容无 t 参数的实现）。"""
        if str(getattr(self, 'ctm_inject_round', 'last')) == 'first':
            try:
                return fn(*args, t=0)
            except TypeError:
                pass
        return fn(*args)

    def _ctm_region_fields(self, lvl, ref):
        """把模块的【区域级】对齐状态搬成本层分辨率：返回 (U, flow, cw)，取不到时 (None,None,None)。

        U    : [B,3,S,S] = [dx/Dmax, dy/Dmax, conf]，双线性上采样 ⇒ 软过渡的"对齐情况"图
        flow : [B,2,S,S] 区域位移（单位=本层格），最近邻上采样 ⇒ 区域内常数
        cw   : [B,1,S,S] 区域置信度（用于对跨模态内容做注意力加权）
        约定：Samp(x, flow) 是 out(i) = x(i − flow)，与 _warp_rgb 同向。
        """
        info = getattr(self.ctm_aligner, 'align_info', None) or {}
        d_reg = info.get('disp_regions', None)          # [B,R,2]（原始格，x/y）
        conf = info.get('conf', None)                   # [B,R] ∈ [0,1]
        if str(getattr(self, 'ctm_inject_round', 'last')) == 'first':
            _dr_all, _cf_all = info.get('disp_regions_all', None), info.get('conf_all', None)
            if _dr_all:                                  # ★ 取第 1 轮的区域量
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
        flow = F.interpolate(d, size=(S, S), mode='bilinear', align_corners=False)   # 平滑流场（无块接缝）
        cw = F.interpolate(c, size=(S, S), mode='bilinear', align_corners=False)     # 平滑置信度
        # ★ 三个量都 detach：注入是"只读"对齐状态，检测损失不得经它们回传到对齐模块
        #   （对齐模块只由位移回归损失驱动；注入卷积本身仍由检测损失训练）
        return U.detach(), flow.detach(), cw.detach()

    @staticmethod
    def _ctm_sample_by_flow(x, flow):
        """按流场从 x 采样：out(i) = x(i − flow)（bilinear，越界补零）。flow 只作几何用，不反传。"""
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
        """把 x（[B,C,H,W]）的【内容】按 shift_cells 平移（单位=本层格，可为小数）。

        约定：out(i) = in(i - shift) ⇒ shift>0 表示内容向右(x)/向下(y)移动。
        实现：align_corners=False 下 idx → (2*idx+1)/S - 1，网格整体减去 2*shift/S。
        移出画面的一侧由 grid_sample 填充：zeros = 黑边（默认），border = 复制边缘。
        """
        B, C, H, W = x.shape
        dev, dt = x.device, x.dtype
        gx = torch.arange(W, device=dev, dtype=dt)
        gy = torch.arange(H, device=dev, dtype=dt)
        nx = ((2.0 * gx + 1.0) / float(W) - 1.0).view(1, 1, W).expand(B, H, W)
        ny = ((2.0 * gy + 1.0) / float(H) - 1.0).view(1, H, 1).expand(B, H, W)
        sx = shift_cells[:, 0].view(B, 1, 1)          # x（列方向）
        sy = shift_cells[:, 1].view(B, 1, 1)          # y（行方向）
        grid = torch.stack([nx - 2.0 * sx / float(W), ny - 2.0 * sy / float(H)], dim=-1)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode=pad, align_corners=False)

    def forward(self, feats0, feats1):
        """GM-DETR 双分支融合前向（RGB=proj_feats_1，IR=proj_feats_0）。

        任务逻辑：
          1. 投影：双分支 backbone 输出各过 1x1 卷积；
          2. CTM 对齐：把 ctm_level 层（默认 C5）的 rgb/ir 投影特征喂给 ctm_aligner，
             模块输出 = (dx, dy) 两个偏移（像素）；get_ctm_losses 对它做位移回归监督；
             · ctm_align_before_fuse=False：只关闭【几何 warp 与门控】；
               region 模式下 FiLM 与 A2 上下文仍然生效（预热期也训练）；
             · ctm_align_before_fuse=True：对 ctm_align_levels 指定的层，把【RGB】按模块
               最后一轮的总估计做分数位移 warp（grid_sample + 黑边填充）⇒ 对齐到 IR 的坐标系；
               ★ IR 逐位不动（标签/锚框就是 IR 坐标系，所以检测标签完全不用改）；
               ★ 只平移内容、不裁剪不缩放 ⇒ 语义不丢、有效步长不变；
               ★ 位移是离散估计出来的常数，梯度不经过它，对齐模块仍由位移回归损失驱动；
          3. MSFI：逐模态 TransformerEncoder 精化 use_encoder_idx 指定的层，写回 proj_feats_0/1；
          4. FPN+PAN：逐尺度 concat 融合 → outs 送解码器。
        """

        assert len(feats0) == len(self.in_channels)
        assert len(feats1) == len(self.in_channels)
        # ---- 投影双分支 backbone 输出（IR→proj_feats_0, RGB→proj_feats_1）----
        proj_feats_0 = [self.input_proj[i](feat0) for i, feat0 in enumerate(feats0)]
        proj_feats_1 = [self.input_proj_1[i](feat1) for i, feat1 in enumerate(feats1)]

        self._ctm_ctx = {}      # A2：本帧的对齐上下文（按层），fuse 关闭时为空




        if self.use_ctm and self.ctm_aligner is not None:
            # 读 ctm_level 层（默认 C3，stride 8）的 1x1 投影特征，喂给对齐模块；
            # 模块的输出 = (dx, dy) 两个偏移（像素）
            # ★ CTM 读【对齐专属投影】：输入是 detach 的骨干特征 ⇒ 对齐损失不回传骨干；
            #   ctm_proj 本身不 detach ⇒ 只由对齐损失训练（检测路径不经它）。
            if getattr(self, 'ctm_proj_0', None) is not None:
                # ★ ctm_detach_backbone=False ⇒ 对齐/v 分支的梯度可以回到骨干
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
            # 对齐模块的输出 = [B,2] = (dx, dy)，单位像素
            self.ctm_aligner._obj_mask = getattr(self, '_ctm_obj_mask', None)
            self._ctm_disp_px = self.ctm_aligner(_f_rgb, _f_ir, **_kw)
            self._ctm_align_info = self.ctm_aligner.align_info

            # ---- 2.6 融合前对齐：只 warp RGB（黑边填充），IR 逐位不动 ----
            #   为什么只动 RGB：检测标签锚在 IR 窗上（合成里 _cx=(bx*W-_M)/Wc）⇒ IR 坐标系
            #   就是标签坐标系。IR 不动 ⇒ 标签/锚框/尺度先验都不用改，也不会丢任何目标；
            #   只有 RGB 一侧被平移，移出画面的部分补黑边（语义 = "这里没有对应数据"）。
            #   位移按【物理量】换算到各层：k_L = k × stride_ctm / stride_L（分数格，吃残差）。
            #   位移来源 = 模块自己的读数 final_shift_cells()，由 ctm_align_before_fuse 控制；
            #   ★ 不做 GT 预对齐：预热期只关几何（不 warp / 不门控），FiLM 与 A2 上下文照常作用。
            #   注意 CTM 读的仍是【未 warp 的原始特征】⇒ 对齐监督口径完全不变。
            _sh, _src = None, None
            # 清掉上一轮的残留诊断量（crop 模式用的是 _ctm_fuse_crop/_ctm_fuse_L）
            self._ctm_fuse_shift, self._ctm_fuse_src = None, None
            self._ctm_fuse_crop, self._ctm_fuse_L = None, None
            # ★ 调制器的诊断量也必须逐步清空：否则 setup() 里那次 dummy 前向
            #   （那时 ctm_align_before_fuse 还是 yml 的值）留下的 last_gate/last_film
            #   会被 get_ctm_losses 每步原样重报，看起来像"门控/FiLM 一直在跑"。
            for _md in (self.ctm_mod_0, self.ctm_mod_1, self.ctm_gate_1):
                if _md is not None:
                    for _m in _md.values():
                        _m.last_film = None
                        _m.last_gate = None
            # ★ ctm_align_before_fuse 只控制【几何 warp】和门控；
            #   region 模式下 FiLM 与 A2 上下文始终生效（预热期也参与前向/训练），
            #   这样切换对齐时不会多一次"FiLM/ctx 从初始化突然激活"的抖动。
            if (self.ctm_align_before_fuse
                    or str(getattr(self, 'ctm_align_mode', 'warp')) == 'region'):
                _mode = str(getattr(self, 'ctm_align_mode', 'warp'))
                if _mode == 'region' and self.ctm_mod_0 is not None:
                    # ---- 区域对齐：几何【硬】warp + FiLM + 融合级可靠性门控 ----
                    #   f1_a(i) = f1(i − flow)（只做一次重采样，不做任何混合）
                    #   f1'     = r ⊙ FiLM(f1_a)，f0' = FiLM(f0)
                    #   r ∈ (0,1) 只由可靠性量预测 ⇒ 含义 = "此处 RGB 证据有多可信"。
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
                        # ① 区域流场把 RGB 搬进 IR 坐标系（硬 warp）：f1_a(i) = f1(i − flow)
                        _f1_a = _f1
                        _warp_here = (_warp_rgb_on and (int(_lvl) in _warp_lvls)
                                      and bool(self.ctm_align_before_fuse))
                        if _warp_here and float(_flow.abs().max()) > 1e-3:
                            _f1_a = self._ctm_sample_by_flow(_f1, _flow)
                            _warped = True
                            _flow_mean = (_flow.mean(dim=(2, 3)) if _flow_mean is None
                                          else _flow_mean)
                        _k = str(int(_lvl))
                        # ★ 双向对齐条件（逐区域，全部 detach ⇒ 不反传到对齐模块）
                        _cond = self._ctm_cond_region(_lvl)
                        if _cond is not None:
                            _R = int(_cond['dxdy'].shape[1])
                            _ratio = (float(self.feat_strides[self.ctm_level])
                                      / float(self.feat_strides[_lvl]))
                            _S = int(_f0.shape[-1])
                            # 只有调制（无注入项）：IR = FiLM(f0)；RGB = r ⊙ FiLM(硬 warp 后的 f1)
                            proj_feats_0[_lvl] = self.ctm_mod_0[_k](_f0, _cond, _S, _R, _ratio)
                            _f1m = self.ctm_mod_1[_k](_f1_a, _cond, _S, _R, _ratio)
                            # ② 融合级可靠性门控：只加权"对齐后的 RGB 证据"（不改几何）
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
                    # ---- 裁剪式注入（旧行为）：整数格裁窗对齐【两路】再 resize 回原尺寸 ----
                    #   与模块内部读数、与图像级合成都是同一套操作（同构）。
                    #   代价（已知）：IR 也被移动 ⇒ 标签坐标系被动过；且二次放大 m=S/L
                    #   （|k|=3、S=80 时 1.039）⇒ 有效 stride 从 8 变 8.31，标签/锚框按 8 定义。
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
                        self._ctm_fuse_shift = _kk.detach()          # 兼容读旧诊断名的工具
                        self._ctm_fuse_src = 'crop'
                        self._ctm_fuse_levels = list(self.ctm_align_levels)
                    if self._ctm_fuse_src is None:
                        self._ctm_fuse_src = 'crop(no-op)'
                else:
                    # ---- 现有实现：只 warp RGB，IR 逐位不动 ----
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


        # ---- 2.7 A2：对齐上下文（逐层），供 FPN/PAN 的 concat 使用 ----
        #   只有【对齐真的生效】时才有意义：否则 A 描述的是"没发生过的对齐"，
        #   等于给网络一个假先验（训练前 N 轮会命中这种情况）。
        if self.ctm_fuse_ctx:
            if self.ctm_fuse_src == 'attn':
                # a@V：两路对应内容 → 上采样到各层 → 压到 ch → 注入融合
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

        # ---- 2.8 融合前跨模态增强（残差形式）----
        #   rgb' = rgb + branch([rgb, rgb<-ir])
        #   ir'  = ir  + branch([ir,  ir<-rgb])
        #   分支零初始化 ⇒ 开训时严格等价于不加增强。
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

        # ---- 2.5 MSFI：逐模态 transformer 精化（在【已对齐】的成对深层特征上）----
        if self.num_encoder_layers > 0:
            for i, enc_i in enumerate(self.use_encoder_idx):
                h, w = proj_feats_0[enc_i].shape[2:]
                src0 = proj_feats_0[enc_i].flatten(2).permute(0, 2, 1)   # IR（保持原位）
                src1 = proj_feats_1[enc_i].flatten(2).permute(0, 2, 1)   # RGB（已对齐）
                if self.training or self.eval_size is None:
                    pos = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src0.device)
                else:
                    pos = getattr(self, f'pos_embed{enc_i}', None).to(src0.device)
                m0 = self.encoder[i](src0, pos_embed=pos)
                proj_feats_0[enc_i] = m0.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()
                m1 = self.encoder_1[i](src1, pos_embed=pos)
                proj_feats_1[enc_i] = m1.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # ---- 2.9 ★ C3 跨模态偏置项（ctm_c3_inject='fpn'）----
        #   u1 = SiLU(1×1([ RGB←IR 内容 ; IR 本位置内容 ]))
        #   u2 = SiLU(1×1([ IR←RGB 内容 ; RGB 本位置内容 ]))
        #   δ  = SiLU(1×1([ u1 ; u2 ]))                    ← 偏置项
        #   ★ 与旧口径相比【u1/u2 完全保留】：偏置项仍然是"对应内容 × 本模态内容"
        #     这一对学出来的；唯一的差别是最后一步——旧口径要再做 fuse=1×1([C3, δ])
        #     把偏置和 proj(z0) 揉在一起，这里【不做这一步】，δ 原样作为 FPN 的第四路。
        #   ★ 为什么去掉 fuse：那个 1×1 同时承担"选多少 δ / 保留多少 C3"，与检测损失
        #     的其余通路纠缠、不可辨识；改由 CSP 块在三路 + 第四路之间按通道竞争。
        #   ★ 只做 C3（xfer 只在 C3 有满分辨率，见 ctm_xfer_enh_levels）。
        #   ★ 'out' 零初始化 ⇒ 开训时 δ≡0、第四路恒为 0，严格等价于三路基线。
        self._ctm_fpn_delta = None
        if self.ctm_c3_fpn:
            _info_d = getattr(self.ctm_aligner, 'align_info', None) or {}
            _xd_r, _xd_i = _info_d.get('xfer_r2i'), _info_d.get('xfer_i2r')
            if _xd_r is not None and _xd_i is not None:
                # 目标尺寸 = C3 投影特征（multi_scale 下会变，故不写死 80）
                _Hd, _Wd = proj_feats_0[0].shape[-2:]
                _sd_r = F.interpolate(_xd_r, size=(_Hd, _Wd), mode='bilinear',
                                      align_corners=False)
                _sd_i = F.interpolate(_xd_i, size=(_Hd, _Wd), mode='bilinear',
                                      align_corners=False)
                # u1: 「IR 内容在 RGB 位置」× 「IR 内容在 IR 位置」（proj_feats_0 = IR）
                _ud_1 = self.ctm_c3_res['u1'](
                    torch.concat([_sd_r, proj_feats_0[0]], dim=1))
                # u2: 「RGB 内容在 IR 位置」× 「RGB 内容在 RGB 位置」（proj_feats_1 = RGB）
                _ud_2 = self.ctm_c3_res['u2'](
                    torch.concat([_sd_i, proj_feats_1[0]], dim=1))
                self._ctm_fpn_delta = self.ctm_c3_res['out'](
                    torch.concat([_ud_1, _ud_2], dim=1))

        # ---- 3. FPN + PAN 静态融合（concat + CSP，与 MSFI 时代一致）----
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
            # ★ 第四路：C3 跨模态偏置项（只有 C3 那一级有，与 __init__ 的通道预算一一对应）
            #   拼接顺序 = [上采样 ; RGB ; IR] + (A2 ctx) + (偏置项)，
            #   必须与 __init__ 里 fpn_blocks 的 in_channels 预算同序，否则形状对不上。
            if self.ctm_c3_fpn and (idx - 1) == 0:
                _D = self._ctm_fpn_delta
                if _D is None:
                    # 取不到 a@V（未开 use_xfer / 模块退化）时补零：通道数必须恒定。
                    # 零 = 零初始化分支的输出，语义上等价于"这一路没说话"。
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

        # ---- 3.5 ★ C3 偏置的旧注入口径（ctm_c3_inject = 'encoder' / 'decoder'）----
        #   ★ 与 2.9 的 u1/u2/δ 完全相同，唯一区别是最后一步：
        #       这里 fuse=1×1([C3, δ]) → C3（偏置与 proj(z0) 再揉一次）
        #       2.9 则把 δ 原样作为 FPN 第四路，不做这次融合
        #   ★ 'fpn' 模式不会走到这里（否则同一层注两次）。
        #   u1 = 1x1([xfer_r2i, IR@C3])   → 「IR 内容在 RGB 位置」× 「IR 内容在 IR 位置」
        #   u2 = 1x1([xfer_i2r, RGB@C3])  → 「RGB 内容在 IR 位置」× 「RGB 内容在 RGB 位置」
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
                    # ★ 交给 decoder，在 input_proj（1×1 Conv + BN）【之后】融合，
                    #   偏置不会被 BN 重新标准化
                    self.ctm_c3_pending = {'delta': _d, 'fuse': self.ctm_c3_res['fuse']}
                else:
                    # ★ concat + Conv1x1 + SiLU 融合（默认：input_proj 之前）
                    self.ctm_c3_pending = None
                    outs[0] = self.ctm_c3_res['fuse'](torch.concat([outs[0], _d], dim=1))

        # 训练鲁棒性：编码器输出消毒，避免 NaN 污染解码器
        for i, o in enumerate(outs):
            if not torch.isfinite(o).all():
                print(f"  ⚠️ CTM-debug: encoder.outs[{i}] 含 NaN/Inf (nan={torch.isnan(o).sum().item()}) → 已消毒")
                outs[i] = torch.nan_to_num(o, nan=0.0)
        return outs

    def get_ctm_losses(self):
        """对齐监督：**位移回归**，从模块的归一化输出换算回【格】再比。

        模块输出 [B,2] ∈ [0,1]（0.5 = 零位移），换算：d_cells = (n − 0.5) * 2 * Dmax。
        第 t 轮的输入特征已被裁掉 cum_k_t 格 ⇒ 该轮读数必然是【剩余偏移】，
        但模块输出的是"累计最优总估计" out_t = cum_k_t + r_t，
        因此监督目标始终是 gt 本身；"按位移重置监督信号"已内含在结构里
        （等价于 r_t 的目标 = gt − cum_k_t，即被重置过的信号）。

          loss_ctm_disp        逐轮整体位移 SmoothL1（对 T 轮取平均）
          loss_ctm_disp_region 逐轮逐区域位移 SmoothL1（每轮区域网格大小不同，逐轮各算）
        诊断（权重 0）：ctm_disp_err_px/_x/_y、ctm_disp_acc_axis、ctm_disp_keep、
        ctm_crop_cells（累计裁掉多少格）、ctm_attn_sharp、ctm_geom_lam、ctm_geom_conf、
        ctm_geom_inlier、ctm_logit_gain、ctm_pe_scale、ctm_attn_conc
        """
        losses = {}
        if not self.use_ctm or self.ctm_aligner is None:
            return losses
        ctm = self.ctm_aligner
        if not hasattr(ctm, '_disp_norm_all'):
            # ---- 旧模块回退（ctm_geomattn v1 / ctm_shiftnet）：它们的输出是【像素】位移 ----
            # 保留这条路径，ctm_type 才能切回去做 A/B；否则旧模块拿不到任何对齐监督。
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
        # ★ fpn 注入模式诊断：偏置项的平均幅度（纯诊断，det_engine 里权重记 0）
        #   ≈0（且不涨）⇒ 第四路基本没被使用（CSP 学不出用法，退化成三路基线）
        #   随轮次上升   ⇒ 网络在越来越依赖"另一模态在该位置的内容"
        #   ★ 必须在 v_reg 的 if 之外（v_reg=0 时那段不执行），
        #     也必须在"没有合成错位就早退"之前（ctm_synth_shift=off 时也要能看到）。
        _dl = getattr(self, '_ctm_fpn_delta', None)
        if _dl is not None:
            losses['ctm_c3_delta_abs'] = _dl.detach().abs().mean()

        # ★ V 正则：抑制 V 的能量堆在边缘 / 集中在少数位置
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
        gt = self._ctm_shift_gt_cells                                  # [B,2] 格（带符号）
        # ★ 用模块【输出的归一化值】反算回格（与用户看到的那 2 个数完全同源）
        cells = ctm.cells_from_norm(ctm._disp_norm_all)                # [B,2,T]
        losses['loss_ctm_disp'] = F.smooth_l1_loss(
            cells, gt.unsqueeze(-1).expand_as(cells))
        rl = getattr(ctm, '_region_norm_list', None)
        if rl:
            # ★ 只对【目标框覆盖的区域】计算（rl 与 _region_obj_mask_list 逐轮对应）
            _oml = getattr(ctm, '_region_obj_mask_list', None) or []
            per = []
            for _i, rn in enumerate(rl):                              # rn: [B,R_t,2]
                rc = ctm.cells_from_norm(rn)
                _e = F.smooth_l1_loss(rc, gt.unsqueeze(1).expand_as(rc),
                                      reduction='none').mean(-1)      # [B,R]
                if _i < len(_oml) and _oml[_i] is not None:
                    # [B,G,G] → [B,R]（行主序，与 region_norm 的区域顺序一致）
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
            if cells.shape[-1] > 1:      # ★ 纯诊断：第 1 轮误差（对比"注入取第一轮"的代价）
                losses['ctm_disp_err_px_t0'] = (cells[..., 0] - gt).abs().mean() * stride
            losses['ctm_disp_err_x'] = (last[:, 0] - gt[:, 0]).abs().mean() * stride
            losses['ctm_disp_err_y'] = (last[:, 1] - gt[:, 1]).abs().mean() * stride
            losses['ctm_disp_acc_axis'] = (
                (last > 0).float() == (gt > 0).float()).float().mean()
            losses['ctm_disp_keep'] = ctm._shift_keep.mean()
            _ca = getattr(ctm, '_crop_acc_all', None)
            if _ca is not None:
                losses['ctm_crop_cells'] = _ca.abs().mean()            # 累计裁掉多少格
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

            # ★ 对齐信息调制器诊断（权重 0）：
            #   gate_align_mean —— 融合级可靠性门控 r 的均值 = 对齐后 RGB 证据的平均权重；下降 = 网络开始少用已对齐的 RGB 证据
            #   film_gamma_*    —— 全局 FiLM 的逐通道缩放（起始 ≈1，std ≈0.001）
            #   film_beta_std   —— FiLM 的逐通道偏置（起始 ≈0）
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

            # ★ 分层统计（C3/C4 各一条曲线）：扩层后跨层平均就看不出"哪层在动"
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
