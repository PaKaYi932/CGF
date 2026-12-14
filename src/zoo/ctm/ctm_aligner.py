
# STATUS: PAPER — default aligner (the released configs leave ctm_type unset).
# ---------------------------------------------------------------------------
# CTM-based cross-modal alignment head.
#   ContinuousThoughtMachine : iterative synchronisation module. It reads the RGB/IR C3
#   features, predicts an offset field and warps one modality onto the other; the aligned
#   features go back to EfficientFusionEncoder, which also supervises the predicted offsets
#   through get_ctm_losses(). The internal iteration count is ctm_rounds (paper: 1).
# ---------------------------------------------------------------------------
import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
import math
from huggingface_hub import PyTorchModelHubMixin, hf_hub_download

from .modules import (
    SynapseUNET, Squeeze, SuperLinear, LearnableFourierPositionalEncoding, MultiLearnableFourierPositionalEncoding, CustomRotationalEmbedding, CustomRotationalEmbedding1D)
from .utils import compute_normalized_entropy   # 原版确定性函数

from .constants import (
    VALID_NEURON_SELECT_TYPES,
    VALID_BACKBONE_TYPES,
    VALID_POSITIONAL_EMBEDDING_TYPES
)


# ============================================================================
# 任务逻辑（这个文件到底做什么）
#   这个 CTM 是【一个单独的"模态偏移方向"判定单元】（5 类：0=不偏移 1=上 2=下 3=左 4=右）：
#   它不预测偏移量，也不改动任何特征——检测分支看到的始终是原始 proj_feats。
#
#   计算沿用原版 ctm.py，只把"单路图像"换成"rgb/ir 两路特征"：
#     compute_features : 两路各自 (特征 + 位置编码) → flatten → kv_proj(Linear+LayerNorm)
#                        → kv_rgb / kv_ir（各自 [B, L, d_input]，【不拼接】）
#                        同一空间位置的两路 token 共用同一个位置编码（同一坐标架）
#     循环 n_iter 步    : q        = q_proj(synchronisation_action)          # 单 query（由循环状态产生）
#                        read_ir  = attention_ir (q, kv_ir , kv_ir )       # 同一 query 读 IR
#                        read_rgb = attention_rgb(q, kv_rgb, kv_rgb)       # 同一 query 读 RGB
#                        state    = synapses(cat([read_rgb, read_ir, activated_state]))
#                        activated_state = trace_processor(state_trace)
#                        s_out    = compute_synchronisation(activated_state)  # out 同步表征
#                        每步      predictions[:, :, t] = output_projector(s_out)   # n_classes=5
#                                  certainties[:, :, t] = compute_certainty(...)    # 1−归一化熵
#   注意：注意力【没有任何直接监督】（没有位置/对应关系监督），唯一监督在最终的 5 类预测上，
#         所以注意力的分化/涌现只能作为副产品出现（与原版 CTM 一致）。
#   输出：predictions[B, 5, n_iter] = 每步 5 类方向 logits
#         certainties[B, 2, n_iter]、synchronisation_out（与原版返回形式一致）
#   监督：只有"方向类别"的逐步 CrossEntropy（hybrid_encoder.get_ctm_losses）
# ============================================================================






class ContinuousThoughtMachine(nn.Module, PyTorchModelHubMixin):
    """
    Continuous Thought Machine (CTM).

    Technical report: https://arxiv.org/abs/2505.05522

    Interactive Website: https://pub.sakana.ai/ctm/

    Blog: https://sakana.ai/ctm/

    Thought takes time and reasoning is a process.

    The CTM consists of three main ideas:
    1. The use of internal recurrence, enabling a dimension over which a concept analogous to thought can occur.
    1. Neuron-level models, that compute post-activations by applying private (i.e., on a per-neuron basis) MLP
       models to a history of incoming pre-activations.
    2. Synchronisation as representation, where the neural activity over time is tracked and used to compute how
       pairs of neurons synchronise with one another over time. This measure of synchronisation is the representation
       with which the CTM takes action and makes predictions.


    Args:
        iterations (int): Number of internal 'thought' ticks (T, in paper).
        d_model (int): Core dimensionality of the CTM's latent space (D, in paper).
                       NOTE: Note that this is NOT the representation used for action or prediction, but rather that which
                       is fully internal to the model and not directly connected to data.
        d_input (int): Dimensionality of projected attention outputs or direct input features.
        heads (int): Number of attention heads.
        n_synch_out (int): Number of neurons used for output synchronisation (D_out, in paper).
        n_synch_action (int): Number of neurons used for action/attention synchronisation (D_action, in paper).
        synapse_depth (int): Depth of the synapse model (U-Net if > 1, else MLP).
        memory_length (int): History length for Neuron-Level Models (M, in paper).
        deep_nlms (bool): Use deeper (2-layer) NLMs if True, else linear.
                        NOTE: we almost always use deep NLMs, but a linear NLM is faster.
        memory_hidden_dims (int): Hidden dimension size for deep NLMs.
        do_layernorm_nlm (bool): Apply LayerNorm within NLMs.
                        NOTE: we never set this to true in the paper. If you set this to true you will get strange behaviour,
                        but you can potentially encourage more periodic behaviour in the dynamics. Untested; be careful.
        backbone_type (str): Type of feature extraction backbone (e.g., 'resnet18-2', 'none').
        positional_embedding_type (str): Type of positional embedding for backbone features.
        dropout (float): Dropout rate.
        neuron_select_type (str): Neuron selection strategy ('first-last', 'random', 'random-pairing').
                        NOTE: some of this is legacy from our experimentation, but all three strategies are valid and useful.
                            We dilineate exactly which strategies we use per experiment in the paper.
                        - first-last: build a 'dense' sync matrix for output from the first D_out neurons and action from the
                                      last D_action neurons. Flatten this matrix into the synchronisation representation.
                                      This approach shares relationships for neurons and bottlenecks the gradients through them.
                                      NOTE: the synchronisation size will be (D_out/action * (D_out/action + 1))/2
                        - random: randomly select D_out neurons for the 'i' side pairings, and also D_out for the 'j' side pairings,
                                      also pairing those accross densely, resulting in a bottleneck roughly 2x as wide.
                                      NOTE: the synchronisation size will be (D_out/action * (D_out/action + 1))/2
                        - random-pairing (DEFAULT!): randomly select D_out neurons and pair these with another D_out neurons.
                                      This results in much less bottlenecking and is the most up-to-date variant.
                                      NOTE: the synchronisation size will be D_out in this case; better control.
        n_random_pairing_self (int): Number of neurons to select for self-to-self synch when random-pairing is used.
                        NOTE: when using random-pairing, i-to-i (self) synchronisation is rare, meaning that 'recovering a
                        snapshot representation' (see paper) is difficult. This alleviates that.
                        NOTE: works fine when set to 0.
    """

    def __init__(self,
                 in_channels,
                 iterations,
                 d_model,
                 d_input,
                 heads,
                 n_synch_out,
                 n_synch_action,
                 synapse_depth,
                 memory_length,
                 deep_nlms,
                 memory_hidden_dims,
                 do_layernorm_nlm,
                 backbone_type,
                 positional_embedding_type,
                 dropout=0,
                 dropout_nlm=None,
                 neuron_select_type='random-pairing',
                 n_random_pairing_self=0,
                 n_classes=6,          # 对齐任务总 logits = 2×3（前3=dx: 左/0/右，后3=dy: 上/0/下）
                 align_label_smooth=0.05,  # CE 的标签平滑（原版也是逐 tick CrossEntropy）
                 n_blocks=4,           # C3 按 2x2 切成 4 块，每块按一个 C4 处理（1600 token/块）
                 points_per_block=64,  # 每块用均匀网格取 64 个"神经点"（8x8），4 块共 256 个
                 ):
        super(ContinuousThoughtMachine, self).__init__()

        # --- Core Parameters ---
        self.in_channels = in_channels
        self.iterations = iterations
        self.d_model = d_model
        self.d_input = d_input
        self.memory_length = memory_length
        self.n_synch_out = n_synch_out
        self.n_synch_action = n_synch_action
        self.backbone_type = backbone_type
        self.positional_embedding_type = positional_embedding_type
        self.neuron_select_type = neuron_select_type
        self.memory_length = memory_length
        dropout_nlm = dropout if dropout_nlm is None else dropout_nlm

        # --- Assertions ---
        self.verify_args()

        # --- Input Processing  ---
        d_backbone = self.get_d_backbone()
        self.set_initial_rgb()
        self.set_backbone()
        self.positional_embedding = self.get_positional_embedding(d_backbone)
        # 位置编码的可学习尺度：坐标码与内容无关，尺度太大就会把内容特征淹掉
        # （注意力变成纯位置驱动、读数又退回置换不变）；太小则方向读不出来。
        # 交给训练自己找平衡（诊断键 ctm_pe_scale）。
        self.pe_scale = nn.Parameter(torch.tensor(1.0))
        # --- 诊断开关（测试工具用）---
        # keep_attn_maps=True 时，forward 会逐 tick 保存【完整】注意力图（IR/RGB 各 [B,1,H3,W3]）
        # 到 _attn_maps_*_all。训练时务必保持 False，否则 16 个 tick 的计算图全留着会爆显存。
        self.keep_attn_maps = False
        self._attn_maps_ir_all = []
        self._attn_maps_rgb_all = []
        # 与原版一致：kv 投影 = LazyLinear + LayerNorm（rgb/ir 各一份，投影不共享）
        self.kv_rgb_proj = nn.Sequential(nn.LazyLinear(self.d_input)) if heads else None    # 去掉LayerNorm
        self.kv_ir_proj = nn.Sequential(nn.LazyLinear(self.d_input)) if heads else None
        # 改进2：双向跨模态注意力 —— RGB 神经元用自己的 query 读 IR，IR 神经元用自己的 query 读 RGB
        self.q_proj_rgb = nn.LazyLinear(self.d_input) if heads else None
        self.q_proj_ir = nn.LazyLinear(self.d_input) if heads else None
        self.cross_attn_rgb2ir = nn.MultiheadAttention(self.d_input, heads, dropout, batch_first=True) if heads else None
        self.cross_attn_ir2rgb = nn.MultiheadAttention(self.d_input, heads, dropout, batch_first=True) if heads else None
        self.n_classes = n_classes                     # 对齐总 logits（本任务 = 6 = 2×3）
        assert self.n_classes % 2 == 0, '双头输出需要 n_classes 为偶数'
        self.n_axis_classes = self.n_classes // 2      # 每轴 3 类：0=无 1=负(左/上) 2=正(右/下)

        # --- C3 分块（把 C3 当 4 个 C4 输入）---
        # C3(stride 8, 640 输入 → 80x80 = 6400 token) 整张做注意力的话 token 数是 C4 的 4 倍；
        # 这里按 2x2 切成 4 块，每块 40x40 = 1600 token，与原来的 C4 完全同规模，
        # 于是每块复用同一套 C4 通路（双向交叉注意力）。
        # 再每块用【均匀网格】取 points_per_block 个位置上的注意力响应作为"神经点"，
        # 4 块的点拼接成 n_points 维，作为突触(synapses)的输入（替换原来的 read）。
        assert n_blocks in (1, 4), 'n_blocks 只支持 1(整张) 或 4(2x2)'
        self.n_blocks = int(n_blocks)
        self.points_per_block = int(points_per_block)
        self.n_points = self.n_blocks * self.points_per_block
        _g = int(round(math.sqrt(self.points_per_block)))
        assert _g * _g == self.points_per_block, 'points_per_block 必须是完全平方数（64 → 8x8）'
        self.attn_grid = _g * (2 if self.n_blocks == 4 else 1)   # 采样点在整图上的粗网格边长
        print('CTM: C3 分块 n_blocks=%d, 每块点=%d, 共 %d 点, 粗网格 %dx%d' % (
            self.n_blocks, self.points_per_block, self.n_points, self.attn_grid, self.attn_grid))
        self.align_label_smooth = align_label_smooth   # CE 标签平滑

        # --- Core CTM Modules ---
        # 改进1：模态分离的神经元 —— d_model 拆成 RGB 半区(前) 与 IR 半区(后)，各用独立突触更新
        assert d_model % 2 == 0, '模态分离需要 d_model 为偶数'
        self.mod_split = d_model // 2
        assert self.mod_split >= self.n_synch_out, '半区宽度 < n_synch_out'
        self.synapses_rgb = self.get_synapses(synapse_depth, self.mod_split, dropout)
        self.synapses_ir = self.get_synapses(synapse_depth, self.mod_split, dropout)
        self.trace_processor = self.get_neuron_level_models(deep_nlms, do_layernorm_nlm, memory_length,
                                                            memory_hidden_dims, d_model, dropout_nlm)

        #  --- Start States ---
        self.register_parameter('start_activated_state', nn.Parameter(
            torch.zeros((d_model)).uniform_(-math.sqrt(1 / (d_model)), math.sqrt(1 / (d_model)))))
        self.register_parameter('start_trace', nn.Parameter(
            torch.zeros((d_model, memory_length)).uniform_(-math.sqrt(1 / (d_model + memory_length)),
                                                           math.sqrt(1 / (d_model + memory_length)))))

        # --- Synchronisation ---
        self.neuron_select_type_out, self.neuron_select_type_action = self.get_neuron_select_type()
        self.synch_representation_size_action = self.calculate_synch_representation_size(self.n_synch_action)
        self.synch_representation_size_out = self.calculate_synch_representation_size(self.n_synch_out)

        for synch_type, size in (('action', self.synch_representation_size_action),
                                 ('out', self.synch_representation_size_out)):
            print(f"Synch representation size {synch_type}: {size}")
        if self.synch_representation_size_action:  # if not zero
            self._setup_modality_synch(self.n_synch_action)
        else:
            self._setup_modality_synch(self.n_synch_out, only_out=True)

        # --- Output Processing（双头：前 3 = dx 轴，后 3 = dy 轴，各 3 类）---
        # 读数头前先 LayerNorm：实测 ‖s‖ ≈ 0.009 而 output_projector 的 bias ≈ 0.09，
        # 导致 logits 几乎全是 bias、与输入无关（s→logits 这一步掉了 94 倍）。
        # 归一化后 logits 由 s 的【方向】驱动，s 里 ~1% 的输入信息才不会被幅度淹没。
        self.readout_dim = self.synch_representation_size_out \
            + 2 * self.synch_representation_size_action
        self.out_norm = nn.LayerNorm(self.readout_dim)
        self.output_projector = nn.Sequential(nn.LazyLinear(self.n_classes))

    @classmethod
    def _from_pretrained(
            cls,
            *,
            model_id: str,
            revision=None,
            cache_dir=None,
            force_download=False,
            proxies=None,
            resume_download=None,
            local_files_only=False,
            token=None,
            map_location="cpu",
            strict=False,
            **model_kwargs,
    ):
        """Override to handle lazy weights initialization."""
        model = cls(**model_kwargs).to(map_location)

        # The CTM contains Lazy modules, so we must run a dummy forward pass to initialize them
        if "imagenet" in model_id:
            dummy_input = torch.randn(1, 3, 224, 224, device=map_location)
        elif "maze-large" in model_id:
            dummy_input = torch.randn(1, 3, 99, 99, device=map_location)
        else:
            raise NotImplementedError

        with torch.no_grad():
            _ = model(dummy_input)

        model_file = hf_hub_download(
            repo_id=model_id,
            filename="model.safetensors",
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            proxies=proxies,
            resume_download=resume_download,
            token=token,
            local_files_only=local_files_only,
        )
        from safetensors.torch import load_model as load_model_as_safetensor
        load_model_as_safetensor(model, model_file, strict=strict, device=map_location)

        model.eval()
        return model

    # --- Core CTM Methods ---

    def compute_synchronisation(self, activated_state, decay_alpha, decay_beta, r, synch_type):
        """
        Computes synchronisation to be used as a vector representation.

        A neuron has what we call a 'trace', which is a history (time series) that changes with internal
        recurrence. i.e., it gets longer with every internal tick. There are pre-activation traces
        that are used in the NLMs and post-activation traces that, in theory, are used in this method.

        We define sychronisation between neuron i and j as the dot product between their respective
        time series. Since there can be many internal ticks, this process can be quite compute heavy as it
        involves many dot products that repeat computation at each step.

        Therefore, in practice, we update the synchronisation based on the current post-activations,
        which we call the 'activated state' here. This is possible because the inputs to synchronisation
        are only updated recurrently at each step, meaning that there is a linear recurrence we can
        leverage.

        See Appendix TODO of the Technical Report (TODO:LINK) for the maths that enables this method.
        """

        if synch_type == 'action_rgb':
            n_synch = self.n_synch_action
            neuron_indices_left = self.action_rgb_neuron_indices_left
            neuron_indices_right = self.action_rgb_neuron_indices_right
        elif synch_type == 'action_ir':
            n_synch = self.n_synch_action
            neuron_indices_left = self.action_ir_neuron_indices_left
            neuron_indices_right = self.action_ir_neuron_indices_right
        elif synch_type == 'out':  # 跨模态：RGB[i] × IR[i]
            n_synch = self.n_synch_out
            neuron_indices_left = self.out_neuron_indices_left
            neuron_indices_right = self.out_neuron_indices_right

        if self.neuron_select_type in ('first-last', 'random'):
            # For first-last and random, we compute the pairwise sync between all selected neurons
            if self.neuron_select_type == 'first-last':
                if synch_type == 'action':  # Use last n_synch neurons for action
                    selected_left = selected_right = activated_state[:, -n_synch:]
                elif synch_type == 'out':  # Use first n_synch neurons for out
                    selected_left = selected_right = activated_state[:, :n_synch]
            else:  # Use the randomly selected neurons
                selected_left = activated_state[:, neuron_indices_left]
                selected_right = activated_state[:, neuron_indices_right]

            # Compute outer product of selected neurons
            outer = selected_left.unsqueeze(2) * selected_right.unsqueeze(1)
            # Resulting matrix is symmetric, so we only need the upper triangle
            i, j = torch.triu_indices(n_synch, n_synch)
            pairwise_product = outer[:, i, j]

        elif self.neuron_select_type == 'random-pairing':
            # For random-pairing, we compute the sync between specific pairs of neurons
            left = activated_state[:, neuron_indices_left]
            right = activated_state[:, neuron_indices_right]
            pairwise_product = left * right
        else:
            raise ValueError("Invalid neuron selection type")

        # Compute synchronisation recurrently
        if decay_alpha is None or decay_beta is None:
            decay_alpha = pairwise_product
            decay_beta = torch.ones_like(pairwise_product)
        else:
            decay_alpha = r * decay_alpha + pairwise_product
            decay_beta = r * decay_beta + 1

        synchronisation = decay_alpha / (torch.sqrt(decay_beta))
        return synchronisation, decay_alpha, decay_beta

    def compute_features(self, f_rgb, f_ir):
        """把两路输入各自变成 4 组 key/value token（C3 按 2x2 切，每块按一个 C4 处理）。

        两路各自 (特征 + 位置编码) → flatten → kv_proj → 按 2x2 拆成 n_blocks 组。

        ★ 位置编码必须开（ctm_pe != none）：读数是"单个 query 对 token 集合的加权平均"，
          对 token 的排列完全不变。若 token 的值里不含坐标，那么把同一内容平移 +d 与 −d
          得到的是【同一个 token 多重集】→ 读数逐位相同 → 位移的"方向"在表示层就不存在
          （实测 pe_scale=0 时方向可分性精确为 0.0000）。
          坐标码在【整张 C3】上算，所以 4 块之间的坐标是全局唯一的，拼起来仍是同一坐标架。

        Returns:
            kv_rgb / kv_ir: [B, n_blocks, Lb, d]，Lb = (H/2)*(W/2)（每块 1600 @640 输入）
        """
        rgb_pos_emb = self.positional_embedding(f_rgb)
        ir_pos_emb = self.positional_embedding(f_ir)
        kv_rgb = self._to_block_kv(self._add_pe(f_rgb, rgb_pos_emb), self.kv_rgb_proj)
        kv_ir = self._to_block_kv(self._add_pe(f_ir, ir_pos_emb), self.kv_ir_proj)
        return kv_rgb, kv_ir

    def _to_block_kv(self, f, proj):
        """[B,C,H,W] → (特征+PE) → flatten → proj → [B, n_blocks, H/2*W/2, d]。"""
        B, C, H, W = f.shape
        assert H % 2 == 0 and W % 2 == 0, 'C3 的 H/W 需为偶数才能 2x2 切块'
        tk = proj(f.flatten(2).transpose(1, 2))                    # [B, H*W, d]
        if self.n_blocks == 1:
            return tk.unsqueeze(1)                                 # [B, 1, H*W, d]
        hb, wb = H // 2, W // 2
        d = tk.shape[-1]
        # (B, 2, hb, 2, wb, d) → (B, 2, 2, hb, wb, d) → (B, 4, hb*wb, d)
        tk = tk.reshape(B, 2, hb, 2, wb, d).permute(0, 1, 3, 2, 4, 5).reshape(B, self.n_blocks, hb * wb, d)
        return tk

    def grid_indices(self, hb, wb, device):
        """块内【均匀网格采样】出 points_per_block 个位置（一维索引）。
        4 块的采样点并起来，正好覆盖整张 C3 的一张粗网格（attn_grid x attn_grid）。"""
        g = int(round(math.sqrt(self.points_per_block)))
        ys = torch.linspace(0, hb - 1, g, device=device).round().long()      # [g]
        xs = torch.linspace(0, wb - 1, g, device=device).round().long()      # [g]
        return (ys.unsqueeze(1) * wb + xs.unsqueeze(0)).reshape(-1)          # [g*g]

    def _add_pe(self, f, pe):
        """把位置编码加到特征图上（带可学习尺度 pe_scale，避免坐标码淹没内容特征）。
        pe 在 'none' 时是常数 0；H != W 时把坐标码插值到特征图尺寸。"""
        if not torch.is_tensor(pe):
            return f
        if pe.shape[-2:] != f.shape[-2:]:
            pe = F.interpolate(pe, size=f.shape[-2:], mode='bilinear', align_corners=False)
        pe = pe / (pe.pow(2).mean().sqrt() + 1e-6) * (f.pow(2).mean().sqrt() + 1e-6)
        return f + self.pe_scale * pe


    def compute_certainty(self, current_prediction):
        """
        Compute the certainty of the current prediction（双头：两轴各 3 类熵取平均）。

        certainty = 1 − normalized entropy；按原版 stack((ne, 1−ne), −1) 返回。
        Args:    current_prediction [B, n_classes=6]（前 3 = dx，后 3 = dy）
        Returns: [B, 2]，第 0 列 = 归一化熵（两轴平均），第 1 列 = 确定性
        """
        B = current_prediction.size(0)
        ne_x = compute_normalized_entropy(current_prediction[:, :self.n_axis_classes], reduction=None)
        ne_y = compute_normalized_entropy(current_prediction[:, self.n_axis_classes:], reduction=None)
        ne = (ne_x + ne_y) / 2
        return torch.stack((ne, 1 - ne), -1)                                      # [B, 2]

    def align_step_confidence(self, logits=None):
        """逐步确定性 [B, n_iter] = 1 − 归一化熵（dx/dy 两轴各 3 类熵取平均）。"""
        z = self._misalign_all if logits is None else logits          # [B, n_classes=6, n_iter]
        B, _, T = z.shape
        z = z.permute(0, 2, 1)                                       # [B, T, 6]
        ne_x = compute_normalized_entropy(z[..., :self.n_axis_classes].reshape(-1, self.n_axis_classes), reduction=None)
        ne_y = compute_normalized_entropy(z[..., self.n_axis_classes:].reshape(-1, self.n_axis_classes), reduction=None)
        ne = (ne_x + ne_y) / 2
        return (1.0 - ne).reshape(B, T)

    def set_initial_rgb(self):
        """
        In this alignment task the input feature maps are already projected to
        hidden_dim by the encoder, so no channel adaptation is needed.  We use
        Identity instead of a LazyConv2d: the LazyConv2d would never be called
        in forward() (compute_features skips it) and would leave an uninitialised
        Lazy parameter that breaks EMA deepcopy + requires_grad_().
        """
        self.initial_rgb = nn.Identity()

    def get_d_backbone(self):
        """
        Get the dimensionality of the backbone output, to be used for positional embedding setup.

        This is a little bit complicated for resnets, but the logic should be easy enough to read below.
        """
        if self.backbone_type == 'shallow-wide':
            return 2048
        elif self.backbone_type == 'parity_backbone':
            return self.d_input
        elif 'resnet' in self.backbone_type:
            if '18' in self.backbone_type or '34' in self.backbone_type:
                if self.backbone_type.split('-')[1] == '1':
                    return 64
                elif self.backbone_type.split('-')[1] == '2':
                    return 128
                elif self.backbone_type.split('-')[1] == '3':
                    return 256
                elif self.backbone_type.split('-')[1] == '4':
                    return 512
                else:
                    raise NotImplementedError
            else:
                if self.backbone_type.split('-')[1] == '1':
                    return 256
                elif self.backbone_type.split('-')[1] == '2':
                    return 512
                elif self.backbone_type.split('-')[1] == '3':
                    return 1024
                elif self.backbone_type.split('-')[1] == '4':
                    return 2048
                else:
                    raise NotImplementedError
        elif self.backbone_type == 'none':
            return self.in_channels
        else:
            raise ValueError(f"Invalid backbone_type: {self.backbone_type}")

    def set_backbone(self):
        """
        The aligner receives already-projected features, so no backbone is used.
        We set Identity instead of a real ResNet: the backbone would never be
        called in forward() (compute_features skips it), and its LazyConv2d
        would stay uninitialised and break EMA deepcopy + requires_grad_().
        backbone_type is kept as a string so get_d_backbone() / verify_args()
        still work.
        """
        self.backbone = nn.Identity()

    def get_positional_embedding(self, d_backbone):
        """
        Get the positional embedding module.

        For Imagenet and mazes we used NO positional embedding, and largely don't think
        that it is necessary as the CTM can build up its own internal world model when
        observing.

        LearnableFourierPositionalEncoding:
            Implements Algorithm 1 from "Learnable Fourier Features for Multi-Dimensional
            Spatial Positional Encoding" (https://arxiv.org/pdf/2106.02795.pdf).
            Provides positional information for 2D feature maps.

            (MultiLearnableFourierPositionalEncoding uses multiple feature scales)

        CustomRotationalEmbedding:
            Simple sinusoidal embedding to encourage interpretability
        """
        if self.positional_embedding_type == 'learnable-fourier':
            return LearnableFourierPositionalEncoding(d_backbone, gamma=1 / 2.5)
        elif self.positional_embedding_type == 'multi-learnable-fourier':
            return MultiLearnableFourierPositionalEncoding(d_backbone)
        elif self.positional_embedding_type == 'custom-rotational':
            return CustomRotationalEmbedding(d_backbone)
        elif self.positional_embedding_type == 'custom-rotational-1d':
            return CustomRotationalEmbedding1D(d_backbone)
        elif self.positional_embedding_type == 'none':
            return lambda x: 0  # Default no-op
        else:
            raise ValueError(f"Invalid positional_embedding_type: {self.positional_embedding_type}")

    def get_neuron_level_models(self, deep_nlms, do_layernorm_nlm, memory_length, memory_hidden_dims, d_model, dropout):
        """
        Neuron level models are one of the core innovations of the CTM. They apply separate MLPs/linears to
        each neuron.
        NOTE: the name 'SuperLinear' is largely legacy, but its purpose is to apply separate linear layers
            per neuron. It is sort of a 'grouped linear' function, where the group size is equal to 1.
            One could make the group size bigger and use fewer parameters, but that is future work.

        NOTE: We used GLU() nonlinearities because they worked well in practice.
        """
        if deep_nlms:
            return nn.Sequential(
                nn.Sequential(
                    SuperLinear(in_dims=memory_length, out_dims=2 * memory_hidden_dims, N=d_model,
                                do_norm=do_layernorm_nlm, dropout=dropout),
                    nn.GLU(),
                    SuperLinear(in_dims=memory_hidden_dims, out_dims=2, N=d_model,
                                do_norm=do_layernorm_nlm, dropout=dropout),
                    nn.GLU(),
                    Squeeze(-1)
                )
            )
        else:
            return nn.Sequential(
                nn.Sequential(
                    SuperLinear(in_dims=memory_length, out_dims=2, N=d_model,
                                do_norm=do_layernorm_nlm, dropout=dropout),
                    nn.GLU(),
                    Squeeze(-1)
                )
            )

    def get_synapses(self, synapse_depth, d_model, dropout):
        """
        The synapse model is the recurrent model in the CTM. It's purpose is to share information
        across neurons. If using depth of 1, this is just a simple single layer with nonlinearity and layernomr.
        For deeper synapse models we use a U-NET structure with many skip connections. In practice this performs
        better as it enables multi-level information mixing.

        The intuition with having a deep UNET model for synapses is that the action of synaptic connections is
        not necessarily a linear one, and that approximate a synapose 'update' step in the brain is non trivial.
        Hence, we set it up so that the CTM can learn some complex internal rule instead of trying to approximate
        it ourselves.
        """
        if synapse_depth == 1:
            return nn.Sequential(
                nn.Dropout(dropout),
                nn.LazyLinear(d_model * 2),
                nn.GLU(),
                nn.LayerNorm(d_model)
            )
        else:
            return SynapseUNET(d_model, synapse_depth, 16, dropout)  # hard-coded minimum width of 16; future work TODO.

    def set_synchronisation_parameters(self, synch_type: str, n_synch: int, n_random_pairing_self: int = 0):
        """
        1. Set the buffers for selecting neurons so that these indices are saved into the model state_dict.
        2. Set the parameters for learnable exponential decay when computing synchronisation between all
            neurons.
        """
        assert synch_type in ('out', 'action'), f"Invalid synch_type: {synch_type}"
        left, right = self.initialize_left_right_neurons(synch_type, self.d_model, n_synch, n_random_pairing_self)
        synch_representation_size = self.synch_representation_size_action if synch_type == 'action' else self.synch_representation_size_out
        self.register_buffer(f'{synch_type}_neuron_indices_left', left)
        self.register_buffer(f'{synch_type}_neuron_indices_right', right)
        self.register_parameter(f'decay_params_{synch_type}',
                                nn.Parameter(torch.zeros(synch_representation_size), requires_grad=True))

    def initialize_left_right_neurons(self, synch_type, d_model, n_synch, n_random_pairing_self=0):
        """
        Initialize the left and right neuron indices based on the neuron selection type.
        This complexity is owing to legacy experiments, but we retain that these types of
        neuron selections are interesting to experiment with.
        """
        if self.neuron_select_type == 'first-last':
            if synch_type == 'out':
                neuron_indices_left = neuron_indices_right = torch.arange(0, n_synch)
            elif synch_type == 'action':
                neuron_indices_left = neuron_indices_right = torch.arange(d_model - n_synch, d_model)

        elif self.neuron_select_type == 'random':
            neuron_indices_left = torch.from_numpy(np.random.choice(np.arange(d_model), size=n_synch))
            neuron_indices_right = torch.from_numpy(np.random.choice(np.arange(d_model), size=n_synch))

        elif self.neuron_select_type == 'random-pairing':
            assert n_synch > n_random_pairing_self, f"Need at least {n_random_pairing_self} pairs for {self.neuron_select_type}"
            neuron_indices_left = torch.from_numpy(np.random.choice(np.arange(d_model), size=n_synch))
            neuron_indices_right = torch.concatenate((neuron_indices_left[:n_random_pairing_self], torch.from_numpy(
                np.random.choice(np.arange(d_model), size=n_synch - n_random_pairing_self))))

        device = self.start_activated_state.device
        return neuron_indices_left.to(device), neuron_indices_right.to(device)

    def _setup_modality_synch(self, n_synch, only_out=False):
        """改进1：模态分离的同步。
        action_rgb / action_ir : 各自半区内部的随机配对（分别驱动 q_rgb / q_ir）
        out                    : RGB[i] × IR[i] 的跨模态配对（对齐读数 s_cross）
        """
        m = self.mod_split
        dev = self.start_activated_state.device
        rng = np.random.RandomState(0)
        if only_out:
            streams = [('out', torch.arange(n_synch), m + torch.arange(n_synch))]
        else:
            l_rgb = rng.choice(np.arange(0, m), size=n_synch, replace=False)
            r_rgb = rng.choice(np.arange(0, m), size=n_synch, replace=False)
            l_ir = rng.choice(np.arange(m, self.d_model), size=n_synch, replace=False)
            r_ir = rng.choice(np.arange(m, self.d_model), size=n_synch, replace=False)
            streams = [('action_rgb', torch.from_numpy(l_rgb), torch.from_numpy(r_rgb)),
                       ('action_ir', torch.from_numpy(l_ir), torch.from_numpy(r_ir)),
                       ('out', torch.arange(n_synch), m + torch.arange(n_synch))]
        for name, l, r in streams:
            self.register_buffer(f'{name}_neuron_indices_left', l.to(dev))
            self.register_buffer(f'{name}_neuron_indices_right', r.to(dev))
            # decay 初始 0（已取消 0.5 初始化）→ r = exp(0) = 1.0，即原版 CTM 的默认
            # （无限记忆）。这是可学习参数，训练中想遗忘就能自己把 r 压下来。
            # 注意：这里必须用循环变量 name / n_synch；synch_type 与
            # synch_representation_size 是 set_synchronisation_parameters 里的变量，本方法没有。
            self.register_parameter(f'decay_params_{name}', nn.Parameter(torch.zeros(n_synch)))

    def get_neuron_select_type(self):
        """
        Another helper method to accomodate our legacy neuron selection types.
        TODO: additional experimentation and possible removal of 'first-last' and 'random'
        """
        print(f"Using neuron select type: {self.neuron_select_type}")
        if self.neuron_select_type == 'first-last':
            neuron_select_type_out, neuron_select_type_action = 'first', 'last'
        elif self.neuron_select_type in ('random', 'random-pairing'):
            neuron_select_type_out = neuron_select_type_action = self.neuron_select_type
        else:
            raise ValueError(f"Invalid neuron selection type: {self.neuron_select_type}")
        return neuron_select_type_out, neuron_select_type_action

    # --- Utilty Methods ---

    def verify_args(self):
        """
        Verify the validity of the input arguments to ensure consistent behaviour.
        Specifically when selecting neurons for sychronisation using 'first-last' or 'random',
        one needs the right number of neurons
        """
        assert self.neuron_select_type in VALID_NEURON_SELECT_TYPES, \
            f"Invalid neuron selection type: {self.neuron_select_type}"

        assert self.backbone_type in VALID_BACKBONE_TYPES + ['none'], \
            f"Invalid backbone_type: {self.backbone_type}"

        assert self.positional_embedding_type in VALID_POSITIONAL_EMBEDDING_TYPES + ['none'], \
            f"Invalid positional_embedding_type: {self.positional_embedding_type}"

        if self.neuron_select_type == 'first-last':
            assert self.d_model >= (self.n_synch_out + self.n_synch_action), \
                "d_model must be >= n_synch_out + n_synch_action for neuron subsets"

        # 原版这条断言针对"CTM 自带 backbone"的场景；本仓库的输入是外部投影好的 4D 特征图，
        # 位置编码直接作用在特征图上（同一模块作用于两路 → 同坐标架共用同一位置码），因此允许。
        if self.backbone_type == 'none' and self.positional_embedding_type != 'none':
            assert self.positional_embedding_type in VALID_POSITIONAL_EMBEDDING_TYPES, \
                f'Invalid positional_embedding_type: {self.positional_embedding_type}'

    def calculate_synch_representation_size(self, n_synch):
        """
        Calculate the size of the synchronisation representation based on neuron selection type.
        """
        if self.neuron_select_type == 'random-pairing':
            synch_representation_size = n_synch
        elif self.neuron_select_type in ('first-last', 'random'):
            synch_representation_size = (n_synch * (n_synch + 1)) // 2
        else:
            raise ValueError(f"Invalid neuron selection type: {self.neuron_select_type}")
        return synch_representation_size

    def forward(self, f_rgb, f_ir):
        """交叉注意力版 forward：其余计算（synapses / NLM / 同步 / 读数）与 ctm.py 一致。

        Args:
            f_rgb / f_ir: [B, C, H, W]，同尺度同通道（本仓库传 ctm_level 层的 1x1 投影特征）

        Returns:
            predictions [B, n_classes, n_iter]：每步 5 类方向 logits
            certainties [B, 2, n_iter]：每步 (归一化熵, 确定性)
            synchronisation_out：最后一步的 out 同步表征
        另存 self.align_info（逐步的跨模态对齐信息，供下游取用）：
            read_rgb / read_ir [B, d, n_iter]：同一个 query 分别读 RGB / IR 得到的内容
            attn_rgb / attn_ir [B, L, n_iter]：对应的逐位置注意力图（对应关系）
        """
        B = f_rgb.size(0)
        device = f_rgb.device

        # --- Featurise Input Data（两路各自投影，不拼接）---
        kv_rgb, kv_ir = self.compute_features(f_rgb, f_ir)                        # 各 [B, L, d_input]
        if self.keep_attn_maps:
            self._attn_maps_ir_all, self._attn_maps_rgb_all = [], []
        _hb, _wb = f_rgb.shape[2] // 2, f_rgb.shape[3] // 2
        self._sel = self.grid_indices(_hb, _wb, device)      # [points_per_block] 块内采样位置
        assert self._sel.numel() == self.points_per_block

        # --- Initialise Recurrent State ---
        state_trace = self.start_trace.unsqueeze(0).expand(B, -1, -1)             # (B, H, T)
        activated_state = self.start_activated_state.unsqueeze(0).expand(B, -1)   # (B, H)

        # --- Prepare Storage for Outputs per Iteration ---
        predictions = torch.empty(B, self.n_classes, self.iterations, device=device, dtype=torch.float32)
        certainties = torch.empty(B, 2, self.iterations, device=device, dtype=torch.float32)
        self._synch_all = torch.empty(B, self.synch_representation_size_out, self.iterations,
                                      device=device, dtype=torch.float32)         # 可视化
        self._read_rgb_all = torch.empty(B, self.d_input, self.iterations, device=device, dtype=torch.float32)
        self._read_ir_all = torch.empty(B, self.d_input, self.iterations, device=device, dtype=torch.float32)
        # 注意力诊断量存【采样出的神经点】（n_points = 4 块 x 8x8 = 256），
        # 4 块的采样点在整图上拼成 attn_grid x attn_grid 的粗网格（可视化 reshape 用）
        self._attn_rgb_all = torch.empty(B, self.n_points, self.iterations, device=device, dtype=torch.float32)
        self._attn_ir_all = torch.empty(B, self.n_points, self.iterations, device=device, dtype=torch.float32)
        self._cross_diff_all = torch.empty(B, self.d_input, self.iterations, device=device, dtype=torch.float32)

        # --- Initialise Recurrent Synch Values（三路）---
        decay_alpha_rgb, decay_beta_rgb = None, None
        decay_alpha_ir, decay_beta_ir = None, None
        for _p in (self.decay_params_action_rgb, self.decay_params_action_ir, self.decay_params_out):
            _p.data = torch.clamp(_p, 0, 15)                      # Fix from github user: kuviki
        r_rgb = torch.exp(-self.decay_params_action_rgb).unsqueeze(0).repeat(B, 1)
        r_ir = torch.exp(-self.decay_params_action_ir).unsqueeze(0).repeat(B, 1)
        r_out = torch.exp(-self.decay_params_out).unsqueeze(0).repeat(B, 1)

        _, decay_alpha_out, decay_beta_out = self.compute_synchronisation(
            activated_state, None, None, r_out, synch_type='out')

        # --- Recurrent Loop  ---
        for stepi in range(self.iterations):

            # --- 各模态的同步（模态内）→ 各自的 query ---
            s_rgb, decay_alpha_rgb, decay_beta_rgb = self.compute_synchronisation(
                activated_state, decay_alpha_rgb, decay_beta_rgb, r_rgb, synch_type='action_rgb')
            s_ir, decay_alpha_ir, decay_beta_ir = self.compute_synchronisation(
                activated_state, decay_alpha_ir, decay_beta_ir, r_ir, synch_type='action_ir')

            # --- 双向跨模态注意力【逐块】：4 块各自按一个 C4 处理，共享同一个 query ---
            q_rgb = self.q_proj_rgb(s_rgb) .unsqueeze(1)     # [B,1,d]
            q_ir = self.q_proj_ir(s_ir).unsqueeze(1)
            _pts_ir, _pts_rgb, _rd_ir, _rd_rgb = [], [], [], []
            _map_ir = []                                            # 每块的完整 IR 注意力图（辅助检测头用）
            _map_rgb = []                                           # 每块的完整 RGB 注意力图（诊断用）
            for _bi in range(self.n_blocks):
                _kvi = kv_ir[:, _bi]                                # [B, Lb, d]
                _kvr = kv_rgb[:, _bi]
                _r_ir, _w_ir = self.cross_attn_rgb2ir(q_rgb, _kvi, _kvi,
                                                      average_attn_weights=False, need_weights=True)
                _r_rgb, _w_rgb = self.cross_attn_ir2rgb(q_ir, _kvr, _kvr,
                                                        average_attn_weights=False, need_weights=True)
                # 神经点 = 块内【均匀网格】位置上的注意力响应（沿头平均）
                _a_ir = _w_ir.mean(dim=1)[:, 0, :]                  # [B, Lb]
                _a_rgb = _w_rgb.mean(dim=1)[:, 0, :]
                _pts_ir.append(_a_ir[:, self._sel])                 # [B, points_per_block]
                _map_ir.append(_a_ir)
                _pts_rgb.append(_a_rgb[:, self._sel])
                _map_rgb.append(_a_rgb)
                _rd_ir.append(_r_ir.squeeze(1))
                _rd_rgb.append(_r_rgb.squeeze(1))
            # 完整 IR 注意力图：4 块 hb×wb 拼回 C3 网格 [B,1,H3,W3]。
            # 每次 tick 覆盖 → 只保留最后一个 tick 的计算图（省显存，且经 q 依赖全部历史）。
            # 供 hybrid_encoder 的辅助检测头使用（检测损失由此直达注意力）。
            def _tile(maps):
                return torch.stack([_a.reshape(B, _hb, _wb) for _a in maps], dim=1 \
                    ).reshape(B, 2, 2, _hb, _wb).permute(0, 1, 3, 2, 4).reshape(B, 1, 2 * _hb, 2 * _wb)
            self._attn_map_ir = _tile(_map_ir)
            self._attn_map_rgb = _tile(_map_rgb)
            if self.keep_attn_maps:      # 诊断：逐 tick 留一份完整图（测试工具会打开）
                self._attn_maps_ir_all.append(self._attn_map_ir)
                self._attn_maps_rgb_all.append(self._attn_map_rgb)
            pts_ir = torch.cat(_pts_ir, dim=-1)                     # [B, n_points] = [B, 256]
            pts_rgb = torch.cat(_pts_rgb, dim=-1)
            read_from_ir = torch.stack(_rd_ir, 0).mean(0)           # [B, d]（块内平均，仅诊断/记录）
            read_from_rgb = torch.stack(_rd_rgb, 0).mean(0)

            # --- 改进1：只更新对应模态的神经元；突触输入 = 【4 块神经点拼接】(替换原 read)---
            state_rgb = self.synapses_rgb(torch.cat([pts_ir, activated_state[:, :self.mod_split]], dim=-1))
            state_ir = self.synapses_ir(torch.cat([pts_rgb, activated_state[:, self.mod_split:]], dim=-1))
            state = torch.cat([state_rgb, state_ir], dim=-1)      # [B, d_model]
            state_trace = torch.cat((state_trace[:, :, 1:], state.unsqueeze(-1)), dim=-1)
            activated_state = self.trace_processor(state_trace)

            # --- 跨模态同步（RGB×IR）→ 对齐读数 ---
            s_cross, decay_alpha_out, decay_beta_out = self.compute_synchronisation(
                activated_state, decay_alpha_out, decay_beta_out, r_out, synch_type='out')

            # --- Get Predictions and Certainties（读数 = 跨模态同步 + 两路模态内同步）---
            readout = self.out_norm(torch.cat([s_cross, s_rgb, s_ir], dim=-1))   # [B, readout_dim]
            current_prediction = self.output_projector(readout)
            current_certainty = self.compute_certainty(current_prediction)

            predictions[..., stepi] = current_prediction
            certainties[..., stepi] = current_certainty
            self._synch_all[..., stepi] = s_cross
            self._read_rgb_all[..., stepi] = read_from_rgb        # IR 的 query 读 RGB（块内平均）
            self._read_ir_all[..., stepi] = read_from_ir          # RGB 的 query 读 IR（块内平均）
            self._cross_diff_all[..., stepi] = read_from_ir - read_from_rgb
            self._attn_rgb_all[..., stepi] = pts_ir               # 4 块的神经点（RGB→IR 响应）
            self._attn_ir_all[..., stepi] = pts_rgb               # 4 块的神经点（IR→RGB 响应）

        self._misalign_all = predictions

        # --- Return Values (align_step_confidence / tools read self._misalign_all) ---
        synchronisation_out = s_cross
        return predictions, certainties, synchronisation_out

    @property
    def align_info(self):
        """跨模态对齐信息（最后一步），供下游取用（本仓库检测通路不消费，只暴露）。"""
        return {'read_rgb': self._read_rgb_all[..., -1], 'read_ir': self._read_ir_all[..., -1],
                'attn_rgb': self._attn_rgb_all[..., -1], 'attn_ir': self._attn_ir_all[..., -1],
                'cross_diff': self._cross_diff_all[..., -1],
                'read_rgb_all': self._read_rgb_all, 'read_ir_all': self._read_ir_all,
                'attn_rgb_all': self._attn_rgb_all, 'attn_ir_all': self._attn_ir_all,
                'cross_diff_all': self._cross_diff_all}
