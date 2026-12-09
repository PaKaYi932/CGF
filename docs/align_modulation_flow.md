# 调制（region 模式）用到的对齐信息，以及它们的获取流程

> 代码口径：`ctm_type = 'cropalign'`、`ctm_align_mode = 'region'`，配置见
> `configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml`。
> 对齐模块读 **C3**（stride 8，80×80 格），区域 128 px = 16 格 → G = 5、R = 25 区，dmax = 3.5 格，T = 4 轮。
>
> **方案 A（当前实现）**：几何只做**硬 warp**，不再混合 warp 前后的同一模态特征；
> 门控搬到融合处，只加权"已对齐的 RGB 证据"进入 FPN/PAN 的权重。
> 旧写法 `x=(1−g)·f1+g·Samp(f1,d)` 已废弃（理由见第 6 节）。

调制器（`src/zoo/ctm/align_modulate.py`）**不拼通道、不加注入项、不混合特征**，
对齐信息只走两个入口：

| 入口 | 形态 | 作用位置 |
|---|---|---|
| ① 融合级可靠性门控 `r` | 条件图 `[B, 4, S, S]`（仅可靠性量） | 只用在 **被 warp 的 RGB 支路**：`x1 ← r ⊙ FiLM(Samp(f1,d))` |
| ② 全局 FiLM | 条件向量 `[B, 14]` | 所有调制层（C3、C4）× 两条支路（`ctm_use_film` 可关） |

## 1. 六个逐区域对齐量（= 条件图的 6 个通道）

| # | 量 | 形状 | 含义 | 怎么算出来 | 代码 |
|---|---|---|---|---|---|
| 1 | `disp_regions` dx | `[B,25]` | 该区 x 总位移（原始格） | 双向注意力对居中格坐标的期望，再除以 λ 与放大率 m，最后按累计 out = cum_k + r_t 落位 | `ctm_crop_align.py:254-283, 307` |
| 2 | `disp_regions` dy | `[B,25]` | 该区 y 总位移 | 同上 | 同上 |
| 3 | `λ1`（sharp1） | `[B,25]` | RGB→IR 方向置信 | `Σ wb·sh1`，`sh` = 注意力锐度 `(ST·Σa²−1)/(ST−1)` | `:305`（`sh` 见 `:261-263`） |
| 4 | `λ2`（sharp2） | `[B,25]` | IR→RGB 方向置信 | `Σ wb·sh2` | `:306` |
| 5 | `agree` | `[B,25]` | 内点一致度 | `Σ wb·inl`，`inl = 1/(1+(dev/MAD)²)` | `:303`（`inl` 见 `:265-269`） |
| 6 | `λ`（lam） | `[B,25]` | 几何读数收缩系数，[0.5, 1] | 位置项最小二乘投影 `Σ wt((d1+d2)·p) / 2Σ wt‖p‖²`，再 clamp | `:277-280` |

进网络前再归一化：通道 1、2 = `disp × ratio / dmax`（ratio = stride_C3 / stride_L），其余 4 个本身已在 O(1)。

**门控只允许看到 #3–#6（`RELIABILITY_SIGNALS`），几何位移 #1–#2 永不进门的输入。**
否则门控能学成"位移大处关掉对齐"，与"证据可信度"语义相反，且与位移回归损失互相抵消。

## 2. 全局 14 维（= FiLM 的条件）

把条件图用 `area` 插值降回 5×5，再逐通道求统计量（`align_modulate.py`）：

```
z = [ mean(6), std(6) ]            # 12 维
    + mean(λ1 − λ2)                #  1 维：方向不对称（哪一侧更可信）
    + max(|dx|,|dy|)/dmax          #  1 维：位移峰值（错位有多严重）
```

## 3. 两条注入通道怎么作用到特征

* **几何（硬 warp，不再是"软混合"）**：`x1 = Samp(f1, d)`，`IR 逐位不动`。
  只做一次重采样 ⇒ 上报位移 `d` 就是实际执行的位移，位移损失监督的就是最终生效的几何。
* **① 融合级可靠性门控**（仅"该层真的 warp 了"的 RGB 支路）：
  `r = sigmoid(Conv3×3(4ch) → ReLU → Conv1×1(→1))`，`x1 ← r ⊙ FiLM(x1)`。
  语义 = "此处 RGB 证据有多可信"，即两个独立测量（RGB 证据 / IR 证据）之间的信任分配；
  它不改几何、不做两次采样的插值，因此没有运动模糊、没有边界半透明暗带，
  也没有旧版 `∂x/∂g ∝ |d|` 的零梯度区。bias 初始 4.0 → `r≈0.982`（起始≈完整使用 RGB 证据）。
* **② 全局 FiLM**（所有调制层、两条支路）：`(Δγ, β) = MLP(14→64→2C)`，
  `γ = 1+tanh(Δγ)`、`β = tanh(β)`，`x ← γ·x + β`。末层 `~N(0,1e-3)` → 起始 γ≈1、β≈0（恒等接入）。
  `ctm_use_film: False` ⇒ 不建 FiLM 参数、恒等返回（可单独关掉 FiLM 而保留门控）。

> 三个开关互不影响：`ctm_use_gate=False` ⇒ 不建门控参数、`r≡1`（纯硬 warp + FiLM）；
> `ctm_use_film=False` ⇒ 不建 FiLM、x 原样返回（门控 r 仍生效）；
> `ctm_mod_signals=[]` ⇒ 两者都不建（完全恒等）。

## 4. 流程图

![对齐信息获取与调制流程](align_modulation_flow.png)

可编辑版本：

```mermaid
flowchart TD
    A["C3 特征 f0/f1（ctm_proj，backbone detach）"] --> B["每轮 t=0..3：按 cum_k 取偏移窗 + resize + 旋转 PE"]
    B --> C["逐模态 q/k 投影（d_k=64，每区 64 query × 256 key）"]
    C --> D["双向注意力 a1=softmax(q_RGB·k_IR^T)，a2=softmax(q_IR·k_RGB^T)"]
    D --> E["几何读数 d1=a1·坐标，d2=a2·坐标；逐 query 位移 ½(d1−d2)"]
    E --> F["逐 query 可信度：sh1、sh2（锐度）与 inl（MAD 内点）→ wt、wb"]
    F --> G["4 个区域级标量：λ1=Σwb·sh1，λ2=Σwb·sh2，agree=Σwb·inl，λ=最小二乘投影"]
    E --> H["逐区残差 r_j（除以 λ 与 m）"]
    G --> H
    H --> I["跨区鲁棒共识 median/MAD/keep → r_t；out = cum_k + r_t"]
    I --> J["反馈：cum_k ← clamp(cum_k + round(r_t))"]
    J -->|t+1| B
    I --> K["取最后一轮 → align_info（全部 detach）"]
    K --> L["disp_regions / λ1 / λ2 / agree / λ"]
    L --> M["cond_maps：乘 ratio → 双线性上采样 ⇒ [B,6,S,S]"]
    L --> N["cond_vec：area→5×5 → mean/std + asym + peak ⇒ [B,14]"]
    M --> W["硬 warp：f1_a(i)=f1(i−flow)，IR 不动"]
    M --> O["可靠性门控 r=sigmoid(conv(λ1,λ2,agree,λ))（仅 warp 的 RGB 支路）"]
    W --> O
    O --> P["FiLM：γ=1+tanhΔγ，β=tanhβ；x=γ·(r⊙f1_a)+β（C3、C4 两支路，IR 的 r≡1）"]
    N --> P
    P --> Q["MSFI → FPN/PAN 融合（concat([f0, r⊙f1_a])）→ 解码器"]
```

## 5. 三个容易说错/写错的点

1. **C5 其实没被调制**：配置注释写「C3 + C4 + C5」，但 `ctm_mod_levels: [0, 1]` 只建了 C3、C4 两套调制器
   （`hybrid_encoder.py`）。要么改注释，要么把 2 加进去。
2. **归一化标度不完全一致**：`cond_maps` 先把位移乘 `ratio` 换成目标层的格，再除以 `dmax`
   （dmax 是 C3 的格）。因此 C4 上位移通道的幅度只有 C3 的一半，这是可以讨论的口径问题。
3. **梯度是单向的**：5 个条件量在 `_ctm_cond_region` 里全部 `detach`，
   检测损失只训练门控 / FiLM，不回传对齐模块；对齐模块只由 `loss_ctm_disp`（+ 逐区域项）训练。
   另外 IR 支路与 C4 都没有门控 —— IR 没被 warp，不存在"对齐后证据"；C4 不在 `ctm_align_levels` 里。

## 6. 为什么不再用「空间门控」混合 warp 前/后特征（方案 A 的由来）

旧写法 `x = (1−g)·f1 + g·Samp(f1,d)` 的两个操作数是**同一模态、同一张量**的两次采样，
不是两次独立观测，所以 `g` 在物理上不是"信任谁"，而是"执行百分之几的位移"：

* 小位移一阶展开：`x = f1 − g·(d·∇f1) + O(|d|²)` ⇒ 位移被悄悄缩放到 `g·d`，
  而 `loss_ctm_disp` 监督的是 `d` ⇒ **`g` 与 `d` 不可辨识**。`g→0` 时日志仍好看、特征却没对齐。
* 有限位移：`|H(ω)|² = 1 − 4g(1−g)sin²(ωd/2)` ⇒ 沿位移方向的**运动模糊**；
  `g=0.5`、`|d|=1` 格时 Nyquist 分量被完全抵消，最伤的正是小目标层 C3。
* 边界 `padding_mode='zeros'`：`Samp` 移出画面处为 0，混合后变成亮度 `1−g` 的**暗带**
  —— "无数据"不是凸组合的合法一方。
* `∂x/∂g = Samp(f1,d) − f1 ∝ |d|` ⇒ `d≈0` 的区域门控**零梯度**；且 `g` 能读到 `dx,dy`，
  可以学成"位移大处关掉对齐"，与置信门控的语义相反。

方案 A 把两件事拆开：**几何只做硬 warp（可辨识、可监督），门控只作用在特征幅值上
（在两个独立模态证据之间分配信任）**。这样 `r` 才有可陈述的物理意义，
也才经得起审稿人问"你到底在门控什么"。

## 7. 信号子集（消融开关）

`EfficientFusionEncoder.ctm_mod_signals` 可以只选 6 个量中的一部分送进门控 / FiLM：

* `None`（默认）= 全量 `dx, dy, lam1, lam2, agree, lam`；
* `[dx, dy]` = 只保留几何位移（此时门控无可靠性输入 ⇒ 自动不建，等效"无门控硬对齐"）；
* `[]` = 不送任何对齐信息（FiLM 恒等、无门控 ⇒ 纯硬 warp）。
* `ctm_use_gate: True/False` = 是否建融合级可靠性门控；`False` 时 `r≡1`，与方案 A 改造前逐位一致。
  该开关只在 region 模式、且该层真的被 warp 时生效；`True` 会新增参数量，必须从零训练。
* `ctm_use_film: True/False` = 是否建全局 FiLM（两条支路、所有调制层）；`False` 时特征原样返回。
  与 `ctm_use_gate` 正交：可以"只硬 warp"（两者都 False）、"warp+门控"、"warp+FiLM"。

通道顺序恒为 `(dx, dy, lam1, lam2, agree, lam)` 的子序列；FiLM 维度随子集变为
`2×通道数 + (lam1&lam2 ? 1 : 0) + (dx&dy ? 1 : 0)`。门控维度 = 子集 ∩ `(lam1, lam2, agree, lam)`，
因此**不是等参数量消融**；严格的信息消融需要保持 6 通道/14 维、把未选通道置零。
实验配置与口径见 `docs/align_signal_ablation.md`。
