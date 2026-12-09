# 对齐信号消融（`ctm_mod_signals`，单目录覆盖流程）

> 代码：`src/zoo/ctm/align_modulate.py`、`src/zoo/rtdetr/hybrid_encoder.py`
> 配置：直接改 `configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml`
> 输出：`output/gmdetr_r50vd_6x_align_flir_X_train3`（原地覆盖，不新建目录）

## 1. 消融的是什么

`CrossModalCropAlign` 每个区域产出 6 个对齐量，`AlignModulateNet` 把它们送进
**空间门控**（仅 C3-RGB）和 **全局 FiLM**（C3/C4 两条支路）：

| 名称 | 含义 | 类型 |
|---|---|---|
| `dx`, `dy` | 该区域 x/y 总位移（格） | 几何 |
| `lam1`, `lam2` | RGB→IR / IR→RGB 双向注意力锐度（方向置信） | 质量 |
| `agree` | 内点一致度 `Σ wb·inl` | 质量 |
| `lam` | 几何读数收缩系数，越大越可信 | 质量 |

`ctm_mod_signals` 只改变“哪些量进入网络”，不改对齐模块、warp、骨干、数据和训练配方。
通道顺序恒为 `(dx, dy, lam1, lam2, agree, lam)` 的子序列，同名量在不同组里位置一致。
FiLM 维度随子集变为：

```
vec = [mean, std] × 选中通道
      + (lam1 - lam2 的均值，仅当 lam1、lam2 都在)
      + (max(|dx|,|dy|) 的峰值，仅当 dx、dy 都在)
```

| 组 | `ctm_mod_signals` | 条件通道 | FiLM 维度 | 门控输入 |
|---|---|---|---|---|
| full | `[dx, dy, lam1, lam2, agree, lam]` | 6 | 14 | 6 |
| dxdy | `[dx, dy]` | 2 | 5 | 2 |
| none | `[]` | 0 | —（FiLM 恒等） | 无（硬 warp） |

`none` 组仍保留几何 warp（`ctm_align_warp_rgb: True`），只去掉“学习到的对齐状态调制”；
若要“完全不对齐”，应另设 `ctm_align_before_fuse: False`，那是另一条基线，不属于本消融。

## 2. 配置在哪

`train3.yml` 的 `EfficientFusionEncoder` 段里只有这一行需要改：

```yaml
  ctm_mod_signals: [dx, dy]   # 示例：只保留几何位移
```

三组依次改成：

```yaml
  ctm_mod_signals: [dx, dy]                          # dxdy
  ctm_mod_signals: [dx, dy, lam1, lam2, agree, lam]  # full
  ctm_mod_signals: []                                # none
```

其余配置（72 轮、seed=7、前 15 轮只观测、`ctm_align_mode=region`、
`ctm_align_warp_rgb=True`、`ctm_mod_levels=[0,1]`）全部不动，保证只差信号子集。

### 空间门控开关（`ctm_use_gate`）

`train3.yml` 的 `EfficientFusionEncoder` 段新增：

```yaml
  ctm_use_gate: True
```

* `True`（默认）：C3-RGB 使用学习到的 soft gate
  `g = sigmoid(Conv3x3(cond_maps))`，`g` 初始 ≈ 0.982；门控参数 897 个。
* `False`：不建门控参数，C3-RGB 直接使用硬对齐特征 `x_aligned`；FiLM 仍然生效。
  这不是“不对齐”——完全不对齐应设 `ctm_align_warp_rgb: False` 或
  `ctm_align_before_fuse: False`。
* 仅在 `ctm_align_mode: region` 下生效；只影响 C3-RGB，IR 和 C4 本来就没有门控，只做 FiLM。
* `False` 会改变参数量/初始化 RNG，**必须从零训练**，不能 `-r` 续训 `True` 的 checkpoint。
* 用途：`True vs False` 是“学习门控 vs 硬 warp”的独立对照，和 `ctm_mod_signals`
  的信号子集消融正交；不要把它混进信号逐级阶梯。

## 3. 怎么跑（覆盖同一目录）

```bash
conda activate gmdetr
cd /home/pakay/projects/GM-DETR_torch

# 第 1 组：dxdy（以 train3.yml 当前值为准）
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml

# 跑完后先汇总一次（把 dxdy 的数字记下来）
python tools/ab_signal_report.py

# 第 2 组：把 train3.yml 改成 full，重跑（覆盖同一 output_dir）
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml
python tools/ab_signal_report.py

# 第 3 组：把 train3.yml 改成 []，重跑
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml
python tools/ab_signal_report.py
```

每组约 17h（72 轮，单卡 4060 Ti）。三组顺序跑约 51h，但**任何时刻只占一份 checkpoint 的空间**。

`log.txt` 会**追加**：epoch 回退视为新 run，每行带 `meta_ctm_mod_signals`，
所以三组跑完后 `ab_signal_report.py` 能自动把三个 run 分开列出来，不依赖旧配置。

## 4. 覆盖目录的注意事项

* **只保留最新一组的权重**：`checkpoint*.pth`、`eval/latest.pth` 会被新 run 逐个覆盖。
  如果后面还要单独评估某一组的权重，跑完该组时先把 `checkpoint00XX.pth` 复制走。
* **中断会留下旧文件**：新 run 若在 epoch 30 中断，`checkpoint0031..0071.pth` 还是上一组的；
  重跑前建议清掉旧 checkpoint，避免误加载：

  ```bash
  rm -f output/gmdetr_r50vd_6x_align_flir_X_train3/checkpoint*.pth \
        output/gmdetr_r50vd_6x_align_flir_X_train3/eval/*.pth
  ```

* `config_used.json` 只保留**最后一次**运行的配置；历史组的信号子集以 `log.txt` 每行的
  `meta_ctm_mod_signals` 为准。
* 三组都必须从零训练，不能 `-r` 续训另一组：FiLM 首层/门控首层输入维度不同，
  形状不匹配的层会被跳过并随机初始化，结果不可比。

## 5. 怎么读结果

```bash
python tools/ab_signal_report.py          # 只列带信号标记的 run（新 run）
python tools/ab_signal_report.py --all    # 连旧 run 一起列
python tools/ab_signal_report.py --csv output/ab_signal.csv
```

脚本在每个 run 内取 `test_coco_eval_bbox[0]` 最大的 epoch，输出：

```
| run | signals / gate | epochs | best ep | mAP | mAP50 | mAP75 | ΔmAP vs runXX | last mAP |
```

**报 best epoch，不报最后一轮。** 本仓库实测：同一 run 内 last 比 best 低约 0.7 mAP；
同配方 run 间散布约 0.7 mAP（`ab_map_result_0930.txt`）。因此：

* 单 seed 下 `|ΔmAP| < 0.007` 不能下结论；
* 论文口径建议每组 2~3 个 seed，报均值±标准差；
* 换 seed 时也要改 `output_dir` 或先把当前目录改名，否则会覆盖；
* 汇总表的 `gate` 列会区分同一信号子集下的门控开关（`gate` / `no-gate`）。
* 先看 `dxdy vs none`（几何信息是否有效），再看 `full vs dxdy`（质量/方向置信是否额外有效）。

## 6. 预期结论模板

| 对比 | 如果 | 说明 |
|---|---|---|
| dxdy > none | 显著 | 几何对齐信息本身有效 |
| full > dxdy | 显著 | λ1/λ2/agree/λ 的质量信息在几何之外还有增益 |
| full ≈ dxdy | 在噪声内 | 质量信号冗余，dxdy 已足够（可作为精简模型的依据） |

> 注意（重要）：`ctm_mod_signals` 同时改变“送什么信息”和“条件网络的容量”，三组并不等参数量：
>
> | 组 | 门控输入 | FiLM 输入 | 每层参数量 |
> |---|---|---|---|
> | full | 6 通道 | 14 维 | 2897 |
> | dxdy | 2 通道 | 5 维 | 1745 |
> | none | 无门控 | 无 FiLM | 0 |
>
> 所以 `full vs dxdy` 不是严格的“只去掉 4 个信号”的等信息消融，`dxdy vs none` 也混入了容量差异。
> 若审稿要求等信息对照，需要保持 6 通道/14 维结构，把未选通道置零或打乱（当前未实现，
> 可加 `ctm_mod_zero` / `ctm_mod_shuffle` 开关）；当前结果应表述为“更小的条件网络是否够用”，
> 而不是“该信号本身是否有效”。
