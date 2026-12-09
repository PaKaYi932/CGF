# flir_compare —— FLIR 测试集 Baseline / CGF 推理对比

用 `baseline.pth` + `baseline.json` 与 `CGF.pth` + `CGF.json` 在 FLIR 测试集上推理，
统计两个模型各自的出错样本，并画“GT / Baseline / CGF”三行对比图。

## 目录

```
flir_compare/
├── run_compare.py          # 全部功能：推理 → 指标 → 错样本统计 → 画图 → 报告
├── README.md
└── results/                # 运行时生成
    ├── preds_baseline.json     # 逐图预测（score>=0.05，可换阈值重算）
    ├── preds_cgf.json
    ├── per_image_compare.csv   # 1013 张图的逐图 TP/FP/FN + 两模型对比列
    ├── error_samples_baseline.csv
    ├── error_samples_cgf.csv
    ├── metrics.json            # 汇总指标（含阈值扫描）
    ├── summary.md              # 人看的报告（含图片链接）
    └── figures/
        ├── fig0_metrics.png
        ├── fig1_cgf_recovers_missed.png
        ├── fig2_cgf_new_misses.png
        ├── fig3_both_miss.png
        ├── fig4_cgf_higher_iou.png
        ├── fig5_biggest_difference_p1.png
        ├── fig5_biggest_difference_p2.png
        ├── fig5_biggest_difference_p3.png
        ├── fig6_object_iou_p1.png
        ├── fig6_object_iou_p2.png
        └── fig7_selected_ids.png
```

## 快速开始

```bash
conda activate gmdetr
cd /path/to/CGF                     # 仓库根目录

# 全流程（两张卡也行：先 CUDA_VISIBLE_DEVICES=0 跑 baseline，再 1 跑 CGF）
python tools/analysis/run_compare.py

# 先小规模试跑
python tools/analysis/run_compare.py --limit 50 --out-dir /tmp/flir_try

# 复用已有预测，只重算统计/画图（换阈值、换图的样本数都很快）
python tools/analysis/run_compare.py --skip-infer
python tools/analysis/run_compare.py --skip-infer --score-thr 0.3
python tools/analysis/run_compare.py --skip-infer --n-fig 4
python tools/analysis/run_compare.py --skip-infer --ids 9481,9542,8914,9106  # 指定 id 出图
```

### 换数据集 / 换权重：LLVIP 测试集

```bash
python tools/analysis/run_compare.py \
  --dataset-root datasets/LLVIP \
  --ann-file datasets/LLVIP/annotations/val_ir.json \
  --dataset-name LLVIP \
  --cfg-baseline LLVIP_Results/baseline/config_used.json \
  --ckpt-baseline LLVIP_Results/baseline/best.pth \
  --cfg-cgf LLVIP_Results/CGF/config_used.json \
  --ckpt-cgf LLVIP_Results/CGF/best.pth \
  --out-dir flir_compare/llvip_results \
  --n-obj 12 --n-obj-per-fig 3
```

`--cfg-*` / `--ckpt-*` 支持绝对路径；`--dataset-name` 只影响报告和图表里的名字。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--dataset-root` | `datasets/align_flir` | 图像根目录（`images/data_ir`、`images/data_rgb`） |
| `--dataset-name` | `FLIR` | 报告/图表里显示的数据集名 |
| `--cfg-baseline` / `--ckpt-baseline` | `baseline.json` / `baseline.pth` | 换数据集时覆盖 |
| `--cfg-cgf` / `--ckpt-cgf` | `CGF.json` / `CGF.pth` | 换数据集时覆盖 |
| `--ann-file` | `<root>/annotations/test_converted.json` | GT 标注 |
| `--out-dir` | `flir_compare/results` | 输出目录 |
| `--device` | `cuda:0` | 推理设备 |
| `--batch-size` | 8 | |
| `--score-thr` | 0.50 | 判定“检出”的置信度阈值（影响 TP/FP/FN 与选图） |
| `--iou-thr` | 0.50 | 匹配 IoU 阈值 |
| `--sweep` | `0.3,0.5,0.7` | 报告里额外做的阈值扫描 |
| `--models` | `baseline,cgf` | 只跑其中一个也行 |
| `--limit` | 0 | 只跑前 N 张（调试） |
| `--skip-infer` | 关 | 复用 `preds_*.json` |
| `--n-fig` | 3 | 每张对比图放几个样本 |

## 实现要点

**1. 模型怎么建**
两份 json 里的 `merged_cfg` 是训练时的完整配置快照（含 `EfficientFusionEncoder`
的全部 ctm 参数），直接 `merge_config()` 后 `create()`，**不用仓库里当前的 yml**
——当前 yml 的 `use_ctm` / `ctm_xfer_enhance` / `ctm_partition2` 等已经和这两个
checkpoint 不一致了。加载权重时取 `ckpt['ema']['module']`（官方 `--test-only` 也走 EMA）。

**2. 预处理（容易踩的坑）**
官方 val 变换是 `Resize([640,640]) → ToImageTensor → ConvertDtype`。
本仓库用的 torchvision 新版里 `ToImage` 把 uint8 转成 float 但 **不除以 255**，
`ConvertDtype` 也是 `scale=False`。所以喂给模型的是 **0~255 的 float32**，
不是 0~1。按 0~1 送进去会得到“全是 0.02 分”的垃圾输出。

**3. 输入顺序**
数据集返回 `(img0=IR, img1=RGB)`，模型 `forward(x=IR, x1=RGB)`；
本脚本与 `det_engine.evaluateX()` 完全一致。

**4. 匹配规则**
score>=thr 的框按分数从高到低，和**同类、未匹配**的 GT 做贪心匹配，
IoU>=0.5 记 TP，否则记 FP；没被匹配的 GT 记 FN。
与 pycocotools 的匹配逻辑一致（测试集 `iscrowd` 全为 0，不涉及 crowd 忽略）。

**5. 出错样本**
- 一张图只要有 1 个 FP 或 1 个 FN → “出错图片”；
- 分别再统计“漏检图片（FN>0）”“误检图片（FP>0）”“无错图片”；
- `per_image_compare.csv` 给出 1013 张图逐图的 TP/FP/FN 与两模型对比列。

**6. 选图规则**
- `fig1`：Baseline 漏检、CGF 找回来（按“少漏几个”排序，优先目标少、画面干净）；
- `fig2`：CGF 反而漏检更多（失败案例）；
- `fig3`：两个模型都漏检（难样本）；
- `fig4`：**同一批 GT 上 CGF 的 IoU 更大**（定位更准）。只在“两个模型都匹配上的
  共同 GT”上比较平均 IoU，按提升幅度排序，每张图至少 2 个共同目标；
  这张图的 TP 框上直接标注了该框与 GT 的 IoU；
- `fig5`：**两个模型差异最大**的样本。逐图统计“判定不一致的 GT 数”
  （某目标一个模型检到、另一个没检到）+ 0.25×“FP 数量差”，
  两个方向交替取；默认共 12 个、每张图 4 个，分页输出
  `fig5_biggest_difference_p1~p3.png`（`--n-diff` 控制总数、
  `--n-diff-per-fig` 控制每张图几个），并尽量避开 fig1~fig4 已用过的图片；
- `fig6`：**单个目标 IoU 差距最大**的样本。只看两模型都匹配上的同一个 GT，
  比较 IoU 差 |IoU_CGF − IoU_Baseline|；每张图只取差距最大的那个目标，
  默认 6 个目标、每张图 3 个（`--n-obj` / `--n-obj-per-fig`）。
  每张图 zoom 到该目标附近，GT 绿、Baseline 蓝、CGF 红，框上标 IoU；
  `--obj-dir better` 只看 CGF 更高的、`worse` 只看 Baseline 更高的；
- `fig7`：**手动指定图片 id**。`--ids 9481,9542,8914,9106` 会按给定顺序把这几张图
  排进同一张图（`fig7_selected_ids.png`）；前 3 行同 fig1~fig3，
  GT 行用**洋红粗框**圈出被放大的目标，
  **第 4 行 Zoom** 把它放大，GT 绿、Baseline 蓝、CGF 红，
  框上标各自 IoU，左下角标 ΔIoU；
- 前三张图的样本互不重复，`--n-fig` 可改每张图的样本数。

**7. 图例**
每个样本 3 行 × 2 列：
第 1 行 RGB / IR 的 GT（绿框；橙虚线 = 两模型漏检的 GT），
第 2 行 Baseline、第 3 行 CGF（蓝框 = TP，红虚线 = FP）。

**8. 标题样式（`--title-style`）**
默认 `minimal`：去掉总标题、样本编号/文件名、面板上重复的 `Baseline (RGB)` 之类标题；
只在左侧保留一次行名（GT / Baseline / CGF）、顶部保留列名（RGB / IR），
计数 `TP | FP | FN` 只在 RGB 侧出现一份（`fig4` 另加 `mIoU`），图更干净、适合直接进论文。

想回到带大标题和样本编号的版本：

```bash
python tools/analysis/run_compare.py --skip-infer --title-style full
```

## 结果核对（与作者训练日志对比）

| 模型 | 本脚本 AP / AP50 | 训练日志里的 best |
|---|---|---|
| Baseline | 0.4538 / 0.8083 | 0.4543 / 0.8088（`baseline.log` epoch 101） |
| CGF | 0.4664 / 0.8264 | 0.4668 / 0.8267（`CGF.txt` 末段） |

差 0.0005 属于 pycocotools 评估参数（maxDets 等）的细微差别，管线本身是对的。

定位质量（score>=0.5 的 TP 框）：平均 IoU Baseline **0.7998** / CGF **0.8020**；
在两模型都检出的同一批 GT 上，CGF 的 IoU 更高 575 张、更低 438 张、持平 0 张，
平均 +0.0031（提升集中在少数样本，`fig4` 取的就是提升最大的那几张）。

两模型差异：有差异的图 **758** 张（目标被一方检到、另一方漏掉，或 FP 数不同），
平均每张 **0.6** 个 GT 判定不一致、最多 **5** 个；
其中 CGF 检到更多目标的图 162 张、Baseline 更多的 144 张。

单目标定位：两模型都匹配上的 GT 共 **7379** 个，CGF 的 IoU 更高 **3893** 个、
Baseline 更高 **3486** 个；平均 |ΔIoU| **0.031**，最大 **0.435**。