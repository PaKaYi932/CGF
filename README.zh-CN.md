# CGF: Correspondence-Guided Cross-Modal Feature Enhancement and Compensation

**面向弱对齐可见光—红外目标检测的对应关系引导跨模态特征增强与补偿**

[English](README.md) | **简体中文**

本仓库是论文 *Correspondence-Guided Cross-Modal Feature Enhancement and Compensation for Weakly Aligned Visible–Infrared Object Detection* 的官方实现（基于 [RT-DETR](https://github.com/lyuwenyu/RT-DETR) 与 GM-DETR 融合编码器改造）。

核心思想：不再把两模态间的空间错位当作要"消除"的噪声，而是把它转成可用的先验——

- **LWCA（局部窗口交叉注意力）**：用窗口化替代全局密集交互，并以移位窗口得到的边界特征做**并联边缘补偿**；
- **PFE（预融合增强）**：用同位内容语义对特征做提纯式增强；
- **COC（内容偏移补偿）**：把错位区域的内容语义转成**偏移先验**，用于校准多尺度融合特征。

## 方法概览

![CGF framework](docs/images/framework.png)

*图 1：CGF 整体结构。蓝色框为局部窗口交叉注意力（LWCA），灰色框为边缘补偿支路，绿色框为预融合增强（PFE），黄色框为内容偏移补偿（COC）。*

## 可视化结果

**PFE / COC 的中间结果**：第 3、4 列分别是 PFE 对 RGB 与 IR 的残差增强，第 5 列是 COC 注入 FPN 的特征——弱对齐目标在最后一张图上呈现高激活。

![PFE/COC visualization](docs/images/vis_pfe_coc.jpg)

**FLIR-aligned 检测结果对比**（基线 vs. CGF）：

![FLIR detection comparison](docs/images/vis_flir.jpg)

**LLVIP 检测结果对比**（基线 vs. CGF）：

![LLVIP detection comparison](docs/images/vis_llvip.jpg)

**区域边长 s 的消融**（精度 / FLOPs / 延迟）：

![region size ablation](docs/images/fig_region_ablation.jpg)

---

## 代码地图：哪些是论文用到的

仓库里并非所有文件都在论文路径上：设计过程留下了若干备选对齐模块、历史配置与原型文件。
逐模块的状态见 **[docs/CODE_MAP.md](docs/CODE_MAP.md)**，共三档：

- **PAPER** —— 四个发布配置能触达；
- **OPTIONAL** —— 可配置（如 `ctm_type: cropalign|geomattn|shiftnet`、消融臂），但未用于论文数字；
- **LEGACY** —— 无引用，收在 `legacy/` 仅供参考。

配置文件第一行也标了同样信息（`# status: paper|ablation|historical`），源码里未被使用的类已就地注释。

## 目录结构

```
.
├── configs/
│   ├── dataset/          # 数据配置（FLIR-aligned / LLVIP，train1/train2 两套划分）
│   ├── gmdetr/           # 主训练配置 + ablation/ 消融配置
│   ├── rtdetr/           # 骨干/规模不同的训练配置
│   └── runtime.yml
├── src/                  # 模型、数据、优化器、求解器
├── tools/
│   ├── train.py          # 单模态入口（RT-DETR 原生）
│   ├── train_X.py        # 双模态（IR+RGB）入口——CGF 用这个
│   ├── test.py           # 单图推理与合成错位分析（--shift / --scan）
│   ├── export_onnx.py
│   ├── demo_pipeline.py
│   ├── train_dist.sh     # torchrun 多卡示例
│   └── analysis/
│       └── run_compare.py  # 两个权重的逐图对比、指标统计、对比图生成
├── docs/                 # 机制说明；docs/images/ 放插图，docs/annotations/ 放标注样例
├── env/                  # environment.yml / requirements*.txt
├── LICENSE               # Apache-2.0
└── README.md
```

## 环境

论文实验环境为 conda 虚拟环境 **`gmdetr`**，本仓库的两份依赖清单均由该环境直接导出：

| 组件 | 版本 |
|---|---|
| Python | 3.9.23 |
| PyTorch | 2.7.1+cu128 |
| torchvision | 0.22.1+cu128 |
| CUDA | 12.8（cuDNN 9.7.1） |
| GPU | NVIDIA GeForce RTX 5090 ×4 |

训练配置：FP32、同步 BN、EMA 衰减 0.9999、梯度裁剪 0.1、AdamW、120 epoch。

```bash
# 方案 A：conda（推荐，与论文环境一致）
conda env create -f env/environment.yml
conda activate gmdetr

# 方案 B：pip（同一环境的 pip freeze 快照）
pip install -r env/requirements.txt
```

> `env/environment.yml` 由 `conda env export --no-builds -n gmdetr` 导出；`env/requirements.txt` 为同一环境的 `pip freeze`。二者选其一即可。
> 版本号中的 `+cu128` 表示 CUDA 12.8 编译版，换到其他 GPU 架构时需替换为对应的 PyTorch 轮子。

## 数据准备

本仓库**不分发数据**，请按各数据集许可自行申请与下载。

### 1) FLIR-aligned

- 原始 FLIR ADAS 数据需向 FLIR 申请；**对齐版**由 AR-CNN 提供（Zhang et al., ICCV 2019）。
- 期望目录：

```
datasets/align_flir/
├── annotations/          # 训练/验证标注 json
├── images/data_rgb/      # 可见光
├── images/data_ir/       # 热红外
└── align_labels.json
```

### 2) LLVIP

- 公开数据集（Jia et al., ICCVW 2021），仅"行人"一类。
- 期望目录：`datasets/LLVIP/`，结构与上者一致。

数据路径在 `configs/dataset/*.yml` 的 `img_folder` / `ann_file` 中配置，改这里即可，**不要改代码**。

## 标注转换

数据加载器要求 **COCO 风格 JSON**，且 `category_id` 遵循 **MS-COCO 编号**、`file_name` 指向**热红外**图像。
这一约定与 GM-DETR 一致。

FLIR 随附的标注使用它自己的类别编号与裸文件名，因此需要做一次转换：

| 项目 | 转换前 | 转换后（加载器要求） |
|---|---|---|
| 类别 id | `0=car, 1=person, 2=bicycle` | `1=person, 2=bicycle, 3=car`（MS-COCO 编号） |
| `file_name` | `FLIR_00258.jpeg` | `data_ir/FLIR_00258.jpeg` |
| `image_id` | 字符串 `"FLIR_00258"` | 整数 |

三步各自的必要性：

1. **类别重编号**：开启 `remap_mscoco_category: True` 后，每个 `category_id` 都会在 **MS-COCO 80 类表**
   （`src/data/coco/coco_dataset.py` 中的 `mscoco_category2label`）中查表，映射为 `0..N-1` 的连续标签。
   表中不存在的 id（如 FLIR 的 `0`）会直接抛 `KeyError`，所以必须先改成 MS-COCO 编号。
2. **热红外优先命名**：加载器读取标注里的 `file_name` 后，通过字符串替换得到可见光图——
   `data_ir` → `data_rgb`（以及 `PreviewData` → `RGB`），见 `CocoXDetection._load_image_X`。
   因此**每个划分只需一份标注**即可同时覆盖两个模态。
3. **框格式**：标注为 COCO 的 `[x, y, w, h]`；加载时转成 `xyxy` 并裁剪到图像边界，
   `w<=0` 或 `h<=0` 的退化框与 `iscrowd=1` 的实例会被丢弃。

最小结构示例（完整文件见 [`docs/annotations/`](docs/annotations/)）：

```json
{
  "images": [{"file_name": "data_ir/FLIR_00258.jpeg", "height": 512.0, "width": 640.0, "id": 0}],
  "annotations": [{"area": 3657.0, "iscrowd": 0, "bbox": [365.0, 222.0, 69.0, 53.0],
                   "category_id": 3, "ignore": 0, "image_id": 0, "id": 1}],
  "categories": [{"supercategory": "none", "id": 1, "name": "person"},
                 {"supercategory": "none", "id": 2, "name": "bicycle"},
                 {"supercategory": "none", "id": 3, "name": "car"}]
}
```

- **FLIR-aligned**：3 类，使用 `train_converted.json` / `test_converted.json`；
- **LLVIP**：1 类（`person`=1），使用 `train_ir.json` / `val_ir.json`。

训练前建议先做一次体检：

```bash
python - <<'EOF'
import json
d = json.load(open('datasets/align_flir/annotations/train_converted.json'))
print(len(d['images']), 'images,', len(d['annotations']), 'boxes')
print([(c['id'], c['name']) for c in d['categories']])
EOF
```

## 快速开始

### 训练（4 卡示例）

> **入口说明**：本仓库的 RGB–IR 模型是双模态的，dataloader 返回 `(ir, rgb, targets)`，
> 因此必须用 **`tools/train_X.py`**（内部调用 `fitX()` / `valX()`）。`tools/train.py` 是 RT-DETR 的单模态入口，
> 遇到成对数据会直接报错。

```bash
# CGF（4 卡）
torchrun --nproc_per_node=4 tools/train_X.py \
    -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_8gpu.yml

# 可复现的基线：仅把 use_ctm 置为 false
torchrun --nproc_per_node=4 tools/train_X.py \
    -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_baseline.yml
```

双卡示例见 `tools/train_X_dist.sh`。常用参数：

| 参数 | 含义 |
|---|---|
| `-c, --config` | 配置文件 |
| `-r, --resume` | 断点续训 |
| `-t, --tuning` | 微调（加载权重但不恢复优化器状态） |
| `--test-only` | 只评测，不训练 |
| `--amp` | 混合精度 |

### 评测

```bash
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml \
    -r /path/to/cgf_flir.pth --test-only
```

### 单图推理 / 合成错位分析

```bash
python tools/test.py \
    -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train2.yml \
    -r /path/to/CGF.pth \
    --ir datasets/align_flir/images/data_ir/FLIR_02000.jpeg \
    --rgb datasets/align_flir/images/data_rgb/FLIR_02000.jpeg \
    --shift 4,0          # 人为施加 (dx,dy) 像素错位，观察响应
```

### 权重对比与可视化

```bash
python tools/analysis/run_compare.py --help
python tools/analysis/run_compare.py --limit 50 --out-dir /tmp/try   # 先小规模试跑
```

## 预训练权重

四个权重对应「数据集 × 模型」的四种组合，均为 6x 训练计划下选出的 best checkpoint：

| 模型 | 数据集 | Release 文件名 | 大小 | SHA256 |
|---|---|---|---|---|
| **CGF（ours）** | FLIR-aligned | `cgf_flir.pth` | 176.4 MB | `dff0b7251f90f3cc087be0f6159d50ccf30b9159c3cb34ee66df909b8d33c5a6` |
| Baseline（GM-DETR 复现） | FLIR-aligned | `baseline_flir.pth` | 172.4 MB | `38eda4ec4a50619de9f14e19d270312a011bff86e3f267ad554f4bb610ac8345` |
| **CGF（ours）** | LLVIP | `cgf_llvip.pth` | 176.4 MB | `218c8ecf50ed4ce3467444c086438e556cecad5aa23842676307c51e9b54ff32` |
| Baseline（GM-DETR 复现） | LLVIP | `baseline_llvip.pth` | 172.3 MB | `e5465895eeb563211a1eee07ea466eca4e47cd609a6704cb9e4e037a15d0e2b6` |

> **下载地址：** <https://github.com/PaKaYi932/CGF/releases/tag/v1.0>
>
> - **必下**：`cgf_flir.pth`、`cgf_llvip.pth` —— 主模型，用于复现表 IV / 表 V 的 CGF 行；
> - **可选**：`baseline_flir.pth`、`baseline_llvip.pth` —— 我们自行复现的 GM-DETR\* 基线，
>   便于对齐表中带 `*` 的行；只关心主结果时可不下载。
>
> 权重本体约 170 MB，**不进入 git 仓库**（避免仓库历史膨胀），只通过 Releases 分发。
> 下载后建议核对完整性：`sha256sum cgf_flir.pth`，结果应与上表一致。
>
> 部件消融（表 I / 表 II）的各分支权重未随仓库发布；如需复现，使用 `configs/gmdetr/ablation/`
> 下的配置与 `tools/ablate_*.sh` 训练即可（seed 已在配置中固定为 7）。

### 用权重复现结果

CGF 与基线共用同一套训练配方，唯一开关是 `EfficientFusionEncoder` 里的 `use_ctm`
（CGF 为 `True`，纯双分支基线为 `false`）。

```bash
# FLIR-aligned（表 IV）
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml \
    -r cgf_flir.pth --test-only
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_baseline.yml \
    -r baseline_flir.pth --test-only

# LLVIP（表 V）
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_llvip_train3.yml \
    -r cgf_llvip.pth --test-only
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_llvip_train3_baseline.yml \
    -r baseline_llvip.pth --test-only
```

四种「权重 × 配置」组合均已在仓库内实测：加载 `missing = 0 / unexpected = 0`，指标完全复现。

### 权重的精确训练配置

每个权重训练时实际使用的**合并配置**（含 seed、数据路径、优化器/EMA 等全部超参）已随仓库提供，可直接对照或复现：

| 权重 | 配置快照 |
|---|---|
| `cgf_flir.pth` | [`configs/used/flir_cgf.json`](configs/used/flir_cgf.json) |
| `baseline_flir.pth` | [`configs/used/flir_baseline.json`](configs/used/flir_baseline.json) |
| `cgf_llvip.pth` | [`configs/used/llvip_cgf.json`](configs/used/llvip_cgf.json) |
| `baseline_llvip.pth` | [`configs/used/llvip_baseline.json`](configs/used/llvip_baseline.json) |

其中 `config_path` 字段指出对应的 yaml 配置文件，`merged_cfg` 为合并了 include 之后的完整配置。

## 复现论文数字

| 数据集 | 配置 | mAP | mAP₅₀ | mAP₇₅ |
|---|---|---|---|---|
| FLIR-aligned | `configs/rtdetr/gmdetr_r50vd_6x_align_flir_X.yml` | 46.7 | 82.7 | 44.7 |
| LLVIP | `configs/dataset/llvip_X_ir_detection_*.yml` 配套配置 | 68.2 | 97.5 | 78.9 |

> 完整指标见论文表 IV / 表 V。权重与逐图结果见 Releases（TODO: 补链接）。

消融配置在 `configs/gmdetr/ablation/`，对应论文表 I（PFE / COC）与表 II（边缘补偿）。

## 引用

```bibtex
@article{cgf2026,
  title   = {Correspondence-Guided Cross-Modal Feature Enhancement and Compensation
             for Weakly Aligned Visible--Infrared Object Detection},
  author  = {TODO},
  journal = {TODO},
  year    = {2026}
}
```

## 许可与致谢

- 本仓库以 **Apache-2.0** 发布，见 [LICENSE](LICENSE)。
- 代码基于 [RT-DETR](https://github.com/lyuwenyu/RT-DETR)（Copyright (c) 2023 lyuwenyu）、
  [DETR](https://github.com/facebookresearch/detr)（Copyright (c) Facebook, Inc. and its affiliates）与 GM-DETR 的多光谱改造版，均为 Apache-2.0；**上游署名原样保留**，每个被我们修改的文件都标有 `# Modified for CGF (2026) -- see NOTICE.`，详见 [NOTICE](NOTICE)。
- 数据集版权归各数据集发布方所有：FLIR ADAS / FLIR-aligned（AR-CNN）、LLVIP。