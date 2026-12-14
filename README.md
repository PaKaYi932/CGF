# CGF: Correspondence-Guided Cross-Modal Feature Enhancement and Compensation

**for Weakly Aligned Visible–Infrared Object Detection**

English | [简体中文](README.zh-CN.md)

---

Official implementation of *Correspondence-Guided Cross-Modal Feature Enhancement and Compensation
for Weakly Aligned Visible–Infrared Object Detection*.

Built on top of [RT-DETR](https://github.com/lyuwenyu/RT-DETR) with the fusion encoder of GM-DETR.

**Core idea.** Instead of trying to *eliminate* the spatial misalignment between the visible and
thermal views, we turn it into a usable prior:

- **LWCA (Local Window Cross-Attention)** — windowed cross-modal interaction replaces dense global
  attention; a parallel **edge-compensation** branch, obtained by shifting the tiling by half a
  window, restores the cross-window context that hard partitioning destroys.
- **PFE (Pre-Fusion Enhancement)** — same-position semantics are used to *purify and strengthen*
  the original features before fusion.
- **COC (Content Offset Compensation)** — the content of the misaligned regions is converted into an
  explicit **offset prior** that calibrates the multi-scale features, rather than being amplified as
  if it were a valid correspondence.

## Method Overview

![CGF framework](docs/images/framework.png)

*Fig. 1: Overall architecture of CGF. Blue: Local Window Cross-Attention (LWCA); grey: edge-compensation
branch; green: Pre-Fusion Enhancement (PFE); yellow: Content Offset Compensation (COC).*

## Qualitative Results

**Intermediate results of PFE / COC.** Columns 3 and 4 show the residual enhancement produced by PFE
for RGB and IR respectively; column 5 visualizes the features that COC injects into the FPN. Weakly
aligned targets are strongly activated in the last column.

![PFE/COC visualization](docs/images/vis_pfe_coc.jpg)

**Detection results on FLIR-aligned** (baseline vs. CGF):

![FLIR detection comparison](docs/images/vis_flir.jpg)

**Detection results on LLVIP** (baseline vs. CGF):

![LLVIP detection comparison](docs/images/vis_llvip.jpg)

**Ablation on the region size `s`** (accuracy / FLOPs / latency):

![region size ablation](docs/images/fig_region_ablation.jpg)

---

## Code Map / What Is Used

Not every file here is on the paper path: the design process left behind several alternative
aligners, historical configs and prototype files. See **[docs/CODE_MAP.md](docs/CODE_MAP.md)** for
a module-by-module table with three statuses:

- **PAPER** — reached by the four released configs;
- **OPTIONAL** — configurable (e.g. `ctm_type: cropalign|geomattn|shiftnet`, ablation arms), not used
  for the reported numbers;
- **LEGACY** — unused, kept under `legacy/` for provenance.

Config files carry the same information in their first line (`# status: paper|ablation|historical`),
and unused classes in the source are annotated in place.

## Repository Layout

```
.
├── configs/
│   ├── dataset/          # data configs (FLIR-aligned / LLVIP, two training splits)
│   ├── gmdetr/           # main training configs + ablation/ sub-folder
│   ├── rtdetr/           # configs for different backbones / scales
│   ├── used/             # exact merged configs of the released checkpoints
│   └── runtime.yml
├── src/                  # models, data, optimizer, solver
├── tools/
│   ├── train.py          # single-modal entry (inherited from RT-DETR)
│   ├── train_X.py        # dual-modal (IR+RGB) entry — use this for CGF
│   ├── test.py           # single-image inference + synthetic-shift probe
│   ├── export_onnx.py
│   ├── demo_pipeline.py
│   ├── train_dist.sh     # multi-GPU example (torchrun)
│   └── analysis/
│       └── run_compare.py  # per-image comparison of two checkpoints, metrics, figures
├── docs/                 # design notes; docs/images/ figures, docs/annotations/ example JSONs
├── env/                  # environment.yml and requirements.txt
├── LICENSE               # Apache-2.0
└── README.md
```

## Environment

The paper's experiments were run in a conda environment named **`gmdetr`**; both dependency files are
exported from that exact environment.

| Component | Version |
|---|---|
| Python | 3.9.23 |
| PyTorch | 2.7.1+cu128 |
| torchvision | 0.22.1+cu128 |
| CUDA | 12.8 (cuDNN 9.7.1) |
| GPU | NVIDIA GeForce RTX 5090 ×4 |

Training setup: FP32, synchronized BN, EMA decay 0.9999, gradient clipping at 0.1, AdamW, 120 epochs.

```bash
# Option A: conda (recommended, matches the paper)
conda env create -f env/environment.yml
conda activate gmdetr

# Option B: pip (pip freeze of the same environment)
pip install -r env/requirements.txt
```

> `env/environment.yml` is produced by `conda env export --no-builds -n gmdetr`;
> `env/requirements.txt` is a `pip freeze` of the same environment. Use either one.
> The `+cu128` suffix means the CUDA 12.8 build; swap in the matching PyTorch wheels for other GPUs.

## Data Preparation

**No data is redistributed here.** Please obtain each dataset under its own licence.

### 1) FLIR-aligned

- The raw FLIR ADAS data must be requested from FLIR. The *aligned* version is released by AR-CNN
  (Zhang et al., ICCV 2019).
- Expected layout:

```
datasets/align_flir/
├── annotations/          # train / val annotation json
├── images/data_rgb/      # visible
├── images/data_ir/       # thermal
└── align_labels.json
```

### 2) LLVIP

- Public dataset (Jia et al., ICCVW 2021), single "person" category.
- Expected layout: `datasets/LLVIP/`, same structure as above.

The paths live in `img_folder` / `ann_file` of `configs/dataset/*.yml` — edit the config, not the code.

## Annotation Conversion

The loader expects **COCO-style JSON** whose category ids follow the **MS-COCO numbering** and whose
`file_name` points to the **thermal** image. This follows the same convention as GM-DETR.

The conversion matters because the annotation files shipped with FLIR use their own category ids and
bare file names:

| Item | Raw annotation | Converted (what the loader expects) |
|---|---|---|
| category ids | `0=car, 1=person, 2=bicycle` | `1=person, 2=bicycle, 3=car` (MS-COCO ids) |
| `file_name` | `FLIR_00258.jpeg` | `data_ir/FLIR_00258.jpeg` |
| `image_id` | string `"FLIR_00258"` | integer |

Why each step is required:

1. **Category renumbering.** With `remap_mscoco_category: True`, every `category_id` is looked up in the
   **MS-COCO 80-class table** (`mscoco_category2label` in `src/data/coco/coco_dataset.py`) and mapped to
   a contiguous label `0..N-1`. An id outside that table (such as FLIR's `0`) raises a `KeyError`, so the
   ids must be renumbered to their MS-COCO equivalents.
2. **Thermal-first file naming.** The dataloader reads `file_name` from the annotation, then derives the
   visible image by string substitution: `data_ir` → `data_rgb` (and `PreviewData` → `RGB`) —
   see `CocoXDetection._load_image_X`. One annotation file per split therefore covers both modalities.
3. **Box format.** Boxes are COCO `[x, y, w, h]`; inside the loader they become `xyxy`, are clipped to
   the image, and degenerate boxes (`w<=0` or `h<=0`) as well as `iscrowd=1` instances are dropped.

Minimal schema (complete files under [`docs/annotations/`](docs/annotations/)):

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

- **FLIR-aligned**: 3 classes, use `train_converted.json` / `test_converted.json`.
- **LLVIP**: 1 class (`person` = 1), use `train_ir.json` / `val_ir.json`.

Sanity check before training:

```bash
python - <<'EOF'
import json
d = json.load(open('datasets/align_flir/annotations/train_converted.json'))
print(len(d['images']), 'images,', len(d['annotations']), 'boxes')
print([(c['id'], c['name']) for c in d['categories']])
EOF
```

## Quick Start

### Training (4 GPUs)

> **Entry point.** The RGB–IR models here are dual-modal: the dataloader yields
> `(ir, rgb, targets)`, so use **`tools/train_X.py`** (which calls `fitX()` / `valX()`).
> `tools/train.py` is the single-modal path inherited from RT-DETR and will fail on paired batches.

```bash
# CGF (4 GPUs)
torchrun --nproc_per_node=4 tools/train_X.py \
    -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_8gpu.yml

# reproducible baseline: identical except `use_ctm: false`
torchrun --nproc_per_node=4 tools/train_X.py \
    -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_baseline.yml
```

A 2-GPU example is provided in `tools/train_X_dist.sh`. Common arguments:

| Flag | Meaning |
|---|---|
| `-c, --config` | config file |
| `-r, --resume` | resume from a checkpoint |
| `-t, --tuning` | fine-tune (loads weights, does not restore optimizer state) |
| `--test-only` | evaluation only |
| `--amp` | mixed precision |

### Evaluation

```bash
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml \
    -r /path/to/cgf_flir.pth --test-only
```

### Single-image inference / synthetic misalignment

```bash
python tools/test.py \
    -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train2.yml \
    -r /path/to/cgf_flir.pth \
    --ir datasets/align_flir/images/data_ir/FLIR_02000.jpeg \
    --rgb datasets/align_flir/images/data_rgb/FLIR_02000.jpeg \
    --shift 4,0          # inject a (dx, dy) pixel misalignment and inspect the response
```

### Comparing two checkpoints

```bash
python tools/analysis/run_compare.py --help
python tools/analysis/run_compare.py --limit 50 --out-dir /tmp/try   # small-scale trial run
```

## Pretrained Checkpoints

The four checkpoints cover the cartesian product of {dataset} × {model}, all being the best
checkpoint of the 6x training schedule:

| Model | Dataset | Release file | Size | SHA256 |
|---|---|---|---|---|
| **CGF (ours)** | FLIR-aligned | `cgf_flir.pth` | 176.4 MB | `dff0b7251f90f3cc087be0f6159d50ccf30b9159c3cb34ee66df909b8d33c5a6` |
| Baseline (GM-DETR, reproduced) | FLIR-aligned | `baseline_flir.pth` | 172.4 MB | `38eda4ec4a50619de9f14e19d270312a011bff86e3f267ad554f4bb610ac8345` |
| **CGF (ours)** | LLVIP | `cgf_llvip.pth` | 176.4 MB | `218c8ecf50ed4ce3467444c086438e556cecad5aa23842676307c51e9b54ff32` |
| Baseline (GM-DETR, reproduced) | LLVIP | `baseline_llvip.pth` | 172.4 MB | `e5465895eeb563211a1eee07ea466eca4e47cd609a6704cb9e4e037a15d0e2b6` |

> **Download:** <https://github.com/PaKaYi932/CGF/releases/tag/v1.0>
>
> - **Required:** `cgf_flir.pth`, `cgf_llvip.pth` — the main models, reproducing the CGF rows of
>   Tables IV and V.
> - **Optional:** `baseline_flir.pth`, `baseline_llvip.pth` — our own reproduction of the GM-DETR\*
>   baseline, useful for matching the rows marked with `*`; skip them if you only need the main results.
>
> The weights are ~170 MB each and are **not** committed to git (to keep the history small); they are
> distributed through Releases only. After downloading, verify integrity:
> `sha256sum cgf_flir.pth` — it should match the table above.
>
> Weights for the component ablations (Tables I and II) are not released. To reproduce them, train with
> the configs under `configs/gmdetr/ablation/` and the launchers `tools/ablate_*.sh` (the seed is
> fixed to 7 in the configs).

### Reproducing the reported numbers

CGF and the baseline share the same recipe; the only switch is `use_ctm` inside
`EfficientFusionEncoder` (`True` for CGF, `false` for the pure two-branch baseline).

```bash
# FLIR-aligned (Table IV)
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3.yml \
    -r cgf_flir.pth --test-only
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_baseline.yml \
    -r baseline_flir.pth --test-only

# LLVIP (Table V)
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_llvip_train3.yml \
    -r cgf_llvip.pth --test-only
python tools/train_X.py -c configs/gmdetr/gmdetr_r50vd_6x_llvip_train3_baseline.yml \
    -r baseline_llvip.pth --test-only
```

All four combinations were verified in this repository: the checkpoints load with
`missing = 0 / unexpected = 0`, and the numbers above are reproduced exactly.

### Exact configurations of the released weights

The merged configuration actually used to train each checkpoint (seed, data paths, optimizer and EMA
settings, and all other hyper-parameters) is shipped with the repository:

| Checkpoint | Config snapshot |
|---|---|
| `cgf_flir.pth` | [`configs/used/flir_cgf.json`](configs/used/flir_cgf.json) |
| `baseline_flir.pth` | [`configs/used/flir_baseline.json`](configs/used/flir_baseline.json) |
| `cgf_llvip.pth` | [`configs/used/llvip_cgf.json`](configs/used/llvip_cgf.json) |
| `baseline_llvip.pth` | [`configs/used/llvip_baseline.json`](configs/used/llvip_baseline.json) |

The `config_path` field points to the corresponding yaml file, and `merged_cfg` is the fully merged
configuration after resolving all includes.

## Results

| Dataset | Config | mAP | mAP₅₀ | mAP₇₅ |
|---|---|---|---|---|
| FLIR-aligned | `configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_8gpu.yml` | 46.7 | 82.7 | 44.7 |
| LLVIP | `configs/gmdetr/gmdetr_r50vd_6x_llvip_train3_8gpu.yml` | 68.2 | 97.5 | 78.9 |

> Full per-column comparisons are given in Tables IV and V of the paper.

## Citation

```bibtex
@article{cgf2026,
  title   = {Correspondence-Guided Cross-Modal Feature Enhancement and Compensation
             for Weakly Aligned Visible--Infrared Object Detection},
  author  = {TODO},
  journal = {TODO},
  year    = {2026}
}
```

## Licence and Acknowledgements

- Released under the **Apache-2.0** licence; see [LICENSE](LICENSE).
- The code is derived from [RT-DETR](https://github.com/lyuwenyu/RT-DETR) (Copyright (c) 2023 lyuwenyu),
  [DETR](https://github.com/facebookresearch/detr) (Copyright (c) Facebook, Inc. and its affiliates) and the
  GM-DETR multispectral port, all under Apache-2.0. Upstream attributions are retained verbatim; every file
  we modified carries `# Modified for CGF (2026) -- see NOTICE.`; see [NOTICE](NOTICE) for details.
- The datasets remain under the licences of their respective publishers: FLIR ADAS / FLIR-aligned
  (AR-CNN) and LLVIP.