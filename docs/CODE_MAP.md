# Code map — what the paper actually uses

This repository contains the CGF implementation plus a fair amount of material from the design
process. The table below says what is on the paper path, what is optional, and what is legacy.

Legend: **PAPER** = reached by the four released configs · **OPTIONAL** = configurable but not
used for the reported numbers · **LEGACY** = unused, kept for provenance only.

## 1. The four released configurations

| Config | Dataset | Model | Checkpoint |
|---|---|---|---|
| `configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_8gpu.yml` | FLIR-aligned | CGF | `cgf_flir.pth` |
| `configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_baseline.yml` | FLIR-aligned | baseline | `baseline_flir.pth` |
| `configs/gmdetr/gmdetr_r50vd_6x_llvip_train3_8gpu.yml` | LLVIP | CGF | `cgf_llvip.pth` |
| `configs/gmdetr/gmdetr_r50vd_6x_llvip_train3_baseline.yml` | LLVIP | baseline | `baseline_llvip.pth` |

CGF and baseline differ by a single switch: `use_ctm` in the `EfficientFusionEncoder` block.

Every YAML file in `configs/` starts with a `# status:` line — `paper` (12 files, including the
include chain), `ablation` (9 files) or `historical` (38 files).

## 2. Entry points

| Script | Role | Status |
|---|---|---|
| `tools/train_X.py` | train / evaluate the dual-modal model (`fitX` / `valX`) | **PAPER** |
| `tools/train.py` | single-image entry inherited from RT-DETR | OPTIONAL (fails on paired batches) |
| `tools/test.py` | single-pair inference + synthetic-shift diagnostics | **PAPER** |
| `tools/export_onnx.py` | ONNX export | OPTIONAL |
| `tools/analysis/run_compare.py` | per-image comparison of two checkpoints | OPTIONAL |

## 3. Modules on the paper path

| Module | What it does | Status |
|---|---|---|
| `src/zoo/rtdetr/hybrid_encoder.py` | RT-DETR encoder + `EfficientFusionEncoder` (alignment branch, FPN/PAN injection, `get_ctm_losses`) | **PAPER** |
| `src/zoo/ctm/ctm_aligner.py` | default aligner (`ctm_type` unset): iterative cross-modal offset estimation + warping | **PAPER** |
| `src/zoo/ctm/align_modulate.py` | how the alignment result enters the network: reliability gate + FiLM | **PAPER** |
| `src/zoo/ctm/modules.py` | building blocks shared by the aligners | **PAPER** |
| `src/solver/det_engine.py` | `train_one_epoch` / `evaluate` (single) and `train_one_epochX` / `evaluateX` (paired) | **PAPER** (`*X` paths) |
| `src/solver/det_solver.py` | `DetSolver.fit/val` (single) and `fitX/valX` (paired) | **PAPER** (`fitX/valX`) |
| `src/zoo/rtdetr/rtdetr.py` | `RTDETRX` model assembly | **PAPER** |
| `src/zoo/rtdetr/rtdetr_decoder.py` | transformer decoder | **PAPER** |
| `src/zoo/rtdetr/rtdetr_criterion.py`, `matcher.py` | set criterion and Hungarian matcher | **PAPER** |
| `src/zoo/rtdetr/rtdetr_postprocessor.py` | decoding to boxes | **PAPER** |
| `src/nn/backbone/presnet.py` | `PResNet` / `PResNetX` backbones | **PAPER** |
| `src/data/coco/coco_dataset.py` | `CocoXDetection` paired loader (IR path → RGB by substitution) | **PAPER** |
| `src/data/transforms.py` | transforms referenced by the configs | **PAPER** (a few entries OPTIONAL) |

## 4. Optional branches (configurable, not used for the reported numbers)

| Module / config | Selected by | Status |
|---|---|---|
| `src/zoo/ctm/ctm_crop_align.py` | `ctm_type: cropalign` | OPTIONAL |
| `src/zoo/ctm/ctm_geomattn.py` | `ctm_type: geomattn` | OPTIONAL |
| `src/zoo/ctm/ctm_shiftnet.py` | `ctm_type: shiftnet` | OPTIONAL |
| `configs/gmdetr/ablation/*.yml` (7) | — | ablation arms |
| `configs/gmdetr/*train1*`, `*train2*`, `*warp_*`, `*mask*`, `*nomask*`, `*smoke*`, `*4gpu*` (38) | — | historical experiments |

The four released runs set `ctm_rounds: 1`, `ctm_level: 0`, `ctm_synth_shift: False`,
`ctm_xfer_enhance: true`, and leave `ctm_type` unset.

## 5. Legacy (unused)

| File | Why |
|---|---|
| `legacy/ctm_qamnist.py`, `ctm_rl.py`, `ctm_sort.py`, `ff.py`, `lstm.py`, `lstm_qamnist.py`, `lstm_rl.py` | carried over from the CTM reference implementation (they import a `models.*` package that does not exist here) |
| `legacy/deform_align.py` | early prototype of the offset resampler, superseded by `ctm_aligner.py` |

Classes annotated in place as unused (no import, no code reference):

`MiniGridBackbone`, `ClassicControlBackbone`, `QAMNISTIndexEmbeddings`, `ThoughtSteps`
(all in `src/zoo/ctm/modules.py`), `IntermediateLayerGetter` (`src/nn/backbone/utils.py`),
`MResNet` (`src/nn/backbone/test_resnet.py`), and `PadToSize` (`src/data/transforms.py`, actually
OPTIONAL: used by some ablation configs).

## 6. Verified state

After the cleanup commit the repository was re-checked on the training machine:

- `python -m compileall src tools legacy` — clean
- `import src` / `YAMLConfig` — OK
- all four `checkpoint × config` pairs load with `missing = 0`, `unexpected = 0`
- FLIR evaluation still returns **46.7 / 82.7 / 44.7** (Tables IV)
