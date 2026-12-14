#!/usr/bin/env bash
# =============================================================================
#  COC 区域划分消融：只关掉第二套（半区偏移）划分，看边缘补偿还需不需要它
#
#  对照关系：
#    p2=ON （默认，现有结果）  -> output/ablation_region_px/rp128        （已跑完）
#    p2=OFF（本脚本新跑）      -> output/ablation_coc_partition/coc_p1_rp128
#
#  约束：
#    · 不修改任何现有代码与配置；只新建一个派生 YAML + 一个新 output 目录
#    · 不触碰已有权重（best.pth 一律不覆盖、不删除）
#    · region_px 固定 128、seed=7、120 轮，与对照臂完全一致，唯一变量是 ctm_partition2
#
#  用法：
#    ./tools/ablate_coc_partition.sh                 # 8 卡正式训练
#    ./tools/ablate_coc_partition.sh --dry-run       # 只生成配置 + 校验 + 数参数
#    ./tools/ablate_coc_partition.sh --measure-only  # 再额外测 FLOPs / 延迟
#    ./tools/ablate_coc_partition.sh --epochs 2      # 冒烟（结果不作数）
#    ./tools/ablate_coc_partition.sh --report-only   # 只出对照表
#    GPU_IDS=0,1,2,3 ./tools/ablate_coc_partition.sh # 4 卡
#    ./tools/ablate_coc_partition.sh --force         # 已有 best.pth 也重跑
#
#  产物：
#    configs/gmdetr/ablation/coc_p1_rp128.yml
#    output/ablation_coc_partition/coc_p1_rp128/{best.pth,log.txt,config_used.json}
#    output/ablation_coc_partition/compare.csv
# =============================================================================
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

BASE_CFG="configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_8gpu.yml"
GEN_CFG="configs/gmdetr/ablation/coc_p1_rp128.yml"
OUT_DIR="output/ablation_coc_partition/coc_p1_rp128"
OUT_ROOT="output/ablation_coc_partition"
REF_DIR="output/ablation_region_px/rp128"     # p2=ON 的对照臂（前一轮已跑完）
LOG_DIR="logs/ablation_coc_partition"
REGION_PX=128

GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
ENV_BIN="${ENV_BIN:-$HOME/.conda/envs/gmdetr/bin}"
MASTER_PORT="${MASTER_PORT:-29600}"

DRY_RUN=0
MEASURE_ONLY=0
REPORT_ONLY=0
FORCE=0
EPOCHS=""

while [ $# -gt 0 ]; do
  case "$1" in
    --epochs)       EPOCHS="${2:?}"; shift 2 ;;
    --gpus)         GPU_IDS="${2:?}"; shift 2 ;;
    --port)         MASTER_PORT="${2:?}"; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    --measure-only) MEASURE_ONLY=1; DRY_RUN=1; shift ;;
    --report-only)  REPORT_ONLY=1; shift ;;
    --force)        FORCE=1; shift ;;
    -h|--help)      sed -n '3,30p' "$0"; exit 0 ;;
    *) echo "未知参数: $1（--help 查看用法）" >&2; exit 2 ;;
  esac
done

export PATH="$ENV_BIN:$PATH"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
IFS=',' read -ra _GPUS <<< "$GPU_IDS"
NPROC="${#_GPUS[@]}"

mkdir -p "$(dirname "$GEN_CFG")" "$OUT_ROOT" "$LOG_DIR"

# ---------------------------- 生成派生配置 -----------------------------------
gen_cfg() {
  {
    echo "# 自动生成：tools/ablate_coc_partition.sh（请勿手改）"
    echo "# 基准：$BASE_CFG"
    echo "# 唯一改动：ctm_partition2: false（关掉第二套半区偏移划分）"
    echo "__include__:"
    echo "  - '../gmdetr_r50vd_6x_align_flir_X_train3_8gpu.yml'"
    echo ""
    echo "EfficientFusionEncoder:"
    echo "  ctm_region_px: $REGION_PX"
    echo "  ctm_partition2: false"
    if [ -n "$EPOCHS" ]; then
      echo ""
      echo "epoches: $EPOCHS"
    fi
    echo ""
    echo "output_dir: ./$OUT_DIR"
  } > "$GEN_CFG"
}

# ---------------------------- 校验 + 数参数 ----------------------------------
# 断言：partition2 确实为 False，且其余开关（use_ctm / xfer / c3res / region_px）没被带歪
validate_cfg() {
  python - "$GEN_CFG" "$REGION_PX" <<'PY'
import sys
sys.path.insert(0, '.')
from src.core.yaml_utils import load_config

path, want_rp = sys.argv[1], int(sys.argv[2])
cfg = load_config(path)
enc = cfg['EfficientFusionEncoder']
ok = True

print('  region_px      = %s (期望 %d)' % (enc['ctm_region_px'], want_rp))
print('  ctm_partition2 = %s (期望 False)' % enc['ctm_partition2'])
print('  use_ctm        = %s' % enc['use_ctm'])
print('  ctm_xfer_enhance = %s  ctm_c3_residual = %s  ctm_c3_inject = %s'
      % (enc['ctm_xfer_enhance'], enc['ctm_c3_residual'], enc['ctm_c3_inject']))
print('  encoder_keys   = %d   batch = %s   epochs = %s'
      % (len(enc), cfg['train_dataloader']['batch_size'], cfg['epoches']))

if int(enc['ctm_region_px']) != want_rp:
    ok = False
if bool(enc['ctm_partition2']) is not False:
    ok = False
if not enc['use_ctm']:
    ok = False

# 建图数参数（partition2 会改变 V 投影与两个 1x1 的输入通道 ⇒ 参数应略少于对照臂）
from src.core import YAMLConfig
model = YAMLConfig(path).model
n = sum(p.numel() for p in model.parameters() if p.requires_grad)
enc_m = model.encoder
print('  trainable params = %d (%.2f M)' % (n, n / 1e6))
print('  ctm_partition2(生效) = %s' % getattr(enc_m, 'ctm_partition2', None))
print('  xfer_enh 输入通道 = %s' % (enc_m.ctm_xfer_enh['rgb'][0].in_channels
                                    if enc_m.ctm_xfer_enh is not None else None))

if not ok:
    print('  [FAIL] 配置不符合预期')
    sys.exit(1)
print('  [OK] 配置校验通过')
PY
}

# ---------------------------- 训练中的清理 -----------------------------------
start_pruner() {
  local d="$1"
  (
    while [ -f "$d/.active" ]; do
      ls -1t "$d"/checkpoint[0-9][0-9][0-9][0-9].pth 2>/dev/null | tail -n +2 | xargs -r rm -f
      sleep 120
    done
  ) &
  echo $! > "$d/.pruner.pid"
}

stop_pruner() {
  local d="$1"
  rm -f "$d/.active"
  [ -f "$d/.pruner.pid" ] && kill "$(cat "$d/.pruner.pid")" 2>/dev/null
  rm -f "$d/.pruner.pid"
}

# ---------------------------- 对照表 -----------------------------------------
report() {
  python - "$REF_DIR" "$OUT_DIR" "$OUT_ROOT" <<'PY'
import csv, json, os, sys

ref_dir, new_dir, out_root = sys.argv[1], sys.argv[2], sys.argv[3]


def best_of(run_dir):
    logp = os.path.join(run_dir, 'log.txt')
    best_ap = best_ep = params = None
    n = 0
    if os.path.isfile(logp):
        with open(logp, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                bbox = d.get('test_coco_eval_bbox') or []
                n += 1
                if not bbox:
                    continue
                ap = float(bbox[0])
                if best_ap is None or ap > best_ap:
                    best_ap, best_ep = ap, int(d.get('epoch', -1))
                if params is None and d.get('n_parameters'):
                    params = int(d['n_parameters'])
    return best_ap, best_ep, params, n


rows = []
for tag, run_dir, p2 in (('p2=ON (对照)', ref_dir, 'True'),
                         ('p2=OFF (本次)', new_dir, 'False')):
    ap, ep, params, n = best_of(run_dir)
    rows.append(dict(arm=tag, ctm_partition2=p2,
                     mAP=('' if ap is None else '%.4f' % ap),
                     best_epoch=('' if ep is None else ep),
                     epochs_logged=n,
                     params=('' if params is None else params)))

print()
print('%-14s %-16s %-8s %-11s %-14s %s'
      % ('arm', 'ctm_partition2', 'mAP', 'best_epoch', 'epochs_logged', 'params'))
for r in rows:
    print('%-14s %-16s %-8s %-11s %-14s %s'
          % (r['arm'], r['ctm_partition2'], r['mAP'], r['best_epoch'],
             r['epochs_logged'], r['params']))

if len(rows) == 2 and rows[0]['mAP'] and rows[1]['mAP']:
    d = (float(rows[1]['mAP']) - float(rows[0]['mAP'])) * 100
    print('\nΔ mAP (p2=OFF − p2=ON) = %+.2f 点' % d)
    if rows[0]['params'] and rows[1]['params']:
        dp = int(rows[1]['params']) - int(rows[0]['params'])
        print('Δ params               = %+d (%.2f M)' % (dp, dp / 1e6))

os.makedirs(out_root, exist_ok=True)
csvp = os.path.join(out_root, 'compare.csv')
with open(csvp, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print('\nCSV -> %s' % csvp)
PY
}

# ---------------------------- 主流程 -----------------------------------------
echo "==============================================================="
echo " COC 区域划分消融：ctm_partition2 = False"
echo " 对照臂 : $REF_DIR  (p2=ON)"
echo " 本次臂 : $OUT_DIR  (p2=OFF)"
echo " 唯一变量: ctm_partition2（region_px=$REGION_PX, seed=7, 120 轮保持不变）"
echo "==============================================================="

if [ "$REPORT_ONLY" -eq 1 ]; then
  report
  exit 0
fi

echo "[1/3] 生成派生配置 -> $GEN_CFG"
gen_cfg

echo "[2/3] 校验配置并统计参数"
validate_cfg || { echo "配置校验失败，终止。"; exit 1; }

if [ "$MEASURE_ONLY" -eq 1 ]; then
  echo
  echo "  [FLOPs/延迟] 两臂在同一次会话内一起测，保证硬件状态可比"
  python tools/measure_flops.py configs/gmdetr/ablation/rp128.yml "$GEN_CFG" \
         --size 640 --latency --out "$OUT_ROOT/flops_p1_vs_p2.csv" || true
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] 未开始训练。"
  exit 0
fi

# ---- 训练 ----
if [ -f "$OUT_DIR/best.pth" ] && [ "$FORCE" -eq 0 ]; then
  echo "[skip] 已有 $OUT_DIR/best.pth（--force 可重跑）"
  report
  exit 0
fi

LOG="$LOG_DIR/$(date +%Y%m%d_%H%M%S)_p1.log"
echo "[3/3] 开始训练（$NPROC 卡，port=$MASTER_PORT）"
echo "  log: $LOG"
touch "$OUT_DIR/.active"
start_pruner "$OUT_DIR"

torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
    tools/train_X.py -c "$GEN_CFG" 2>&1 | tee "$LOG"
rc="${PIPESTATUS[0]}"

stop_pruner "$OUT_DIR"
find "$OUT_DIR" -maxdepth 1 -name 'checkpoint*.pth' -delete

if [ "$rc" -ne 0 ]; then
  echo "[FAIL] rc=$rc（详见 $LOG）"
  grep -qiE 'out of memory|CUDA error' "$LOG" && echo "  -> 显存/CUDA 错误"
  exit "$rc"
fi

report