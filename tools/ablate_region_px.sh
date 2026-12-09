#!/usr/bin/env bash
# =============================================================================
#  ctm_region_px 消融：一次运行完成 N 组训练 + 汇总绘图
#
#  基准配置：configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_8gpu.yml
#           （只覆盖 EfficientFusionEncoder.ctm_region_px 与 output_dir，其余完全一致）
#
#  用法（在项目根目录）：
#    ./tools/ablate_region_px.sh                        # 默认 5 个取值，8 卡
#    ./tools/ablate_region_px.sh --dry-run              # 只生成配置 + 校验合并结果
#    ./tools/ablate_region_px.sh --values "32 64 128 160"
#    ./tools/ablate_region_px.sh --limit 1              # 只跑第 1 组（冒烟）
#    ./tools/ablate_region_px.sh --epochs 2 --limit 1   # 2 轮冒烟，验证显存
#    GPU_IDS=0,1,2,3 ./tools/ablate_region_px.sh        # 4 卡
#    ./tools/ablate_region_px.sh --plot-only            # 只重画图/重出表
#    ./tools/ablate_region_px.sh --force                # 已存在 best.pth 也重跑
#
#  产物：
#    output/ablation_region_px/rp<v>/best.pth          每组最好权重（权重 only）
#    output/ablation_region_px/rp<v>/log.txt           逐 epoch 完整日志
#    output/ablation_region_px/rp<v>/config_used.json  生效配置快照
#    logs/ablation_region_px/rp<v>_<时间>.log          控制台全量输出
#    output/ablation_region_px/region_px_mAP.png      只画 mAP 一条曲线
#    output/ablation_region_px/region_px_map_flops.png  mAP + FLOPs 双轴
#    output/ablation_region_px/region_px_mAP.pdf      矢量版，可直接进论文
#    output/ablation_region_px/region_px_ablation.csv 汇总表（含 mAP/参数/GFLOPs/延迟）
#
#  磁盘策略：训练中后台清理，只保留最新一个 checkpointXXXX.pth；
#            每组结束后删除全部 checkpoint*.pth，只留 best.pth。
# =============================================================================
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

# ------------------------------- 默认参数 ------------------------------------
BASE_CFG="configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_8gpu.yml"
GEN_DIR="configs/gmdetr/ablation"
OUT_ROOT="${OUT_ROOT:-output/ablation_region_px}"
LOG_DIR="${LOG_DIR:-logs/ablation_region_px}"

# 取值说明（stride=8；640 输入时 S=80，multi_scale 下 S ∈ {60..100}）：
#   32  -> rp=4,  G=20, 400 区；S 恒被整除，任何尺度都不截断
#   40  -> rp=5,  G=16, 256 区；同样几乎不截断
#   64  -> rp=8,  G=10, 100 区
#   128 -> rp=16, G=5,  25 区（基准；partition2 下 36 区）
#   160 -> rp=20, G=4,  16 区
# 不用 320：已实测 sz=480 时 S 被截成 40、G=1（整图只 1 个区域），
#           退化成"整图对齐"，与区域大小的本意不符；如需试探可用 --values 手动加。
VALUES_DEFAULT="32 40 64 128 160"

VALUES="$VALUES_DEFAULT"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29500}"
ENV_BIN="${ENV_BIN:-$HOME/.conda/envs/gmdetr/bin}"

DRY_RUN=0
FORCE=0
PLOT_ONLY=0
LIMIT=0
EPOCHS=""
FLOPS_AXIS="head"

# ------------------------------- 参数解析 ------------------------------------
while [ $# -gt 0 ]; do
  case "$1" in
    --values)    VALUES="${2:?--values 需要空格分隔的数值}"; shift 2 ;;
    --values=*)  VALUES="${1#*=}"; shift ;;
    --gpus)      GPU_IDS="${2:?}"; shift 2 ;;
    --epochs)    EPOCHS="${2:?}"; shift 2 ;;
    --limit)     LIMIT="${2:?}"; shift 2 ;;
    --port)      MASTER_PORT_BASE="${2:?}"; shift 2 ;;
    --flops-axis) FLOPS_AXIS="${2:?head 或 total}"; shift 2 ;;
    --flops-axis=*) FLOPS_AXIS="${1#*=}"; shift ;;
    --dry-run)   DRY_RUN=1; shift ;;
    --plot-only) PLOT_ONLY=1; shift ;;
    --force)     FORCE=1; shift ;;
    -h|--help)   sed -n '3,30p' "$0"; exit 0 ;;
    *) echo "未知参数: $1（--help 查看用法）" >&2; exit 2 ;;
  esac
done

read -r -a VALS <<< "$VALUES"
if [ "$LIMIT" -gt 0 ] && [ "$LIMIT" -lt "${#VALS[@]}" ]; then
  VALS=("${VALS[@]:0:$LIMIT}")
fi

# ------------------------------- 运行环境 ------------------------------------
# 与 tools/train_X_8gpu.sh 保持一致（NCCL 2.32.6 / 不加 --amp）
export PATH="$ENV_BIN:$PATH"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
IFS=',' read -ra _GPUS <<< "$GPU_IDS"
NPROC="${#_GPUS[@]}"

mkdir -p "$GEN_DIR" "$OUT_ROOT" "$LOG_DIR"

# ------------------------------- 生成配置 ------------------------------------
# 只写需要覆盖的键：merge_dict 是深合并，EfficientFusionEncoder 其余键原样保留
gen_cfg() {
  local v="$1" file="$2"
  {
    echo "# 自动生成：tools/ablate_region_px.sh（请勿手改）"
    echo "# 基准：$BASE_CFG"
    echo "# 覆盖：EfficientFusionEncoder.ctm_region_px = $v"
    echo "__include__:"
    echo "  - '../gmdetr_r50vd_6x_align_flir_X_train3_8gpu.yml'"
    echo ""
    echo "EfficientFusionEncoder:"
    echo "  ctm_region_px: $v"
    if [ -n "$EPOCHS" ]; then
      echo ""
      echo "epoches: $EPOCHS"
    fi
    echo ""
    echo "output_dir: ./$OUT_ROOT/rp$v"
  } > "$file"
}

# ------------------------------- 配置校验 ------------------------------------
# 断言：region_px 已生效，且 encoder 其余键、batch、epochs 都没被覆盖掉
validate_cfg() {
  python - "$1" "$2" <<'PY'
import sys
sys.path.insert(0, '.')
from src.core.yaml_utils import load_config

path, want = sys.argv[1], int(sys.argv[2])
cfg = load_config(path)
enc = cfg['EfficientFusionEncoder']
got = int(enc['ctm_region_px'])
need = ('use_ctm', 'ctm_type', 'ctm_xfer_enhance', 'ctm_c3_residual',
        'ctm_partition2', 'ctm_shift_cells', 'ctm_align_mode', 'ctm_mod_signals')
missing = [k for k in need if k not in enc]
print('  %-10s region_px=%-4d encoder_keys=%-3d batch=%-2s epochs=%-4s xfer=%s c3res=%s part2=%s'
      % (path.rsplit('/', 1)[-1], got, len(enc),
         cfg['train_dataloader']['batch_size'], cfg['epoches'],
         enc['ctm_xfer_enhance'], enc['ctm_c3_residual'], enc['ctm_partition2']))
if got != want or missing:
    print('  [FAIL] region_px=%r (want %r) missing=%s' % (got, want, missing))
    sys.exit(1)
PY
}

# --------------------------- 训练中的磁盘清理 --------------------------------
start_pruner() {
  local d="$1"
  (
    while [ -f "$d/.ablate_active" ]; do
      # 只保留最新的一个 checkpointXXXX.pth（best.pth 不在匹配范围内）
      ls -1t "$d"/checkpoint[0-9][0-9][0-9][0-9].pth 2>/dev/null \
        | tail -n +2 | xargs -r rm -f
      sleep 120
    done
  ) &
  echo $! > "$d/.pruner.pid"
}

stop_pruner() {
  local d="$1"
  rm -f "$d/.ablate_active"
  [ -f "$d/.pruner.pid" ] && kill "$(cat "$d/.pruner.pid")" 2>/dev/null
  rm -f "$d/.pruner.pid"
}

# ------------------------------- 单组训练 ------------------------------------
FAILED=()
DONE=()

run_one() {
  local v="$1" idx="$2"
  local cfg="$GEN_DIR/rp${v}.yml"
  local out="$OUT_ROOT/rp${v}"
  local log="$LOG_DIR/rp${v}_$(date +%Y%m%d_%H%M%S).log"

  mkdir -p "$out"

  if [ -f "$out/best.pth" ] && [ "$FORCE" -eq 0 ]; then
    echo "[skip] rp$v：已有 $out/best.pth（--force 可重跑）"
    DONE+=("$v")
    return 0
  fi

  local port=$((MASTER_PORT_BASE + idx))
  echo "---------------------------------------------------------------"
  echo "==> [rp$v] start  $(date '+%F %T')"
  echo "    cfg : $cfg"
  echo "    out : $out"
  echo "    log : $log"
  echo "    torchrun --nproc_per_node=$NPROC --master_port=$port"
  echo "---------------------------------------------------------------"

  touch "$out/.ablate_active"
  start_pruner "$out"

  torchrun --standalone --nproc_per_node="$NPROC" --master_port="$port" \
      tools/train_X.py -c "$cfg" 2>&1 | tee "$log"
  local rc="${PIPESTATUS[0]}"

  stop_pruner "$out"

  # 只留 best.pth：删掉 checkpoint.pth 与所有 checkpointXXXX.pth
  find "$out" -maxdepth 1 -name 'checkpoint*.pth' -delete

  if [ "$rc" -ne 0 ]; then
    echo "[FAIL] rp$v rc=$rc（详见 $log）"
    if grep -qiE 'out of memory|CUDA error' "$log"; then
      echo "  -> 显存/CUDA 错误：该点区域过大，建议去掉该取值"
    fi
    echo "rc=$rc" > "$out/.run_status"
    FAILED+=("$v")
    return "$rc"
  fi

  echo "rc=0" > "$out/.run_status"
  echo "[OK] rp$v 完成  $(date '+%F %T')  目录大小 $(du -sh "$out" | cut -f1)"
  DONE+=("$v")
}

# ------------------------------- 汇总绘图 ------------------------------------
plot_all() {
  python - "$OUT_ROOT" "$FLOPS_AXIS" "${VALS[@]}" <<'PY'
import csv, json, os, sys

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except Exception as e:
    print('  [warn] matplotlib 不可用 (%r)，只输出表格与 CSV' % (e,))
    plt = None

out_root = sys.argv[1]
axis_mode = (sys.argv[2] if len(sys.argv) > 2 else 'head').strip().lower()
vals = [int(v) for v in sys.argv[3:]]
rows = []
for v in vals:
    run = os.path.join(out_root, 'rp%d' % v)
    logp = os.path.join(run, 'log.txt')
    best_ap = best_ap50 = None
    best_ep, params, n_ep = -1, None, 0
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
                n_ep += 1
                if not bbox:
                    continue
                ap = float(bbox[0])
                if best_ap is None or ap > best_ap:
                    best_ap, best_ep = ap, int(d.get('epoch', -1))
                    best_ap50 = float(bbox[1]) if len(bbox) > 1 else float('nan')
                if params is None and d.get('n_parameters'):
                    params = int(d['n_parameters'])
    rows.append({'region_px': v, 'mAP': best_ap, 'AP50': best_ap50,
                 'best_epoch': best_ep, 'params': params, 'epochs': n_ep,
                 'cost': (v / 128.0) ** 2})

rows.sort(key=lambda r: r['region_px'])

# 可选：并入 tools/measure_flops.py 的输出（实测 GFLOPs / 延迟）
flops = {}
_fp = os.path.join(out_root, 'flops.csv')
if os.path.isfile(_fp):
    with open(_fp, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            try:
                flops[int(row['region_px'])] = row
            except (KeyError, TypeError, ValueError):
                continue
    print('已并入 FLOPs/延迟：%s' % _fp)

csvp = os.path.join(out_root, 'region_px_ablation.csv')
with open(csvp, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['region_px', 'cells', 'G', 'regions', 'mAP', 'AP50',
                'best_epoch', 'epochs_logged', 'params', 'rel_attn_cost',
                'gflops_total', 'gflops_head', 'latency_ms'])
    for r in rows:
        v = r['region_px']
        cells, G = v // 8, max(1, 80 // (v // 8))
        _fl = flops.get(v) or {}
        w.writerow([v, cells, G, G * G,
                    '' if r['mAP'] is None else '%.4f' % r['mAP'],
                    '' if r['AP50'] is None else '%.4f' % r['AP50'],
                    r['best_epoch'], r['epochs'],
                    '' if r['params'] is None else r['params'],
                    '%.2f' % r['cost'],
                    _fl.get('gflops_total', ''),
                    _fl.get('gflops_head', ''),
                    _fl.get('latency_ms', '')])

print()
print('%-10s %-6s %-4s %-8s %-8s %-8s %-11s %-9s %s'
      % ('region_px', 'cells', 'G', 'regions', 'mAP', 'AP50', 'best_epoch',
         'params(M)', 'rel_cost'))
for r in rows:
    v = r['region_px']
    cells, G = v // 8, max(1, 80 // (v // 8))
    print('%-10d %-6d %-4d %-8d %-8s %-8s %-11d %-9s %.2fx'
          % (v, cells, G, G * G,
             '-' if r['mAP'] is None else '%.4f' % r['mAP'],
             '-' if r['AP50'] is None else '%.4f' % r['AP50'],
             r['best_epoch'],
             '-' if r['params'] is None else '%.2f' % (r['params'] / 1e6),
             r['cost']))
print('\nCSV -> %s' % csvp)

if plt is None:
    sys.exit(0)
if not any(r['mAP'] is not None for r in rows):
    print('  [warn] 没有可用结果，跳过绘图')
    sys.exit(0)

xs = [r['region_px'] for r in rows]
ys = [None if r['mAP'] is None else r['mAP'] * 100 for r in rows]
ysn = [float('nan') if y is None else y for y in ys]

key = 'gflops_head' if axis_mode == 'head' else 'gflops_total'
ylabel2 = 'Alignment-head FLOPs (G)' if axis_mode == 'head' else 'Total FLOPs (G)'
gf = []
for x in xs:
    _fl = flops.get(x) or {}
    try:
        gf.append(float(_fl.get(key)))
    except (TypeError, ValueError):
        gf.append(None)
gfn = [float('nan') if g is None else g for g in gf]
has_flops = any(g is not None for g in gf)


lat = []
for x in xs:
    _fl = flops.get(x) or {}
    try:
        lat.append(float(_fl.get('latency_ms')))
    except (TypeError, ValueError):
        lat.append(None)
latn = [float('nan') if v is None else v for v in lat]
has_lat = any(v is not None for v in lat)


def _style_x(ax, xs):
    ax.set_xscale('log', base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(v) for v in xs])
    ax.minorticks_off()
    ax.set_xlabel('Region size (px)')
    ax.grid(alpha=0.25, ls=':')


def _ylim_map(ax):
    _ok = [y for y in ys if y is not None]
    lo, hi = min(_ok), max(_ok)
    pad = max((hi - lo) * 0.35, 0.4)
    ax.set_ylim(lo - pad, hi + pad)


def _ylim_flops(ax):
    _gok = [g for g in gf if g is not None]
    glo, ghi = min(_gok), max(_gok)
    gpad = max((ghi - glo) * 0.45, ghi * 0.02, 0.05)
    ax.set_ylim(glo - gpad, ghi + gpad)


def _fmt_map(ax):
    for x, y in zip(xs, ys):
        if y is not None:
            ax.annotate('%.1f' % y, (x, y), textcoords='offset points',
                        xytext=(0, 10), ha='center', fontsize=7.5, color='#c0392b')


# ---- 图 1：只有 mAP ----
fig, ax = plt.subplots(figsize=(5.2, 3.5))
ax.plot(xs, ysn, 'o-', color='#c0392b', lw=1.8, ms=7, zorder=3)
_fmt_map(ax)
_style_x(ax, xs)
_ylim_map(ax)
ax.set_ylabel('mAP (%)')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
p1 = os.path.join(out_root, 'region_px_mAP.png')
fig.savefig(p1, dpi=300)
fig.savefig(p1.replace('.png', '.pdf'))
plt.close(fig)
print('图 -> %s' % p1)

if not has_flops:
    print('  [warn] 没找到 flops.csv，跳过 mAP+FLOPs 图'
          '（先跑 tools/measure_flops.py --out %s/flops.csv）' % out_root)
    sys.exit(0)

# ---- 图 2：mAP + FLOPs 双轴 ----
fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.plot(xs, ysn, 'o-', color='#c0392b', lw=1.8, ms=7, zorder=3, label='mAP')
_fmt_map(ax)
_style_x(ax, xs)
_ylim_map(ax)
ax.set_ylabel('mAP (%)', color='#c0392b')
ax.tick_params(axis='y', labelcolor='#c0392b')
ax.spines['top'].set_visible(False)

ax2 = ax.twinx()
ax2.plot(xs, gfn, 's--', color='#1f4e79', lw=1.4, ms=5.5, zorder=3, label='FLOPs')
for x, g in zip(xs, gf):
    if g is not None:
        ax2.annotate(('%.2f' % g) if g < 10 else ('%.0f' % g), (x, g),
                     textcoords='offset points', xytext=(0, -15),
                     ha='center', fontsize=7, color='#1f4e79')
_ylim_flops(ax2)
ax2.set_ylabel(ylabel2, color='#1f4e79')
ax2.tick_params(axis='y', labelcolor='#1f4e79')
ax2.spines['top'].set_visible(False)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc='lower center', fontsize=8, framealpha=0.9)
fig.tight_layout()
p2 = os.path.join(out_root, 'region_px_map_flops.png')
fig.savefig(p2, dpi=300)
fig.savefig(p2.replace('.png', '.pdf'))
plt.close(fig)
print('图 -> %s' % p2)

# ---- 图 3：双面板 (a) mAP  (b) FLOPs + 延迟 ----
if has_lat:
    fig, (axt, axb) = plt.subplots(
        2, 1, figsize=(5.6, 5.9), sharex=True,
        gridspec_kw={'height_ratios': [1.0, 1.0], 'hspace': 0.10})

    axt.plot(xs, ysn, 'o-', color='#c0392b', lw=1.8, ms=7, zorder=3)
    _fmt_map(axt)
    _ylim_map(axt)
    axt.set_ylabel('mAP (%)', color='#c0392b')
    axt.tick_params(axis='y', labelcolor='#c0392b')
    axt.grid(alpha=0.25, ls=':')
    axt.set_xscale('log', base=2)
    axt.set_xticks(xs)
    axt.spines['top'].set_visible(False)
    axt.set_title('(a)', loc='left', fontsize=9)

    axb.plot(xs, gfn, 's--', color='#1f4e79', lw=1.4, ms=5.5, zorder=3, label='FLOPs (G)')
    for x, g in zip(xs, gf):
        if g is not None:
            axb.annotate(('%.2f' % g) if g < 10 else ('%.0f' % g), (x, g),
                         textcoords='offset points', xytext=(-13, 8),
                         ha='center', fontsize=6.5, color='#1f4e79')
    _ylim_flops(axb)
    axb.set_ylabel(ylabel2, color='#1f4e79')
    axb.tick_params(axis='y', labelcolor='#1f4e79')
    axb.grid(alpha=0.25, ls=':')
    axb.set_xscale('log', base=2)
    axb.set_xticks(xs)
    axb.set_xticklabels([str(v) for v in xs])
    axb.minorticks_off()
    axb.set_xlabel('Region size (px)')
    axb.spines['top'].set_visible(False)
    axb.spines['right'].set_visible(False)
    axb.set_title('(b)', loc='left', fontsize=9)

    axl = axb.twinx()
    axl.plot(xs, latn, '^:', color='#2e7d32', lw=1.3, ms=6, zorder=3,
             label='Latency (ms)')
    for x, v in zip(xs, lat):
        if v is not None:
            axl.annotate('%.1f' % v, (x, v), textcoords='offset points',
                         xytext=(13, -4), ha='center', fontsize=6.5, color='#2e7d32')
    _lok = [v for v in lat if v is not None]
    axl.set_ylim(min(_lok) * 0.85, max(_lok) * 1.12)
    axl.set_ylabel('Latency (ms)', color='#2e7d32')
    axl.tick_params(axis='y', labelcolor='#2e7d32')
    axl.spines['top'].set_visible(False)

    h1, l1 = axb.get_legend_handles_labels()
    h2, l2 = axl.get_legend_handles_labels()
    axb.legend(h1 + h2, l1 + l2, loc='lower center', fontsize=7.5, framealpha=0.9)

    # tight_layout 与 twinx 不兼容，显式给边距
    fig.subplots_adjust(left=0.13, right=0.87, top=0.93, bottom=0.12, hspace=0.12)
    p3 = os.path.join(out_root, 'region_px_ablation_full.png')
    fig.savefig(p3, dpi=300)
    fig.savefig(p3.replace('.png', '.pdf'))
    plt.close(fig)
    print('图 -> %s' % p3)
PY
}

# ------------------------------- 主流程 --------------------------------------
echo "==============================================================="
echo " region_px 消融：${VALS[*]}"
echo " 基准配置 : $BASE_CFG"
echo " 执行方式 : 顺序跑 ${#VALS[@]} 组（每组 $NPROC 卡）"
echo " 输出根   : $OUT_ROOT"
[ -n "$EPOCHS" ] && echo " [warn] 仅跑 $EPOCHS 轮（冒烟模式，结果不作数）"
echo "==============================================================="

if [ "$PLOT_ONLY" -eq 0 ]; then
  echo "[1/3] 生成派生配置 -> $GEN_DIR"
  _bad=0
  for v in "${VALS[@]}"; do
    case "$v" in
      ''|*[!0-9]*) echo "  [FAIL] 非法取值: $v"; _bad=1; continue ;;
    esac
    gen_cfg "$v" "$GEN_DIR/rp${v}.yml"
    validate_cfg "$GEN_DIR/rp${v}.yml" "$v" || _bad=1
  done
  [ "$_bad" -eq 0 ] || { echo "配置校验失败，终止。"; exit 1; }

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] 配置就绪，未开始训练。"
    exit 0
  fi

  echo
  echo "[2/3] 开始训练（顺序 ${#VALS[@]} 组）"
  for i in "${!VALS[@]}"; do
    run_one "${VALS[$i]}" "$i"
  done
fi

echo
echo "[3/3] 汇总与绘图"
plot_all

echo
echo "==============================================================="
echo " 完成：成功 ${#DONE[@]} 组，失败 ${#FAILED[@]} 组"
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo " 失败取值：${FAILED[*]}"
fi
echo " 结果目录：$OUT_ROOT"
echo "==============================================================="