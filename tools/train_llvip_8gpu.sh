#!/usr/bin/env bash
# =============================================================================
#  GM-DETR 多卡训练启动器（LLVIP / train3 系列）
#
#    ./tools/train_llvip_8gpu.sh smoke          2 卡 × 1 轮，验证代码链路
#    ./tools/train_llvip_8gpu.sh smoke8         8 卡 × 1 轮，验证多卡链路
#    ./tools/train_llvip_8gpu.sh train          8 卡正式训练
#    ./tools/train_llvip_8gpu.sh resume <ckpt>  8 卡续训
#    ./tools/train_llvip_8gpu.sh val <ckpt>     8 卡只评估
#
#  只想要 4 卡：
#    GPU_IDS=0,1,2,3 ./tools/train_llvip_8gpu.sh train
#
#  并行跑多个任务时必须错开端口（否则抢同一个 master port）：
#    MASTER_PORT=29501 GPU_IDS=0,1,2,3 ./tools/train_llvip_8gpu.sh train &
#    MASTER_PORT=29502 GPU_IDS=4,5,6,7 ./tools/train_llvip_8gpu.sh train &
#
#  想换配置（不新建脚本）：
#    CFG=configs/gmdetr/gmdetr_r50vd_6x_llvip_train2.yml ./tools/train_llvip_8gpu.sh train
#
#  ★ 环境注意（与 tools/train_X_8gpu.sh 相同的本机结论，别改）：
#    · NCCL 必须是 2.32.6。自带的 2.26.2 在本机 SHM 路径 >128KB 就
#      "CUDA error: an illegal memory access"，任何多卡任务都起不来。
#      回滚：cp ~/nccl_backup_2262/libnccl.so.2 \
#              ~/.conda/envs/gmdetr/lib/python3.9/site-packages/nvidia/nccl/lib/
#    · 不要设 NCCL_SHM_DISABLE / NCCL_P2P_DISABLE / NCCL_CUMEM_ENABLE：
#      那是绕过旧 NCCL 的临时办法，会把 8 卡全归约从 8 ms 拖到 270 ms。
#    · 不要加 --amp：本机实测 fp16 无收益（bs8 反而慢 6%），且与 fp32 历史基线不可比。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

ENV_BIN="${ENV_BIN:-$HOME/.conda/envs/gmdetr/bin}"
export PATH="$ENV_BIN:$PATH"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CFG_FULL="${CFG:-${CFG_FULL:-configs/gmdetr/gmdetr_r50vd_6x_llvip_train3_8gpu.yml}}"
CFG_SMOKE="${CFG_SMOKE:-configs/gmdetr/gmdetr_r50vd_6x_llvip_train3_8gpu_smoke.yml}"

MODE="${1:-train}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
MASTER_PORT="${MASTER_PORT:-29500}"

# smoke 固定 2 卡：先在小规模上把代码路径过一遍
if [ "$MODE" = "smoke" ]; then GPU_IDS=0,1; fi

export CUDA_VISIBLE_DEVICES="$GPU_IDS"
IFS=',' read -ra _GPUS <<< "$GPU_IDS"
NPROC="${#_GPUS[@]}"

mkdir -p logs
LOG="logs/llvip_${MODE}_$(date +%Y%m%d_%H%M%S)_${NPROC}gpu.log"
TORCHRUN=(torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT")

echo "==> mode=$MODE  nproc=$NPROC  gpus=$GPU_IDS  master_port=$MASTER_PORT"
echo "==> cfg: $CFG_FULL"
echo "==> log: $LOG"

case "$MODE" in
  smoke|smoke8)
    "${TORCHRUN[@]}" tools/train_X.py -c "$CFG_SMOKE" 2>&1 | tee "$LOG"
    ;;
  train)
    "${TORCHRUN[@]}" tools/train_X.py -c "$CFG_FULL" 2>&1 | tee "$LOG"
    ;;
  resume)
    [ $# -ge 2 ] || { echo "用法: $0 resume <checkpoint.pth>"; exit 2; }
    echo "⚠ checkpoint 里的 optimizer 状态会覆盖配置里的 lr。"
    echo "⚠ 若更换了卡数/等效 batch，建议改用 -t 只加载权重、从第 0 轮重跑。"
    "${TORCHRUN[@]}" tools/train_X.py -c "$CFG_FULL" -r "$2" 2>&1 | tee "$LOG"
    ;;
  val)
    [ $# -ge 2 ] || { echo "用法: $0 val <checkpoint.pth>"; exit 2; }
    "${TORCHRUN[@]}" tools/train_X.py -c "$CFG_FULL" -r "$2" --test-only 2>&1 | tee "$LOG"
    ;;
  *)
    echo "未知模式: $MODE"; sed -n '3,14p' "$0"; exit 2
    ;;
esac