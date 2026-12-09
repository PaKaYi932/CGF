# 多卡训练说明（8× RTX 5090 / 150server）

## 1. 环境

```
~/.conda/envs/gmdetr        # 注意在 ~/.conda/envs，不是 /opt/miniconda3/envs
Python 3.9.23 | torch 2.7.1+cu128 | torchvision 0.22.1+cu128
cuda 12.8 | cudnn 9.7.1 | NCCL 2.32.6 | arch_list 含 sm_120
```

`torch 2.0.1+cu118`（`env/requirements.lock.txt`）在这台机器上**不能用**：
RTX 5090 是 `sm_120`，cu118 的编译包里没有该架构的 kernel。当前环境已是
cu128 版本，与 `src/data/transforms.py` 里针对 torchvision 0.22 的适配一致。

## 2. NCCL 事故（重要，别踩回去）

**症状**：任何 `torchrun` 多卡任务在第一次集合通信就
`CUDA error: an illegal memory access was encountered`，所有 rank 同时挂。

**根因**：torch 2.7.1 自带的 **NCCL 2.26.2** 在本机的 SHM 传输路径上，
消息 > ~128 KB 就崩（`NCCL_DEBUG=INFO` 里能看到
`P2P Chunksize set to 131072` → `via SHM/direct/direct` → 立刻 IMA）。
本机 P2P 被报告为不支持（`nvidia-smi topo -p2p r` = CNS），所以只能走 SHM，
等于必然触发。

**修复**：把 NCCL 换成 **2.32.6**

```bash
~/.conda/envs/gmdetr/bin/pip install --upgrade --no-deps nvidia-nccl-cu12==2.32.6
```

**回滚**（2.26.2 的库已备份）：

```bash
cp ~/nccl_backup_2262/libnccl.so.2 \
   ~/.conda/envs/gmdetr/lib/python3.9/site-packages/nvidia/nccl/lib/
```

**注意**
- 不要用 `torch.cuda.nccl.version()` 验证——它返回**编译期**版本号，
  换库之后仍会打印旧值。要用真实的 `torchrun` all_reduce 验证。
- 不要设 `NCCL_SHM_DISABLE=1` / `NCCL_P2P_DISABLE=1` / `NCCL_CUMEM_ENABLE=0`，
  那是绕过旧 NCCL 的临时办法，会让 8 卡 128 MB 全归约从 8 ms 变成 270 ms。
- 以后 `pip install` 别的包时，pip 可能按 torch 的元数据把 NCCL 降回 2.26.2，
  装完记得复查（`pip show nvidia-nccl-cu12`）。

## 3. 实测性能（固定 640，真实数据 + 真实反传）

单卡随 batch：

| bs/卡 | ms/iter | img/s/卡 | 峰值显存 |
|---|---|---|---|
| 2 | 168 | 11.9 | 3.8 GiB |
| 4 | 190 | 21.1 | 6.8 GiB |
| 8 | 269 | 29.7 | 11.3 GiB |
| 12 | 378 | 31.8 | 16.6 GiB |
| 16 | 448 | 35.7 | 24.8 GiB |
| 20+ | — | OOM | >31 GiB |

多卡扩展（每卡 batch 固定）：

| 配置 | ms/iter | 总吞吐 | 扩展效率 |
|---|---|---|---|
| 1×2 | 168 | 12 img/s | 1.00 |
| 8×2 | 193 | 83 img/s | 0.87 |
| 8×4 | 214 | 149 img/s | 0.89 |
| 8×8 | 282 | 227 img/s | 0.95 |

结论：**8 卡在这台机器上扩展性很好**。模型只有 45.5 M 参数（约 182 MB 梯度），
batch 一大通信就被完全摊薄，所以"无 P2P / 无 NVLink"不是瓶颈。

AMP 实测（fp16 + GradScaler）：bs8 反而慢 6%，bs12 快 6%，整体 ≈ 无收益。
所以**不要加 `--amp`**，也与你 fp32 的历史基线保持可比。

## 4. 用法

```bash
./tools/train_X_8gpu.sh smoke      # 2 卡 × 1 轮（约 3 分钟），先过代码路径
./tools/train_X_8gpu.sh smoke8     # 8 卡 × 1 轮（约 1 分钟），过 DDP + eval gather
./tools/train_X_8gpu.sh train      # 8 卡正式训练
./tools/train_X_8gpu.sh resume output/xxx/checkpoint0051.pth
./tools/train_X_8gpu.sh val output/xxx/checkpoint.pth

GPU_IDS=0,1,2,3 ./tools/train_X_8gpu.sh train              # 只 4 卡
MASTER_PORT=29501 GPU_IDS=0,1 ./tools/train_X_8gpu.sh train &   # 并行多任务
MASTER_PORT=29502 GPU_IDS=2,3 ./tools/train_X_8gpu.sh train &
```

配置：`configs/gmdetr/gmdetr_r50vd_6x_align_flir_X_train3_8gpu.yml`
（只改多卡必需的项，模型/损失/对齐超参与 `train3` 完全一致）。

日志落在 `logs/`（已加进 `.gitignore`）。

## 5. 参数选择依据

- 等效 batch：8 × 4 = 32（`train3` 单卡基准是 2，即 16×）
- lr：sqrt 缩放 5e-5 × sqrt(16) ≈ 2e-4；backbone 组同比例 1e-5 → 4e-5
  候选 **[1e-4, 2e-4, 3e-4]**，建议先用 10 轮短跑扫一遍（约 5 分钟）
- epoches：等效 batch 涨 16 倍后 optimizer step 少 16 倍，补到 120
- `checkpoint_step: 5`：单个 ckpt 约 730 MB（model+ema+AdamW），每轮存 = 88 GB
- `num_workers: 6`：全机 128 线程，8 卡 × 6 = 48，够喂

## 5.5 DDP 属性访问坑（已修，务必别改回去）

`DistributedDataParallel` **不透传**属性访问（`'__getattr__' in DDP.__dict__` 为 False），
所以 `getattr(self.model, 'encoder', None)` 在 DDP 下**恒为 None**。

后果（多卡时静默发生，单卡正常）：`fitX` 里所有按轮生效的对齐控制全部被跳过——
`ctm_shift_sched` 幅度衰减、`ctm_disp_loss_weight/stop`、`ctm_pretrain_epochs`
的接入时机（`set_ctm_fuse_align` 返回 0）、以及 `ctm_grad_norm` 诊断（恒为 0.000）。

修法：取子模块前先 `dist.de_parallel(...)` 解包。已改的位置：

```
src/solver/det_solver.py:131      _enc0 = getattr(dist.de_parallel(self.model), 'encoder', None)
src/solver/det_solver.py:270,290  _ee   = getattr(dist.de_parallel(_mm), 'encoder', None)
src/solver/det_engine.py:96       ctm_grad_norm()
src/solver/det_engine.py:113      set_ctm_fuse_align()
src/solver/det_engine.py:170,232  train_one_epoch_X 里读 _ctm_disp_w_eff
+ src/solver/det_engine.py 顶部 import 补 dist
```

验证：8 卡冒烟后自检应打印真实值（`ctm_type=CrossModalCropAlign`、`use_ctm=True`、
`mod_signals=[dx,dy,lam1,lam2,lam]`），且 `ctm_grad_norm` 不再是 0.000。

## 5.6 启动顺序与 device_id（已修）

原来的 `init_distributed()` 是"先建组 + barrier，最后才 set_device"，于是：

- `barrier()` 时所有 rank 的当前设备还是默认的 **cuda:0** ⇒ 8 个 rank 全在 GPU0 上建
  NCCL 通信子（之后 set_device 到各自卡会再建一套，旧的到进程结束才释放）；
- torch 2.7 会刷两类警告（每个 rank 各一条）：
  `No device id is provided via init_process_group or barrier`
  和 `[rankN] ... using GPU N as device used by this process is currently unknown`；
- 一旦 rank→GPU 的推断猜错就会在启动阶段 hang；多机时 `cuda:{rank}` 直接用错卡
  （多机应取 LOCAL_RANK）。

已改成"先绑卡 → 再建组（带 `device_id`）→ 最后 barrier"，并新增 `get_local_rank()`，
`warp_model` 的 `device_ids` 也改用 local_rank。实测 8 卡：两类警告各 8 条 → 0 条，
epoch 耗时不变。`try/except TypeError` 是为了兼容 torch < 2.6（旧环境没有 `device_id` 参数）。

## 5.7 学习率：余弦退火 + warmup（已改）

`configs/gmdetr/include/optimizer.yml` 里的 `lr_scheduler` 由
`MultiStepLR(milestones=[1000])`（等于恒定 lr，永远不触发）换成
`CosineAnnealingWarmupLR`：

```yaml
lr_scheduler:
  type: CosineAnnealingWarmupLR
  warmup_epochs: 5          # 前 5 轮线性升到满速
  eta_min_ratio: 0.01       # 末轮 lr = 基准 × 1%
```

- **total_epochs 不用写**：`YAMLConfig.lr_scheduler` 会把当前配置的 `epoches`
  自动传进去，所以 72 / 120 / 1 轮的配置都不会出现 T_max 对不上。
- 多参数组（backbone / encoder-wd / decoder-wd / 其余）按各组自身 `base_lr`
  等比缩放，`backbone:head = 1:5` 全程保持。
- 启动日志打两行：`Initial lr`（warmup 起点）与 `Base lr`（warmup 目标），
  两者相差 5 倍是正常的，不要误以为配置没生效。
- 每个 epoch 结束 step 一次（`det_solver.fitX` 里 `self.lr_scheduler.step()`）。
- 实测轨迹（120 轮、base 5e-5）：epoch0 1e-5 → epoch4 5e-5（warmup 完成）
  → epoch60 2.7e-5 → epoch119 5.1e-7（1%）。
- ⚠ 调度器的 `state_dict` 里存了 `total_epochs` / `warmup_epochs`，续训时会被
  checkpoint 里的旧值覆盖 —— 改过 `epoches` 还想续训的话，要么重建调度器，
  要么接受旧的 T_max。
- 想换回恒定 lr：`type: MultiStepLR` + `milestones: [1000]`（已实测仍可用）。

## 5.8 multi_scale + SyncBN：尺寸广播（已修）

SyncBN 的硬性要求：**每个 rank 每轮执行的 BN 层数相同、且每层空间尺寸相同**。
本仓库里唯一会让尺寸逐轮变化的是 `RTDETRX.forward` 的
`sz = np.random.choice(self.multi_scale)`（`src/zoo/rtdetr/rtdetr.py`），它在主进程抽样。

原本它靠一个**隐式前提**成立：`_seed_everything` 给所有 rank 相同种子，且每 rank
每轮只消耗一次抽样 ⇒ 各 rank 恰好抽到同一尺寸。一旦某处多/少消耗一次 RNG
（或某 rank 少跑一轮），就会变成集合通信形状不匹配 —— **卡死，且不报错**。

修法：新增 `_pick_multi_scale(multi_scale, device)`，rank0 抽完后
`torch.distributed.broadcast` 给所有 rank（RTDETR / RTDETRX 两个 forward 都改了）。
非分布式时退化为本地抽样。**各 rank 本已同步时结果与抽样完全一致 ⇒ 数值行为不变**，
只是把隐式前提变成显式保证。

验证（故意给每个 rank 设不同种子）：

```
rank0  各自抽样=[576, 672, 640, 608, 736, 768]  广播后=[576, 672, 640, 608, 736, 768]
rank1  各自抽样=[544, 544, 576, 704, 576, 672]  广播后=[576, 672, 640, 608, 736, 768]
```

### SyncBN 的实测代价（8 卡、bs4/卡、multi_scale 随机、交替跑两次）

| sync_bn | s/iter | 说明 |
|---|---|---|
| False | 0.3415 / 0.3350 | 基线 |
| True | 0.4656 / 0.4674 | **+0.13 s/iter ≈ +39%** |

encoder/decoder 共 45 个 BatchNorm2d，每轮各做一次全归约 ⇒ 每层约 2.9 ms。
本机无 P2P、走 SHM，所以是延迟受限而非带宽受限。

**结论**：SyncBN 在这里不便宜，是否开取决于 BN 统计抖动是否真的影响收敛。
若决定开，建议同时把每卡 batch 提到 8——那 +0.13 s/iter 是**固定开销**（次数由 BN
层数决定，与 batch 无关），batch 越大相对开销越小（约 39% → 20%），而且 BN 的
等效样本数也更多（8×8 = 64）。

## 5.9 保存 AP 最高的轮次（best.pth）

原来 `fitX` 只打印 `best_stat`，**从不落盘** —— 每 5 轮的 `checkpointXXXX.pth` 里
不一定含最好的那一轮（例如 120 轮那次 best 在 ep118，而存档只有 ep114/119）。

现在 AP 刷新时会把权重覆盖写到 `output_dir/best.pth`：

- 只存**权重**（不存 optimizer / lr_scheduler），单文件覆盖 ⇒ 磁盘恒定，**172 MB**
- 存的是**评估用的那份**权重：有 EMA 就用 EMA（`ema.module`），否则 `de_parallel(model)`
- 同时写 `model` 与 `ema` 两个键（内容相同、共享 tensor 存储，文件不翻倍），
  所以 `--test-only -r best.pth` 能正确复现（`eval` 走 `ema.module`）
- 文件里带 `epoch` 和 `coco_eval_bbox`，随时能查这是哪一轮、多少 AP
- 各 rank 的 `test_stats` 在评测里已 all_gather，best 判定一致；
  落盘走 `dist.save_on_master`（仅 rank0）

验证（8 卡 × 2 轮）：ep0 AP 0.0319 → 写一次；ep1 AP 0.0448 → 覆盖写一次；
文件 keys = `['coco_eval_bbox','ema','epoch','model','note']`，172.4 MB；
`--test-only -r best.pth` 得到 AP 0.045，与训练日志该轮一致。

## 5.10 第二套区域划分（ctm_partition2，默认关）

原划分：`rp x rp` 均匀网格（640 输入 → 5x5 = 25 区）。新增第二套**半区偏移网格**：
边界 `0, rp/2, rp/2+rp, ..., S` ⇒ 每轴 `G+1` 段 ⇒ `(G+1)^2` 个区域，尺寸只有三种
（角 1/4、边 1/2、内部 1）—— 640 输入时正好是 4 个 8x8 + 16 个 8x16/16x8 + 16 个 16x16 = 36 区。

开关：`EfficientFusionEncoder.ctm_partition2: true`（默认 False，可随时回退）。

**关键性质**：两套划分的 query 中心落在**同一组位置**（`2k+0.5`，stride=q_stride），
且每个区域在 query 网格上占一个**连续矩形块** ⇒ 两套 a@V 的结果可以直接按位置
在通道维 concat（`dv -> 2*dv`），不需要任何重采样。

**不动的部分**（刻意保持）：位移读数 `_disp_norm_all` / `cells_from_norm`、
逐区域位移 `_region_norm_list`、`loss_ctm_disp*`、区域掩码 `_region_obj_mask`、
`final_shift_cells`、`_align_windows` —— 全部仍按原来的 `G x G` 分区。

CPU 单测（S=32 与 S=80 各一次）：
- 开/关两套模型**参数完全一致**（partition2 不新增参数，只加一个 conv 的输入通道）
- 位移输出 `[B,2]` **逐位相等**
- `xfer` `[B,dv,S,S] -> [B,2dv,S,S]`，**前 dv 通道与原划分逐位相等**（证明是纯追加）
- 区域级 `[B,25,2]` 形状不变

代价：多算一遍全图规模的区域注意力（≈ 对齐分支算力的 2 倍），端到端未实测。
注意：`ctm_partition2` 与 `ctm_fuse_src=attn` 不兼容（`AttnTransferProj` 只吃 `d_v` 通道），
配置成那样会直接报错。

## 6. 已知遗留问题（未修，需要时再动）

1. `src/misc/dist.py:warp_loader` 没把 `persistent_workers` / `prefetch_factor` /
   `worker_init_fn` 传下去，且 8 个 rank 会拿到**相同**的 worker 种子
   （同一串增强随机流 → 白丢多样性）。修法：给 DataLoader 传
   `generator=torch.Generator().manual_seed(seed + rank*1000003)`。
2. `src/solver/det_solver.py:218` 的 `config_used.json` 没有 rank 保护，
   8 个进程同时写同一文件。包一层 `if dist.is_main_process():` 即可。
3. `src/core/yaml_utils.py:load_config` 的 `cfg=dict()` 是可变默认参数，
   同一进程里建两个 `YAMLConfig` 会**共享同一份配置字典**（训练时一进程一配置，
   暂时无害，但写工具脚本时要注意）。
4. `configs/runtime.yml` 的 `gradient_accumulation_steps: 3` 是死键（全仓库无实现），
   且它与 `optimizer.yml` 的 `use_ema` / `find_unused_parameters` 取值冲突
   （后 include 覆盖前者，实际生效的是 `optimizer.yml` 的值）。
5. `multi_scale`（480..800 随机）会刷 `[obj_mask] 掩码 (92,92) → 特征图 80` 警告，
   与 CTM 的几何网格不对齐有关；要开 `sync_bn` 时必须先把它固定成 `[640]`，
   否则不同 rank 可能选到不同尺寸 → SyncBN 集合通信形状不一致 → 卡死。
