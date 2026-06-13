# M200 Stage-A Training Configuration

版本：2026-06-12

本文记录 m200 系列 Stage-A 预训练当前可叠加使用的训练性能参数。目标是给后续从头预训练、smoke、benchmark 和复现实验一个统一配置入口。

当前推荐正式训练组合：

```bash
--precision bf16 --torch-compile --torch-compile-mode reduce-overhead --adamw-fused
```

对应 runner 环境变量：

```bash
PRECISION=bf16
TORCH_COMPILE=1
TORCH_COMPILE_BACKEND=inductor
TORCH_COMPILE_MODE=reduce-overhead
TORCH_COMPILE_FULLGRAPH=0
ADAMW_FUSED=1
SKIP_CHECKPOINT_SAVE=0
```

## 1. 适用脚本

训练脚本：

```text
scripts/research_sae_m130_bm25sae_stage_a_pretrain.py
```

M200 smoke runner：

```text
/home/huoju/leask/runs/m200/stagea-smoke-from-scratch-v1/run_stagea_smoke.sh
```

基础 smoke env：

```text
/home/huoju/leask/runs/m200/stagea-smoke-from-scratch-v1/stagea_smoke.env
```

运行约束：

- Python 训练必须通过 Docker 运行，不在 host 上直接运行 Python。
- 长时间训练、benchmark、预计算任务用 detached tmux session。
- 正式训练不要启用 `SKIP_CHECKPOINT_SAVE=1`。
- 新 run 必须使用新的 `RUN_NAME`、`SESSION_NAME`、`OUTPUT_DIR`、`LOG_PATH`，不要覆盖已有 Stage-A 输出目录。

## 2. 参数说明

### 2.1 Precision

CLI：

```bash
--precision fp32
--precision bf16
--precision fp16
```

Runner env：

```bash
PRECISION=bf16
```

含义：

- `fp32`：原始训练路径，数值风险最低，但当前 CUDA 环境下吞吐较低。
- `bf16`：启用 AMP autocast，当前 m200 系列默认推荐。
- `fp16`：脚本支持，但 Stage-A 当前没有作为默认推荐；需要单独 smoke 和 loss 曲线确认。

当前结论：

- `bf16` 是低风险性能收益，500-step benchmark 相比 fp32 eager 有约 +12% 吞吐提升。
- 正式 m200 Stage-A 从头训练默认使用 `bf16`。

### 2.2 torch.compile

CLI：

```bash
--torch-compile
--torch-compile-backend inductor
--torch-compile-mode reduce-overhead
```

Runner env：

```bash
TORCH_COMPILE=1
TORCH_COMPILE_BACKEND=inductor
TORCH_COMPILE_MODE=reduce-overhead
TORCH_COMPILE_FULLGRAPH=0
```

含义：

- `--torch-compile` 启用 PyTorch compile。
- `--torch-compile-backend` 默认 `inductor`。
- `--torch-compile-mode` 可选 `default`、`reduce-overhead`、`max-autotune`。
- `--torch-compile-fullgraph` 只用于调试；正式训练默认不要启用。

当前实现：

- 当 `dynamic_k=False` 且 `feature_k=96` 时，compile 路径使用固定 k wrapper。
- 固定 k wrapper 使用常量 `topk(96)`，绕开 diffsae 动态 k hard top-k 的 `Tensor.item()` graph break。
- main Stage-A tensor loss 已进入 compiled module，覆盖 input normalize、SAE forward、dense/sparse scores、neighborhood KL/MSE、reconstruction、cosine、activation L1、fanout 和 main loss aggregation。
- coverage、candidate eval、event logging、checkpoint 条件分支仍保持 eager。

当前结论：

- 只 compile SAE forward 的端到端收益很小。
- main loss 进入 compile 后，2000-step bf16 benchmark 端到端约 +4.2%。
- compile 有启动成本，短 smoke 的总时间不代表正式训练吞吐。

### 2.3 Fused AdamW

CLI：

```bash
--adamw-fused
```

Runner env：

```bash
ADAMW_FUSED=1
```

含义：

- 使用 `torch.optim.AdamW(..., fused=True)`。
- 仅支持 CUDA；脚本会在非 CUDA 设备上拒绝 `--adamw-fused`。

当前结论：

- fused AdamW 可以和 bf16、torch.compile 叠加。
- 2000-step bf16 eager 下约 +5.3%。
- 2000-step bf16 compile 下约 +8.4%。
- 当前最佳组合 `bf16 + main-loss compile + fused AdamW` 相比 bf16 eager non-fused 约 +13.0%。

### 2.4 Checkpoint Save

CLI：

```bash
--skip-checkpoint-save
```

Runner env：

```bash
SKIP_CHECKPOINT_SAVE=1
```

含义：

- benchmark-only 开关。
- 训练仍写 events/summary，但不保存 checkpoint tensor。

正式训练要求：

```bash
SKIP_CHECKPOINT_SAVE=0
```

注意：

- `--skip-checkpoint-save` 不得用于正式 Stage-A 训练。
- fused AdamW 路径已经做过 checkpoint-save smoke，能正常写出 `bm25sae_stagea_best.pt` 和 `bm25sae_stagea_latest.pt`。

## 3. 推荐配置

### 3.1 正式 m200 系列 Stage-A 训练

推荐 CLI 组合：

```bash
--precision bf16 \
--torch-compile \
--torch-compile-backend inductor \
--torch-compile-mode reduce-overhead \
--adamw-fused
```

推荐 env：

```bash
PRECISION=bf16
TORCH_COMPILE=1
TORCH_COMPILE_BACKEND=inductor
TORCH_COMPILE_MODE=reduce-overhead
TORCH_COMPILE_FULLGRAPH=0
ADAMW_FUSED=1
SKIP_CHECKPOINT_SAVE=0
```

适用场景：

- m200 系列 Stage-A CUDA 训练。
- `dynamic_k=False`。
- `FEATURE_K=96`。
- 从头 Stage-A 预训练。

### 3.2 快速 smoke

推荐先用少量 step 验证数据、Docker、checkpoint 写入和日志路径：

```bash
PRECISION=bf16
TORCH_COMPILE=0
ADAMW_FUSED=1
SKIP_CHECKPOINT_SAVE=0
MAX_STEPS=1
```

说明：

- smoke 优先验证训练能跑通和 checkpoint 能保存。
- smoke 不建议一开始打开 compile，因为 compile 启动成本会掩盖真实问题。
- smoke 通过后再打开 `TORCH_COMPILE=1` 做短 benchmark。

### 3.3 性能 benchmark

推荐 benchmark env：

```bash
PRECISION=bf16
TORCH_COMPILE=1
TORCH_COMPILE_BACKEND=inductor
TORCH_COMPILE_MODE=reduce-overhead
TORCH_COMPILE_FULLGRAPH=0
ADAMW_FUSED=1
SKIP_CHECKPOINT_SAVE=1
MAX_STEPS=2000
```

说明：

- `SKIP_CHECKPOINT_SAVE=1` 只用于隔离训练 step 吞吐。
- 候选 eval 可以先关掉，避免把 eval/corpus IO 混入训练性能。
- 2000 step 比 50 step/500 step 更能摊平 compile warmup。

## 4. Runner 使用方式

复制一份 env，不要直接改已有实验配置：

```bash
cp /home/huoju/leask/runs/m200/stagea-smoke-from-scratch-v1/stagea_smoke.env \
  /home/huoju/leask/runs/m200/stagea-smoke-from-scratch-v1/stagea_train_bf16_compile_fused.env
```

编辑新 env，至少更新：

```bash
RUN_NAME=bm25sae-m200-pplx16384k96-stagea-train-bf16-compile-fused-v1
SESSION_NAME=bm25sae_m200_stagea_train_bf16_compile_fused_v1
OUTPUT_DIR=/home/huoju/leask/runs/m200/stagea-train-bf16-compile-fused-v1
LOG_PATH=/home/huoju/leask/logs/bm25sae_m200_stagea_train_bf16_compile_fused_v1.log

PRECISION=bf16
TORCH_COMPILE=1
TORCH_COMPILE_BACKEND=inductor
TORCH_COMPILE_MODE=reduce-overhead
TORCH_COMPILE_FULLGRAPH=0
ADAMW_FUSED=1
SKIP_CHECKPOINT_SAVE=0
```

用 detached tmux 启动：

```bash
tmux new-session -d -s m200_stagea_train_bf16_compile_fused_v1 \
  /home/huoju/leask/runs/m200/stagea-smoke-from-scratch-v1/run_stagea_smoke.sh \
  /home/huoju/leask/runs/m200/stagea-smoke-from-scratch-v1/stagea_train_bf16_compile_fused.env
```

查看日志：

```bash
tail -f /home/huoju/leask/logs/bm25sae_m200_stagea_train_bf16_compile_fused_v1.log
```

## 5. 当前性能依据

2000-step bf16 benchmark：

| 配置 | Seconds | Steps/s | Examples/s | 结论 |
|---|---:|---:|---:|---|
| bf16 eager | 187.2046 | 10.6835 | 4102.5 | baseline |
| bf16 eager + fused AdamW | 177.7198 | 11.2537 | 4321.4 | +5.3% |
| bf16 compile | 179.5975 | 11.1360 | 4276.2 | +4.2% |
| bf16 compile + fused AdamW | 165.7457 | 12.0667 | 4633.6 | 最佳，+13.0% vs bf16 eager |

性能报告：

```text
/home/huoju/leask/runs/m200/stagea-perf-v1/m200_stagea_training_perf_report.md
```

相关日志：

```text
/home/huoju/leask/logs/bm25sae_m200_stagea_perf_bench_loss_*_v1.log
/home/huoju/leask/logs/bm25sae_m200_stagea_perf_bench_fused_*_v1.log
```

## 6. 验收清单

正式训练前检查：

- `OUTPUT_DIR` 不存在，runner 会拒绝覆盖已有目录。
- `SESSION_NAME` 没有同名 Docker container。
- `SKIP_CHECKPOINT_SAVE=0`。
- `PRECISION=bf16`。
- `ADAMW_FUSED=1` 只在 CUDA 训练环境中使用。
- 若启用 compile，`TORCH_COMPILE_FULLGRAPH=0`。
- 若本地 candidate eval corpus 不完整，先留空 `CANDIDATE_EVAL_ROOT`，不要让 symlink 缺失阻塞 smoke。

训练开始后检查：

- 日志里记录 `precision=bf16`。
- summary/events 里记录 `torch_compile=true` 和 `adamw_fused=true`。
- compile 日志没有 `Tensor.item()` graph break。
- checkpoint 文件按计划写出。

## 7. 不推荐配置

不推荐正式训练：

```bash
--precision fp32
```

原因：作为对照保留，但当前 CUDA 环境下吞吐明显低于 bf16。

不推荐正式训练：

```bash
--skip-checkpoint-save
```

原因：只适合 benchmark，正式训练会丢失 checkpoint tensor。

不推荐默认使用：

```bash
--torch-compile-fullgraph
```

原因：适合调试 graph capture 边界，正式训练默认不需要，并且更容易因为日志、eval 或 Python 分支导致失败。

暂不作为默认：

```bash
--precision fp16
```

原因：脚本支持，但当前推荐路径和 benchmark 证据集中在 bf16。
