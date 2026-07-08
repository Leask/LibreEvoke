# RankStage-L P8 Runtime Smoke Report

更新时间：2026-07-05

## 结论

P8 runtime smoke passed。该 smoke 验证的是工程运行路径，不改变 promotion 结论：

```text
active_artifact = qwen4_base_nofinetune + negative_log_rank alpha=0.5 + local20
runtime_smoke_status = passed
gpu = gpu0 only
docker_image = q1-pplx-embed:st
```

远端执行记录：

```text
host = homeai
tmux_session = rankstage_l_p8_runtime_smoke_gpu0_20260705T051951Z
pane_pid = 601864
command = /home/huoju/leask/logs/rankstage_l_p8_runtime_smoke_gpu0_20260705T051951Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_p8_runtime_smoke_gpu0_20260705T051951Z.log
output_root = /home/huoju/leask/runs/rankstage-l-p8-runtime-smoke-v1/qwen4_base_a0p5_runtime_smoke_20260705T051951Z
summary = /home/huoju/leask/runs/rankstage-l-p8-runtime-smoke-v1/qwen4_base_a0p5_runtime_smoke_20260705T051951Z/runtime_smoke_summary.json
report = /home/huoju/leask/runs/rankstage-l-p8-runtime-smoke-v1/qwen4_base_a0p5_runtime_smoke_20260705T051951Z/runtime_smoke_report.md
```

## Runtime

```text
model_path = /data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-4B/snapshots/22e683669bc0f0bd69640a1354a6d0aebcfeede5
split = validation
surfaces = mix_dev_fullold, qa_heldout
sample = 16 queries per surface
top_k = 20
scored_queries = 32
scored_pairs = 640
batch_size = 8
max_length = 512
torch_dtype = bfloat16
attention = sdpa
CUDA_VISIBLE_DEVICES = 0
docker_gpu = --gpus device=0
```

The scorer used the same mounted model/cache contract as promotion:

```text
/home/huoju/leask:/home/huoju/leask
/data/public/models:/data/public/models
/data/public/models/huggingface:/data/public/models/huggingface
HF_HOME=/data/public/models/huggingface
HF_HUB_CACHE=/data/public/models/huggingface/hub
```

## Throughput

| metric | value |
|---|---:|
| model load seconds | 21.517 |
| scoring loop seconds | 33.939 |
| query throughput | 0.9429 q/s |
| pair throughput | 18.8572 pair/s |
| query latency p50 | 1.090 s |
| query latency p95 | 1.770 s |
| query latency max | 1.955 s |
| missing query text | 0 |
| missing doc-text queries | 0 |

Interpretation：当前 PyTorch causal yes/no scorer 在 top20、batch=8、bf16、sdpa 下，
steady scoring 约 `18.9 pair/s`。真实 serving 的 per-query 延迟主要取决于是否常驻模型；
冷启动包含约 `21.5s` model load，不应计入在线单请求路径。

## Fallback Contract

用 partial score rows 模拟 timeout / interrupted scoring：只给 validation 的 32 个 query 提供
local20 scores，其余 validation query 走 `missing_score_action=b800`。

| check | value |
|---|---:|
| selected rows | 1623 |
| emitted rows | 1623 |
| local20 rows | 32 |
| B800 missing-score fallback rows | 1591 |
| policy violation rows | 0 |
| contract pass | true |

这验证了 serving policy 在 score 缺失时不会 drop query，也不会改变缺失 query 的 B800
membership/order。

## Files

```text
score_summary = /home/huoju/leask/runs/rankstage-l-p8-runtime-smoke-v1/qwen4_base_a0p5_runtime_smoke_20260705T051951Z/score/qwen4_base_nofinetune_local20_runtime_top20_validation_q16_smoke.summary.json
cascade_summary = /home/huoju/leask/runs/rankstage-l-p8-runtime-smoke-v1/qwen4_base_a0p5_runtime_smoke_20260705T051951Z/cascade/qwen4_base_a0p5_runtime_smoke_20260705T051951Z_validation_top20_local20_negative_log_rank_a0p5_runtime_smoke_summary.json
```

Local config handoff:

```text
configs/rankstage-l/active-artifact.json
```

## Next

Remaining work is outside model selection:

1. If this goes into a long-running service, load the model once and run a service-level latency test;
   do not measure online latency with cold model load included.
2. Add a CI/regression hook around `configs/rankstage-l/active-artifact.json` plus the existing
   integration metric-check files if this artifact becomes a deployable package.
3. Do not restart qps/lastN training unless a new P5 local20-targeted objective is approved.
