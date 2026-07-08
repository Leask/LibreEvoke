# RankStage-L P7 Promotion / Serving Handoff

更新时间：2026-07-05

## 结论

最终 active artifact：

```text
qwen4_base_nofinetune + negative_log_rank alpha=0.5 + local20
```

这是 calibration/base-model win，不是训练 win。`qwen4_last1_qps32` checkpoint 已被
base fullsplit cleanup 替代；serving 不再需要 qps32 training checkpoint。

## Active Artifact

```text
model_id = qwen4-base-nofinetune-local20-top20-fullsplit-a0p5
model_path = /data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-4B/snapshots/22e683669bc0f0bd69640a1354a6d0aebcfeede5
run_name = qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z
run_root = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5
serving_wrapper = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/serving_wrapper_v1
integration_smoke = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/integration_smoke_v1
```

Policy：

```text
score_original_top_k = 20
calibration_prior = negative_log_rank
calibration_alpha = 0.5
calibration_depth = 20
eval_rerank_depth = 20
missing_score_action = b800
membership_guarantee = only original B800 top20 receives non-baseline scores; ranks >20 keep B800 order
```

## Final Metrics

Serving-row 口径，包含 missing score rows 的 B800 fallback。

| split | queries | score rows | B800 fallback rows | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| validation | 1623 | 1610 | 13 | +0.036590 | [+0.030314, +0.043514] | +0.042843 | +0.045015 | 0 / 0 / 0 |
| test | 1579 | 1563 | 16 | +0.035759 | [+0.029207, +0.042407] | +0.041840 | +0.044840 | 0 / 0 / 0 |

Per-surface：

| split | surface | queries | ΔNDCG@20 |
|---|---|---:|---:|
| validation | mix_dev_fullold | 1031 | +0.031867 |
| validation | qa_heldout | 592 | +0.044817 |
| test | mix_dev_fullold | 961 | +0.032549 |
| test | qa_heldout | 618 | +0.040750 |

Previous accepted artifact comparison：

| artifact | validation ΔNDCG@20 | test ΔNDCG@20 | test mix | test qa | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---:|
| qwen06 local20 alpha=3.0 | +0.025785 | +0.024645 | +0.022903 | +0.027353 | 0 / 0 / 0 |
| qwen4 qps32 alpha=0.5 | +0.036601 | +0.035449 | +0.032418 | +0.040162 | 0 / 0 / 0 |
| qwen4 base alpha=0.5 | +0.036590 | +0.035759 | +0.032549 | +0.040750 | 0 / 0 / 0 |

## Serving Inputs

Use these complete serving rows if downstream consumes candidate rows directly:

```text
validation_candidate_rows = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/serving_wrapper_v1/validation/qwen4_base_top20_local20_a0p5_serving_validation_v1_candidate_rows.jsonl
test_candidate_rows = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/serving_wrapper_v1/test/qwen4_base_top20_local20_a0p5_serving_test_v1_candidate_rows.jsonl
```

Use these manifests if downstream needs standard candidate roots:

```text
validation_manifest = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/integration_smoke_v1/validation/manifest/rankstage_l_qwen4_base_a0p5_serving_validation_manifest.json
test_manifest = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/integration_smoke_v1/test/manifest/rankstage_l_qwen4_base_a0p5_serving_test_manifest.json
```

Metric check artifacts:

```text
validation_metric_check = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/integration_smoke_v1/validation/qwen4_base_top20_local20_a0p5_serving_validation_integration_v1_metric_check.json
test_metric_check = /home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1-fullsplit/qwen4_base_nofinetune_b800p05_bf16_20260705T025706Z/top20_local20_negative_log_rank_a0.5/integration_smoke_v1/test/qwen4_base_top20_local20_a0p5_serving_test_integration_v1_metric_check.json
```

## Promotion Audit

Integration smoke passed:

```text
validation: contract_pass=true, metric_match=true, diffs={}
test: contract_pass=true, metric_match=true, diffs={}
```

Package counts:

| split | expected rows | emitted rows | local20 rows | B800 fallback rows | missing/extra/duplicate/unmatched/violation |
|---|---:|---:|---:|---:|---:|
| validation | 1623 | 1623 | 1610 | 13 | 0 / 0 / 0 / 0 / 0 |
| test | 1579 | 1579 | 1563 | 16 | 0 / 0 / 0 / 0 / 0 |

Acceptance criteria:

```text
validation/test ΔNDCG@20 > qwen06 active
per-surface ΔNDCG@20 > qwen06 active
lost hit@20/50/100 = 0
policy_violation_count = 0
integration metric diffs = {}
complete candidate rows emitted for every expected query
```

## Runtime Contract

All model scoring and eval for this promotion were run on `ssh homeai` through Docker.

GPU scoring:

```text
docker image = q1-pplx-embed:st
gpu = --gpus device=0
CUDA_VISIBLE_DEVICES=0
torch_dtype = bfloat16
attention = sdpa
batch_size = 8
max_length = 512
HF_HOME = /data/public/models/huggingface
HF_HUB_CACHE = /data/public/models/huggingface/hub
model mount = /data/public/models:/data/public/models
hf cache mount = /data/public/models/huggingface:/data/public/models/huggingface
```

CPU-only steps:

```text
calibration
eval
policy audit
serving wrapper
integration manifest/package/eval
```

GPU1 was not used. Final remote check after the run showed GPU0/GPU1 both at `1 MiB / 0%`.

## Runtime Smoke

P8 runtime smoke passed on `homeai` with GPU0-only Docker execution:

```text
runtime_smoke_report = docs/research-reports/rankstage-l-p8-runtime-smoke-report.zh.md
remote_summary = /home/huoju/leask/runs/rankstage-l-p8-runtime-smoke-v1/qwen4_base_a0p5_runtime_smoke_20260705T051951Z/runtime_smoke_summary.json
remote_command = /home/huoju/leask/logs/rankstage_l_p8_runtime_smoke_gpu0_20260705T051951Z.command.sh
remote_log = /home/huoju/leask/logs/rankstage_l_p8_runtime_smoke_gpu0_20260705T051951Z.log
```

Top20 scoring smoke:

| sample | scored queries | scored pairs | model load | scoring loop | throughput |
|---|---:|---:|---:|---:|---:|
| validation, 16 queries/surface | 32 | 640 | 21.517s | 33.939s | 18.857 pair/s |

Per-query scoring latency in this smoke:

```text
p50 = 1.090s
p95 = 1.770s
max = 1.955s
```

Fallback simulation also passed. With only 32 validation score rows present, the wrapper emitted all
`1623` validation rows, routed `1591` missing-score rows to B800 order, and had
`policy_violation_rows=0`.

## Next Work

Deployment handoff can proceed from this artifact. Model selection is complete; the remaining work is
product/service integration:

1. Active path is recorded in `configs/rankstage-l/active-artifact.json`.
2. Latency/throughput smoke for top20 scoring passed on GPU0.
3. Missing-score / timeout fallback to B800 order passed.
4. Add a CI regression hook around the artifact config and integration metric-check files if this
   artifact becomes a deployable package.
5. Do not continue qps/lastN training scaling unless the training objective changes to a
   local20-targeted loss.
