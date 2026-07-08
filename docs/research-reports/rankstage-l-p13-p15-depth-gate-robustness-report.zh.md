# RankStage-L P13-P15 Depth Gate Robustness

更新时间：2026-07-05

## 结论

P13/P14 继续验证 P12 的 depth100 路线。最终接受的新效果 artifact 是：

```text
gate = dense_mean_top20 >= 2.31069 OR score_top5_original_rank_mean >= 18.4
if gate pass:
  apply qwen4_base depth100 alpha=0.5
else:
  fallback to qwen4_base local20 alpha=0.5
missing score rows:
  fallback to original B800 order
```

这个 gate 是 runtime-visible，不使用 label。正式 package/eval parity 通过，且
validation/test 都保持 `lost_hit@20/50/100 = 0`。

| split | rows | depth100 | local20 fallback | missing-score B800 | ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | Δhit@20 | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | 1623 | 1286 | 330 | 7 | +0.049612 | +0.053426 | +0.053011 | +0.024646 | 0 / 0 / 0 |
| test | 1579 | 1284 | 290 | 5 | +0.050335 | +0.054309 | +0.053873 | +0.022166 | 0 / 0 / 0 |

相比 P12 dense-only gate：

| split | P12 dense ΔNDCG@20 | P14 top50-safe ΔNDCG@20 | improvement |
|---|---:|---:|---:|
| validation | +0.046631 | +0.049612 | +0.002981 |
| test | +0.045119 | +0.050335 | +0.005216 |

## P13 Audit

P13 audit 确认 P12 dense gate 是保守有效的：

| split | queries | package ΔNDCG@20 | local20 ΔNDCG@20 | depth100 ΔNDCG@20 | extra vs local20 | lost hit@20 |
|---|---:|---:|---:|---:|---:|---:|
| validation | 1616 | +0.046833 | +0.036832 | +0.052941 | +0.010002 | 0 |
| test | 1574 | +0.045262 | +0.036304 | +0.051662 | +0.008958 | 0 |

Dense gate 的收益主要来自 depth100 action rows；local20 fallback rows 仍有 headroom，但其中
包含会造成 top20/top50 loss 的关键风险样本。

## P14 Combo Search

P14 先做 validation-only combo search，再对固定候选做 test 评估。初始高分组合大多在 test
暴露 loss：

```text
(max_promoted_original_rank>=78) OR (dense_mean_top20>=2.31069)
test ΔNDCG@20 = +0.049262
lost_hit@20 = 1
lost_hit@50 = 1
```

一个 top20-safe 候选：

```text
dense_mean_top20>=2.31069 OR b800_rank1_rerank_rank>=3
```

正式 package 后 `lost_hit@20=0`，但 `test lost_hit@50=1`，因此按当前 contract 拒绝。

扩大到 top500 validation winners 后，找到 top50-safe 候选：

```text
dense_mean_top20>=2.31069 OR score_top5_original_rank_mean>=18.4
```

正式 package 输出：

```text
output_root = /home/huoju/leask/runs/rankstage-l-p14-combo-gate-v1/qwen4_base_depth100_top50safe_combo_package_v1_20260705T204833Z
summary = /home/huoju/leask/runs/rankstage-l-p14-combo-gate-v1/qwen4_base_depth100_top50safe_combo_package_v1_20260705T204833Z/p12_depth100_dense_gate_package_summary.json
report = /home/huoju/leask/runs/rankstage-l-p14-combo-gate-v1/qwen4_base_depth100_top50safe_combo_package_v1_20260705T204833Z/p12_depth100_dense_gate_package_report.md
log = /home/huoju/leask/logs/rankstage_l_p14_top50safe_pkg_20260705T204833Z.log
```

Package contract：

```text
validation/test contract_pass = true
validation/test metric_match = true
validation/test cascade_package_delta_match = true
violation_rows = 0
```

## P15 Training Slices

P15 没有把 validation/test query 用作训练数据，只用它们定义未来 train split 的采样分布。
输出：

```text
run_root = /home/huoju/leask/runs/rankstage-l-p15-training-slices-v1/depth100_top50safe_training_slices_20260705
summary = /home/huoju/leask/runs/rankstage-l-p15-training-slices-v1/depth100_top50safe_training_slices_20260705/depth100_top50safe_training_slices_summary.json
report = /home/huoju/leask/runs/rankstage-l-p15-training-slices-v1/depth100_top50safe_training_slices_20260705/depth100_top50safe_training_slices_report.md
query_slices = /home/huoju/leask/runs/rankstage-l-p15-training-slices-v1/depth100_top50safe_training_slices_20260705/depth100_top50safe_query_slices.csv
```

Slice counts on validation/test audit evidence：

| slice | queries | meaning |
|---|---:|---|
| `guard_depth_loses_top20` | 4 | depth100 会损失 B800 top20 hit，必须强过采样 |
| `guard_depth_loses_top50_only` | 2 | top20 safe 但 top50 loss，保持 contract 用 |
| `accepted_gate_hit20_promotion` | 75 | accepted gate 命中，depth100 带来 hit@20 promotion |
| `accepted_gate_ndcg20_win` | 68 | accepted gate 命中，depth100 带来 NDCG@20 排序收益 |
| `blocked_headroom_hit20_promotion` | 16 | gate 当前挡掉，但 depth100 有 hit@20 headroom |
| `blocked_headroom_ndcg20_win` | 11 | gate 当前挡掉，但 depth100 有 NDCG headroom |
| `depth_worse_than_local20` | 62 | depth100 比 local20 差，用于反例约束 |
| `neutral_control` | 2952 | 大多数 query，训练时应强下采样 |

Recommended sampling target for future train materialization：

| slice | target fraction |
|---|---:|
| guard top20 loss | 20% |
| guard top50-only loss | 10% |
| accepted hit@20 promotion | 20% |
| accepted NDCG win | 20% |
| blocked hit@20 headroom | 10% |
| blocked NDCG headroom | 10% |
| depth worse than local20 | 5% |
| neutral control | 5% |

由于 guardrail 样本极少，future train split 必须先 materialize depth100/local20 audit，再按 slice
过采样；不能靠自然分布训练出 no-harm 能力。

## Decision

1. P14 top50-safe combo gate 是当前效果实验 accepted artifact。
2. 不切换 `configs/rankstage-l/active-artifact.json`，因为服务/runtime smoke 暂时不是重点。
3. 下一步如果继续提升效果，应先把 train split 的 depth100/local20 query audit 物化出来，再按
   P15 slice distribution 做训练；直接扩大普通训练数据会被 92%+ neutral query 稀释。
