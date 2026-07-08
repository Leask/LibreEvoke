# RankStage-L P12 Depth100 Sweep

更新时间：2026-07-05

## 结论

P12 的问题是：突破 local20 只重排原 top20 的上限，是否能从 B800 rank 21-100 把正例拉进
top20，从而提高最终 top20 效果。

结论是肯定的，但不能 ungated promotion：

```text
best_effect = depth100 + negative_log_rank alpha=0.25
validation ΔNDCG@20 = +0.053887
validation Δhit@20 = +0.030322
lost_hit@20 = 6
```

depth100 明显高于当前 local20 active artifact，但 full validation 出现少量 lost hit@20。
validation-only no-harm gate 已确认可行，但 test 暴露了主规则的泛化风险：固定规则
`max_promoted_original_rank >= 78` 在 validation 上 `lost_hit@20=0`，但在 test 上仍出现
1 个 lost hit@20。

预先记录的备选固定规则 `dense_mean_top20 >= 2.31069` 在 validation/test 都保持
`lost_hit@20=0`，并把 test `ΔNDCG@20` 从 local20 的 +0.036304 提升到 +0.045262。
因此当前可 package 的候选是 dense gate，而不是 max-promoted gate。

## Runs

q128/surface smoke：

```text
host = homeai
tmux_session = rankstage_l_p12_depth_sweep_gpu0_20260705T143356Z
resume_fix_session = rankstage_l_p12_depth_sweep_resume_gpu0_20260705T143356Z
run_root = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_q128_20260705T143356Z
summary = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_q128_20260705T143356Z/sweep/p12_depth_sweep_summary.json
report = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_q128_20260705T143356Z/sweep/p12_depth_sweep_report.md
```

Full validation：

```text
host = homeai
tmux_session = rankstage_l_p12_depth100_val_full_gpu0_20260705T151446Z
pane_pid = 672108
command = /home/huoju/leask/logs/rankstage_l_p12_depth100_val_full_gpu0_20260705T151446Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_p12_depth100_val_full_gpu0_20260705T151446Z.log
run_root = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z
summary = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/sweep/p12_depth_sweep_summary.json
report = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/sweep/p12_depth_sweep_report.md
```

Validation gate diagnostics：

```text
host = homeai
run_root = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/gate_diagnostics_depth100_a0p5_vs_local20_a0p5_v2_fixed
summary = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/gate_diagnostics_depth100_a0p5_vs_local20_a0p5_v2_fixed/depth100_a0p5_depth_gate_summary.json
report = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/gate_diagnostics_depth100_a0p5_vs_local20_a0p5_v2_fixed/depth100_a0p5_depth_gate_report.md
```

Test fixed-gate sweep：

```text
status = completed
host = homeai
tmux_session = rankstage_l_p12_depth100_test_full_gpu0_20260705T180121Z
command = /home/huoju/leask/logs/rankstage_l_p12_depth100_test_full_gpu0_20260705T180121Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_p12_depth100_test_full_gpu0_20260705T180121Z.log
run_root = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z
summary = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/sweep/p12_depth_sweep_summary.json
gate_summary = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/gate_diagnostics_depth100_a0p5_vs_local20_a0p5_fixed/depth100_a0p5_depth_gate_summary.json
gate_report = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/gate_diagnostics_depth100_a0p5_vs_local20_a0p5_fixed/depth100_a0p5_depth_gate_report.md
```

Dense-gate package：

```text
status = completed
host = homeai
tmux_session = rankstage_l_p12_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z
command = /home/huoju/leask/logs/rankstage_l_p12_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_p12_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z.log
output_root = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z
summary = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z/p12_depth100_dense_gate_package_summary.json
report = /home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_depth100_dense_gate_local20fallback_package_v3_20260705T201925Z/p12_depth100_dense_gate_package_report.md
```

## q128 Smoke

After enabling `--missing-doc-action low_score`, q128/surface coverage improved from 247 to 254
queries. The remaining skipped rows were 2 missing-query-text rows.

| depth | alpha | queries | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20 | ΔNDCG@10 | ΔMRR@20 |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 100 | 0.25 | 254 | +0.061196 | [+0.041519, +0.082210] | +0.023622 | 0 | +0.067282 | +0.066928 |
| 100 | 0.5 | 254 | +0.058192 | [+0.041691, +0.076054] | +0.023622 | 0 | +0.064945 | +0.063180 |
| 50 | 0.25 | 254 | +0.057819 | [+0.038485, +0.078563] | +0.015748 | 0 | +0.064435 | +0.066290 |
| 20 | 0.25 | 254 | +0.048154 | [+0.029907, +0.066803] | 0.000000 | 0 | +0.058458 | +0.061134 |

q128 gave the green light to expand validation, because depth50/depth100 improved both NDCG@20 and
hit@20 without observed hit loss.

## Full Validation

Full validation confirmed the upside and exposed the no-harm problem:

| depth | alpha | queries | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20 | ΔNDCG@10 | ΔMRR@20 |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 100 | 0.25 | 1616 | +0.053887 | [+0.045619, +0.063238] | +0.030322 | 6 | +0.058217 | +0.056747 |
| 100 | 0.5 | 1616 | +0.052941 | [+0.045384, +0.061393] | +0.030941 | 3 | +0.056421 | +0.055000 |
| 50 | 0.25 | 1616 | +0.050385 | [+0.042560, +0.059755] | +0.022277 | 4 | +0.055297 | +0.055495 |
| 50 | 0.5 | 1616 | +0.049313 | [+0.041972, +0.057592] | +0.022277 | 3 | +0.053663 | +0.053585 |
| 20 | 0.25 | 1616 | +0.037373 | [+0.030322, +0.044750] | 0.000000 | 0 | +0.044150 | +0.046271 |
| 20 | 0.5 | 1616 | +0.036832 | [+0.030332, +0.043824] | 0.000000 | 0 | +0.043154 | +0.045319 |

Data/runtime audit：

```text
input_queries = 1623
scored_queries = 1616
missing_query_text = 7
missing_doc_text_queries = 26
missing_doc_low_score_queries = 26
missing_doc_low_score_total = 78
scored_pairs_new = 161600
model_load_seconds = 22.047
scoring_loop_seconds = 7282.910
throughput = 22.189 pair/s
```

The validation result shows a real upper-bound improvement over local20:

```text
depth100 alpha=0.25 vs depth20 alpha=0.25:
  ΔNDCG@20 improvement = +0.016513
  Δhit@20 improvement = +0.030322
  cost = 6 lost_hit@20 rows

depth100 alpha=0.5 vs depth20 alpha=0.5:
  ΔNDCG@20 improvement = +0.016109
  Δhit@20 improvement = +0.030941
  cost = 3 lost_hit@20 rows
```

## Validation No-Harm Gate

Fixed baseline for gate diagnostics:

```text
candidate = depth100 alpha=0.5
fallback = local20 alpha=0.5
primary_gate = max_promoted_original_rank >= 78
```

This gate is runtime-visible: it only uses the depth100 teacher score ordering and original B800
ranks. It does not inspect labels.

| rule | coverage | selected | fallback | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20 | selected loss |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| local20 fallback | 0.00% | 0 | 1616 | +0.036832 | [+0.030332, +0.043824] | 0.000000 | 0 | 0 |
| ungated depth100 | 100.00% | 1616 | 0 | +0.052941 | [+0.045384, +0.061393] | +0.030941 | 3 | 50 |
| `max_promoted_original_rank >= 78` | 67.64% | 1093 | 523 | +0.049918 | [+0.042624, +0.058138] | +0.025371 | 0 | 22 |
| `promoted_51_100_count >= 3` | 67.08% | 1084 | 532 | +0.048548 | [+0.041216, +0.056920] | +0.023515 | 0 | 24 |
| `max_promoted_original_rank >= 87` | 50.80% | 821 | 795 | +0.047030 | [+0.039993, +0.054776] | +0.018564 | 0 | 19 |
| `dense_mean_top20 >= 2.31069` | 67.02% | 1083 | 533 | +0.046833 | [+0.039967, +0.054490] | +0.020421 | 0 | 37 |

Oracle upper bound, label-derived for diagnosis only:

```text
oracle coverage = 5.51% / 89 queries
oracle ΔNDCG@20 = +0.054302
oracle Δhit@20 = +0.032797
oracle lost_hit@20 = 0
```

Validation-stage decision：`max_promoted_original_rank >= 78` was the primary candidate before
test because it retained the most validation effect while satisfying no-harm. The test section
below supersedes this decision.

## Test Fixed-Gate Result

Test confirms the depth100 direction, but rejects the validation primary gate:

| rule | coverage | selected | fallback | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20 | lost hit@50 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| local20 fallback | 0.00% | 0 | 1574 | +0.036304 | [+0.029153, +0.042877] | 0.000000 | 0 | 0 |
| ungated depth100 | 100.00% | 1574 | 0 | +0.051662 | [+0.043064, +0.059693] | +0.023507 | 1 | 2 |
| `max_promoted_original_rank >= 78` | 66.14% | 1041 | 533 | +0.045786 | [+0.037546, +0.053904] | +0.015248 | 1 | 1 |
| `promoted_51_100_count >= 3` | 68.17% | 1073 | 501 | +0.047013 | [+0.038884, +0.055002] | +0.017154 | 1 | 1 |
| `max_promoted_original_rank >= 87` | 49.36% | 777 | 797 | +0.042878 | [+0.035154, +0.050780] | +0.011436 | 1 | 1 |
| `dense_mean_top20 >= 2.31069` | 68.11% | 1072 | 502 | +0.045262 | [+0.037450, +0.052611] | +0.015248 | 0 | 0 |

Interpretation：

1. Ungated depth100 has the strongest effect, but still violates no-harm.
2. The validation primary gate `max_promoted_original_rank >= 78` does not generalize as no-harm.
3. `dense_mean_top20 >= 2.31069` is the only pre-recorded fixed candidate that passes no-harm on
   both validation and test. It keeps about +0.009 NDCG@20 over local20 on test.
4. Do not use the test-sweep best thresholds for promotion; they are diagnostic only.

Decision：package `dense_mean_top20 >= 2.31069` as the conservative depth100 gated candidate and
run candidate-root contract/metric parity. Treat `max_promoted_original_rank >= 78` as rejected for
promotion.

## Dense-Gate Package

Final packaged policy：

```text
if dense_mean_top20 >= 2.310690551996231:
  apply depth100 alpha=0.5
else:
  fallback to local20 alpha=0.5

if score rows are missing:
  fallback to original B800 order
```

Package/eval parity：

| split | rows | depth100 | local20 fallback | missing-score B800 | ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | Δhit@20 | lost hit@20 | contract | metric parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| validation | 1623 | 1083 | 533 | 7 | +0.046631 | +0.050779 | +0.050655 | +0.020333 | 0 | pass | pass |
| test | 1579 | 1072 | 502 | 5 | +0.045119 | +0.049391 | +0.050026 | +0.015199 | 0 | pass | pass |

Contract details：

```text
validation: matched=1623/1623, missing=0, extra=0, duplicate=0, unmatched=0, violations=0
test: matched=1579/1579, missing=0, extra=0, duplicate=0, unmatched=0, violations=0
validation/test: metric_match=true, cascade_package_delta_match=true
```

Implementation notes：

1. Package v1 used B800 fallback for gated-off rows. That was not the intended in-distribution
   policy and produced only `test ΔNDCG@20 = +0.012627`.
2. Package v2 used local20 fallback but initially miscomputed `dense_mean_top20` as top100 mean
   when `rerank_depth=100`; that selected only 489 test rows for depth100.
3. Package v3 fixes runtime feature semantics: `*_top20` uses exactly the first 20 dense/BM25
   values, `*_top100` uses the first 100. v3 is the accepted package.

## Implementation Notes

P12 added:

```text
scripts/run_rankstage_l_p12_depth_sweep_gpu0.sh
scripts/score_rankstage_l_teacher.py --missing-doc-action low_score
```

`--missing-doc-action low_score` preserves a query when only a few depth100 docs lack text by
scoring available docs and assigning missing docs a very low score. The default scorer behavior
remains `skip_query`.

## Decision

1. Do not promote ungated depth100.
2. Use `depth100 alpha=0.5` with `local20 alpha=0.5` fallback for gated-off rows; B800 is only
   for missing-score rows.
3. Reject `max_promoted_original_rank >= 78` for promotion because test still has
   `lost_hit@20=1`.
4. Accepted candidate is `dense_mean_top20 >= 2.31069`: depth100 on gate-pass rows, local20 on
   gate-fail rows, B800 only for missing-score rows. Package contract and metric parity pass on
   validation/test.
