# RankStage-L P10 Q1 OOD Gate Diagnostics

更新时间：2026-07-05

## 结论

P9 的 `q1_gate_dev q1024/surface` 抽样是 scorer 按 stable bucket 排序后截断得到的，
去重后全部落在 train bucket。因此 q1024 可以作为 gate feature discovery 样本，但不能
作为 train/validation/test 泛化验证。

本轮补跑了 `q1_gate_dev` 的 full validation/test split，并把 q1024 上筛出的固定 gate
规则原样套到 holdout 上验证。结果显示：

```text
best_fixed_gate = dense_mean_top20 >= 0.202536
feature_type = runtime-visible candidate dense score aggregate
policy = if gate true, apply qwen4_base_a0p5 local20 rerank; else fallback to original Q1 order
```

`dense_mean_top20 >= 0.202536` 在 validation/test 都复现，覆盖约 1/3 query，且 selected
loss 为 0：

| split | dedup queries | coverage | gated ΔNDCG@20 | selected mean ΔNDCG@20 | selected win/loss |
|---|---:|---:|---:|---:|---:|
| validation | 729 | 34.57% | +0.022822 | +0.066021 | 48 / 0 |
| test | 693 | 33.33% | +0.021221 | +0.063664 | 45 / 0 |

这比 ungated OOD rerank 更适合部署方向：牺牲覆盖率，保留主要 Quora headroom 收益，同时
避免 already-good rows 的明显扰动。

## Runs

远端执行：

```text
host = homeai
tmux_session = rankstage_l_ood_q1_gate_dev_holdout_gpu0_20260705T130411Z
pane_pid = 649941
command = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_dev_holdout_gpu0_20260705T130411Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_dev_holdout_gpu0_20260705T130411Z.log
```

Validation run：

```text
run_root = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_validation_full_20260705T130411Z
summary = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_validation_full_20260705T130411Z/q1_ood_summary.json
gate_report = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_validation_full_20260705T130411Z/gate_diagnostics_v1/qwen4_base_a0p5_q1_gate_dev_validation_fixed_gate_diag_report.md
```

Test run：

```text
run_root = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_test_full_20260705T130411Z
summary = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_test_full_20260705T130411Z/q1_ood_summary.json
gate_report = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_test_full_20260705T130411Z/gate_diagnostics_v1/qwen4_base_a0p5_q1_gate_dev_test_fixed_gate_diag_report.md
```

## Ungated Holdout

Ungated rerank 仍然是正的，但收益较小，且数据集负向仍存在：

| split | score rows | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | Δhit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| validation | 1458 | +0.012688 | [+0.006203, +0.019296] | +0.017985 | +0.028063 | 0 / 0 / 0 |
| test | 1386 | +0.007911 | [+0.001480, +0.014969] | +0.011088 | +0.017247 | 0 / 0 / 0 |

Runtime/data audit：

| split | pairs | pair/s | missing query/doc text | policy violations |
|---|---:|---:|---:|---:|
| validation | 29160 | 20.190 | 0 / 0 | 0 |
| test | 27720 | 21.146 | 0 / 0 | 0 |

## Fixed Gate Comparison

The fixed gates were selected from the q1024 discovery sample and applied unchanged to validation/test.
They are runtime-visible feature gates, not label-derived oracle gates.

| gate | validation coverage | validation ΔNDCG@20 | validation loss | test coverage | test ΔNDCG@20 | test loss |
|---|---:|---:|---:|---:|---:|---:|
| dense_mean_top20 >= 0.202536 | 34.57% | +0.022822 | 0 | 33.33% | +0.021221 | 0 |
| dense_max_top20 >= 0.553506 | 26.75% | +0.022061 | 1 | 25.11% | +0.021156 | 0 |
| dense_margin_1_2 >= 0.014663 | 35.94% | +0.023190 | 5 | 33.62% | +0.020944 | 5 |
| bm25_zero_frac_top20 >= 0.4 | 37.17% | +0.020170 | 10 | 36.94% | +0.020199 | 8 |

Decision：`dense_mean_top20 >= 0.202536` 是当前首选 OOD gate candidate。它不是最高
validation ΔNDCG@20，但 validation/test 都 selected loss 0，且 test ΔNDCG@20 与
validation 接近。

## Dataset Pattern

Validation ΔNDCG@20 by dataset：

| dataset | queries | ΔNDCG@20 |
|---|---:|---:|
| quora | 438 | +0.067742 |
| fiqa | 102 | +0.015722 |
| msmarco | 86 | 0.000000 |
| fever | 234 | -0.011281 |
| hotpotqa | 510 | -0.016896 |
| nfcorpus | 74 | -0.020536 |
| unknown | 14 | 0.000000 |

Test ΔNDCG@20 by dataset：

| dataset | queries | ΔNDCG@20 |
|---|---:|---:|
| quora | 444 | +0.059806 |
| unknown | 6 | 0.000000 |
| hotpotqa | 498 | -0.009733 |
| msmarco | 98 | -0.011619 |
| fiqa | 84 | -0.022213 |
| fever | 208 | -0.022294 |
| nfcorpus | 48 | -0.064584 |

The gate works because high dense-score cohorts capture much of the Quora-style headroom while
fallback suppresses many already-good rows.

## Next

1. Package a formal OOD gated cascade:
   `if dense_mean_top20 >= 0.202536 then qwen4_base_a0p5 local20 else original Q1 order`.
2. Evaluate the packaged output as standard candidate roots on validation/test and verify metric parity.
3. Only after packaging passes, decide whether to score full train/full gate_dev for a broader OOD claim.

Update：P11 已完成 formal package 和 metric-parity smoke，见
`docs/research-reports/rankstage-l-p11-q1-ood-gated-package-report.zh.md`。
