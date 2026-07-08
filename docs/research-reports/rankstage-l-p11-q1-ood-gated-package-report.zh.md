# RankStage-L P11 Q1 OOD Gated Package

更新时间：2026-07-05

## 结论

P10 选出的 OOD gate 已被 package 成标准 candidate roots，并通过 validation/test
metric-parity smoke：

```text
gate = dense_mean_top20 >= 0.202536
if gate true:
  apply qwen4_base_nofinetune + negative_log_rank alpha=0.5 + local20
else:
  fallback to original Q1 candidate order
```

Packaged result 与 gated cascade summary 完全一致，candidate-root manifest eval 也与
package summary 完全一致。因此这个 OOD gated candidate 可以作为下一步服务集成候选；但它
不改变当前 in-distribution active artifact。

| split | rows | local20 rows | gate fallback rows | ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | contract | metric parity |
|---|---:|---:|---:|---:|---:|---:|---|---|
| validation | 1458 | 504 | 954 | +0.022822 | +0.029927 | +0.036927 | pass | pass |
| test | 1386 | 462 | 924 | +0.021221 | +0.027735 | +0.032063 | pass | pass |

## Runs

Successful package run：

```text
host = homeai
tmux_session = rankstage_l_ood_q1_gate_package_gpu0_20260705T140832Z
pane_pid = 655503
command = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_package_gpu0_20260705T140832Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_package_gpu0_20260705T140832Z.log
run_root = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z
summary = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/q1_ood_gated_package_summary.json
report = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/q1_ood_gated_package_report.md
```

Validation artifacts：

```text
cascade_summary = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/validation/gated_cascade/qwen4_base_a0p5_q1_gate_dev_validation_dense_mean_top20_gated_v1_summary.json
candidate_roots = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/validation/candidate_roots
manifest = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/validation/manifest/rankstage_l_q1_ood_gated_validation_manifest.json
metric_check = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/validation/qwen4_base_a0p5_q1_gate_dev_validation_dense_mean_top20_gated_v1_metric_check.json
```

Test artifacts：

```text
cascade_summary = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/test/gated_cascade/qwen4_base_a0p5_q1_gate_dev_test_dense_mean_top20_gated_v1_summary.json
candidate_roots = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/test/candidate_roots
manifest = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/test/manifest/rankstage_l_q1_ood_gated_test_manifest.json
metric_check = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/test/qwen4_base_a0p5_q1_gate_dev_test_dense_mean_top20_gated_v1_metric_check.json
```

## Contract

Package smoke checks：

| split | expected | matched | missing | extra | duplicate | unmatched | violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| validation | 1458 | 1458 | 0 | 0 | 0 | 0 | 0 |
| test | 1386 | 1386 | 0 | 0 | 0 | 0 | 0 |

Metric checks：

```text
validation: contract_pass=true, metric_match=true, cascade_package_delta_match=true
test: contract_pass=true, metric_match=true, cascade_package_delta_match=true
```

Implementation note：first package attempt
`rankstage_l_ood_q1_gate_package_gpu0_20260705T140743Z` failed because serving rows did not carry
an explicit `surface`; Q1 text/pplx query IDs overlap, so the package step could not infer a unique
surface. The fix writes both top-level `surface` and `rankstage_l_cascade.surface` in
`scripts/apply_rankstage_l_local20_cascade.py`.

## Next

1. Add a service/runtime switch for OOD Q1 routes:
   `dense_mean_top20 >= 0.202536 ? gated local20 : original order`.
2. Run a small runtime smoke on the packaged candidate roots to confirm text loading and fallback behavior.
3. Keep the current in-distribution active artifact unchanged until an explicit multi-route serving config is accepted.
