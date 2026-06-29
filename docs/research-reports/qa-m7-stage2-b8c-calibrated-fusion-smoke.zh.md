# QA M7 Stage2 B8c Calibrated Fusion Smoke

日期：2026-06-28

## 结论

B8c 已完成。它没有启动训练，只在 B8a/B8b 生成的 B800 feature table 上做
rank/RRF/score/support 的固定 policy grid 和 heldout 选择。

结论是：B8c 没有找到可以稳健替代 always-RRF 的单一 no-training calibrated policy。

- `qa_heldout` 上有局部更优的 policy：`rrf_anchor100_2` 全量 `hit@100` 从
  RRF 的 `0.952851` 提到 `0.953198`，`loss@100` 从 `14` 降到 `8`。
- 但 `rrf_anchor100_2` 在 `qa_heldout` 的 query-hash val/test 上 `hit@100`
  不超过 RRF，因此不能作为稳健 promotion。
- `mix_dev_fullold` 上 query-hash 选择出的 `rrf_expansion_025` 全量 `hit@100`
  与 RRF 相同，为 `0.969139`，但 `loss@100` 从 `24` 增加到 `28`。
- family-heldout 里仍有 fragility：`mix_dev_fullold` fold4 选择
  `profile_1_2_1` 后 `delta@100 = -0.000576`。

因此当前 no-training baseline 仍保持：

```text
B800/B400/B200 always-RRF score order
```

B8c 的价值是证明：手写或浅层 calibrated score policy 不足以稳定超过 RRF。
下一步应进入 B8d reranker / Stage-C objective proposal，而不是继续堆手写 threshold。

## 运行信息

```text
session = ii42_qa_m7_stage2_b8c_calibrated_fusion_smoke_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b8c_calibrated_fusion_smoke_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1
finished = 2026-06-28T20:35:46+00:00
```

输入：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table.tsv.gz
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_query_split_manifest_balanced.tsv
```

输出：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_smoke_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_smoke_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_policy_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_selection.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_family_summary.tsv
```

规模：

| queries | candidate rows |
| ---: | ---: |
| 15879 | 12703200 |

## 方法

特征只使用部署时可得的 rank/RRF/score/support 字段：

- `rrf_score`
- `m6e/m7f/m7i_rank`
- per-profile `score_z`
- `profile_support_count`
- `m6e_in_top100`

不作为部署 feature 的字段：

- qrels `label`
- M6E target hit/rank
- `family_audit_only`
- query split/fold 字段

这些字段只用于 target、split、audit 和 no-harm 对照。

policy 选择方式：

- query-hash：只从 `train` 选择 policy，再报告 train/val/test/all。
- family-heldout：leave-one-fold-out，selector 只看 `not_foldX`，再报告 `foldX`。
- selection objective 是 quality-first：主要看 `hit@100/50/20`，只对 `loss@100`
  加轻微 penalty。

## 关键结果

全量对照：

| surface | policy | hit@20 | hit@50 | hit@100 | delta@100 | gain@100 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | M6E baseline | 0.892009 | 0.924250 | 0.942104 | 0.000000 | 0 | 0 |
| `qa_heldout` | RRF | 0.901543 | 0.933437 | 0.952851 | +0.010747 | 76 | 14 |
| `qa_heldout` | `rrf_anchor100_2` | 0.902063 | 0.933437 | 0.953198 | +0.011094 | 72 | 8 |
| `mix_dev_fullold` | M6E baseline | 0.931256 | 0.952028 | 0.964095 | 0.000000 | 0 | 0 |
| `mix_dev_fullold` | RRF | 0.938576 | 0.958061 | 0.969139 | +0.005045 | 75 | 24 |
| `mix_dev_fullold` | `rrf_expansion_025` | 0.938279 | 0.958061 | 0.969139 | +0.005045 | 79 | 28 |

query-hash selected policies：

| surface | selected policy | eval | delta@20 | delta@50 | delta@100 | loss@100 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `qa_heldout` | `rrf_anchor100_2` | train | +0.008878 | +0.008662 | +0.010827 | 8 |
| `qa_heldout` | `rrf_anchor100_2` | val | +0.017036 | +0.006814 | +0.008518 | 0 |
| `qa_heldout` | `rrf_anchor100_2` | test | +0.012411 | +0.015957 | +0.015957 | 0 |
| `mix_dev_fullold` | `rrf_expansion_025` | train | +0.006358 | +0.005236 | +0.005112 | 18 |
| `mix_dev_fullold` | `rrf_expansion_025` | val | +0.011450 | +0.013359 | +0.009542 | 4 |
| `mix_dev_fullold` | `rrf_expansion_025` | test | +0.007685 | +0.004803 | +0.000000 | 6 |

注意：上表是 selected policy 相对 M6E baseline 的 delta，不是相对 RRF。
和 RRF 直接比较时，`qa_heldout` 的 val/test `hit@100` 没有超过 RRF；
`mix_dev_fullold` 的 selected policy 在 all 上增加了 `loss@100`。

## 判断

不 promotion B8c policy。

保留 always-RRF 作为 no-training baseline，并进入 B8d：

1. 固定 B800 feature table 和 split manifest。
2. 设计 supervised reranker / Stage-C objective。
3. 训练前必须明确 feature allowlist、loss、split、输出路径、日志路径和验收 gate。
