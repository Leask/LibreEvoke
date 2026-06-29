# QA M7 Stage2 B8 Objective / Split Design

日期：2026-06-28

## 背景

Stage2 到 B7c 的结论：

- `M6E + M7F + M7I` RRF 是当前最强 no-training aggregate baseline。
- B800 是质量优先的最好 exploration pool。
- B7a family guard 是上限模拟，能减少局部 loss，但依赖 eval family label。
- B7b/B7c 的手写可泛化特征只能减少部分 loss，不能稳定复现 B7a。

因此下一步如果继续追质量，应进入 calibrated score fusion 或 supervised reranker/router，
但训练前必须先固定 objective、split 和验收标准。

## 禁止项

- 不把 qrels 派生字段作为部署 feature：
  - `labels`
  - `baseline_hit@K`
  - `candidate_hit@K`
  - `first_positive_rank`
  - `outcome@K`
- 不把 eval family label 作为部署 router feature。
- 不以 serving cost/speed 作为当前阶段主目标。
- 不启动 Stage-C training，除非下面的 objective 和 split 被明确接受。

## 候选路线

### Route A: Calibrated Score Fusion

目标：不训练深模型，只学习或搜索 profile score/rank/RRF 的组合。

候选特征：

- per-profile rank percentile: `m6e_rank`, `m7f_rank`, `m7i_rank`
- per-profile score percentile/z-score
- RRF score and RRF rank
- profile support count
- M6E anchor retention / expansion count
- profile overlap features

优点：

- 比 Stage-C 训练风险低。
- 容易做 family/surface heldout。
- 可解释，能直接对照 B7b/B7c。

风险：

- raw SAE score 跨 profile 未校准，必须先做 per-query/per-profile normalization。
- 如果只用 query-level summary，不足以重排 candidate 内部 doc。

### Route B: Supervised Pairwise/Listwise Reranker

目标：在 B800 candidate pool 内学习排序，提升 `hit@20/50/100`，同时控制 loss。

候选输入：

- B800 candidate root candidate docs。
- R1 ranking 重建的 per-doc profile rank/score features。
- RRF score/order。
- M6E anchor rank/order。

训练目标候选：

- listwise softmax over qrels positives；
- pairwise positive-vs-hard-negative margin；
- weighted loss：对 M6E baseline 已 hit@100 的 query 增加 no-harm penalty；
- multi-objective：top20/top50/top100 分层权重。

优点：

- 最有机会超过 always-RRF。
- 能利用 B800 深层 positives。

风险：

- 数据泄漏风险高，必须 split 后再看。
- 如果目标只优化 qrels top100，可能损害 top20/top50。
- 训练成本后置，但质量验证需要 GPU eval。

## Split 设计

必须至少做一种 heldout：

1. **Family-heldout split**
   - 按 family 分组，部分 family 只用于验证。
   - 用于检验 router 是否依赖 family leakage。

2. **Surface-heldout split**
   - 在一个 surface 上调参，在另一个 surface 上验证。
   - 用于检验 `qa_heldout` 与 `mix_dev_fullold` 规律不一致的问题。

3. **Query hash split**
   - 作为最低限度 sanity check。
   - 不足以证明泛化，但可用于快速调参。

推荐顺序：

```text
query-hash smoke -> family-heldout -> cross-surface
```

## 验收指标

主指标：

- `hit@20`
- `hit@50`
- `hit@100`

Guardrails：

- `loss@100` vs M6E baseline
- family-level `delta@20/50/100`
- `qa_heldout` 与 `mix_dev_fullold` 同时不退化

必须同时报告：

| policy/model | hit@20 | hit@50 | hit@100 | gain@100 | loss@100 | worst family delta@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |

## B8a/B8b 执行结果

B8a/B8b 已完成 no-training 预计算；没有启动训练。

运行信息：

```text
session = ii42_qa_m7_stage2_b8_feature_table_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b8_feature_table_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1
finished = 2026-06-28T20:11:40+00:00
```

主要产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table.tsv.gz
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table_sample.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_feature_table_schema.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_query_split_manifest.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_query_split_manifest_balanced.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_family_balanced_fold_assignment.tsv
```

Feature table 规模：

| surface | queries | candidate rows | positive labels |
| --- | ---: | ---: | ---: |
| `qa_heldout` | 5769 | 4615200 | 8777 |
| `mix_dev_fullold` | 10110 | 8088000 | 14870 |
| total | 15879 | 12703200 | 23647 |

Query-hash split：

| surface | train | val | test |
| --- | ---: | ---: | ---: |
| `qa_heldout` | 4618 | 587 | 564 |
| `mix_dev_fullold` | 8021 | 1048 | 1041 |

Balanced family fold manifest：

| surface | fold0 | fold1 | fold2 | fold3 | fold4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | 2244 | 1936 | 595 | 559 | 435 |
| `mix_dev_fullold` | 2662 | 2221 | 1747 | 1744 | 1736 |

注意：

- `b8_candidate_feature_table.tsv.gz` 包含 qrels label 和 M6E target 字段；
  这些是 target/audit columns，不是部署 feature。
- `family_audit_only` 只用于 split/audit，不应作为 router feature。
- `b8_query_split_manifest_balanced.tsv` 是后续 family-heldout 的推荐 manifest；
  原始 hash family fold 只保留作参考。
- `qa_heldout` family 数少且 family 大小不均，balanced fold 仍不完全均衡；这是
  family-heldout 的真实约束。

## B8c 执行结果

B8c 已完成 no-training calibrated fusion smoke；没有启动训练。

运行信息：

```text
session = ii42_qa_m7_stage2_b8c_calibrated_fusion_smoke_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b8c_calibrated_fusion_smoke_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1
finished = 2026-06-28T20:35:46+00:00
```

详细报告：

```text
docs/research-reports/qa-m7-stage2-b8c-calibrated-fusion-smoke.zh.md
```

全量关键结果：

| surface | policy | hit@20 | hit@50 | hit@100 | delta@100 | gain@100 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | RRF | 0.901543 | 0.933437 | 0.952851 | +0.010747 | 76 | 14 |
| `qa_heldout` | `rrf_anchor100_2` | 0.902063 | 0.933437 | 0.953198 | +0.011094 | 72 | 8 |
| `mix_dev_fullold` | RRF | 0.938576 | 0.958061 | 0.969139 | +0.005045 | 75 | 24 |
| `mix_dev_fullold` | `rrf_expansion_025` | 0.938279 | 0.958061 | 0.969139 | +0.005045 | 79 | 28 |

判断：

- `qa_heldout` 有局部改进，但 query-hash val/test 的 `hit@100` 不超过 RRF。
- `mix_dev_fullold` 没有稳定替代 RRF 的 calibrated policy。
- family-heldout 仍有 fragility，不能 promotion B8c policy。

因此 always-RRF 仍是当前 no-training baseline。

## B8d proposal

B8d reranker / Stage-C 训练提案已写入：

```text
docs/research-reports/qa-m7-stage2-b8d-reranker-training-proposal.zh.md
```

当前状态：

- proposal 已完成；
- B8d1 轻量 pairwise linear supervised ranker smoke 已完成；
- B8d1 未通过 RRF-relative gate，不 promotion；
- B9 mechanism / error transition audit 已完成，确认 shallow rank/score/support
  feature blend 只造成少量边界扰动，不足以利用 B800 headroom；
- 下一步若继续追质量，应做 B10a richer evidence feature audit，而不是继续调
  线性 feature blend 或直接上深 Stage-C。

B8d1 结果报告：

```text
docs/research-reports/qa-m7-stage2-b8d-supervised-ranker-smoke.zh.md
```

B9 结果报告：

```text
docs/research-reports/qa-m7-stage2-b9-transition-audit.zh.md
```

Stage2 总结与下一步计划：

```text
docs/research-reports/qa-m7-stage2-summary-next-plan.zh.md
```
