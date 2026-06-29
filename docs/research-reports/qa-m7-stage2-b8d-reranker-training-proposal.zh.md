# QA M7 Stage2 B8d Reranker Training Proposal

日期：2026-06-28

## 背景

B8c no-training calibrated fusion smoke 已完成，但没有找到能稳健替代 always-RRF
的单一 policy。当前结论：

- always-RRF 仍是最强 no-training baseline。
- `qa_heldout` 存在可解释的 M6E-retention 改善信号，但 val/test 不足以 promotion。
- `mix_dev_fullold` 没有稳定超过 RRF 的 calibrated policy。
- 手写 feature threshold 和浅层 score grid 的质量上限已经接近。

因此下一步如果继续追求质量，应进入 supervised reranker / Stage-C objective。
本文件只定义 proposal；尚未启动训练。

## 目标

在 B800 candidate pool 内学习一个 reranker，使新增 coverage 能进入 top20/top50/top100。

主目标：

```text
同时提高 qa_heldout 与 mix_dev_fullold 的 hit@20 / hit@50 / hit@100
```

质量优先，不把速度/成本作为当前 gate。

## 输入

固定使用 B8a/B8b 产物：

```text
feature table =
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table.tsv.gz

split manifest =
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_query_split_manifest_balanced.tsv
```

参考 baseline：

```text
B8c output =
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1
```

## Feature Allowlist

允许作为模型输入：

- `candidate_order_rank`
- `rrf_rank`
- `rrf_score`
- `best_profile_score_raw`
- `profile_support_count`
- `best_rank_profile`
- `best_rank`
- `best_score_z_profile`
- `m6e_rank_minus_best_rank`
- `m6e_in_top100`
- `rrf_in_top20`
- `rrf_in_top50`
- `rrf_in_top100`
- `m6e_rank`
- `m6e_rank_pct`
- `m6e_reciprocal_rank`
- `m6e_score`
- `m6e_score_z`
- `m6e_in_top20`
- `m7f_rank`
- `m7f_rank_pct`
- `m7f_reciprocal_rank`
- `m7f_score`
- `m7f_score_z`
- `m7f_in_top20`
- `m7f_in_top100`
- `m7i_rank`
- `m7i_rank_pct`
- `m7i_reciprocal_rank`
- `m7i_score`
- `m7i_score_z`
- `m7i_in_top20`
- `m7i_in_top100`

禁止作为模型输入：

- `label`
- `query_m6e_first_positive_rank_target`
- `query_m6e_hit@20_target`
- `query_m6e_hit@50_target`
- `query_m6e_hit@100_target`
- `family_audit_only`
- `query_hash_*`
- `family_hash_fold5`
- `family_balanced_fold*`
- `surface_holdout_group`

这些禁止字段只用于 target、split、audit 和 no-harm 对照。

## 训练路线

推荐分两步，先低风险再深模型：

### B8d1: Supervised Linear / GBDT Reranker

目的：确认 feature table 的 supervised signal 是否能稳定超过 RRF。

候选模型：

- logistic regression / linear ranker；
- gradient boosted tree ranker；
- pairwise hard-negative classifier。

输入粒度：candidate-level row。

排序分数：模型输出 score，按 score desc 重排 B800 candidates。

优点：

- 训练成本低。
- 容易做 feature importance 和 leakage audit。
- 如果连浅模型都不能稳定超过 RRF，不应马上上重型 Stage-C。

### B8d2: Pairwise/Listwise Stage-C Reranker

只有 B8d1 显示 supervised signal 明显后再做。

候选 objective：

- pairwise positive vs hard negative margin；
- listwise softmax over positives in B800；
- weighted topK objective：top20/top50/top100 分层权重；
- no-harm auxiliary penalty：对 M6E 已 hit@100 query 的 loss 增加 penalty。

## Split / Eval

必须同时报告三类 heldout：

1. Query-hash train/val/test
   - 用 train 训练；
   - 用 val 选 checkpoint / hyperparameter；
   - test 只用于最终报告。

2. Balanced family fold
   - leave-one-fold-out；
   - 不允许用 `family_audit_only` 作为输入 feature；
   - 报告每个 fold 的 delta/gain/loss。

3. Cross-surface
   - 在 `qa_heldout` 调参，验证 `mix_dev_fullold`；
   - 在 `mix_dev_fullold` 调参，验证 `qa_heldout`；
   - 用于判断 policy 是否只是 surface-specific overfit。

## Gate

Promotion gate 相对 always-RRF，而不是只相对 M6E。

必须同时满足：

- `qa_heldout` test `hit@100` > RRF；
- `mix_dev_fullold` test `hit@100` > RRF；
- 两个 surface 的 test `hit@20` 不低于 RRF；
- 两个 surface 的 test `loss@100` 不高于 RRF，除非 `hit@20/50/100` 有明确净收益；
- family-heldout 不出现新的大幅稳定退化 family。

必须报告：

| surface | split | model | hit@20 | hit@50 | hit@100 | delta vs RRF@100 | gain vs M6E@100 | loss vs M6E@100 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |

并额外报告最差 family：

| surface | split/fold | family | queries | delta vs RRF@100 | gain@100 | loss@100 |
| --- | --- | --- | ---: | ---: | ---: | ---: |

## 建议的下一步

先做 B8d1，而不是直接上深 Stage-C：

1. 写 `scripts/research_sae_qa_m7_b8d_supervised_ranker_smoke.py`。
2. 只训练轻量 supervised ranker，输出模型权重和 feature importance。
3. 用同一个 evaluator 对 RRF、B8c selected policy、B8d1 model 做并排对照。
4. 如果 B8d1 无法在 query-hash test 与 family-heldout 同时超过 RRF，则暂停训练路线，
   回到机制诊断。

建议远端命名：

```text
session = ii42_qa_m7_stage2_b8d_supervised_ranker_smoke_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b8d_supervised_ranker_smoke_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1
```

## 执行状态更新

B8d1 pairwise linear supervised ranker smoke 已按本 proposal 执行完成：

```text
session = ii42_qa_m7_stage2_b8d_supervised_ranker_smoke_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b8d_supervised_ranker_smoke_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1
finished = 2026-06-28T22:01:09+00:00
```

结果报告：

```text
docs/research-reports/qa-m7-stage2-b8d-supervised-ranker-smoke.zh.md
```

执行结论：

- B8d1 没有通过 RRF-relative promotion gate。
- always-RRF 继续作为当前 no-training baseline。
- B9 mechanism / error transition audit 已完成，确认浅层 rank/score/support
  feature blend 不足以利用 B800 headroom。
- 下一步建议做 B10a richer evidence feature audit，再决定是否需要更强 Stage-C。
