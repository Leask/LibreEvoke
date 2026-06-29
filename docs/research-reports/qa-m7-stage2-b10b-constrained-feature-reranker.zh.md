# QA M7 Stage2 B10b Constrained Feature Reranker Smoke

日期：2026-06-29

## 结论

B10b 全量已完成。它没有训练或修改任何 checkpoint；只在 B10a 产出的 B9
headroom candidate features 上训练轻量 pairwise linear feature reranker，并用
query-hash split、family fold 和 B8 all-query oracle-gated impact 做诊断。

结论：

1. B10b 作为诊断实验通过：B800 headroom 里确实能取回相当多 RRF miss positives。
2. B10b 作为 promotion 实验不通过：train-selected policy 退化为
   `feature_lexical_query_coverage`，监督 pairwise/listwise 模型没有超过这个单特征。
3. `lexical_query_coverage` 在 headroom 内很强，但它依赖 B10a 的 label-derived
   headroom 范围；不能把 oracle-gated all-query 结果当作可部署 no-harm 证据。
4. 下一步不应启动重型 Stage-C；应先做 B10c control-set/no-harm 审计，把同样的
   B10a evidence features 扩展到 RRF-hit control queries，验证 lexical/evidence
   rerank 是否会伤害已有 RRF top100 hits。

## 运行信息

```text
session = ii42_qa_m7_stage2_b10b_constrained_feature_reranker_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b10b_constrained_feature_reranker_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1
started = 2026-06-29T06:00:47+00:00
finished = 2026-06-29T06:03:24+00:00
```

输入：

```text
B10a feature table =
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_headroom_candidate_features.tsv.gz

B8 all-query feature table =
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table.tsv.gz
```

输出：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_constrained_reranker_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_constrained_reranker_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_constrained_reranker_policy_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_constrained_reranker_selection.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_constrained_reranker_family_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_constrained_reranker_model_weights.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_oracle_allquery_impact.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_constrained_reranker_examples.jsonl
```

## Scope

| item | value |
| --- | ---: |
| headroom queries | 385 |
| candidate rows | 308,000 |
| train / val / test queries | 310 / 43 / 32 |
| `qa_heldout` queries | 186 |
| `mix_dev_fullold` queries | 199 |

模型：

| model family | feature set | pair updates |
| --- | --- | ---: |
| `global_full_pairwise` | RRF + lexical + atom/evidence | 146,304 |
| `global_evidence_pairwise` | lexical + atom/evidence | 146,304 |
| `qa_heldout_*_pairwise` | surface-specific | 64,512 |
| `mix_dev_fullold_*_pairwise` | surface-specific | 81,792 |

## 方法

训练：

- 只使用 query-hash `train`。
- pairwise positive vs hard negatives。
- hard negatives 来自 top RRF false docs、top lexical/evidence false docs、top
  best-profile-score false docs。
- 训练 global、surface-specific、full-feature、evidence-only 四类轻量线性 ranker。

评估：

- B10a headroom 内报告 hit@20/hit@50/hit@100、gain/loss vs RRF。
- policy 选择只看 train，再报 train/val/test/all。
- family fold 用 leave-one-fold-out。
- 额外做 B8 all-query oracle-gated impact：headroom queries 用 train-selected policy，
  非 headroom queries 保持 RRF。

注意：oracle gate 使用 B9/B10a 的 label-derived headroom 集合，因此只能作为上界诊断。

## 关键结果

### Train-selected policy

两个 surface 的 train-selected policy 都是 `feature_lexical_query_coverage`。

| surface | eval | hit@20 | hit@50 | hit@100 | gain@100 vs RRF | loss@100 vs RRF |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | train | 0.311688 | 0.461039 | 0.584416 | 90 | 0 |
| `mix_dev_fullold` | val | 0.423077 | 0.576923 | 0.692308 | 18 | 0 |
| `mix_dev_fullold` | test | 0.368421 | 0.473684 | 0.526316 | 10 | 0 |
| `mix_dev_fullold` | all | 0.331658 | 0.477387 | 0.592965 | 118 | 0 |
| `qa_heldout` | train | 0.121795 | 0.211538 | 0.307692 | 48 | 0 |
| `qa_heldout` | val | 0.235294 | 0.352941 | 0.529412 | 9 | 0 |
| `qa_heldout` | test | 0.000000 | 0.230769 | 0.230769 | 3 | 0 |
| `qa_heldout` | all | 0.123656 | 0.225806 | 0.322581 | 60 | 0 |

解释：

- headroom 内 RRF top100 hit 是 0，因此 loss vs RRF 机械为 0。
- `mix_dev_fullold` 的 lexical coverage 可取回 118/199 个 headroom top100。
- `qa_heldout` 更难，只取回 60/186 个 headroom top100，且 test top20 为 0。

### Supervised pairwise model comparison

监督模型没有超过 lexical coverage。

| surface | best supervised policy | hit@20 | hit@50 | hit@100 |
| --- | --- | ---: | ---: | ---: |
| `mix_dev_fullold` | `mix_dev_fullold_full_pairwise_rrf_blend_0p01` | 0.135678 | 0.261307 | 0.376884 |
| `qa_heldout` | `global_full_pairwise_rrf_blend_0p01` | 0.026882 | 0.096774 | 0.198925 |

对比：

| surface | `feature_lexical_query_coverage` hit@100 | best supervised hit@100 |
| --- | ---: | ---: |
| `mix_dev_fullold` | 0.592965 | 0.376884 |
| `qa_heldout` | 0.322581 | 0.198925 |

这说明当前线性 pairwise/listwise 形式没有学到比 lexical coverage 更稳的组合规则。
Atom contribution-shape 特征仍有机制价值，但不能由这个轻量模型直接 promotion。

### Oracle-gated all-query upper bound

把 B10b train-selected policy 只应用到 B9/B10a headroom queries，其他 B8 queries
保持 RRF，可得到如下 all-query 上界：

| surface | gated headroom queries | RRF hit@100 | oracle-gated hit@100 | delta@100 | gain@100 | loss@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | 186 | 0.952851 | 0.963252 | +0.010400 | 60 | 0 |
| `mix_dev_fullold` | 199 | 0.969139 | 0.980811 | +0.011672 | 118 | 0 |

这不是可部署策略，因为 gate 本身知道哪些 query 是 RRF miss 但 B800 有 positive。
它的价值是量化“如果能找到 leakage-safe gate”，理论上还有约 +1.0pp 到 +1.2pp
top100 可取回。

### Family 结果

`feature_lexical_query_coverage` 在部分 family 上非常强：

| surface | family | queries | hit@20 | hit@50 | hit@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | `beir_qa_fact:fever` | 18 | 0.500000 | 0.722222 | 0.888889 |
| `mix_dev_fullold` | `qa_medium_source_doc:nq` | 38 | 0.500000 | 0.605263 | 0.710526 |
| `mix_dev_fullold` | `beir_qa_fact:hotpotqa` | 70 | 0.385714 | 0.585714 | 0.657143 |
| `qa_heldout` | `beir_qa_fact:climate-fever` | 46 | 0.260870 | 0.326087 | 0.456522 |
| `qa_heldout` | `beir_qa_fact:hotpotqa` | 39 | 0.128205 | 0.333333 | 0.410256 |

弱点也很明显：

- `qa_heldout` `nfcorpus` top100 只有 0.071429。
- `mix_dev_fullold` `c6_continuity:nfcorpus` top100 只有 0.076923。
- `qa_heldout` `cqadupstack` top100 只有 0.254237。

因此 lexical coverage 不是全局 solution；特别是 source-doc / biomedical /
technical / stackexchange hard cases 仍需要其他机制。

## 判断

B10b 不 promotion。

原因：

1. train-selected policy 是单特征 `lexical_query_coverage`，不是新的 supervised
   listwise policy。
2. 监督 pairwise 模型低于 lexical coverage，说明当前特征组合和线性目标不足。
3. headroom-only loss vs RRF 为 0 是由 headroom 定义导致，不是部署 no-harm。
4. oracle-gated all-query 结果使用 label-derived gate，不能上线。

当前可接受结论：

```text
B800 headroom 确实有可取回上界；
若能构造 leakage-safe gate / control-safe reranker，
理论 top100 还能增加约 +1.0pp 到 +1.2pp。
```

## 下一步计划

### B10c: Control-Set Evidence / No-Harm Audit

目标：验证 `lexical_query_coverage` 和 B10a evidence features 是否能在非 headroom
queries 上保持 RRF no-harm。

建议输入：

1. B9/B10a headroom queries：已完成。
2. RRF top100 hit control queries：每个 surface 采样 200-400 个，覆盖主要 family。
3. RRF/M6E 边界 risk queries：RRF hit 但 positive rank 接近 50-150 的 queries。

建议输出：

- 同样的 B10a feature table schema。
- `feature_lexical_query_coverage`、best supervised policy、RRF 的 gain/loss。
- control-set loss@20/loss@50/loss@100。
- family-level loss 热点。

验收：

```text
如果 control-set loss 明显，lexical/evidence rerank 只能作为 oracle upper bound；
如果 control-set loss 很小，再做 leakage-safe query gate / router。
```

### 暂不做

- 不启动重型 Stage-C。
- 不 promotion B10b supervised pairwise ranker。
- 不把 oracle-gated all-query impact 当作正式 no-harm baseline。
