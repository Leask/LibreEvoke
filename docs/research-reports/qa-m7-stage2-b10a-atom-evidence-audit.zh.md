# QA M7 Stage2 B10a Atom Evidence Audit

日期：2026-06-29

## 结论

B10a 全量已完成。它没有训练模型，也没有修改 checkpoint；只在 B9 标出的
“RRF top100 miss 但 B800 pool 有 positive” headroom queries 上，重编码
M6E/M7F/M7I sparse atoms，并导出 query-doc atom/evidence interaction features。

结论：

1. RRF miss 的 B800 positives 确实有可学习的 richer evidence signal。
2. 这个信号不是简单的 raw sparse-dot / atom overlap；单独按 sparse dot 排序仍然很弱。
3. 最强的 feature-only 信号是 lexical query coverage，其次是 lexical jaccard、
   atom tail contribution share、M7I sparse dot。
4. `atom_top1_contrib_share_max` 作为全局单特征排序很弱，但在 positive vs top false
   pair-diff 中非常强，说明它适合作为 listwise/local reranker 特征，而不是独立 ranker。
5. B10a 后续对应的 B10b 已完成；B10b 证明 headroom 上界存在，但不 promotion
   supervised pairwise/listwise reranker，也不支持直接启动重型 Stage-C 训练。

## 运行信息

```text
session = ii42_qa_m7_stage2_b10a_atom_evidence_audit_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b10a_atom_evidence_audit_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1
started = 2026-06-29T05:16:06+00:00
finished = 2026-06-29T05:21:33+00:00
```

输入：

```text
B9 table = /home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_query_transition_table.tsv
B800 qa_heldout = /home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/qa_heldout/B800
B800 mix_dev_fullold = /home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/mix_dev_fullold/B800
```

Checkpoints：

```text
m6e = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
m7f = /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1/bm25sae_stagea_step5000.pt
m7i = /home/huoju/leask/runs/ii42-qa-m7i-familyguard-q192d384-fromzero-b10000-v1/bm25sae_stagea_step10000.pt
```

输出：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_atom_evidence_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_atom_evidence_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_headroom_candidate_features.tsv.gz
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_surface_feature_policy_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_family_feature_policy_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_pair_diff.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_family_pair_diff_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_examples.jsonl
```

## Scope

| surface | headroom queries | candidate rows | positives | unique docs |
| --- | ---: | ---: | ---: | ---: |
| `qa_heldout` | 186 | 148,800 | 198 | 15,859 |
| `mix_dev_fullold` | 199 | 159,200 | 278 | 92,615 |
| total | 385 | 308,000 | 476 | 108,474 |

## Feature-Only 排序结果

表中 hit@K 是只在 B9 headroom queries 内，把 B800 candidates 按单个 feature
降序排列后的 first positive hit。

| surface | feature | hit@20 | hit@50 | hit@100 | mean first positive rank |
| --- | --- | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | lexical_query_coverage | 0.331658 | 0.477387 | 0.592965 | 133.51 |
| `mix_dev_fullold` | atom_tail_abs_share_max | 0.060302 | 0.125628 | 0.246231 | 283.19 |
| `mix_dev_fullold` | lexical_jaccard | 0.110553 | 0.150754 | 0.226131 | 273.22 |
| `mix_dev_fullold` | m7i_sparse_dot | 0.000000 | 0.045226 | 0.150754 | 322.88 |
| `mix_dev_fullold` | m7f_sparse_dot | 0.005025 | 0.030151 | 0.135678 | 311.69 |
| `mix_dev_fullold` | atom_sparse_dot_max | 0.000000 | 0.025126 | 0.130653 | 304.37 |
| `qa_heldout` | lexical_query_coverage | 0.123656 | 0.225806 | 0.322581 | 266.10 |
| `qa_heldout` | lexical_jaccard | 0.075269 | 0.150538 | 0.220430 | 304.26 |
| `qa_heldout` | m7i_sparse_dot | 0.000000 | 0.048387 | 0.161290 | 309.27 |
| `qa_heldout` | atom_tail_abs_share_max | 0.016129 | 0.053763 | 0.150538 | 308.75 |
| `qa_heldout` | m7f_sparse_dot | 0.000000 | 0.005376 | 0.129032 | 314.27 |
| `qa_heldout` | atom_lowdf_sparse_dot_max | 0.000000 | 0.010753 | 0.123656 | 260.88 |

解释：

- `lexical_query_coverage` 是最强单特征，尤其在 `mix_dev_fullold` 上可把约 59.3%
  headroom queries 的 positive 拉回 top100。
- `qa_heldout` 更难，最好单特征 top100 只有约 32.3%，说明不能只靠单一 feature policy。
- M6E/M7F/M7I raw sparse-dot 和 atom_sparse_dot_max 都明显不够强；它们在 top20
  基本无效，top100 也只有约 7.5%-16.1%。

## Family 结果

按 family 看，lexical coverage 在部分 family 上有强可分性：

| surface | family | best feature | queries | hit@20 | hit@50 | hit@100 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | `beir_qa_fact:fever` | lexical_query_coverage | 18 | 0.500000 | 0.722222 | 0.888889 |
| `mix_dev_fullold` | `qa_medium_source_doc:nq` | lexical_query_coverage | 38 | 0.500000 | 0.605263 | 0.710526 |
| `mix_dev_fullold` | `beir_qa_fact:hotpotqa` | lexical_query_coverage | 70 | 0.385714 | 0.585714 | 0.657143 |
| `mix_dev_fullold` | `scientific_biomedical_technical:nfcorpus` | lexical_query_coverage | 12 | 0.166667 | 0.333333 | 0.583333 |
| `qa_heldout` | `beir_qa_fact:hotpotqa` | lexical_jaccard | 39 | 0.230769 | 0.410256 | 0.538462 |
| `qa_heldout` | `beir_qa_fact:climate-fever` | lexical_query_coverage | 46 | 0.260870 | 0.326087 | 0.456522 |

但这不是全局可泛化规则：`qa_heldout` 的 `cqadupstack`、`scidocs`、`nfcorpus`
仍然需要 atom/evidence 侧的辅助信号。

## Pair-Diff 机制

B10a 的关键发现是：`atom_top1_contrib_share_max` 在 positive vs top false pair-diff
中非常强，即使它作为全局单特征排序很弱。

| surface | family | queries | positive - top false mean | positive beats top false |
| --- | --- | ---: | ---: | ---: |
| `qa_heldout` | `climate-fever` | 46 | +0.077111 | 1.000000 |
| `qa_heldout` | `long_tail_stackexchange:cqadupstack` | 59 | +0.072656 | 1.000000 |
| `qa_heldout` | `hotpotqa` | 39 | +0.072600 | 1.000000 |
| `qa_heldout` | `scidocs` | 23 | +0.066583 | 1.000000 |
| `qa_heldout` | `argument_failure:nfcorpus` | 14 | +0.043551 | 1.000000 |
| `mix_dev_fullold` | `c6_continuity:nfcorpus` | 13 | +0.073227 | 1.000000 |
| `mix_dev_fullold` | `argument_failure:nfcorpus` | 9 | +0.071411 | 1.000000 |
| `mix_dev_fullold` | `scientific_biomedical_technical:nfcorpus` | 12 | +0.042198 | 1.000000 |
| `mix_dev_fullold` | `entity_finance:fiqa` | 24 | +0.022267 | 1.000000 |
| `mix_dev_fullold` | `hotpotqa` | 70 | +0.035900 | 0.957143 |
| `mix_dev_fullold` | `qa_medium_source_doc:nq` | 38 | +0.038530 | 0.947368 |
| `mix_dev_fullold` | `fever` | 18 | +0.056006 | 0.944444 |

解释：

- Positive 文档并不总是有更大的 raw sparse-dot；很多时候 top false 的 atom overlap
  更多、更强。
- 真正有价值的是 contribution shape：positive 的 top contribution 更集中、tail
  contribution pattern 更不同。
- 这类 feature 需要和 RRF rank、lexical coverage、family/query context 一起用于局部
  reranking；单独按它排序会把大量无关文档推到前面。

## 验收判断

B10a 的验收问题是：

```text
RRF miss 的 positive 是否有可学习的 atom/evidence 特征？
```

答案是：有，但不能用“裸 atom sparse-dot rerank”实现。

因此：

- B10a 通过“存在 richer evidence signal”的验收。
- 不应 promotion 任何单特征 policy。
- 不应直接启动重型 Stage-C。
- 值得做 B10b：受约束的 listwise / feature reranker smoke。

## 后续计划记录

### B10b: Constrained Listwise Feature Reranker Smoke

后续更新：B10b 已于 2026-06-29 完成，独立报告见
`docs/research-reports/qa-m7-stage2-b10b-constrained-feature-reranker.zh.md`。
本节保留为 B10a 当时导出的实验建议。

目标：验证 B10a features 能否在保持 RRF-relative no-harm 的条件下，把 B800 pool
headroom 转化为 top20/top50/top100 增益。

输入：

```text
B8 feature table:
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table.tsv.gz

B10a candidate features:
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_headroom_candidate_features.tsv.gz
```

建议特征：

1. RRF / profile rank / support features 作为 anchor。
2. `lexical_query_coverage`、`lexical_jaccard`。
3. `atom_top1_contrib_share_max`、`atom_tail_abs_share_max`。
4. `m7i_sparse_dot`、`m7f_sparse_dot`、`atom_lowdf_sparse_dot_max`。
5. family/query split guard，避免只优化 aggregate。

验收：

```text
必须同时报告 hit@20/hit@50/hit@100。
必须与 always-RRF 做 gain/loss 计数。
必须用 query-hash split 和 family fold 验证。
如果 val/test 或 family fold 不稳，不 promotion。
```

### 暂不做

- 不做 serving cost/speed 优化；用户已明确质量优先。
- 不直接做新的 Stage-A checkpoint 训练。
- 不把 lexical-only 或 atom-only 单特征 policy 当作 baseline。
