# QA M7 Stage2 B9 Transition Audit

日期：2026-06-29

## 结论

B9 已完成。它不是 promotion 实验，而是机制诊断：把 M6E、always-RRF、B8c
calibrated fusion、B8d1 pairwise linear ranker 的 query-level transition 全部摊开。

结论很明确：

1. 当前 baseline 不变，仍是 `M6E/M7F/M7I B800 always-RRF score order`。
2. B8c/B8d 只移动了极少数 top100 边界样本，不能解释 B800 深层 headroom。
3. 不值得继续做浅层 rank/score/support feature blend 调参。
4. B10a 已在后续完成：RRF miss 的 B800 positives 有可学习的 richer evidence
   signal，但需要组合 lexical coverage、atom contribution-shape 与 RRF guard。

## 运行信息

```text
session = ii42_qa_m7_stage2_b9_transition_audit_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b9_transition_audit_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1
started = 2026-06-29T00:38:59+00:00
finished = 2026-06-29T00:45:25+00:00
queries = 15879
candidate rows = 12703200
```

输入：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table.tsv.gz
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_query_split_manifest_balanced.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1/supervised_ranker_model_weights.tsv
```

输出：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_transition_audit_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_transition_audit_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_query_transition_table.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_surface_transition_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_split_transition_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_fold_transition_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_family_transition_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_transition_category_counts.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_transition_examples.jsonl
```

## 方法

B9 只做 CPU audit，没有训练，也没有触碰 checkpoint。

对每个 query 重新计算：

- M6E target rank；
- always-RRF rank；
- B8c selected policy rank；
- B8d1 selected policy rank；
- `hit@20/50/100` transition；
- RRF miss 但 B800 pool 有 positive 的 headroom；
- family、query-hash split、balanced family fold 维度的 gain/loss。

B8c selected policy：

| surface | policy |
| --- | --- |
| `qa_heldout` | `rrf_anchor100_2` |
| `mix_dev_fullold` | `rrf_expansion_025` |

B8d selected policy：

| surface | policy |
| --- | --- |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` |

## Surface 结果

| surface | M6E@100 | RRF@100 | B8c@100 | B8d@100 | RRF vs M6E | B8c vs RRF | B8d vs RRF | RRF miss 但 B800 有 positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | 0.964095 | 0.969139 | 0.969139 | 0.969139 | +0.005045 | +0.000000 | +0.000000 | 199 |
| `qa_heldout` | 0.942104 | 0.952851 | 0.953198 | 0.953545 | +0.010747 | +0.000347 | +0.000693 | 186 |

解释：

- RRF 相对 M6E 的 top100 增益仍然成立。
- B8c/B8d 的 all-query 增益非常小，且已经在 B8c/B8d 报告中显示 val/test
  或 family fold 不稳，因此不能 promotion。
- 质量 headroom 仍然存在：RRF top100 miss 但 B800 pool 有 positive 的 query 还有
  `qa_heldout=186`、`mix_dev_fullold=199`。

## Transition 计数

| surface | category | queries |
| --- | --- | ---: |
| `mix_dev_fullold` | `rrf_gain_vs_m6e_100` | 75 |
| `mix_dev_fullold` | `rrf_loss_vs_m6e_100` | 24 |
| `mix_dev_fullold` | `b8c_gain_vs_rrf_100` | 4 |
| `mix_dev_fullold` | `b8c_loss_vs_rrf_100` | 4 |
| `mix_dev_fullold` | `b8d_gain_vs_rrf_100` | 1 |
| `mix_dev_fullold` | `b8d_loss_vs_rrf_100` | 1 |
| `mix_dev_fullold` | `pool_headroom_rrf_miss_100` | 199 |
| `qa_heldout` | `rrf_gain_vs_m6e_100` | 76 |
| `qa_heldout` | `rrf_loss_vs_m6e_100` | 14 |
| `qa_heldout` | `b8c_gain_vs_rrf_100` | 6 |
| `qa_heldout` | `b8c_loss_vs_rrf_100` | 4 |
| `qa_heldout` | `b8d_gain_vs_rrf_100` | 18 |
| `qa_heldout` | `b8d_loss_vs_rrf_100` | 14 |
| `qa_heldout` | `pool_headroom_rrf_miss_100` | 186 |

解释：

- RRF 产生的 transition 是实际主信号：`qa_heldout` 76 gain / 14 loss，
  `mix_dev_fullold` 75 gain / 24 loss。
- B8c 的 transition 规模只有 `qa_heldout` 10 个、`mix_dev_fullold` 8 个。
- B8d 在 `mix_dev_fullold` 几乎没有边界作用；在 `qa_heldout` 有 18 gain / 14 loss，
  但这和 B8d1 的 val/test 不稳一致，不足以作为新 baseline。

## Split 与 fold 验证

Query-hash split 继续说明 B8d 有 train overfit：

| surface | split | B8d vs RRF@100 |
| --- | --- | ---: |
| `mix_dev_fullold` | train | +0.000125 |
| `mix_dev_fullold` | val | -0.000954 |
| `mix_dev_fullold` | test | +0.000000 |
| `qa_heldout` | train | +0.001299 |
| `qa_heldout` | val | -0.001704 |
| `qa_heldout` | test | -0.001773 |

Balanced family fold 里，`qa_heldout fold3/fold4` 仍然是 B800 headroom
最集中的区域：

| surface | fold | RRF vs M6E@100 | B8d vs RRF@50 | B8d vs RRF@100 | RRF miss 但 B800 有 positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | 3 | +0.028623 | -0.005367 | +0.003578 | 46 |
| `qa_heldout` | 4 | +0.032184 | -0.002299 | +0.004598 | 38 |
| `mix_dev_fullold` | 0 | +0.007513 | +0.000751 | +0.000000 | 70 |
| `mix_dev_fullold` | 3 | +0.005734 | +0.002294 | -0.000573 | 61 |

解释：

- B8d 在部分 family fold 的 top100 有正数，但 top50 会退化，说明它不是单纯“更好排序”，
  而是在边界上做小幅扰动。
- 质量优先阶段不能只看 top100 aggregate；B10 必须同时守住 top20/top50。

## Family 机制

RRF 的稳定风险点仍然存在：

| surface | family | queries | RRF vs M6E@100 | RRF gain/loss@100 | RRF miss 但 B800 有 positive |
| --- | --- | ---: | ---: | --- | ---: |
| `mix_dev_fullold` | `c6_continuity:nfcorpus` | 71 | -0.014085 | 2 / 3 | 13 |
| `mix_dev_fullold` | `argument_failure:nfcorpus` | 45 | +0.000000 | 3 / 3 | 9 |
| `qa_heldout` | `argument_failure:nfcorpus` | 77 | +0.038961 | 5 / 2 | 14 |

B8d 的主要退化点：

| surface | family | queries | RRF vs M6E@100 | B8d vs RRF@100 | B8d loss vs RRF@100 | RRF miss 但 B800 有 positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | `scientific_biomedical_technical:scidocs` | 157 | +0.063694 | -0.006369 | 3 | 23 |
| `mix_dev_fullold` | `entity_finance:fiqa` | 349 | +0.005731 | -0.002865 | 1 | 24 |
| `mix_dev_fullold` | `c6_continuity:nfcorpus` | 71 | -0.014085 | +0.000000 | 0 | 13 |

Headroom 最值得继续看的 family：

- `qa_heldout`: `climate-fever`、`scidocs`、`argument_failure:nfcorpus`。
- `mix_dev_fullold`: `hotpotqa`、`nq`、`fiqa`、`nfcorpus`。

## Example pattern

`b9_transition_examples.jsonl` 里的样本显示：

- B8c gain 多数是 M6E rank 已在 top100、但 RRF 排到 103-112 左右的 positive；
  M6E-anchor bonus 能把它们拉回 top100。
- B8c loss 则是相反边界：RRF rank 约 95-100 的 positive 被 anchor bonus 挤出。
- B8d 的 gain/loss 也是边界扰动，没有形成新的强证据来源。
- RRF miss 但 B800 有 positive 的样本中，top10 往往由多 profile 高一致性的 false
  positives 占据；只靠 profile rank/score/support 看不出真正 positive 为什么该越过它们。

## Promotion 决策

| item | decision | reason |
| --- | --- | --- |
| always-RRF | keep baseline | 仍是最稳的 no-training top100 baseline |
| B8c selected policy | reject promotion | 只移动少量边界样本，cross-split 不稳 |
| B8d selected policy | reject promotion | query-hash val/test 和 family fold 不稳 |
| 继续浅层 blend 调参 | stop | transition 太少，不能解释 B800 headroom |
| B10a richer evidence feature audit | complete | 已证明存在 richer evidence signal，但裸 sparse-dot / 单特征不能 promotion |

## 下一步计划

### B10a: Richer Evidence Feature Audit 后续结果

B10a 已完成，独立报告：

```text
docs/research-reports/qa-m7-stage2-b10a-atom-evidence-audit.zh.md
```

核心结论：

- `qa_heldout=186`、`mix_dev_fullold=199` 个 B9 headroom queries 已全量编码
  M6E/M7F/M7I sparse atoms。
- `lexical_query_coverage` 是最强 feature-only signal，但不能覆盖全部 hard cases。
- Raw sparse-dot / atom overlap 单独排序不够强，不应 promotion。
- `atom_top1_contrib_share_max` 在 positive vs top false pair-diff 中很强，适合作为
  B10b listwise/local reranker feature。

### B10b: Constrained Feature/Listwise Reranker Smoke

目标：把 B10a richer evidence features 与 B8 rank/support features 合并，在
RRF-relative no-harm 约束下验证能否把 B800 headroom 转化到 top20/top50/top100。

建议任务：

1. 使用 B8 candidate feature table 作为基础。
2. Join B10a headroom candidate features。
3. 特征包含 RRF/profile rank/support、lexical coverage、atom contribution share、
   tail contribution share、low-DF sparse-dot。
4. 同时报 hit@20/hit@50/hit@100、gain/loss、query-hash split、family fold。

验收：

```text
如果 B10b val/test 或 family fold 不稳，不 promotion。
只有 B10b 稳定后，才写重型 Stage-C proposal。
```
