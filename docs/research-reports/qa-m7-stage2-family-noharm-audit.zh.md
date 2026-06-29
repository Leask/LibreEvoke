# QA M7 Stage2 Family No-Harm Audit

日期：2026-06-28

## 结论

B6 的目标是检查 `M6E + M7F + M7I` budgeted RRF pipeline 是否只是在
aggregate 上变好，还是也满足 family-level no-harm。

结论：

- 默认 RRF 排序，即 candidate root 中的 `bm25_scores`，在两个 surface 的
  `hit@20/50/100` 都稳定高于 M6E full-corpus baseline。
- B800 是当前质量探索的最好输入池：`hit@100` 与 B200/B400 相同，同时两个 surface
  的 `hit@800` 都转正。这里不是成本选择，速度和成本后置。
- RRF 不是 hard no-harm。默认 RRF 在 `mix_dev_fullold` 的
  `c6_continuity:nfcorpus` family 上有稳定 `hit@100` 退化，需要进入 B7 做
  family guard / router / fusion。
- `dense_scores` 的局部退化更多，不应作为默认 ranker；它只保留为诊断对照。

## 输入与产物

输入：

```text
baseline per-query profiles =
/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1/audit/per_query_profiles.jsonl

budgeted candidate roots =
/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/{qa_heldout,mix_dev_fullold}/{B200,B400,B800}
```

运行：

```text
session = ii42_qa_m7_stage2_b6_family_noharm_audit_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b6_family_noharm_audit_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1
finished = 2026-06-28T18:18:40+00:00
```

主要产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/family_noharm_audit_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/family_noharm_audit_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/surface_noharm_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/family_noharm_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/family_noharm_risks.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/family_quality_gains.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/paired_query_outcomes.jsonl
```

审计规模：

```text
paired query outcomes = 142911 rows
surface summary = 18 rows
family summary = 243 rows
rankers = bm25_scores, dense_scores, candidate_order
ks = 20,50,100,200,400,800
```

## Surface 结果

以下只列默认 RRF ranker，即 `bm25_scores`。对比基线是 M6E full-corpus SAE ranking。

| surface | budget | delta@20 | delta@50 | delta@100 | delta@200 | delta@400 | delta@800 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | B200 | +0.009534 | +0.009187 | +0.010747 | +0.007280 | -0.006760 | -0.013521 |
| `qa_heldout` | B400 | +0.009534 | +0.009187 | +0.010747 | +0.009014 | +0.003987 | -0.002773 |
| `qa_heldout` | B800 | +0.009534 | +0.009187 | +0.010747 | +0.009014 | +0.004854 | +0.004160 |
| `mix_dev_fullold` | B200 | +0.007319 | +0.006034 | +0.005045 | +0.003561 | -0.004055 | -0.009001 |
| `mix_dev_fullold` | B400 | +0.007319 | +0.006034 | +0.005045 | +0.002868 | +0.002176 | -0.002770 |
| `mix_dev_fullold` | B800 | +0.007319 | +0.006034 | +0.005045 | +0.002868 | +0.003858 | +0.002275 |

解释：

- `hit@100` 质量由 RRF 排序本身决定，B200/B400/B800 三个预算相同。
- B800 在深层 recall 上更好：两个 surface 的 `delta@800` 都转正。
- B200/B400 的深层负值主要是 budget cap 的自然结果，不应当解释成 RRF top100 质量下降。

## Family 风险

默认 RRF、且 family query 数不少于 20 时：

| budget | family rows | positive delta@100 | negative delta@100 | zero delta@100 |
| --- | ---: | ---: | ---: | ---: |
| B200 | 23 | 14 | 1 | 8 |
| B400 | 23 | 14 | 1 | 8 |
| B800 | 23 | 14 | 1 | 8 |

唯一稳定的 default-RRF `delta@100 < 0` family：

| surface | budget | family | queries | delta@20 | delta@50 | delta@100 | gain@100 | loss@100 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | B200/B400/B800 | `qa_full_old:qa:dev_proxy:h160_regen_gate_dev:q1_text_candidate:c6_continuity:nfcorpus` | 71 | -0.014085 | -0.014085 | -0.014085 | 2 | 3 |

其他需要 B7 关注的局部风险：

- `mix_dev_fullold web_search_weak:msmarco`: `delta@20/50 = -0.002088`，但
  `delta@100 = 0`。
- `mix_dev_fullold argument_failure:nfcorpus`: `delta@20 = -0.022222`，但
  `delta@50/100 = 0`。
- `qa_heldout argument_failure:nfcorpus`: `delta@100 = +0.038961`，但
  `delta@50 = -0.038961`，说明 top50 和 top100 目标有冲突。

## Family 增益

B800 default RRF 的主要 `hit@100` 增益来自：

| surface | family | queries | delta@20 | delta@50 | delta@100 | gain@100 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | `scientific_biomedical_technical:scidocs` | 157 | +0.050955 | +0.031847 | +0.063694 | 11 | 1 |
| `qa_heldout` | `argument_failure:nfcorpus` | 77 | +0.025974 | -0.038961 | +0.038961 | 5 | 2 |
| `qa_heldout` | `beir_qa_fact:climate-fever` | 559 | +0.019678 | +0.033989 | +0.028623 | 21 | 5 |
| `mix_dev_fullold` | `medium_new:qa_medium_new:dev:qa_medium_source_doc:nq:dev` | 1500 | +0.021333 | +0.016000 | +0.012000 | 22 | 4 |
| `qa_heldout` | `long_tail_stackexchange:cqadupstack` | 1936 | +0.012913 | +0.013946 | +0.010847 | 22 | 1 |
| `mix_dev_fullold` | `beir_qa_fact:hotpotqa` | 2662 | +0.008264 | +0.005635 | +0.007513 | 26 | 6 |

## 下一步

B7 应先做 no-training policy audit，不启动训练：

1. 用 B6 `paired_query_outcomes.jsonl` 模拟 family-level fallback/router。
2. 对比策略：
   - always RRF
   - family guard at `hit@100`
   - strict guard at `hit@20/50/100`
   - gain-only family router
3. 输出每个 policy 的 surface hit@K、gain/loss、family decision。
4. 如果 family guard 能减少局部退化且保留主要 aggregate 增益，再考虑 supervised reranker
   目标；否则继续做 score fusion。

注意：B7a 的 family policy 如果直接使用 eval family label，是质量上限模拟，不是最终可部署
router。真正部署前需要独立 router 特征或 heldout 验证。
