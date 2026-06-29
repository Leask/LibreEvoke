# QA M7 Stage2 Score-Fusion Feature Audit

日期：2026-06-28

## 结论

B7b/B7c 的目标是把 B7a 依赖 eval family label 的 guard，推进为可泛化的
score/rank feature policy。全程 no-training。

结论：

- B7b 可以从 R1 full-corpus rankings 重建 profile overlap/support 特征；candidate root
  本身不够，因为它只保留 `bm25_scores`/RRF 和 `dense_scores`/best profile score，
  没有 profile-rank metadata。
- 可部署特征有弱信号，主要集中在：
  - RRF top100 中保留多少 M6E top100 文档；
  - RRF top100 中有多少 M6E 外 expansion 文档；
  - M6E/M7F/M7I top100 之间的 pairwise overlap。
- 简单 feature policy 可以减少一部分 `loss@100`，但不能完全复现 B7a family 上限。
- 当前不建议把手写 feature threshold 作为最终 router；下一步应做 score calibration
  或 supervised reranker objective 设计。

## 输入与产物

B7b 输入：

```text
R1 rankings =
/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1/rankings/{surface}/{m6e,m7f,m7i}/m110_full_corpus_rankings.jsonl

B6 paired outcomes =
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/paired_query_outcomes.jsonl

B7a policy decisions =
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7a-family-router-policy-v1/policy_family_decisions.tsv
```

B7b 输出：

```text
session = ii42_qa_m7_stage2_b7b_score_fusion_feature_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b7b_score_fusion_feature_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b7b-score-fusion-feature-v1
finished = 2026-06-28T18:40:58+00:00

/home/huoju/leask/runs/ii42-qa-m7-stage2-b7b-score-fusion-feature-v1/query_feature_rows.jsonl
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7b-score-fusion-feature-v1/feature_bucket_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7b-score-fusion-feature-v1/feature_signal_summary.tsv
```

B7c 输出：

```text
session = ii42_qa_m7_stage2_b7c_feature_policy_sim_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b7c_feature_policy_sim_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b7c-feature-policy-sim-v1
finished = 2026-06-28T18:45:10+00:00

/home/huoju/leask/runs/ii42-qa-m7-stage2-b7c-feature-policy-sim-v1/feature_policy_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7c-feature-policy-sim-v1/feature_policy_sim_summary.md
```

规模：

```text
B7b query feature rows = 47637
B7b feature signal rows = 195
B7c policy summary rows = 66
```

## B7b 特征观察

B800 下高风险 bucket：

| surface | feature | bucket | queries | delta@100 | gain rate | loss rate |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | `rrf_top20_anchor_top100_count` | 010-014 | 67 | -0.014925 | 0.000000 | 0.014925 |
| `mix_dev_fullold` | `rank_overlap_m6e_m7f_top100` | 000-020 | 132 | +0.000000 | 0.007576 | 0.007576 |
| `qa_heldout` | `rrf_top100_anchor_top100_count` | 081-100 | 822 | +0.003650 | 0.008516 | 0.004866 |
| `qa_heldout` | `rrf_top100_unique_expansion_count` | 000-020 | 1031 | +0.003880 | 0.007759 | 0.003880 |

B800 下正增益强的 bucket：

| surface | feature | bucket | queries | delta@100 | gain rate | loss rate |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `qa_heldout` | `rrf_top100_unique_expansion_count` | 041-060 | 202 | +0.019802 | 0.019802 | 0.000000 |
| `qa_heldout` | `rrf_top100_anchor_top100_count` | 041-060 | 270 | +0.018519 | 0.022222 | 0.003704 |
| `mix_dev_fullold` | `rank_overlap_m7f_m7i_top100` | 000-020 | 401 | +0.014963 | 0.017456 | 0.002494 |

解释：

- 特征有信号，但不是 clean separator。很多 loss-rate 高的 bucket 仍有正 net gain。
- `qa_heldout` 和 `mix_dev_fullold` 的规律不完全一致；单一 threshold 容易过拟合某个
  surface。
- `rrf_top1_support_count`、`rrf_top20_multi_profile_count` 等特征几乎恒定，信息量低。

## B7c 简单策略模拟

B800 结果：

| surface | policy | use RRF | delta@20 | delta@50 | delta@100 | gain@100 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | always RRF | 1.000000 | +0.009534 | +0.009187 | +0.010747 | 76 | 14 |
| `qa_heldout` | B7a family guard upper bound | 0.986653 | +0.009187 | +0.009707 | +0.010227 | 71 | 12 |
| `qa_heldout` | `risk_combo_v1` | 0.857341 | +0.007800 | +0.009360 | +0.010227 | 69 | 10 |
| `qa_heldout` | `top100_anchor_le80` | 0.857514 | +0.007800 | +0.009360 | +0.010227 | 69 | 10 |
| `mix_dev_fullold` | always RRF | 1.000000 | +0.007319 | +0.006034 | +0.005045 | 75 | 24 |
| `mix_dev_fullold` | B7a family guard upper bound | 0.941147 | +0.007616 | +0.006231 | +0.005143 | 70 | 18 |
| `mix_dev_fullold` | `risk_combo_v1` | 0.763106 | +0.006924 | +0.005737 | +0.005440 | 74 | 19 |
| `mix_dev_fullold` | `top100_anchor_le80` | 0.769733 | +0.007023 | +0.005737 | +0.005341 | 74 | 20 |

Interpretation:

- `risk_combo_v1` 是当前最好的简单可泛化启发式：两个 surface 都能降低 `loss@100`，
  且 `delta@100` 仍保持正值。
- 但它牺牲了不少 `hit@20`，也没有明显超过 B7a upper bound；因此不适合作为最终策略。
- `always RRF` 仍是最强的简单 aggregate baseline；真正要超过它，需要更精细的
  score calibration 或 supervised reranker。

## 下一步

B8 不应直接启动训练。建议先做 supervised objective 设计和数据切分方案：

1. 定义 query-level reranker/router target：
   - 主目标：保留 always-RRF 的 aggregate `hit@20/50/100`；
   - guardrail：降低 `loss@100` 和 family-level 退化；
   - 不把 qrels 派生字段当部署 feature。
2. 设计 split：
   - family-heldout 或 surface-heldout，避免直接复用 B7a family label。
3. 再决定是否启动 Stage-C training 或只做 calibrated score fusion。
