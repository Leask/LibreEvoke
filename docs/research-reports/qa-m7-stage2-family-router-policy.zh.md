# QA M7 Stage2 Family Router Policy Audit

日期：2026-06-28

## 结论

B7a 是 no-training policy simulation，不训练模型，不生成新 candidate root。它消费 B6
的 paired query outcomes，模拟 family-level fallback/router。

结论：

- `family_delta_guard_20_50_100` 是当前最均衡策略：只在某个 family 的
  `delta@20/50/100` 有负值时 fallback 到 M6E，否则用 RRF。
- 在 B800 上，它基本保留 RRF top100 增益，同时减少 `loss@100`：
  - `qa_heldout`: `loss@100` 从 14 降到 12，`delta@100` 从 +0.010747 降到
    +0.010227。
  - `mix_dev_fullold`: `loss@100` 从 24 降到 18，`delta@100` 从 +0.005045 升到
    +0.005143。
- `family_no_loss_100` 可以把 `loss@100` 降到 0，但过于保守，aggregate 增益基本归零。
- 这个结果说明下一步值得做可泛化 router 特征或 score fusion，而不是马上训练 Stage-C。

注意：B7a 直接使用 eval family label 做 policy decision，因此是质量上限模拟，不是最终
可部署方案。

## 输入与产物

输入：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/paired_query_outcomes.jsonl
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/family_noharm_summary.tsv
```

运行：

```text
session = ii42_qa_m7_stage2_b7a_family_router_policy_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b7a_family_router_policy_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b7a-family-router-policy-v1
finished = 2026-06-28T18:25:11+00:00
```

产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7a-family-router-policy-v1/policy_audit_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7a-family-router-policy-v1/policy_audit_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7a-family-router-policy-v1/policy_surface_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7a-family-router-policy-v1/policy_family_decisions.tsv
```

## B800 策略对比

默认 ranker 是 RRF (`bm25_scores`)。以下相对 M6E full-corpus baseline。

| surface | policy | candidate families | delta@20 | delta@50 | delta@100 | delta@800 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | always RRF | 11 | +0.009534 | +0.009187 | +0.010747 | +0.004160 | 14 |
| `qa_heldout` | guard 20/50/100 | 10 | +0.009187 | +0.009707 | +0.010227 | +0.004160 | 12 |
| `qa_heldout` | no-loss @100 | 6 | +0.000693 | +0.000173 | +0.000347 | +0.000347 | 0 |
| `mix_dev_fullold` | always RRF | 16 | +0.007319 | +0.006034 | +0.005045 | +0.002275 | 24 |
| `mix_dev_fullold` | guard @100 | 15 | +0.007418 | +0.006133 | +0.005143 | +0.001780 | 21 |
| `mix_dev_fullold` | guard 20/50/100 | 13 | +0.007616 | +0.006231 | +0.005143 | +0.001879 | 18 |
| `mix_dev_fullold` | no-loss @100 | 8 | +0.000099 | -0.000099 | +0.000198 | -0.000099 | 0 |

Interpretation:

- `guard 20/50/100` 对 `qa_heldout` 的 `delta@100` 只损失 0.000520，但减少 2 个
  `loss@100`，并改善 `delta@50`。
- `guard 20/50/100` 对 `mix_dev_fullold` 同时改善 `delta@20/50/100`，并减少 6 个
  `loss@100`。
- `no-loss @100` 是 hard no-harm 上限，但牺牲太大，不适合作为当前主线策略。

## Router 决策

B800 `guard 20/50/100` 的 family-level fallback：

- `qa_heldout`: 10 个 family 用 RRF，1 个 family fallback 到 M6E。
- `mix_dev_fullold`: 13 个 family 用 RRF，3 个 family fallback 到 M6E。

这些 fallback 不是训练结果，只是用 B6 family-level metrics 做的 policy simulation。
下一步需要把它转化为可泛化特征：

1. 先做 score-fusion feature audit：profile rank、profile score margin、RRF rank、M6E
   rank 是否能解释需要 fallback 的 family。
2. 再做 heldout split 或跨 surface 验证，避免把 eval family label 当作部署 router。
3. 如果 no-training score fusion 仍不能保留 B7a 的收益，再定义 supervised reranker
   objective。
