# QA M7 Stage2 B10c Control Evidence / No-Harm Audit

日期：2026-06-29

## 技术结论

B10c 全量已完成。它没有训练或修改 checkpoint；只把 B10a/B10b 的
lexical/evidence feature extraction 扩展到 RRF-hit control queries，验证这些
feature-only rerank 是否会破坏已有 RRF top100 命中。

结论：

1. B10b 的 `lexical_query_coverage` 不能 promotion 成全局 reranker。
   它在 headroom 上能取回 positives，但在 RRF-hit controls 上造成明显 top100 loss。
2. `lexical_query_coverage` 的 headroom/control tradeoff：
   - `mix_dev_fullold`: headroom gain@100 = 118，但 control loss@100 = 52。
   - `qa_heldout`: headroom gain@100 = 60，但 control loss@100 = 88。
3. 边界 control 是主要风险。对 RRF rank 51-100 的 queries，
   `lexical_query_coverage` 在 `qa_heldout` 损失 46/112，在 `mix_dev_fullold`
   损失 24/112。
4. Raw sparse-dot / atom feature 对普通 RRF-hit controls 更安全，但对 boundary hits
   仍不安全，且 headroom gain 较小。
5. 下一步不应训练重型 Stage-C，也不应上线 lexical rerank。若未来恢复 reranking
   方向，B10d leakage-safe query gate / risk classifier 是必要前置；但在当前
   暂时放弃 reranking 且后置 cost/speed 的决策下，B10d 不作为立即执行项。

## 运行信息

```text
session = ii42_qa_m7_stage2_b10c_control_evidence_noharm_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b10c_control_evidence_noharm_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1
started = 2026-06-29T06:20:46+00:00
finished = 2026-06-29T06:34:31+00:00
```

输入：

```text
B9 query transition table =
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_query_transition_table.tsv

B800 candidate roots =
/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/qa_heldout/B800
/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/mix_dev_fullold/B800
```

Checkpoints：

```text
m6e = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
m7f = /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1/bm25sae_stagea_step5000.pt
m7i = /home/huoju/leask/runs/ii42-qa-m7i-familyguard-q192d384-fromzero-b10000-v1/bm25sae_stagea_step10000.pt
```

输出：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_control_evidence_noharm_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_control_evidence_noharm_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_control_candidate_features.tsv.gz
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_policy_noharm_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_family_noharm_summary.tsv
```

## Scope 和定义

B10c 使用三类 cohort：

- `headroom_rrf_miss100`: B9 标出的 RRF top100 miss 但 B800 pool 有 positive。
- `rrf_hit_control`: 从 RRF top100 hit queries 中按 family/split deterministic sampling，
  每个 surface 400 个，排除 boundary hit。
- `rrf_boundary_hit_51_100`: RRF first positive rank 在 51-100 的全部 queries。

所有指标在固定 B800 candidates 内计算 first positive rank。`loss@100 vs RRF`
表示 RRF top100 命中的 query 在按某个 feature rerank 后不再 top100 命中。

| surface | cohort | queries | candidate rows | positives | unique docs |
| --- | --- | ---: | ---: | ---: | ---: |
| `qa_heldout` | `headroom_rrf_miss100` | 186 | 148,800 | 198 | 15,859 |
| `qa_heldout` | `rrf_boundary_hit_51_100` | 112 | 89,600 | 126 | 15,110 |
| `qa_heldout` | `rrf_hit_control` | 400 | 320,000 | 1,837 | 16,293 |
| `mix_dev_fullold` | `headroom_rrf_miss100` | 199 | 159,200 | 278 | 92,615 |
| `mix_dev_fullold` | `rrf_boundary_hit_51_100` | 112 | 89,600 | 171 | 62,198 |
| `mix_dev_fullold` | `rrf_hit_control` | 400 | 320,000 | 1,465 | 149,215 |

总规模：

```text
queries = 1,409
candidate rows = 1,127,200
```

## Lexical Coverage 能取回 headroom，但会伤 control

`lexical_query_coverage` 复现了 B10b 的 headroom recovery，但 no-harm 失败。

| surface | cohort | hit@20 | hit@50 | hit@100 | gain@100 vs RRF | loss@100 vs RRF |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | headroom | 0.331658 | 0.477387 | 0.592965 | 118 | 0 |
| `mix_dev_fullold` | RRF-hit control | 0.825000 | 0.905000 | 0.930000 | 0 | 28 |
| `mix_dev_fullold` | RRF boundary 51-100 | 0.491071 | 0.580357 | 0.785714 | 0 | 24 |
| `qa_heldout` | headroom | 0.123656 | 0.225806 | 0.322581 | 60 | 0 |
| `qa_heldout` | RRF-hit control | 0.740000 | 0.845000 | 0.895000 | 0 | 42 |
| `qa_heldout` | RRF boundary 51-100 | 0.214286 | 0.383929 | 0.589286 | 0 | 46 |

解释：

- 在 headroom cohort 中，RRF top100 hit = 0，因此 lexical gain 全是 recovery。
- 在 RRF-hit control 中，lexical rerank 会把已有 positive 推出 top100。
- boundary hit 是最危险场景，因为 positive 本来就在 51-100，任何 aggressive rerank 都容易伤害它。

## Atom Sparse-Dot 更安全，但 gain 不够且边界仍有损伤

`atom_sparse_dot_max` / `m7i_sparse_dot` 对普通 RRF-hit control 比 lexical coverage 安全，
但 headroom gain 明显较小，并且 boundary hit 仍然不安全。

| surface | feature | headroom gain@100 | RRF-hit control loss@100 | boundary loss@100 |
| --- | --- | ---: | ---: | ---: |
| `mix_dev_fullold` | `lexical_query_coverage` | 118 | 28 | 24 |
| `mix_dev_fullold` | `atom_sparse_dot_max` | 26 | 1 | 42 |
| `mix_dev_fullold` | `m7i_sparse_dot` | 30 | 6 | 62 |
| `qa_heldout` | `lexical_query_coverage` | 60 | 42 | 46 |
| `qa_heldout` | `atom_sparse_dot_max` | 22 | 1 | 35 |
| `qa_heldout` | `m7i_sparse_dot` | 30 | 0 | 44 |

解释：

- 如果只看随机 RRF-hit controls，`atom_sparse_dot_max` 几乎 no-harm。
- 一旦加入 boundary hit，所有单特征 policy 都有明显 loss。
- 因此问题不是“找一个更稳的单特征”，而是必须先判断 query 是否允许 rerank。

## Family 风险集中在 hard QA families

`lexical_query_coverage` 的 control loss 热点集中在 stackexchange、hotpotqa、
climate-fever、fiqa、scidocs 等 family。

| surface | cohort | family | queries | loss@100 | loss rate |
| --- | --- | --- | ---: | ---: | ---: |
| `qa_heldout` | RRF-hit control | `cqadupstack` | 55 | 14 | 0.254545 |
| `qa_heldout` | boundary | `cqadupstack` | 28 | 13 | 0.464286 |
| `qa_heldout` | boundary | `hotpotqa` | 25 | 12 | 0.480000 |
| `qa_heldout` | boundary | `climate-fever` | 32 | 12 | 0.375000 |
| `mix_dev_fullold` | RRF-hit control | `c6_continuity:fiqa` | 28 | 9 | 0.321429 |
| `mix_dev_fullold` | boundary | `entity_finance:fiqa` | 12 | 6 | 0.500000 |
| `qa_heldout` | boundary | `scidocs` | 16 | 6 | 0.375000 |

这些 family 同时也是 B10a/B10b 中最需要 richer evidence 的区域。也就是说：
同一个 family 内既有 recoverable headroom，也有必须保护的 boundary hits；family label
本身不足以作为安全 gate。

## 验收判断

B10c 的验收问题是：

```text
B10b 发现的 lexical/evidence rerank 是否能在 RRF-hit controls 上保持 no-harm？
```

答案是：不能。

因此：

- B10c 通过 control-set audit 的执行验收。
- B10b 的 oracle-gated upper bound 仍然只保留为诊断上界。
- 不 promotion `lexical_query_coverage`、`atom_sparse_dot_max`、`m7i_sparse_dot`
  或任何单特征 rerank。
- 不应启动重型 Stage-C。

## 下一步计划

### 当前决策

当前不需要继续 B10d 或 cost/speed 实验。B10c 已经给出了 reranking 方向的关键结论：
headroom 真实存在，但全局 rerank 不安全；既然 reranking 暂停，继续做 query gate
的收益不足以排在下一步。

当前 next 应转向质量优先的 base retriever 路线：先设计 M8A quality-only proposal，
把 B9/B10 暴露出的 headroom/error pattern 转化为训练数据、采样权重或 objective
约束，而不是 serving-time rerank policy。

### Deferred: B10d Leakage-Safe Query Gate Smoke

目标：只用 inference-time 可见的 query/candidate features，训练或模拟一个 query-level
gate，判断什么时候允许从 RRF top100 外提拔候选。

建议输入：

```text
B10c candidate features:
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_control_candidate_features.tsv.gz

B10c no-harm summary:
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_policy_noharm_summary.tsv
```

建议做法：

1. 构造 query-level gate dataset：
   - positive class: `headroom_rrf_miss100` 中 lexical 或 atom feature 能 top100 recovery 的 queries。
   - negative class: `rrf_boundary_hit_51_100` 和 `rrf_hit_control` 中 rerank 会造成 loss 的 queries。
2. 只使用无 label 的可部署特征：
   - RRF score/rank shape、top candidate lexical/evidence statistics、feature margin、
     top100 vs 101-200 evidence gap、profile agreement。
3. query-hash train select，val/test 验证。
4. policy 评估必须同时报告：
   - headroom recovery gain@20/@50/@100；
   - control loss@20/@50/@100；
   - family-level loss hotspots。

验收线：

```text
如果 gate 不能显著压低 boundary/control loss，停止 reranker 方向；
如果 gate 能保留大部分 headroom gain 且 control loss 接近 0，再考虑更强 reranker 或 Stage-C。
```

### 暂不做

- 不做全局 lexical rerank。
- 不做单特征 atom rerank promotion。
- 不启动重型 Stage-C。
- 不做 serving cost/speed 优化；质量 gate 未过前成本优化没有意义。
