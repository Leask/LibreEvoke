# RankStage-L 实验简版报告

更新时间：2026-07-06

来源：`docs/research-reports/rankstage-l-stepwise-experiment-plan.zh.md` 及对应 P0-P15 实验报告。

## 结论摘要

当前最好效果 artifact 是 **P14 top50-safe depth100 gate package**：

```text
if dense_mean_top20 >= 2.31069 OR score_top5_original_rank_mean >= 18.4:
  apply Qwen4 base depth100 alpha=0.5
else:
  fallback to Qwen4 base local20 alpha=0.5
missing scores:
  fallback to B800 original order
```

P14 在 validation/test 都显著优于 B800 RRF，且 `lost_hit@20/50/100 = 0/0/0`：

| split | rows | depth100 | local20 fallback | B800 missing | ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | Δhit@20 | lost hit@20/50/100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | 1623 | 1286 | 330 | 7 | +0.049612 | +0.053426 | +0.053011 | +0.024646 | 0 / 0 / 0 |
| test | 1579 | 1284 | 290 | 5 | +0.050335 | +0.054309 | +0.053873 | +0.022166 | 0 / 0 / 0 |

当前已完成的 P15/P15b/P15c 训练 checkpoint 都没有超过 P14 的 promotion contract。它们能在 test 上略增 NDCG，但 validation 不如 P14，且 test 仍出现 top20/top50 positive loss。结论是：**简单扩大训练样本或扩大 top20 boundary coverage 不足以继续提升；下一步应聚焦特定 loss mode 和 checkpoint-stable gate/veto。**

## 评估口径

主对照是强 B800 RRF baseline，而不是单个 SAE checkpoint。核心指标：

| metric | use |
|---|---|
| ΔNDCG@20 | 主效果指标，比较 rerank/cascade 相对 B800 的提升 |
| ΔNDCG@10 / ΔMRR@20 | 排名前段排序质量辅助指标 |
| Δhit@20/50/100 | 正例召回变化 |
| lost_hit@20/50/100 | no-harm hard gate，尤其关注 top20 |
| contract / metric parity | package 是否完整输出 rows，且离线指标与 packaged candidate root 一致 |

B800 RRF baseline：

| surface | queries | NDCG@20 | hit@20 | hit@50 | hit@100 |
|---|---:|---:|---:|---:|---:|
| qa_heldout | 5769 | 0.753100 | 0.892009 | 0.924250 | 0.942104 |
| mix_dev_fullold | 10110 | 0.821679 | 0.931256 | 0.952028 | 0.964095 |
| overall | 15879 | 0.796764 | 0.916997 | 0.941936 | 0.956106 |

## Teacher Bake-Off

早期 teacher bake-off 先暴露了 causal reranker tokenization bug：原实现整体截断到 512 tokens，可能截掉 assistant/answer suffix，导致 Qwen/mxbai 输出位置错误。修复 prefix/suffix preserving tokenization 后，专业 reranker 的结果恢复合理。

Fixed top100 validation smoke：

| teacher | ΔNDCG@20 | 95% CI | Δhit@20 | Δhit@50 | Δhit@100 | gate |
|---|---:|---|---:|---:|---:|---|
| bge-reranker-v2-m3 | +0.026024 | [-0.001508, +0.053855] | +0.016194 | +0.004049 | 0.000000 | fail |
| Qwen3-Reranker-0.6B | +0.041394 | [+0.014459, +0.071394] | +0.016194 | +0.008097 | 0.000000 | pass |
| mxbai-rerank-large-v2 | +0.041510 | [+0.013909, +0.071618] | +0.012146 | +0.004049 | 0.000000 | pass, has caveat |
| Qwen3-Reranker-4B | +0.045450 | [+0.019609, +0.071431] | +0.024291 | +0.008097 | 0.000000 | pass clean |
| Qwen3-Reranker-8B | +0.060855 | [+0.035428, +0.088222] | +0.024291 | +0.008097 | 0.000000 | pass clean, winner |

Qwen8 是 smoke winner，但 Qwen4 后续更适合作为主实验目标：成本和速度更好，并且在 Qwen4 base + calibration 路线中已经得到稳定收益。

## Local20 安全路线

Local20 的策略是只重排原 B800 top20，rank > 20 保持原始 membership，因此 top20/top50/top100 no-harm 更容易结构性保证。

主要结果：

| artifact | split | queries | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | lost hit@20/50/100 |
|---|---|---:|---:|---|---:|---:|---:|
| qwen06 local20 a3.0 | validation | 1623 | +0.025785 | [+0.021371, +0.030462] | +0.031103 | +0.030687 | 0 / 0 / 0 |
| qwen06 local20 a3.0 | test | 1579 | +0.024645 | [+0.020026, +0.029482] | +0.029660 | +0.030769 | 0 / 0 / 0 |
| Qwen4 qps32 local20 a3.0 | validation | 1623 | +0.027087 | [+0.022455, +0.031944] | - | - | 0 / 0 / 0 |
| Qwen4 qps32 local20 a3.0 | test | 1579 | +0.022882 | [+0.018382, +0.027366] | - | - | 0 / 0 / 0 |
| Qwen4 base local20 a0.5 | validation | 1623 | +0.036590 | [+0.030314, +0.043514] | +0.042843 | +0.045015 | 0 / 0 / 0 |
| Qwen4 base local20 a0.5 | test | 1579 | +0.035759 | [+0.029207, +0.042407] | +0.041840 | +0.044840 | 0 / 0 / 0 |

关键分析：

1. Qwen4 qps32/last1 训练本身没有明显超过 base 模型；主要收益来自 calibration。
2. `negative_log_rank alpha=3.0` 对 Qwen4 过强，`alpha=0.5` 明显更合适。
3. Qwen4 base local20 成为安全 serving artifact：收益稳定、no-harm 干净、runtime smoke 通过。

## OOD 测试

OOD 使用 Q1 mined-hard H160 candidate roots，对照是 Q1 root 原始 candidate order。Local20 blanket rerank 有正收益，但比 in-distribution 弱，且 dataset 差异大。

OOD sanity：

| sample | queries | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | lost hit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| Q1 gate_dev q1024/surface | 2048 | +0.008433 | [+0.003584, +0.013918] | +0.011712 | +0.018553 | 0 / 0 / 0 |

Dataset breakdown 显示收益不均：

| dataset | queries | ΔNDCG@20 |
|---|---:|---:|
| quora | 642 | +0.054879 |
| msmarco | 158 | 0.000000 |
| nfcorpus | 60 | -0.011052 |
| fiqa | 116 | -0.011408 |
| hotpotqa | 720 | -0.011520 |
| fever | 328 | -0.021165 |
| unknown | 24 | -0.030756 |

因此 OOD 采用 gated cascade，而不是 blanket rerank：

```text
if dense_mean_top20 >= 0.202536:
  apply Qwen4 base local20 alpha=0.5
else:
  fallback to original Q1 order
```

Formal OOD gated package：

| split | rows | local20 rows | fallback rows | ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | contract | metric parity |
|---|---:|---:|---:|---:|---:|---:|---|---|
| validation | 1458 | 504 | 954 | +0.022822 | +0.029927 | +0.036927 | pass | pass |
| test | 1386 | 462 | 924 | +0.021221 | +0.027735 | +0.032063 | pass | pass |

结论：OOD gate 已进入可集成状态，但 active in-distribution artifact 不变。若部署到 Q1/OOD，应优先使用 gate，避免扰动 FEVER/HotpotQA 等 already-good rows。

## Depth100 路线

Local20 的上限是只能重排原 top20。Depth100 的目标是把 B800 rank 21-100 中的正例拉进 top20。

P12 full validation sweep：

| depth | alpha | queries | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20 |
|---:|---:|---:|---:|---|---:|---:|
| 100 | 0.25 | 1616 | +0.053887 | [+0.045619, +0.063238] | +0.030322 | 6 |
| 100 | 0.5 | 1616 | +0.052941 | [+0.045384, +0.061393] | +0.030941 | 3 |
| 50 | 0.5 | 1616 | +0.049313 | [+0.041972, +0.057592] | +0.022277 | 3 |
| 20 | 0.5 | 1616 | +0.036832 | [+0.030332, +0.043824] | 0.000000 | 0 |

Depth100 明显是效果上限方向，但 ungated depth100 有 top20 loss，不能直接 promotion。

P12 dense gate package：

| split | rows | depth100 | local20 fallback | B800 missing | ΔNDCG@20 | Δhit@20 | lost hit@20 | contract | metric parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| validation | 1623 | 1083 | 533 | 7 | +0.046631 | +0.020333 | 0 | pass | pass |
| test | 1579 | 1072 | 502 | 5 | +0.045119 | +0.015199 | 0 | pass | pass |

P14 top50-safe combo 在 P12 基础上进一步提高覆盖和收益，同时保持 top20/top50/top100 no-harm：

| split | P12 dense ΔNDCG@20 | P14 top50-safe ΔNDCG@20 | gain |
|---|---:|---:|---:|
| validation | +0.046631 | +0.049612 | +0.002981 |
| test | +0.045119 | +0.050335 | +0.005216 |

## P15 系列训练实验

P15 系列目标是让 checkpoint 自身学到 P14 gate 下需要的行为：在 depth100 中提升 NDCG，同时保护 B800 top20 正例不被推过 top20/top50 边界。

Ungated sweep 显示：P15/P15b/P15c 与 base depth100 的大趋势接近，NDCG 高，但仍有 top20/top50 loss：

| checkpoint | split | depth | ΔNDCG@20 | 95% CI | Δhit@20 | lost hit@20/50/100 |
|---|---|---:|---:|---|---:|---:|
| P15 | validation | 100 | +0.052476 | [+0.045002, +0.060788] | +0.030941 | 3 / 0 / 0 |
| P15 | test | 100 | +0.052542 | [+0.043824, +0.060642] | +0.022872 | 2 / 2 / 0 |
| P15b | validation | 100 | +0.052598 | [+0.045139, +0.061212] | +0.030941 | 3 / 0 / 0 |
| P15b | test | 100 | +0.052191 | [+0.043519, +0.060293] | +0.022872 | 2 / 2 / 0 |
| P15c | validation | 100 | +0.052756 | [+0.045265, +0.061264] | +0.030941 | 3 / 0 / 0 |
| P15c | test | 100 | +0.052411 | [+0.043698, +0.060462] | +0.022872 | 2 / 2 / 0 |

固定 P14 gate 后的 promotion 对比：

| checkpoint | split | P14 ΔNDCG@20 | checkpoint ΔNDCG@20 | checkpoint-P14 | checkpoint Δhit@20 | lost hit@20/50/100 | promotion |
|---|---|---:|---:|---:|---:|---:|---|
| P15 | validation | +0.049612 | +0.048516 | -0.001096 | +0.024030 | 0 / 0 / 0 | reject |
| P15 | test | +0.050335 | +0.051160 | +0.000824 | +0.021533 | 1 / 1 / 0 | reject |
| P15b | validation | +0.049612 | +0.048640 | -0.000973 | +0.024030 | 0 / 0 / 0 | reject |
| P15b | test | +0.050335 | +0.050803 | +0.000468 | +0.021533 | 1 / 1 / 0 | reject |
| P15c | validation | +0.049612 | +0.048795 | -0.000817 | +0.024030 | 0 / 0 / 0 | reject |
| P15c | test | +0.050335 | +0.051023 | +0.000687 | +0.021533 | 1 / 1 / 0 | reject |

P15 系列结论：

1. P15 512-row targeted slice 没有解决 test lost-hit。
2. P15b 增加更丰富 train distribution 后，validation 略好于 P15，但仍低于 P14，test 仍有 lost-hit。
3. P15c 把每 query 文档覆盖从 12 扩到 24 后，test NDCG 略高，但 validation 仍低于 P14，且 test lost-hit 不消失。
4. 训练路线目前没有产生可 promotion checkpoint；P14 仍是最佳效果 artifact。

P15b diagnostic 指出两个核心 failure mode：

| case | split | query | cohort | checkpoint action | gate reason | checkpoint first positive | P14 action | P14 first positive | interpretation |
|---|---|---|---|---|---|---:|---|---:|---|
| package lost hit@20 | test | `beir15:nfcorpus:q:PLAIN-3431` | rrf_hit_control | depth100 | `dense_mean_top20=4.08` pass | 24 | depth100 | 19 | gate 强通过，但 checkpoint 自身把 top20 正例推过边界 |
| package lost hit@50 | test | `beir15:cqadupstack:q:tex_67577` | headroom_21_50 | depth100 | `score_top5_original_rank_mean=22.2` pass | 57 | local20 | 42 | checkpoint score/rank 分布漂移，使原本 P14 fallback 的 query 进入 depth100 |

## 综合分析

### 1. Qwen4 base + calibration 比 early checkpoint training 更有效

Qwen4 qps32/qps128/last2 扩展没有带来实质提升，Qwen4 base 在相同 local20 calibration 下打平或超过 fine-tuned checkpoint。这说明前期问题主要不是训练规模或 last-layer capacity，而是 score calibration。

### 2. Local20 是稳定安全基线，但效果上限明显

Qwen4 base local20 在 validation/test 分别达到 +0.036590/+0.035759，且 0 lost-hit，是当前安全 serving artifact。但它无法利用 B800 rank 21-100 的正例 headroom。

### 3. Depth100 是正确效果方向，但必须 gate

Ungated depth100 可到 +0.052 左右，并带来 +0.02 到 +0.03 的 hit@20 提升，但会产生 top20/top50 loss。P14 的价值是用 runtime-visible gate 把大部分安全 depth100 query 放行，同时 fallback 住风险 query。

### 4. P15 系列没有解决 checkpoint-specific no-harm

P15/P15b/P15c 的改动主要是训练样本分布和 boundary coverage，但结果高度相似：validation package 低于 P14，test 仍有 1 个 top20/top50 loss。简单增加文档覆盖或 broad weighted-slate 不是下一步重点。

### 5. OOD 需要 cohort/gate，而不是直接套 in-distribution policy

Q1 OOD blanket local20 正收益较弱且 dataset-dependent；formal OOD gate 后 validation/test 分别提升 +0.022822/+0.021221，并通过 parity/contract。OOD 可推进 gated candidate，但不应无条件 blanket rerank。

## 当前状态

| category | current best | status |
|---|---|---|
| in-distribution safe serving | Qwen4 base local20 alpha=0.5 | passed, runtime smoke passed |
| in-distribution best effect | P14 top50-safe depth100 gate | passed, best effect artifact |
| OOD/Q1 candidate | dense_mean_top20 gated Qwen4 base local20 | package passed, candidate |
| checkpoint training | P15/P15b/P15c | rejected, not better than P14 |

## 下一步建议

1. 不继续 broad weighted-slate 扩训。P15b/P15c 已说明这条路收益不足。
2. 针对 `PLAIN-3431` 类 gate-pass rrf-hit-control 失败，构造更直接的 top20 positive preservation 训练目标，让 depth100 本身不把 B800 top20 positive 推出 top20。
3. 针对 `score_top5_original_rank_mean` drift，增加 checkpoint-stable veto/gate calibration，避免 checkpoint 训练后把 P14 fallback query 错放进 depth100。
4. 如果优先追效果，继续围绕 P14 gate 做 loss-mode closure；如果优先落地，先把 P14 best-effect artifact 做 serving integration/regression hook。
5. OOD 方向可保留 gated package，但需要按目标数据集分 cohort 审核，尤其避免 FEVER/HotpotQA 负迁移。
