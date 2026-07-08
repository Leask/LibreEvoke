# RankStage-L2 OOD Closure 精简报告

本文是 RankStage-L2 OOD closure 系列实验的精简版，只保留关键实验结论、核心指标、分析判断和后续决策依据。

## 结论

当前最可靠的 RankStage-L2 方案是：

```text
retriever: M6E step4000 frozen atom retriever
rerank head: S31 atom transformer
gate: S44b hidden/slate gate
scoring: remove BM25 scalar shortcut
residual scale: 0.75
quality default threshold: 0.15
conservative no-harm threshold: 0.99
```

主要结论：

1. Atom rerank head 有效，且效果可以在 heldout/OOD roots 上观察到。
2. 原始 reranker 的主要不稳定来源是 BM25 scalar shortcut，而不是 transformer head 完全无效。
3. 固定 rerank 虽能提升均值，但会带来 no-harm 风险；需要 gate 决定 no-op 或 rerank。
4. runtime summary features gate 不够强，hidden/slate representation gate 才明显有效。
5. `threshold=0.15` 是 broad OOD 上的 mean-quality default。
6. `threshold=0.99` 是 conservative/no-harm profile，均值略低但显著减少 negative/large-loss rows。
7. Text-only candidate root 经过 embedding materialization 后，可以进入 atom rerank/gate/export/downstream 链路；text ingress 已不是 blocker。

## 实验目标

本轮目标不是训练 Qwen text reranker，而是在 SAE/atom retrieval 之后，基于 atom 表示学习 rerank 行为：

```text
candidate rows from atom retrieval
  -> frozen atom representations
  -> atom transformer rerank head
  -> hidden/slate gate decides rerank or no-op
  -> reordered candidate root for downstream reader/serving
```

关键约束：

```text
retrieval network frozen
atom representation frozen
only rerank/gate layer changes at inference
```

## Baseline 诊断

早期 S31/S32 atom transformer 在 ID 或部分 OOD 上有正向信号，但整体不稳定。

| experiment | setting | mean ΔNDCG@20 | negative rows | 判断 |
| --- | --- | ---: | ---: | --- |
| S35 S31 baseline | 原始 scoring | +0.001876 | 67 | 有效但不稳定 |
| S35 S32 baseline | 原始 scoring | -0.002280 | 96 | 不接受 |
| S36 S31 zero BM25 | 去掉 BM25 scalar | +0.011304 | 35 | 明显改善 |
| S36 S31 zero rank | 去掉 rank scalar | 变差 | - | rank 不是主要问题 |

分析：

```text
BM25 scalar 在 ID 上可用，但在 OOD 上成为 shortcut。
去掉 BM25 scalar 后，atom transformer 的正向作用变清晰。
因此后续训练和评估都应控制 BM25 shortcut。
```

## 失败路线

下列路线没有成为最终方案：

| experiment | 方法 | 结果 | 判断 |
| --- | --- | --- | --- |
| S34a | BM25-free retraining | OOD mean -0.008199，negative 120 | 失败 |
| S34a checkpoint sweep | 多 checkpoint 复验 | 均未通过 OOD/no-harm | 失败 |
| S37a | no-op/action-aware retraining | OOD mean -0.005015，negative 88 | 失败 |
| S42 | runtime-safe logistic gate | 不如固定 scale | 失败 |
| S43a | runtime summary MLP gate | test 不如固定 scale | 失败 |

分析：

```text
仅靠重新训练 rerank head 不能自动解决 OOD no-harm。
runtime summary features 太弱，无法稳定判断哪些 row 应该 no-op。
需要使用更接近 rerank head 内部判断的信息，也就是 hidden/slate representation。
```

## Conservative Residual

S38/S39 确认：限制 residual scale 是有效的稳定化手段。

| setting | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: |
| scale 0.50 | +0.010285 | 26 | 0.60% | 0.60% |
| scale 0.75 | +0.011366 | 30 | 0.71% | 0.83% |
| scale 1.00 | +0.011304 | 35 | 1.07% | 1.31% |
| action oracle | +0.013200 | 22 | - | - |
| per-row oracle | +0.015239 | - | - | - |

分析：

```text
rerank head 本身有可用信号。
主要瓶颈是 admission/scale：哪些 row 应该 rerank，哪些应该 no-op。
scale=0.75 是较好的质量/风险折中。
```

## Broader OOD 固定 Scale 复验

S41 在更宽的 S25 embedding roots 上复验固定 scale：

| setting | overall ΔNDCG@20 | negative rows | 判断 |
| --- | ---: | ---: | --- |
| no rerank | -0.010127 | - | 原始顺序不可直接接受 |
| zero BM25 scale 0.50 | +0.006193 | 308 | 有正向但风险仍高 |
| zero BM25 scale 0.75 | +0.005729 | 358 | 均值略低、风险更高 |
| zero BM25 scale 1.00 | +0.005491 | - | 不推荐 |

分组现象：

```text
Q1 类 roots 明显受益。
P12 类 roots 更容易出现负向。
固定 scale 不足以满足 no-harm，需要 gate。
```

## Hidden Gate

S43b/S44 证明 hidden/slate representation gate 是有效方向。

| experiment | setting | test ΔNDCG@20 | negative rows | 判断 |
| --- | --- | ---: | ---: | --- |
| S43b | hidden/slate gate | +0.004321 | 33 | 接近固定 scale，但仍偏保守 |
| S44a | margin -0.005 | +0.004647 | - | 太宽松，no-harm 较差 |
| S44b | margin -0.0025 | +0.005628 | 86 | 首个可用 gate |

S44b 相对固定 scale 的关键改善：

| metric | fixed scale 0.50 | S44b gate scale 0.75 |
| --- | ---: | ---: |
| test ΔNDCG@20 | +0.004467 | +0.005628 |
| negative rows | 130 | 86 |
| rank1 demotion | 1.59% | 0.99% |
| large loss | 2.12% | 1.59% |

分析：

```text
hidden/slate gate 同时改善均值和风险。
它不是单纯减少 rerank，而是更好地选择何时 rerank。
```

## External / Broad OOD 验证

S45/S46/S47/S47b 是当前 package quality default 的核心证据。

| experiment | setting | mean ΔNDCG@20 | negative rows | 判断 |
| --- | --- | ---: | ---: | --- |
| S45 | Q1 closure, checkpoint threshold | +0.012244 | 13 | 通过 |
| S46a | broad roots, checkpoint threshold | +0.013073 | 250 | 通过 |
| S47 | broad roots, threshold 0.15 | +0.012844 | 226 | quality default |
| S47b | Q1 closure, threshold 0.15 | +0.012311 | 12 | 通过 |

S47 broad threshold sweep：

| threshold | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss | rerank rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | +0.013133 | 270 | 0.83% | 1.14% | 9186 |
| 0.10 | +0.013073 | 250 | 0.74% | 1.05% | 9069 |
| 0.15 | +0.012844 | 226 | 0.68% | 0.97% | 8973 |
| 0.20 | +0.012654 | 221 | 0.68% | 0.97% | - |
| 0.50 | +0.012181 | 196 | 0.59% | 0.83% | - |

判断：

```text
0.15 不是绝对最高均值，但风险明显更好。
它是 broad OOD 的 quality default。
更高 threshold 可作为 no-harm fallback。
```

## Apply / Export / Downstream 链路

S49-S51 把 eval-only 结果变成实际可消费的 reordered candidate root。

| experiment | rows | result | 判断 |
| --- | ---: | --- | --- |
| S49 smoke | 64 | ΔNDCG@20 +0.039319 | apply/export 正常 |
| S49b broad | 10043 | ΔNDCG@20 +0.012844，ΔMRR@20 +0.015764 | 与 S47 对齐 |
| S50 export | 10043 | reordered NDCG 与 S49 selected 完全一致 | export 正确 |
| S51 downstream smoke | 1024 loader / 512 evaluator | 无 embedding/score/label mismatch | downstream 可读 |

分析：

```text
rankstage hidden-gate 输出可以稳定转成下游 candidate root。
candidate_doc_ids 与 labels/scores 等列表同步重排，没有发现结构性错位。
```

## Text-only Ingress 验证

S52-S54 验证：真实 text-only candidate root 可以先 materialize embeddings，再进入 atom rerank/gate/export/downstream 链路。

| experiment | rows | documents | queries | ΔNDCG@20 vs m6e_atom | 判断 |
| --- | ---: | ---: | ---: | ---: | --- |
| S52 | 16 | 981 | 12 | +0.031045 | 端到端 smoke 通过 |
| S53 | 512 | 5090 | 163 | +0.040921 | 小批量通过 |
| S54 | 12531 | 16303 | 5769 | +0.019767 | full text root 通过 |

S54 source-family 结果：

| group | rows | m6e_atom | selected | ΔNDCG@20 |
| --- | ---: | ---: | ---: | ---: |
| argument_failure:nfcorpus | 428 | 0.748937 | 0.792054 | +0.043117 |
| beir_qa_fact:climate-fever | 703 | 0.546093 | 0.627444 | +0.081351 |
| beir_qa_fact:fever | 627 | 0.942293 | 0.949926 | +0.007633 |
| beir_qa_fact:hotpotqa | 2504 | 0.928047 | 0.948783 | +0.020736 |
| beir_qa_fact:nq | 108 | 0.989748 | 0.993165 | +0.003417 |
| long_tail_stackexchange:cqadupstack | 2519 | 0.837603 | 0.864922 | +0.027319 |
| scientific_biomedical_technical:nfcorpus | 142 | 0.768829 | 0.807500 | +0.038672 |
| scientific_biomedical_technical:scidocs | 329 | 0.543936 | 0.618912 | +0.074976 |
| scientific_biomedical_technical:trec-covid | 2739 | 0.815241 | 0.821971 | +0.006731 |
| web_search_weak:msmarco | 1821 | 0.759159 | 0.761062 | +0.001903 |
| web_search_weak:trec-dl-2020-passage | 611 | 0.864797 | 0.855152 | -0.009645 |

判断：

```text
text-only ingress 已通过 full-root 验证。
11 个 source family 中 10 个为正。
唯一负向集中在 trec-dl-2020-passage，需要 no-harm threshold 诊断。
```

## No-harm Threshold 诊断

S55 在 S54 full text root 上做 threshold sweep。

| threshold | all ΔNDCG@20 | negative rows | large loss rows | trec-dl ΔNDCG@20 |
| ---: | ---: | ---: | ---: | ---: |
| 0.15 | +0.019767 | 2115 | 362 | -0.009645 |
| 0.20 | +0.019792 | 2067 | 362 | -0.004245 |
| 0.50 | +0.019577 | 2060 | 358 | -0.004245 |
| 0.90 | +0.019497 | 1784 | 262 | -0.004245 |
| 0.95 | +0.019279 | 1480 | 258 | -0.004245 |
| 0.99 | +0.019198 | 1290 | 185 | +0.004751 |

分析：

```text
0.20 在 S54 text root 上均值最高。
0.99 显著降低 negative/large-loss，并把唯一负向 family 转正。
但 S54 是单一 text root，不能直接覆盖 broad OOD default。
```

## Broad Threshold Revisit

S57 把 0.20/0.99 放回 broad roots 复验。

| policy | all ΔNDCG@20 | negative rows | large loss rows | rank1 demotion | test ΔNDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed scale 0.50 | +0.009368 | 522 | 126 | 1.47% | +0.002967 |
| fixed scale 0.75 | +0.009707 | 602 | 176 | 2.12% | +0.001599 |
| fixed scale 1.00 | +0.009282 | 680 | 235 | 2.79% | -0.000721 |
| gate t=0.15 | +0.012844 | 226 | 65 | 0.68% | +0.003658 |
| gate t=0.20 | +0.012654 | 221 | 65 | 0.68% | +0.003649 |
| gate t=0.50 | +0.012181 | 196 | 56 | 0.59% | +0.003670 |
| gate t=0.90 | +0.011929 | 173 | 52 | 0.53% | +0.003470 |
| gate t=0.95 | +0.011818 | 164 | 48 | 0.49% | +0.003699 |
| gate t=0.99 | +0.011417 | 146 | 43 | 0.42% | +0.003649 |

关键对比：

| bank | t=0.15 ΔNDCG@20 | t=0.99 ΔNDCG@20 | t=0.15 neg | t=0.99 neg |
| --- | ---: | ---: | ---: | ---: |
| q1 heldout | +0.032220 | +0.029168 | 37 | 27 |
| q1 specialist holdout | +0.017480 | +0.017581 | 1 | 0 |
| p12 test | -0.000467 | -0.000600 | 82 | 52 |
| p12 validation | +0.003424 | +0.002096 | 43 | 24 |
| q1 ood test | +0.010406 | +0.009936 | 10 | 8 |
| q1 ood validation | +0.013960 | +0.013137 | 18 | 18 |
| s20 test | +0.000007 | +0.001083 | 35 | 17 |
| s20 validation | +0.009576 | +0.005277 | 0 | 0 |

判断：

```text
在 broad roots 上，0.15 仍是 mean-quality 最优。
0.99 更保守，明显减少 negative/large-loss，但均值降低。
因此不应直接把 default 从 0.15 改成 0.99。
```

## Package v2 决策

S58 把最终决策固化为双 profile package。

| profile | threshold | S57 broad ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| quality_default | 0.15 | +0.012844 | 226 | 0.0068 | 0.0097 |
| conservative_noharm | 0.99 | +0.011417 | 146 | 0.0042 | 0.0064 |

推荐：

```text
默认评估/部署使用 quality_default。
高风险场景或 no-harm 优先场景显式使用 conservative_noharm。
```

S59 对 conservative_noharm 做 256-row smoke：

| metric | value |
| --- | ---: |
| rows | 256 |
| rerank rows | 230 |
| no-op rows | 26 |
| ΔNDCG@20 vs m6e_atom | +0.033695 |
| ΔMRR@20 vs m6e_atom | +0.047815 |
| loader/evaluator smoke | passed |

判断：

```text
package v2 的 conservative profile 可执行。
S59 是可执行性 smoke，不是新的 broad 质量结论。
```

## 最终建议

当前建议：

```text
保留 S31 atom transformer + S44b hidden gate。
保留 BM25 scalar ablation。
保留 residual scale 0.75。
使用 quality_default threshold=0.15 作为默认 profile。
提供 conservative_noharm threshold=0.99 作为显式 profile。
```

不建议：

```text
不建议回到固定 scale rerank。
不建议把 0.99 直接替换成全局 default。
不建议继续只调 runtime summary-feature gate。
不建议把 text reranker 当成最终形态；Qwen teacher/student 数据只作为监督来源和测试基准。
```

下一步：

```text
把 package v2 接入真实 serving/reader 入口做集成测试。
如果集成通过，再考虑是否针对 p12 / trec-dl 类负向 subgroup 训练更细的 gate。
```
