# RankStage-L2 S33 OOD 不稳定性回溯与监测计划

日期：2026-07-08

## 结论

当前最重要的判断不是继续扩大训练，而是先解释为什么 ID/holdout 有效、OOD 不稳定。

已有结果支持以下判断：

```text
1. atom transformer head 能学习 Qwen teacher pseudo 排序。
2. 训练/holdout 主要验证的是 teacher-pseudo top1 imitation。
3. Q1 OOD 验证的是 human/weak qrel 排序和 no-harm。
4. S32 full-data 的 ID holdout 更强，但 OOD 从 S31 的小正向转成负向。
5. 因此“更多数据”本身不是解法；采样、验证和 no-harm 监测才是下一步重点。
```
当前可接受的 checkpoint 仍是 S31，不是 S32：

```text
S31b Q1 OOD test delta NDCG@20 = +0.001582
S32b Q1 OOD test delta NDCG@20 = -0.001914
```

## 关键假设

本轮分析围绕三个可能性：

```text
A. 训练目标允许模型用不稳定特征完成任务。
B. ID/holdout 验证集没有暴露这种不稳定性。
C. OOD 中这些特征失效，导致 head 把本来已排好的正例往后移动。
```

这里的“不稳定特征”包括但不限于：

```text
source family / dataset prior
original rank / reciprocal rank / log rank
BM25 与 atom score 的相对形态
positive pseudo label 在 slate 中的位置分布
teacher pseudo top1 与 human qrel 的一致性
query/doc atom overlap 的训练域特化模式
```

## 固定基座

所有 S28-S32 atom reranker 训练冻结同一个 retriever：

```text
/home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
```

架构：

```text
M6E q192/d384 Stage-A from zero
PPLX 1024 input
16384 SAE atoms
shared query/doc dictionary
normalized sparse dot score_scale 20.0
```

训练时：

```text
retriever trainable parameters = 0
only atom rerank head trainable
```

## 实验回溯

| run | train rows | eval rows | best step | ID base NDCG@20 | ID head NDCG@20 | ID delta | Q1 OOD test delta NDCG@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S24a local20 | 5626 | 746 | 100 | 0.882265 | 0.899651 | +0.017386 | -0.006889 |
| S28a NQ synthetic | 19291 | 2143 | 400 | 0.608228 | 0.803329 | +0.195101 | -0.111871 |
| S29c mixed synthetic | 7407 | 1018 | 1500 | 0.761319 | 0.801934 | +0.040615 | -0.064286 |
| S29h mixed6 synthetic | 8079 | 1093 | 2000 | 0.755361 | 0.788659 | +0.033298 | -0.030638 |
| S31a mixed7 balanced | 11079 | 1593 | 500 | 0.786106 | 0.807604 | +0.021498 | +0.001582 |
| S32a mixed7 full | 39005 | 4334 | 500 | 0.736633 | 0.792069 | +0.055436 | -0.001914 |

直接读法：

```text
ID delta 与 OOD delta 不单调。
S28 ID 极强但 OOD 极差。
S32 ID delta 大于 S31，但 OOD 反而变负。
```

这说明当前 holdout 不是足够的泛化验证集。

## 训练数据分布

Synthetic root 原始规模：

| source | rows |
|---|---:|
| nq | 21434 |
| cqadupstack | 3616 |
| scidocs | 200 |
| trec-covid | 1363 |
| fiqa | 501 |
| nfcorpus | 246 |
| hotpotqa | 15979 |

S31 balanced 采样：

| source | train rows | train share |
|---|---:|---:|
| nq | 3000 | 27.1% |
| cqadupstack | 3000 | 27.1% |
| hotpotqa | 3000 | 27.1% |
| trec-covid | 1227 | 11.1% |
| fiqa | 451 | 4.1% |
| nfcorpus | 221 | 2.0% |
| scidocs | 180 | 1.6% |

S32 full 采样：

| source | train rows | train share |
|---|---:|---:|
| nq | 19291 | 49.5% |
| hotpotqa | 14381 | 36.9% |
| cqadupstack | 3254 | 8.3% |
| trec-covid | 1227 | 3.1% |
| fiqa | 451 | 1.2% |
| nfcorpus | 221 | 0.6% |
| scidocs | 180 | 0.5% |

S32 的问题不是数据量小，而是分布被 NQ + HotpotQA 主导到 86.4%。这会鼓励模型学习高频 source family 的 pseudo top1 规律，并稀释 FIQA/NFCorpus/Quora/MSMARCO 这类 OOD 风险区域。

## 监督语义差异

S31/S32 train/eval：

```text
row_category = sae_teacher_synthetic_unlabeled
label_source = qwen_teacher_pseudo
mean positive count per row = 1.0
teacher_top_is_positive = 1.0
```

Q1 OOD validation/test：

```text
row_category = human_qrel / bm25_sae_hit / weak_qrel / ...
label_source = human or weak qrel semantics
mean positive count per row ~= 1.57-1.67
teacher_top_is_positive ~= 0.96
```

这意味着：

```text
ID holdout 主要验证：能不能把 Qwen pseudo top1 放前面。
OOD 主要验证：能不能改善 human/weak qrel，同时不伤 base 已经正确的行。
```

当前训练目标没有显式区分：

```text
teacher wants to move
teacher agrees with base and should not move
teacher pseudo top1 is not qrel positive
base already has positive at rank1
```

## 位置分布差异

| split | positive@0 | positive@top5 | positive@top10 | mean positives |
|---|---:|---:|---:|---:|
| S31 train | 0.6267 | 0.8733 | 0.9410 | 1.0 |
| S31 eval | 0.6039 | 0.8550 | 0.9322 | 1.0 |
| S32 train | 0.5280 | 0.8326 | 0.9236 | 1.0 |
| S32 eval | 0.5210 | 0.8214 | 0.9172 | 1.0 |
| OOD validation | 0.6543 | 0.6845 | 0.6955 | 1.67 |
| OOD test | 0.6566 | 0.6840 | 0.6941 | 1.57 |

S32 full 训练把 positive@0 降到 0.52，显著低于 Q1 OOD 的 0.65。它更强调“需要重排”的样本，但 OOD 中许多样本 base 已经把正例放在前面。结果可能是 head 在 OOD 里产生过多不必要移动。

## OOD 分组走势

Validation Q1 OOD delta NDCG@20：

| family | rows | S28 | S29c | S29h | S31 | S32 |
|---|---:|---:|---:|---:|---:|---:|
| argument_failure:nfcorpus | 26 | +0.015708 | -0.008581 | +0.020078 | +0.029506 | -0.019129 |
| beir_qa_fact:fever | 117 | -0.149196 | -0.061644 | -0.024449 | +0.009424 | +0.002673 |
| beir_qa_fact:hotpotqa | 255 | -0.218264 | -0.111346 | -0.077925 | +0.002435 | +0.001857 |
| c6_continuity:quora | 219 | -0.008142 | -0.009634 | -0.003965 | -0.001218 | +0.000009 |
| entity_finance:fiqa | 25 | -0.104059 | -0.091026 | -0.019398 | +0.005481 | -0.082788 |
| web_search_weak:msmarco | 43 | -0.138018 | -0.020211 | -0.017166 | -0.008583 | +0.000000 |

Test Q1 OOD delta NDCG@20：

| family | rows | S28 | S29c | S29h | S31 | S32 |
|---|---:|---:|---:|---:|---:|---:|
| argument_failure:nfcorpus | 19 | +0.027771 | +0.014028 | +0.023540 | +0.011346 | +0.001583 |
| beir_qa_fact:fever | 104 | -0.172667 | -0.044940 | -0.033870 | +0.000416 | +0.001501 |
| beir_qa_fact:hotpotqa | 249 | -0.195894 | -0.148703 | -0.069794 | +0.000153 | -0.000596 |
| c6_continuity:fiqa | 22 | -0.022515 | -0.011683 | -0.002222 | -0.002222 | +0.002461 |
| c6_continuity:quora | 222 | -0.008784 | -0.007961 | -0.007416 | -0.000853 | -0.003159 |
| entity_finance:fiqa | 20 | -0.025441 | -0.016949 | +0.030624 | +0.021619 | -0.024124 |
| web_search_weak:msmarco | 49 | -0.180349 | -0.020164 | -0.004784 | -0.000114 | -0.001126 |

读法：

```text
S31 的改善来自更平衡的多源数据，而不是更大数据。
S32 在 FEVER/HotpotQA 仍接近持平，但在 FIQA/NFCorpus/Quora 等小源或未覆盖源上更容易失效。
```

## S33 逐 query OOD 审计

输出：

```text
/home/huoju/leask/runs/rankstage-l2-s33-ood-instability-analysis-v1/s31_mixed7_balanced/
/home/huoju/leask/runs/rankstage-l2-s33-ood-instability-analysis-v1/s32_mixed7_full/
```

S31 vs S32：

| run | rows | negative rows | positive rows | zero rows | mean delta NDCG@20 | teacher mean delta NDCG@20 |
|---|---:|---:|---:|---:|---:|---:|
| S31 validation | 729 | 38 | 53 | 638 | +0.002155 | +0.044600 |
| S31 test | 693 | 29 | 43 | 621 | +0.001582 | +0.040170 |
| S32 validation | 729 | 54 | 35 | 640 | -0.002629 | +0.044600 |
| S32 test | 693 | 42 | 29 | 622 | -0.001914 | +0.040170 |

S32 不是没有 teacher headroom。teacher 在同一 OOD 上仍然稳定正向，但 S32 增加了坏行并减少了好行。

Row category 摘要：

| run | row_category | rows | bad rows | mean delta NDCG@20 |
|---|---|---:|---:|---:|
| S31 | human_qrel | 780 | 41 | +0.005103 |
| S31 | bm25_sae_hit | 530 | 22 | -0.001070 |
| S31 | weak_qrel | 92 | 2 | -0.004072 |
| S32 | human_qrel | 780 | 69 | -0.002190 |
| S32 | bm25_sae_hit | 530 | 24 | -0.002775 |
| S32 | weak_qrel | 92 | 1 | -0.000600 |

S32 最大的退化是 human_qrel：坏行从 41 增到 69，均值从 +0.0051 变成 -0.0022。

典型失败样式：

```text
S31/S32 的 top failures 大量是：
  m6e_first_positive_rank = 1
  teacher_first_positive_rank = 1
  head_first_positive_rank = 2/3/4/5/10

也就是 base 和 teacher 都已经把正例排在第一，
但 head 仍然把正例往后推。
```

这直接支持“不稳定特征导致不必要重排”的假设。

## 为什么验证集没有暴露

主要原因：

1. S31/S32 eval 是从同一 synthetic root 切出来的 holdout；标签仍是 Qwen pseudo positive。
2. eval source family 分布随训练采样变化，S32 eval 也被 NQ + HotpotQA 主导。
3. eval 只看 source_family_macro NDCG@20，没有单独约束 base-correct rows 的 demotion rate。
4. synthetic eval 中 teacher top 永远是 label positive，无法暴露 teacher/base/qrel 三者不一致。
5. OOD 中 positive 多于一个，human qrel 和 weak qrel 的 graded semantics 与 pseudo top1 不同。

因此 S32 的 holdout 更高不可靠：

```text
S32 ID delta = +0.055436
S32 OOD test delta = -0.001914
```

## 下一步实验设计

### S34 balanced-full

目标：验证 S32 失败是否来自全量不均衡，而不是总数据变大。

设计：

```text
保留 S32 的全量候选池。
每个 family 设置 cap 或采样权重。
不要让 NQ + HotpotQA 超过 45-55%。
FIQA/NFCorpus/SciDocs/TREC-COVID 小源全部保留并上采样。
```

建议初始采样：

| family | target rows |
|---|---:|
| nq | 5000 |
| hotpotqa | 5000 |
| cqadupstack | 3254 |
| trec-covid | 1227 |
| fiqa | 451, repeated or weighted |
| nfcorpus | 221, repeated or weighted |
| scidocs | 180, repeated or weighted |

验收：

```text
ID holdout 可以低于 S32，但 Q1 OOD 必须不低于 S31。
base-correct demotion rate 必须低于 S31。
```

### S35 no-harm monitor split

目标：让验证集暴露“base 和 teacher 已经正确，head 不应移动”的失败。

构造一个固定 monitor root，不参与训练：

```text
base_first_positive_rank = 1
teacher_first_positive_rank = 1
human/weak qrel positive exists
```

关键指标：

```text
rank1_demotion_rate
mean_delta_ndcg@20 on base_correct rows
bad_rows where head_first_positive_rank > base_first_positive_rank
large_loss_rate(delta_ndcg@20 <= -0.05)
```

S33 top failures 已经证明这个 monitor 必须存在。

### S36 instability feature ablation

目标：定位模型是否依赖不稳定 scalar/rank 特征。

需要比较四种 scoring-time ablation：

```text
full features
zero original_rank_norm/original_recip_rank/original_log_rank
zero bm25_norm/atom_minus_bm25
zero all scalar features, keep atom pools only
```

如果 OOD 改善、ID 下降，说明 scalar/rank prior 是不稳定来源。

同时训练侧做两种 ablation：

```text
train without original-rank scalar group
train without bm25 scalar group
```

验收不是 ID 最强，而是：

```text
Q1 OOD validation/test delta >= S31
base-correct demotion rate <= S31
family worst delta 不出现大幅负值
```

### S37 difficulty-stratified split

目标：避免 holdout 和 train 在 difficulty 上同分布。

按每行 teacher pseudo positive 的原始位置分桶：

```text
bucket A: positive_at_0
bucket B: positive_at_1_4
bucket C: positive_at_5_9
bucket D: positive_at_10_19
```

每个 source family 内按 bucket 切 train/eval，并强制 eval 包含足够 D 桶。

监测：

```text
per_bucket ID delta
per_bucket OOD proxy delta
per_bucket rank1 demotion
```

### S38 domain coverage without contaminating strict OOD

目标：增加 FEVER/MSMARCO/Quora 等 teacher synthetic 覆盖，但不破坏 OOD 判断。

需要把评估分成两层：

```text
domain-transfer eval:
  训练中出现过同 dataset family，但 query/doc split 不重合。

strict-OOD eval:
  完全未参与训练的数据集 family。
```

如果把 FEVER/Quora/MSMARCO 放入训练，就不能再把对应 Q1 子集称为严格 OOD；它们只能作为 domain-transfer monitor。必须另留未训练 family 作为 strict OOD。

## 抽样策略

下一轮训练 batch 不应只随机从 merged rows 采样。建议按以下维度分层：

```text
source_family
label_source: qwen_pseudo / human_qrel / weak_qrel
positive position bucket
teacher_vs_base bucket
base_correct_noharm bucket
teacher_helped_but_student_hurt bucket
```

推荐 batch 配比：

```text
35% teacher-helpful rows: teacher improves over M6E
25% no-op/no-harm rows: base and teacher already agree
20% hard rerank rows: pseudo positive original rank >= 5
10% small-family oversample: FIQA/NFCorpus/SciDocs/TREC-like
10% OOD-proxy monitor-like rows, only if train split is query-disjoint
```

注意：真正的 Q1 OOD validation/test 不能进入训练。若使用同 dataset 的 train split 生成 synthetic，则必须把评估命名为 domain-transfer，而不是 strict OOD。

## 监测指标

每个训练 run 必须输出以下表，作为 promotion gate：

### ID imitation

```text
overall ID delta vs M6E
source_family_macro ID delta
teacher capture rate = head_delta / teacher_delta
best_step and post-best decay
```

### No-harm

```text
base_correct rows:
  mean delta NDCG@20
  rank1_demotion_rate
  large_loss_rate <= -0.05
  head_first_positive_rank - base_first_positive_rank

teacher_base_agree rows:
  same metrics
```

### OOD / domain transfer

```text
validation/test NDCG@20 delta
validation/test NDCG@10 delta
positive rows / negative rows / zero rows
worst source_family mean delta
worst row_category mean delta
human_qrel-only delta
bm25_sae_hit-only delta
weak_qrel-only delta
```

### Feature instability

```text
full vs scalar-ablation OOD delta
rank-feature ablation delta
bm25-feature ablation delta
atom-only score delta
```

### Sampling drift

```text
source_family train share
eval share
OOD share
positive@0 / top5 / top10
mean positives per row
label_source counts
row_category counts
```

## 立即可用的审计文件

S33 已生成：

```text
/home/huoju/leask/runs/rankstage-l2-s33-ood-instability-analysis-v1/s31_mixed7_balanced/rankstage_l2_atom_transformer_ood_failure_summary.json
/home/huoju/leask/runs/rankstage-l2-s33-ood-instability-analysis-v1/s31_mixed7_balanced/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl
/home/huoju/leask/runs/rankstage-l2-s33-ood-instability-analysis-v1/s31_mixed7_balanced/rankstage_l2_atom_transformer_ood_top_failures.jsonl

/home/huoju/leask/runs/rankstage-l2-s33-ood-instability-analysis-v1/s32_mixed7_full/rankstage_l2_atom_transformer_ood_failure_summary.json
/home/huoju/leask/runs/rankstage-l2-s33-ood-instability-analysis-v1/s32_mixed7_full/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl
/home/huoju/leask/runs/rankstage-l2-s33-ood-instability-analysis-v1/s32_mixed7_full/rankstage_l2_atom_transformer_ood_top_failures.jsonl
```

这些文件应作为下一轮 S34/S35/S36 的 baseline monitor。

## 下一步决策

建议顺序：

```text
1. 不继续 S32 full-data 路线。
2. 先做 S34 balanced-full，验证不均衡是否是主因。
3. 同时加入 S35 no-harm monitor，不再只看 ID source_family_macro。
4. 再做 S36 scalar/rank feature ablation，定位不稳定特征。
5. 只有当 S34/S35/S36 的 OOD/no-harm 监测稳定后，才考虑更深网络或 gate。
```

当前 promotion 标准：

```text
新 checkpoint 必须同时满足：
  Q1 OOD validation/test delta >= S31
  human_qrel rows delta >= 0
  base_correct rank1_demotion_rate 不高于 S31
  worst major source_family delta 不出现显著负值
```
