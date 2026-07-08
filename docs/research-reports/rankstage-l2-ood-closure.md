## 总体判断

当前 OOD 问题的核心不是 teacher 不够，也不是数据量不够，而是 **atom rerank head 在 ID synthetic holdout 上学会了 teacher-pseudo top1 imitation，但在 Q1 OOD 上没有学会 no-harm 与 human/weak qrel 语义**。

最直接的证据是：S32 full-data 的 ID delta 明显大于 S31，但 Q1 OOD test 从 S31 的 **+0.001582** 变成 S32 的 **-0.001914**；报告也明确指出“更多数据”本身不是解法，当前可接受 checkpoint 仍是 S31，不是 S32。

更关键的是，同一 OOD 上 teacher 仍然有稳定正向 headroom：S31 test 的 teacher mean ΔNDCG@20 是 **+0.040170**，student 只有 **+0.001582**；S32 test 的 teacher mean 仍是 **+0.040170**，student 反而变成 **-0.001914**。也就是说，S31 只吃到约 **3.9%** 的 teacher OOD headroom，S32 则是负迁移。

所以现在的状态可以压缩为：

```text
teacher on OOD:
  有明显正向信号。

student on ID:
  能学 teacher pseudo top1。

student on OOD:
  不稳定；尤其会把 base/teacher 已经排好的正例往后推。

验证体系:
  ID holdout 不能暴露 OOD no-harm failure。

下一步:
  不继续 S32 full-data。
  先做 OOD/no-harm 诊断闭环，再训练。
```

---

## 当前数据说明了什么

### 1. ID delta 和 OOD delta 已经脱钩

S28 是最极端例子：ID ΔNDCG@20 达到 **+0.195101**，但 Q1 OOD test 是 **-0.111871**。S32 也重复了同一模式：ID delta 从 S31 的 **+0.021498** 提到 **+0.055436**，但 OOD 从 **+0.001582** 退到 **-0.001914**。

这说明当前 synthetic holdout 主要验证的是“能不能复刻 Qwen pseudo top1”，而不是“能不能在 human/weak qrel OOD 上安全提升”。

### 2. S32 的主要退化不是没有好行，而是坏行增加

S31 vs S32 的逐 query 审计显示：

```text
S31 validation:
  negative rows = 38
  positive rows = 53
  mean ΔNDCG@20 = +0.002155

S32 validation:
  negative rows = 54
  positive rows = 35
  mean ΔNDCG@20 = -0.002629

S31 test:
  negative rows = 29
  positive rows = 43
  mean ΔNDCG@20 = +0.001582

S32 test:
  negative rows = 42
  positive rows = 29
  mean ΔNDCG@20 = -0.001914
```

S32 相比 S31，validation 坏行增加约 **42%**，test 坏行增加约 **45%**，同时好行减少。teacher 在这些 OOD 行上仍然稳定正向，所以问题在 student/head，不在 teacher 上限。

### 3. 最大退化集中在 human_qrel

row category 摘要显示，S32 最大退化来自 `human_qrel`：坏行从 S31 的 **41** 增到 S32 的 **69**，mean ΔNDCG@20 从 **+0.005103** 变成 **-0.002190**。

这很重要。它说明 S32 不是只在 weak label 或 noisy category 上变差，而是在最应该可信的 human qrel 上变差。训练目标和 human relevance 语义没有对齐。

### 4. 典型失败是“不该动却动了”

S33 top failures 的模式是：

```text
m6e_first_positive_rank = 1
teacher_first_positive_rank = 1
head_first_positive_rank = 2/3/4/5/10
```

也就是 base 和 teacher 已经把正例排在第一，但 atom head 仍然把它往后推。报告明确把这解释为“不稳定特征导致不必要重排”。

这也是当前最需要优先修的 failure mode。它不是普通 ranking 能力不足，而是 **no-op / preservation 行为缺失**。

### 5. S32 full-data 的分布更差

S32 的训练集被 NQ + HotpotQA 主导到 **86.4%**，其中 NQ 占 **49.5%**，HotpotQA 占 **36.9%**；FIQA、NFCorpus、SciDocs 合计不到 2.3%。相比之下，S31 balanced 把 NQ、CQADupStack、HotpotQA 各控制在约 27.1%，并保留小源。报告判断 S32 的问题不是数据量小，而是分布被高频 source family 主导。

这个现象符合典型 shortcut / group shift 问题：模型可以在平均 ID 指标上表现很好，但在小群体或分布变化下失败；Group DRO 的早期工作也正是针对“高 IID 平均表现但在 atypical groups 上失败”的问题。([arXiv][1])

### 6. positive position 分布也错位

S32 train 的 `positive@0` 是 **0.5280**，S32 eval 是 **0.5210**，而 OOD validation/test 的 `positive@0` 是 **0.6543 / 0.6566**。也就是说，S32 训练更强调“需要重排”的样本，但 OOD 中更多样本本来已经把正例排在第一。

这会诱导 head 形成“默认动一下”的倾向。对 OOD 来说，这种倾向是负资产。

---

## 我对根因的排序

### 第一根因：训练目标没有 no-op / no-harm 语义

当前训练目标没有显式区分：

```text
teacher wants to move
teacher agrees with base and should not move
teacher pseudo top1 is not qrel positive
base already has positive at rank1
```

报告已明确列出这一点。 这会导致 student 在所有 query 上都学一个统一的“重排函数”，而不是学一个条件策略：

```text
should_move?
if yes, move which positive?
if no, preserve base order.
```

### 第二根因：synthetic pseudo top1 与 OOD human/weak qrel 语义不一致

S31/S32 train/eval 是 `qwen_teacher_pseudo`，mean positive count = 1.0，teacher top 总是 positive；Q1 OOD 则是 human/weak qrel，mean positives 约 1.57–1.67，teacher_top_is_positive 约 0.96。

这会产生两个问题：

```text
1. 训练把 teacher top1 当成唯一正确答案。
2. OOD 中可能存在多个 qrel positive，且 qrel grade/语义不等价于 teacher pseudo top1。
```

所以 student 在 ID 上会学到“把唯一 pseudo positive 推到最前”，但在 OOD 上会把其他 human-positive 或 base-positive 挤下去。

### 第三根因：S32 full-data 放大 source/dataset shortcut

S32 的 NQ + HotpotQA 占比过高，会让 head 学到高频 dataset 的 pseudo top1 模式，弱化 FIQA/NFCorpus/Quora/MSMARCO 等风险域。分组结果也符合这个判断：S31 的改善来自更平衡的多源数据，而 S32 在 FEVER/HotpotQA 接近持平，却在 FIQA/NFCorpus/Quora 等小源或未覆盖源上更容易失效。

这类 spurious correlation 在 OOD 上常见：模型学到和训练标签相关但不稳定的特征，而不是可迁移的 relevance 信号；2024 的 spurious correlation survey 也把这类训练偏置导致的 OOD 失败作为核心问题之一。([arXiv][2])

### 第四根因：rank/BM25/scalar 特征可能被过度利用

报告列出的不稳定特征包括 source family、original rank、reciprocal/log rank、BM25 与 atom score 相对形态、pseudo positive 位置分布、teacher pseudo top1 与 human qrel 的一致性、query/doc atom overlap 的域特化模式。

这解释了为什么 S32 full-data 会出现“ID 更强、OOD 更差”：这些特征在 synthetic root 上高度有用，但在 Q1 OOD 上含义变了。

### 第五根因：验证集没有监控 base-correct demotion

S31/S32 eval 来自同一 synthetic root，标签仍是 Qwen pseudo positive；eval 只看 source_family_macro NDCG@20，没有约束 base-correct rows 的 demotion rate；synthetic eval 中 teacher top 永远是 label positive，无法暴露 teacher/base/qrel 三者不一致。

因此 S32 的 ID holdout 高分是“不可靠高分”。它没有测试当前真正失败的行为。

---

## 与前面 RankStage-L 结论的关系

前面的 RankStage-L 已经给出一个重要约束：OOD 不能 blanket rerank。Qwen4 base local20 blanket rerank 在 OOD 上整体只有 **+0.008433 ΔNDCG@20**，且 dataset 差异大；gated cascade 后 validation/test 才提升到 **+0.022822 / +0.021221**。

所以现在对 atom head 的要求不能只是：

```text
overall OOD delta > 0
```

而应该是：

```text
1. 不伤 base-correct rows。
2. 不伤 human_qrel。
3. 不在小源 family 上出现明显负值。
4. 能在 teacher-helpful rows 上吃到 teacher headroom。
5. 必须有 OOD-specific gate / no-op policy。
```

前面的 P15 也有同构问题：checkpoint 训练后产生 score/rank drift，把本应 fallback 的 query 错放进 depth100，或者把原 top20 正例推过边界。 S33 的 OOD failure 是同一类问题在 OOD 上放大：**student 学会了重排，但没学会什么时候不重排。**

---

## 当前应停止的方向

```text
1. 不继续 S32 full-data 直接扩训。
2. 不用 ID synthetic holdout 作为唯一 checkpoint selection。
3. 不用 source_family_macro NDCG@20 替代 no-harm monitor。
4. 不把 teacher pseudo top1 当唯一强正例。
5. 不把 Q1 OOD validation/test 放入训练。
6. 不直接加深网络或加大 teacher 解决当前问题。
7. 不上线 blanket atom head rerank。
```

尤其是第 6 点：当前 student 连小 teacher 的 OOD headroom 都没有吃到。先解决 student 的 no-harm、采样、特征稳定性，再讨论更强 teacher。

---

# 下一步实验计划：RankStage-L2 OOD Closure

我建议把下一阶段命名为：

```text
RankStage-L2 OOD Closure:
  balanced sampling
  no-harm monitor
  feature instability audit
  no-op/action-aware training
  OOD-specific gated package
```

目标不是立刻超过 P14，也不是立刻追 SOTA，而是先让 atom head 从“不稳定”变成“可诊断、可控、可逐步吃 teacher headroom”。

---

## Phase 0：固定 OOD 评估账本

先建立一个不可变 OOD registry。每个 query/slate 必须记录：

```text
query_id
dataset / family / row_category / label_source

base:
  base_order
  base_first_positive_rank
  base_ndcg@10/20

teacher:
  teacher_order
  teacher_first_positive_rank
  teacher_delta_ndcg@20
  teacher_top_is_qrel_positive
  teacher_vs_base_action:
    no_op
    helpful_move
    harmful_move
    ambiguous

student:
  head_order
  head_first_positive_rank
  head_delta_ndcg@20
  student_only_loss
  teacher_capture

features:
  original rank features
  BM25 scalar features
  atom score features
  source/dataset features if any
  positive position bucket
```

然后输出固定表：

```text
teacher headroom table
student capture table
base-correct demotion table
human_qrel-only table
family worst-case table
feature ablation table
```

S33 已经生成了 S31/S32 的 failure summary、per-query deltas 和 top failures，这些应作为 S34/S35/S36 的 baseline monitor。

---

## Phase 1：S34 balanced-full，但要拆成三组对照

S34 的原始目标是验证 S32 失败是否来自全量不均衡。报告建议保留 S32 全量候选池，但控制 family cap，不让 NQ + HotpotQA 超过 45–55%，并上采样 FIQA/NFCorpus/SciDocs/TREC-COVID。

我建议把 S34 拆成：

| run                   | 目的                     | 设计                                                                    |
| --------------------- | ---------------------- | --------------------------------------------------------------------- |
| S34a balanced-full    | 验证 source imbalance    | NQ=5000, HotpotQA=5000, CQADupStack=3254，小源保留/上采样                     |
| S34b position-matched | 验证 positive@0 mismatch | 让 train 的 positive@0 接近 OOD 的 0.65                                    |
| S34c group-balanced   | 验证 worst-group 稳定性     | 按 source_family × positive_position_bucket × teacher/base action 分层采样 |

S34 的目标不是超过 S32 ID，而是：

```text
Q1 OOD validation/test >= S31
human_qrel delta >= 0
base-correct demotion rate <= S31
worst major family 不出现明显负值
```

报告也明确说，S34 的验收可以允许 ID holdout 低于 S32，但 Q1 OOD 必须不低于 S31，base-correct demotion 必须低于 S31。

---

## Phase 2：S35 no-harm monitor 必须先落地

S35 是当前最关键的基础设施。monitor root 不参与训练，专门收集：

```text
base_first_positive_rank = 1
teacher_first_positive_rank = 1
human/weak qrel positive exists
```

指标：

```text
rank1_demotion_rate
mean ΔNDCG@20 on base_correct rows
bad_rows where head_first_positive_rank > base_first_positive_rank
large_loss_rate where ΔNDCG@20 <= -0.05
```

报告已经指出，S33 top failures 证明这个 monitor 必须存在。

我的建议是把 S35 升级成 checkpoint selection gate：

```text
任何 checkpoint 如果在 S35 上 rank1_demotion_rate > S31，
即使 ID delta 更高，也不进入 OOD test。
```

这会直接阻断 S32 这类“ID 更强但 OOD 更差”的 checkpoint。

---

## Phase 3：S36 feature instability ablation

S36 要回答的问题是：head 到底依赖了哪些在 ID 上有效、OOD 上失效的 shortcut。

报告建议四个 scoring-time ablation：

```text
full features
zero original_rank_norm / original_recip_rank / original_log_rank
zero bm25_norm / atom_minus_bm25
zero all scalar features, keep atom pools only
```

以及两个训练侧 ablation：

```text
train without original-rank scalar group
train without bm25 scalar group
```

验收不是 ID 最强，而是 Q1 OOD validation/test 不低于 S31，base-correct demotion 不高于 S31，family worst delta 不出现大幅负值。

我建议再加三组：

```text
S36c:
  remove source_family / dataset identity features if present.

S36d:
  feature dropout during training:
    randomly drop rank scalars / BM25 scalars / atom scalar summaries.

S36e:
  residual bounded scorer:
    final_score = base_score + clip(head_delta, -m, +m)
    m 按 query confidence 动态调节。
```

如果 `zero rank scalar` 后 OOD 变好但 ID 变差，说明 original-rank features 是 shortcut。处理方式不是永久删除，而是让它们只进入 gate/action head，不直接进入 ranking score，或使用 feature dropout 降低依赖。

---

## Phase 4：重新定义训练样本，不再只做 pseudo top1 imitation

下一轮训练数据应从普通 row 改成 counterfactual slate：

```yaml
query_id:
  candidates:
    doc_id
    original_rank
    qrel_label: human | weak | pseudo
    teacher_score
    teacher_rank
    base_rank
    head_rank
  labels:
    base_first_positive_rank
    teacher_first_positive_rank
    teacher_delta_ndcg20
    should_move: yes/no/ambiguous
    preserve_rank1: yes/no
    positive_position_bucket
    source_family
    row_category
```

关键是 `should_move`：

```text
should_move = yes:
  teacher improves NDCG and does not demote base positive.

should_move = no:
  base and teacher already agree, especially first positive rank = 1.

ambiguous:
  teacher top1 not qrel positive, or qrel has multiple positives and teacher changes grade ordering.
```

训练不能继续把所有 pseudo top1 都当同一种强正例。

---

## Phase 5：新 loss，显式学习 no-op 与 preservation

建议下一版 checkpoint 命名为 **S39 no-op-preservation student**。

Loss：

```text
L =
  1.0 * teacher_KL_on_helpful_rows
+ 1.0 * qrel_listwise_loss_on_human_or_weak_rows
+ 2.0 * rank1_preservation_loss
+ 1.5 * base_teacher_agree_noop_loss
+ 1.0 * group_balanced_worst_group_loss
+ 0.5 * feature_dropout_consistency_loss
+ 0.5 * score_calibration_loss
```

其中最重要的是两个 loss。

### rank1_preservation_loss

```text
if base_first_positive_rank == 1
and teacher_first_positive_rank == 1:
  require score(head, base_top_positive)
        >= max_score(non_positive_topK) + margin
```

这直接针对 S33 的 top failure。

### base_teacher_agree_noop_loss

```text
if base and teacher top1/top3 agree:
  student final top1/top3 should match or stay within safe permutation.
```

也就是让模型学会“不动也是正确动作”。

---

## Phase 6：加入 action head，而不是让 rank head 独自决定一切

建议把 student 改成双头：

```text
rank_head:
  给候选文档打分。

action_head:
  输出 no_op / local20_rerank / rerank_allowed。
```

OOD 先只允许两种动作：

```text
no_op:
  输出原 Q1 order。

local20_rerank:
  只重排原 top20，membership 不变。
```

暂时不建议 OOD depth100。前面的 OOD formal package 也是 gated local20，而不是 depth100。

Action labels：

```text
no_op:
  base_correct
  teacher_correct
  teacher_delta small or unsafe
  high demotion risk

local20_rerank:
  teacher improves top20 ordering
  no lost-hit
  base/teacher disagreement is beneficial
```

Package：

```text
if action_head == no_op:
  use Q1 original order
else:
  use student local20 rerank
```

这比纯 ranking score 更适合当前 OOD 问题，因为失败的主因是“不该重排时重排”。

---

## Phase 7：S37 difficulty-stratified split

S37 的目的是避免 holdout 与 train 在 difficulty 上同分布。报告建议按 teacher pseudo positive 的原始位置分桶：

```text
A: positive_at_0
B: positive_at_1_4
C: positive_at_5_9
D: positive_at_10_19
```

并在每个 source family 内强制 eval 包含足够 D 桶。

我建议额外加入两个 bucket：

```text
E: base_teacher_agree_at_1
F: teacher_moves_but_qrel_disagrees_or_multi_positive
```

因为当前 OOD failure 不是只由 difficulty 决定，还由 teacher/base/qrel 三者是否一致决定。

---

## Phase 8：S38 domain-transfer 与 strict-OOD 分离

如果增加 FEVER、MSMARCO、Quora 等 teacher synthetic 覆盖，不能再把对应 Q1 子集叫 strict OOD。报告建议把评估分成：

```text
domain-transfer eval:
  训练中出现过同 dataset family，但 query/doc split 不重合。

strict-OOD eval:
  完全未参与训练的数据集 family。
```

这一点必须执行，否则 OOD 指标会被污染。

推荐结构：

```text
train domains:
  NQ, HotpotQA, CQADupStack, TREC-COVID, FIQA, NFCorpus, SciDocs

domain-transfer eval:
  same family, query/doc disjoint

strict-OOD eval:
  held-out family，例如 Quora/MSMARCO/FEVER 中至少留一组完全不进训练

Q1 official OOD:
  永远只做最终验证，不参与调参
```

---

## Phase 9：考虑结构改动，但放在 S34–S36 之后

只有当 S34/S35/S36 证明采样和 no-harm 监测稳定后，再考虑结构改动。候选方向：

```text
1. residual ranker:
   不直接输出绝对分数，只输出 bounded delta。

2. action-gated reranker:
   先判断是否 no-op，再决定是否 rerank。

3. late-interaction atom head:
   不只用 pooled atom/scalar，而是保留 query-atom/doc-atom 局部交互。

4. group-DRO / worst-group weighting:
   按 source_family、row_category、positive_position_bucket 优化 worst-group。
```

神经 IR 的鲁棒性综述也把 OOD robustness 作为 dense retrieval 和 neural ranking 的核心问题之一，并强调需要专门的数据、指标和方法，而不是只看平均检索指标。([UvA FNWI Staff][3]) 另外，有工作显示给 neural reranker 增加 contextualized late interaction 可以提升 OOD 数据集上的平均表现；这对 atom head 的启发是，不要过度依赖单一 pooled score 或 scalar shortcut。([arXiv][4])

---

## 推荐实验矩阵

| 阶段   | 实验                               | 问题                         | 成功条件                      |
| ---- | -------------------------------- | -------------------------- | ------------------------- |
| S34a | balanced-full                    | S32 是否死于 source imbalance  | OOD ≥ S31，human_qrel ≥ 0  |
| S34b | position-matched                 | 是否死于 positive@0 mismatch   | base-correct demotion 下降  |
| S34c | group-balanced                   | 是否需要 worst-group 训练        | family worst delta 改善     |
| S35  | no-harm monitor                  | 验证能否暴露 rank1 demotion      | S32 被明确 reject            |
| S36a | scoring ablation                 | 哪些 scalar 是 shortcut       | ablation 后 OOD 改善则定位风险特征  |
| S36b | train ablation                   | 去掉 rank/BM25 shortcut 是否更稳 | OOD ≥ S31，ID 可下降          |
| S39  | no-op-preservation loss          | 能否修 rank1 demotion         | rank1_demotion ≤ S31      |
| S40  | action head                      | 能否学会 no-op/local20         | OOD package 稳定正向          |
| S41  | OOD gated package                | 能否超过 S31 并接近 teacher       | validation/test both pass |
| S42  | domain-transfer/strict-OOD split | 扩 domain 是否真泛化             | strict-OOD 不退化            |

---

## Promotion 标准需要分两层

### 诊断级 promotion

用于判断是否比 S31 更好：

```text
Q1 OOD validation/test ΔNDCG@20 >= S31
human_qrel rows delta >= 0
base-correct rank1_demotion_rate <= S31
negative rows <= S31
worst major family delta 不明显为负
```

这与 S33 报告给出的标准一致。

### 系统级 promotion

用于判断是否真的能替代现有 OOD gated package：

```text
Q1 formal OOD package ΔNDCG@20 > current gated Qwen4 local20 package
or at least reaches 70-80% of teacher OOD headroom

lost_hit@20/50/100 = 0/0/0
human_qrel-only delta > 0
base-correct rows mean delta >= 0
family worst-case above pre-defined floor
```

注意：S31 的 +0.001582 只是“当前可接受 checkpoint”，不是最终质量目标。现有 Qwen4 OOD gated package 已经在 validation/test 上有 **+0.022822 / +0.021221**，所以 atom head 最终应以这个量级为系统目标。

---

## 最小可执行下一步

```text
Step 1:
  固定 S33 OOD registry。
  输出 S31/S32 的 rank1 demotion、human_qrel、family worst-case、teacher capture rate。

Step 2:
  实现 S35 no-harm monitor。
  把它接入 checkpoint selection，不再只看 ID holdout。

Step 3:
  跑 S36 scoring-time ablation。
  定位 rank/BM25/scalar/source shortcut。

Step 4:
  跑 S34a/S34b/S34c。
  分别验证 source imbalance、positive@0 mismatch、group imbalance。

Step 5:
  基于结果训练 S39：
    balanced sampling
    no-op rows
    rank1 preservation loss
    teacher-helpful rows
    feature dropout

Step 6:
  加 S40 action head：
    no_op vs local20_rerank
    OOD 先不做 depth100。

Step 7:
  形成 S41 OOD gated student package。
  与 S31、S32、Qwen4 OOD gated package、teacher upper bound 同表比较。
```

最终判断：**当前 OOD 质量不行的主要原因是 student 学到了 teacher-pseudo 排序的可见表象，但没有学到 OOD human relevance、base-correct preservation 和 no-op action。** 下一轮应先修验证和 no-harm，再修采样和特征 shortcut，最后才继续扩大数据或改模型容量。

[1]: https://arxiv.org/abs/1911.08731?utm_source=chatgpt.com "Distributionally Robust Neural Networks for Group Shifts"
[2]: https://arxiv.org/html/2402.12715v2?utm_source=chatgpt.com "Spurious Correlations in Machine Learning: A Survey"
[3]: https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/liu-2024-robust-arxiv.pdf?utm_source=chatgpt.com "Robust Neural Information Retrieval: An Adversarial and ..."
[4]: https://arxiv.org/abs/2302.06589?utm_source=chatgpt.com "Improving Out-of-Distribution Generalization of Neural Rerankers with Contextualized Late Interaction"
