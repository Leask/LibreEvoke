**hidden gate 证明了“能绕过风险”，但没有证明“模型学对了排序特征”。** 现在不应把 gate 作为主路线，而应把它降级为诊断参照：它告诉我们哪些 row 不稳定，但下一步的目标是解释为什么这些 row 不稳定，以及如何让 rank head 本身在 OOD 上学对。

我的修正判断是：

```text
当前核心问题不是：
  缺一个更强 gate。

当前核心问题是：
  rank head 在 ID/synthetic 上可以拟合 teacher-pseudo 目标，
  但这个目标允许它依赖 BM25/source/rank/position/pseudo-label 等不稳定特征；
  现有 validation 又没有把这些不稳定性显性化；
  到 OOD human/weak qrel 上，这些特征失效，导致不必要重排和正例 demotion。
```

S33 报告已经把这三个假设列得很清楚：训练目标允许不稳定特征完成任务；ID/holdout 没有暴露；OOD 中这些特征失效后会把本来排好的正例往后移动。报告列出的高风险特征包括 source family、原始 rank、BM25 与 atom score 的相对形态、pseudo positive 位置分布、teacher pseudo top1 与 human qrel 的一致性、以及 domain-specific atom overlap。

---

## 现在已经确定的事实

### 1. ID 拟合能力不是问题

S28/S32 都能在 ID 上取得明显收益，但 OOD 变差。S28 ID ΔNDCG@20 是 **+0.195101**，Q1 OOD test 是 **-0.111871**；S32 ID ΔNDCG@20 是 **+0.055436**，但 Q1 OOD test 是 **-0.001914**，而 S31 ID 较低却 OOD 小幅正向。这个非单调关系说明：**ID holdout 分数不是当前模型泛化质量的可靠 proxy。** 

### 2. BM25 scalar shortcut 已经被强烈定位

S35/S36 中，S31 原始 scoring 是 **+0.001876 / 67 negative rows**；去掉 BM25 scalar 后变成 **+0.011304 / 35 negative rows**；去掉 rank scalar 反而变差。报告也明确判断 BM25 scalar 在 ID 上可用，但在 OOD 上成为 shortcut。

但同时，S34a BM25-free retraining 失败，OOD mean **-0.008199**，negative rows 120；S37a no-op/action-aware retraining 也失败，OOD mean **-0.005015**。这说明问题不是“删除 BM25 一项特征就结束”，而是训练目标和验证设计会继续诱导模型找其他 shortcut。

### 3. OOD 失败主要是“不该动却动了”

S33 的逐 query 审计显示，S32 在同一 OOD 上不是没有 teacher headroom，teacher mean ΔNDCG@20 仍然约 **+0.040170**，但 student test 变成 **-0.001914**。human_qrel 行从 S31 的 **+0.005103 / 41 bad rows** 退化到 S32 的 **-0.002190 / 69 bad rows**。典型失败是 base 和 teacher 都把正例排在第 1，但 head 把它推到第 2/3/4/5/10。

这不是普通 ranking underfit，而是 **preservation / no-op semantics 没有学到**。

### 4. 训练分布和 OOD 分布不匹配

当前训练目标没有区分 teacher 想移动、teacher 与 base 一致、teacher pseudo top1 不是 qrel positive、base 已经 rank1 positive 等情况。S32 train 的 positive@0 是 **0.5280**，OOD validation/test 是 **0.6543 / 0.6566**；S32 更像在训练“需要移动”的场景，而 OOD 中很多 row 本来已经正确。

### 5. 验证集没有暴露机制错误

S31/S32 eval 从同一 synthetic root 切出，标签仍是 Qwen pseudo positive；eval 没有单独约束 base-correct demotion；synthetic eval 中 teacher top 永远是 label positive，无法暴露 teacher/base/qrel 三者不一致。报告明确指出因此 S32 的高 ID holdout 分数不可靠。

---

# 新主线：Root-Cause OOD Closure，不用 gate 作为主解

下一阶段建议命名为：

```text
RankStage-L2-RC:
  root-cause OOD feature audit
  validation reconstruction
  counterfactual feature tests
  invariant / preservation-aware rank-head training
  gate only as final optional wrapper
```

核心原则：

```text
1. 不用 hidden gate 作为下一轮主效果目标。
2. 不把 t=0.15 / t=0.99 作为主要 promotion。
3. 不继续只看 ID synthetic holdout。
4. 不继续盲目 retrain。
5. 先证明模型到底依赖了哪些不稳定特征。
6. 再修改训练目标和数据。
7. 最后才考虑 gate 是否还能叠加收益。
```

---

## Phase 0：把 hidden gate 改成诊断工具

hidden gate 先不用于 package promotion，而用于标记两类 row：

```text
gate_would_accept:
  hidden gate 认为可以 rerank。

gate_would_reject:
  hidden gate 认为应 no-op。
```

然后分析：

```text
1. gate_reject 中，rank head 到底依赖了什么特征导致失败？
2. gate_accept 中，rank head 的有效信号是什么？
3. gate_reject 与 gate_accept 在 BM25、rank、source、positive@0、atom overlap 上有什么差异？
```

目标不是训练 gate，而是利用 gate 的成功把 **failure distribution** 切出来。S44b 已证明 hidden/slate gate 能同时改善均值和风险，说明它捕捉到了某些 rank head 自身不稳定性的内部表征；现在要反向解释这些表征对应的输入特征和训练模式。

---

## Phase 1：数据集审计，先回答“训练集到底奖励了什么”

构建一个统一的 `ood_root_cause_registry`，每个 query/slate 记录：

```yaml
query_id:
  source_family
  dataset
  label_source: qwen_pseudo | human_qrel | weak_qrel
  row_category
  split: train | id_eval | domain_transfer | strict_ood

candidate_stats:
  positive_count
  positive@0
  positive@top5
  positive@top10
  teacher_top_is_qrel_positive
  base_first_positive_rank
  teacher_first_positive_rank
  head_first_positive_rank

feature_stats:
  bm25_top1
  bm25_margin_top1_top2
  bm25_vs_atom_delta
  original_rank_features
  atom_overlap_top1
  atom_overlap_margin
  source_specific_atom_mass
  high_df_atom_mass
  slate_entropy
  doc_length
  query_length

outcomes:
  id_teacher_loss
  id_qrel_loss_if_available
  ood_delta_ndcg20
  rank1_demotion
  large_loss
  student_only_loss
  teacher_helped_student_hurt
```

输出四个表：

```text
A. train/eval/OOD distribution alignment
B. feature → pseudo-label predictability
C. feature → human/weak qrel predictability
D. feature → OOD failure predictability
```

特别要量化：

```text
P(label = pseudo top1 | BM25 rank = 1)
P(label = pseudo top1 | original rank = 1)
P(label = pseudo top1 | source_family)
P(human qrel positive | same feature)
P(rank1 demotion | same feature)
```

如果某个特征对 pseudo label 很强、对 human qrel 弱，且对 OOD demotion 强，那就是核心 shortcut。

---

## Phase 2：单特征 probe，不训练大模型

在重新训练 rank head 前，先训练或计算一组非常小的 probe：

```text
probe_bm25:
  只用 BM25 scalar / BM25 margin 排序。

probe_rank:
  只用 original_rank / reciprocal_rank / log_rank。

probe_atom_dot:
  只用 atom sparse dot / atom overlap。

probe_source_prior:
  只用 source_family / dataset prior。

probe_scalar_all:
  只用所有 scalar，不用 atom token/hidden。

probe_atom_only:
  只用 atom token/pool，不用 BM25/rank/source scalar。

probe_hidden_only:
  只用 S31 hidden/slate pooled representation。
```

每个 probe 同时评估：

```text
ID pseudo holdout
domain-transfer human/weak qrel
strict-OOD
base-correct no-harm monitor
human_qrel-only
teacher-helpful rows
teacher-base-agree rows
```

判断标准：

```text
如果 probe_bm25 在 ID 强、OOD 负：
  BM25 shortcut 成立。

如果 probe_source_prior 在 ID 强、OOD 负：
  source/dataset shortcut 成立。

如果 probe_rank 在 OOD 不差：
  rank feature 可能是稳定 prior，不应一刀切删。

如果 atom_only OOD 稳但 ID 低：
  说明 atom channel 更稳，但训练目标诱导 scalar shortcut。

如果 scalar_all 接近 full model：
  transformer head 可能没有学到足够 atom interaction，只是在读 scalar。
```

这一步必须做，因为 S36 只说明 “zero BM25 at scoring time 有效”，还没有解释模型训练时到底如何利用 BM25，以及 BM25 与 atom/rank/source 的交互。

---

## Phase 3：counterfactual feature stress test

对同一 slate 做不改变 qrel 的特征扰动，观察 rank head 输出是否剧烈变化。

实验组：

```text
CF1: BM25 permutation within slate
  每个 query 内随机打乱 BM25 scalar，atom/token 不变。

CF2: BM25 source-conditional permutation
  只在同 source_family 内打乱 BM25，避免分布过度异常。

CF3: BM25 clipping
  把 BM25 margin top1-top2 clip 到训练分布中位数。

CF4: rank scalar permutation
  打乱 original_rank_norm / reciprocal_rank / log_rank。

CF5: source metadata masking
  如果存在 source/dataset embedding 或 one-hot，置空或打乱。

CF6: positive-position rebalancing
  对 positive@0 / positive@1-4 / positive@5+ 分桶分别测敏感性。

CF7: atom source-specific mask
  mask 掉 source-family mutual information 最高的 top atoms。
```

输出：

```text
Δscore_top_positive
Δhead_first_positive_rank
ΔNDCG@20
rank1_demotion_change
large_loss_change
teacher-student rank correlation change
```

关键不是哪个 setting 指标最高，而是看：

```text
模型对 label-invariant perturbation 是否过敏。
```

如果 BM25 打乱后 ID 掉很多、OOD 反而好，说明训练目标确实奖励了 BM25 shortcut。
如果 source metadata masking 后 OOD 好，小源 family 变好，说明 source prior 是 shortcut。
如果 atom source-specific mask 后 OOD 好，说明部分 atom 不是语义 relevance atom，而是 domain marker。

---

## Phase 4：重建验证集，不再让 ID holdout 逃避问题

当前 ID holdout 的主要问题是它只验证 pseudo top1 imitation。下一轮至少需要 6 个 validation surface：

```text
V0: original synthetic ID holdout
  只作为 imitation smoke，不作为 promotion。

V1: source-balanced synthetic holdout
  每个 source_family cap，避免 NQ/HotpotQA 主导。

V2: positive-position-stratified holdout
  positive@0 / 1-4 / 5-9 / 10-19 均衡。

V3: base-teacher-agree no-op monitor
  base_first_positive_rank = 1
  teacher_first_positive_rank = 1
  human/weak qrel positive exists。

V4: teacher-base-conflict monitor
  teacher moves, but qrel/human label 不一定支持 teacher top1。

V5: domain-transfer human/weak qrel
  训练中出现过同 family，但 query/doc split 完全不重叠。

V6: strict-OOD family holdout
  完全未参与训练的数据集 family。
```

S33 已经建议 S35 no-harm monitor：固定构造 base_first_positive_rank=1、teacher_first_positive_rank=1、human/weak qrel positive exists 的 monitor，并监控 rank1_demotion、base-correct rows 的 ΔNDCG@20 和 large loss。这个应该从“建议指标”升级为 checkpoint selection 的硬条件。

---

## Phase 5：标签语义修复，不再把 pseudo top1 当唯一真值

当前训练目标没有显式区分：

```text
teacher wants to move
teacher agrees with base and should not move
teacher pseudo top1 is not qrel positive
base already has positive at rank1
```

这正是报告指出的目标缺陷。

新的 label schema 应该是：

```yaml
row_label:
  qrel_positives:
    - doc_id
    - grade
    - label_source: human | weak | pseudo
  teacher_distribution:
    doc_id -> score/rank
  base_order:
    doc_id -> rank
  action_semantics:
    preserve
    rescue
    reorder_within_topk
    teacher_conflict
    unknown
```

训练目标不应该是：

```text
maximize teacher pseudo top1 only
```

而应分场景：

```text
preserve rows:
  base 和 teacher 都把 qrel positive 放在 rank1/top3。
  目标：不要 demote，不强制制造排序变化。

rescue rows:
  base 排错，teacher 把 qrel positive 前移。
  目标：学习 teacher 的移动。

teacher_conflict rows:
  teacher top1 与 human/weak qrel 不一致，或多 positive 中 teacher 只偏好一个。
  目标：降低 teacher 权重，用 qrel/listwise label。

ambiguous rows:
  label weak 或多正例不完整。
  目标：不作为强 CE denominator。
```

这不是 gate，而是 **训练目标内的语义分解**。

---

## Phase 6：不依赖 gate 的 rank head 训练矩阵

下一轮训练应是小矩阵、可解释、逐步加约束。建议命名为 S60–S67：

### S60：S31 reproduction + full audit

目的：确认训练/eval pipeline 可复现 S31。

```text
features: original S31
loss: original
selection: old ID holdout + new V1-V6 monitor
output: full root-cause registry
```

成功标准不是提升，而是指标可复现，并能在 V3/V5/V6 复现 S31 的 failure pattern。

---

### S61：BM25 feature causal test

目的：区分“BM25 是 scoring shortcut”还是“训练整体依赖 BM25 分布”。

```text
S61a: train full, eval zero BM25
S61b: train zero BM25, eval zero BM25
S61c: train BM25 dropout p=0.5, eval full/zero/permuted
S61d: train BM25 randomized within source, eval normal OOD
S61e: train atom-only, no scalar
```

关键指标：

```text
ID pseudo delta
V3 no-op monitor
human_qrel-only
strict-OOD
rank1 demotion
feature perturbation sensitivity
```

预期解释：

```text
如果 S61b 仍失败：
  仅删除 BM25 不够，模型转向其他 shortcut。

如果 S61c 稳定：
  feature dropout / invariance 比 hard deletion 更合适。

如果 S61e OOD 稳但效果低：
  atom channel 是稳定底座，但需要更好的 listwise/qrel loss。
```

S34a BM25-free retraining 已经失败，因此 S61b 不是“期待它成功”，而是作为对照来确认是否存在替代 shortcut。

---

### S62：rank/source shortcut test

```text
S62a: remove source/dataset features, if present
S62b: source-family balanced batch
S62c: source-family adversarial head / gradient reversal
S62d: train without rank scalars
S62e: rank scalar dropout
S62f: rank scalar monotonic regularization
```

这里不要默认 rank 特征坏。S36 已经显示 zero rank 变差，说明 rank prior 可能提供稳定信息。 需要测的是：

```text
rank feature 是稳定 prior？
还是只在特定 positive-position/source 组合里变成 shortcut？
```

如果 rank feature 稳定，可以保留，但要约束它不能压过 atom relevance。

---

### S63：positive-position matched training

目的：修复 S32 “默认想移动”的倾向。

```text
train distribution target:
  positive@0 ≈ OOD 0.65
  positive@top5/top10 分桶与 OOD 对齐
  mean positives 不强行等于 1.0，允许多 positive label
```

训练集按桶采样：

```text
30% positive@0 preserve rows
25% positive@1-4 mild reorder
20% positive@5-9 rescue
15% positive@10-19 hard rescue
10% small-family / strict-OOD-proxy rows
```

这一步直接针对 S32：S32 train positive@0 只有 0.5280，而 OOD test 是 0.6566；训练过多“需要重排”的场景会诱导 OOD 不必要移动。

---

### S64：preservation-aware loss，不是 no-op gate

目标：让模型自己学会“不动也是正确排序”。

```text
L =
  L_teacher_KL_on_rescue_rows
+ L_qrel_listwise_on_human_weak_rows
+ L_preserve_rank1
+ L_preserve_top3
+ L_invariance_BM25_rank_dropout
+ L_group_balanced
```

关键 loss：

```text
L_preserve_rank1:
  if base_first_positive_rank == 1
  and teacher_first_positive_rank == 1:
      score(base_top_positive)
      >= max_score(non_positive_topK) + margin

L_teacher_KL_on_rescue_rows:
  只在 teacher 改善 qrel NDCG 且不造成 demotion 的 rows 上强拟合 teacher。

L_qrel_listwise:
  human/weak qrel rows 用多正例 listwise，不把 pseudo top1 当唯一正例。

L_invariance:
  同一 slate 在 BM25/rank scalar dropout 或 permutation 下，top positive rank 不应大幅变化。
```

这不是 gate。它改变的是 rank head 学到的函数。

---

### S65：group-balanced / worst-group training

分组不只按 source_family，还要按：

```text
source_family
label_source
positive_position_bucket
teacher_vs_base_action
base_correct_noharm
BM25_atom_disagreement_bucket
high_source_specific_atom_mass_bucket
```

训练策略：

```text
S65a: group-balanced ERM
S65b: worst-group reweighting
S65c: per-group early stopping
S65d: group-balanced + preservation loss
```

每个 checkpoint 输出：

```text
overall ID imitation
worst-group V3/V5/V6
human_qrel-only
strict-OOD
rank1 demotion
large-loss
```

如果 average 提升但 worst-group 退化，直接 reject。

---

### S66：atom-level shortcut audit

BM25 不是唯一可能 shortcut。需要检查 atom 本身是否带 domain marker。

对每个 atom 计算：

```text
MI(atom_active, source_family)
MI(atom_active, label_source)
MI(atom_active, human_qrel_positive)
MI(atom_active, pseudo_top1)
failure_enrichment(atom)
```

然后做：

```text
S66a: mask top source-specific atoms at scoring
S66b: mask high-DF atoms
S66c: atom dropout during training
S66d: split atom features into semantic-stable vs source-specific groups
```

判断：

```text
如果 source-specific atom mask 改善 OOD：
  atom representation 中存在 domain shortcut，rank head 需要 atom dropout / domain-adversarial regularization。

如果 mask 后 OOD 和 ID 都下降：
  这些 atom 是真实语义信号，不应删除。
```

---

### S67：clean validation selection

最终 checkpoint selection 不再用 single ID holdout，而是：

```text
must pass:
  V0 ID imitation not collapse
  V1 source-balanced not worse than S31
  V2 positive-position buckets stable
  V3 no-op monitor rank1 demotion <= S31
  V5 domain-transfer human_qrel >= 0
  V6 strict-OOD >= S31
  human_qrel-only >= 0
  worst source_family above floor
```

S33 报告也明确要求每个 run 输出 ID imitation、no-harm、OOD/domain transfer、feature instability、sampling drift 等表；这些应成为 promotion gate，而不是补充日志。

---

## 我会优先验证的根因排序

### 根因 1：BM25 与 atom score 相对形态被当成捷径

证据最强。zero BM25 at scoring 显著改善 OOD；BM25-free retraining 失败说明模型会找替代路径。下一步要做 BM25 permutation/dropout/invariance，而不是只做 hard deletion。

### 根因 2：pseudo top1 目标与 human/weak qrel 语义不一致

S31/S32 train/eval 是 pseudo top1 imitation；OOD 是 human/weak qrel，多正例更多。S33 已指出 synthetic eval 中 teacher top 永远是 label positive，无法暴露 teacher/base/qrel 不一致。

### 根因 3：positive-position 分布诱导模型过度移动

S32 positive@0 低于 OOD；它学到“更多 query 需要移动”，所以在 OOD 中 demote 已正确正例。

### 根因 4：source family imbalance / domain shortcut

S31 的改善来自更平衡多源，而不是更大数据；S32 在小源或未覆盖源更容易失效。

### 根因 5：rank head 没学到稳定 atom interaction，只学了 scalar policy

如果 scalar-only probe 接近 full model，说明 transformer head 的 atom/slate interaction 没有真正成为主信号。S36 结果目前已经提示 BM25 scalar 太强，但还没有定量拆解 scalar vs atom 的贡献。

---

## 下一步最小实验序列

```text
S60:
  复现 S31，并生成完整 root-cause registry。

S61:
  BM25 causal stress:
    full / zero / dropout / permutation / atom-only。

S62:
  rank/source stress:
    source mask、rank dropout、rank monotonic regularization。

S63:
  positive-position matched training:
    train positive@0 对齐 OOD。

S64:
  preservation-aware loss:
    rank1/top3 preservation + qrel listwise + teacher rescue-only KL。

S65:
  group-balanced / worst-group training:
    source × position × label_source × teacher-base-action。

S66:
  atom-level source-specific shortcut audit:
    MI、mask、atom dropout。

S67:
  使用 V0–V6 新 validation selection，而不是旧 ID holdout。
```

---

## 暂停项

```text
1. 暂停 hidden gate 效果推进。
2. 暂停 adaptive threshold / profile 选择。
3. 暂停 S34a/S37a 风格全量 retrain。
4. 暂停只删除 BM25 后再训一次的简单实验。
5. 暂停把 Q1 OOD test 结果作为调参依据。
6. 暂停更大 teacher 或更大 student。
```

hidden gate 可以保留为：

```text
diagnostic label:
  哪些 row 模型内部也觉得危险？

upper-bound reference:
  如果根因修复成功，ungated rank head 应逐步接近 hidden-gated package 的风险水平。

final wrapper:
  等 rank head 本身稳定后再考虑叠加。
```

---

## 最终目标

下一轮不追求立刻超过 S58 gated package，而是追求：

```text
ungated / weakly constrained rank head 在 OOD 上稳定为正；
rank1 demotion 明显下降；
human_qrel-only 不为负；
BM25/rank/source perturbation 下排序稳定；
ID 分数与 OOD 分数重新变得相关；
模型主要依赖 atom semantic interaction，而不是 scalar/source shortcut。
```

如果做到这一步，再加 gate 才是合理的；否则 gate 只是把错误模型的风险筛掉，而不是解决模型为什么错。

