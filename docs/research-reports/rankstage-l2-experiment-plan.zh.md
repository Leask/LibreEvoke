```text
当前瓶颈 ≠ teacher 不够强
当前瓶颈 = student 没有完整继承小 teacher 已经证明有效的能力
```

所以下一阶段应改成 **RankStage-L2：Small-Teacher Student Closure**。目标是先用现有小 teacher，尤其是 **Qwen3-Reranker-0.6B / Qwen4 base**，把 student 能学的东西穷尽。只有当 student 已经接近小 teacher 的可达上限，并且仍然受 teacher 上限限制时，才升级到 Qwen8 或更强 listwise teacher。

---

## 重新判断当前状态

P14 仍然是当前最好效果 artifact：在 validation/test 上分别达到 **ΔNDCG@20 = +0.049612 / +0.050335**，并且 `lost_hit@20/50/100 = 0/0/0`。但 P14 的本质不是训练出来的 student，而是：

```text
Qwen4 base teacher score
+ negative_log_rank alpha=0.5 calibration
+ depth100/local20 gate
+ B800 fallback
```

这说明小 teacher 本身已经有足够强的排序能力，且通过 calibration/gate 可以稳定转成效果。

P15/P15b/P15c 的失败不是“teacher 太弱”，而是 student 没学到 P14 的关键策略。固定 P14 gate 后，P15/P15b/P15c 在 validation 全部低于 P14；test 虽有很小 NDCG 增益，但仍出现 `lost_hit@20/50/100 = 1/1/0`，因此全部 reject。

因此下一步不应把主要预算花在更大 teacher 上。Qwen8 在 smoke 中更强，但这只能说明未来可能有更高 ceiling；当前还没证明 student 已经吃完 Qwen0.6/Qwen4 的能力。报告里 Qwen3-Reranker-0.6B fixed top100 smoke 已经有 **+0.041394 ΔNDCG@20**，Qwen4 base / Qwen3-Reranker-4B smoke 为 **+0.045450**，而 Qwen4 base local20 alpha=0.5 也已经有 validation/test **+0.036590 / +0.035759** 且 0 lost-hit。 这些小 teacher 已经足够用来做 student closure。

---

## 关键问题：student 缺的不是一种能力，而是一组组合能力

P15 系列大概率只学到了“teacher 分数大致排序”，但没有学到 P14 的完整行为。至少缺这六类能力。

### 1. 没学到 calibration 能力

报告明确说，Qwen4 qps32/last1 训练本身没有明显超过 base，主要收益来自 calibration；`negative_log_rank alpha=3.0` 对 Qwen4 过强，`alpha=0.5` 明显更合适。

这意味着 student 不是只需要拟合 teacher score，还要学到：

```text
final_score = teacher_score + alpha * rank_prior
```

或者至少学会 teacher score 与 B800 original rank 的正确融合。P15 如果只做普通 teacher CE/KL，很可能会把这个 rank-prior 融合丢掉。

### 2. 没学到 conditional depth policy

Local20 安全但上限低；depth100 能吃 rank 21–100 的 headroom，但会产生 top20 loss。P12 显示 depth100 alpha=0.5 validation 可到 **+0.052941 ΔNDCG@20**，但有 3 个 lost hit@20；depth20/local20 是 0 lost-hit，但只有 **+0.036832**。

P14 的核心不是“固定 depth100”，而是：

```text
部分 query depth100
部分 query local20 fallback
missing score fallback B800
```

P15 如果只是训练一个统一 reranker，就没有学会这个条件策略。

### 3. 没学到 top20/top50 positive preservation

P15b diagnostic 的两个失败例子很清楚：

```text
PLAIN-3431:
  checkpoint depth100 first positive = 24
  P14 first positive = 19

tex_67577:
  checkpoint first positive = 57
  P14 local20 first positive = 42
```

一个是强 gate 通过但 checkpoint 自己把原 top20 正例推过边界；另一个是 checkpoint score/rank drift 让原本 P14 fallback 的 query 被误放进 depth100。

这说明普通训练没有把“不要把已有 top20/top50 positive 推走”变成硬学习目标。

### 4. 没学到 gate-stable score shape

P14 gate 用到了 `dense_mean_top20` 和 `score_top5_original_rank_mean`。但 checkpoint 训练会改变 score/rank 分布，导致原本基于 base Qwen4 的 gate 不再稳定。

所以 student 不仅要输出排序，还要输出和 gate 可兼容的 score shape，或者 gate 必须改成 student-stable 特征。

### 5. 没学到 headroom rescue 和 control preservation 的分工

Depth100 的目标是把 B800 rank 21–100 的正例拉进 top20；但这必须同时保护 RRF-hit control 和 boundary positives。历史报告也强调，B800 pool 有答案不等于 rerank 可安全提升，RS1-RS3 和 Stage4 已证明 headroom 提取很难，尤其在 QA no-harm 约束下。

P15 训练如果只是 broad weighted-slate，就会把 headroom query 与 control query 混成一个平均目标，最后两边都不够好。

### 6. 没学到 fallback 行为

P14 不是 always-rerank。它有 B800 fallback、local20 fallback、depth100 放行。报告也明确当前 ranking 结构必须冻结 M6E，用 B800 / multi-profile candidate pool，再接独立 rerank，并带 no-harm guard 与 fallback。

student 如果没有显式学习 fallback 行为，就会在“不该动”的 query 上过度自信。

---

## 新的实验主线：Small-Teacher Student Closure

下一阶段不升级 teacher 参数。先把 teacher ladder 固定为：

```text
T0 = B800 RRF
T1 = Qwen3-Reranker-0.6B
T2 = Qwen4 base / Qwen3-Reranker-4B current teacher
```

暂时不用：

```text
Qwen8
RankZephyr
large listwise teacher
```

只有当 student 在 T1/T2 上达到 closure 条件后，才重新打开大 teacher。

---

## Closure 的定义

不能只看 student 是否超过 P14。要先定义 student 到底吃掉了 teacher 的多少能力。

建议建立三个 ratio：

```text
local20 closure ratio =
  student_local20_ΔNDCG@20 / teacher_local20_ΔNDCG@20

depth100 ungated closure ratio =
  student_depth100_ΔNDCG@20 / teacher_depth100_ΔNDCG@20

P14-policy closure ratio =
  student_P14policy_ΔNDCG@20 / teacher_P14_ΔNDCG@20
```

再加 no-harm 条件：

```text
lost_hit@20/50/100 = 0/0/0
validation and test both pass
no major family/source hotspot
bootstrap CI lower bound > 0
```

建议的阶段目标：

```text
Stage A:
  student reaches >= 90% of Qwen0.6 teacher local20 gain

Stage B:
  student reaches >= 90% of Qwen4 teacher local20 gain

Stage C:
  student reaches >= 85-90% of Qwen4 depth100 ungated gain
  while matching or improving lost-hit relative to teacher depth100

Stage D:
  student reaches >= 95% of P14 package gain
  with 0 lost_hit@20/50/100

Stage E:
  only then try to exceed P14 through better student objective/gate
```

如果 student 连 Qwen0.6 local20 都学不满，就不应该讨论 Qwen8。

---

## 下一步实验计划

### Phase 0：建立 teacher-skill decomposition table

先把 P14 拆成可学习的技能，而不是直接训练。

对每个 query 记录：

```text
B800 original order
Qwen0.6 local20
Qwen0.6 depth50 / depth100
Qwen4 local20
Qwen4 depth50 / depth100
Qwen4 calibrated depth100 alpha=0.5
P14 final action
P14 final order
teacher first-positive rank
teacher top20 membership
teacher score distribution
original-rank distribution in teacher top20
gate decision
lost-hit flags
```

输出四类 query：

```text
A. local20-only gain:
   teacher 只在原 top20 内改善排序。

B. safe-depth gain:
   teacher 从 rank 21-100 拉正例进 top20，且不伤原 top20/top50 positive。

C. unsafe-depth:
   teacher depth100 有收益但伤 existing positive，需要 gate/fallback。

D. no-op / harmful:
   teacher 不应被 student 模仿，应 fallback。
```

这个表的作用是判断 student 学不到的是哪一类技能。

---

### Phase 1：先做 local20 student closure

这是最干净的子问题。Local20 membership 固定，因此没有 top20 membership loss，只考察 student 是否能学会 teacher 在 top20 内的排序能力。

实验矩阵：

```text
S16a:
  teacher = Qwen0.6 local20 alpha=teacher-best
  student = current architecture
  target = teacher pair/list distribution over original top20

S16b:
  teacher = Qwen4 local20 alpha=0.5
  student = current architecture
  target = teacher calibrated order over original top20

S16c:
  teacher = Qwen4 local20
  student input adds B800 original rank / RRF score / dense_mean / atom overlap features

S16d:
  same as S16c, but train with listwise top20 loss instead of pair-only loss
```

训练目标：

```text
L_local20 =
  KL(student softmax over top20, teacher softmax over top20)
+ LambdaNDCG@20 using qrel labels
+ pairwise teacher-order loss on high-confidence teacher pairs
+ calibration loss to match teacher score gaps
```

关键诊断：

```text
teacher-student Kendall/Spearman over top20
student vs teacher top1/top3/top5 positive rank
student closure ratio
per-query win/loss correlation with teacher
```

Promotion 不是看是否超过 P14，而是看：

```text
student_local20 >= 90-95% of teacher_local20
lost_hit@20/50/100 = 0 structurally
```

如果这一步失败，说明 student architecture/input/loss 本身不足，不应进入 depth100。

---

### Phase 2：depth50 before depth100

不要直接让 student 学 depth100。先用 depth50 降低任务难度，因为 depth50 同时包含部分 headroom，又比 depth100 边界风险低。

实验矩阵：

```text
S17a:
  Qwen0.6 depth50 distilled student

S17b:
  Qwen4 depth50 alpha=0.5 distilled student

S17c:
  depth50 + top20 positive preservation

S17d:
  depth50 + top50 positive preservation

S17e:
  depth50 + local20 fallback imitation
```

核心 loss：

```text
L_depth50 =
  teacher_KL_over_top50
+ LambdaNDCG@20
+ top20_positive_preservation
+ top50_positive_preservation
+ headroom_rescue_pair_loss
```

这里要明确两种 pair：

```text
rescue pair:
  positive original rank 21-50
  vs current teacher/student top20 hard negatives

preservation pair:
  qrel positive original rank <= 20
  vs proposed rank-20 boundary doc
```

目标：

```text
student_depth50 gain >= 90% of teacher_depth50 gain
lost_hit@20/50/100 = 0 or lower than teacher depth50
```

depth50 closure 后再上 depth100。

---

### Phase 3：depth100 student closure，但不先追 P14

P15 的问题之一是直接以 P14 gate/package 为目标，导致混入了 ranking、gate、fallback 多个难题。现在应先单独回答：

```text
在相同 depth100 candidate set 上，
student 是否能学会小 teacher 的排序？
```

实验矩阵：

```text
S18a:
  Qwen0.6 depth100 distillation

S18b:
  Qwen4 depth100 alpha=0.5 distillation

S18c:
  Qwen4 depth100 with qrel + teacher hybrid labels

S18d:
  Qwen4 depth100 with preservation-heavy loss

S18e:
  Qwen4 depth100 with score calibration head
```

训练目标：

```text
L_depth100 =
  1.0 * teacher_KL_over_top100
+ 1.0 * high_confidence_teacher_pair_loss
+ 1.5 * LambdaNDCG@20_qrel
+ 2.0 * top20_positive_preservation
+ 1.5 * top50_positive_preservation
+ 1.0 * headroom_21_100_rescue
+ 0.5 * score_gap_calibration
```

注意：unjudged / pseudo negative 不能当强负例。旧报告已经明确，unjudged blocker、LLM pseudo negative、oldpos diagnostic rows 不能直接进入 CE denominator，pair loss 必须基于 qrel positive、judged/adjudicated negative，或弱 teacher signal。

depth100 阶段的目标不是 0 lost-hit，因为 teacher depth100 自己也可能有 loss；目标是：

```text
student reproduces teacher gain
student lost-hit <= teacher lost-hit
student does not introduce new failure cases beyond teacher
```

如果 student depth100 比 teacher 多伤 positive，说明 preservation loss 还没闭合。

---

### Phase 4：显式学习 P14 policy，而不是只套 P14 gate

P15 的一个失败点是 checkpoint 改变 score/rank distribution 后，直接套 P14 gate 会失效。下一步应该把 P14 作为 policy teacher，让 student 学三件事：

```text
1. 什么时候 depth100
2. 什么时候 local20
3. 什么时候 fallback
```

实验矩阵：

```text
S19a:
  two-head student
    rank_head: outputs document score
    action_head: outputs depth100/local20/fallback action

S19b:
  rank_head trained from Qwen4 teacher
  action_head trained from P14 action

S19c:
  action_head trained from counterfactual labels:
    depth100 if teacher_depth100 improves NDCG and no lost-hit
    local20 if depth100 unsafe but local20 helpful
    fallback if both unsafe

S19d:
  same as S19c, but action features use only runtime-visible features
```

Action loss：

```text
L_action =
  CE(action_student, action_teacher)
+ noharm_weighted_false_positive_penalty
```

这里的 false positive 是：

```text
student says depth100
but counterfactual depth100 causes lost_hit@20/50
```

比起继续调固定阈值，学习 action policy 更适合 student closure。

---

### Phase 5：student-stable gate / veto

即使最终仍使用规则 gate，也要改成 student-stable gate。不要依赖容易漂移的 raw teacher score 均值。

建议 gate/veto 特征优先使用 rank-shape：

```text
original_top20_retention_in_student_top20
original_top10_retention_in_student_top20
num_original_rank_51_100_in_student_top20
max_original_rank_in_student_top10
mean_original_rank_in_student_top20
student_top20_churn_vs_B800
student_top20_churn_vs_teacher
student_teacher_top20_overlap
student score entropy
student 20th-vs-21st margin
```

实验：

```text
S20a:
  P14 gate + rank-shape veto

S20b:
  learned action head + rank-shape veto

S20c:
  two-stage:
    student proposes order
    veto decides depth100/local20/fallback
```

promotion 条件：

```text
student package ΔNDCG@20 >= P14 - 0.001 first
lost_hit@20/50/100 = 0/0/0

then:
student package ΔNDCG@20 > P14
lost_hit@20/50/100 = 0/0/0
```

先逼近 P14，再超过 P14。不要一开始就要求超过 P14。

---

## 关键实验：teacher-to-student 能力账本

每个 checkpoint 都应输出一个能力账本，而不是只输出 aggregate metric。

```text
1. local20 imitation:
   student captures what % of teacher local20 gain?

2. depth50 imitation:
   student captures what % of teacher depth50 gain?

3. depth100 imitation:
   student captures what % of teacher depth100 gain?

4. headroom rescue:
   teacher rescue count vs student rescue count
   rank 21-50 / 51-100 分桶

5. preservation:
   teacher lost-hit count vs student lost-hit count
   extra student-only lost-hit count

6. policy imitation:
   P14 depth100 rows: student agrees?
   P14 local20 fallback rows: student agrees?
   P14 missing/fallback rows: student agrees?

7. score calibration:
   teacher-student score correlation
   score gap correlation
   top20 entropy correlation
   rank-prior alpha sensitivity

8. per-cohort:
   rrf_hit_control
   headroom_21_50
   headroom_51_100
   boundary_51_100
   OOD family, separately
```

这能直接判断失败原因。例如：

```text
local20 closure 低:
  architecture/input 不够，先别做 depth100。

local20 closure 高、depth100 closure 低:
  headroom rescue / long-slate loss 有问题。

depth100 closure 高、package closure 低:
  gate/action/fallback 没学好。

package closure 高但仍不超过 P14:
  小 teacher ceiling 可能接近耗尽，此时再考虑更大 teacher。
```

---

## 训练数据要重构成 counterfactual slate

P15b/P15c 已经说明，简单扩大训练样本和每 query 文档覆盖不够。下一步训练样本应该不是普通 pair，而是 query-level counterfactual slate。

每个 query 保存：

```yaml
query_id:
  candidates_top100:
    doc_id
    original_rank
    original_rrf_score
    qrel_label
    teacher_score_qwen06
    teacher_score_qwen4
    teacher_rank_qwen06
    teacher_rank_qwen4
    calibrated_score_alpha05
    teacher_action:
      local20 | depth50 | depth100 | fallback
    counterfactual_metrics:
      b800_ndcg20
      local20_ndcg20
      depth50_ndcg20
      depth100_ndcg20
      local20_lost_hit
      depth50_lost_hit
      depth100_lost_hit
    cohort:
      rrf_hit_control
      headroom_21_50
      headroom_51_100
      boundary
      harmful_teacher
      no_op
```

训练时按 cohort 采样：

```text
30% rrf_hit_control
25% headroom_21_50
20% headroom_51_100
15% boundary/lost-hit cases
10% no-op/harmful teacher fallback cases
```

重点是每个 batch 里必须同时有：

```text
应该动的 query
不该动的 query
depth100 能赢的 query
depth100 会伤的 query
```

否则 student 只会学成 average reranker。

---

## 建议的新实验编号

```text
S16: local20 closure
S17: depth50 closure
S18: depth100 closure
S19: P14 policy/action distillation
S20: student-stable gate/veto
S21: integrated student package
```

其中 S16-S18 不要求超过 P14，只要求逼近 teacher；S19-S21 才比较 P14 package。

---

## 什么时候才升级 teacher 参数？

设定明确的升级门槛：

```text
不升级 teacher，直到同时满足：

1. student captures >= 95% of Qwen0.6 local20 gain
2. student captures >= 90% of Qwen4 local20 gain
3. student captures >= 85-90% of Qwen4 depth100 gain
4. student package reaches >= 95% of P14 ΔNDCG@20
5. extra student-only lost_hit@20/50/100 = 0/0/0
6. failure cases主要来自teacher自身排序错误，而不是student imitation failure
```

只有这时，才说明小 teacher 的信号基本被吃完。然后再拉大 teacher 才合理。

升级后也不是直接全量换 Qwen8，而是：

```text
先只用 Qwen8 标注 student 当前失败 query；
如果失败 query 中 Qwen8 能系统性修复，再扩大 Qwen8 标注。
```

也就是说，大 teacher 应该用于 **residual error correction**，不是现在就作为主 teacher 替换小 teacher。

---

## 修正后的下一步最小计划

```text
Step 1:
  固定 Qwen0.6 / Qwen4 teacher score cache。
  生成 top20/top50/top100 counterfactual slate table。

Step 2:
  跑 S16 local20 closure。
  目标：student 先吃满 local20 teacher 排序能力。

Step 3:
  跑 S17 depth50 closure。
  目标：引入 headroom rescue，但保持边界风险低。

Step 4:
  跑 S18 depth100 closure。
  目标：证明 student 能逼近 Qwen4 depth100，而不是自己产生额外 lost-hit。

Step 5:
  跑 S19 action/policy distillation。
  目标：让 student 学 P14 的 depth100/local20/fallback 条件策略。

Step 6:
  跑 S20/S21 integrated package。
  目标：先达到 P14 的 95–100%，再尝试超过 P14。
```

最终判断：

```text
当前下一阶段主线应是：
  小 teacher 固定
  student 能力分解
  local20 -> depth50 -> depth100 -> policy 的逐级 closure
  preservation / calibration / action 三类能力单独补齐

而不是：
  直接换 Qwen8
  继续 broad weighted-slate 扩训
  继续在 P14 gate 下盲测新 checkpoint
```

这条路线更符合当前实验事实：P14 已证明小 teacher + calibration + gate 有强效果；P15 证明 student 尚未继承这些关键能力；因此应先把 student 的 teacher imitation / preservation / policy learning 做到接近小 teacher ceiling，再讨论更大 teacher。

