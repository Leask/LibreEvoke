## 结论

你的判断是对的：**现在不要直接进 Q1，也不要直接升 r8/r16。**

这轮 Q0-r4 已经证明：

```text
target construction 是有效的：
  train selected replacement hit@20 = 1.0
  hard-dev selected replacement hit@20 = 1.0

但 r4 adapter 没有稳定学会 selected replacement：
  add atoms 很少进入 top96
  drop/suppression 明显更容易被学到
  positive overlap 没稳定改善
  hard-neg / positive contribution ratio 没被打下来
```

也就是说，问题不在 oracle target，也不在 eval path，而在 **Q0 的训练目标仍然允许模型走“只压 drop、不推 add”的捷径**。

下一步应该做一个 **Q0.5：add-focused pre-topk / soft-selection distillation**。目标不是立刻提升 MRR，而是先证明模型能把 O2/O3 的 `add_atoms` 稳定推向 query top96。

---

## 1. 当前结果的主读法

### 1.1 target 是对的

这点已经很强：

```text
train usable = 1272/1272
train selected replacement hit@20 = 1.0

hard-dev usable = 150/150
current hit@20 = 0.0067
selected replacement hit@20 = 1.0
```

说明 O2/O3 target 本身不是伪目标。只要按 target 替换 query top96，full-index 行为可以从几乎全 miss 变成全 hit。

因此现在不应该怀疑：

```text
doc SAE 是否不可修
atom graph 是否必须马上做
target 是否整体无效
```

当前问题是：

```text
adapter 没有学会 target replacement policy。
```

---

### 1.2 r4 学到的是 suppression，不是 replacement

两轮 Q0 的对比很清楚：

```text
第一轮 Q0-r4:
  target add = 12/150
  positive overlap = 17/150
  ratio = 3.57
  hit@20 = 0.06

negfilter 复跑 best step 500:
  target add = 11/150
  positive overlap = 17/150
  drop removed = 71/150
  rank improved = 43/150
  ratio = 3.52
  hit@20 = 0.08
```

这说明修正 `neg_only_atoms` 后，模型更会删除或压低 negative-serving atoms。这个方向不是错的，但不够。E0 已经证明 suppression-only 很弱：O4 suppression-only m16 的 hit@20 只有 `0.0667`，只新增 9 行 hit@20。真正有效的是 O3 replacement，尤其是 m4/m8/m16 的 budget-preserving replacement。

所以 Q0 当前失败的核心不是“什么都没学”，而是：

```text
学会了 drop half；
没有学会 add half。
```

---

### 1.3 final step 1000 的 add=36 不是正信号

final step 1000：

```text
target add = 36/150
hit@20 = 0.053
ratio 被极端 row 拉爆
```

这说明“add atoms 进入 top96”本身也不是充分条件。可能出现了三种情况：

```text
1. add 进入了，但没有配套 drop 正确 atoms；
2. add 进入了高 DF / hard-neg-heavy atoms，引入新 false positives；
3. 少数极端 query 的 hard-negative contribution 爆炸，均值 ratio 被拉坏。
```

所以新成功标准不能只看 `target_add_count`。必须看：

```text
paired replacement success
positive contribution 是否上升
hard negative contribution 是否下降
hard-neg / positive ratio 的 median / p90 / clipped mean
full-index rank 是否改善
```

---

## 2. 为什么现在不能直接进 Q1

Q1 soft-rank 的前提是：adapter 至少能移动一部分 target atoms。现在还没有。

如果直接加 soft-rank，模型很可能继续走容易路径：

```text
压低当前 hard negatives
改变局部 candidate score
但仍不把 O2 add atoms 推进 top96
```

这会把问题复杂化，因为你无法区分：

```text
soft rank 没用
target 没学会
adapter capacity 不够
loss scale 不对
```

所以先做 Q0.5，把目标缩窄成：

```text
add_atoms 的 pre-topk rank 必须下降；
add_atoms 与 drop_atoms 的相对顺序必须反转；
oracle top96 set 的 imitation distance 必须下降。
```

只有这些动了，再进 Q1。

---

## 3. 为什么现在也不该直接升 r8

r8 可能有用，但当前证据还不能说明“容量不足”是主因。因为 r4 已经能做大量 drop：

```text
drop removed = 71/150
rank improved = 43/150
```

这说明 adapter 路径、梯度、top-k 行为都不是完全卡死。r4 的失败更像 loss 允许捷径：

```text
pairwise replace loss 可以通过降低 drop logits 来满足；
contribution / ranking loss 可以通过压 hard negative 来改善；
但 add atoms 太远，缺少强制性的 absolute add objective。
```

如果现在直接上 r8，可能只是更强地学习 suppression 或更快过拟合 hard-dev。
正确顺序是：

```text
先修 loss 和诊断；
如果 add rank 明显下降但仍进不了 top96，再升 r8。
```

---

## 4. 立即补的诊断

下一步先不要开大训练。先对这两个 run 做 step-wise 诊断：

```text
q0-lora-r4-gated-v1:
  step1, step500, step600, step1000

q0-lora-r4-gated-negfilter-v1:
  step1, step500, step1000
```

### 4.1 add atom rank movement

对每条 hard-dev row 记录：

```text
add_atom_rank_before
add_atom_rank_after
add_atom_rank_delta

add_atom_gap_to_top96_before
add_atom_gap_to_top96_after
add_atom_gap_delta
```

汇总：

```text
mean / median / p75 / p90
# rank improved
# rank entered top1024
# rank entered top512
# rank entered top256
# rank entered top128
# rank entered top96
```

这会区分两种情况：

```text
A. add atom rank 有明显下降，但没跨 top96：
   方向对，可能需要 rank curriculum / 更长 warmup / r8。

B. add atom rank 基本不动：
   loss 没打到 add atoms，或 adapter/gate/residual scale 不足。
```

---

### 4.2 add/drop 分解

现在只看 target add 和 drop removed 不够。要看 paired action：

```text
paired_success_m:
  row 中 add_atoms 进入 top96 的数量 >= m_needed
  且 drop_atoms 离开 top96 的数量 >= m_needed

add_only_success:
  add 进入，但 drop 没成功

drop_only_success:
  drop 成功，但 add 没进入

neither_success:
  两者都没动
```

你当前大概率是：

```text
drop_only_success 很高；
paired_success 很低。
```

这正是 Q0 要修的。

---

### 4.3 contribution ratio 改成稳健指标

现在 ratio 被极端 row 拉爆，说明 mean 不够。加：

```text
ratio_median
ratio_trimmed_mean_90
ratio_p75
ratio_p90
ratio_p95
max_ratio_row_ids
```

并且用 log ratio：

```text
log_ratio = log((hard_neg_contrib + eps) / (positive_contrib + eps))
```

训练和 early stopping 不要再只看 raw mean ratio。raw ratio 可以保留，但不能作为主选择指标。

---

### 4.4 gate / residual 诊断

对 r4 gated adapter 记录：

```text
gate_mean
gate_p10 / p50 / p90
delta_logit_norm
delta_logit_on_add_atoms
delta_logit_on_drop_atoms
delta_logit_on_random_atoms
```

如果发现：

```text
delta_logit_on_drop_atoms 很大
delta_logit_on_add_atoms 很小
```

说明 loss 确实偏向 suppression。

如果发现：

```text
gate 接近 0
```

说明 r4 可能没真正释放容量。

---

## 5. 修改 Q0 loss：把 add half 固定为主目标

当前 Q0 loss 应该改成 **add-first, drop-second**。不要让模型只靠降低 drop logits 过关。

### 5.1 用 base threshold，而不是 current threshold

如果现在用的是：

```text
t96 = kth_largest(current_logits, 96)
```

模型可能通过整体压低当前 top atoms 或 drop atoms 来改变 threshold。建议改为：

```text
t96_base = kth_largest(base_logits.detach(), 96)
```

然后：

```text
L_add_abs =
  mean_{a in add_atoms}
    relu(t96_base + margin_add - adapted_logit[a])
```

这会强制 add atoms 至少超过原始 top96 门槛，而不是通过降低 drop atoms 间接满足 pairwise loss。

---

### 5.2 pairwise replacement loss 要 stop-gradient drop side

当前 pairwise：

```text
softplus(margin - (logit_add - logit_drop))
```

可以通过降低 `logit_drop` 来优化。改成第一阶段：

```text
L_add_vs_drop_detached =
  mean softplus(
    margin - (adapted_logit[add] - base_logit[drop].detach())
  )
```

也就是：**先要求 add 超过原来的 drop，不允许只靠压 drop 完成 replacement。**

drop loss 延后打开。

---

### 5.3 加 rank ladder loss

你的 target add atoms 之前平均 rank 很远，直接要求 top96 太硬。建议做 rank ladder：

```text
K_ladder = [2048, 1024, 512, 256, 128, 96]
```

对每个 add atom：

```text
L_rank_ladder =
  Σ_k w_k * relu(t_k_base + margin_k - adapted_logit[add])
```

其中：

```text
t_k_base = kth_largest(base_logits.detach(), k)
```

初始权重：

```text
w_2048 = 0.10
w_1024 = 0.20
w_512  = 0.40
w_256  = 0.70
w_128  = 1.00
w_96   = 1.00
```

这样即使 add atom 一开始无法直接进 top96，也会有可观测的 rank movement。下一次诊断就能看到：

```text
rank 3000 -> 900
rank 900 -> 300
rank 300 -> 120
rank 120 -> 96
```

而不是只看到 0/1 的 target add。

---

### 5.4 drop / neg suppression 延迟打开

因为模型已经过度偏向 drop，建议 Q0.5 分阶段：

```text
steps 0-300:
  only add losses

steps 300-700:
  add losses + small drop loss

steps 700+:
  add + drop + contribution margin
```

也就是：

```text
phase A:
  L = L_add_abs + L_add_vs_drop_detached + L_rank_ladder + L_atom_ce

phase B:
  L = phase A + 0.10 * L_neg_threshold

phase C:
  L = phase B + 0.25 * L_contrib_clipped
```

不要一开始就让 `L_neg_threshold` 和 `L_contrib` 太强，否则模型会继续学 suppression。

---

### 5.5 contribution loss 要 clipped / log-scaled

原始 ratio 被极端 row 拉爆，说明 contribution loss 如果不裁剪，也可能训练不稳定。

建议：

```text
pos = positive_contrib + eps
neg = hardneg_contrib + eps

L_contrib_log =
  relu(log(neg) - log(pos) + margin)
```

并对 per-row loss 做 clip：

```text
L_contrib = clip(L_contrib_log, max=5.0)
```

或者使用 trimmed batch mean：

```text
drop top 5% highest per-row contribution loss
```

否则少数极端 row 会主导训练，导致 final step 那种 target add 变多但整体 hit 下降。

---

## 6. Q0.5 推荐 loss

建议先跑一个不含 hard ranking CE 的 Q0.5：

```text
L_Q0_5 =
  2.00 * L_add_abs_base_threshold
  + 2.00 * L_add_vs_drop_detached
  + 1.00 * L_rank_ladder
  + 0.50 * L_atom_ce_on_pool
  + schedule(0 -> 0.25) * L_neg_threshold
  + schedule(0 -> 0.50) * L_contrib_log_clipped
  + 0.01 * L_base_distill_on_replay
```

这和之前 Q0 的关键区别是：

```text
add 是硬主目标；
drop 是延迟辅助；
pairwise 不允许只靠 lowering drop 过关；
threshold 使用 base logits，不用 current logits；
rank ladder 提供 pre-topk 渐进信号；
contribution ratio 用 log/clipped 形式，防极端 row。
```

---

## 7. Atom pool / CE 也要改成 oracle top96 imitation

现在不要只把 add atoms 当正类。更好是构造 oracle top96 set：

```text
oracle_top96 =
  current_top96
  - drop_atoms
  + add_atoms
```

然后在 atom pool 上做 set imitation：

```text
atom_pool =
  base_top512
  ∪ oracle_top96
  ∪ o2_target_atoms
  ∪ neg_only_atoms
  ∪ hardneg_doc_atoms_top
```

目标分布：

```text
positive mass:
  add_atoms: high
  retained oracle atoms: medium
  drop_atoms: zero or negative
```

可以写成：

```text
target_logit[a] =
  +2.0 for add_atoms
  +0.5 for retained current atoms
  -2.0 for drop_atoms / neg_only_atoms
```

在 pool 上做 KL / CE / margin。这样模型学的是：

```text
模仿 selected replacement 后的 query top96 set
```

而不是只学“某些 positive atoms 应该更高”。

---

## 8. Target 还要再过滤一次

虽然 selected replacement hit@20=1.0，但 final step add=36 反而 hit 下降，说明进入 top96 的 target 可能不是最稳的那一批。

对 add atoms 加硬过滤：

```text
df_ratio[a] <= 0.12
postings[a] <= per-row postings cap
neg_mass[a] / pos_mass[a] <= threshold
target_score[a] >= row median target_score
```

并记录每个 add atom 的：

```text
df
postings
pos_mass
neg_mass
target_score
full-index postings contribution
```

对 hard-dev final step 中造成 ratio explosion 的 rows，检查是不是：

```text
add 进入了高 DF atom
add 也是 hard negatives 的强 atom
drop 没配对成功
positive doc 被 hit，但更多 hard negatives 被更强命中
```

如果是，就把 target 从 `top16 O2` 改成：

```text
top16 O2, but require neg_mass small
```

或者：

```text
top24 O2 candidates 中选择 postings/neg_mass 更稳的 top16
```

---

## 9. 新的 early stopping 指标

Q0.5 不要再用 hit@20 单独选 best。建议 selection score：

```text
score =
  + 1.0 * add_enter_top96_rate
  + 1.0 * paired_replacement_success_rate
  + 0.5 * rank_improved_rate
  - 0.5 * log_ratio_trimmed_mean
  - 0.3 * p95_log_ratio
```

硬门槛：

```text
add_enter_top96 >= 40/150
paired_replacement_success >= 25/150
rank_improved >= 40/150
ratio_median < current ratio_median
p95_ratio 不爆
hit@20 不低于 0.06
```

通过线：

```text
add_enter_top96 >= 60/150
paired_replacement_success >= 40/150
rank_improved >= 50/150
hit@20 >= 0.10
trimmed hard-neg / positive ratio < 2.5
```

当前 best step 500 的 hit@20 是 `0.08`，但 add 只有 `11/150`。下一轮不能只比 hit，要优先看 add / paired replacement 是否真正起来。

---

## 10. 实验矩阵

### E1：diagnostics only

对已有两个 run 输出：

```text
add_rank_p50/p90
add_gap_to_k96_p50/p90
add_delta_logit
drop_delta_logit
paired_success
ratio_median/p90/p95
gate stats
extreme row ids
```

这个必须先做。

---

### E2：Q0.5 add-only warmup

继续用 r4，不升容量：

```text
model:
  lora-r4-gated

loss:
  L_add_abs_base_threshold
  L_add_vs_drop_detached
  L_rank_ladder
  L_atom_ce_oracle_set

no:
  L_neg_threshold
  L_contrib
  L_soft_rank
```

目标：

```text
add_rank 明显下降
add_enter_top96 明显高于 12/150
```

如果这个都不动，再考虑容量或路径问题。

---

### E3：Q0.5 add + delayed drop

```text
model:
  lora-r4-gated

schedule:
  steps 0-300 add-only
  steps 300-700 add + small neg_threshold
  steps 700-1000 add + small neg_threshold + clipped contrib
```

目标：

```text
add_enter_top96 上升
drop_removed 不再单独主导
paired_success 上升
ratio 不爆
```

---

### E4：r8 only after E2/E3

只有出现下面情况才跑 r8：

```text
add_rank 明显下降
add_gap 明显缩小
但 add_enter_top96 仍不足
```

这时说明方向对，但 r4 residual 不够。
如果 add rank 根本不动，r8 不是第一修复项。

---

### E5：Q1 soft-rank only after Q0.5 passes

进入 Q1 的条件：

```text
add_enter_top96 >= 50/150
paired_success >= 30/150
ratio trimmed mean 下降
hit@20 >= 0.08~0.10
```

否则 Q1 会把失败模式混进 ranking loss。

---

## 11. 与主线 checkpoint 的关系

这组 Q0 实验现在用的是 stage1 诊断 checkpoint。它适合验证机制，但最后不能直接替代当前主线。

当前主线证据仍然是：

```text
b2-recall020-broad-step12000
```

它在 clean broad-init 12000-step 自动 best eval 上的 BM25+SAE `MRR@20=0.342874`、`MAP@100=0.167841`、`NDCG@10=0.249029`，且 postings touched 降到 `1,982,764.9`；消融矩阵里也显示 `b2-recall020` / broad-step12000 是当前最强的 clean recall020 方向。

所以 query adapter 的最终落点应该是：

```text
先在 stage1 hard-dev 上证明 Q0.5 机制有效；
再迁移到 b2-recall020-broad-step12000；
最后做 full-corpus fixed-profile eval。
```

不要在 stage1 checkpoint 上只因 hard-dev 提升就认为主线提升。

---

## 12. 当前最终决策

| 问题                        | 决策                                                           |
| ------------------------- | ------------------------------------------------------------ |
| target 是否有效？              | 有效。train/hard-dev selected replacement hit@20 都是 1.0。        |
| Q0-r4 是否失败？               | 作为 replacement learner 失败；它主要学到 suppression。                 |
| 是否直接进 Q1？                 | 不进。先做 Q0.5 add-focused pre-topk distillation。                |
| 是否直接升 r8？                 | 不升。先看 add rank/gap 是否能被修正后的 r4 loss 推动。                      |
| 是否改 target？               | 不推翻 O2，但要做 neg_mass/postings 过滤和 oracle top96 set imitation。 |
| 是否保留 suppression？         | 保留，但延迟、小权重、clipped；不能让它主导。                                   |
| 是否转 doc SAE / atom graph？ | 不转。E0 已证明 query-side full-index 可修。                          |

最小下一步：

```text
1. 补 add_rank / gap / paired_success / robust ratio / gate 诊断。
2. 跑 Q0.5-r4 add-only。
3. 如果 add rank 动，再跑 Q0.5-r4 add+delayed-drop。
4. 只有 add rank 动但跨不过 top96，才跑 r8。
5. 只有 Q0.5 过线，才进 Q1 soft-rank。
```

一句话：**现在要把训练目标从“排序/压负例”改成“显式模仿 O3 的 add+drop replacement action”，并且先强制 add half 学会。**

