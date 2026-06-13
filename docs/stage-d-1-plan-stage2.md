我的判断：**D4–D7 不是 Stage-D 方向失败，而是当前 noharm-constrained loss family 失败**。这些 run 一致证明 shared SAE geometry 还能继续被改写：MRR、SAE R@100、postings 都有正信号；但它们也一致说明，单纯提高 noharm 权重、加 base-rank distill、改成 boundary-first，并不能把 already-good 查询稳定保护住。

下面按结果、原因、下一步拆。

---

## 1. 新实验的核心读法

以 D0 为锚点，D4–D7 的变化非常清楚：

| run | compressible->100 | already_good lost | BM25+SAE MRR Δ | SAE R@100 Δ |          postings Δ |
| --- | ----------------: | ----------------: | -------------: | ----------: | ------------------: |
| D4  |             +7/54 |               -10 |      +0.016663 |   +0.008579 |  -189,764.6 / -9.6% |
| D5  |             +4/54 |                -9 |      +0.014195 |   +0.010136 | -213,844.4 / -10.8% |
| D6  |             +5/54 |                -9 |      +0.014557 |   +0.019457 | -250,025.4 / -12.6% |
| D7  |             +4/54 |                -7 |      +0.014580 |   +0.020008 | -216,435.1 / -10.9% |

几个结论：

**第一，Stage-D 的几何移动是真实的。**
四个 run 都提高 BM25+SAE MRR，都提高 SAE R@100，都降低 postings。这不是噪声，也不是 P4 式 rerank no-op。shared SAE fine-tune 确实在把 atom geometry 往更适合 retrieval 的方向推。

**第二，noharm 不是轻微没过，而是系统性没过。**
hard gate 是 already_good@100 ≥ 30/32，也就是最多只能丢 2 条。D7 最好也只有 25/32，还差 5 条；D4–D6 差 7–8 条。这说明当前损失并没有真正约束住“已有好 query 的 top100 保留”。

**第三，D4–D7 给出的 Pareto 形状不好。**
D4 compression 最好，7/54，但 already_good 只有 22/32。D7 noharm 最好，25/32，但 compression 回落到 4/54。也就是说，在当前 loss family 内，往 noharm 方向推时，compression 会先掉，但 noharm 仍然达不到 30/32。

**第四，D5 的 base-rank distillation 没有解决本质问题。**
D5 相比 D4 只把 already_good 从 22 提到 23，同时 compression 从 7 降到 4。这个结果说明当前 distill 形式更像“软正则”，不是 rank-cutoff preservation。它削弱了 promotion，但没有准确保护会掉出 top100 的 already-good positives。

**第五，D6/D7 说明 boundary objective 有效，但不安全。**
D6/D7 的 SAE R@100 是最高的一组，postings 也明显下降，说明 boundary-first / boundary-only 确实改善了全局稀疏排序结构。但它没有保护 already-good。这说明 boundary loss 在优化“总体边界”，不是优化“D0 已经做对的 query 不能坏”。

---

## 2. 最可能的失败原因

### 2.1 noharm loss 与 hard gate 不同构

当前 hard gate 是 query-level、top100-cutoff、full-corpus index 级别的约束：

> 对 already-good query，D0 top100 内已有 qrel positive，Stage-D 后仍必须保留在 top100。

但训练里的 noharm 很可能只是 batch 内 score/margin/rank distill 的软约束。这个约束和真实 gate 不等价。

真正需要保护的是：

```text
s_new(q, d_pos_good) > current_rank100_boundary(q) + margin
```

而不是泛泛地让 base ranking 相似，或让 positive score 不降太多。

如果 loss 没有直接对 rank100 boundary 建模，就会出现现在这种情况：aggregate MRR/R@100 变好，但 7–10 条 already-good query 被换出 top100。

---

### 2.2 full-corpus negative drift 没有被训练看见

Stage-D 会改 query/doc active atoms，也会改 postings 分布。训练 batch 里的 negatives 只是局部候选；但 eval 时，任何 full-corpus doc 都可能因为新的 shared atoms 被抬进 top100。

所以 already-good 失败可能不是 positive 被大幅降分，而是：

```text
positive 分数小降 / 不变
但一批新 negatives 被抬高
rank100 boundary 上升
positive 被挤出 top100
```

这类失败用静态 candidate-level noharm 很难防住。需要 current-index hard negatives 或 periodic refresh。

---

### 2.3 top-k SAE routing 是离散的，已有 good pairs 容易被 atom churn 破坏

当前 query/doc 都是 top96 active atoms。Stage-D 微调 encoder 后，active set 会发生离散切换：

```text
D0: q 和 d_pos 共享 atoms A, B, C
D*: q 或 d_pos 的 top96 换掉 A/B/C
=> sparse dot contribution 断裂
```

这种破坏不会被普通 score-level distill 稳定捕捉，尤其是在 shared SAE 下，因为 query 和 doc 两侧一起漂移。

这也解释了为什么 D5 base-rank distill 不够：它可能约束了分数分布，但没有约束“原来支撑 already-good positive 的 shared atoms 不能消失”。

---

### 2.4 DF cap / high-frequency atom filtering 可能造成离散伤害

固定 profile 里有：

```text
max_df_ratio = 0.12
```

虽然 profile 固定，但 checkpoint 改变后，每个 atom 的 doc frequency 会变。某些 atom 可能跨过 DF cap，被索引过滤；某些原本不过 cap 的 atom 也可能变成高频 atom。

如果 already-good positives 依赖的 shared atom 在 D4–D7 中跨过 cap 或被 top-k 挤掉，就会出现突然掉出 top100。这种失败不会随着 noharm scalar 平滑改善，因为它是 index construction 阶段的离散变化。

这个需要单独诊断。

---

### 2.5 compression 与 noharm 可能在 exact shared-atom sparse dot 下存在局部冲突

为了把 SAE@101–1000 的 positives 压进 top100，Stage-D 可能在做两类事：

```text
提高 deep positive 共享 atom contribution
降低 old top100 false-positive shared atom contribution
```

但一些 already-good positives 可能正是依靠这些“旧 shared atoms”进入 top100。于是模型在清理 false positives 的同时，把部分原本正确的 positives 也清掉了。

这不是说任务不可做，而是说明当前 exact shared-atom dot 的全局更新太粗。它不能按 query 状态区分：

```text
需要修复的 query：应该改
已经好的 query：不该改
```

---

## 3. 对 D4–D7 的逐项判断

### D4

D4 是最强 promotion / MRR 信号：

```text
compressible->100 = 7/54
BM25+SAE MRR@20 = 0.343341
postings = 1,793,000.3
```

但 already_good 只有 22/32，损伤过大。D4 更像“有效但侵入性太强”的 Stage-D 方向。

它适合当作诊断 teacher：看它到底通过哪些 atom shift 推动了 7 条 compressible promotion。

---

### D5

D5 加 base-rank distillation 后：

```text
compressible 7 -> 4
already_good 22 -> 23
```

这个 tradeoff 不划算。它说明当前 distill 没有打到真正的 failure boundary。

下一版不应继续简单加大 D5 式 distill 权重，而应改成 cutoff-aware good-positive margin：

```text
good positive 必须高于 rank100 boundary
```

---

### D6

D6 的特点是：

```text
SAE R@100 = 0.363998
postings = 1,732,739.5
compressible->100 = 5/54
already_good = 23/32
```

这是全局 SAE geometry 最强的 run 之一。它说明 boundary-first 是有效方向，尤其对 postings 和 SAE R 有利。

但 noharm 没有比 D5 好，说明 boundary-first 本身不携带 safety。

---

### D7

D7 noharm 最好：

```text
already_good = 25/32
SAE R@100 = 0.364549
compressible->100 = 4/54
```

但它仍然差 hard gate 5 条。D7 的意义是给出了当前 loss family 的安全端点：即便 boundary-only + strict noharm，也没有接近 30/32。

所以 D8 不触发是合理的。更重要的是：**不建议按原定义继续跑 D8**。weak atom margin 大概率只是又一个全局 geometry push，未必能保护 already-good。

---

## 4. 当前最合理的解释

可以把 D4–D7 结果概括成一句：

> Stage-D 能把 shared SAE sparse geometry 推向更高 recall、更低 postings、更好 MRR，但当前更新是全局性的，会重写 already-good query 依赖的 atom support；现有 noharm loss 没有直接约束 full-corpus top100 cutoff，因此无法满足 hard gate。

这意味着下一步不应继续堆普通 loss 权重，而应转成：

```text
trust-region / interpolation / early-stop
+
query-level cutoff noharm
+
atom-support preservation
+
current-index hard negative refresh
```

---

## 5. 下一步优先计划

### Step 1：先做 interpolation，不急着继续训练

这是当前最短路径。

建议对以下方向做 weight interpolation：

这里的 interpolation 指的是：
不要继续训练，而是把 D0 checkpoint 和某个 Stage-D checkpoint 的参数做线性混合，生成一组中间 checkpoint，然后重新做完整 fixed-profile eval。

```text
D0 -> D2
D0 -> D4
D0 -> D6
D0 -> D7
```

alpha：

```text
0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70
```

重点不是只看最终 alpha，而是看 noharm 何时开始断崖式下降。

形式是：

θ_mix(α) = (1 - α) * θ_D0 + α * θ_DX

其中：

DX ∈ {D2, D4, D6, D7}
α ∈ {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70}

例如：

D0-D4 interpolation, α=0.20

θ_mix = 0.80 * θ_D0 + 0.20 * θ_D4

这表示：沿着 D4 从 D0 学到的方向，只走 20%。


记录：

```text
already_good@100
compressible->100
SAE R@100
BM25+SAE MRR@20
postings
top1% postings share
doc DF gini
lost-good query ids
```

判断逻辑：

```text
如果 alpha 很小就 already_good 掉到 <30：
    说明方向本身与 noharm 强冲突，普通 Stage-D 很难修。

如果 alpha 0.10~0.30 能达到：
    already_good >= 30/32
    compressible->100 >= 2~5/54
    SAE R@100 > D0
    postings < D0
则可作为临时 Stage-D.1 candidate。

如果 compression 只有 1~2/54 但 noharm 满足：
    仍然值得保留为 safe checkpoint，但不是强 candidate。

如果 compression 提升必须等到 already_good 掉到 25 以下：
    说明当前 promotion direction 不安全，需要换训练目标或结构。
```

D0->D2 尤其值得做，因为目前所有 Stage-D 里 D2 的 noharm 最高：

```text
D2: compressible->100 = 5/54
already_good@100 = 26/32
```

它比 D4–D7 更接近 safety 端。

---

### Step 2：做 D4–D7 step sweep / early checkpoint eval

如果 D4–D7 保存了中间 checkpoint，优先评估早期：

```text
step 100
step 250
step 500
step 750
step 1000
step 1500
step 2000
step 3000
```

不要只看 500/1000/2000/6000。top-k SAE routing 可能在早期就发生离散切换，noharm 也可能不是平滑下降。

目标是找：

```text
compression 已经 >0
already_good 仍 >=30/32
postings 已经低于 D0
MRR 不低于 D0
```

如果存在这种早期点，说明问题主要是 overshoot，可以用 lower LR、shorter training、EMA / model averaging 解决。

如果从很早就丢 good query，说明问题是方向性冲突，不是训练太久。

---

### Step 3：做 lost-good taxonomy，这是下一轮训练前必须做的诊断

对所有 D2/D4/D6/D7 的 already-good lost queries 建表。每条 lost query 至少记录：

```text
dataset
D0 positive rank
D* positive rank
D0 positive score
D* positive score
D0 rank100 score
D* rank100 score
positive score delta
rank100 boundary delta
new negatives above positive 的数量
query active atom overlap: Jaccard(D0, D*)
doc positive active atom overlap: Jaccard(D0, D*)
shared atoms contribution retained ratio
lost shared atom ids
new high-contribution negative atom ids
lost atoms 是否跨过 max_df_ratio cap
atom DF delta
```

重点看四种 failure mode：

**A. positive 自己掉分。**
说明原 positive 的 query/doc shared atom support 被破坏，需要 active-atom anchor 或 positive contribution distill。

**B. positive 分数没怎么掉，但 rank100 boundary 上升。**
说明新 false positives 被抬高，需要 current-index hard negative refresh。

**C. positive 从 top100 掉到 101–150。**
说明是边界脆弱，可以用 cutoff hinge / interpolation / early stop 修。

**D. positive 直接掉出 top500/top1000。**
说明 active routing 崩了，普通 rank loss 不够，需要 atom-level noharm。

还要看 lost-good query 是否稳定：

```text
如果 D2/D4/D6/D7 丢的是同一批 query：
    可以做 targeted noharm replay / atom anchor。

如果每个 run 丢的 query 不同：
    当前 loss family 控制性差，需要更强 trust-region 或结构性方案。
```

---

## 6. 下一轮 Stage-D 训练建议

不建议继续 D4/D5/D6/D7 的简单变体。下一轮应该改成“硬 noharm 约束”版本。

### D9：good-cutoff replay Stage-D

从 D0 起跑。

训练 bucket 建议：

```text
already-good training analog: 50%
compressible SAE@1000 training cases: 50%
absent cases: 0%
```

先不要训练 absent。之前 D1–D3 里 absent->1000 有正信号，但 absent 本质上更可能需要大范围 geometry 改写，对 noharm 风险更高。当前阶段先解决 SAE@1000 compressible，不要同时修 absent。

损失建议：

```text
L =
  0.50 * L_compressible_boundary
+ 0.10 * L_recall
+ 2.00 * L_good_cutoff_margin
+ 0.20 * L_good_shared_atom_anchor
+ 0.02 * L_trust_region
```

其中关键是 `L_good_cutoff_margin`：

```text
L_good_cutoff_margin =
max(0, margin + max_score(current_hard_negatives) - score(good_positive))
```

hard negatives 不应只来自静态 candidate rows，应该包括：

```text
D0 rank 80~150 negatives
current checkpoint top100/top150 negatives
BM25 high-score non-qrel negatives
SAE high-score non-qrel negatives
```

这个 loss 直接对应 hard gate，比 D5 式 base-rank distill 更合适。

---

### D10：dynamic hard-negative refresh

D9 如果仍然 noharm 不稳，就做 D10。

区别是每隔固定 step 重建当前 SAE index 的 hard negatives：

```text
每 250 或 500 step：
  对 good-query training analog 重新取 current top150
  找出压过 positive 或接近 positive 的 negatives
  加入 noharm replay buffer
```

因为 full-corpus index 会随着 SAE 变化而变化，静态 negatives 很容易过期。D4–D7 的 noharm 失败很可能正是这个问题。

---

### D11：active-atom / shared-contribution anchor

如果 lost-good taxonomy 显示 positive 自身 score 下降，应该加入 atom-level anchor。

对 D0 already-good positive pair：

```text
S0 = active_atoms_D0(q) ∩ active_atoms_D0(d_pos)
```

保护这些 base shared atoms 的 contribution：

```text
base_contrib = Σ_{a in S0} q0_a * d0_a
new_contrib  = Σ_{a in S0} q*_a * d*_a

L_anchor = max(0, base_contrib * rho - new_contrib)
```

或者更简单：

```text
保留 q/d 在 D0 top contributing atoms 上的 activation
限制这些 atoms 的 encoder weight drift
```

这比普通 atom margin 更对症。普通 weak atom margin 可能继续推动全局 atom 分离，但这里需要的是：

```text
对 already-good 的原 shared support 不要断
```

---

### D12：DF-cap-aware variant

如果 diagnostics 显示 lost-good 与 max_df_ratio cap crossing 有关，要单独处理。

建议做两个 eval ablation：

```text
1. D* 使用 D* 自己的 DF mask
2. D* 强制使用 D0 的 DF mask
```

如果使用 D0 DF mask 后 noharm 明显恢复，说明问题不是 SAE score 本身，而是 DF cap / postings filter 的离散变化。

对应训练修正：

```text
对 already-good 重要 atoms 加 DF drift penalty
对 near-cap atoms 加 cap-crossing penalty
或者固定一版 deployment DF mask 做比较
```

---

## 7. 暂时不要做的事

**不要继续普通 D8。**
原计划里 D8 是 D4/D5 noharm 通过但 compression 不足时才跑。现在 D4/D5 都没过 noharm，而且 D7 也只到 25/32。weak atom margin 不太可能单独解决 hard gate。

**不要继续简单加 noharm scalar。**
D4–D7 已经显示 noharm scalar / boundary-only 只能把 22/32 拉到 25/32，同时 compression 回落。它没有进入 30/32 附近。

**不要回到 P4 rerank / selector。**
P4/P4c 已经证明 deep selection 不稳定。D4–D7 的信号来自 shared SAE geometry，不来自 rerank。

**不要把 absent 和 compressible 同时作为下一轮主目标。**
absent promotion 可能需要更大几何移动。当前瓶颈是 noharm，应该先只做 compressible SAE@1000 -> SAE@100。

---

## 8. 如果 D9–D12 仍然不过，应切到结构方案

如果 interpolation、early stop、good-cutoff loss、atom anchor 都无法达到：

```text
already_good >= 30/32
compressible->100 >= 5/54
```

那就说明 exact shared-atom sparse dot 可能已经是当前结构瓶颈。

下一步应优先试：

```text
score(q,d) = Σ_a Σ_b q_a C_ab d_b
```

也就是 atom relation graph。

第一版建议：

```text
freeze SAE at D0 or safe interpolation checkpoint
C 初始化为 identity
只训练 sparse off-diagonal C_ab
每个 query atom a 只允许 top-M related doc atoms b
M = 2, 4
off-diagonal 非负或小幅有界
强 noharm gate
```

这个方向的优势是：不改 SAE active atoms，不破坏 D0 的 base shared support。它是在 D0 geometry 上做 additive relation expansion，而不是重写整个 encoder。

如果做得保守：

```text
base exact shared-atom score 保留
related-atom score 只作为小幅 additive boost
```

它比 Stage-D fine-tune 更容易保护 noharm。

---

## 9. 建议更新项目结论

当前项目状态可以改成：

> D4–D7 clean D0-init 实验证明，noharm-constrained Stage-D 的原始 loss 设计没有产生 candidate。Stage-D 仍有明确有效信号：MRR、SAE R@100、postings 均改善，compressible positives 可被压入 top100；但当前几何更新会系统性破坏 already-good query。下一步不再做普通 noharm 权重 sweep，而转向 interpolation / early-stop / cutoff-aware noharm / atom-support anchor / dynamic hard-negative refresh。若这些仍不过，则进入 freeze-SAE atom relation graph。

最短执行顺序：

```text
1. D0-D2 / D0-D4 / D0-D6 / D0-D7 interpolation
2. D4-D7 early step sweep
3. lost-good taxonomy
4. D9 good-cutoff replay, no absent
5. D10 dynamic current-index hard negatives
6. D11 shared-atom anchor
7. DF-cap ablation
8. freeze-SAE atom relation graph
```

现在最关键的问题已经不是“Stage-D 有没有信号”。答案已经是有。关键问题是：

```text
能不能把 Stage-D 从 global geometry rewrite
改成 rank-cutoff-safe / atom-support-preserving rewrite。
```

