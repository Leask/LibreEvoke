```text
RLT-SAE-Q1 new init 在 matched Stage-B 公平对比下失败。
```
这次已经不是“fresh pretrain 直接和 simple_c6 比不公平”的问题。M314 做的是我们前面定义的正确比较：`new_init + identical Stage-B` 对 `old_init + identical Stage-B`，并且在 2k、5k、9k 预算下都输了。9000 final 对比里，old 的 selection metric 高 `0.016416`，BM25+SAE MRR@20 高 `0.011753`，SAE-only MRR@20 高 `0.028453`，SAE hit@20 高 `0.024390`。也就是说，BM25 fusion 能遮掉一部分损失，但 SAE 本体明显更弱。

M315 进一步说明失败原因不是 dead atom 或高 DF collapse。相反，new init 的 atom 使用更“健康”：live atoms 更多，revived atoms 更多，activation entropy 更高，query high-DF mass 更低，top1% postings share 和 doc DF Gini 都更低。但它的 latent recall、first-positive 和 domain recall 明显更差。它解决了“分布扩散 / atom 复活 / head concentration”问题，却丢掉了检索所需的正例覆盖和 query-doc 共激活结构。

所以这轮不应进入 `Q1-B+`、64k ceiling 或产品化方向。应该把这个 new init 定位为：

```text
negative control:
  更 diffuse、更低 high-DF、更高 revived atom，
  但 retrieval coverage 更差。
```

---

# 1. M314：matched Stage-B 已经公平判负

M314 的 gate 规则是：

```text
9000 best 和 final selection_metric 都要求 new > old
```

结果：

```text
best:
  old - new selection_metric = +0.013176

final:
  old - new selection_metric = +0.016416
```

两项都失败。

更重要的是，失败不是单个 step 的偶然波动。三个预算下都是 old 优势：

| budget | 对比口径  | old-new selection | old-new BM25+SAE MRR@20 | old-new SAE MRR@20 |
| -----: | ----- | ----------------: | ----------------------: | -----------------: |
|   2000 | best  |         +0.016210 |               +0.009933 |          +0.028127 |
|   5000 | best  |         +0.014726 |               +0.010422 |          +0.025472 |
|   9000 | best  |         +0.013176 |               +0.010486 |          +0.027454 |
|   9000 | final |         +0.016416 |               +0.011753 |          +0.028453 |

这里有两个信号：

```text
1. new init 没有学得更快；
2. new init 到 9000 steps 后也没有追上。
```

而且 SAE-only gap 比 BM25+SAE gap 大很多。9000 final 里：

```text
BM25+SAE MRR@20:
  new = 0.810155
  old = 0.821908
  gap = -0.011753

SAE-only MRR@20:
  new = 0.771793
  old = 0.800246
  gap = -0.028453
```

这说明问题主要在 SAE latent geometry，不是 BM25 fusion 或 Stage-B selection metric 本身。BM25 在融合后只是缓冲了 SAE 的退化。

需要注意：这些 M314 数值是 matched Stage-B candidate/eval surface 上的数值，不应和 simple_c6 full-corpus 指标做绝对数值横比。它的价值是 old/new init 的公平相对比较。

---

# 2. M315：geometry 不是普通 collapse，而是“扩散但不对齐”

M315 的 macro final_pair 很清楚：

```text
latent recall@100:
  new = 0.547190
  old = 0.641549
  delta = -0.094359

latent recall@1000:
  new = 0.743683
  old = 0.825922
  delta = -0.082239

first_positive@20:
  new = 0.640776
  old = 0.760285
  delta = -0.119509
```

这意味着 new init 不只是 top-rank 排序差，而是正例进入 latent candidate surface 的能力也弱。尤其 first-positive@20 下降 `0.119509`，这会直接传导到 Stage-B CE：如果正例在候选中靠后或缺失，Stage-B clean CE 很难把它压进前排。

但与此同时，new init 的 atom 分布指标更好看：

```text
live_atom_count:
  new = 12354.33
  old = 10484.67
  delta = +1869.67

revived_atom_ratio:
  new = 0.173567
  old = 0.031333
  delta = +0.142234

activation_entropy:
  delta = +0.068955

query_high_df_mass:
  new = 0.089426
  old = 0.212470
  delta = -0.123043

top1pct_postings_share:
  new = 0.231409
  old = 0.335805
  delta = -0.104396

doc_df_gini:
  new = 0.817818
  old = 0.878875
  delta = -0.061056
```

直观解释：

```text
new init 学到了更多 atom；
atom 使用更分散；
高 DF / head atom 被压低；
postings concentration 更低；
但 query-doc 正例共激活变差。
```

所以这不是 “dead atoms 太多” 的失败。恰好相反，是 **revival / usage balance / anti-head-concentration 做过头，破坏了 retrieval alignment**。

---

# 3. shared_atom_margin 改善为什么没有带来质量提升

M315 里最容易误读的是 shared atom margin：

```text
macro final shared_atom_margin:
  new = -5613.884358
  old = -80171.954769
  delta = +74558.070411
```

表面上看 new 的 shared atom margin 大幅改善，但 recall 仍然下降。这个结果说明当前 margin 指标不能单独作为 Stage-A gate。

更合理的解释是：

```text
margin 改善主要来自 negative shared contribution 被压低，
而不是 positive shared coverage 被提升。
```

换句话说，new init 可能确实减少了 false-positive atom sharing，但同时也减少了 true-positive q/d shared atom 命中。这样 margin 看起来更好，recall 和 first-positive 却下降。

这和项目早期 probe 总结是一致的：PAE / geometry 指标有诊断价值，但不能替代 full-corpus quality 或 matched Stage-B gate。

下一轮必须把 shared margin 拆成至少四项：

```text
positive_shared_atom_count
positive_shared_atom_score_sum
negative_shared_atom_count
negative_shared_atom_score_sum
```

并新增一个 gate：

```text
positive shared coverage 不能下降。
```

否则模型可以通过“让所有 query/doc 都少共享 atom”来改善 margin。

---

# 4. 失败域：fiqa 和 nfcorpus 说明 macro/head atoms 不能过早压掉

M315 明确指出 `fiqa` 和 `nfcorpus` 是主要失败域。final_pair 里：

```text
fiqa recall@100:
  new = 0.554989
  old = 0.725294
  delta = -0.170305

nfcorpus recall@100:
  new = 0.195358
  old = 0.288352
  delta = -0.092994

nfcorpus recall@1000:
  new = 0.435456
  old = 0.578152
  delta = -0.142697

nfcorpus first_positive@20:
  new = 0.554180
  old = 0.736842
  delta = -0.182663
```

同时 nfcorpus 的 query_high_df_mass 从 old 的 `0.125622` 降到 new 的 `0.018693`，下降非常剧烈。scifact 也从 `0.231996` 降到 `0.022210`，但 scifact recall 损失较小；nfcorpus 损失很大。

这说明：

```text
高 DF / macro atoms 并不全是噪声。
```

在 nfcorpus 这类专业医学/主题型 query 中，某些中高 DF domain atoms 可能承担了必要的 broad semantic bridge。new init 把 high-DF mass 压得太低，减少了误伤，也减少了正例召回。

这和 BM25 latent 路线的已有结论一致：`nfcorpus` 是 latent-BM25 / head-control 的反例域之一，必须有 fallback 或 domain-specific policy，不能做全局高 DF suppression。

---

# 5. 这轮结果对 RLT-SAE-Q1 的含义

## 5.1 原 Q1 的公平比较设计是正确的

这轮证明了 matched-stage 设计有价值。我们没有用 fresh Stage-A 直接撞 simple_c6，而是做了：

```text
new_init + identical Stage-B
vs
old_init + identical Stage-B
```

这个比较现在可以公平判定：

```text
当前 new pretrain 不优于 old init。
```

simple_c6 仍然是最终目标线，但这轮甚至还没有过 old_init matched Stage-B，所以不需要进入 simple_c6 full-pipeline promotion 对比。simple_c6 本身是 broad Stage-B init + 9000 steps clean CE 的多段训练产物，之前把它作为 final line 是合理的。

## 5.2 当前 Stage-A 目标函数方向有偏

new init 的收益集中在：

```text
more live atoms
more revived atoms
higher entropy
lower high-DF mass
lower postings concentration
lower DF Gini
better shared margin
```

但这些没有转化为：

```text
higher recall
better first-positive
better matched Stage-B
```

所以当前 Stage-A 很可能把“分布健康”优化得太强，而把“retrieval alignment”优化得太弱。

更直接地说：

```text
usage_balance / dead_atom_revival / anti-head-concentration
现在不能作为主优化目标，只能作为约束或监控。
```

Stage-A 主目标必须回到：

```text
qrel-positive coverage
query-doc positive coactivation
first-positive candidate availability
domain-specific recall
```

---

# 6. 现在不应该做什么

我建议立即停止这几个动作：

```text
1. 不要用当前 new init 继续跑 Q1-B+。
2. 不要用当前 new init 跑 64k ceiling。
3. 不要因为 revived atoms 多而扩大 n_atoms。
4. 不要把 shared_atom_margin 改善当作 promotion 证据。
5. 不要继续加强 high-DF suppression / usage balance。
6. 不要直接把这条 new pretrain 作为主线 warm-start。
```

原因是根因已经很明确：它不是容量不够，而是 positive coverage / coactivation 不够。如果直接扩大到 64k，可能只会得到更多“活着但不用于召回”的 atom。

---

# 7. 下一步应做的诊断实验

## M316-A：positive coverage decomposition

目标：拆开 “margin 改善但 recall 下降” 的矛盾。

对每个 query-positive doc pair 统计：

```text
positive_shared_atom_count
positive_shared_atom_score_sum
positive_shared_atom_idf_weighted_sum
positive_shared_macro_atom_count
positive_shared_micro_atom_count
positive_top_contributing_atoms
```

对 negative pair 同样统计：

```text
negative_shared_atom_count
negative_shared_atom_score_sum
```

输出：

```text
positive coverage delta
negative suppression delta
margin delta
recall delta
```

判断规则：

```text
如果 positive_shared_score 下降、negative_shared_score 也下降：
  当前 margin 改善是“共同变少”的假改善。

如果 positive_shared_score 上升但 recall 下降：
  问题在 scorer / ranking。

如果 positive_shared_score 下降且 recall 下降：
  问题在 Stage-A coactivation。
```

我预期第一种或第三种更可能。

## M316-B：active-k rescue sweep

目标：判断 new init 是 “atom 排名太分散，需要更高 k” 还是 “语义对齐已丢失”。

在不训练的情况下，对 new/old 做同一组 k sweep：

```text
q_k,d_k:
  32,64
  64,128
  96,192
  128,256
```

观察：

```text
recall@100
recall@1000
first_positive@20
first_positive@100
positive_shared_atom_count
query_high_df_mass
```

解释：

```text
如果 new 在高 k 下迅速接近 old：
  问题是 activation ranking / k budget；
  可以通过 high-k quality training、profile sampling、k annealing 修。

如果 new 高 k 仍明显低于 old：
  问题是 atom semantic alignment；
  需要重改 Stage-A objective 或从 old/broad init warm-start。
```

这一步很关键，因为 Q1 暂时不考虑性能，不应该被低 k 限制误杀。

## M316-C：macro / high-DF atom rescue

目标：验证 nfcorpus/fiqa 是否因为 macro atom 被压掉而掉 recall。

做四个 no-update profile：

```text
P0 current new
P1 new + restore top high-DF query atoms
P2 new + domain macro atom allowlist
P3 new + old high-DF atom fallback / union
P4 old baseline
```

重点看：

```text
nfcorpus recall@100 / recall@1000 / first_positive@20
fiqa recall@100 / first_positive@20
scifact noharm
```

如果 `P1/P2/P3` 能明显救 nfcorpus/fiqa，说明 new init 的主要错误是过度抑制 broad/domain atoms。

## M316-D：scorer grid audit

M314 使用的是 matched clean CE 路径，核心仍接近 simple_c6-style sparse score/fusion。还需要确认 new init 是否只是 `sparse_dot` 不适配。

对 new/old 的 Stage-B checkpoints 跑统一 scorer grid：

```text
sparse_dot
BM25 + sparse_dot
latent_BM25_raw
latent_BM25_sqrt
latent_BM25_log1p
BM25 + latent_BM25_raw
BM25 + latent_BM25_sqrt
BM25 + latent_BM25_log1p
head_prune_1%
domain fallback
```

判断：

```text
如果 latent-BM25 显著救 new：
  geometry 不是完全失败，只是 scorer mismatch。

如果所有 scorer 都救不了：
  Stage-A latent vocabulary / coactivation 失败。

如果只在 scifact 救，fiqa/nfcorpus 不救：
  需要 domain-specific macro policy。
```

BM25 latent 报告已经证明 fixed-SAE latent-BM25 score policy 可行，但不能全局替换；因此这一步应作为诊断，而不是直接 promotion。

---

# 8. 下一版 Q1.1 应该怎么改

## 8.1 Stage-A 主目标改为 coverage-first

当前 new init 的问题说明，Stage-A 不能把 usage balance / revival / anti-head 作为强主目标。建议改成：

```text
L_A_Q1.1 =
  0.40 * positive_coactivation_contrast
+ 0.25 * qrel_positive_coverage_loss
+ 0.15 * first_positive_candidate_loss
+ 0.10 * domain_failure_contrast
+ 0.05 * usage_balance
+ 0.03 * dead_atom_revival
+ 0.02 * low_dose_reconstruction
```

其中前四项必须直接服务检索质量。

新增 `qrel_positive_coverage_loss`：

```text
对每个 query，至少让一个正例 doc 与 query 共享足够多有效 atoms。
```

新增 `first_positive_candidate_loss`：

```text
让 positive doc 在 latent-only candidate score 中进入 top20/top100 的概率上升。
```

usage balance 和 dead atom revival 只保留小权重，不能再主导。

## 8.2 暂时取消 high-DF penalty 的主导地位

Q1 是质量上限阶段，不是成本阶段。当前结果说明：

```text
query_high_df_mass 从 0.212 降到 0.089，
但 recall@100 从 0.642 降到 0.547。
```

这不是可接受的质量 tradeoff。下一版应改成：

```text
high-DF atom:
  记录、分组、gate；
  不在 Stage-A early 强压。

macro atom:
  不默认进入 product candidate generation；
  但 Q1 quality 阶段必须允许参与 recall。
```

尤其 nfcorpus 需要 domain macro atom allowlist 或 fallback。

## 8.3 采用 old-core + new-expansion 的双 bank 结构

直接 fresh pretrain 目前没有赢 old init。下一版可以改成：

```text
Core bank:
  继承 old/broad init atoms
  负责稳定 recall / first-positive

Expansion bank:
  新训练 atoms
  负责补 dense-miss、entity、domain-specific positives
```

结构：

```text
score = score(core atoms) + score(expansion atoms)
```

训练策略：

```text
Stage A1:
  freeze core bank
  train expansion bank

Stage A2:
  unfreeze small adapter / calibration
  keep core recall non-regression loss

Stage B:
  matched clean CE
```

这样可以避免 new pretrain 把 old init 中已经有用的 macro/domain atoms 洗掉。

## 8.4 Stage-B 先不要复杂化

M314 已经显示，在 identical clean CE 下 new init 输。这说明当前瓶颈在 init / Stage-A，不是 Stage-B loss 复杂度不足。

下一轮仍应先做：

```text
old_init + clean CE
new_Q1.1_init + clean CE
```

只有 new_Q1.1 在 clean CE matched continuation 中赢 old，再加入：

```text
first_positive loss
typed hard negative margin
domain noharm loss
```

否则复杂 Stage-B 会掩盖 Stage-A 问题。

---

# 9. 修订后的 gate

当前 Q1 的 Stage-A gate 需要收紧。不能只看 atom distribution 变好。

## Stage-A gate v2

必须满足：

```text
new Stage-A >= old Stage-A
```

至少在以下核心质量指标上不差：

```text
latent recall@100
latent recall@1000
first_positive@20
first_positive@100
positive_shared_atom_count
positive_shared_atom_score_sum
fiqa recall@100
nfcorpus recall@100
```

允许作为附加正项，但不能单独过 gate：

```text
dead_atom_ratio 下降
live_atom_count 上升
revived_atom_ratio 上升
activation_entropy 上升
top1pct_postings_share 下降
doc_df_gini 下降
shared_atom_margin 上升
```

也就是说：

```text
distribution health 是 monitor；
positive coverage 是 gate。
```

## Stage-B gate v2

保持 M314 的规则：

```text
new_init + same Stage-B budget
>
old_init + same Stage-B budget
```

但新增解释条件：

```text
如果 BM25+SAE 输而 SAE-only 赢：
  可能是 fusion/scorer 问题。

如果 SAE-only 输而 BM25+SAE 少输：
  是 SAE geometry 问题。

如果 recall/first-positive 输：
  是 coverage 问题，不能靠 rerank 解决。
```

这次属于第三类。

---

# 10. 推荐的下一轮实验顺序

```text
M316-A:
  positive/negative shared atom decomposition

M316-B:
  q_k/d_k high-k rescue sweep

M316-C:
  macro/high-DF atom rescue on fiqa/nfcorpus

M316-D:
  scorer grid audit: sparse_dot vs latent-BM25 profiles

M317:
  Q1.1 coverage-first Stage-A small run

M318:
  old-core + new-expansion dual-bank run

M319:
  matched Stage-B 2k/5k/9k continuation for Q1.1
```

不要跳到：

```text
64k ceiling
Q1-B+
latency/cost optimization
production score-policy review
```

---

# 11. 最终判断

这次实验不是“模糊负向”，而是给了一个有用结论：

```text
当前 Q1 new pretrain 把 atom distribution 变得更分散、更低集中、更少 high-DF，
但损失了 positive coverage 和 first-positive candidate availability。
```

因此下一步的主线应从：

```text
revive more atoms / reduce high-DF / improve margin
```

改成：

```text
preserve or improve positive query-doc coactivation,
especially on fiqa and nfcorpus,
then再谈 atom distribution 和 cost。
```

具体决策：

```text
当前 new init:
  不 promotion；
  不继续 B+；
  不扩大 64k；
  作为 diffuse-negative-control 保留。

下一版 Q1.1:
  coverage-first Stage-A；
  降低 usage/revival/high-DF suppression 权重；
  增加 positive coverage / first-positive loss；
  尝试 old-core + new-expansion 双 bank；
  用 matched Stage-B 重新公平验证。
```
