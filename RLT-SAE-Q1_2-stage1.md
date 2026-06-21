# 4. 新计划：Q1.2 Old-Recipe Recovery and Surpass

## 4.1 主问题

Q1.2 要回答四个问题：

```text
Q1:
  old pretrain 到底提供了什么 retrieval structure？

Q2:
  当前 new pretrain 是哪一项机制破坏了这个 structure？

Q3:
  能否用新的 objective / data / schedule 恢复 old-level positive coactivation？

Q4:
  恢复之后，能否在 old failure rows 上继续超过 old？
```

而不是直接回答：

```text
能不能把 old core 加进系统？
```

---

# 5. 第一阶段：Old behavior profiling

先把 old init 的有效行为量化出来。

## 5.1 必须建立 old behavior profile

对 old init 记录：

```text
positive_shared_score
positive_shared_count
positive_shared_idf_weighted_score
negative_shared_score
positive/negative separation
first_positive@20/@100
recall@100/@1000
query_high_df_mass by domain
macro/micro/meso atom contribution
domain-wise atom DF distribution
fiqa/nfcorpus positive bridge atoms
```

不要只看一个 shared margin。M316-A 已经证明 margin 可以假改善：positive shared 和 negative shared 同时下降，margin 仍然变好。

## 5.2 old 的目标不是 atom ID，而是功能行为

如果新模型是 fresh pretrain，atom ID 不一定能和 old 对齐。所以不要强制：

```text
new atom_id == old atom_id
```

而应强制功能行为：

```text
对于同一个 query-positive doc pair：
  new positive_shared_score 应接近或超过 old

对于同一个 query：
  new first-positive candidate availability 应接近或超过 old

对于同一个 failure domain：
  new latent recall 应接近或超过 old
```

这避免把训练目标变成“复制 old 字典”，而是变成“恢复 old 的检索功能”。

---

# 6. 第二阶段：Old recipe archaeology

要把 old 当成研究对象，拆它的 recipe。

`simple_c6` 的报告已经说明，当前强 checkpoint 的关键不是复杂多 loss，而是 clean broad Stage-B 初始化、C6 dense-miss rows、multi-positive CE、固定 BM25/SAE fusion scale，以及少量目标。

但现在需要更细地拆：

```text
old pretrain / old init 到底哪部分贡献了 positive coactivation？
```

建议建立一个 lineage 表：

```text
old Stage-A data
old Stage-A objective
old k schedule
old feature_k
old reconstruction / contrastive / qrel usage
old broad Stage-B data
old broad Stage-B objective
old candidate surface
old optimizer steps
old row categories
old hard negatives
old fusion profile
```

然后把所有 new init 的对应字段对齐。

目标是找出差异项，而不是只说“old 比 new 好”。

---

# 7. 第三阶段：Recipe recovery ladder

这是主实验。

不要直接训练一个“全新大模型”。先做一条从 new 到 old 的 recovery ladder。

## 7.1 Ladder A：从 new recipe 回退

从当前 new pretrain 出发，每次只回退一个可疑因素：

```text
A0 current new recipe
A1 remove / weaken usage_balance
A2 remove / weaken dead_atom_revival
A3 remove / weaken high-DF suppression
A4 add positive_shared_coverage
A5 add first_positive_candidate loss
A6 add fiqa/nfcorpus domain coverage
A7 add old-behavior sparse teacher
A8 add old-style data surface
```

每个实验只看：

```text
positive_shared_score 是否恢复
recall@100 是否恢复
first_positive@20 是否恢复
fiqa/nfcorpus 是否恢复
```

不是先看 revived atoms、entropy、DF Gini。

## 7.2 Ladder B：从 old recipe 前进

从 old pretrain recipe 或 old-like reproduction 出发，每次只加入一个新组件：

```text
B0 old recipe reproduction
B1 old recipe + latent-BM25-aware scorer audit
B2 old recipe + mild positive coverage objective
B3 old recipe + expanded failure-domain rows
B4 old recipe + typed hard negatives
B5 old recipe + mild usage balance
B6 old recipe + mild atom revival
B7 old recipe + k-annealing
```

这个 ladder 的作用是判断：

```text
哪些新组件可以在不破坏 old coverage 的情况下带来增益。
```

如果某个组件一加入就造成 M315/M316 那种 diffuse-but-low-recall 形态，就直接定位为破坏项。

---

# 8. 第四阶段：Old-behavior teacher，不是 old-core architecture

这里可以用 old，但不是把 old 冻进最终模型，而是把 old 作为训练信号。

## 8.1 Old sparse teacher loss

定义 old score：

```text
s_old(q, d)
```

定义 new score：

```text
s_new(q, d)
```

只在 candidate rows 内使用低剂量 pairwise teacher：

```text
如果 old 把 positive 排在 negative 前面，
new 至少不能反过来。
```

loss：

```text
L_old_pair =
  max(0, margin - (s_new(q,d+) - s_new(q,d-)))
```

但只对 old 的可靠区域使用：

```text
already_good rows
fiqa/nfcorpus old-recovered positives
old_fallback_union-only positives
```

不要全量蒸馏 old，否则新模型只能复制 old ceiling。

## 8.2 Positive shared regression

M316-A 的核心教训是 positive shared 不能掉。

定义：

```text
pos_shared_new(q,d+)
pos_shared_old(q,d+)
```

加一个 no-regression loss：

```text
L_pos_shared_reg =
  max(0, pos_shared_old(q,d+) - pos_shared_new(q,d+) - ε)
```

如果 atom ID 不对齐，就用功能性 shared score，不用 atom-level ID matching。

## 8.3 First-positive teacher

old 的价值之一是让至少一个正例更早进入候选。

定义：

```text
old_first_positive_score(q)
new_first_positive_score(q)
```

loss：

```text
new 的 best positive score 不低于 old 的 best positive score 太多
```

或者更简单：

```text
for each query:
  max_d+ s_new(q,d+) >= max_d+ s_old(q,d+) - ε
```

这直接针对 M315/M316 中 first_positive@20 大幅下降的问题。

## 8.4 Teacher annealing

old teacher 不能永久主导。建议 schedule：

```text
early:
  old-behavior teacher weight high，用于恢复 coverage

mid:
  teacher weight 降低，qrel CE / positive coverage 主导

late:
  teacher 只用于 no-regression rows
```

例如：

```text
teacher_weight:
  0.30 -> 0.15 -> 0.05
```

目标是：

```text
先追平 old；
然后释放模型去超过 old。
```

---

# 9. 第五阶段：Surpass old，而不是 clone old

追平 old 后，才进入 surpass 阶段。

Surpass 不应该继续优化 old 已经做好的 rows，而应专门优化 old 的失败区域。

## 9.1 Surpass rows

构造：

```text
old_core_miss positives
old top100 miss but dense/BM25+dense hit
old first_positive late rows
old fiqa hard rows
old nfcorpus hard rows
old entity confusion rows
old broad-topic false positive rows
latent-BM25 false positive rows
```

这和文献综述、M106C 的方向一致：扩大 supervision / candidate surface 比单纯加大 loss 权重更有效。综述中也明确把 LACONIC 的两阶段 curriculum、hard-negative schedule、扩大 supervision surface 列为应吸收内容。

## 9.2 Surpass loss

当 new 已达到 old-level 后，loss 改成：

```text
L_surpass =
  1.00 * multi_positive_CE
+ 0.30 * old_miss_positive_coverage
+ 0.20 * first_positive_top20
+ 0.15 * typed_hard_negative_margin
+ 0.10 * domain_failure_coverage
+ 0.05 * old_no_regression
```

注意：

```text
old_no_regression 只防止倒退；
不再强迫复制 old。
```

这样模型才有空间超过 old。

---

# 10. Q1.2 推荐实验矩阵

## M317：old behavior profile

目的：

```text
把 old 的有效 retrieval behavior 显性化。
```

输出：

```text
old positive_shared_score distribution
old first_positive distribution
old domain bridge profile
old fiqa/nfcorpus recovered positives
old high-DF/macro contribution
old failure rows
```

## M318：old recipe reconstruction

目的：

```text
尽量复现 old pretrain / old init recipe。
```

如果完全复现困难，至少做：

```text
old-like recipe fresh run
```

判断：

```text
old-like fresh run 是否接近 old init geometry？
```

如果不能接近，说明还有隐藏 recipe 差异。

## M319：new recipe rollback ladder

目的：

```text
定位 current new recipe 中破坏 positive coactivation 的因素。
```

实验：

```text
current new
- usage/revival emphasis
- high-DF suppression
+ positive coverage
+ first-positive loss
+ domain coverage
+ old-behavior teacher
```

## M320：old recipe forward ladder

目的：

```text
判断哪些新组件可以安全加入 old recipe。
```

实验：

```text
old-like
+ new data
+ new coverage loss
+ new typed negatives
+ k-annealing
+ mild usage balance
+ latent-BM25-aware scorer
```

## M321：homotopy run

目的：

```text
连续地从 old behavior 过渡到 new objective。
```

定义：

```text
L(λ) =
  λ * L_old_behavior_recovery
+ (1 - λ) * L_new_retrieval_objective
```

扫：

```text
λ ∈ {1.0, 0.75, 0.5, 0.25, 0.0}
```

看在哪个 λ 之后出现：

```text
positive_shared_score collapse
first_positive collapse
fiqa/nfcorpus collapse
```

这可以精确定位新目标的破坏强度。

## M322：matched Stage-B continuation

只有 Stage-A recovery 过 gate 后，才做 matched Stage-B：

```text
candidate_init + clean CE 2k/5k/9k
vs
old_init + clean CE 2k/5k/9k
```

M314 的 matched continuation 框架继续保留，因为它是公平比较机制。

## M323：surpass run

只有 M322 追平或超过 old 后，才启动：

```text
surpass rows
typed hard negatives
old-miss coverage
quality-only scorer/gate
latent-BM25 profile training
```

---

# 11. Q1.2 Stage-A gate 重写

旧 gate 问题是容易被 distribution-health 指标骗过。M315 已经证明，new 的 live atoms、revived atoms、activation entropy、top1% postings share、doc DF Gini 都更好，但 recall/first-positive 更差。

所以 Stage-A gate 应该改成两层。

## 11.1 Recovery gate

目标不是超过 old，而是恢复 old 行为：

```text
macro recall@100 >= old - ε
macro recall@1000 >= old - ε
first_positive@20 >= old - ε
positive_shared_score >= old - ε
fiqa recall@100 >= old - ε
nfcorpus recall@100 >= old - ε
```

推荐：

```text
ε = 0.005 ~ 0.010
```

不过这个 ε 可以按实验噪声调。

## 11.2 Surpass gate

只有 recovery gate 过了以后，才看：

```text
old-miss rows recall 提升
dense-miss rows recall 提升
first_positive@20 超过 old
MRR/MAP after matched Stage-B 超过 old
```

这样能避免新方法一开始就被 old 压住，也能避免“指标好看但不召回”的假进展。

---

# 12. 对 old-core / expansion 的新定位

old-core + expansion 不是主计划，但可以保留三个用途。

## 12.1 Diagnostic upper bound

继续用：

```text
old_fallback_union
old + new union
```

判断：

```text
old 和 new 的覆盖是否互补
```

这只是上界，不是最终模型。

## 12.2 Failure mining

从 old_fallback_union 中挖：

```text
只有 old 找到的正例
old-new 分歧 query
old recover but new miss rows
```

这些 rows 用来训练 new pretrain。

## 12.3 Teacher source

old 的 score、rank、positive shared behavior 可以作为 teacher，但 teacher 要 anneal，不能永久绑定。

最终目标仍然是：

```text
single new pretrain method / new checkpoint
```

不是：

```text
old core + patch
```

---

# 13. 与 scorer / latent-BM25 的关系

M316-D 显示 scorer/fusion 可以遮盖一部分 new 的问题。这条路线仍然有价值，但不能替代 pretrain 研究。

BM25 latent 报告已经证明 fixed-SAE latent-BM25 / latent-IDF policy 可行，且 M310/M310b 多域结果支持 scorer/index policy，但也明确说明 ungated global latent-BM25 replacement 不可行，nfcorpus/webis/dbpedia 需要 fallback 或 gate。

所以 Q1.2 中 scorer 的位置应该是：

```text
用于诊断：
  new 是否只是 sparse_dot 不适配？

用于 surpass：
  parity 后用 latent-BM25 profile 提升 old failure rows。

不能用于：
  掩盖 Stage-A positive coactivation collapse。
```

也就是说：

```text
pretrain recovery 和 scorer policy 并行推进，
但不要把 scorer rescue 当成 pretrain 成功。
```

---

# 14. 具体下一步建议

我建议现在不要启动 old-core expansion 主线，而是改成下面顺序：

```text
M317:
  old behavior profile / old failure mining

M318:
  old recipe reconstruction or old-like fresh reproduction

M319:
  new recipe rollback ladder，定位 current new 中破坏 coactivation 的因素

M320:
  old recipe forward ladder，找到能安全加入 old 的新组件

M321:
  old-behavior teacher + homotopy training

M322:
  matched Stage-B 2k/5k/9k continuation

M323:
  parity 后再做 surpass rows + latent-BM25/gate
```

其中 M319/M320 是最关键的研究部分。它们回答：

```text
到底是数据、loss、k schedule、usage balance、high-DF suppression、还是 scorer-aware objective 导致 new 失败？
```

这比直接拼 old core 更有研究价值。

---

# 15. 最终修正

新的判断应该写成：

```text
当前 new init 失败，不代表新 pretrain 路线失败；
它说明当前 new objective 的优先级错了。

old init 是更好的 teacher 和 reference，
不是要被永久保留的 architecture component。

下一步应系统拆解 old recipe，
把 old 的 positive coactivation / first-positive / domain bridge 行为迁移到新训练中；
先追平 old，再在 old-miss / dense-miss / failure-domain rows 上超过 old。
```

所以计划从：

```text
old-core + expansion
```

修正为：

```text
old-recipe recovery + controlled surpass
```

这是更合理的研究路径。
