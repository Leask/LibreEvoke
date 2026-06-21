## 结论

Q1-DATA v1 **可以保留为下一阶段的数据基底**，但不能作为 promotion 配方直接继续放大。

当前结果说明三件事：

```text
1. Q1-DATA v1 在 candidate-surface 上有效。
2. new_init 当前不适合作主线。
3. full-corpus 转化失败，问题不在简单采样、row_weight 或 noharm loss，而在缺少 full-corpus 真实 hard negatives。
```

所以下一步不应该继续扩 E1/E2/E5，也不应该把 D3/new_init 继续推到更多步数。应启动：

```text
Q1-DATA-MINED-HARD-v1
```

核心是从 full-corpus replay 里挖出真实的高分假阳性、掉队正例、already-good 退化样本，并把它们作为新的 Stage-B hard rows，而不是继续往当前 Q1-DATA 里混更多弱数据。

---

# 1. 这批结果证明了什么

## 1.1 Q1-DATA 的 candidate-surface 收益成立

四格 matched 对照是成功的。9k 时：

```text
old_init + Q1-DATA 相对 old_init + old_data:
  selection      +0.031253
  BM25+SAE MRR   +0.027600
  SAE MRR        +0.052607

new_init + Q1-DATA 相对 new_init + old_data:
  selection      +0.031236
  BM25+SAE MRR   +0.018003
  SAE hit@20     +0.026635
```

这说明 Q1-DATA 的多域、source-balanced、long-tail、failure/noharm rows 不是噪声。它在训练候选面上确实优于旧 C6-style data。

这个结果支持继续使用 Q1-DATA 作为数据基底，但只支持“数据方向有效”，不支持“已可 promotion”。

## 1.2 old_init 明显强于 new_init

new_init 在 old_data 和 Q1-DATA 下都弱于 old_init。9k 时：

```text
new_init + old_data 相对 old_init + old_data:
  selection      -0.016416
  BM25+SAE MRR   -0.011753
  SAE MRR        -0.028453

new_init + Q1-DATA 相对 old_init + Q1-DATA:
  selection      -0.016433
  BM25+SAE MRR   -0.021350
  SAE MRR        -0.069778
```

D1 在 2k、5k、8k、9k 全程领先 D3；D3 不是训练步数不够造成的短期落后，而是在整个 9k 学习曲线上都低一档。

因此下一阶段主线应该是：

```text
old_init + Q1-DATA + mined hard negatives
```

而不是：

```text
new_init + Q1-DATA 继续加步数
```

new_init 可以保留为后续 Stage-A 预训练重做后的分支，但当前不应占主线 GPU 预算。

## 1.3 Q1-DATA 没有通过 full-corpus promotion

M311 full-corpus 三域评估里，D1 old_init Q1-DATA 接近 old reference，但仍略低：

```text
old_data old_init M329 q32:
  MRR@20  = 0.569991
  NDCG@10 = 0.482102
  R@100   = 0.658088
  MAP@100 = 0.392195

Q1-DATA D1 old_init b9000 q32:
  MRR@20  = 0.566304
  NDCG@10 = 0.477445
  R@100   = 0.657642
  MAP@100 = 0.388573
```

宏平均 delta：

```text
MRR@20  -0.003687
NDCG@10 -0.004657
R@100   -0.000446
MAP@100 -0.003622
```

fiqa 和 scifact 主要负向，nfcorpus 基本持平。

这说明 candidate-surface 上学到的排序改进，没有转化为 full-corpus top100 排序改进。

## 1.4 E1/E2/E5 没有解决转化问题

E1 weighted sampling 不崩，但没有超过 clean D1；E2 BM25 noharm 反而明显下降；E5 row_weight v2 是最接近 clean 的版本，但 final 仍未超过 clean D1 b2000。

因此可以排除一个方向：

```text
仅靠当前 candidate-root 内部的 sampling / row_weight / noharm pairwise，
不足以把 Q1-DATA 的 candidate-surface 收益转成 full-corpus 收益。
```

这和之前 M106A 的负向结论一致：单纯加大 qrel/pairwise/noharm 压力不是主要解法，真正需要的是更有效的监督面和 hard-negative surface。simple C6 / M106A 报告也说明，simple C6 的强点是干净 CE 与固定 fusion，而 M106A 的 qrel/pairwise 加压没有带来有效提升。

---

# 2. 失败原因判断

## 2.1 当前 Q1-DATA 主要改善的是“候选面内排序”

Q1-DATA 的训练 root 是 candidate-surface root，`candidate_k=80`。在这个面上，模型看到的是被预先构造好的候选集合。full-corpus retrieval 则会从全库里产生大量训练中没见过的高分假阳性。

所以 D1 的现象可以解释为：

```text
在 curated candidate set 内，Q1-DATA 让正例排得更靠前；
但在 full corpus 中，latent-BM25 仍会召回或抬高一批未被训练面暴露的 false positives。
```

这类问题不是靠同一个 candidate root 内重新加权能修好的。必须把 full-corpus replay 中真实出现的假阳性挖出来，变成训练 rows。

## 2.2 数据 v1 的多域扩展有效，但本地 candidate surface 仍不完整

Q1-DATA v1 的 materialized bank 是 `partial`：LoTTE / BRIGHT 未进入 v1，部分 BEIR 数据只有 qrel/query metadata，没有本地 candidate surface。实际 embedded train root 中，主要数据集分布也比较偏：`nfcorpus=25,396`、`fiqa=18,151`、`hotpotqa=13,631`、`fever=10,698`，而 `scifact=1,175`。

这不否定数据计划，但说明 v1 更像“广覆盖 candidate-surface 扩展”，还不是“full-corpus failure-aware 数据面”。

## 2.3 q96/d192 与 q32/d64 数值完全相同，需要先 sanity check

报告里写到：

```text
Q1-DATA D1 q96/d192 与 q32/d64 数值完全相同。
```

这个结果不能只解释为“宽度无用”。完全相同到所有指标一致，可能有三种情况：

```text
1. 评估 cache 没有按 q/d profile 失效；
2. eval path 实际没有使用 q96/d192；
3. top candidate set 在 max_df_ratio / top_k 下完全不变。
```

第三种可能性存在，但概率较低。下一轮训练前应先做一个 q-profile plumbing sanity check，否则后续所有 q/d profile sweep 都不可信。

---

# 3. 当前决策

## 3.1 保留

```text
Q1-DATA v1 作为基础数据面。
old_init 作为主线 init。
clean multi-positive CE 作为第一版训练目标。
latent_BM25 additive scorer 作为当前默认 scorer。
```

Q1-DATA v1 的 source-balanced 设计仍然有价值，四格对照已经证明它能稳定提升 candidate-surface。

## 3.2 暂停

```text
暂停继续扩 E1/E2/E5 到 5k/9k。
暂停 D3/new_init 主线训练。
暂停继续调 row_weight v1/v2。
暂停提高 BM25 noharm loss。
暂停继续混更多 weak web rows。
```

## 3.3 启动

```text
Q1-DATA-MINED-HARD-v1
```

目标：

```text
把 full-corpus 中真实出现的失败样本加入训练面，
让 candidate-surface 改进能转化成 full-corpus MRR/MAP/NDCG。
```

---

# 4. 下一步计划：Q1-DATA-MINED-HARD-v1

## 4.1 先做非泄漏 full-corpus mining

报告建议直接从 D1 b9000 M311 full-corpus eval 的 fiqa/nfcorpus/scifact 中抽取失败样本。方向正确，但要注意 query leakage。

如果 M311 使用的是最终评估 query，就不能直接把这些 query 的 mined rows 加回训练后再用同一 M311 做 promotion。正确做法：

```text
1. 用 M311 eval 结果做诊断和 taxonomy。
2. 在 train / gate_dev query split 上重新跑 full-corpus replay。
3. 从 train replay 中挖 train hard rows。
4. 从 gate_dev replay 中挖 selection hard rows。
5. heldout / final full-corpus eval 不参与 mining。
```

如果暂时只能从 M311 eval 挖样本，可以做一个 diagnostic-overfit run，但不能把它算作 promotion 证据。

## 4.2 Mining source

使用这些 ranking source 的 union：

```text
D1 b9000 full-corpus top200
old reference M329 full-corpus top200
BM25 top200
BM25+latent top200
sparse_dot / old SAE top200
known qrel positives
```

如果 dense root 可用，再加：

```text
dense top200
BM25+dense top200
```

但第一轮不依赖 dense，避免把任务重新变成 dense distillation。

## 4.3 挖四类 row

### A. high-score false positive rows

从 D1 full-corpus top20/top100 中抽：

```text
高 latent score
无 qrel positive label
排在已知 positive 前面
或替代 old reference 中的 positive
```

细分：

```text
high_df_collision
broad_topic_intruder
entity_intruder
same_topic_not_answer
answer_missing
latent_overboost_low_bm25
```

注意：BEIR 类数据很多 qrels 不完整，未标注不一定是真负例。因此应区分：

```text
judged_nonrel
unjudged_high_score
unjudged_but_replaces_positive
```

`unjudged_high_score` 不应使用过高 row_weight。

### B. missed positive rows

抽这些样本：

```text
old reference top100 命中，但 D1 top100 丢失；
BM25 或 sparse_dot 命中，但 latent-BM25 fusion 丢失；
known positive 在 D1 中 rank > 100；
known positive 在 candidate set 中但被 false positive 压低。
```

这些是 top100 compression 的核心训练样本。

### C. already-good retention rows

抽这些 query：

```text
old reference top20 命中；
D1 top20 未命中或 positive 后移；
BM25-only 强命中但 BM25+latent 变差。
```

这比 E2 的全局 noharm pairwise 更精确。E2 的结果说明，直接加 BM25 noharm pairwise 太粗，会伤 clean CE 排序。下一版应把 noharm 做成 mined rows，而不是全局 loss。

### D. domain-specific failure rows

按域拆：

```text
fiqa:
  finance entity / attribute mismatch
  semantically related but not answer-bearing

scifact:
  evidence-bearing vs same-topic scientific abstract
  citation/claim mismatch

nfcorpus:
  BM25-strong / lexical exact rows
  fallback preservation rows
```

nfcorpus 在当前 D1 下基本持平，因此不应过度修；fiqa/scifact 是优先修复域。

---

# 5. 新数据 root 设计

## 5.1 不替换 Q1-DATA，只做 hard overlay

建议：

```text
Q1-DATA-MINED-HARD-v1
= Q1-DATA clean base
+ full-corpus mined hard overlay
```

初始比例：

```text
70% Q1-DATA clean rows
20% mined full-corpus hard rows
5%  old C6 continuity hard rows
5%  already-good retention rows
```

不要再增加 MS MARCO / StackExchange weak rows。当前问题不是 weak coverage 不够，而是 full-corpus failure 没进训练面。

## 5.2 candidate_k

当前 Q1-DATA 用 `candidate_k=80`。full-corpus top100 转化问题下，`candidate_k=80` 可能太窄，尤其是 missed positives 和 top100 compression rows。

建议做两个版本：

```text
H80:
  candidate_k=80
  用于与 D1 clean 直接可比。

H160:
  candidate_k=160
  用于覆盖 full-corpus top100 false positives + positives。
```

H160 必须有自己的 clean baseline，不能直接拿 H80 的 D1 b2000 做对照。

也就是要跑：

```text
old_init + Q1-DATA clean H160
old_init + Q1-DATA mined H160
```

否则 candidate_k 改动会污染归因。

## 5.3 row_weight 建议

第一版不要复杂化。建议：

| row 类型                                  |  weight |
| --------------------------------------- | ------: |
| human qrel ordinary                     |     1.0 |
| missed positive / top100 compression    |     2.0 |
| judged high-score false positive        |     2.0 |
| unjudged high-score false positive      |     0.7 |
| unjudged but replaces known positive    |     1.0 |
| already-good retention                  |     1.5 |
| dense/BM25/source weak positive         |     0.5 |
| weak web / StackExchange inherited rows | 0.3–0.5 |

不要恢复 E2 式 BM25 noharm pairwise。先让 mined rows 本身提供 noharm 信号。

---

# 6. 实验矩阵

## H0：sanity / audit，不训练

必须先做：

```text
H0a: q32/d64 vs q96/d192 cache/plumbing sanity
H0b: D1 vs old reference query-level delta audit
H0c: false-positive contribution audit
H0d: mined row label leakage audit
```

H0b 输出：

```text
per-query ΔMRR / ΔNDCG / ΔMAP
lost-positive queries
gained-positive queries
D1-only false positives
old-reference-only positives
```

H0c 输出：

```text
top contributing atoms
atom DF / IDF
head atom contribution ratio
BM25 contribution
latent contribution
sparse_dot fallback rank
```

这一步决定 mined rows 的类型分布。

## H1：H80 mined overlay short gate

```text
init = old_init
data = Q1-DATA clean + mined overlay
candidate_k = 80
steps = 2k
loss = clean multi-positive CE
scorer = same as D1
```

对照：

```text
clean D1 b2000 H80
```

通过条件：

```text
candidate-surface selection >= clean D1 b2000 - 0.001
BM25+SAE MRR@20 >= clean D1 b2000 - 0.001
SAE MRR@20 不 collapse
```

但 H1 只用于 smoke，不做 promotion。

## H2：H80 mined overlay full-corpus smoke

H1 过后立刻跑 M311 full-corpus，不要等 5k/9k。

通过条件：

```text
macro MRR@20 >= 0.569991 - 0.001
macro MAP@100 >= 0.392195 - 0.001
macro R@100 >= 0.658088 - 0.001
fiqa/scifact/nfcorpus 任一域 MRR@20 不低于 old reference - 0.005
```

如果 H1 candidate-surface 过，但 H2 full-corpus 不过，说明 mined rows 仍没有命中真实失败。

## H3：H160 clean baseline

```text
init = old_init
data = Q1-DATA clean
candidate_k = 160
steps = 2k
```

目的：

```text
建立 candidate_k=160 的公平 baseline。
```

## H4：H160 mined overlay

```text
init = old_init
data = Q1-DATA clean + mined overlay
candidate_k = 160
steps = 2k
```

对照：

```text
H3
```

通过条件：

```text
H4 candidate-surface >= H3
H4 full-corpus >= H3
H4 full-corpus >= old reference within threshold
```

如果 H160 明显优于 H80，再扩 5k。

## H5：5k full-corpus gate

只扩通过 H2/H4 的版本。

硬 gate：

```text
macro MRR@20 > 0.569991
macro MAP@100 > 0.392195
macro R@100 >= 0.658088
NDCG@10 >= 0.482102 - 0.001
```

domain gate：

```text
fiqa MRR@20 >= old reference - 0.005
scifact MRR@20 >= old reference - 0.005
nfcorpus MRR@20 >= old reference - 0.005
```

如果 5k 通过，再考虑 9k。

## H6：9k confirmation

```text
steps = 9k
selection = mined gate_dev + full-corpus smoke，不再只用 candidate-surface selection
```

9k 的目标不是 candidate-surface best，而是：

```text
full-corpus macro + noharm
```

---

# 7. selection metric 需要修改

当前 selection 是：

```text
BM25+SAE MRR@20 + BM25+SAE hit@20
```

这个指标在 candidate-surface 上选出了 D1，但没有保证 full-corpus promotion。下一轮不能继续只用它做 checkpoint selection。

建议改成两级 selection：

```text
第一层 hard gate:
  mined gate_dev noharm pass
  full-corpus smoke pass

第二层 ranking:
  0.4 * candidate BM25+SAE MRR@20
+ 0.3 * mined_gate_dev MRR@20
+ 0.2 * mined_gate_dev MAP@100
+ 0.1 * first_positive@20
```

如果 full-corpus smoke 成本太高，至少每 1000 或 2000 steps 跑一次 M311 triad smoke。否则会继续得到“candidate surface 很强，但 full-corpus 不过”的 checkpoint。

---

# 8. 对 new_init 的处理

当前不建议继续 D3。理由：

```text
D3 在 2k/5k/8k/9k 都低于 D1；
full-corpus D3 也明显低于 D1；
new_init 只有 pretrain_steps=500 / samples=192k，当前更像 undertrained canary。
```

后续有两个选择：

```text
A. 主线先不动 new_init。
B. 如果 old_init + mined hard 通过，再重新做 new_init_v2：
   更长 Stage-A
   matched pretrain budget
   k-annealing
   usage/dead atom audit
   再做 identical Stage-B。
```

当前不能把 new_init 的失败解释为 RLT-SAE 架构失败，只能说明：

```text
这个具体 new_init checkpoint 不足以替代 old successful Stage-A。
```

---

# 9. 对 Q1-DATA 的修正

## 保留

```text
source-balanced bank
C6 continuity
BEIR QA/fact
scientific/biomedical/technical
entity/finance
long-tail rows
argument/failure rows
noharm rows
```

## 修改

```text
Q1-DATA v1
```

改成：

```text
Q1-DATA v1.1 = Q1-DATA v1 + full-corpus mined hard overlay
```

不要继续：

```text
扩大 weak web rows
扩大 StackExchange rows
重新调 E1/E2/E5 row_weight
直接加 noharm pairwise
直接扩 new_init
```

## 新增 metadata

每个 mined row 必须记录：

```text
mined_from_run
mined_from_split
query_id
dataset_id
corpus_id
full_corpus_rank_source
old_reference_rank
D1_rank
bm25_rank
latent_rank
known_positive_rank
hard_negative_type
judgment_status = judged_nonrel | unjudged | positive | unknown
failure_type
atom_ids_top_contrib
head_atom_ratio
row_weight
leakage_role = train | gate_dev | heldout_excluded
```

没有这些字段，后面无法判断 hard-negative 是否真的有效。

---

# 10. 当前路线图

我建议下一步按这个顺序执行：

```text
Step 1:
  q-profile eval sanity check。
  确认 q96/d192 完全相同不是 cache 或配置问题。

Step 2:
  D1 vs old reference full-corpus error audit。
  找出 fiqa/scifact 负向的 query 和 false positives。

Step 3:
  构建 non-leaky Q1-DATA-MINED-HARD-v1。
  只从 train/gate_dev mining，不污染 final heldout。

Step 4:
  old_init + mined H80 2k。
  用 clean CE，不加 E2 noharm loss。

Step 5:
  立刻跑 M311 full-corpus smoke。
  不等 5k/9k 才发现不转化。

Step 6:
  如果 H80 不够，跑 H160 clean baseline 和 H160 mined。
  保证 candidate_k 改动可归因。

Step 7:
  只有 full-corpus smoke 超过 old reference，才扩 5k/9k。

Step 8:
  old_init 路线过 gate 后，再决定是否重做 new_init_v2 Stage-A。
```

---

## 最终判断

Q1-DATA v1 的实验是有价值的，因为它把问题定位清楚了：

```text
数据多样性本身有效；
new_init 当前不足；
candidate-surface 指标不够；
full-corpus 失败来自未被训练面暴露的真实 hard negatives。
```

所以下一步不是“更多数据”或“更多步数”，而是：

```text
full-corpus mined hard negatives
+ non-leaky train/gate split
+ clean CE short gate
+ 早期 full-corpus smoke
```

建议立即启动 `Q1-DATA-MINED-HARD-v1`，并把 old_init 作为唯一主线。D3/new_init 和 E1/E2/E5 都先暂停。
