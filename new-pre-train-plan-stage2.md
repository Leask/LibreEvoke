你的判断是对的，而且我会把结论再收紧一点：

```text
B0 + A2 balanced = coverage-biased / GSQ-biased positive signal
但不是可接受的 Stage-A sparse endpoint。
```

它不是“干净胜利”，也不应该直接扩大训练。当前结果非常像历史 Stage-A continuation 的模式：coverage 和 dense-like preservation 上升，但 high-frequency atoms、postings、DF concentration 同步上升。项目报告里也记录过这个模式：Stage-A latest / continuation 会提升 coverage，但 high-frequency atoms 和 fanout 上升；同时 PAE-style eval 明确要求看 eRank-R / P2，也就是 atom 使用率、dead atoms、DF concentration 和 postings fanout，而不是只看 GSQ-R。 

---

## 1. 这组结果的真实含义

A2 balanced 的好处是真实的：

```text
BM25+SAE MRR@20:        +0.0023
BM25+SAE R@100:         +0.0035
SAE MRR@20:             +0.0042
Dense positives preserved: +0.0282
query_hit@1000:         +0.0135
recall@1000:            +0.0107
first positive rank drift: 55.89 -> 51.38
```

这些说明 A2 balanced 确实让 sparse space 更接近 dense / qrel local neighborhood，尤其 deep coverage 和 GSQ-R 更好。

但代价更大：

```text
SAE postings touched:
  744,753 -> 1,176,843
  +432,090
  +58.0%

SAE accumulator entries:
  316,502 -> 445,353
  +128,851
  +40.7%

top 1% doc atoms postings share:
  0.1216 -> 0.1843
  +0.0627
  +51.6%

doc atom DF gini:
  0.5324 -> 0.7432
  +0.2108
  +39.6%

positive-vs-negative contribution margin:
  0.1515 -> 0.1365
  -0.0150
  -9.9%
```

这个 tradeoff 不合格。之前 baseline pass 规则已经把 postings、top1% postings、doc DF gini、positive/intruder margin 放进主选择标准，并要求 postings 不超过 B0 的约 1.05 倍、positive/intruder margin 不恶化。 当前 A2 是 **1.58x postings**，而且 margin 下降，所以按 PAE / endpoint 标准应判为 fail。

更准确的分类是：

```text
A2 balanced:
  retrieval proxy: pass
  GSQ / deep coverage: pass
  P2 / fanout / DF concentration: fail
  SSC margin: fail
  endpoint readiness: fail
```

---

## 2. 主要诊断

A2 balanced 很可能在做这件事：

```text
用更高频、更通用的 semantic atoms 扩大命中面，
从而提高 dense-positive preservation 和 recall，
但这些 atoms 同时也连接了更多 negatives / intruders。
```

这解释了为什么：

```text
dense positives preserved 上升
query_hit@1000 上升
weighted sparse cosine 上升
```

同时：

```text
postings 大涨
top1% postings share 大涨
DF gini 大涨
positive-vs-negative contribution margin 下降
```

也就是说，A2 的提升不是来自“更干净的稀疏分解”，而是来自“更宽、更集中的语义广播”。这对 dense-neighborhood preservation 有利，但对倒排索引和 noharm 不利。

这个模式和后续 Stage-D 的历史问题是同一类：rank100 边界附近的 intruder contribution 会吃掉 already-good positives。报告里的 lost-good 分析也指出，noharm 失败集中在 boundary-fragile already_good，且 stable lost queries 中 positive/intruder shared contribution margin 本来就偏负，后续训练方向会让 intruder contribution 增长更快。

---

## 3. 立即调整：不要扩大 A2，先做 iso-cost eval

下一步第一件事不是训练，而是判断：

```text
A2 的收益在同等 postings / accumulator budget 下还在不在？
```

因为 fixed profile 固定了 active-k 和 max_df_ratio，但没有固定实际 postings touched。项目报告也说明 fixed-profile eval 的目的是控制 active-k、DF cap、fusion scale 和 top_k，防止配置差异混进模型比较；但现在问题是同一 profile 下实际 scan cost 大幅不同，所以需要加一个 **iso-cost eval**。

### 3.1 做 DF cap sweep

对 baseline、A2 seed207、A2 seed208 做同一组 sweep：

```text
max_df_ratio:
  0.12
  0.10
  0.08
  0.06
  0.04
  0.03
```

目标不是找最高 MRR，而是找：

```text
postings touched ≈ baseline postings
accumulator entries ≈ baseline accumulator entries
```

然后比较：

```text
BM25+SAE MRR@20
BM25+SAE MAP@100
BM25+SAE R@100
SAE MRR@20
SAE R@100
query_hit@1000
positive-vs-negative margin
```

判断规则：

```text
如果 A2 在 postings ≈ baseline 时仍然赢：
  A2 的 geometry 有真实收益，值得做 fanout-controlled retrain。

如果 A2 在 postings ≈ baseline 时优势消失：
  A2 的收益主要来自多扫 postings，不应作为 Stage-A 方向。
```

### 3.2 做 IDF / high-DF atom downweight sweep

再做一个轻量 score-level sweep：

```text
score(q,d) =
  Σ_i q_i d_i * idf_i^α

α:
  0.00
  0.25
  0.50
  0.75
  1.00
```

同时测 query-side high-DF atom pruning：

```text
从 query active atoms 中去掉 doc_df 最高的:
  0%
  5%
  10%
  20%
```

这一步能区分两种情况：

```text
情况 A:
  A2 的高频 atoms 只是 score 太大。
  IDF downweight 可以保留 recall，同时恢复 margin。

情况 B:
  A2 的 support 本身被高频 atoms 占据。
  IDF downweight 后 recall/MRR 崩，说明必须改训练和 top-k selection。
```

### 3.3 做 checkpoint time sweep

如果有 2.5k / 5k / 10k / 15k checkpoint，直接重评；没有就重跑 seed207/208 但只为了保存这些点。

重点看：

```text
20k 之前是否存在 Pareto checkpoint：
  retrieval 已经略高于 baseline，
  但 postings / gini / top1 share 尚未失控。
```

当前 20k best 是按 retrieval score 选的，不按 P2 选。很可能 5k 或 10k 是更好的 sparse endpoint。

---

## 4. 修改 selection：raw score 不能再选 best.pt

现在的 selection 必须加入 hard gate。建议从现在开始，Stage-A best 不再允许只靠 retrieval score / GSQ score。

### 4.1 Hard gate

以当前 baseline 为参照：

```text
baseline postings = 744,753
baseline accumulator = 316,502
baseline top1 share = 0.1216
baseline doc DF gini = 0.5324
baseline margin = 0.1515
```

建议 hard gate：

```text
postings touched <= baseline * 1.10
  <= 819,228

accumulator entries <= baseline * 1.10
  <= 348,152

top1 doc atoms postings share <= baseline + 0.02
  <= 0.1416

doc atom DF gini <= baseline + 0.05
  <= 0.5824

positive-vs-negative margin >= baseline - 0.005
  >= 0.1465
```

更严格 endpoint gate：

```text
postings touched <= baseline * 1.05
top1 share <= baseline + 0.01
doc DF gini <= baseline + 0.03
margin >= baseline
```

按这个标准，当前 A2 20k 明确不通过。

### 4.2 新 selection score

hard gate 通过后再算：

```text
S =
  + 0.25 * z(BM25+SAE MRR@20)
  + 0.20 * z(BM25+SAE R@100)
  + 0.15 * z(SAE MRR@20)
  + 0.15 * z(query_hit@1000)
  + 0.10 * z(GSQ-R)
  + 0.10 * z(positive-vs-negative margin)
  + 0.05 * z(LPC-R)

  - 0.20 * z(postings touched)
  - 0.15 * z(top1 postings share)
  - 0.15 * z(doc DF gini)
  - 0.10 * z(accumulator entries)
```

更简单也可以：

```text
先 hard gate；
再按 BM25+SAE MRR@20 + BM25+SAE R@100 + SAE MRR@20 选。
```

不要把 P2 只作为 logging。P2 必须进入 checkpoint selection。

---

## 5. 训练方向：做 A2-F，而不是 A2-extended

下一批实验建议命名成：

```text
A2F = A2 balanced + fanout/DF control
```

不要继续：

```text
A2 balanced 20k -> 60k / 90k
```

因为现在已经看到 20k 的 P2 明显恶化。继续扩大训练大概率只会得到更强 coverage 和更糟 DF concentration。

---

## 6. A2-F 的具体 loss 修改

当前问题不是普通 L1 不够，而是 **top-k support 选到了高 DF atoms**。在 fixed top-k=96 下，每个 doc 仍然会贡献 96 个 postings，L1 只缩小 value，不一定减少 postings。必须直接约束 atom selection 和 query scan cost。

建议加入四个 fanout-aware loss。

### 6.1 Document DF cap loss

维护 document-side atom DF EMA：

```text
df_ema_i = EMA(mean_doc_batch[atom_i selected])
```

加入：

```text
L_doc_df_cap =
  mean_i ReLU(df_ema_i - τ_df)^2
```

`τ_df` 不要拍脑袋，可以从 baseline 取：

```text
τ_df = baseline 的 p99 atom DF
或
τ_df = 让 top1 share ≈ 0.12 的阈值
```

目标是防止少数 atoms 变成 semantic hubs。

### 6.2 Query scan-cost loss

postings touched 主要由 query 选到哪些 doc-high-DF atoms 决定，所以要加 query-side penalty：

```text
L_query_scan =
  E_q [ mean_{i ∈ TopK(q)} stopgrad(log(1 + df_ema_i)) ]
```

这个 loss 直接惩罚 query active atoms 落到高 doc-DF atoms 上。

这比只惩罚 doc DF 更关键，因为即使 doc 侧有高 DF atom，只要 query 不选它，scan cost 和 false positives 都可控。

### 6.3 Top-mass / concentration loss

直接对 top1% postings share 建 proxy：

```text
L_topmass =
  ReLU(top1_mass(df_ema) - target_top1_mass)^2
```

target 建议：

```text
target_top1_mass = 0.13 或 0.14
```

因为 baseline 是 0.1216，A2 是 0.1843。第一轮不要强行压到 0.1216，可先压回 0.14 以下。

### 6.4 High-DF value penalty

防止高 DF atoms 即便被选中也贡献过大：

```text
L_highdf_value =
  E_x [ Σ_{i ∈ TopK(x)} z_i^2 * stopgrad(df_ema_i^γ) ]

γ:
  0.5 或 1.0
```

这项主要修 positive-vs-negative contribution margin。

---

## 7. 推荐 A2-F 实验矩阵

先不要大矩阵。建议 5 个 run，每个先 10k，只有通过 hard gate 的再到 20k。

### F0：A2 balanced 原样复现，但新 selection

```text
目的：
  建立新 hard-gate selection 下的时间曲线。

训练：
  A2 balanced B0
  seed207 或新 seed
  20k

保存：
  2.5k / 5k / 10k / 15k / 20k

选择：
  hard gate + iso-cost score
```

如果早期 checkpoint 过 gate，这可能已经够用。

### F1：A2 + stronger DF loss

```text
L = L_A2 + 4x L_df_fanout
```

或者如果当前已有 `loss_fanout_weight`：

```text
fanout_weight:
  current * 4
```

只改这一项，验证是否能压住 top1 share / gini。

### F2：A2 + query scan penalty

```text
L = L_A2 + λ_query_scan * L_query_scan

λ_query_scan:
  0.05
  0.10
```

这是最直接针对 postings touched 的 variant。

### F3：A2 + DF cap + query scan

```text
L = L_A2
  + 4x L_df_fanout
  + 0.05 * L_query_scan
```

这是最可能成为主线的 variant。

### F4：A2-lite sampling

不要立刻放弃 balanced sampling。先降强度：

```text
sample_mix:
  50% A2 balanced
  50% A0/A1 original
```

或者直接调比例：

```text
BEIR docs:        50%
BEIR queries:     10%
neutral docs:     30%
neutral queries:  10%
```

目标是保留 query / GSQ 收益，但减少高频 common atom 形成。

### F5：A2 warmup -> fanout consolidation

```text
0k-5k:
  A2 balanced
  弱 DF penalty

5k-20k:
  A2-lite 或 A0/A1 mix
  强 DF / query-scan penalty
```

这个 schedule 的直觉是：

```text
早期用 A2 学 query-visible support；
后期用 fanout loss 把 support 从 high-DF hubs 推回更分散的 atoms。
```

---

## 8. 可以加一个 IDF-aware TopK 变体

如果工程上容易，我建议单独做：

```text
B0-IDFTopK
```

不要改 score head，只改 top-k selection：

```text
selection_logit_i =
  raw_logit_i - α * log(1 + df_ema_i / τ)

active = TopK(selection_logit, k=96)

value_i = raw_logit_i
```

α sweep：

```text
0.05
0.10
0.20
0.40
```

这个变体很适合当前问题，因为它不破坏 B0 的 logit/value tied inductive bias，但会显式阻止 high-DF atoms 霸占 top-k support。

如果只做 post-hoc，也可以在 re-encoding 时用：

```text
selection_logit_i =
  raw_logit_i + α * idf_i
```

然后重新生成 doc/query sparse index。这个实验能快速回答：

```text
A2 checkpoint 里是否已经有可用的低 DF atoms，只是被 high-DF atoms 挤出 top96？
```

如果 post-hoc IDFTopK 有效，优先做 train-time IDFTopK。
如果 post-hoc IDFTopK 无效，说明训练本身没有学出足够好的低 DF alternatives，需要改 sampling/loss。

---

## 9. 暂时不建议做什么

### 不建议直接扩大 A2

不建议：

```text
A2 20k -> 60k
A2 20k -> 90k
A2 加 seed
```

除非先证明早期/iso-cost 下 A2 仍有真实收益。否则只是扩大 high-DF hub 问题。

### 不建议直接进入 Stage-B 作为主线

可以把 raw A2 当一个 diagnostic upper-bound init，但不应作为主 Stage-B init。原因是它已经带着明显 fanout debt 和 margin debt。后续 Stage-B/Stage-D 很可能把这个 debt 放大，尤其在 boundary intruder 上。报告已有历史结论：普通 Stage-D 继续训练没有找到更好 frontier，下一轮应转 intruder-aware noharm，而不是继续普通训练。

### 不建议重启 B2/B3

B2/B3 当前低太多，和这次 P2 问题不是同一层问题。现在应先在 B0 上解决 fanout/DF。

### 不建议马上上 teacher

teacher-KL / reconstruction / high recall 这类方向历史上已经出现过“coverage / continuity 有信号，但 full-corpus fused ranking 或 fanout 变差”的模式。报告里也建议 teacher 后置，每次只加一个因素，并规定只提升 dense preservation / reconstruction、postings 增加 5-10%、margin 恶化时应停止。 

---

## 10. 下一步最小执行计划

我建议按这个顺序：

```text
P0. 重新标记当前结果
    A2 balanced raw:
      retrieval-positive
      P2-failed
      not endpoint

P1. No-retrain diagnostics
    baseline vs A2 seed207/208:
      DF cap sweep
      IDF score sweep
      query high-DF pruning sweep
      iso-postings comparison

P2. Checkpoint time sweep
    2.5k / 5k / 10k / 15k / 20k
    用 hard gate 重新选 best

P3. A2-F training
    F1: stronger DF loss
    F2: query scan penalty
    F3: DF + query scan
    F4: A2-lite sampling
    F5: A2 warmup -> fanout consolidation

P4. 只有通过 hard gate 的 checkpoint 进入 Stage-B smoke
```

Stage-B smoke 的 candidate 不应超过 3 个：

```text
C0:
  baseline

C1:
  raw A2 20k
  只作为 coverage-biased upper-bound / diagnostic

C2:
  best A2-F checkpoint
  必须通过 P2 hard gate
```

---

## 11. A2-F 通过标准

建议第一轮 pass 条件：

```text
retrieval:
  BM25+SAE MRR@20 >= baseline + 0.0015
  BM25+SAE R@100 >= baseline + 0.0020
  SAE MRR@20 >= baseline + 0.0025

coverage:
  query_hit@1000 >= baseline + 0.005
  dense positives preserved >= baseline + 0.010

P2 / fanout:
  postings touched <= baseline * 1.10
  accumulator entries <= baseline * 1.10
  top1 share <= 0.14
  doc DF gini <= 0.60

SSC:
  positive-vs-negative margin >= baseline - 0.005
```

严格 endpoint pass：

```text
postings touched <= baseline * 1.05
top1 share <= 0.13
doc DF gini <= 0.57
margin >= baseline
```

如果没有任何 A2-F 通过这些条件，就回退：

```text
A0/A1 B0 remains endpoint baseline
A2 balanced is only a diagnostic showing where coverage can be bought with fanout
```

---

## 12. 当前决策

我会把当前阶段决策写成：

```text
B0 + A2 balanced 证明 balanced sampling 能提高 GSQ / deep coverage / retrieval proxy，
但它通过 high-DF atom concentration 和更高 postings 实现收益。
因此 raw A2 不通过 Stage-A endpoint gate。

下一步主线：
  B0 architecture 保持；
  A2 sampling 保留为候选；
  训练目标转向 fanout/DF-constrained A2-F；
  checkpoint selection 改为 hard P2 gate + iso-cost retrieval。
```

这比“继续 A2”更稳，也比“放弃 A2”更有信息效率。A2 给出的有用信号是：query-balanced / BEIR-aware sampling 确实能把 positives 拉进 sparse manifold；现在要解决的是不要让它通过少数 high-DF atoms 来完成这件事。

