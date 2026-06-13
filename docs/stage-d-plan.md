## 结论

这组结果基本判定：**P4c selection fail。下一步应停止 P4 rerank / promotion 系列，进入 Stage-D shared SAE fine-tune。**

理由很直接：

```text
1. S1/S2/S3 在 CV 上看起来有信号，但 heldout 全部坍缩。
2. heldout selected@8 只有 2~3/54，低于 P4c fail 线，也低于 P4.2 safe baseline 的 5/54。
3. S3 atom-shared 没有带来正信号，说明 candidate-local atom scorer 这条路暂时没有证据。
4. 旧 P4 delta 的强信号只存在于 “deep positive vs top100 negative”，在真正的 deep pool 内部选择任务上失效。
```

所以现在不是 insertion/noharm 问题，也不是 P4a/P4b/P4c 模型形式还没调好。问题更基础：

```text
SAE@101~1000 里虽然有正例，
但当前 candidate-level features 无法稳定区分 deep positive 与 deep negative。
```

这时继续做 reranker/promotion 的收益很小。该回到 shared SAE geometry，让 positive 在 first-stage SAE 排名中更自然地靠近 top100。


## 3. 现在应该进入 Stage-D

Stage-D 的目标不是 rerank SAE@1000，而是直接改变 shared SAE geometry：

```text
positive in SAE@101~1000
-> positive in SAE@100
```

仍然保持你的约束：

```text
不做 union
不做 BM25 多路聚合
不做 query/doc split
不做 positive-injected eval
```

Stage-D 是单路 SAE retrieval 主线。

当前 M160A 架构是 shared query/doc SAE：1024-d embedding 经 `AdaptiveTopKSAE` 映射到 16384 atoms，每条 query/doc 保留 top-96 active atoms进入 sparse inverted retrieval；`DifferentiableSparseRetriever` 虽有 query/doc 两侧接口，但当前 M160A 实际共享同一套 SAE 权重。

所以 Stage-D 应继续使用 shared SAE，不再拆 query/doc。

---

## 4. Stage-D 实验目标

### 主目标

```text
提高 SAE@100
```

具体是：

```text
1. compressible queries 中，positive 从 rank 101~1000 进入 top100；
2. already_good queries 不被破坏；
3. absent@1000 尽量减少，但不是第一阶段硬目标；
4. postings / DF concentration 不爆；
5. BM25+SAE fixed-profile 不明显退化。
```

### 不再优化的目标

```text
1. P4 deep selection AP
2. candidate rerank MRR
3. query adapter target atoms
4. union oracle ceiling
```

这些已完成诊断任务。

---

## 5. Stage-D 数据：SAE-C7

从当前主线 checkpoint 重新 mine：

```text
base_checkpoint = b2-recall020-broad-step12000
candidate_source = SAE@1000
```

当前消融矩阵里，`b2-recall020-broad-step12000` 在 true broad-init 12000-step 自动 best eval 上 BM25+SAE MRR/MAP/NDCG 优于 clean 9000-step `b2-recall020`，同时 postings touched 降到约 1.98M；它是最合适的 Stage-D 起点。

### 5.1 分桶

对 train queries 重新生成：

```text
already_good:
  positive in SAE@1~100

compressible_200:
  positive in SAE@101~200

compressible_500:
  positive in SAE@201~500

compressible_1000:
  positive in SAE@501~1000

absent_1000:
  positive not in SAE@1000

false_positive_top100:
  SAE@1~100 high-score non-positive
```

### 5.2 数据样本

每条 query 构造 candidate set：

```text
positives:
  all qrel positives
  if positive absent from SAE@1000，可以 force insert，但标记 source=forced

negatives:
  top100 non-positive
  boundary negatives rank 80~150
  same-bucket deep negatives
  high shared-atom false positives
```

注意：Stage-D 训练可以 force-insert qrel positives，因为它在训练 shared SAE geometry。
但 eval 不能 force insert。

---

## 6. Stage-D loss 设计

### 6.1 SAE-only multi-positive CE

只用 SAE score，不用 BM25/fused：

```text
L_sae_ce =
  logsumexp(score_sae(q, candidates))
  - logsumexp(score_sae(q, positives))
```

目的：

```text
直接提升 SAE ranking geometry。
```

---

### 6.2 Boundary pairwise

重点 loss：

```text
positive in rank 101~1000
>
top100 false positives
```

```text
L_boundary =
  mean softplus(margin - (score_pos - score_neg_top100))
```

建议分 bucket 加权：

```text
compressible_200: 1.0
compressible_500: 1.0
compressible_1000: 0.3~0.5
```

不要一开始强推 501~1000。那部分 gap 很大，容易破坏 already_good 和 fanout。

---

### 6.3 False-positive atom margin

从 simple C6 的结果看，主要收益来自降低 false-positive shared-atom contribution，而不是粗暴提高正例 contribution。报告中也写到 simple C6 的 atom margin 最高，主要来自更低的 false-positive atom contribution。

因此 Stage-D 应加入：

```text
L_atom_margin =
  relu(
    margin
    + shared_contrib(q, false_positive)
    - shared_contrib(q, positive)
  )
```

只对 high-confidence false positives 使用。

---

### 6.4 No-harm loss

对 already_good：

```text
positive 应继续高于 top100 hard negatives
```

```text
L_noharm =
  mean softplus(margin - (score_pos_good - score_neg_top100))
```

再加一个 rank protection：

```text
positive_good 不应掉出 top100 candidate boundary
```

---

### 6.5 Low recall regularizer

保留：

```text
loss_recall = 0.20
```

理由：已有消融显示 low recall020 是目前最稳定的 shared SAE 正方向；`b2-recall020` 和 true broad step12000 都是主线正证据。高 recall、teacher-KL、reconstruction、complement、unfreeze-scale 都没有更稳定转化为 full-corpus ranking。

---

### 6.6 总 loss 第一版

```text
L =
  1.00 * L_sae_ce
  + 0.50 * L_boundary
  + 0.20 * L_recall
  + 0.20 * L_atom_margin
  + 0.20 * L_noharm
```

如果 noharm 掉太多：

```text
L_noharm -> 0.40
```

如果 compressible 不动：

```text
L_boundary -> 0.75
```

设计时应守住的边界

Stage-D 可以加：

SAE-only CE
boundary pairwise
small recall020
false-positive atom margin
noharm

Stage-D 暂时不要加：

teacher KL
reconstruction
complement
unfreeze scale
query/doc LoRA
positive-injected eval
BM25/union candidate source

原因：这些方向已有较强负证据，或者与当前“单路 SAE@100”目标不一致。


---

## 7. Stage-D 采样

按 query bucket 采样：

```text
50% compressible
25% false_positive_top100 / boundary
20% already_good
5% absent_1000
```

compressible 内部：

```text
compressible_200: 40%
compressible_500: 40%
compressible_1000: 20%
```

第一轮不要让 absent 和 501~1000 主导。
它们更可能需要更大 geometry shift。

---

## 8. Stage-D 实验矩阵

先跑小矩阵，不要一次开很多。

### D0：baseline re-eval

```text
base = b2-recall020-broad-step12000
eval:
  SAE@100 / @200 / @500 / @1000
  compressible buckets
  already_good noharm
  postings / DF
```

### D1：SAE-C7 CE only

```text
L =
  1.0 * L_sae_ce
  + 0.2 * L_recall
  + 0.2 * L_noharm
```

目的：

```text
确认只用 SAE CE 是否已经能压缩 deep positives。
```

### D2：CE + boundary

```text
L =
  1.0 * L_sae_ce
  + 0.5 * L_boundary
  + 0.2 * L_recall
  + 0.2 * L_noharm
```

这是主实验。

### D3：CE + boundary + atom margin

```text
L =
  1.0 * L_sae_ce
  + 0.5 * L_boundary
  + 0.2 * L_recall
  + 0.2 * L_atom_margin
  + 0.2 * L_noharm
```

目的：

```text
控制 false-positive shared atoms。
```

### D4：boundary stronger

```text
L_boundary = 0.75
compressible_1000 weight = 0.3
```

只有 D2/D3 压缩不够时跑。

### D5：noharm stronger

```text
L_noharm = 0.40
```

只有 already_good 掉太多时跑。

---

## 9. Stage-D 训练设置

建议：

```text
init_checkpoint:
  b2-recall020-broad-step12000

steps:
  3000 / 6000 / 9000

save_checkpoint_steps:
  1000,3000,6000,9000

eval_every:
  500 或 1000

fusion scales:
  frozen
  SAE=1.0
  BM25=0.45
```

虽然 Stage-D 主目标是 SAE-only，但仍保持 fusion scale frozen，避免 scale calibrator 混杂。

---

## 10. Stage-D 评估

### 10.1 SAE-only 主指标

```text
SAE MRR@20
SAE MAP@100
SAE NDCG@10
SAE R@100
SAE R@1000
positive_in_SAE@100
positive_in_SAE@1000
```

### 10.2 Compression 指标

沿用 E1/P4 的 111 heldout：

```text
compressible->100
compressible->20
compressible rank median before/after
already_good retained@100
already_good retained@20
absent_to_1000
```

### 10.3 成本指标

```text
sae_postings_touched
accumulator_entries
top1% postings share
doc DF gini
dead_doc_atom_ratio
dead_query_atom_ratio
```

### 10.4 Fusion sanity

虽然不是主目标，也要记录：

```text
BM25+SAE MRR@20
BM25+SAE MAP@100
BM25+SAE NDCG@10
BM25+SAE R@100
```

避免 SAE-only 提升但 fused ranking 崩。

---

## 11. Stage-D 通过标准

### Soft pass

```text
SAE R@100 上升
compressible->100 >= 8/54
already_good retained@100 >= 30/32
postings touched 增加 <= 10%
BM25+SAE MRR/MAP 无明显下降
```

### Strong pass

```text
compressible->100 >= 12/54
SAE R@100 / MAP@100 同时上升
already_good retained@100 >= 31/32
postings touched 增加 <= 5%
BM25+SAE 主指标持平或提升
```

### Fail

```text
compressible->100 <= 5/54
或 already_good retained@100 < 30/32
或 postings touched 增加 > 10%
或 BM25+SAE MRR/MAP 明显下降
```

---

## 12. 需要保留哪些 rerank 结果

保留作为 baseline：

```text
E2b:
  compressible->100 = 5/54
  noharm = 29/32

P4.2 safe:
  compressible->100 = 5/54
  noharm = 32/32
  R@100 = 0.216834

P4c-S2:
  heldout selected@8 = 3/54
```

Stage-D 必须超过 P4.2 safe，否则说明 shared fine-tune 没有带来实际压缩收益。

---
