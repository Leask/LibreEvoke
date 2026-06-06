## 结论

这次 E0 结果非常明确：**query-side 是可修的，而且不需要现在转 doc SAE 或 atom graph。**

真正的问题不是 doc atoms 不可用，也不是 exact shared-atom scoring 完全失效，而是当前 query encoder 没有学会把 query 的 top-96 budget 分配给正确的、判别性的 doc atoms。O1/O2/O3 都已经证明：只要把少量正确 atoms 替换进 query top-96，full-index hit@20 可以从 `0.0067` 接近或达到 `1.0`。

所以下一步应该进入 Q0，但 Q0 不能只是“加一个 positive-doc-atom loss”。更准确地说，下一步应该做：

```text
O2/O3 oracle action distillation
= 学习“应该加入哪些 atoms、移除哪些 atoms”
而不是学习“多 overlap positive doc atoms”
```

---

## 1. E0 证明了什么

### 1.1 query-side 完全可修

核心证据：

```text
O0 current hit@20 = 0.0067
O1 positive-doc self hit@20 = 1.0
O2 IDF + hard-neg-aware top16 hit@20 = 1.0
O3 replacement m16 hit@20 = 0.96
O3 replacement m32 hit@20 = 1.0
Oracle A infeasible rows = 0
```

这说明 positive docs 在 frozen doc index 里有足够好的 atoms。问题不在 doc 端，也不在 full corpus 中这些 atoms 被海量高 DF 文档淹没。O2 的 mean postings 只有约 `58,546`，在 584,164 docs 里约 10% 左右，说明 O2 选出的 atoms 是相对可服务的 discriminative atoms，而不是靠超高 DF atom 硬扫。

因此下一步不应优先做：

```text
doc SAE refresh
atom relation graph
query_k 扩大
raw positive top96 target
```

应优先做 query-side 学习。

---

### 1.2 不是“扩大 query_k”问题

你已经测到：

```text
overlap mean: 10.75@k96 -> 16.92@k256
mrr@20: 0.01726 -> 0.01505
hit@20 无稳定提升
```

这说明多加入 atoms 当然会增加 positive overlap，但也会引入更多 false positives。这个现象和之前大消融一致：高 recall / 更 dense-like / 更深覆盖不必然提升 full-corpus fused ranking；例如 `b2-recall100` 的 dense preservation 和 deep SAE coverage 更强，但 BM25+SAE 主指标低于 `b2-recall020`。

所以 serving 方向应该保持：

```text
query_active_k = 96
doc_active_k = 96
max_df_ratio = 0.12
```

即保持当前倒排索引 profile，不通过 query_k 扩大换 recall。当前架构本来就是 top-96 active atoms 进入稀疏倒排检索，而不是 16384 维全量参与 postings。

---

### 1.3 replacement 是主机制，suppression 是辅助机制

最有价值的数字是这个：

```text
replacement 最小 m 命中 hit@20:
m4  = 38 rows
m8  = 64 rows
m16 = 42 rows
m32 = 6 rows
```

也就是说：

```text
m <= 8  可修: 102/150 = 68.0%
m <= 16 可修: 144/150 = 96.0%
m <= 32 可修: 150/150 = 100%
```

这非常强。它说明大部分 row 不需要重写整个 query sparse representation，只需要在 top-96 里替换 `4~16` 个 atoms。

而 suppression-only：

```text
O4 suppression-only m16 hit@20 = 0.0667
只新增 9 行 hit@20
```

这说明单独删除 hard-negative atoms 不够，但它仍然有价值：它可以防止 positive atom target 带来更多 false positives。

因此 Q0 的目标不是：

```text
让 query overlap positive doc top96
```

而是：

```text
在 query top96 budget 不变的前提下，
把少量 hard-negative-serving / low-utility atoms
替换成 O2 风格的 discriminative positive atoms。
```

---

## 2. 下一步不要做什么

先明确排除项。

### 不要直接上 LoRA-r16

现在已经证明 bias/temp 不够，但还没有证明需要 r16。E0 显示大多数 rows 只需要 `m<=16` replacement；这更像 query-conditioned 小 residual 就能做的事。直接 r16 会增加过拟合风险，尤其 150 条 p1_gap hard rows 太小。

下一步应该是：

```text
LoRA-r4
LoRA-r8
gated residual
```

而不是直接 r16。

---

### 不要使用 raw positive top96 作为 target

raw positive top96 太宽，也不区分 high-DF atoms、hard-negative-shared atoms、真正判别 atoms。你已经看到：

```text
positive doc 平均缺失 active atoms = 85.25/96
top16 target atom 平均 rank ≈ 3109
```

如果直接推 raw positive atoms，会把训练变成“强行让 query 变成 positive doc”，很可能复现 query_k 扩大失败：overlap 增加，false positives 同时增加，MRR 不升。

target 必须用 O2 风格：

```text
IDF-aware
hard-negative-aware
positive-serving
low / acceptable postings
```

---

### 不要把 Q0 直接和 fused CE 混在一起

当前阶段的目标是先让 atoms 动起来。之前 bias/temp 的问题就是参数动了，但 active atoms 不动。Q0 如果一开始就混入 fused CE、recall loss、ranking CE，很可能又回到“loss 有梯度但 top-k behavior 不变”。

Q0 的第一阶段应该只看：

```text
target atom rank 是否下降
replacement atoms 是否进入 top96
drop atoms 是否离开 top96
hard-neg / positive contribution ratio 是否下降
```

先不要用 full MRR 判断训练是否有效。

---

## 3. Q0 的正确形式：oracle action distillation

Q0 应该从 E0 直接派生训练标签。

对每条 train hard row，生成一个 target record：

```json
{
  "qid": "...",
  "positive_doc_ids": [...],
  "hard_negative_doc_ids": [...],
  "current_query_atoms": [...],
  "o2_target_atoms": [...],
  "min_replacement_m": 4,
  "add_atoms": [...],
  "drop_atoms": [...],
  "neg_only_atoms": [...],
  "oracle_hit20": true,
  "oracle_postings": 58546
}
```

注意：这一步应该只从训练 split 挖 target。当前 150 条 p1_gap hard rows 更适合作为 hard-dev，不要把它们直接喂回训练，除非它们本来就是 train rows。

---

## 4. Target atom 构造

### 4.1 positive target atoms：用 O2 公式，不用 raw positive atoms

建议 target score：

```text
pos_mass[a] = aggregate positive docs' atom weight on atom a
neg_mass[a] = aggregate hard negatives' atom weight on atom a
idf[a]      = log((N_docs + 1) / (df[a] + 1))

target_score[a] =
  pos_mass[a]
  * idf[a]^α
  / (ε + neg_mass[a])^β
```

初始：

```text
α = 1.0
β = 0.7 或 1.0
ε = 1e-4
```

过滤：

```text
df[a] > max_df_ratio * N_docs 直接过滤
或 target_score 大幅惩罚
```

然后取：

```text
o2_target_atoms = top16 或 top32 by target_score
```

你的 O2 已经证明 top16 足够达到 full-index hit@20=1.0，因此第一版就用 top16，不需要扩大到 top96。

---

### 4.2 add atoms：按 minimal replacement m 取

对每条 row：

```text
m* = smallest m where O3 replacement hit@20
```

然后：

```text
add_atoms = first m* atoms from o2_target_atoms that are not already in query top96
```

如果 `m*=32`，第一阶段可以先 cap：

```text
m_train = min(m*, 16)
```

因为只有 6/150 rows 需要 m32，不应让这 6 条主导 Q0。第二轮再打开 m32。

---

### 4.3 drop atoms：不是简单 drop bottom logits

drop atoms 应该优先来自 hard-negative-serving atoms，而不是 query top96 里 logit 最低的 atoms。

建议 drop score：

```text
drop_score[a] =
  hard_neg_shared_contribution[a]
  - positive_shared_contribution[a]
  + low_idf_penalty[a]
```

候选范围：

```text
a ∈ current query top96
```

然后：

```text
drop_atoms = top m* by drop_score
```

如果某些 rows 的 O3 replacement 原先是“drop bottom m”，建议新增一个对照：

```text
O3a: drop bottom-m
O3b: drop high-neg-contribution-m
O3c: drop low-pos/high-neg utility-m
```

如果 O3b/O3c 不低于 O3a，就用 O3b/O3c 生成训练标签。因为这更符合 negative suppression 的实际目标。

---

### 4.4 neg_only_atoms：用于 suppression，但不作为主 target

定义：

```text
neg_only_atoms =
  query top96 中 hard negatives 贡献高、
  positives 贡献低、
  且非 O2 target 的 atoms
```

Q0 不应只靠它们训练，但要加一个小 suppression loss。你的 O4 已经说明 suppression-only 弱，但 query_k sweep 也说明没有 suppression 会引入 false positives。

---

## 5. Q0 loss 设计

### 5.1 直接学习 replacement ordering

最重要的是 pairwise replacement loss：

```text
L_replace =
  mean_{a in add_atoms, b in drop_atoms}
    softplus(margin - (logit[a] - logit[b]))
```

目标：

```text
add_atoms 的 logit 超过 drop_atoms
```

这比单纯 threshold loss 更贴合 O3 结果，因为 E0 证明的是“budget-preserving replacement”有效。

初始：

```text
margin = 0.2 或按 logit scale 设为 top96 gap 的 10%~20%
```

---

### 5.2 positive threshold loss

```text
t96 = kth_largest(query_logits, 96).detach()

L_pos_threshold =
  mean_{a in add_atoms}
    relu(t96 + margin_pos - logit[a])
```

用 `detach()` 很重要。这里目标是推高 add atoms，而不是让模型通过降低 threshold 作弊。

---

### 5.3 negative threshold loss

```text
L_neg_threshold =
  mean_{b in neg_only_atoms}
    relu(logit[b] - t96 + margin_neg)
```

这个 loss 小权重即可。它用于防止 query adapter 学成“只加不减”。

---

### 5.4 contribution margin loss

直接优化你当前失败模式：

```text
current ratio:
hard-neg / positive contribution mean = 3.80
```

loss：

```text
L_contrib =
  relu(
    margin_contrib
    + shared_contrib(query, hard_negative)
    - shared_contrib(query, positive)
  )
```

这里的 shared contribution 可以先在 candidate docs 上算，不必 full corpus。重点是把 ratio 从 `3.80` 打下来。

---

### 5.5 sampled atom CE

构造小 atom pool：

```text
atom_pool =
  query_top512
  ∪ o2_target_atoms
  ∪ neg_only_atoms
  ∪ hard_negative_doc_atoms_top
```

在这个 pool 上做：

```text
target_distribution ∝ target_score[o2_target_atoms]
L_atom_ce = CE(softmax(logits[atom_pool]), target_distribution)
```

不要对 16384 全空间做 BCE。全空间负例过多，容易学成“压低所有 atoms”或“全局 prior”。

---

### 5.6 Q0 初始总 loss

建议第一版：

```text
L_Q0 =
  1.00 * L_replace
  + 0.50 * L_pos_threshold
  + 0.25 * L_neg_threshold
  + 0.50 * L_contrib
  + 0.25 * L_atom_ce
  + 0.01 * L_base_distill_on_replay
```

这里的系数不是最终尺度，实际要按各 loss 的数值量级 normalize。但相对关系应保持：

```text
replacement / contribution 是主项
positive threshold 是辅助主项
negative threshold 是约束项
base distill 是保形项
```

---

## 6. Adapter 结构

### 6.1 第一组：LoRA-r4 / r8，不直接 r16

推荐结构：

```text
base_logits = frozen_query_sae_encoder(q)

delta_logits = U_r V_r q
gate = sigmoid(g(q))

query_logits = base_logits + gate * delta_logits + atom_bias
```

实验：

```text
Q0-bias-tempatom-targetloss     # 低容量 sanity baseline
Q0-lora-r4-targetloss
Q0-lora-r8-targetloss
```

其中：

```text
doc SAE frozen
doc index frozen
query active_k = 96
doc active_k = 96
max_df_ratio = 0.12
fusion scale frozen
```

不改变 serving profile。当前主线评估也一直使用 fixed profile；`b2-recall020-broad-step12000` 的 true broad-init 结果是在 `doc/query active k=96`、`max_df_ratio=0.12`、fusion scale `SAE=1.0, BM25=0.45` 下得到的。

---

### 6.2 为什么 r4/r8 足够先测

O3 显示：

```text
68% rows 只需替换 <=8 atoms
96% rows 只需替换 <=16 atoms
```

这不是“需要重写 query representation”的信号，而是“query-specific small residual”信号。r4/r8 足以验证 adapter 是否能学习这种 residual。如果 r8 都无法让 target atoms 进 top96，直接 r16 多半也只是更强过拟合。

---

## 7. Sampler 设计

按 minimal replacement m 分桶：

```text
B4:  m*=4   38 rows
B8:  m*=8   64 rows
B16: m*=16  42 rows
B32: m*=32   6 rows
```

训练采样不要完全按自然比例，因为 B16/B32 更难。建议：

```text
30% B4
35% B8
25% B16
5%  B32
5%  replay/easy rows
```

如果训练集规模足够，replay/easy rows 应提高到：

```text
15%~20%
```

更完整的 batch 组成：

```text
60% oracle-fixable hard miss rows
15% near-miss rows
10% false-positive rows
15% replay/easy rows
```

false-positive rows 很重要，因为当前 O0 的 hard-neg / positive contribution ratio 是 `3.80`，如果不训练 false positives，adapter 可能只学会加 O2 atoms，而没有学会压掉 hard-neg-serving atoms。

---

## 8. Q0 成功标准

Q0 第一阶段不要以 full MRR 为唯一标准。先看行为指标。

当前 baseline：

```text
hit@20 = 0.0067
hit@1000 = 0.32
hard-neg / positive contribution ratio = 3.80
manual bias += 50:
  target atom enters top-k = 29/150
  positive overlap increased = 26/150
  final rank improved = 19/150
```

Q0-r4/r8 的最低通过线：

```text
target atom enters top96       > 50/150
positive overlap increased     > 45/150
drop atoms removed from top96   > 40/150
final score change > 1e-4       > 50/150
final rank improved             > 30/150
hard-neg / positive ratio       3.80 -> < 2.50
```

更理想的通过线：

```text
target atom enters top96       > 75/150
positive overlap increased     > 70/150
final rank improved             > 50/150
hit@20                          > 0.10
hard-neg / positive ratio       < 2.00
```

注意，Q0 的第一目标是让 top-k 行为开始移动。只要这些行为指标显著超过 `bias += 50` 的手工 sanity baseline，就说明 adapter 学到了有效方向。

---

## 9. Q1 / Q2 何时进入

### Q1：soft rank

只有 Q0 通过后，才加 soft rank loss。

Q1 使用 atom pool：

```text
atom_pool =
  query_top512
  ∪ o2_target_atoms
  ∪ neg_only_atoms
  ∪ hard_negative_doc_atoms
```

计算 soft sparse score：

```text
soft_q = softmax(query_logits[atom_pool] / T)

score_soft(q, d) =
  dot(soft_q, doc_atom_weights_on_atom_pool)
```

loss：

```text
L_Q1 =
  L_soft_rank_ce
  + 0.5 * L_replace
  + 0.25 * L_neg_threshold
  + 0.5 * L_contrib
```

目标是让 ranking gradient 能作用到尚未进入 hard top96 的 atoms。

---

### Q2：hard top96 serving path

Q1 通过后，再回到真实检索路径：

```text
hard query top96
frozen doc top96
fixed BM25+SAE fusion
```

loss：

```text
L_Q2 =
  L_fused_qrel_ce
  + 0.20 * L_recall
  + 0.05 * L_replace
  + 0.05 * L_contrib
  + 0.02 * L_neg_threshold
```

这里的 `0.20 recall` 仍是当前最好主线的经验点。`b2-recall020` 在 BM25+SAE MRR@20、MAP@100、NDCG@10、R@100 上超过 simple C6，并且 postings touched 更低；true broad-init `b2-recall020-broad-step12000` 又进一步提升到 `MRR@20=0.342874`、`MAP@100=0.167841`、`NDCG@10=0.249029`，postings 降到 `1982764.9`。 

---

## 10. 推荐实验矩阵

### E1：target generation ablation

先不训练，直接比较 target 构造。

```text
T0 raw positive top16
T1 IDF positive top16
T2 IDF + hard-neg-aware top16     # 当前 O2
T3 IDF + hard-neg-aware + query-prior-gated
T4 T2 + high-neg-contribution drop
```

指标：

```text
full-index oracle hit@20
mean postings
hard-neg / positive contribution ratio after replacement
minimal m distribution
```

预期：T2/T4 应最好。T0 应淘汰。

---

### E2：Q0 movement only

```text
base checkpoint:
  bm25sae_stageb_step3000.pt  # 复现实验用
  之后再迁移到 b2-recall020-broad-step12000

models:
  bias_atom_temp_atom
  lora_r4_gated
  lora_r8_gated

loss:
  L_replace + L_pos_threshold + L_neg_threshold + L_contrib + L_atom_ce
```

只看 behavior，不先做 full-corpus 决策。

---

### E3：Q1 soft rank

只选 E2 中 behavior 最好的一个或两个：

```text
lora_r4_gated_best
lora_r8_gated_best
```

加入：

```text
L_soft_rank_ce
```

看 p1_gap hard-dev：

```text
hit@20
mrr@20
rank improved rows
hard-neg / positive contribution ratio
```

---

### E4：Q2 hard serving

只选 Q1 最好的一个：

```text
hard top96
fixed fusion
+ recall020
+ small replacement/contribution losses
```

做三层评估：

```text
1. p1_gap 150 hard-dev
2. normal held-out train rows
3. fixed-profile full-corpus eval
```

最终不能只看 p1_gap。必须检查：

```text
BM25+SAE MRR@20 / MAP@100 / NDCG@10 / R@100
SAE R@100
postings touched
top1% postings share
doc DF gini
query_live_atoms
dead_query_atom_ratio
```

当前 best broad run 的 follow-up 仍显示 `dead_query_atom_ratio=0.3676`、`query_live_atoms=10362`，远低于 doc live atoms `14898`，所以 query-side adapter 的目标应包括改善 query atom utilization，但不能以 fanout 或 false positives 为代价。

---

## 11. 如果 Q0 失败，怎么判断原因

### 情况 A：target atoms 进 top96，但 MRR 不升

说明 target atoms 本身虽然能 hit positive，但也引入了新的 false positives。

改法：

```text
提高 L_neg_threshold / L_contrib
改 drop_atoms 为 high-neg-contribution atoms
加强 false-positive bucket
降低 target_pos_k
```

---

### 情况 B：target atom rank 下降，但仍进不了 top96

说明方向对，但容量或训练强度不足。

改法：

```text
r4 -> r8
增加 Q0 warmup steps
提高 L_replace / L_pos_threshold
使用 query-prior-gated target
```

---

### 情况 C：target atom rank 完全不动

说明 loss 没有效作用到 pre-topk logits，或 adapter capacity/path 仍有问题。

检查：

```text
loss 是否读取 adapted pre-topk logits
top96 threshold 是否 detach
adapter 是否在 eval encode path 生效
add/drop atoms 是否正确对齐 atom id
target atoms 是否被 max_df_ratio 过滤
```

---

### 情况 D：Q0/Q1 在 p1_gap 强，但 full-corpus 掉

说明过拟合 hard rows 或破坏普通 query geometry。

改法：

```text
replay rows 提高到 25%~40%
base distill 提高
adapter gate 加 L1 / L2
target loss 只在 hard rows 开启
normal rows 只做 distill + fused CE
```

---

## 12. 当前决策表

| 问题                             | 决策                                           |
| ------------------------------ | -------------------------------------------- |
| 是否转 doc SAE？                   | 不转。O1/O2 full-index hit@20=1.0，doc atoms 可用。 |
| 是否转 atom graph？                | 暂不转。O3 budget replacement 已近乎解掉问题。           |
| 是否扩大 query_k？                  | 不扩大。k256 overlap 上升但 MRR 下降。                 |
| 是否用 raw positive top96 target？ | 不用。必须用 O2 风格 target。                         |
| 是否做 suppression-only？          | 不单独做。作为辅助 loss 保留。                           |
| 是否直接 LoRA-r16？                 | 不直接。先 r4/r8 gated residual。                  |
| 下一步核心                          | O2/O3 oracle action distillation。            |
| serving profile                | 保持 query/doc active_k=96，max_df_ratio=0.12。  |

---

## 最小下一步

最小可执行版本：

```text
1. 在 train hard rows 上生成 O2/O3 target jsonl。
2. target 用 IDF + hard-neg-aware top16。
3. 每行记录 minimal replacement m、add_atoms、drop_atoms、neg_only_atoms。
4. 训练 Q0-lora-r4-gated：
   doc SAE frozen
   query SAE frozen base + LoRA-r4 residual
   loss = replace + pos_threshold + neg_threshold + contrib + atom_ce
5. 在 150 p1_gap hard-dev 上只看 atom movement 和 contribution ratio。
6. 如果 Q0-r4 行为有效，再跑 Q0-r8。
7. 通过后再进 Q1 soft rank，最后 Q2 hard top96 + recall020。
```

这次 E0 的意义是把问题从“探索 query adapter 有没有价值”推进到了“监督 adapter 学 O2/O3 replacement policy”。下一轮的关键不是让模型更大，而是把训练目标从 ranking loss 改成可穿透 top-k 门槛的 **replacement distillation**。

