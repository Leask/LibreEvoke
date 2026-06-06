你的新诊断已经把下一步方向改清楚了：**当前不是 low-capacity adapter 小修小补的问题，而是 exact shared-atom retrieval 在这些 hard rows 上把 query 推向 hard negatives，而 positive docs 的 doc atoms 多数离 query top-k 很远。**

所以要改进，优先级应从：

```text
bias/temp -> LoRA-r16
```

改成：

```text
full-index oracle
-> discriminative target atoms
-> negative suppression
-> query-conditioned adapter
-> 如果 oracle 也不行，再改 doc SAE 或 atom relation graph
```

---

## 1. 对当前诊断的主读法

几个数字非常关键：

```text
top16 target atom 平均 rank ≈ 3109
positive doc 平均缺失 active atoms = 85.25 / 96
hard negative shared atoms = 21.0
positive shared atoms = 10.75
hard negative raw shared contribution ≈ positive 的 2 倍
```

这说明：当前 hard rows 中，query 已有 top-96 atoms 更像是在服务 hard negatives，而不是 positives。此时单纯扩大 query_k 的结果会是你看到的情况：

```text
overlap 变大
但 false positives 也变多
MRR / hit 不升反降
```

这和前面大消融的主线判断一致：`b2-recall100` 更像 dense、SAE deep coverage 更强，但 full-corpus BM25+SAE 主指标不如 `b2-recall020`；reconstruction 也能改善 dense-like / deep coverage 指标，但会伤 fused ranking 和 fanout。

所以现在不能把目标设成：

```text
让 query overlap 更多 positive doc atoms
```

而应改成：

```text
让 query 激活更少但更判别的 positive-serving atoms，
同时压低 hard-negative-serving atoms。
```

也就是说，**overlap 数量不是目标，positive-minus-negative shared contribution margin 才是目标。**

---

## 2. candidate-surface oracle 不够，需要 full frozen doc index oracle

你现在的 oracle 是 candidate-surface 版本，150/150 hit@1。这个结果只能说明：

```text
在候选集合内，如果直接给 positive doc atoms，positive 能赢。
```

但它不能说明：

```text
在全量 frozen doc index 里，这些 atoms 是否仍然能把 positive doc 排前。
```

因为全量 index 里可能有大量文档共享这些 atoms，尤其是高 DF atoms。当前系统固定使用 `n_features=16384`、`query/doc active_k=96`、`max_df_ratio=0.12`，真正检索时只有 top-96 active atoms 进入倒排 postings。 所以必须做 full-index oracle。

建议做 4 个 oracle，而不是一个。

### Oracle A：positive-doc self atom oracle

```text
query_atoms = positive_doc top96 atoms
query_weights = positive_doc atom weights
run full frozen doc index
```

记录：

```text
oracle_sae_rank
oracle_hit@20 / @100 / @1000
postings touched
hard negative ranks
```

解释：

```text
如果 Oracle A full-index 也 hit 不到：
  doc atoms 本身不够判别，query adapter 修不了。

如果 Oracle A 能 hit：
  doc side 至少可用，问题主要是 query 无法激活这些 atoms。
```

---

### Oracle B：IDF / negative-aware positive atom oracle

不要直接用 positive doc 的 top96 atoms。构造：

```text
atom_score[a] =
  pos_weight[a]
  * atom_idf[a]
  / (epsilon + hard_neg_weight[a])
```

然后取 top16 / top32 / top64 作为 oracle query atoms。

这个 oracle 更接近真实训练目标：不是“复刻 positive doc atoms”，而是“选出能区分 positive 和 hard negatives 的 atoms”。

如果 Oracle A 能 hit，但 Oracle B 更好，说明目标 atom 选择必须 DF-aware / negative-aware。

---

### Oracle C：budget-preserving forced replacement

保留当前 query top96 的大部分 atoms，只替换掉最弱的若干个：

```text
query_top96
- bottom_m current atoms
+ top_m discriminative positive atoms

m ∈ {4, 8, 16, 32}
```

这个 oracle 直接回答：

```text
如果 adapter 只改少量 query atoms，是否足以改善 rank？
```

这比 `bias += 50` 更有诊断价值。`bias += 50` 是全局暴力推 atom；budget-preserving replacement 更接近实际 query adapter 能做到的行为。

---

### Oracle D：negative suppression oracle

只做删除，不加 positive atoms：

```text
query_top96
- top_m hard-negative-only shared atoms
```

看 positive rank 是否改善。

如果 D 有效，说明当前主要问题不是 missing positive atoms，而是 hard negatives 共享 atoms 太强。那下一步应该优先做 negative suppression，而不是 positive atom forcing。

---

## 3. 重新定义 target atoms：不能直接用 positive doc top atoms

你现在的 `top16 target atom 平均 rank ≈ 3109` 说明原 target 太远。直接把这些 atoms 当作训练目标，会产生非常大的 threshold gap，bias/temp 基本推不动，LoRA 也容易过拟合。

应该把 target atoms 分成三类。

### A. bridge atoms：第一优先级

```text
positive doc 中存在
current query logit rank <= 512 或 <= 1024
hard negatives 中不强
DF 不高
```

这些是最适合 query adapter 学的 atoms。

打分：

```text
bridge_score[a] =
  pos_weight[a]
  * atom_idf[a]
  * query_prior[a]
  / (epsilon + hard_neg_weight[a])
```

其中：

```text
query_prior[a] = exp(-rank_query_logit[a] / tau)
```

作用是避免一开始强推 rank 3000+ 的 atoms。

---

### B. far positive atoms：第二阶段再用

```text
positive doc 中强
但 current query rank > 1024 / 2048
```

这类 atoms 不能一开始就作为 hard target。先只在 soft loss 或 oracle 里观察。

等 bridge atoms 能动之后，再逐步打开：

```text
rank <= 1024
rank <= 2048
rank <= 4096
```

---

### C. negative-only shared atoms：必须显式压制

这类 atoms 是当前最危险的：

```text
query top96 中存在
hard negative docs 高频共享
positive docs 不共享或弱共享
raw contribution 高
```

对这些 atoms 应做 negative suppression。否则 query_k 或 positive atom target 都可能引入更多 false positives。

---

## 4. loss 要从“positive overlap”改成“margin + threshold”

现在的 loss 应该同时做三件事：

```text
1. 把少量 bridge positive atoms 推过 top96 门槛；
2. 把 hard-negative-only atoms 推出 top96；
3. 让 positive shared contribution > hard negative shared contribution。
```

### 4.1 positive threshold loss

对 pre-topk query logits：

```text
l = query_logits
t96 = kth_largest(l, 96)
```

对 bridge positive atoms：

```text
L_pos_threshold =
  mean_{a in bridge_pos_atoms} relu(t96 + margin_pos - l[a])
```

注意：这里只对 bridge atoms 做，不对所有 positive doc atoms 做。

---

### 4.2 negative threshold loss

对 hard-negative-only atoms：

```text
L_neg_threshold =
  mean_{b in neg_only_atoms} relu(l[b] - t96 + margin_neg)
```

这一步比单纯扩 query_k 更重要。你的 query_k sweep 已经说明：多加 atoms 会同时引入 false positives。

---

### 4.3 contribution margin loss

直接优化当前失败模式：

```text
score_pos_atoms = shared_contribution(query, positive_doc)
score_neg_atoms = shared_contribution(query, hard_negative_doc)

L_contrib_margin =
  relu(margin + score_neg_atoms - score_pos_atoms)
```

并且建议分解成：

```text
score_pos_on_bridge_atoms
score_neg_on_neg_only_atoms
```

目标不是让所有 positive atoms overlap，而是让最终贡献关系变成：

```text
positive contribution > hard negative contribution
```

你现在是 hard negative raw shared contribution 约为 positive 的 2 倍；这个指标必须作为主训练监控项。

---

### 4.4 sampled atom CE

构造一个小 atom pool：

```text
candidate_atoms =
  query_top512
  ∪ bridge_pos_atoms
  ∪ far_pos_atoms_top32
  ∪ neg_only_atoms
```

在这个 pool 上做 CE / KL：

```text
target distribution ∝ bridge_score
```

不要对 16384 全空间做 BCE。全空间负例太多，会把模型推向“压低所有 atom”或“只学全局 bias”。

---

## 5. bucket sampler 要按“可修性”分桶

150 条 p1_gap hard eval 很可能混了不同类型。现在应该把训练 rows 分成这些 bucket。

### Bucket 1：near-threshold fixable

条件：

```text
full-index Oracle C 有提升
bridge positive atoms rank <= 512 / 1024
hard-negative contribution 不超过 positive 太多
```

采样比例：

```text
30% ~ 40%
```

这类最适合低容量 adapter。

---

### Bucket 2：negative-dominated but fixable

条件：

```text
hard negative shared contribution >> positive
Oracle D 删除 neg atoms 有效
```

采样比例：

```text
20% ~ 30%
```

这类主要训练 negative suppression。

---

### Bucket 3：far-positive but oracle-fixable

条件：

```text
Oracle A/B full-index hit
但 positive atoms rank 很远，比如 > 2048
```

采样比例：

```text
10% ~ 20%
```

这类需要 query-conditioned adapter，bias/temp 大概率不够。

---

### Bucket 4：infeasible

条件：

```text
full-index Oracle A/B 都 hit 不到
```

处理：

```text
query adapter 训练中排除或极低权重
```

这些 rows 需要 doc SAE、atom relation graph、或重新挖 negatives，不适合继续让 query adapter 硬学。

---

### Bucket 5：replay / easy rows

必须保留：

```text
15% ~ 25%
```

否则 adapter 容易只针对 hard rows 扩大或扭曲 query atoms。前面的消融已经说明，单纯更像 dense、更多 coverage、更强 reconstruction 都可能伤 full-corpus fused ranking；`b2-recall020` 的优势恰恰是在低 recall 权重下平衡覆盖、排序和 fanout。

---

## 6. adapter 结构：现在可以升容量，但不要直接盲上 r16

前一轮我建议不要直接升 LoRA-r16，因为还没证明问题是容量。现在新证据说明：

```text
bias/temp 能生效，但只能让少量 rows 穿过门槛；
target atoms 平均 rank 很远；
不同 query 需要不同 atoms；
hard negatives 与 positives 的 shared atoms 冲突严重。
```

这说明全局 bias 确实不够。下一步可以上 query-conditioned adapter，但应该按顺序来。

### 6.1 先试 r4 / r8，不直接 r16

```text
query_logits = base_logits + U_r V_r q
r ∈ {4, 8}
```

原因：

```text
r4/r8 已经能提供 query-specific movement；
r16 更容易在 150 条 hard rows 上记忆化；
当前更需要验证方向，而不是堆容量。
```

---

### 6.2 加 gated residual，避免全空间乱动

更稳的形式：

```text
residual = adapter(q)
gate = sigmoid(g(q))

query_logits =
  base_logits + gate * residual
```

并加约束：

```text
||residual|| small
KL(base_top_distribution, adapted_distribution) on replay rows
```

---

### 6.3 target-pool residual head

更推荐的第一版不是让 adapter 对 16384 atoms 全量自由输出，而是训练时只让它在 candidate atom pool 上产生有效 residual：

```text
candidate_atoms =
  query_top512
  ∪ bridge_pos_atoms
  ∪ neg_only_atoms
```

这样能减少过拟合和高 DF atom 扩散。

---

## 7. 训练 schedule 应改成三阶段

### Stage Q0：只让 atoms 动起来

先不追最终 MRR。

```text
trainable:
  query adapter only

loss:
  L_pos_threshold
  + L_neg_threshold
  + L_atom_ce
  + small base distill on replay rows
```

通过条件：

```text
target atom rank mean: 3109 -> 明显下降
bridge atom rank 明显下降
positive overlap increased rows > 20%~30%
negative-only overlap decreased rows > 20%
hard negative / positive contribution ratio 明显下降
```

如果 Q0 后这些不动，继续跑 fused CE 没意义。

---

### Stage Q1：soft retrieval loss

用 soft atom pool，而不是直接 hard top96：

```text
candidate_atoms =
  query_top512
  ∪ bridge_pos_atoms
  ∪ neg_only_atoms
  ∪ hard_neg_doc_atoms
```

计算 soft sparse score：

```text
score_soft(q, d) =
  dot(softmax(query_logits[candidate_atoms] / T), doc_atom_weights[candidate_atoms])
```

loss：

```text
L =
  L_soft_rank_ce
  + L_contrib_margin
  + L_pos_threshold
  + L_neg_threshold
```

这样 rank loss 的梯度能直接作用到尚未进入 top96 的 atoms。

---

### Stage Q2：回到真实 serving path

最后才用真实 hard top96：

```text
L =
  L_fused_qrel_ce
  + 0.16~0.24 * L_recall
  + small L_contrib_margin
  + small L_neg_threshold
```

这里保留 low recall 是合理的。消融里 `b2-recall020` 是目前 clean 主线中最强的低权重 recall 方向；true broad-init step12000 又进一步把 BM25+SAE MRR/MAP/NDCG 拉高，同时降低 postings。

---

## 8. query_k 的结论：不要扩固定 k，但可以做受控替换

你的 query_k sweep 很有价值：

```text
overlap mean: 10.75@96 -> 16.92@256
MRR@20: 0.01726 -> 0.01505
hit@20 无稳定提升
```

这说明：

```text
query_k 扩大确实找到了更多 positive atoms，
但引入的 negative atoms 更有害。
```

所以不要改成：

```text
query_k = 256
```

而应做：

```text
budget-preserving replacement
```

例如：

```text
仍然 query_k = 96

replace bottom 8 / 16 query atoms with:
  top bridge positive atoms
  minus high-DF atoms
  minus hard-negative-heavy atoms
```

这可以作为训练目标和 serving 策略的中间版本：

```text
query_k 不变
postings 成本基本不变
但 active atoms 更判别
```

如果 replacement oracle 有效，再训练 adapter 去学这个 replacement。

---

## 9. 如果 full-index oracle 不理想，说明要转向结构改造

如果 full-index Oracle A/B 结果显示：

```text
positive doc atoms 自己也不能在全量 index 里把 positive 排前
```

那 query adapter 不是主瓶颈。问题在：

```text
doc atom geometry 不够判别
exact shared-atom scoring 太窄
positive docs 和 query 的语义关系不是 same-atom overlap
```

这时下一步应转向两个方向。

---

### 9.1 atom relation graph / query-time atom expansion

现在 exact score 是：

```text
score(q, d) = Σ_i q_i d_i
```

如果 query atoms 和 positive doc atoms 大量不重合，而 hard negatives 反而更重合，说明 exact same-atom matching 对这批 rows 不适合。

改成：

```text
score(q, d) = Σ_a Σ_b q_a C_ab d_b
```

但不用增加 atom vocabulary，也不用重建 doc index。只在 query-time 做 expansion：

```text
query atom a
  -> top-M related doc atoms b
  -> 查 doc atom b 的 postings
  -> 累加 q_a * C_ab * d_b
```

第一版只测：

```text
M = 2 或 4
freeze SAE
train C only
```

这个结构专门解决：

```text
query 的正确语义 atom 与 positive doc 的表达 atom 不完全相同
```

也就是你现在看到的 positive atoms 平均 rank 3109、exact overlap 很低的问题。

---

### 9.2 doc-side refresh / doc SAE hard-negative training

如果 oracle 显示 positive doc atoms 本身不判别，说明 doc SAE 需要改。

训练目标应是：

```text
positive doc atoms 与 hard negative doc atoms 分离
降低高 DF atom 依赖
提高 positive-doc discriminative atoms
```

不要用 reconstruction 主导。消融里 `b2-recon001` 已经显示，reconstruction 能改善 dense-like 表面和 SAE deep recall，但会显著增加 postings、DF 集中度，并损害 full-corpus fused ranking。

doc-side 更适合用：

```text
doc atom contrastive loss
hard negative doc atom suppression
DF-aware regularization
positive cluster atom consistency
```

---

## 10. 具体下一轮实验矩阵

我建议按这个顺序做。

### E0：full-index oracle matrix

对 150 条 p1_gap eval 跑：

```text
O0 current query top96
O1 positive-doc atom oracle
O2 IDF/negative-aware positive atom oracle
O3 budget-preserving replacement m=4/8/16/32
O4 negative suppression only m=4/8/16/32
O5 replacement + negative suppression
```

输出：

```text
hit@20
MRR@20
positive rank
positive shared contribution
hard negative shared contribution
postings touched
```

这个实验决定后面走 query adapter 还是结构改造。

---

### E1：target construction ablation

比较三种 target atoms：

```text
T0 raw positive doc top16
T1 IDF-weighted positive atoms
T2 IDF + hard-negative-suppressed bridge atoms
T3 query-prior-gated bridge atoms
```

预期：

```text
T0 会很难动；
T2/T3 更可能让 overlap 和 margin 先变化。
```

---

### E2：low-capacity adapter + atom movement loss

```text
adapter:
  bias_atom + tau_atom

loss:
  0.05 L_pos_threshold
  0.05 L_neg_threshold
  0.10 L_contrib_margin
  0.05 L_atom_ce
  0.01 base_distill
```

先只跑 Q0，看：

```text
target atom rank movement
positive-minus-negative contribution margin
active atom changed rows
```

不要先看 full MRR。

---

### E3：query-conditioned adapter r4/r8

```text
adapter:
  LoRA r4
  LoRA r8

same data:
  oracle-fixable rows
  bridge target atoms
  false-positive rows
  replay rows

same loss:
  threshold + neg suppression + contribution margin
```

如果 r4/r8 明显让 target rank 和 contribution margin 动起来，再进入 Q1/Q2。

---

### E4：hard top96 final training

```text
loss:
  simple_fused_qrel_ce
  + 0.20 recall
  + 0.02 contribution_margin
  + 0.01 neg_threshold
```

评估：

```text
150 hard eval
held-out train-hard
normal train-heldout
full-corpus fixed-profile
postings touched
query_live_atoms
dead_query_atom_ratio
```

---

### E5：如果 E0 oracle 不支持 query-side，转 atom graph

```text
freeze SAE
train atom relation graph C
M = 2 / 4
use same hard rows + false positives
DF-aware edge pruning
```

---

## 11. 新的成功标准

不要再只看 positive overlap mean。query_k 已经证明 overlap 可以上升但 MRR 下降。

下一轮主指标应改成：

```text
hard negative / positive shared contribution ratio
positive-minus-negative contribution margin
target bridge atom rank
negative-only atom rank
budget-preserving replacement oracle gap
hard eval MRR@20 / hit@20
full-corpus BM25+SAE MRR/MAP/NDCG/R@100
postings touched
```

对 150 条 hard eval，短期合格标准可以是：

```text
final score change > 1e-4: 从 3/150 提到 30+/150
rank changed: 从 1/150 提到 20+/150
positive contribution increased: 30+/150
negative contribution decreased: 30+/150
hard negative / positive contribution ratio 明显下降
hit@20 gained > 0
```

如果只看到：

```text
positive overlap 增加
但 negative contribution 也增加
MRR 不升
```

那就是 query_k sweep 的同类失败。

---

## 最终建议

当前最应该改的是三件事：

```text
1. 先补 full frozen doc index oracle，判断 hard rows 是否 query-side 可修。
2. target atom 从 raw positive doc atoms 改成 IDF/negative-aware bridge atoms。
3. loss 从 positive overlap 改成 threshold + negative suppression + contribution margin。
```

然后再上 adapter 容量：

```text
bias/tempatom -> LoRA-r4/r8 -> LoRA-r16
```

而不是直接 r16。

如果 full-index oracle 证明 positive doc atoms 本身在全语料里也不判别，那么 query SAE 方向应降优先级，转向：

```text
atom relation graph
doc-side hard-negative geometry training
doc atom discriminative refresh
```

你现在的结果最重要的信号是：**hard negatives 已经比 positives 更会利用当前 query atoms。**
所以后面的训练目标必须先压掉 hard-negative-serving atoms，再谈把 query 推向 positive doc atoms。

