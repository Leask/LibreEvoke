这个诊断结论基本正确：**现在的问题不是参数没更新，而是更新没有穿过 top-k sparse retrieval 的离散门槛。**

更具体地说，`bias_temp_scalar` 的参数确实在变，但它没有改变：

```text
query top-96 active atom set
positive-doc atom overlap
hard rows 的 final sparse/fused score
positive doc 的 rank
```

所以它现在像是在 continuous logit space 里做了小幅移动，但没有进入实际倒排检索会看到的 sparse behavior。对 query SAE/adapter 来说，这比“loss 不下降”更有诊断价值。

---

## 1. 先不要直接升到 LoRA-r16，这个判断是对的

我同意你的结论：**下一步不应该直接升 LoRA-r16。**

原因不是 LoRA-r16 一定没用，而是现在还没证明问题来自“容量不够”。当前现象更像：

```text
rank loss / p1_gap loss 给了梯度
↓
bias / log_tau 被更新
↓
但 query top-k atoms 几乎不变
↓
倒排索引查到的 postings 也几乎不变
↓
final score / rank 不动
```

这说明主要瓶颈在：

```text
pre-topk logits -> hard top-k atom set -> postings retrieval
```

这一段的离散门槛，而不是 adapter 参数量本身。

如果直接上 LoRA-r16，有两种风险：

1. **如果样本本来 query-side 不可修，LoRA 会过拟合 hard rows。**
2. **如果 loss 没有直接推动 positive doc atoms 进 query top-k，LoRA 也可能只是在非关键方向上更新。**

你现在看到的 “query active atoms changed 3/150，positive overlap 增加 0/150” 已经说明，当前 loss 没有直接命中 active atom selection 这个关键层。

---

## 2. 现在最可能的机制问题

### 2.1 bias-only 只能学全局 atom prior，不能学 query-specific intent

如果 adapter 只是：

```text
query_logits = base_logits + atom_bias
query_logits = query_logits / tau
```

那么它只能全局提高或降低某些 atoms。可是 hard rows 需要的是：

```text
query A 应该激活 atoms {10, 91, 320}
query B 应该激活 atoms {77, 2048, 9001}
query C 应该压低 atom 10，但 query A 又需要 atom 10
```

全局 bias 很难同时满足这些互相冲突的 query-specific 需求。

所以 bias 有 norm diff，但 active atom set 不动，并不意外。它可能只是在调整全局 atom prior，而不是把每条 query 推向对应 positive doc atoms。

---

### 2.2 scalar temperature 在 normalized sparse score 下可能接近无效

当前系统的 fixed-profile eval 使用：

```text
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
score_fusion_sae_weight=1.0
score_fusion_bm25_weight=0.45
```

并且 SAE sparse score 是 normalized sparse dot 形式。项目文档里也说明，实际进入稀疏检索的是 top-96 active atoms，而不是 16384 维全量参与 postings。

如果 top-k atom set 不变，那么 scalar temperature 很可能只改变 selected atom 内部的相对权重；如果后面又做 normalization，很多 scale 改变会被抵消。

这解释了：

```text
log_tau diff = 0.0276
但 final score change > 1e-4 只有 3/150
```

也就是说，`log_tau` 可以继续训练，但它不是当前最关键的 knob。

---

### 2.3 rank loss 对“未进入 query top-k 的 positive atoms”梯度太间接

如果 positive doc 的关键 atoms 没有出现在 query top-96 里，那么当前 hard sparse score 基本不会给这些 atoms 直接贡献。

于是训练目标变成：

```text
希望 positive doc rank 上升
但 positive doc atoms 没有被 query 选中
所以 score 主要依赖已有 query atoms
梯度只能调已有 atoms 的权重 / 全局 bias
很难把新的 positive atoms 拉进 top-k
```

这就是你看到的：

```text
positive-doc query overlap 10.76 -> 10.76
增加行数 0/150
```

这不是优化失败，而是训练目标没有显式作用到 atom selection。

---

## 3. 先做一个 implementation sanity check

在改训练前，建议先做一个很小但关键的测试。

对某一条 hard row，找到 positive doc 的一个 active atom `a_pos`，然后手动把 query adapter 对这个 atom 的 bias 加一个极大值：

```text
bias[a_pos] += 20 或 50
```

然后重新跑这条 query 的 encode + retrieval，看：

```text
1. a_pos 是否进入 query active atoms
2. positive-doc overlap 是否增加
3. positive doc sparse score 是否增加
4. final rank 是否变化
```

预期：

```text
如果手动大 bias 也不改变 active atoms / score：
  eval path 可能没加载 adapter，或 adapter 没作用在 top-k 前，或 score path 用错 query encoder。

如果手动大 bias 能改变 active atoms / score：
  实现路径没问题，当前就是优化目标/样本/门槛问题。
```

这个测试很重要。虽然你的诊断已经排除了“完全没梯度”，但还没有完全排除：

```text
adapter 更新了，但 eval/retrieval path 没真正使用 adapter
adapter 作用在 top-k 之后
checkpoint load 漏掉 adapter 参数
score path 使用 base SAE 而不是 query SAE
```

如果这个 sanity check 通过，再进入下面的训练修改。

---

## 4. 第一优先级：oracle feasibility

你现在的 hard rows 是“当前 SAE 无法命中”的 rows，但它们不一定都能靠 query adapter 修复。

因为如果 doc SAE frozen，query adapter 只能改变：

```text
query 激活哪些 atoms
query atom 权重
query-side sparse score
```

它不能改变：

```text
positive doc 的 active atoms
positive doc atoms 是否高 DF 被过滤
positive doc 是否本身缺少可区分 atoms
doc 端与 hard negatives 的 atom overlap
```

所以必须先把 hard rows 分桶。

### 4.1 row-level oracle

对每条 hard row，构造一个 oracle query atoms：

```text
oracle_query_atoms = positive doc top atoms
```

如果有多个 positive docs，用：

```text
logsumexp / max 聚合 positive doc atoms
```

然后用 frozen doc index 跑一次 oracle sparse retrieval：

```text
score_oracle(q, d) = sparse_dot(oracle_query_atoms, frozen_doc_atoms)
```

记录：

```text
oracle_hit@20
oracle_hit@100
oracle_mrr@20
oracle_positive_rank
```

分三类：

```text
A. oracle 能 hit@20 / hit@100：
   query-side 可修，适合 query adapter 训练。

B. oracle 只能 hit@1000 或 rank 仍很低：
   部分可修，需要 atom target + recall / query_k 扩展。

C. oracle 也 hit 不到：
   query-side 基本不可修，应该降权或排除。
```

如果 150 条 hard eval 里，大部分属于 C，那么 query adapter 不动是正常的；问题在 doc SAE / atom geometry / atom relation graph，而不是 query 侧。

---

## 5. 第二优先级：positive-doc-atom target loss

现在必须加入一个直接作用在 **pre-topk query logits** 上的 loss。否则 rank loss 很难把未选中的 positive atoms 拉进 top-k。

### 5.1 构造 target atoms

对每个 query：

```text
P = qrel positive docs
N = current SAE / fusion / BM25 / dense hard negatives
```

从 frozen doc atoms 构造：

```text
pos_atoms = aggregate(doc_atoms of P)
neg_atoms = aggregate(doc_atoms of N)
```

但不要把 positive doc 的全部 96 个 atoms 都当 target。query 只有 96 个 slots，而且多 positive query 可能有多个子意图。

建议选：

```text
target_pos_atoms:
  positive docs 中高权重 atoms
  且 doc DF 不太高
  且 hard negatives 中不高频
  且当前 query logit rank 不太远
```

一个实用打分：

```text
atom_target_score[a] =
  pos_weight[a]
  * idf_atom[a]
  * log(1 + pos_doc_count[a])
  / (1 + neg_weight[a])
```

每条 query 只取：

```text
target_pos_atoms top 8~32
target_neg_atoms top 8~32
```

---

### 5.2 threshold-crossing loss

这是最直接修你当前问题的 loss。

对 query pre-topk logits：

```text
l = query_logits
t96 = kth_largest(l, k=96)
```

对 positive target atoms：

```text
L_pos_threshold =
  mean_{a in target_pos_atoms} relu(t96 + margin - l[a])
```

意思是：

```text
把 positive doc atoms 推过 query top-96 门槛。
```

对 negative-only atoms：

```text
L_neg_threshold =
  mean_{b in target_neg_atoms} relu(l[b] - t96 + margin)
```

意思是：

```text
把只服务 hard negatives 的 atoms 推出 top-96。
```

总的 atom loss：

```text
L_atom =
  λ_pos * L_pos_threshold
  + λ_neg * L_neg_threshold
```

初始权重可以很小：

```text
λ_pos = 0.02 / 0.05 / 0.10
λ_neg = 0.01 / 0.02 / 0.05
margin = 0.05 或 0.10 logit units，按实际 logit scale 调
```

这个 loss 的好处是：它直接优化你诊断里的关键指标：

```text
query active atoms changed
positive-doc query overlap
positive target atom rank
```

而不是只希望 final rank loss 间接推动它们。

---

### 5.3 sampled atom softmax loss

threshold loss 之外，可以加一个 sampled CE：

```text
candidate_atoms =
  query_top512_atoms
  ∪ pos_doc_atoms
  ∪ hard_neg_doc_atoms
```

在这个小 atom pool 上做：

```text
L_atom_ce =
  CE(softmax(query_logits[candidate_atoms]), target_pos_atom_distribution)
```

target distribution 来自 positive docs：

```text
target_pos_atom_distribution =
  normalize(atom_target_score)
```

这个比全 16384 atom BCE 更稳，因为全空间负例太多，容易把 loss 变成“压低所有 atoms”。

---

## 6. 第三优先级：bucket sampler

你的 hard rows 不能 uniform 采样。现在需要按“query adapter 是否能修”来采样。

建议给每条 row 计算这些诊断字段：

```text
oracle_rank
oracle_hit@20 / @100
current_positive_rank
positive_atom_overlap@96
positive_atom_overlap@128
positive_atom_overlap@256
positive_atom_overlap@512
target_atom_min_gap_to_top96
target_atom_mean_gap_to_top96
current_false_positive_shared_atoms
```

然后分桶。

### Bucket A：near-threshold fixable rows

条件：

```text
oracle_hit@20 或 oracle_hit@100 = true
positive target atoms 在 query top128 / top256 内
但不在 top96
```

这类最适合 bias/temp 或低容量 adapter。

采样比例：

```text
35%~45%
```

### Bucket B：query-missing but oracle-fixable rows

条件：

```text
oracle_hit@100 = true
但 positive atoms 不在 query top256 内
```

这类需要 query-conditioned adapter，bias-only 可能不够。

采样比例：

```text
20%~30%
```

### Bucket C：false-positive rows

条件：

```text
SAE/fusion top20 有 hard negative
hard negative 与 query shared atoms 高
positive doc overlap 低
```

这类用于训练 negative atom suppression。

采样比例：

```text
15%~20%
```

### Bucket D：replay rows

当前模型已经做对的普通 rows。

采样比例：

```text
15%~25%
```

不要省略 replay。当前 ablation 已经说明，简单扩大 coverage 或拉回 dense-like geometry 很容易伤 full-corpus fused ranking；`b2-recall100`、`b2-recon001`、`b2-unfreeze-scale` 都显示“更像 dense / 更深覆盖 / 更平滑”不能稳定转化为主指标收益。

---

## 7. 训练 schedule 要从“先动 atoms”开始

现在不应该继续只看 final p1_gap。应该先让 atom overlap 动起来。

建议三阶段：

### Stage Q0：atom movement warmup

```text
steps = 300~1000
trainable = query adapter only
doc SAE = frozen
loss =
  L_atom_threshold
  + L_atom_ce
  + small L_base_distill
```

目标不是 MRR 立刻涨，而是让这些诊断先动：

```text
query active atoms changed rows > 30% hard eval
positive-doc overlap mean 明显上升
positive overlap increased rows > 20%
target positive atom rank 下降
```

如果 Q0 后这些仍不动，说明：

```text
bias/temp capacity 不够
或 atom targets 离 query logits 太远
或实现路径有问题
```

这时再考虑 query-conditioned adapter。

---

### Stage Q1：soft retrieval rank loss

加入 soft query score，不经过 hard top96，或者使用 enlarged atom pool：

```text
candidate_atoms =
  query_top512
  ∪ pos_doc_atoms
  ∪ hard_neg_doc_atoms
```

计算 soft sparse score：

```text
soft_q_weights = softmax / entmax(query_logits[candidate_atoms] / T)
score_soft(q, d) = dot(soft_q_weights, doc_atom_weights_on_candidate_atoms)
```

loss：

```text
L =
  L_soft_rank_ce
  + L_atom_threshold
  + L_atom_ce
```

目标是让 rank loss 可以直接给未进入 top96 的 positive atoms 梯度。

---

### Stage Q2：hard top96 final training

最后才回到真实 serving 路径：

```text
hard top96 query atoms
fixed BM25+SAE fusion
L_fused_qrel_ce
+ 0.16~0.24 recall
+ small atom loss
```

这对应当前主线里已经有效的 low recall 方向：`b2-recall020` 在 full-corpus BM25+SAE MRR/MAP/NDCG/R@100 上超过 simple C6，并且 postings 更低；true broad-init 12000-step 又进一步增强了主线结果。

---

## 8. query_k 诊断也必须做

在训练前后都要跑一个不改模型的 query_k sweep：

```text
query_k = 96, 128, 160, 192, 256
doc_k = 96 fixed
max_df_ratio = 0.12 fixed
```

看 hard eval：

```text
hit@20
mrr@20
positive-doc overlap
postings touched
```

解释：

### 情况 A：query_k 增大后 hard hit 明显提升

说明 positive atoms 已经在 query top128/top256 里，只是被 top96 截掉。

改法：

```text
dynamic query_k
query-only expansion
threshold loss
query_k train 192 -> eval 96/128
```

这种情况下不需要马上 LoRA-r16。

### 情况 B：query_k 增大也没提升

说明 positive atoms 根本不在 query logits 前列，或者 doc atom geometry 不支持。

改法：

```text
positive-doc-atom target
query-conditioned adapter
oracle feasibility filter
可能后续需要 atom relation graph
```

### 情况 C：query_k 提升 recall 但 MRR 掉

说明 query 扩太宽，引入 false positives。

改法：

```text
negative atom suppression
DF-aware target atoms
dynamic query_k by query entropy
false-positive bucket 采样
```

---

## 9. adapter 结构的推荐顺序

你现在的 `bias_temp_scalar` 已经证明“全局小参数会动，但不改变行为”。下一步不是直接 r16，而是按这个顺序：

### A. bias + per-atom temperature

如果现在只有 scalar temperature，换成：

```text
query_logits = (base_logits + b_atom) / tau_atom
```

新增参数仍然很少：

```text
b_atom: 16384
tau_atom: 16384
```

但它仍然是全局的，只能作为低成本确认项。

### B. query-conditioned low-rank adapter r4 / r8

不要直接 r16，先试：

```text
query_logits = base_logits + U_r V_r q
```

建议：

```text
r = 4, 8
```

而不是一开始 r16。

如果 positive atom overlap 在 r4/r8 上动起来，说明问题确实是 query-specific capacity 不足。

### C. target-atom-only residual head

更稳的做法不是对 16384 atoms 全量输出 residual，而是在训练时只对 candidate atom pool 学 residual：

```text
candidate_atoms = query_top512 ∪ pos_doc_atoms ∪ hard_neg_doc_atoms
```

这样可以降低过拟合和全局 atom 分布破坏。

### D. full LoRA-r16

只有在这些条件满足后再上：

```text
oracle 显示 query-side 可修
atom target loss 能推动 overlap
r4/r8 有正信号但容量不足
full-corpus replay 不退化
```

---

## 10. 具体的下一轮实验矩阵

我会这样排：

```text
base:
  b2-recall020-broad-step12000

doc:
  frozen

query adapter:
  bias_temp_scalar  # 作为现有对照
  bias_atom_temp_atom
  lora_r4
  lora_r8

data:
  hard rows from train split only
  + oracle-fixable filter
  + replay rows
  + false-positive rows
```

### 第一组：只验证 atom 是否能动

```text
Q0-bias-atomloss
Q0-bias-tempatom-atomloss
Q0-lora-r4-atomloss
```

loss：

```text
L =
  0.05 * L_pos_threshold
  + 0.02 * L_neg_threshold
  + 0.05 * L_atom_ce
  + 0.01 * L_base_query_distill
```

不要先看 full MRR。先看：

```text
active_atoms_changed_rows
positive_overlap_mean
positive_overlap_increased_rows
target_atom_rank_mean
p1_gap
```

通过门槛：

```text
active atom changed > 20%~30% rows
positive overlap increased > 15%~20% rows
p1_gap 有可测变化
```

如果这个过不了，rank loss 阶段没有意义。

---

### 第二组：soft rank + atom loss

```text
Q1-bestadapter-softscore
```

loss：

```text
L =
  L_soft_rank_ce
  + 0.05 * L_pos_threshold
  + 0.02 * L_neg_threshold
  + 0.20 * L_recall
```

观察：

```text
hard eval p1_gap 是否变化
final score change rows 是否从 3/150 提高到明显比例
rank changed rows 是否增加
hit@20 是否开始 gained
```

---

### 第三组：hard top96 serving loss

```text
Q2-bestadapter-hardtop96
```

loss：

```text
L =
  L_fused_qrel_ce
  + 0.20 * L_recall
  + 0.01~0.02 * L_atom_threshold
```

评估：

```text
hard eval
held-out train rows
full-corpus fixed-profile eval
postings touched
query_live_atoms / dead_query_atom_ratio
```

当前 broad-step12000 follow-up 已经显示 query_live_atoms 明显低于 doc_live_atoms，dead_query_atom_ratio 仍然较高；这支持 query-side 改造，但也意味着必须看 query atom utilization 是否真的改善。

---

## 11. 需要新增的诊断指标

你已有的诊断很好，但还缺几项关键指标。

### 11.1 target atom rank movement

对每条 query：

```text
target_pos_atoms 在 query logits 中的 rank
step1 -> stepN 的 rank diff
```

不要只看 top96 是否改变。因为很多训练初期可能是：

```text
positive atom rank: 400 -> 180
```

这还不会改变 active atoms，但说明方向对了。

### 11.2 gap to top96 threshold

```text
gap[a] = logit_top96_threshold - logit[a]
```

记录：

```text
mean gap for target_pos_atoms
min gap for target_pos_atoms
# atoms with gap < 0.1 / 0.5 / 1.0
```

如果 gap 很大，bias-only 很难推过门槛。

### 11.3 oracle upper bound

```text
current hard hit@20
oracle query atoms hit@20
query_k256 hit@20
```

这三者一起能判断问题类型：

```text
oracle 高，query_k256 高：
  top-k budget / threshold 问题

oracle 高，query_k256 低：
  query-conditioned mapping 问题

oracle 低：
  doc-side / atom relation / index geometry 问题
```

### 11.4 score decomposition

对 positive doc 和 top hard negative：

```text
BM25 score
SAE score
shared atom count
shared atom contribution
positive-only missing atoms
negative-only shared atoms
```

如果 SAE score 本身变了但 fused rank 不变，问题在 fusion/BM25 dominance。
如果 SAE score 也不变，问题在 query active atoms 或 scoring path。

---

## 12. 可能的结果解释

### 结果 1：atom loss 后 overlap 明显上升，hit 也上升

说明当前判断成立：之前是 top-k 门槛问题。继续：

```text
bias/tempatom or r4
+ atom threshold loss
+ hard CE
```

### 结果 2：overlap 上升，但 MRR/hit 不升

说明 query 确实打到 positive atoms，但这些 atoms 不够判别，可能同时打到 hard negatives。

改法：

```text
加强 negative atom suppression
target atoms 加 IDF / neg-discriminative weighting
加入 false-positive rows
```

### 结果 3：overlap 不动，但 target atom rank 下降

说明方向对，但容量或步数不够。

改法：

```text
r4/r8 query-conditioned adapter
更长 Q0 warmup
query_k training 192
```

### 结果 4：target atom rank 也不动

说明当前 loss/实现仍没有正确作用到 pre-topk logits，或 target atoms 离当前 query manifold 太远。

改法：

```text
检查 adapter path
检查 loss 是否真的读取 pre-topk logits
提高 atom loss 权重
过滤 infeasible rows
用 query-conditioned adapter
```

### 结果 5：oracle 也不能修

说明 query adapter 不是主要瓶颈。

下一步应转向：

```text
doc SAE refresh
atom relation graph
query-time atom expansion
dense-error data
```

而不是继续加 query adapter 容量。

---

## 最简改进方案

如果只做一个最小 patch，我建议是：

```text
1. 加 oracle feasibility 脚本
2. hard rows 只保留 oracle_hit@100 的 query-fixable rows
3. 对每条 row 构造 top 16 positive target atoms
4. 加 pre-topk threshold loss
5. 加 20% replay rows
6. 先继续用 bias_temp_scalar 或 per-atom bias/temp
7. 只看 active atom movement 和 positive overlap 是否变化
```

最小 loss：

```text
L =
  L_fused_qrel_ce
  + 0.20 * L_recall
  + 0.05 * L_pos_threshold
  + 0.02 * L_neg_threshold
  + 0.01 * L_base_query_distill
```

最小 gating：

```text
pass:
  query active atoms changed >= 30/150
  positive overlap increased >= 20/150
  final score changed >1e-4 >= 30/150
  p1_gap hit@20 or mrr@20 开始变化

fail:
  仍然只有个位数 rows 改变
```

如果这个 fail，再上 LoRA-r4/r8，而不是直接 r16。
如果 LoRA-r8 + atom target 仍 fail，那基本可以判断：这批 hard rows 大量不是 query-side 可修，或者当前 exact shared-atom sparse dot 本身是瓶颈。

