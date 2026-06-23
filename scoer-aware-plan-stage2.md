## 总体判断

这次结果是**正信号，但还不是 promotion 证据**。

你给出的 aggregate：

```text
base RLT Stage-B      ndcg@10 0.410996  map@100 0.327814
noharm finalonly1500  ndcg@10 0.413702  map@100 0.331253
```

对应提升约为：

```text
NDCG@10  +0.002706   ≈ +0.66%
MAP@100  +0.003439   ≈ +1.05%
```

这个幅度不大，但方向有意义。特别是 **MAP@100 提升比 NDCG@10 更明显**，说明 final-only noharm 可能主要在修复“正例被打到中后段 / top100 retention”的问题，而不是单纯制造 top-rank 偶然波动。

但现在最关键的一点是：**final-only noharm 改善了 final score，不等价于证明 RLT latent scorer 本体变强**。RLT 的真正目标是让 latent atom 作为 latent term 参与倒排检索；因此必须同时看：

```text
latent-only R@100 / R@1000
BM25+latent final metrics
first_positive_top20 / top100
already_good retention
postings touched
top1% postings share
doc DF Gini
per-domain noharm
```

旧报告里已经反复证明：candidate-surface 或 probe 指标有诊断价值，但最终 promotion 仍必须过 full-corpus quality、noharm、domain robustness、pseudo/CN-T0 和 cost gate。

---

# 1. 这次结果最可能说明了什么

## 1.1 RLT Stage-B 有真实方向性

从 simple-c6 到 RLT 的改变是合理的：simple-c6 的核心是 sparse dot，atom 更像 dense embedding 的稀疏坐标；而 RLT 把 doc activation 当 latent tf、query activation 当 latent query impact，用 latent-BM25 作为 semantic scorer。这正好对应 BM25 latent 报告里的结论：现有 atom/latent term 可以受益于 IDF、tf saturation、length norm、head atom 控制，但不能作为 ungated global replacement。

所以当前 base RLT Stage-B 已经能到：

```text
ndcg@10 0.410996
map@100 0.327814
```

说明“按 latent-BM25 scorer 训练”没有明显崩掉。这个很重要，因为它验证了新 scorer 可以参与端到端训练。

## 1.2 final-only noharm 主要在修复“别破坏 BM25 已经做对的部分”

你的 noharm loss 定义是：

```text
如果 BM25 已经把 qrel positive 排得很高，
就惩罚 final_score 把它排到 hard non-relevant 后面。
```

这个设计是对的。因为历史结果已经说明，BM25+SAE 的常见问题不是 SAE 完全没覆盖，而是 fusion / scorer / top100 compression 造成已有正例被压低。simple-c6 的成功也来自干净的 multi-positive CE + fixed fusion，而不是复杂 dense preservation 或 teacher-KL。

这次 final-only noharm 比 base RLT Stage-B 更好，说明 base RLT 训练中仍然存在一种负效应：

```text
latent_BM25 学到了一些 semantic expansion，
但同时会在 BM25 已经可靠的 query 上引入 crossing / over-promotion。
```

final-only noharm 把这部分压住了。

## 1.3 best selection metric 出现在 step 1000，是过拟合或目标错位信号

这个现象不能忽略。

如果 noharm run 的名字是 `finalonly1500`，但内部 best selection metric 在 step 1000，那么有两种可能：

```text
A. step1000 checkpoint 实际比 step1500 更好；
B. candidate-surface selection metric 和 domain-policy aggregate 不完全一致。
```

两者都要求你保存中间 checkpoint，并用 m311 full-corpus eval 选，而不是默认最后一步。

我不建议简单延长 noharm 到 3000、5000 步。更合理的是：

```text
base Stage-B: 6k / 9k / 12k sweep
noharm: 500 / 1000 / 1500 / 2000 sweep
每个 checkpoint 都跑 m311 full-corpus eval
最后按 full-corpus + noharm + cost 选
```

---

# 2. 这里可能存在的错误或误读

下面这些点优先级较高，建议逐个排查。

## 2.1 “domain policy aggregate” 可能掩盖分域退化

aggregate 上涨不代表所有域都上涨。BM25 latent 路线已经有明确反例：`nfcorpus`、`webis_touche2020` 不适合无条件 latent-BM25 replacement，`dbpedia_entity` 也可能出现 NDCG/MRR 正向但 MAP/R@100 负向的混合状态。

所以必须拆成：

```text
per-domain NDCG@10
per-domain MAP@100
per-domain R@100
per-domain MRR@20
per-domain first_positive_top20/top100
per-domain already_good retention
```

尤其要看：

```text
fiqa
scifact
nfcorpus
webis
dbpedia
trec-covid
hotpotqa
msmarco
```

如果 aggregate 提升主要来自 fiqa/scifact，而 nfcorpus/webis 继续掉，那结论应是：

```text
RLT + final-only noharm 有效，
但仍然需要 domain/query gate。
```

不是“RLT 全局可替换 simple-c6”。

## 2.2 domain policy 如果是用 eval 结果选的，会有 policy leakage

如果 `domain policy aggregate` 是在同一个 eval surface 上为每个 domain 选择最优 profile，然后再汇总，那么它不是部署指标，而是 oracle / semi-oracle 指标。

可部署版本必须是：

```text
train/validation 上确定 domain policy
heldout/full-corpus 上只执行已锁定 policy
```

最低限度要有三张表：

```text
global fixed policy
locked domain policy
oracle domain policy
```

如果 locked domain policy 接近 oracle，说明 gate 有价值；如果差距大，说明现在的 policy selection 仍然过拟合。

## 2.3 final-only noharm 可能让 final score 变好，但 latent scorer 变差

这点很关键。

final score 是：

```text
final_score =
  1.0 * normalized(latent_BM25)
+ 0.45 * normalized(BM25)
```

noharm final-only 的梯度只通过 latent 部分更新模型，但目标本身是 final score。它可能学到的是：

```text
让 latent 不要干扰 BM25 already-good cases
```

这对 final ranking 有益，但可能同时损害：

```text
latent-only retrieval
latent candidate generation
SAE/latent R@1000 ceiling
atom discriminativeness
DF/fanout structure
```

所以必须比较：

```text
base RLT Stage-B latent-only
finalonly1000 latent-only
finalonly1500 latent-only
finalonly2000 latent-only
```

如果 final score 提升、latent-only 明显下降，那么这不是 RLT 本体成功，而是一个 BM25-preserving calibration fine-tune。它仍然有价值，但不应被解释为“latent term geometry 更好”。

## 2.4 training scorer 和 m311 serving scorer 可能不完全一致

这个错误很常见，也很危险。

需要逐项确认训练、candidate eval、m311 full-corpus eval 是否完全一致：

```text
tf_transform = sqrt
query_transform = sqrt
length_mode = sum
k1 = 1.2
b = 0.75
q_k = 32
d_k = 64
idf source
df cutoff / max_df_ratio
head-prune policy
normalization method
BM25 fusion weight
candidate generation top-k
tie-breaking
masking of missing docs
```

尤其是 normalization：

```text
训练时 normalized(latent_BM25) 是在 candidate row 内做？
m311 full-corpus 是在 full-corpus retrieved candidates 内做？
latent candidate generation 用的是 raw latent_BM25 还是 normalized score？
```

如果训练只优化 row-normalized final score，而 full-corpus candidate generation 依赖 raw latent_BM25，那么训练收益可能只体现在 reranking，不体现在倒排检索候选生成。

建议单独输出：

```text
raw_latent_BM25 top100
normalized_latent_BM25 top100
BM25+raw_latent top100
BM25+normalized_latent top100
```

这样能判断收益到底来自 raw latent scorer，还是来自 row-level normalization。

## 2.5 IDF / DF 统计可能是 stale 的

RLT Stage-B 会改变 doc activation 分布。latent-BM25 里的 `idf(atom)` 如果来自 Stage-A 初始 checkpoint，而 m311 eval 又基于当前 checkpoint 重算 DF，就会产生 train/eval mismatch。

需要明确记录每个 checkpoint 的：

```text
df snapshot path
idf snapshot path
doc activation source checkpoint
query activation source checkpoint
max_df pruning source
```

建议做三个对照：

```text
A. train/eval 都用 Stage-A frozen IDF
B. train/eval 都用 checkpoint-specific recomputed IDF
C. train 用 frozen IDF，eval 用 recomputed IDF
```

如果 C 和 A/B 差异很大，说明当前训练的震荡可能部分来自 collection-stat mismatch。

## 2.6 q_k / d_k / model fixed_k 可能有隐藏不一致

你现在的配置是：

```text
Stage-A feature_k = 64
Stage-B q_k = 32
Stage-B d_k = 64
```

需要确认实现上是不是：

```text
SAE encoder 固定输出 top64
query scorer 再截 top32
doc scorer 用 top64
```

如果是这样，query 侧 top33-top64 的 activation 在 Stage-B retrieval loss 中可能几乎没有梯度，除非还有其他 loss 约束。因为 Stage-B 已经关掉 reconstruction，这部分 atom 可能变成不稳定区域。

更干净的做法是：

```text
query encoder path 直接 top32
doc encoder path 直接 top64
```

或者显式采用：

```text
q_k_train = 48
q_k_retrieval_budget = 32 by impact * idf / expected_cost
```

否则 top-k 截断位置可能成为震荡来源。

## 2.7 noharm 数据可能和 eval query 有泄漏

需要确认 noharm rows 的 query split。simple-c6 和 M105/M106 系列的一个重要纪律是 query-level split，避免同一 query 的不同 config 同时进入 train 和 holdout。

如果 noharm rows 是从 BM25 already-good qrels 中重新抽的，要确认：

```text
train noharm query_id ∩ eval query_id = ∅
train noharm query_id ∩ m311 heldout query_id = ∅
```

如果有重叠，final-only noharm 的提升可能被高估。

## 2.8 k_budget = 0.001 可能实际太弱，甚至近似 no-op

如果 q_k/d_k 是固定 TopK，那么普通 active count budget 不一定有有效梯度。除非你的 `k_budget` 是基于 soft pre-topk activation、expected postings 或 differentiable fanout，否则它可能只是日志项或弱正则。

建议不要只看 `loss_k_budget`，而是直接看：

```text
expected postings
actual postings touched
top1% postings share
doc DF Gini
query high-DF mass
max_df pruned atom count
```

历史实验已经说明 cost/fanout frontier 很重要，小权重 cost gate 可以降 postings，但过强会伤 ranking。

---

# 3. 当前不建议立刻做的事

## 3.1 不建议只把 final-only noharm 跑更久

原因：

```text
best selection metric 已经出现在 step1000；
step1500 不一定是最优；
更久训练可能继续把 latent scorer 拉向 BM25-preserving shape；
可能改善 aggregate，但损害 latent-only / cost / domain robustness。
```

更合理的是 checkpoint sweep，而不是 longer-only。

## 3.2 不建议现在恢复 teacher-KL、reconstruction、complement

旧报告里这些方向的边界已经比较明确：

```text
teacher-KL：可改善 continuity，但不适合作主线；
reconstruction：更像 dense，但增加 fanout/DF pressure 且伤 final ranking；
complement：能降 dense-hit miss，但整体 ranking 负向；
unfreeze scale：容易学成 fusion calibrator，不是 SAE 本体提升。
```

这些结论仍然适用。

## 3.3 不建议宣称已经超过 simple-c6 或 dense

当前结果是 RLT 内部对照：

```text
base RLT Stage-B vs noharm finalonly
```

还不是同一 m311 full-corpus surface 下：

```text
simple-c6
RLT base
RLT + noharm
dense
BM25+dense
BM25
```

必须同场比较。simple-c6 的已知强点是 MRR/MAP、SAE-only、SAE@1000 ceiling 和更低 fanout，不只是 final aggregate。

---

# 4. 建议马上补的分析表

下一步先不要改模型，先把当前 run 解释清楚。建议补 6 张表。

## 4.1 Checkpoint sweep 表

每个 checkpoint 一行：

```text
base_stageb_best
base_stageb_last
finalonly_0500
finalonly_1000
finalonly_1500
finalonly_2000
```

列：

```text
candidate selection metric
m311 NDCG@10
m311 MAP@100
m311 MRR@20
m311 R@100
latent-only R@100
latent-only R@1000
BM25+latent R@100
already_good@10 retention
first_positive_top20
first_positive_top100
postings touched
top1% postings share
doc DF Gini
```

目的：判断 step1000 是否真的是 Pareto 最优。

## 4.2 Per-domain delta 表

```text
domain
base_stageb_ndcg
finalonly1000_ndcg
finalonly1500_ndcg
delta_ndcg
base_map
finalonly_map
delta_map
delta_R@100
delta_MRR
```

重点标记：

```text
strong positive
small positive
mixed
top-rank negative
tail negative
hard negative
```

如果 nfcorpus/webis 负向，直接进入 fallback/gate 设计，不要继续强行全局训练。

## 4.3 Query bucket 表

按 query 初始状态分桶：

```text
BM25 already-good
BM25 bad / latent good
dense-hit / BM25+latent miss
high-DF query
broad-topic query
entity query
first-positive rank 1-20
first-positive rank 21-100
first-positive absent from top100
```

看 noharm 到底改善了哪一类。

预期结果可能是：

```text
BM25 already-good: 明显改善
dense-miss: 小幅改善或持平
high-DF/broad: 取决于 head atom 控制
first-positive 21-100: MAP 改善来源
```

如果 dense-miss bucket 下降，说明 noharm 太保守。

## 4.4 Latent-only degradation 表

比较：

```text
latent_BM25 only
BM25 + latent
BM25 only
sparse_dot fallback
```

如果 noharm 只改善 BM25+latent，但 latent-only 下降，要降低 noharm 权重或改成 mixed replay。

## 4.5 Scorer parity audit

固定 50 个 query，输出训练和 m311 对同一 candidate set 的 score 分解：

```text
doc_id
label
bm25_raw
bm25_norm
latent_raw
latent_norm
final_score
rank_train_impl
rank_m311_impl
```

如果同一 query 的 rank 不一致，先修实现，不要继续训练。

## 4.6 IDF snapshot audit

每个 checkpoint 输出：

```text
live atom count
dead atom count
mean df
median df
top1% df share
idf mean
idf p10 / p50 / p90
number of atoms crossing max_df threshold
```

如果 noharm 之后 DF 分布明显漂移，必须把 cost/DF 约束重新放进训练或改成 freeze 部分参数。

---

# 5. 建议的训练调整

## 5.1 noharm fine-tune 改成 “mixed replay”，不要纯 noharm

当前 final-only noharm 有正向，但有震荡。建议下一轮做：

```text
70% original Stage-B rows
30% noharm rows
```

或：

```text
80% original Stage-B rows
20% noharm rows
```

loss：

```text
L =
  1.00 * multi_positive_CE(final_score, qrels)
+ 0.10 * hard_pairwise(final_score)
+ 0.05 * hard_pairwise(latent_BM25)
+ 0.05~0.10 * final_only_noharm
+ λ_cost * expected_postings
```

理由：纯 noharm 容易把模型推向“不要伤 BM25”，但 mixed replay 能保留 RLT 的 semantic expansion。

## 5.2 noharm 阶段降低 LR，并使用 checkpoint EMA

你已经看到 step1000 最好，说明后期不稳定。建议：

```text
noharm_lr = base Stage-B LR 的 0.25x 或 0.33x
gradient_clip = 1.0
save_every = 250 或 500
EMA decay = 0.995 / 0.999
```

评估：

```text
raw checkpoint
EMA checkpoint
```

TopK SAE + latent-BM25 的梯度本来就不平滑，EMA 往往比最后一步稳定。

## 5.3 final-only noharm 权重做小网格

不要只用 0.10。建议：

```text
final_noharm_weight ∈ {0.03, 0.05, 0.10, 0.15}
latent_noharm_weight ∈ {0.00, 0.02}
```

你已经发现 final+SAE noharm 波动大，所以 latent noharm 不应回到 0.10 这种量级。可以只试极小值：

```text
0.02 * latent_noharm
```

它的目的不是拉 latent 复刻 BM25，而是防止 latent-only 在 already-good query 上严重反向。

## 5.4 增加 high-DF false-positive margin

当前 RLT 的最大风险不是 BM25 already-good，而是 latent broad atom 误伤。latent-BM25 报告里 head-prune / head control 是重要增益来源，不是可选项。

建议 Stage-B 加一个轻量项：

```text
L_high_df_fp =
  margin(
    positive final_score,
    hard negative final_score
  )
```

hard negative 只从以下候选里取：

```text
与 query 共享 high-DF atoms
latent score 高
BM25 score 低或 label negative
```

权重先用：

```text
0.05 或 0.10
```

并监控：

```text
top1% postings share
query high-DF mass
broad-topic false positives
```

## 5.5 不要只用 candidate_k=160

你自己的判断是对的：现在主要问题是 top100 compression 和 first-positive retention，candidate surface 太窄会限制训练信号。

建议顺序：

```text
candidate_k = 192 先跑
candidate_k = 256 再跑
```

不要直接上 320/512。先观察：

```text
positive truncation rate
first-positive candidate rank
multi-positive count per row
GPU memory
training throughput
```

如果 `candidate_k=192` 已经明显降低 positive truncation，先用 192 作为主线。

## 5.6 Stage-B 数据面优先扩大，而不是单纯延长旧 C6 rows

M106A 的负向结论已经说明：只加大 qrel/pairwise 压力不是关键，监督面规模和覆盖更关键。

下一批 candidate bank 应该 source-balanced：

```text
BM25 top
dense top
simple-c6 sparse_dot top
RLT latent_BM25 top
head-pruned latent top
high-DF false positive
already-good/noharm
failure-domain rows
```

建议比例：

```text
ordinary human-qrel rows        25-30%
dense-miss / latent-miss rows   20%
top100 compression rows         15-20%
BM25 already-good noharm rows   10-15%
high-DF false-positive rows     10%
failure-domain rows             10%
pseudo / weak rows              <=5%
```

---

# 6. Scorer 层也要调，不要假设 0.45 仍然最优

simple-c6 的 `BM25=0.45` 是 sparse_dot 时代的固定 fusion。RLT 的 latent_BM25 分布不同，0.45 不一定最优。

建议先做 no-update posthoc grid，不训练模型：

```text
BM25 weight ∈ {0.25, 0.35, 0.45, 0.55}
tf_transform ∈ {sqrt, log1p, raw, binary}
query_transform ∈ {sqrt, log1p, raw}
k1 ∈ {0.6, 0.9, 1.2, 1.6}
b ∈ {0.0, 0.25, 0.50, 0.75}
head_prune ∈ {none, 0.005, 0.01, 0.02}
```

不要全组合暴力跑，可以分两步：

```text
Step 1: 固定 k1=1.2,b=0.75，只扫 transform + BM25 weight + head_prune
Step 2: 对前 3 个 profile 扫 k1,b
```

输出：

```text
global best
per-domain best
locked domain policy
oracle domain policy
```

如果发现：

```text
scifact/fiqa 适合 latent
nfcorpus/webis 适合 sparse_dot/BM25 fallback
dbpedia 需要 tail-safe policy
```

那就直接进入 domain/query gate，而不是继续训练一个全局 scorer。

---

# 7. 下一步推荐实验矩阵

我建议按下面顺序做。

## E0：当前 run 的 m311 checkpoint sweep

目的：确认 step1000、step1500、possibly step2000 谁是真正最优。

```text
checkpoints:
  base_stageb_best
  finalonly_0500
  finalonly_1000
  finalonly_1500
  finalonly_2000

eval:
  m311 full-corpus
  per-domain
  latent-only
  BM25+latent
  sparse_dot fallback
  cost/fanout
  already_good
  first_positive
```

判定：

```text
如果 finalonly1000 > finalonly1500：
  以后 noharm 默认 early-stop，不延长。

如果 finalonly1500 final-score 更高但 latent-only 更低：
  noharm 必须 mixed replay 或降低权重。

如果 per-domain 有明显负向：
  进入 domain/query gate。
```

## E1：same data control

目的：排除“只是多训练 1500 步”的假阳性。

跑三个对照：

```text
A. base RLT Stage-B + 1500 steps, no noharm
B. base RLT Stage-B + 1500 steps, final-only noharm
C. base RLT Stage-B + 1500 steps, noharm rows sampled but noharm loss = 0
```

如果 B 独有提升，才说明 noharm loss 真有效。

## E2：mixed noharm

```text
mix:
  70% base Stage-B rows
  30% noharm rows

weights:
  final_noharm = 0.05 / 0.10
  latent_noharm = 0.00 / 0.02

steps:
  1000 / 1500 / 2000
```

目标：

```text
保留 final-only noharm 的 MAP 提升，
同时不损害 latent-only 和 cost。
```

## E3：candidate_k 192

```text
candidate_k = 192
same model
same scorer
same loss as best E2
```

优先看：

```text
positive truncation rate
MAP@100
first_positive_top100
latent-only R@1000
training stability
```

如果 192 明显更好，再跑 256。

## E4：source-balanced candidate bank

这是下一轮真正值得投入的大实验。

candidate 来源：

```text
BM25 top200
dense top200
simple-c6 sparse_dot top200
RLT latent_BM25 top200
head-pruned latent top200
high-DF atom collision negatives
already-good noharm rows
failure-domain rows
```

训练：

```text
base Stage-B 6k-9k
save every 1k
then mixed final-only noharm 1k-2k
save every 500
```

选择：

```text
m311 full-corpus 选，不用 candidate metric 直接 promotion。
```

## E5：posthoc domain/query gate

先不训练复杂模型。做三档：

```text
P0 global fixed latent_BM25
P1 locked domain policy
P2 simple query/domain gate
```

query features 只用可审计项：

```text
domain_id
query_high_df_mass
query_idf_mean
query_atom_entropy
macro/head atom ratio
BM25 top1 margin
BM25 top10 concentration
latent_vs_sparse_dot disagreement
expected_postings
```

目标不是追 oracle，而是证明：

```text
locked gate > global fixed policy
并且反例域不 collapse
```

---

# 8. 我会如何调整当前主线配置

基于你现在的结果，我会把下一版主线改成：

```text
RLT-v1.1 Stage-B:

q_k = 32
d_k = 64
candidate_k = 192

score:
  latent_BM25 sqrt/sqrt
  k1 = 1.2
  b = 0.75
  BM25 weight = posthoc grid 先选，不默认 0.45
  head_prune = grid 中加入 0.005 / 0.01

loss:
  1.00 * multi_positive_CE(final_score)
+ 0.10 * final hard_pairwise
+ 0.05 * latent hard_pairwise
+ 0.05 * high_DF_false_positive_margin
+ 0.001~0.005 * expected_postings_cost

fine-tune:
  mixed noharm
  70% base rows / 30% noharm rows
  final_noharm = 0.05 或 0.10
  latent_noharm = 0.00 或 0.02
  LR = base LR * 0.25~0.33
  save every 500
  select by m311 full-corpus
```

我不会把 `loss_reconstruction`、`teacher_kl`、`complement` 恢复为主项。

---

# 9. 对当前结果的最简结论

可以这样记录这次实验：

```text
RLT-SAE v1 的 latent-BM25 Stage-B 方向成立；
final-score-only noharm 在当前 candidate/domain aggregate 上带来小幅但一致的正向，
NDCG@10 +0.0027，MAP@100 +0.0034。

但该结果还不能证明：
1. latent scorer 本体变强；
2. full-corpus retrieval 变强；
3. 反例域安全；
4. 成本不升；
5. 已超过 simple-c6 或 dense。

下一步必须以 checkpoint sweep + m311 full-corpus eval 为准，
优先验证 step1000/1500 的真实 Pareto，
随后扩大 source-balanced Stage-B 数据面和 candidate_k，
再做 mixed noharm 与 domain/query gate。
```

我的具体建议是：**不要直接长跑当前 final-only noharm；先跑 E0/E1。** 如果 E0 证明 step1000 是 Pareto 最优，下一轮就把 noharm 设计成短程、低 LR、mixed replay，而不是 longer fine-tune。

