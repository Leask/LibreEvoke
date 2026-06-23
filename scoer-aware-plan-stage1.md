## 核心判断

我建议不要把下一代 SAE 继续定义为“dense embedding 的稀疏压缩器”。应改成：

```text
Retrieval-native Latent-Term SAE
= sparse atom vocabulary
+ latent-BM25 scorer
+ domain/query gated score policy
+ cost-aware postings training
+ atom-level explanation contract
```

也就是说，下一代模型不再以 `sparse_dot` 为默认目标，而是从训练第一天就按最终部署 scorer 训练：atom 是 latent term，doc activation 是 latent tf，query activation 是 latent query impact，评分用 BM25-style saturation、IDF、length norm、head-atom 控制，再由可审计 gate 决定何时用 latent-BM25、sparse-dot fallback、BM25 boost 或保守策略。

这个方向来自三份报告的合并结论：`simple_c6` 的强点是 qrel multi-positive CE + 固定 fusion，而不是 dense reconstruction；它在 MRR/MAP、SAE-only、SAE@1000 和 fanout 上优于复杂 C6，但仍受固定 sparse-dot/fusion 形态限制。  M106A 说明“只加 qrel/pairwise 压力”没有解决问题，真正正信号来自扩大监督面。  latent-BM25 报告则说明：现有 atom 并非不可用，问题很大一部分是 scorer mismatch；但 ungated global latent-BM25 会在 nfcorpus、webis 等域失败，所以必须是 gated score policy。

外部 learned sparse retrieval 经验也支持这个方向：SPLADE 类方法强调稀疏表示可以继承倒排索引效率；生产化 learned sparse retrieval 的关键问题之一是高 DF term 带来的长 posting list，DF-aware 正则就是为此设计的；近期 retrieval-oriented SAE 工作也把 TopK SAE 与检索关系保持目标结合起来，而不是只做普通 reconstruction。 ([arXiv][1]) 

---

# 新模型：RLT-SAE v1

我给它起一个工作名：**RLT-SAE v1，Retrieval-native Latent-Term SAE**。

目标不是做一个更像 dense 的 sparse code，而是训练一个可以直接服务倒排检索的 latent term vocabulary。

## 1. 模型结构

### 1.1 输入

继续使用冻结 dense encoder 产生的 1024 维 embedding：

```text
q_dense, d_dense ∈ R^1024
```

不在第一阶段训练 dense encoder。理由是成本和可控性：当前所有证据都表明问题优先级不是 dense encoder 本身，而是 sparse geometry、scoring、gate、cost 和 noharm。后续如果 RLT-SAE 已接近上限，再考虑 text encoder 或 dense encoder joint tuning。

### 1.2 SAE encoder

建议从两个规模做 canary：

```text
RLT-SAE-small:
  n_atoms = 16384
  q_k = 32
  d_k = 64

RLT-SAE-main:
  n_atoms = 32768
  q_k = 32 或 48
  d_k = 64 或 96
```

`simple_c6` 当前是 `n_features=16384, k=96`。下一代不建议直接把 k 放大，而是用更多 atom + 更低 active k 换取更细粒度语义和更低 postings。目标是让 atom 更专一，而不是让每个 query/doc 打开更多 broad atoms。

结构：

```text
x -> LayerNorm
  -> linear / low-rank MLP encoder
  -> positive activation
  -> TopK / Gumbel-TopK during training
  -> sparse latent z
```

建议 query/doc 使用**共享 atom dictionary，但非完全共享 encoder head**：

```text
shared atom basis
doc_encoder = W_shared + doc_adapter
query_encoder = W_shared + query_adapter
```

这样保留 atom 的 query-doc 对齐和解释性，同时允许 query activation 和 doc activation 的统计不同。当前 simple C6 默认 query/doc 共享 SAE 参数，但下一代 scorer 会把 query activation 当 query impact，把 doc activation 当 latent tf，两侧角色不同，完全共享可能限制 calibration。

### 1.3 Atom 分组与 DF band

不要让模型自由学习所有 atom 的 DF 分布。建议把 atom 分成三类 DF band：

```text
micro atoms:  低 DF，高精度实体/细主题
meso atoms:   中 DF，常规语义概念
macro atoms:  高 DF， broad/domain/background atoms
```

训练时给每个 band 不同目标：

```text
micro: 鼓励 precision / margin
meso:  鼓励 coverage
macro: 严格 cost budget，仅在 query gate 允许时使用
```

最终倒排检索只默认打开 micro + meso；macro atom 只作为 gated expansion 或 rerank feature，不作为无条件 candidate generator。

### 1.4 Decoder

保留 decoder，但不要把 reconstruction 当主目标。

```text
decoder 作用：
1. atom card / semantic audit
2. dead atom diagnosis
3. low-dose local geometry regularizer
```

报告里 reconstruction 会让表面更像 dense，但增加 fanout/DF pressure 且伤 final ranking，因此不能成为主线 loss。

---

# 2. Scorer：训练目标必须换成 latent-BM25

当前 simple C6 的实际 scorer 是：

```text
final_score = 1.0 * normalized(SAE_sparse_dot)
            + 0.45 * normalized(BM25)
```

它成功的部分应保留：multi-positive CE、固定/受限 fusion、不学全局 scale。失败的部分要改：`sparse_dot` 不应再是唯一语义 scorer。

## 2.1 Latent-BM25 score

定义每个 atom 的 collection statistics：

```text
df_a   = number of docs where atom a is active
idf_a  = log((N - df_a + 0.5) / (df_a + 0.5) + 1)
len_d  = sum_a tf_a(d)
avglen = corpus average len_d
```

doc activation 变成 latent tf：

```text
tf_a(d) = transform(z_d,a)
        ∈ {raw, sqrt, log1p, binary}
```

BM25-style saturation：

```text
bm25_tf_a(d) =
  tf_a(d) * (k1 + 1)
  / (tf_a(d) + k1 * (1 - b + b * len_d / avglen))
```

latent score：

```text
s_latent(q, d)
  = Σ_{a ∈ active(q) ∩ active(d)}
      q_impact_a
      * idf_a^γ
      * bm25_tf_a(d)
      * head_mask_a
```

其中：

```text
q_impact_a = sqrt(z_q,a) 或 log1p(z_q,a)
head_mask_a = 0/1 或 soft penalty，由 DF band 和 gate 决定
```

这直接吸收 latent-BM25 报告里的正证据：只加 IDF 不够，BM25 saturation、length norm、head-prune 才是主要收益来源；BM25 + latent fusion 是当前最稳定实用形态。

## 2.2 Final score policy

不要训练一个自由的 global fusion scale。建议定义 4 个候选 profile：

```text
P0: conservative_sparse
    score = sparse_dot + small_BM25

P1: latent_bm25_default
    score = latent_BM25 + small_BM25

P2: latent_bm25_head_prune
    score = head-pruned latent_BM25 + BM25

P3: lexical_guarded
    score = BM25-heavy + latent as tie-breaker
```

最终：

```text
score(q,d) =
  gate(q, domain, cost_features) · [P0, P1, P2, P3]
```

gate 必须是小模型，并且可审计：

```text
features:
  domain_id
  query_high_df_mass
  query_idf_mean
  query_atom_entropy
  query_macro_atom_ratio
  BM25 top1 margin
  BM25 top10 concentration
  latent_vs_sparse_dot disagreement
  expected_postings
  domain_df_gini
```

优先用 constrained logistic / tiny monotonic tree，而不是 MLP。已有报告已经说明 scalar query calibration 不足，简单 runtime-safe gate 也没过最佳 fixed profile；但 domain/query-aware gate 和 DF/cost gate 有正信号。

---

# 3. 训练数据重新配比

## 3.1 数据原则

M106A 的失败说明：不是把 qrel loss 或 pairwise loss 权重调高就能解决；监督面规模和覆盖更关键。M106C 扩大 human-qrel surface 后 NDCG delta 从 `+0.0044` 到 `+0.0071`，这是下一代数据策略的直接依据。

因此新训练集不应只复用 C6 dense-miss rows。应构造一个 source-balanced、query-split、failure-aware 的大 candidate bank。

## 3.2 推荐训练 row 组成

建议第一版按如下比例采样：

| row 类型                             |  比例 | 目的                                                  |
| ---------------------------------- | --: | --------------------------------------------------- |
| human qrel ordinary rows           | 30% | 基础 relevance geometry                               |
| dense-miss / dense-hit sparse-miss | 20% | 提高 semantic coverage                                |
| top100 compression rows            | 15% | 专门修 first-positive 和 MRR/MAP                        |
| high-DF false positive rows        | 10% | 降低 broad atom 误伤                                    |
| noharm / already-good rows         | 10% | 防止破坏原本已好的 query                                     |
| failure-domain rows                | 10% | nfcorpus、webis、dbpedia、broad-topic、entity-confusion |
| adjudicated pseudo / strong pseudo |  5% | 只作弱补充，不覆盖 human labels                              |

注意：failure-domain rows 不只是加权，而是要进入每个 stage 的 validation 和 holdout。latent-BM25 已经证明全局替换会在 nfcorpus、webis 失败，dbpedia 也有 top-rank 与 MAP/R@100 不一致的问题。

## 3.3 Candidate 生成

每个 query 的候选池应来自多路 union：

```text
1. BM25 top 200
2. dense top 200
3. current sparse_dot top 200
4. latent_BM25 top 200
5. head-pruned latent_BM25 top 200
6. high-DF atom collision negatives
7. entity/broad-topic intruder negatives
```

训练时 `candidate_k` 建议 192 或 256，不再固定 160。理由是下一代目标是解决 top100 compression；如果 candidate surface 太窄，训练会过拟合已有候选分布。

同时保持 query-level split，不允许同一 query 的不同 config 同时进 train 和 holdout。M105/M106 里 query split 的纪律是对的，应继续保留。

---

# 4. 训练流程

## Stage A：Retrieval-native sparse pretraining

输入：大规模 query/doc dense embeddings。

目标：形成可解释、可倒排、DF 可控的 atom vocabulary。

不要用纯 reconstruction pretrain。建议 loss：

```text
L_A =
  0.05 * L_recon
+ 0.30 * L_local_contrast
+ 0.30 * L_atom_margin
+ 0.20 * L_df_budget
+ 0.10 * L_usage_balance
+ 0.05 * L_dead_atom_revival
```

其中：

```text
L_local_contrast:
  同 query 的 relevant / dense-neighbor docs 共享更多低/中 DF atoms；
  hard negatives 共享更少高贡献 atoms。

L_atom_margin:
  shared_atom_score(q, positive)
  >
  shared_atom_score(q, hard_negative) + margin

L_df_budget:
  惩罚过高 DF atom 和 query expected postings。

L_usage_balance:
  防止少数 atom 吞掉大部分语义空间。

L_recon:
  只作为低剂量稳定项，不能成为主导。
```

Stage A 不做 promotion，只看几何 gate：

```text
SAE@1000 ceiling
dense-hit miss
atom positive/negative margin
top1% postings share
doc DF Gini
dead atom ratio
query expected postings
local continuity
```

PAE-style probe 可以解释 checkpoint 变化，但不能替代 full-corpus promotion gate，这一点应保持。

## Stage B：Listwise retrieval training

Stage B 是主训练阶段。

核心 loss：

```text
L_B =
  1.00 * L_multi_positive_CE(final_score, qrels)
+ 0.20 * L_first_positive_20
+ 0.10 * L_deep_coverage_100
+ 0.10 * L_dense_positive_weak
+ 0.15 * L_high_df_false_positive_margin
+ 0.10 * L_expected_postings
+ 0.05 * L_local_continuity
```

重点：

```text
1. multi-positive CE 仍是主目标。
2. dense teacher 只作为 weak positive source，不做 full teacher-KL。
3. 不使用 complement loss 主导训练。
4. 不学习全局 BM25/SAE scale。
5. hard-pairwise 只作为 margin/cost 辅助，不靠加大 pairwise 权重解决问题。
```

这基本是吸收 simple C6 的成功路径，同时避开报告里已经失败或不稳定的方向：dense preservation 越高不等于检索越好，teacher-KL、reconstruction、complement、unfreeze scale 都不适合做主线。

## Stage C：Freeze SAE，训练 gated score policy

Stage C 冻结 RLT-SAE，只训练 gate。

候选 policy：

```text
P0 sparse_dot fallback
P1 latent_BM25 sqrt
P2 latent_BM25 raw + head-prune
P3 latent_BM25 binary/idf
P4 BM25-heavy guarded
```

训练目标：

```text
maximize:
  macro NDCG@10 + MRR@20 + MAP@100

subject to:
  per-domain top-rank nonnegative
  noharm pass
  expected postings <= simple_c6 budget
  nfcorpus/webis fallback safety
```

这里不要直接用 unconstrained MLP gate。建议先做：

```text
1. domain-static gate
2. domain + query-feature linear gate
3. tiny monotonic tree gate
```

只有 2 和 3 在 heldout 上显著超过 domain-static gate，才考虑更复杂模型。

## Stage D：Full-corpus replay + cost replay

Stage D 必须在 full-corpus native index 上跑，不只看 candidate surface。

必须同时输出：

```text
quality:
  Recall@100
  MRR@20
  NDCG@10
  MAP@100
  first_positive_top20/top100
  SAE/latent-only R@100/R@1000

geometry:
  atom margin
  top1% postings share
  doc DF Gini
  query high-DF mass
  dead atom ratio
  atom utility distribution

cost:
  postings touched
  candidate docs opened
  block-max/WAND skip ratio
  index size
  query latency proxy

safety:
  already_good@10/@20/@100
  strong pseudo retention
  CN-T0 entity_confusion
  broad-topic stress
  positive/intruder margin
```

报告里已经明确：BM25+SAE 的主要困难反复落在 top100 compression、fusion policy、domain robustness、pseudo/noharm safety 和 physical cost 上；任何改变 SAE geometry 的训练都必须比 no-update score policy 过更严格 gate。

---

# 5. 推理与索引设计

## 5.1 Index

doc 侧只存：

```text
doc_id
top d_k atoms
quantized impact, uint8 或 fp16
doc latent length
optional atom-band tag
```

默认：

```text
d_k = 64
max_df_ratio = 0.10 或 0.12
macro atoms 默认不进 candidate generation
```

`simple_c6` 的 fixed-profile max_df_ratio 是 0.12，postings 约 2.09M。新模型目标应是质量超过 simple C6，同时 postings 不高于它。

## 5.2 Query-time

query 侧：

```text
q_k_raw = 48
select_for_retrieval = top 24~32 atoms by q_impact * idf / expected_cost
```

候选生成：

```text
latent candidates: top 300~500 by latent_BM25 / WAND
BM25 candidates: top 100~200
union
final gated scoring
top100 output
```

这保留 M105/M106 postings 路线里的正确工程形式：query terms -> postings -> SAE candidates，与 BM25 candidates union。

---

# 6. 可解释性设计

下一代模型的解释性不能只靠“atom 看起来有语义”。每个 atom 都应生成机器可读 card：

```text
atom_id
DF / IDF / DF band
top activating docs
top activating queries
top lexical anchors
top positive qrel contribution examples
top false-positive contribution examples
safe / broad / risk tag
domain distribution
average contribution to NDCG/MAP
postings cost
```

每个检索结果输出：

```text
score decomposition:
  BM25 contribution
  latent_BM25 contribution
  sparse_dot fallback contribution
  gate profile
  top contributing atoms
  top risk/broad atoms suppressed
```

M209/M207 线已经说明 atom cards 对诊断很有价值，高 DF broad atoms 是真实风险源，但 shared contribution threshold 不能直接当 deployable policy。所以下一代解释系统应作为 audit 和 guardrail，而不是自动 relabel 机制。

---

# 7. 实验矩阵

建议按最小可证伪顺序推进，不要一开始跑全量大模型。

| 实验 | 改动                                         | 目的                           | 预期判定                        |
| -- | ------------------------------------------ | ---------------------------- | --------------------------- |
| E0 | 复现 simple_c6 eval + latent-BM25 no-update  | 固定基线                         | 确认评估面一致                     |
| E1 | RLT-SAE-small，Stage A only                 | 看 atom DF/coverage           | 必须 postings 更低或相当           |
| E2 | E1 + Stage B multi-CE + latent-BM25 scorer | 验证 retrieval-native training | MRR/MAP 应超过 simple_c6       |
| E3 | E2 + DF-budget loss                        | 验证 cost-aware training       | postings 降，NDCG/MAP 不掉      |
| E4 | E3 + failure-domain oversampling           | 验证 nfcorpus/webis/dbpedia    | 反例域不能继续恶化                   |
| E5 | Freeze SAE + domain gate                   | 验证 gated policy              | macro 超过 global policy      |
| E6 | query/domain gate                          | 验证 query-level routing       | heldout 超过 domain gate      |
| E7 | RLT-SAE-main 32768 atoms                   | 扩容量                          | deep coverage 和 top-rank 同升 |
| E8 | full replay + noharm/CN-T0                 | promotion gate               | 决定是否进入产品候选                  |

关键是每个实验只改一个主因素。simple C6 的经验已经说明，复杂多目标不一定更好；下一代也不应把所有 loss 同时打开后再解释。

---

# 8. Promotion 标准

## 8.1 超过 simple_c6 的最低标准

在 M160/M130 同一 full-corpus profile 上：

```text
BM25+latent R@100     > 0.3354   # 至少超过 complex C6 的 R@100
MRR@20                > 0.3342   # 超过 simple C6
MAP@100               > 0.1599   # 超过 simple C6
latent-only R@100     > 0.3378
latent/SAE R@1000     > 0.4960
postings              <= 2.09M
top1% postings share  <= 0.146
doc DF Gini           <= 0.723
```

这些数值直接对应 simple C6 当前表现。

## 8.2 接近或超过 dense 的标准

dense 目标不要用单点判断。M310b hotpotqa 上 latent score 仍低于 dense 和 BM25+dense，所以“超过 dense”必须定义为 source-balanced macro + per-domain noharm，而不是挑单域胜利。

建议设两级目标：

```text
Dense-adjacent:
  macro NDCG@10 / MAP@100 达到 dense 的 98%+
  cost 显著低于 dense ANN
  explanations 可用
  noharm 通过

Dense-beating:
  source-balanced macro NDCG@10、MRR@20、MAP@100 均超过 dense
  任一 official clean domain 的 NDCG/MAP 不能显著负向
  反例域必须 fallback 或单独 policy 通过
```

如果某些域 dense 仍领先，不能算失败；它说明 gate 需要选择 dense 或 BM25+dense fallback。但如果目标是“纯 sparse 超 dense”，则必须把 dense baseline 补齐到所有 evaluated surfaces，否则判断不稳。

---

# 9. 我会明确停止的方向

这些方向不建议继续作为主线：

```text
1. 继续把 reconstruction / dense preservation 当主目标。
2. 单独放大 teacher-KL。
3. 单独放大 complement loss。
4. 单独放大 qrel/hard-pairwise 权重。
5. 学一个无约束 global BM25/SAE scale。
6. 把 latent-BM25 包装成 ungated global scorer。
7. 用浅层 residual ranker 替代 SAE 训练。
8. 用 atom gate / VAB proxy 直接自动 relabel。
```

这些都已在三份报告中有负证据或边界说明。  

---

# 10. 最短可执行版本

如果要尽快启动，我建议第一轮只做这个：

```text
Run name:
  rlt_sae_v1_small_latentbm25_stageab

Architecture:
  n_atoms = 16384
  q_k = 32
  d_k = 64
  shared dictionary + query/doc adapter
  positive TopK activation

Training:
  Stage A:
    retrieval contrast + atom margin + DF budget
    low-dose reconstruction only

  Stage B:
    main loss = multi-positive CE on latent_BM25 + BM25
    weak dense positives
    high-DF false-positive margin
    expected postings penalty
    no global scale learning

Scorer:
  latent_BM25 sqrt/log1p candidate policies
  BM25 additive fixed boost
  sparse_dot fallback retained

Eval:
  simple_c6 fixed-profile eval
  M310b official/cache surfaces
  nfcorpus/webis/dbpedia stress
  noharm/CN-T0/pseudo replay
  atom cards + cost report
```

第一轮成功标准：

```text
MRR/MAP > simple_c6
postings <= simple_c6
nfcorpus/webis 不出现 top-rank collapse
latent-only R@1000 不低于 simple_c6
```

第二轮再上：

```text
n_atoms = 32768
query/domain gate
full source-balanced dense baseline comparison
```

---

## 最终建议

下一代 SAE 不应是“simple_c6 加更多 loss”，而应是**scorer-aware 的新预训练**。核心变更是：训练时就把 atom 当 latent term，并把 BM25-style collection statistics、DF/cost、head atom 控制、domain/query gate 放进目标和评估里。

这条路线有机会超过 simple_c6，因为它保留 simple C6 已验证的 qrel listwise 主目标，同时修复 sparse-dot/fusion mismatch；也有机会在 macro 或特定域超过 dense，因为它把 dense semantic coverage、BM25 exact matching、latent semantic expansion 和低成本倒排索引合到一个 gated policy 里。但是否真正超过 dense，需要按 source-balanced full-corpus + noharm gate 验证，不能用单一 candidate-surface 或单域结果提前下结论。

[1]: https://arxiv.org/html/2505.15070v1 "An Alternative to FLOPS Regularization to Effectively Productionize SPLADE-Doc"

