**下一步不要继续 M207b 长训练，也不要把 M207b-1 step1 当作“差一点就能救”的 checkpoint。应该把主线切成 `fixed-SAE latent-BM25 scoring/index audit` 和 `Latent-Terms-style Stage-A 预训练重启` 两条；前者优先，因为它不改 geometry，能直接检验“现有 atom 是否只是 scoring mismatch”。**

Latent Terms 对本项目最关键的变化不是“SAE 又能做 retrieval”，而是：**SAE feature 不再被当成 sparse embedding coordinate，而被当成 term vocabulary；排序能力来自 DF/IDF、tf saturation、length normalization 和 head-term 控制。**论文明确把 frozen retriever 的 token-level activations 经 SAE 投影为 latent vocabulary，再对这些 sparse feature 用 BM25 scoring；SAE 训练只做 reconstruction，不使用 retrieval-specific sparse objective 或 qrel supervision。([arXiv][1]) 这与当前 M207b 的失败很相关：M207b-1 已经说明 mutation 能制造 R@100 tail lift，但当前 loss 无法把 lift 与 top-rank regression 分开；Latent-BM25 的路线则先不改 atom geometry，只换 collection-stat-aware scoring。

## 1. 对当前结论的重新解释

M207b-1 的结果应改写成：

```text
SAE mutation signal: positive but unsafe
scoring mismatch hypothesis: still open
geometry-writeback hypothesis: currently negative
```

也就是说，M207b-1 step1 的 raw R@100 lift 不是没有价值，但它不是 checkpoint promotion 证据。gate 文档里已经把这类模式定义得很清楚：R@100 上升但 top-rank / MRR / MAP / NDCG 或 noharm 回退，通常只是 tail positive 被拉进来但前排被破坏，不能 promotion；如果 demotion-cap 恢复 noharm 但取消全部 lift，也不能把 replay pass 当 checkpoint pass。

这也解释了为什么 M207a-7 能恢复 safety 但取消 useful lift：它证明 safety operator 有效，却没有证明 SAE update 本身可用。当前应该停止问“如何让 M207b-2 更稳”，改问：

```text
同一批 atom / checkpoint 下，
sparse_dot 造成的 unsafe crossing，
是否能被 latent-BM25 的 IDF / saturation / length norm / head prune 消掉？
```

这正是 Latent Terms 提供的新实验切口。论文的 Appendix C 甚至直接显示：对 Latent Terms，BM25 明显强于 dot product；但对 SPLADE，情况相反，dot product 更合适。([arXiv][1]) 这和你现在的路线高度相关，因为现有系统一直默认 sparse dot 是 SAE atom 的自然 scorer。

## 2. 已有 M160 初始信号说明：这条线值得优先挖

你已经做的 M160 b2 latent-BM25 audit 是正信号。它虽然不是论文的严格复现，因为它用的是现有 M160 vector-SAE atom，而不是论文里的 token-level final hidden activation SAE，但它已经验证了核心假设：**现有 atom 不是坏的，sparse dot 可能是错 scorer。**审计里把 atom id 直接当 term id，把 doc activation 当 tf proxy，使用 atom DF、IDF、tf saturation 和 length normalization 重新打分，并且不使用原始文本 token。

结果上，M160 三数据集 macro 中，`BM25 + latent_bm25_raw_head_prune_0p01` 比原 `BM25 + SAE sparse_dot` 的 NDCG@10 高 `+0.020517`，MAP@100 高 `+0.006212`，MRR@20 高 `+0.014495`；但它仍低于 `BM25 + dense` 的 NDCG@10，同时 MAP@100 高于 `BM25 + dense`。 这不是“全面替代 dense”的证据，而是“first-stage sparse atom scoring 有可挖空间”的证据。

同时，M160 audit 也给出警告：nfcorpus 是反例，latent-BM25/head-prune 低于 sparse_dot，说明不能全局替换；scifact 和 trec-covid 的最佳策略也不同，scifact 更偏 `sqrt`，trec-covid 更偏 1% head-prune。  因此下一轮计划必须是 **gated scoring**，不是一个全局 scorer。

## 3. Stage13-LT：先做 no-update latent-BM25 audit

把原来的 `Stage13 / M207b noharm replay adapter plus top-rank regression audit` 扩展成：

```text
Stage13-LT:
  fixed checkpoint
  fixed doc/query sparse activations
  new latent-BM25 scoring family
  no SAE update
  no teacher distillation
  no adapter writeback
```

### 3.1 输入 checkpoint

至少跑这些：

```text
C0: m200_v2_latest / 当前线上 baseline
C1: M160 b2-recall020-broad
C2: M207b-0 no-update audit checkpoint / baseline view
C3: M207b-1 step1
C4: D0-D7 interpolation frontier 中历史最好点
```

`C3 = M207b-1 step1` 只能作为 diagnostic，不是 promotion candidate。它的价值在于回答一个问题：**raw lift 的 top-rank regression 是否由高 DF / broad topical atoms 造成，能否被 BM25/head-prune 消掉。**

### 3.2 scorer family

对每个 checkpoint 固定 activations，构造以下 scorer：

```text
S0 sparse_dot
S1 atom_idf_dot
S2 latent_bm25_raw
S3 latent_bm25_sqrt
S4 latent_bm25_log1p
S5 latent_bm25_raw + global_head_prune
S6 latent_bm25_sqrt + global_head_prune
S7 latent_bm25_raw + domain_head_prune
S8 latent_bm25_sqrt + domain_head_prune
S9 lexical_BM25 + latent_bm25
S10 lexical_BM25 + sparse_dot + latent_bm25 RRF
```

参数网格不要太大，但要覆盖关键方向：

```text
activation_transform:
  raw, sqrt, log1p, binary_doc, sqrt_query+sqrt_doc

k1:
  0.6, 1.2, 2.0, 4.0, 8.0

b:
  0.0, 0.25, 0.50, 0.70, 0.90

idf_power:
  0.5, 1.0, 1.5

head_prune:
  0, 0.01%, 0.05%, 0.1%, 0.5%, 1.0%, 2.0%

max_df_ratio_query_allowlist:
  0.02, 0.05, 0.08, 0.12, 0.20
```

论文的默认 pipeline 使用 sum-pooling，然后对 pooled activation 做 sublinear transform，默认采用 square-root transform；作者也指出 BM25 参数调优有帮助但效果相对温和，默认参数仍较强。([arXiv][1]) ([arXiv][1]) 你现有 M160 audit 已经用过 `raw/sqrt/log1p/head_prune` 族，并且记录了 BM25-style doc weight 公式、DF、doc length、IDF 和 active_k 设置，可直接复用。

### 3.3 必须输出的 collection-stat report

每个 checkpoint/domain 输出：

```text
live_atom_count
doc_active_count mean/p50/p95
query_active_count mean/p50/p95
total_postings
accumulator_entries
DF gini
Zipf slope / Zipf R²
top0.1% postings share
top1% postings share
max_df_ratio
query_high_df_mass
score_high_df_contribution_share
score_broad_atom_contribution_share
head_prune_quality_curve
```

论文把 Latent Terms 成功归因于 SAE features 具有 term-like / quasi-Zipfian collection statistics；同时指出 SAE features 有 saturated head，top 1% pruning 基本稳健，但更激进 pruning 会快速伤性能。([arXiv][1]) ([arXiv][1]) 你 M160 triad 也显示 top 1% postings share 在 scifact/nfcorpus/trec-covid 分别约 `17.3% / 19.2% / 25.4%`，trec-covid 的 high-DF head 更集中，正是 head-prune 收益最大的集合。

## 4. Stage13-LT-R：top-rank regression atom audit

对 M207b-1 step1 的 top-rank safety fail 做 atom-level decomposition。每个失败 query 输出：

```text
query_id
positive_doc_id
intruder_doc_id
baseline ranks
M207b-1 sparse_dot ranks
latent_bm25 ranks
top contributing atoms under sparse_dot
top contributing atoms under latent_bm25
atom_df
atom_idf
atom_doc_tf
atom_query_weight
atom_category_proxy
crossing_reason
```

`crossing_reason` 建议分成：

```text
HEAD_DF_STOP_ATOM
BROAD_TOPICAL_ATOM
ENTITY_CONFUSION_ATOM
LEXICAL_ANCHOR_MISSING
NARROW_SEMANTIC_MATCH
DOC_LENGTH_BIAS
QUERY_TOO_BROAD
UNKNOWN
```

这一步的判定规则：

```text
如果 regression 主要来自 HEAD_DF_STOP_ATOM:
  latent-BM25/head-prune 很可能能救。

如果 regression 主要来自 BROAD_TOPICAL_ATOM:
  需要 query/domain gate 或 broad-atom penalty。

如果 regression 主要来自 ENTITY_CONFUSION_ATOM:
  score-only 很难保证 noharm，应保持 CN-T0 hard stress。

如果 regression 主要来自 LEXICAL_ANCHOR_MISSING:
  需要 lexical BM25 fusion / RRF，而不是 SAE mutation。

如果 regression 来自 NARROW_SEMANTIC_MATCH 但 qrel 不完整:
  进入 pseudo/graded relevance audit，不应当作 hard negative。
```

论文将 latent features 分为 lexical、narrow semantic、broad topical 三类，并指出 broad topical 占多数、lexical 约三分之一、narrow semantic 约 10%；这正好对应你在 NFCorpus/CN-T0 中看到的 broad topic overlap、entity confusion、qrel weak 等问题。([arXiv][1])

## 5. Gate 需要调整，但不能整体放松 safety

这里要区分三类 gate：`promotion hard gate`、`exploration gate`、`mutation-only gate`。

### 5.1 对 fixed-SAE latent-BM25 policy，保留 hard safety gate

保留：

```text
already_good@10/@20/@100 = 1.0
first_positive_top20/top100 = 1.0
adjudicated_strong_pseudo_retention = 1.0
CN-T0 entity_confusion promoted@10/@20 = 0
CN-T0 broad_topic_overlap promoted@10/@20 = 0
MRR@10 / MRR@20 / MAP@100 / NDCG@10 delta >= 0
```

这些 gate 仍然合理，因为 latent-BM25 虽然是 no-update scorer，但仍可能制造 unsafe crossing。项目 gate 文档定义的核心目标不是 leaderboard 分数，而是不破坏 baseline 已有正确结果、不推高高风险样本、不伤 pseudo-positive、不延后首个相关结果。

### 5.2 可以放宽或改为 monitor 的 gate

建议调整如下：

```text
Recall@100 delta:
  从 hard >= 0 改成 score-policy promotion hard >= -epsilon，
  epsilon 建议先设 0.001~0.002 absolute macro；
  但 already_good@100 和 first_positive_top100 必须仍为 1.0。

rule/all pseudo retention:
  monitor-only；
  只有 adjudicated strong pseudo retention 是 hard gate。

CN-T0 qrel_positive_weak:
  不再作为 hard negative；
  改成 graded/stress monitor。

CN-T0 candidate_partial_relevance:
  monitor-only 或 ignore-view；
  不应和 entity_confusion 同权。

CN-T0 promoted@100:
  对 entity_confusion 保持 hard；
  对 qrel_positive_weak / partial relevance 改 monitor。

DF concentration:
  对 fixed scoring 不作 hard fail；
  只在 head-prune 后仍无法控制 regression 时 hard fail。

demcap_recall100_lift_retained:
  对 latent-BM25 direct policy 不作前置 hard gate；
  如果 direct policy 已经通过 noharm，则不需要 demcap 证明。
```

理由是：Latent-BM25 的收益可能主要是 top-rank quality，而不一定是 R@100 lift。你已有的 M160 audit 就显示 `BM25 + latent_bm25_head_prune_0p01` 的 macro top-rank 指标明显提升，但 R@100 与 `BM25 + sparse_dot` 非常接近，甚至有极小波动。 同时，M208 gate 文档也把 global first-positive tail、rule/all pseudo、weak/topical pseudo views 放在 monitor，而把 adjudicated strong pseudo 与 top20/top100 first-positive 作为 hard gate。

### 5.3 对 SAE mutation/writeback，gate 不应放宽

只要 checkpoint 改了 SAE geometry，仍然必须保留更严格的 mutation gate：

```text
postings count
DF gini / DF concentration
active atom count
score scale drift
positive/intruder margin
checkpoint parent/promotability
already_good
first-positive
adjudicated strong pseudo
CN-T0 stress
```

因为 M207b-1 已经证明 mutation 能在 step1 立即引入 rank-quality regression。这里不能因为 Latent Terms 论文而降低 mutation gate；论文的关键恰恰是 **SAE frozen after reconstruction training，retrieval 发生在 BM25 scoring/index 层**。([arXiv][1])

## 6. Existing-checkpoint improvement 路线

先不重训，做四个 promotion candidate。

### Candidate A：M160 b2 gated latent-BM25

基线：

```text
BM25 + SAE sparse_dot
```

候选：

```text
BM25 + latent_bm25_sqrt
BM25 + latent_bm25_raw_head_prune_0p001
BM25 + latent_bm25_raw_head_prune_0p01
query/domain-gated mixture
```

gating 规则先用非学习规则：

```text
if query_high_df_mass >= threshold:
    use latent_bm25_head_prune
elif domain_like_nfcorpus or broad_topic_risk high:
    use BM25 + sparse_dot fallback
else:
    use latent_bm25_sqrt
```

M160 audit 已经说明 nfcorpus 不适合全局 latent-BM25，trec-covid-like high head-atom concentration 更适合 head-prune，因此这个 gating 是必要条件，不是优化项。

### Candidate B：m200_v2_latest latent-BM25

这是最重要的 production-adjacent no-update test。目标不是超过所有历史模型，而是回答：

```text
当前线上 atom 是否因为 sparse_dot scorer 被低估？
```

如果 m200 的 latent-BM25 能在 fixed pool 上提升 NDCG/MAP/MRR 且 noharm pass，就可以直接形成一个 fixed-SAE score-policy 分支，而不是再进 M207b mutation。

### Candidate C：M207b-1 step1 latent-BM25 rescue

这个 candidate 只做 diagnostic：

```text
raw sparse_dot:
  R@100 lift pass
  top-rank safety fail

latent-BM25 over same step1 atoms:
  是否 top-rank safety pass？
  是否保留 R@100 lift？
  是否 CN-T0 不恶化？
```

判定：

```text
如果 pass:
  说明 M207b-1 的 useful lift 与 regression 在 scoring 层可分离；
  可定义为 scoring-coupled checkpoint candidate，
  但仍需 full mutation gate。

如果 fail:
  说明 step1 geometry lift 本身 unsafe；
  M207b-2 / longer warm-start 继续 blocked。
```

### Candidate D：M207a-7 canonical policy + latent-BM25 side score

M207a-7 已经是 noharm pass policy，但它的问题是取消 useful lift。这里可以测试：

```text
baseline_score = M207a-7 canonical output
side_score = latent_bm25_score
final = baseline_score + λ * side_score
with band-preserving cap
```

λ 只在 train/dev 上定，heldout 只 final gate。目标是检查 latent-BM25 是否提供 Qwen/demotion-cap 之外的 safe local reordering。不能用 M207a-7 来掩盖 latent-BM25 的 failure；必须同时报告 direct LT policy 和 capped LT policy。

## 7. Stage14-LT：query/domain gate

不要训练复杂模型，先做可审计 gate。

### 7.1 Gate features

```text
query_high_df_mass
query_idf_mean
query_idf_p10
query_active_atom_count
query_atom_entropy
top1_atom_score_share
lexical_BM25_top1_margin
sparse_dot_top1_margin
latent_vs_dot_score_disagreement
domain_id
domain_df_gini
domain_top1pct_postings_share
candidate_pool_overlap_with_BM25
```

### 7.2 Gate policies

```text
G0 global_best_LT
G1 domain_gated_LT
G2 query_head_mass_gated_LT
G3 BM25_confidence_gated_LT
G4 LT_only_when_dot_regression_risk_high
G5 RRF(BM25, sparse_dot, LT) with no learned weights
```

优先级：

```text
G2 > G1 > G0
```

因为论文强调 Latent Terms 的 vocabulary 是混合 lexical / semantic / topical feature；同一 scorer 在不同 collection statistics 下表现会不同。([arXiv][1]) 你自己的 nfcorpus 反例也说明全局 scorer 不可靠。

## 8. Stage15：从头做 Latent-Terms-style Stage-A

这条线要和现有 vector-SAE 分开命名，避免混淆：

```text
Stage-A-LT-token
```

### 8.1 严格复现版本

论文的核心不是 pooled embedding SAE，而是：

```text
frozen retriever
-> final-layer token representations
-> TopK SAE per token
-> sum-pool latent feature activations per document/query
-> sqrt/log transform
-> BM25 over latent feature vocabulary
```

作者使用 Top-K SAE，latent dim 32,768，train/inference top-k 16，训练语料为 FineWeb-Edu random sample，训练后 decoder 丢弃，只保留 SAE encoder。([arXiv][1]) ([arXiv][1])

建议实验矩阵：

```text
backbone:
  current production dense retriever
  current strongest local dense retriever
  one external reference retriever if activations are accessible

activation source:
  final hidden token states
  penultimate hidden token states
  pooled embedding vector as control

latent_dim:
  16k, 32k, 64k

token_topk:
  8, 16, 32

pooling:
  sum
  max as ablation only
  sum_then_topN_doc_terms

activation_transform:
  sqrt
  log1p
  raw

doc_term_cap_after_pool:
  128, 256, 512, unlimited diagnostic

head_prune:
  0, 0.1%, 1%
```

论文报告 sum-pooling 优于 max-pooling，并解释 sum-pooling保留重复 feature 的累计证据；这点应作为默认，而不是重新从 max-pooling 开始。([arXiv][1])

### 8.2 Stage-A-LT 的 checkpoint 选择标准

不要用 qrel loss 选择 Stage-A checkpoint。先用 unsupervised + collection-stat readiness：

```text
reconstruction loss
L0 / active feature stability
live atom count
dead atom ratio
DF gini
Zipf slope / Zipf R²
top1% postings share
max_df_ratio
BM25-vs-dot dev gap
head-prune robustness
postings budget
```

关键选择指标：

```text
BM25-vs-dot dev gap > 0
```

如果 dot product 仍然强于 BM25，说明这个 SAE 没有形成 Latent-Terms-like vocabulary，不应该进入 Stage-B retrieval work。论文的反差很清楚：Latent Terms features 适合 BM25，不适合 dot；SPLADE 则相反。([arXiv][1])

### 8.3 Stage-A-LT 的 retrieval eval

必须同时跑：

```text
BEIR local triad:
  scifact
  nfcorpus
  trec-covid

现有 4-domain fixed pool:
  original qrel view
  augmented qrel view
  strong_pseudo_only
  CN-T0 stress

M202 diagnostic buckets:
  already_good
  compressible
  absent_1000

LIMIT-like synthetic diagnostic:
  lexical/noisy-attribute style query set
```

论文在 LIMIT 上显示 single-vector Contriever collapse，而 Contriever+Latent Terms 大幅恢复 R@20/R@1000；这个结果支持把 LIMIT-like set 加入 diagnostic，用来判断 latent sparse index 是否捕捉了 single-vector scorer 表达不出的结构。([arXiv][1])

## 9. Stage16：可选的 DF-aware unsupervised SAE，不要一开始就做

只有在 Stage-A-LT-token 标准复现失败时，才做 DF-aware unsupervised variants。不要用 qrel / CN-T2 训练，不要回到 retrieval hard-negative loss。

可选项：

```text
usage_balance_penalty:
  降低 dead atoms，但不强迫均匀分布。

saturated_head_penalty:
  抑制接近全 corpus 的 atoms，但允许自然 head。

doc_term_budget_regularizer:
  控制 pooled doc active terms，减少 postings。

batch_topk / jumprelu:
  只作为 architecture ablation。
```

论文报告没有发现 BatchTopK 或 JumpReLU 明显优于 Top-K SAE；所以这些不应成为第一优先级。([arXiv][1])

## 10. 最小可执行 run order

建议直接按这个顺序跑：

```text
Run 1:
  M160 b2, m200_v2_latest, M207b-1 step1
  sparse_dot vs latent_bm25_sqrt/raw/log1p
  no fusion, no gate
  output full gate report + atom DF stats

Run 2:
  same checkpoints
  add head_prune grid: 0.01%, 0.05%, 0.1%, 0.5%, 1%
  output head-prune quality curve

Run 3:
  top-rank regression atom audit
  focus on M207b-1 failed queries and M207a-7 lift-cancelled queries

Run 4:
  BM25 lexical fusion / RRF fusion
  train/dev tune only
  heldout final gate

Run 5:
  query/domain gated policy
  compare global LT vs gated LT vs sparse_dot fallback

Run 6:
  if fixed-score path passes noharm:
    promotion review for fixed-SAE score-policy

Run 7:
  if fixed-score path shows signal but ceiling remains below dense:
    start Stage-A-LT-token pretraining
```

## 11. Promotion criteria

### 11.1 Fixed-SAE latent-BM25 score-policy promotion candidate

A candidate can enter promotion review if:

```text
already_good@10/@20/@100 = 1.0
first_positive_top20/top100 = 1.0
adjudicated_strong_pseudo_retention = 1.0
CN-T0 entity_confusion promoted@10/@20 = 0
CN-T0 broad_topic_overlap promoted@10/@20 = 0

MRR@20 delta > 0
NDCG@10 delta > 0
MAP@100 delta >= 0
Recall@100 delta >= -epsilon

postings <= baseline budget
latency p95/p99 <= service budget
fallback_rate reported
```

### 11.2 M207b-1 step1 rescue criteria

M207b-1 step1 can only be reconsidered if:

```text
latent-BM25 direct scoring passes top-rank safety
demcap is not needed to cancel regression
raw R@100 lift is at least partially retained
CN-T0 stress does not worsen
postings / DF / active atoms are within budget
```

否则它仍然是 non-promotable diagnostic checkpoint。

### 11.3 Stage-A-LT-token candidate criteria

A new Stage-A candidate can enter Stage-B only if:

```text
BM25 over latent features > dot over same features on dev
Zipf/readiness stats are sane
head-prune 0.1%~1% is not catastrophic
postings budget is controllable after doc-term cap
local triad macro improves or matches current best sparse family
nfcorpus does not collapse under gated fallback
```

## 12. 明确暂停的路线

继续暂停：

```text
M207b-2 longer warm-start
CN-T2 direct SAE training
CN-T0 hard-margin training
new teacher distillation into SAE
global REPA / PPLX-R materialization
A2/A2-F Stage-A restart
ungated global latent-BM25 replacement
```

原因没有变：当前 blocker 不是“没有 signal”，而是“signal 与 top-rank safety / pseudo / CN-T0 风险没有稳定分离”。M202-M204 已经证明 fixed pool 内有大量可压缩 positives，Qwen/BGE 能把 SAE@1000 内 positives 压到 top20/top100，但 raw teacher margins 和 stronger teacher 都不能安全物化为训练行。

最终路线图可以压缩成一句话：

```text
先证明现有 atom 在 BM25-style collection-stat scorer 下是否可安全提升；
再决定是否从 token-level Latent Terms Stage-A 重训；
在此之前，不再推进 SAE mutation/writeback。
```

[1]: https://arxiv.org/html/2605.29384v1 "Latent Terms: Dense Retrievers Contain Trivially Extractable BM25-ready Zipfian Vocabularies"
