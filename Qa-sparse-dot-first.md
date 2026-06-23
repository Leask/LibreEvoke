# Qa sparse-dot-first 版完整计划

本版把 Qa 系列改成：

```text
Qa = Clean restart series
primary route = sparse-dot-first
secondary route = latent-BM25 / m310-compatible scorer
deployment route = BM25/fusion compatibility
```

核心变化：

```text
旧 Qa 计划：
  Qa1/Qa2 仍然偏 latent_bm25 / m310_latent_plus_sparse_dot

新 Qa 计划：
  Qa1/Qa2 以 sparse_dot(q_z, d_z) 为主训练 scorer
  reconstruction / AuxK / Multi-active 用于 SAE 本体健康
  latent_bm25 只做 secondary eval / compatibility / final comparison
```

理由很直接：OpenAI SAE 论文讨论的是 TopK SAE 本体，即从输入 activation 经过 TopK sparse latent 再 decoder 重构；它不是 latent-BM25，也没有 DF/IDF/BM25 这套 IR scoring 结构。论文明确把 TopK SAE 定义为只保留最大的 `k` 个 latents，训练 loss 是 reconstruction MSE，并指出这种方式可以直接控制 L0、避免 L1 shrinkage；同时还强调 dead latents、Multi-TopK、progressive code 和 feature quality metrics。

因此，Qa 的正确方向不是继续把 SAE atom 过早解释成 latent term，而是先确认它们能作为 **shared sparse coordinate basis** 工作：

```text
query -> q_z
doc   -> d_z
score = sparse_dot(q_z, d_z)
```

Q2 报告也说明，早期 SAE 路线本来就是 sparse coordinate 解释，核心 scorer 是 `sparse_dot(q_z, d_z)`；后来才引入 latent-BM25，把 SAE atom 当 latent term vocabulary。

---

# 1. 总体定位

## 1.1 Qa 不是什么

```text
Qa 不是 Q3 continuation。
Qa 不从 Q2 checkpoint 继续训。
Qa 不使用 M310B checkpoint init。
Qa 不做 M310B teacher distillation。
Qa 不把 M310B rank 当 label。
Qa 不以 latent-BM25 作为 Qa1/Qa2 主训练目标。
Qa 不让 BM25/fusion 进入主 CE。
```

## 1.2 Qa 是什么

```text
Qa = 从 0 重启的 sparse-dot-first SAE retrieval series

Qa0 = infra / data / eval manifest
Qa1 = from-zero Stage-A sparse dictionary training
Qa2 = strict sparse-dot Stage-B full-corpus training
Qa3 = sparse-dot focused repair + base recovery
Qa4 = final benchmark + latent-BM25 compatibility + deployment validation
```

旧系列映射：

| 新阶段 | 对应旧阶段           | 新主线                                              |
| --- | --------------- | ------------------------------------------------ |
| Qa0 | 无               | 冻结对照、重做数据、锁 eval                                 |
| Qa1 | 旧 Q1 / Stage-A  | 从 0 学 sparse latent basis                        |
| Qa2 | 旧 Q2 / Stage-B  | strict sparse-dot full-corpus training           |
| Qa3 | repair/recovery | FIQA coverage、SciFact top-rank、NFCorpus recovery |
| Qa4 | final gate      | sparse-dot primary + latent-BM25 compatibility   |

---

# 2. Scorer 层级重写

Qa 必须把 scorer 分层，避免再次混淆“SAE 本体”和“retrieval-specific latent term scorer”。

## 2.1 Level 0：SAE 本体健康

不做 q-d ranking，检查 sparse dictionary 是否健康：

```text
reconstruction_MSE
dense_score_recovery_corr
alive / dead latent ratio
query/doc active count
query/doc active overlap
density distribution
decoder norm / coherence
progressive active-k curve
atom ablation sparsity
```

这是最接近 OpenAI SAE 论文的层。论文关注 reconstruction-sparsity frontier、dead latents、feature quality、downstream effect sparsity，而不是 latent-BM25。

## 2.2 Level 1：canonical Qa retrieval scorer

Qa1/Qa2 主 scorer：

```text
score_sparse_dot(q, d) = dot(q_z, d_z)
```

训练 CE 默认使用：

```text
CE(row_norm_or_row_minmax(sparse_dot(q_z, d_z)))
```

这个 scorer 回答最核心的问题：

```text
query 和 document 是否在同一个 sparse latent coordinate system 中对齐？
```

如果 sparse-dot 不工作，latent-BM25 即使工作，也更可能是在 sparse atom 上套了一层 IR 权重，而不是 SAE 本体已经健康。

## 2.3 Level 1.5：decoder-aware reconstruction dot

新增 diagnostic scorer：

```text
q_hat = W_dec q_z
d_hat = W_dec d_z
score_recon_dot = dot(q_hat, d_hat)
```

用途：

```text
sparse_dot 好、recon_dot 差：
  sparse coordinate 有重叠，但 decoder geometry 不对

recon_dot 好、sparse_dot 差：
  latent basis 有 correlated atoms，简单 coordinate dot 不够

两者都差：
  Stage-A representation 失败
```

这个 scorer 不一定马上进入主训练，但必须进入 Qa1 health eval。

## 2.4 Level 2：latent-BM25 / m310-compatible scorer

降级为 secondary：

```text
latent_bm25 binary/raw/l0/b0
m310_latent_plus_sparse_dot
```

用途：

```text
M310B-compatible comparison
secondary eval
compatibility ablation
Qa4 final table
```

不用于：

```text
Qa1 primary training
Qa2 primary CE
early checkpoint promotion
```

## 2.5 Level 3：BM25/fusion deployment scorer

仅做 final compatibility：

```text
BM25 + sparse_dot fusion
BM25 + latent_bm25 fusion
M311 fusion
official sparse
TREC
stress
runtime/cost
```

review 已指出，当前训练代码主 CE 实际走 `final_bm25_sae_scores`，不是 strict SAE-only；必须补 `--primary-loss-score semantic`，让 loss 明确使用 `sae_scores` 而不是 `final_scores`。

---

# 3. Qa0：基础设施、数据重做、eval manifest

Qa0 不训练。

## 3.1 冻结 baseline

冻结：

```text
old M310B SAE-only
old Q1 / Q1-DATA references
old Q2 A1-anneal best
old Q2 B2 step6000
old Q2 B5 step1500
old Q2 B5 step2500
```

Q2 报告已经把 B5 step1500 定义为 M311-main quality profile，B2 step6000 定义为 safe/cost fallback，B5 step2500 定义为 official/TREC/oldpos diagnostic，并明确 Q2 不应继续 B5 longer continuation、soup、high-DF 正则、pseudo-pair repair、oldpos positive-only repair 或 mined-hard overlay。

## 3.2 冻结 eval/scorer/index manifest

必须冻结：

```text
embedding model
corpus snapshot
doc bank snapshot
DF / IDF snapshot
doc length snapshot
active-k config
sparse-dot scorer config
latent-BM25 scorer config
cached-gate launcher
official sparse launcher
TREC launcher
stress launcher
runtime/cost launcher
```

## 3.3 Eval manifest

Qa0 eval manifest 必须包含四套 scorer：

```text
primary:
  sparse_dot

diagnostic:
  reconstruction_dot

secondary:
  latent_bm25 binary/raw/l0/b0
  m310_latent_plus_sparse_dot

deployment:
  BM25 + SAE fusion
```

每个 scorer 都要跑：

```text
scifact
nfcorpus
fiqa
q64/d96
q96/d192 probe
```

指标：

```text
R@100
MRR@20
NDCG@10
MAP@100
first_positive_top20/top100
positive atom overlap
positive posting inclusion@100/@1000
postings touched
candidate docs opened proxy
```

review 也建议 eval manifest 同时包含 sparse_dot、latent_bm25、m310_plus_sparse，并把 positive atom overlap、first-positive、postings/cost 放进指标。

---

# 4. Qa0 数据重做

Qa 数据必须物理隔离：

```text
qa_train_root
qa_pair_root
qa_diagnostic_root
qa_eval_root
```

review 明确指出，当前 loader 只要 row 进入 train root，`labels` 就会进入 CE；它不会可靠识别 diagnostic-only，也不会判断 pair negative 是否 safe judged/adjudicated。因此 train/pair/diagnostic root 必须物理隔离。

## 4.1 qa_train_root

只放允许进入 CE denominator 的 rows。

允许：

```text
H160 clean rebuilt safe rows
official train/dev qrels
query-disjoint qrels-derived rows
FIQA coverage safe rows
SciFact qrels-backed rows
NFCorpus qrels-backed rows
graded high-relevance positives
```

禁止：

```text
unjudged blocker
LLM pseudo negative
oldpos diagnostic-only row
M310B high-rank unjudged candidate
candidate_k=2 pseudo-pair placeholder
old-only CE denominator
```

## 4.2 qa_pair_root

只放 explicit safe pair。

positive：

```text
qrel positive
graded high relevance
```

negative：

```text
judged nonrelevant
graded lower relevance
adjudicated hard negative
```

如果没有 safe negative：

```text
pair_root = empty
pair loss = 0
```

review 已指出，当前 blockers 多为 unjudged，不是 safe judged negatives；safe pair root 未通过审计前，pair loss 必须默认为 0。

## 4.3 qa_diagnostic_root

只用于 audit/eval，不进 CE，不进 pair loss：

```text
oldpos gap
M310B coverage candidates
Q2 sparse-dot false positives
Q2 sparse-dot misses
unjudged blockers
LLM pseudo candidates
high-DF suspicious rows
entity-confusion stress
broad-topic stress
CN-T0 stress
```

## 4.4 qa_eval_root

分三层：

```text
qa_dev_proxy_v1:
  query-disjoint
  domain-balanced
  可用于 recipe selection

qa_heldout_fullcorpus_proxy_v1:
  query-disjoint
  domain-balanced
  用于 gate reporting

qa_final_cached_gate_v1:
  只在 recipe / hyperparam / checkpoint selection 冻结后运行
```

如果某个 BEIR 数据集只有 test qrels：

```text
test qrels 只能 final/audit
不能进入 train CE
不能进入 pair root
不能参与 hyperparam selection
```

review 对 qrels leakage 的要求是：train 只用 official train/dev qrels 或 query-disjoint qrels-derived rows；final comparable cached gate 只能在所有 tuning 决策冻结后运行。

---

# 5. Qa1：from-zero sparse-dot Stage-A

Qa1 的任务不是冲分，而是从 0 训练一个健康 sparse dictionary。

## 5.1 Qa1 目标

```text
1. 建立 shared sparse coordinate basis。
2. query/doc active atoms 有重叠。
3. qrel positive 能进入 sparse-dot posting heap。
4. FIQA positive overlap 不再为 0。
5. active-k 在 encoder forward 生效。
6. sparse_dot / reconstruction_dot / latent_bm25 的差异可解释。
7. 产出可进入 Qa2 的 Stage-A init。
```

Q2 经验中，active-k annealing 是有效主线，H160 clean 是可靠基础，candidate metric 只能 smoke/debug；这些保留，但主 scorer 改成 sparse-dot-first。

## 5.2 Qa1 模型配置

```text
embedding_model = perplexity-ai/pplx-embed-v1-0.6B
d_model = 1024

n_features:
  primary = 16384
  capacity_probe = 32768
  optional_probe = 65536 only if 32768 clearly helps

dictionary:
  query/doc shared dictionary

activation:
  TopK positive activation
  nonnegative latent activations

active primary:
  q64/d96

active warm:
  q96/d192 -> q64/d96
  optional q128/d256 -> q64/d96

progressive probes:
  q32/d48
  q64/d96
  q96/d192
  q128/d256
```

OpenAI 论文说明 TopK 能直接设置 active latents 数量，但也指出 TopK 会对训练时的 `k` 有某种过拟合；Multi-TopK 通过多个 k 的 loss 组合能改善 progressive code，对你们的 q64/d96 与 q96/d192 分歧很相关。

## 5.3 Qa1 scorer

Qa1 primary：

```text
score_A_primary = sparse_dot(q_z, d_z)
```

训练时推荐用 row normalization 稳定 CE：

```text
score_for_CE = row_minmax(sparse_dot)
# or row_zscore / row_norm; 固定一种并写入 manifest
```

Qa1 diagnostic：

```text
score_A_recon = dot(W_dec q_z, W_dec d_z)
score_A_latent_bm25 = latent_bm25(q_z, d_z)
score_A_m310_plus = m310_latent_plus_sparse_dot
```

禁止：

```text
BM25 in Stage-A gradient
latent_bm25 as primary CE
m310_plus_sparse as primary CE
teacher-KL
dense-KL
old-only CE root
oldpos positive-only CE
unjudged mined-hard negatives
learned global fusion scale
```

## 5.4 Qa1 loss 设计

### Qa1-A0：pure SAE health baseline

目的：确认 dictionary 能不能健康工作。

```text
L =
  1.00 * reconstruction_MSE
+ γ    * AuxK_dead_latent_loss
```

建议：

```text
γ = 1/64 / 1/32
k_aux = 512
```

输出不直接 promotion，只作为 representation baseline。

### Qa1-A1：sparse-dot retrieval SAE

Qa1 主线。

```text
L =
  1.00 * CE(row_norm(sparse_dot))
+ β    * reconstruction_MSE
+ γ    * AuxK_dead_latent_loss
```

sweep：

```text
β = 0.01 / 0.03 / 0.10
γ = 0 / 1/64 / 1/32
```

默认：

```text
β = 0.03
γ = 1/32
```

### Qa1-A2：multi-active sparse-dot

目的：避免固定 q64/d96 过拟合。

```text
L =
  1.00  * CE_sparse_dot(q64/d96)
+ 0.125 * CE_sparse_dot(q96/d192)
+ 0.05  * CE_sparse_dot(q32/d48)
+ β     * reconstruction_MSE
+ γ     * AuxK
```

### Qa1-A3：decoder-aware sparse retrieval

诊断 decoder geometry 是否重要。

```text
L =
  1.00 * CE(row_norm(dot(W_dec q_z, W_dec d_z)))
+ β    * reconstruction_MSE
+ γ    * AuxK
```

如果 A3 明显优于 sparse_dot，说明 Qa2 需要考虑 decoder-aware scorer 或 decoder coherence 正则。

### Qa1-A4：capacity probe

触发条件：

```text
16k 下 q96/d192 有 coverage，但 q64/d96 coverage 弱
或
16k 下 dead/dense/overlap 指标显示容量不足
```

配置：

```text
n_features = 32768
recipe = best(A1/A2)
active = q64/d96 primary, q96/d192 probe
```

## 5.5 Qa1 训练矩阵

第一轮：

```text
Qa1-A0:
  16k, reconstruction + AuxK

Qa1-A1:
  16k, sparse_dot CE + reconstruction + AuxK

Qa1-A2:
  16k, multi-active sparse_dot CE

Qa1-A3:
  16k, decoder-dot CE diagnostic

steps:
  500 / 1000 / 1500 / 3000

lr:
  1e-4 / 5e-5 / 2e-5
  # 以当前代码实际 scale 校正
```

第二轮只扩 top 2：

```text
steps:
  3000 / 6000 / 9000

capacity:
  16k
  32k if Qa1-A4 triggered
```

## 5.6 Qa1 gate

Qa1 不要求超过 M310B，但必须证明 sparse-dot channel 健康。

### Gate Qa1-0：basic health

```text
active count 接近 q64/d96
dead latent ratio 不异常
decoder norm 不漂移
top1% atom live share 不极端
DF Gini 不极端恶化
```

### Gate Qa1-1：reconstruction / geometry

```text
normalized reconstruction_MSE improves vs random/A0 baseline
dense_score_recovery_corr improves
reconstruction_dot 不显著劣于 sparse_dot smoke
```

### Gate Qa1-2：posting coverage

```text
FIQA positive atom overlap > 0 on dev proxy
SciFact positive atom overlap > old Q2 A1
NFCorpus positive atom overlap not worse than old Q2 A1
positive_posting_inclusion@1000 improves
first_positive_top100 improves
```

### Gate Qa1-3：Stage-B readiness

```text
sparse_dot candidate smoke improves
sparse_dot cached-gate smoke方向一致
q64/d96 usable
q96/d192 gives interpretable coverage gain
no single-domain collapse
```

如果 Qa1 在 q64/d96 和 q96/d192 下都没有 FIQA positive overlap：

```text
不进入 Qa2。
回到 Qa1 representation:
  β/γ sweep
  multi-active
  32k capacity
  init / decoder norm audit
```

---

# 6. Qa2：strict sparse-dot Stage-B

Qa2 对应旧 Q2 Stage-B，但主 scorer 改为 sparse-dot。

## 6.1 Qa2 目标

```text
1. 把 Qa1 sparse dictionary 转成 full-corpus SAE-only retrieval。
2. 主 CE 只用 sparse_dot-based sae_scores。
3. BM25/fusion 不进主 CE。
4. latent_bm25 只做 secondary eval。
5. 在 scifact/nfcorpus/fiqa 上脱离 Q2 SAE-only collapse。
```

## 6.2 必须补代码开关

新增或确认：

```text
--primary-loss-score final|semantic
```

Qa2 默认：

```text
--primary-loss-score semantic
--sae-score-mode sparse_dot
```

含义：

```text
semantic:
  loss_single / loss_multi / row_pairwise 使用 sae_scores

final:
  使用 final_bm25_sae_scores，保留旧 Q2 行为，仅用于 ablation
```

Qa2 不允许：

```text
loss = CE(final_scores)
loss = CE(BM25 + SAE fusion)
```

review 已经指出，只设置 semantic scorer 不够；如果主 CE 仍然使用 `final_scores = final_bm25_sae_scores(...)`，BM25 仍可能替 SAE channel 承担主排序信号。

## 6.3 Qa2 数据 mix

```text
qa2_stageb_train_root_v1:

50% B0_base_h160_clean_rebuilt
20% B1_official_train_dev_qrels
10% B2_fiqa_coverage_safe
10% B3_scifact_toprank_safe_rows
5%  B4_nfcorpus_noharm
5%  domain-balanced misc safe rows
```

pair root：

```text
if qa_pair_root audited:
  enable pair loss
else:
  pair_loss = 0
```

## 6.4 Qa2 loss

默认：

```text
L =
  1.00 * CE_multi(row_norm(sparse_dot), qrel positives)
```

可选 safe pair：

```text
L =
  1.00 * CE_multi(row_norm(sparse_dot))
+ 0.01~0.05 * NDCG_aware_pair_loss(safe judged/adjudicated pairs)
```

禁止：

```text
latent_bm25 CE as primary
m310_plus_sparse CE as primary
teacher-KL
dense-KL
M310B rank distillation
old-only CE root
oldpos positive-only CE
pseudo-pair training
unjudged blocker negative
learned global fusion scale
```

## 6.5 Qa2 训练计划

### Qa2-B0：strict sparse-dot smoke

```text
init:
  best Qa1 checkpoint

loss:
  CE(sparse_dot)

active:
  q64/d96

lr:
  5e-7 / 1e-6 / 2e-6

steps:
  250 / 500 / 750
```

第一轮只跑：

```text
1 init
x 1 lr
x 250 / 500
```

如果不过 Gate Qa2-1，不扩展。

### Qa2-B1：clean sparse-dot main

```text
init:
  best Qa2-B0

steps:
  1500 / 3000 / 6000 / 9000

eval:
  every 250 until 1500
  every 500 after 1500
```

### Qa2-B2：multi-active sparse-dot continuation

只在 B1 有明确提升后跑：

```text
L =
  CE_sparse_dot(q64/d96)
+ 0.125 * CE_sparse_dot(q96/d192)
+ optional 0.05 * CE_sparse_dot(q32/d48)
```

### Qa2-B3：decoder-dot ablation

```text
--sae-score-mode reconstruction_dot
```

如果当前代码没有该 scorer，先做离线 eval，不进训练。

### Qa2-B4：latent-BM25 compatibility eval

只 eval，不作为 Qa2 promotion：

```text
latent_bm25 binary/raw/l0/b0
m310_latent_plus_sparse_dot
```

## 6.6 Qa2 gate

### Gate Qa2-1：sparse-dot channel coverage

```text
FIQA positive atom overlap > 0
FIQA sparse-dot posting candidate includes at least one qrel-positive
macro R@100 > old Q2 sparse-dot baseline by >= 2x
```

### Gate Qa2-2：sparse-dot ranking escape

```text
macro NDCG@10 >= 0.02
macro MAP@100 >= 0.01
first_positive_top100 improves in every domain
FIQA R@100 > 0
```

### Gate Qa2-3：escape Q2 collapse

```text
macro R@100   >= 0.20
macro MRR@20  >= 0.05
macro NDCG@10 >= 0.05
macro MAP@100 >= 0.02
```

### Gate Qa2-4：usable sparse-dot SAE

```text
macro R@100   >= 0.45
macro MRR@20  >= 0.20
macro NDCG@10 >= 0.20
macro MAP@100 >= 0.10
```

### Gate Qa2-5：M310B-compatible checkpoint readiness

不是 promotion，只是进入 Qa3/Qa4 的门槛：

```text
latent_bm25 secondary eval 不 catastrophic
m310_plus_sparse secondary eval 不 catastrophic
official sparse smoke 不 catastrophic
cost/concentration 不 extreme
```

---

# 7. Qa3：sparse-dot focused repair + recovery

Qa3 仍然 sparse-dot-first。latent-BM25 只在每个 repair 完成后 eval。

## 7.1 触发条件

必须满足：

```text
Gate Qa2-1 pass
Gate Qa2-2 pass
cached-gate sparse-dot improves
candidate smoke and cached-gate direction一致
FIQA 不再全 0
```

如果 FIQA 仍然为 0：

```text
不要进入 Qa3。
回到 Qa1:
  representation
  multi-active
  32k capacity
  decoder geometry
```

## 7.2 Qa3-R1：FIQA coverage repair

data mix：

```text
50% base H160 clean rebuilt
30% FIQA coverage safe rows
10% official train/dev qrels mix
10% safe pair root if audited, otherwise base rows
```

loss：

```text
CE(sparse_dot)
+ optional 0.01~0.03 safe pair loss
```

gate：

```text
FIQA R@100 > 0
FIQA MAP@100 > 0
FIQA positive posting inclusion improves
macro R@100 improves
NFCorpus not down > 20%
SciFact not down > 20%
```

## 7.3 Qa3-R2：SciFact top-rank repair

data mix：

```text
50% base H160 clean rebuilt
20% SciFact judged/adjudicated top-rank pairs
15% FIQA retained coverage rows
10% NFCorpus noharm rows
5%  TREC/stress safe judged rows if available
```

loss：

```text
CE(sparse_dot)
+ 0.03~0.05 NDCG-aware safe pair loss
```

gate：

```text
SciFact MRR@20 improves
SciFact NDCG@10 improves
SciFact R@100 not lower
FIQA remains nonzero
NFCorpus not down > 20%
```

## 7.4 Qa3-R3：NFCorpus / base recovery

data mix：

```text
70% base H160 clean rebuilt
15% NFCorpus noharm rows
10% FIQA retained rows
5%  SciFact retained rows
```

loss：

```text
CE(sparse_dot)
pair loss <= 0.01 or disabled
```

gate：

```text
macro does not regress
NFCorpus noharm pass
FIQA not back to 0
SciFact top-rank retained
high-DF / cost not extreme
```

M310B/RLT-Q1 的经验是 focused repair 后必须做 base recovery；top-rank 提升依赖 explicit pair preferences / graded evidence，无 safe negative 时不能用 pseudo pair 代替。

## 7.5 Qa3-over run

只有 R1/R2/R3 有效后，才做长训。

data mix：

```text
45% base H160 clean rebuilt
25% official train/dev qrels
10% FIQA coverage
10% SciFact top-rank
5%  NFCorpus noharm
5%  safe TREC/stress/oldpos-qrel-valid rows
```

steps：

```text
2000 / 4000 / 6000 / 9000
```

primary selection：

```text
sparse-dot macro NDCG@10
then sparse-dot MAP@100
then sparse-dot MRR@20
then sparse-dot R@100
```

hard filter：

```text
FIQA nonzero
no domain collapse
no benchmark leakage
official sparse not catastrophic
cost/concentration not extreme
```

---

# 8. Qa4：final benchmark 与 compatibility

Qa4 不再调 recipe。它只做最终评估。

## 8.1 Primary final：canonical sparse-dot SAE-only

```text
scifact
nfcorpus
fiqa
full available benchmark
TREC g0/g01
oldpos
stress
```

指标：

```text
R@100
MRR@20
NDCG@10
MAP@100
first_positive_top20/top100
positive posting inclusion
per-domain breakdown
per-bucket breakdown
```

## 8.2 Secondary final：M310B-compatible latent-BM25

必须报告，但不允许倒推改变 Qa1/Qa2 选择：

```text
latent_bm25 binary/raw/l0/b0
m310_latent_plus_sparse_dot
old M310B comparable cached-gate
```

这里要清楚区分两类结论：

```text
canonical conclusion:
  Qa sparse-dot SAE 是否已经形成独立 retrieval surface？

M310B-compatible conclusion:
  同一个 Qa checkpoint 在 latent-BM25/m310-compatible scorer 下是否超过 old M310B？
```

如果 sparse-dot 已过，但 latent-BM25 不过，不能说明 Qa 失败；它说明 Qa 学到的是 canonical sparse-coordinate surface，不一定适配 latent-term BM25 scorer。
如果 latent-BM25 过，但 sparse-dot 不过，不能 promotion；这意味着又回到了 Q2 的问题：latent-term scorer 可解释，但 SAE 本体不健康。

## 8.3 Deployment compatibility

最后才看：

```text
BM25 + sparse_dot fusion
BM25 + latent_bm25 fusion
M311
official sparse
TREC
oldpos
CN-T0 stress
entity-confusion stress
broad-topic stress
runtime p50/p95/p99
serialized index size
true candidate docs opened
postings touched
per-query active atom distribution
high-DF mass tail
head-atom contribution tail
```

Q2 报告也指出 stress gate 未完成，真实 latency、serialized index size、true candidate docs opened 等是 final deployment 前的缺口。

---

# 9. 目标值与 gate

## 9.1 Sparse-dot primary target

先建立 Qa 自己的 sparse-dot baseline：

```text
old Q2 sparse-dot baseline
old M310B sparse-dot baseline, if reproducible
Qa1 sparse-dot smoke
Qa2 sparse-dot cached-gate
```

最终 sparse-dot target：

```text
Qa sparse-dot > old Q2 sparse-dot by large margin
Qa sparse-dot reaches or exceeds old M310B sparse-dot, if old M310B sparse-dot run exists
```

## 9.2 M310B-compatible target

如果仍以你给出的 old M310B SAE-only 三域 macro 为 replacement target：

```text
old M310B target:
  R@100    = 0.668318
  MRR@20   = 0.593842
  NDCG@10  = 0.504637
  MAP@100  = 0.413769
```

Qa over-M310B target：

```text
R@100    >= 0.675000
MRR@20   >= 0.600000
NDCG@10  >= 0.510000
MAP@100  >= 0.420000
```

但这个 target 应该在 Qa4 的 `latent_bm25 / m310-compatible` table 里判断，不应驱动 Qa1/Qa2 的 early training scorer。

## 9.3 Promotion policy

Qa promotion 必须同时满足：

```text
1. sparse-dot primary gate pass
2. no domain collapse
3. no leakage
4. latent-BM25 compatibility not catastrophic
5. full benchmark table acceptable
6. stress/runtime/cost acceptable
```

candidate gate 仍只能 smoke/debug；Q2 和 review 都强调 candidate-surface 指标不能作为 promotion，因为它会和 full-corpus/official ranking 失配。

---

# 10. Stop / escalation 条件

## Stop 1：Qa1 representation 失败

```text
q64/d96 和 q96/d192 都没有 FIQA positive atom overlap。
```

动作：

```text
不进 Qa2。
回到 Qa1:
  reconstruction β sweep
  AuxK γ sweep
  Multi-active
  32k capacity
  decoder norm / coherence audit
```

## Stop 2：Qa2 sparse-dot 不动

```text
Qa2 750 steps 后 sparse-dot cached-gate macro 没有超过 old Q2 sparse-dot baseline 的 2x。
```

动作：

```text
不做 long training。
检查：
  --primary-loss-score 是否 semantic
  --sae-score-mode 是否 sparse_dot
  train/eval scorer parity
  root labels
  positive posting inclusion
```

## Stop 3：latent-BM25 升、sparse-dot 不升

```text
latent_bm25 secondary eval improves
sparse_dot primary eval does not improve
```

动作：

```text
不 promotion。
标记为 latent-term scorer effect，不是 Qa sparse-dot success。
```

## Stop 4：candidate smoke 升、cached-gate 不升

```text
candidate-surface metric improves
full-corpus cached-gate sparse-dot 不动
```

动作：

```text
不 promotion。
audit candidate overfit / root mismatch。
```

## Stop 5：safe pair root 为空

```text
safe judged/adjudicated negatives = 0
```

动作：

```text
pair loss disabled。
不使用 pseudo-pair 替代。
```

## Stop 6：high-DF / cost 异常

```text
sparse-dot 指标上升，但 top1% live share、DF Gini、postings/cost 极端恶化。
```

动作：

```text
不直接加 weak high-DF proxy。
先做 causal audit:
  atom ablation
  dynamic mask
  rerank nonhead
  DF-aware TopK pre-selection bias probe
```

Q2 已经证明，score-side sparse_dot IDF weighting 不能阻止 encoder hard presence，weak high-DF proxy 也不对齐 hard DF 且梯度接近 0；所以 Qa 不应一开始就把 high-DF 正则作为主路线。

---

# 11. 最小执行顺序

不要一开始铺大矩阵。按下面执行：

```text
Qa0.1
  freeze old M310B / Q2 baselines / eval manifest

Qa0.2
  implement strict primary loss:
    --primary-loss-score semantic
    --sae-score-mode sparse_dot

Qa0.3
  build qa roots:
    qa_train_root
    qa_pair_root
    qa_diagnostic_root
    qa_dev_proxy
    qa_heldout_proxy
    qa_final_cached_gate

Qa0.4
  run Q2 sparse-dot autopsy:
    B5 step1500
    B2 step6000
    B5 step2500
    old M310B reference if available

Qa1.1
  from-zero A0:
    reconstruction + AuxK

Qa1.2
  from-zero A1:
    sparse_dot CE + reconstruction + AuxK

Qa1.3
  from-zero A2:
    multi-active sparse_dot

Qa1.4
  choose best Qa1 by:
    health + sparse-dot coverage + positive posting inclusion

Qa2.1
  strict sparse-dot smoke:
    250 / 500 / 750 steps

Qa2.2
  sparse-dot clean Stage-B:
    1500 / 3000 / 6000 / 9000

Qa3.1
  FIQA coverage repair

Qa3.2
  SciFact top-rank repair

Qa3.3
  NFCorpus/base recovery

Qa3.4
  sparse-dot over run

Qa4.1
  primary sparse-dot final benchmark

Qa4.2
  latent-BM25 / m310-compatible final benchmark

Qa4.3
  fusion / stress / runtime / cost compatibility
```

---

# 12. 对上一版 Qa 的关键修改

| 项目                 | 上一版 Qa                        | sparse-dot-first Qa                                       |
| ------------------ | ----------------------------- | --------------------------------------------------------- |
| Qa1 primary scorer | latent_m310 / m310_plus 倾向    | `sparse_dot(q_z,d_z)`                                     |
| Qa2 primary CE     | latent_bm25 默认                | `--sae-score-mode sparse_dot`                             |
| latent-BM25        | early training scorer         | secondary compatibility scorer                            |
| BM25/fusion        | secondary，但容易混入 final_scores  | 明确不进主 CE                                                  |
| reconstruction     | health branch                 | health + sparse-dot auxiliary                             |
| decoder geometry   | 未突出                           | 新增 `reconstruction_dot` diagnostic                        |
| Multi-active       | probe                         | Qa1/Qa2 正式 arm                                            |
| high-DF            | monitor                       | monitor + causal audit，不先正则                               |
| M310B target       | primary gate 容易驱动 latent-BM25 | Qa4 compatibility gate，不驱动 Qa1/Qa2                        |
| promotion          | SAE-only 但 scorer 不够分层        | sparse-dot primary + latent-BM25 secondary + fusion final |

---

# 13. 最终结论

新版 Qa 应写成：

```text
Qa 是 sparse-dot-first clean restart series。

Qa1:
  从 0 学健康 sparse dictionary。
  primary = sparse_dot CE + reconstruction/AuxK/Multi-active。
  latent-BM25 只 eval。

Qa2:
  strict sparse-dot Stage-B。
  primary loss = CE(sparse_dot)。
  BM25/fusion 不进主 CE。

Qa3:
  sparse-dot focused repair。
  FIQA coverage -> SciFact top-rank -> NFCorpus/base recovery。

Qa4:
  final benchmark。
  先看 canonical sparse-dot SAE-only。
  再看 latent-BM25 / m310-compatible 是否超过 old M310B。
  最后看 fusion / stress / runtime / cost。
```

这样可以避免 Q1/Q2 的主要偏差：过早把 SAE atom 当 latent term vocabulary，用 latent-BM25/fusion 掩盖了 sparse channel 本身是否健康。Qa 的首要问题应重新变成：

```text
q_z 和 d_z 是否在同一个 sparse feature space 中形成可检索的 posting surface？
```

只有这个问题先解决，latent-BM25 才值得作为后续兼容 scorer。

