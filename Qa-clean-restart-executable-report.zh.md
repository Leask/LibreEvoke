# Qa 系列从零训练可执行报告

**日期**：2026-06-23  
**项目**：H-向量搜索 / RLT-SAE retrieval  
**报告类型**：实验重启计划与执行规范  
**新系列命名**：`Qa`  
**核心目标**：从 0 重新训练一个 SAE retrieval 系列，在 SAE-only benchmark 上超过 old M310B，同时避免 Q1/Q2 已经暴露的训练、数据和评估问题。

---

## 0. 执行摘要

当前结论是：**不继续把 Q2 B5/B2 作为主路线做 continuation，而是开一个独立的 Qa clean restart 系列。**

Qa 不叫 Q3，目的是避免它被理解为 Q1/Q2/Q3 的自然延续。Qa 是一个重新设计的新实验族：

```text
Qa0 = infrastructure / data / eval freeze，不训练
Qa1 = from-zero Stage-A，对标旧 Q1 / RLT-Q1 Stage-A
Qa2 = strict SAE-only Stage-B，对标旧 Q2 Stage-B
Qa3 = focused repair + base recovery，目标追 old M310B SAE-only
Qa4 = final benchmark / compatibility / deployment validation
```

Qa 的核心边界：

```text
1. 不使用 Q2 checkpoint 初始化。
2. 不使用 M310B checkpoint 初始化。
3. 不把 M310B 当 teacher，不做 M310B rank distillation。
4. M310B 只作为 benchmark target、coverage map、scorer/profile 经验来源。
5. primary target 是 SAE-only，不是 M311/fusion。
6. BM25/fusion 不进入 primary CE。
7. train / pair / diagnostic / eval roots 必须物理隔离。
8. final benchmark queries / qrels 不进入 train 或 pair root。
```

Qa 的最终目标：

```text
old M310B SAE-only 三域 macro:
  R@100    = 0.668318
  MRR@20   = 0.593842
  NDCG@10  = 0.504637
  MAP@100  = 0.413769

Qa over-M310B target:
  R@100    >= 0.675000
  MRR@20   >= 0.600000
  NDCG@10  >= 0.510000
  MAP@100  >= 0.420000
```

三域目标是 **primary research target**。最终 promotion 还需要 full available benchmark SAE-only table、M311/fusion compatibility、official sparse、TREC、oldpos、stress、runtime/cost、noharm 一起通过。

---

## 1. 背景

本项目目标是把 1024 维 dense embedding 中可用于检索的语义结构压缩成可倒排索引的 sparse latent atoms，在低成本、可解释的前提下接近或超过 dense / BM25+dense 检索质量。

旧路线已经形成几条经验：

```text
simple-c6:
  简单 Stage-B objective 比复杂多目标更稳定。

Q1-DATA:
  补数据有效，但必须 source-balanced、query-split、candidate-source 与 hard-negative-source 分离。
  H160 clean root + indexed doc bank 是真正可转化的数据基础。

RLT-Q1:
  q64/d96 active profile、m310-style scorer、focused repair + base recovery、NDCG-aware explicit pair loss有价值。
  candidate gate 不能作为 promotion gate。

Q2:
  A1-anneal 是 Stage-A 最佳。
  B5 step1500 是 M311-main quality profile。
  B2 step6000 是 safe/cost fallback。
  B5 step2500 是 official/TREC/oldpos diagnostic。
```

但 Q2 的 SAE-only 结果与 old M310B 存在数量级差距，并且 Q2 的主优势来自 M311/fusion，而不是 SAE-only posting surface。Q2 报告已经给出冻结建议：当前不应继续 B5 longer continuation、soup grid、high-DF 正则、pseudo-pair repair、oldpos positive-only repair 或 mined-hard overlay；Q2 的正确交付形态是 B5 quality、B2 safe/cost、B5 step2500 diagnostic 三个 profile，而不是单一无条件 checkpoint。

---

## 2. OpenAI SAE 论文对本项目的启发

参考论文：**Leo Gao et al., “Scaling and evaluating sparse autoencoders”, OpenAI, 2024**。

该论文研究的是 language model activations 上的 interpretability SAE，不是 retrieval SAE。它不能直接给出检索训练 recipe，但对 **Stage-A / dictionary geometry / sparse channel health / active budget / scaling / dead latents** 很有参考价值。

### 2.1 TopK 的意义

论文使用 k-sparse / TopK autoencoder，直接控制 active latents 数量。TopK 的训练损失不需要 L1 penalty，避免了 L1 shrinkage，并能直接设定 L0。这与我们使用 `q64/d96`、`q96/d192 -> q64/d96` active profile 的方向一致。

对 Qa 的含义：

```text
1. 继续坚持 TopK / fixed active profile。
2. active-k 必须在 encoder forward 阶段生效。
3. 不允许只在 eval/scorer 阶段截断 active atoms。
4. Qa1 必须记录 progressive active-k curve，而不是只看 q64/d96 单点。
```

### 2.2 dead latents 和 AuxK

论文强调 dead latents 是大规模 SAE 的训练难点，并使用 tied encoder/decoder init 与 AuxK auxiliary loss 来降低 dead latent。AuxK 的形式是让 dead latents 去解释主模型 reconstruction error，典型系数约为 `1/32`，典型 `k_aux` 可取接近 `d_model/2`。

对 Qa 的含义：

```text
1. Qa1 不能只看 retrieval smoke metric。
2. Qa1 必须加入 alive/dead latent audit。
3. 如果 FIQA positive overlap 长期为 0，应优先怀疑 representation/channel，而不是直接做 Stage-B continuation。
4. Qa1 可以设置 health-augmented arm：CE + small reconstruction + AuxK。
```

### 2.3 feature quality 不等于 reconstruction

论文明确指出，SAE 的最终目标不是 reconstruction/sparsity frontier 本身，而是找到对应用有用的 features；它引入了 feature recovery、explainability、downstream effect sparsity 等质量指标。

对 Qa 的含义：

```text
1. Qa1 需要 SAE health metrics。
2. Qa2 需要 strict SAE-only full-corpus cached gate。
3. candidate-surface smoke 只能 debug，不能 promotion。
4. Qa4 必须看 atom ablation effect sparsity、positive posting inclusion、first-positive rank。
```

### 2.4 Multi-TopK / dynamic active budget

论文指出，单一 TopK 训练会对训练时的 k 产生过拟合；Multi-TopK 通过多个 k 的 loss 组合，可以改善不同 test-time sparsity 下的 progressive code。论文还讨论了 test-time JumpReLU / threshold，让每个样本的 active latent 数量可变。

对 Qa 的含义：

```text
Qa1 Multi-active arm:
  L = CE(q64/d96)
    + 0.125 * CE(q96/d192)
    + 0.05  * CE(q32/d48)

Qa evaluation active profiles:
  q32/d48
  q64/d96
  q96/d192
  q128/d256

Qa4 dynamic active probe:
  threshold activation with average q64/d96 budget and max cap q128/d192。
```

### 2.5 scaling / width probe

论文的 scaling 结论提示：更宽的 autoencoder 通常能恢复更多 feature；虽然我们不是在 LM residual stream 上做 interpretability，但 retrieval posting surface 也可能受 dictionary width 限制。

对 Qa 的含义：

```text
primary width:
  16k latent atoms

capacity probe:
  32k latent atoms

optional:
  64k only if 32k shows clear FIQA positive-overlap gain
```

---

## 3. 已学习到的教训

### 3.1 可保留经验

```text
1. 简单主目标仍然最稳。
   Stage-B 主线优先 clean CE + fixed score。

2. 从零 Stage-A 需要 active-k annealing。
   q96/d192 -> q64/d96 是合理基础。

3. m310-style scorer 必须前置到训练。
   binary doc tf、raw query、l0 length、b=0.0 是核心 scorer 形态。

4. H160 clean root 仍是可靠 Stage-B base。
   它应被重建并 query-disjoint 化，而不是直接混入所有 repair rows。

5. candidate metric 只能 smoke/debug。
   promotion 必须看 cached-gate SAE-only、full-corpus、official、TREC、stress、cost。

6. focused repair 后必须 base recovery。
   FIQA/SciFact repair 如果不做 recovery，容易变成单域专项模型。

7. oldpos 是真实 diagnostic bucket。
   但 oldpos positive-only CE 不稳定，不能作为 Stage-A 主训练数据。

8. high-DF 是风险特征，不是直接压制目标。
   只有因果 audit 证明 high-DF 导致质量/cost/stress failure，才启动训练期正则。
```

### 3.2 明确停止的旧路线

```text
A2 old-only CE root:
  停止。denominator 几乎全 unjudged，会造成错误负梯度。

A2 oldpos positive-only injection:
  不作为主线。短程有效，但 high-DF 扩散且 recovery 不保留。

B8 score-side sparse_dot IDF:
  停止。不能影响 encoder hard presence。

B9 weak high-DF proxy:
  停止。soft proxy 不对齐 hard DF，梯度接近 0。

B16 pseudo-pair repair:
  不 promotion。plumbing pass 但 quality no-improvement。

B5 longer continuation:
  不继续作为主路线。

mined-hard / unjudged FP overlay:
  不进入主线。
```

---

## 4. 为什么要重新开始

Qa 不是为了否定 Q2，而是为了避免在错误前提上继续投入训练预算。

当前 Q2 的核心问题：

```text
1. SAE-only 与 old M310B 差距是数量级级别。
2. FIQA SAE-only 仍为 0。
3. 当前 Stage-B 主 CE 实际走 final_bm25_sae_scores，不是 strict SAE-only CE。
4. 当前 safe judged/adjudicated pair root 不存在。
5. diagnostic-only rows 如果混入 train root，会被 CE 当成 denominator。
6. official/test qrels 直接进 train 会导致 benchmark leakage。
7. Q2 没有充分的 SAE 本体健康指标：alive/dead、q/d overlap、positive posting inclusion、progressive k、reconstruction proxy、ablation sparsity。
```

因此，继续 Q2 B5/B2 continuation 的风险是：再得到一个 **fusion/M311 可解释、SAE-only 仍接近 0** 的 checkpoint。

Qa 的判断是：

```text
如果目标是超过 old M310B SAE-only，必须从 Stage-A 重建 sparse channel。
```

---

## 5. Qa 系列原则

### 5.1 目标

```text
Primary research target:
  scifact / nfcorpus / fiqa SAE-only cached-gate macro over old M310B

Final promotion target:
  full available benchmark SAE-only table
  + M311/fusion compatibility
  + official sparse
  + TREC g0/g01
  + oldpos diagnostic
  + stress pack
  + runtime/cost
  + noharm
```

### 5.2 禁止项

```text
M310B checkpoint init
M310B teacher-KL
M310B rank distillation
Q2 checkpoint init as Qa mainline
BM25/fusion in primary CE
old-only ordinary CE root
oldpos positive-only CE
unjudged blocker as negative
LLM pseudo negative as official negative
candidate_k=2 pseudo-pair root as training root
candidate-surface metric as promotion gate
```

### 5.3 允许项

```text
M310B as benchmark target
M310B as coverage map
M310B scorer/profile lessons
M310B official roots as candidate discovery source, not label source
H160 clean rebuilt as base CE root
safe judged/adjudicated pair loss if pair root passes audit
small reconstruction/AuxK in Qa1 representation recovery arms
Multi-active / capacity probe in Qa1
```

---

## 6. Qa0：基础设施、冻结与数据重做

Qa0 不训练。Qa0 的任务是让 Qa1/Qa2 从一开始就可比、可复现、无 leakage、无 unsafe negatives。

### 6.1 冻结 baseline

```text
old M310B SAE-only
old Q1 / Q1-DATA references
old Q2 A1-anneal best
old Q2 B2 step6000
old Q2 B5 step1500
old Q2 B5 step2500
```

冻结配置：

```text
embedding model
corpus snapshot
doc bank snapshot
DF / IDF snapshot
doc length snapshot
scorer config
active-k config
cached-gate launcher
official sparse launcher
TREC launcher
oldpos launcher
cost/stress launcher
```

输出：

```text
qa0_frozen_baseline_manifest_v1.yaml
qa0_eval_manifest_v1.yaml
qa0_scorer_manifest_v1.yaml
qa0_active_profile_manifest_v1.yaml
qa0_corpus_docbank_manifest_v1.yaml
```

### 6.2 数据 root 物理隔离

Qa 必须重做四类 root：

```text
qa_train_root
qa_pair_root
qa_diagnostic_root
qa_eval_root
```

#### 6.2.1 train root

只放可进入 CE denominator 的 rows。

允许：

```text
qrel positive
graded high relevance positive
official train/dev qrels
query-disjoint qrels-derived rows
H160 clean safe rows
FIQA coverage safe rows
SciFact qrels-backed rows
NFCorpus qrels-backed rows
```

禁止：

```text
unjudged blocker
LLM pseudo negative
oldpos diagnostic-only row
M310B high-rank unjudged candidate
candidate_k=2 pseudo pair placeholder
old-only CE denominator
```

#### 6.2.2 pair root

只放 explicit safe pairs。

```text
positive:
  qrel positive
  graded high relevance

negative:
  judged nonrelevant
  graded lower relevance
  adjudicated hard negative
```

如果没有 safe negatives：

```text
qa_pair_root = empty
pair_loss = 0
```

#### 6.2.3 diagnostic root

只用于 audit/eval，不进入 CE，不进入 pair loss。

```text
oldpos gap
M310B coverage candidates
Q2 false positives
Q2 SAE misses
unjudged blockers
LLM pseudo candidates
high-DF suspicious rows
entity-confusion stress
broad-topic stress
CN-T0 stress
```

#### 6.2.4 eval root

```text
qa_dev_proxy_v1:
  query-disjoint
  domain-balanced
  可用于 recipe selection

qa_heldout_fullcorpus_proxy_v1:
  query-disjoint
  domain-balanced
  gate reporting only

qa_final_cached_gate_v1:
  recipe/hparam/selection freeze 后才运行
```

### 6.3 qrels leakage 规则

```text
train:
  official train/dev qrels where available
  query-disjoint qrels-derived rows
  adjudicated pairs from non-final benchmark queries

dev:
  query-disjoint
  domain-balanced

heldout:
  query-disjoint
  domain-balanced
  不参与反复调参

final:
  old M310B comparable cached-gate
  仅在 recipe / hyperparam / checkpoint selection 冻结后运行
```

如果某个 BEIR 数据集只有 test qrels：

```text
test qrels 只能 final/audit
不能进 train CE
不能进 pair root
不能参与 hyperparam selection
```

### 6.4 数据 bucket

```text
B0_base_h160_clean_rebuilt
B1_official_train_dev_qrels
B2_fiqa_coverage
B3_scifact_toprank
B4_nfcorpus_noharm
B5_trec_risk
B6_oldpos_diagnostic
B7_m310b_coverage_map
B8_stress_entity_confusion
B9_stress_broad_topic
B10_stress_cn_t0
B11_high_df_diagnostic
```

默认使用规则：

| bucket | 进 CE | 进 pair | 作用 |
|---|---:|---:|---|
| B0 H160 clean rebuilt | yes | no | base retrieval surface |
| B1 official train/dev qrels | yes | conditional | 主监督 |
| B2 FIQA coverage | yes | conditional | 修 coverage |
| B3 SciFact top-rank | yes | yes, if safe | 修 MRR/NDCG |
| B4 NFCorpus noharm | yes | conditional | 防退化 |
| B5 TREC risk | usually no | yes, if safe | heldout risk |
| B6 oldpos | no by default | no | diagnostic |
| B7 M310B coverage map | no by default | no | candidate discovery |
| B8-B10 stress | no by default | conditional | deployment risk |
| B11 high-DF | no by default | no | density audit |

### 6.5 root manifest 字段

每个 root 必须写 manifest：

```yaml
root_id:
source_domain:
split:
query_ids_hash:
doc_bank_version:
embedding_version:
candidate_sources:
label_sources:
qrel_version:
negative_policy:
safe_negative_count:
unjudged_candidate_ratio:
diagnostic_only_count:
final_test_overlap_count:
```

Qa0 gate：

```text
final_test_overlap_count = 0 for train/pair roots
diagnostic_only_count = 0 for train_root
safe_negative_count > 0 before enabling pair loss
old M310B baseline reproducible
old Q2 B2/B5 SAE-only collapse reproducible
cached-gate launcher reproducible
```

---

## 7. Qa1：from-zero Stage-A

Qa1 对标旧 Q1/RLT-Q1 Stage-A，但不是复刻旧 Q1。Qa1 的目标是从 0 训练出健康的 SAE dictionary / posting surface。

### 7.1 Qa1 目标

```text
1. 训练出可用 sparse latent basis。
2. q/d active atoms 有足够 overlap。
3. qrel positive 能进入 SAE posting heap。
4. FIQA 不再是全 0 coverage。
5. active-k 在 encoder forward 生效。
6. Stage-A checkpoint 能进入 Qa2 strict SAE-only Stage-B。
```

### 7.2 模型配置

```text
embedding_model = perplexity-ai/pplx-embed-v1-0.6B
d_model = 1024
n_features_primary = 16384
n_features_capacity_probe = 32768
n_features_optional_probe = 65536 only if 32768 helps
query_doc_dictionary = shared
activation = TopK positive activation
```

Init variants：

```text
qa1_init_random_normed_v1
qa1_init_tied_encoder_decoder_v1
qa1_init_decoder_unitnorm_v1
```

Decoder / encoder audit：

```text
W_dec column norm
W_enc / W_dec^T alignment
query/doc norm distribution
bpre / input centering stability
EMA vs raw checkpoint
```

### 7.3 Active profiles

```text
primary:
  q64 / d96

warm:
  q96 / d192
  or q128 / d256

probes:
  q32 / d48
  q64 / d96
  q96 / d192
  q128 / d256
```

### 7.4 Scorer 配置

Qa1 不让 BM25 进入梯度。

```text
latent_m310:
  doc_tf = binary
  query_transform = raw
  length_mode = l0
  b = 0.0
  hard_df_cap = none in primary training
```

Stage-A score variants：

```text
score_A0 = sparse_dot only
score_A1 = latent_m310 only
score_A2 = row_norm(latent_m310) + 0.5 * row_norm(sparse_dot)
```

默认：

```text
score_A = score_A2
```

禁止：

```text
BM25 in Stage-A gradient
learned global fusion scale
teacher-KL
dense-KL
old-only CE root
oldpos positive-only CE
unjudged mined-hard negatives
```

### 7.5 Loss arms

#### Qa1-A0：旧 A1 可比复现

```text
init = from scratch
loss = CE(score_A)
active = q96/d192 -> q64/d96
n_features = 16k
```

作用：建立可比 baseline，但新增 health metrics。

#### Qa1-A1：health-augmented Stage-A

```text
L = 1.00 * CE(score_A)
  + β * reconstruction_MSE
  + γ * AuxK_dead_latent_loss

β = 0.01 / 0.03 / 0.10
γ = 1/64 / 1/32
k_aux = 512
```

作用：修 dictionary geometry、降低 dead latents、提高 q/d overlap。

#### Qa1-A2：Multi-active Stage-A

```text
L = 1.00 * CE(q64/d96)
  + 0.125 * CE(q96/d192)
  + 0.05  * CE(q32/d48)
```

作用：降低对单一 active budget 的过拟合，观察 FIQA 是否只在大 active budget 下恢复。

#### Qa1-A3：capacity probe

```text
n_features = 32k
active = q64/d96 primary, q96/d192 probe
loss = best of A1/A2
```

触发条件：

```text
16k 下 q96/d192 有 coverage，但 q64/d96 coverage 弱
or 16k 下 dead/dense/overlap 指标显示容量不足
```

### 7.6 Training schedule

第一轮小矩阵：

```text
Qa1-A0:
  16k, CE only, q96/d192 -> q64/d96

Qa1-A1:
  16k, CE + reconstruction 0.03 + AuxK 1/32

Qa1-A2:
  16k, Multi-active CE

steps:
  500 / 1000 / 1500 / 3000

lr:
  1e-4 / 5e-5 / 2e-5
  # 最终按现有代码实际 scale 调整
```

第二轮只扩展 top 2 recipe：

```text
steps:
  3000 / 6000 / 9000

capacity:
  16k
  32k smoke if needed
```

### 7.7 Qa1 health eval

每个 checkpoint 都跑：

```text
alive_latent_ratio
dead_latent_ratio
query_alive_count
doc_alive_count
query_doc_alive_overlap
doc_density_histogram
query_density_histogram
top1_percent_live_share
DF_Gini
domain_entropy_per_atom
normalized_reconstruction_MSE
q_reconstruction_MSE
d_reconstruction_MSE
corr(q·d, q_hat·d_hat)
qrel_positive_atom_overlap
positive_overlap_zero_rate
positive_posting_inclusion@100/@1000
first_positive_top20/top100
progressive_k_curve
high_DF_contribution
atom_ablation_delta_R/MRR/NDCG/MAP
```

### 7.8 Qa1 gates

```text
Gate Qa1-0 reproducibility:
  old Q2 A1 baseline reproducible
  old Q2 B2/B5 SAE-only collapse reproducible
  old M310B cached-gate baseline reproducible

Gate Qa1-1 SAE health:
  dead latent ratio not abnormal
  query/doc active count close to target active-k
  decoder norm not drifting
  top1% atom live share not extreme
  DF Gini not extremely worse

Gate Qa1-2 posting coverage:
  FIQA positive atom overlap > 0 on dev proxy
  SciFact positive atom overlap > old Q2 A1
  NFCorpus positive atom overlap not worse than old Q2 A1
  positive_posting_inclusion@1000 improves

Gate Qa1-3 Stage-B readiness:
  SAE-only candidate smoke improves over old Q2 A1
  cached-gate smoke direction agrees with candidate smoke
  q64/d96 usable
  q96/d192 gives interpretable coverage gain
  no single-domain collapse
```

Only if Gate Qa1-3 passes, proceed to Qa2.

---

## 8. Qa2：strict SAE-only Stage-B

Qa2 对标旧 Q2 Stage-B，但目标从 M311/fusion-first 改成 SAE-only-first。

### 8.1 必须补的代码开关

新增：

```text
--primary-loss-score final|semantic
```

语义：

```text
final:
  CE 使用 final_scores，旧 Q2 行为

semantic:
  CE 使用 sae_scores，Qa2 strict SAE-only 行为
```

Qa2 默认：

```text
--primary-loss-score semantic
--sae-score-mode latent_bm25
--latent-bm25-tf-transform binary
--latent-bm25-query-transform raw
--latent-bm25-length-mode l0
--latent-bm25-b 0.0
```

备选 scorer：

```text
--primary-loss-score semantic
--sae-score-mode m310_latent_plus_sparse_dot
--m310-latent-score-weight 1.0
--m310-sparse-dot-weight 0.1 / 0.25
```

BM25 只允许用于：

```text
candidate discovery
secondary eval
runtime/fusion compatibility
```

BM25 不进入：

```text
primary CE
pair loss
primary checkpoint selection
```

### 8.2 Qa2 data mix

```text
qa2_stageb_train_root_v1:
  50% B0_base_h160_clean_rebuilt
  20% B1_official_train_dev_qrels
  10% B2_fiqa_coverage
  10% B3_scifact_toprank_safe_rows
  5%  B4_nfcorpus_noharm
  5%  domain-balanced misc safe rows
```

如果 pair root 未审计通过：

```text
pair loss = 0
```

如果 pair root 通过：

```text
pair_root = separate sampler
pair_loss_weight = 0.01 / 0.03 / 0.05
```

### 8.3 Qa2 loss

基础：

```text
L = CE_multi(sae_scores, qrel positives)
```

可选 safe pair：

```text
L = CE_multi(sae_scores)
  + 0.01~0.05 * NDCG_aware_pair_loss(safe pairs)
```

禁止：

```text
teacher-KL
dense-KL
M310B rank distillation
old-only CE root
oldpos positive-only CE
pseudo-pair training
unjudged blocker negative
mined-hard unjudged negative
learned global fusion scale
```

### 8.4 Qa2 training schedule

#### Qa2-B0：strict SAE-only smoke

```text
init:
  best Qa1 checkpoint

data:
  qa2_stageb_train_root_v1

loss:
  CE(sae_scores)

active:
  q64/d96

lr:
  5e-7 / 1e-6 / 2e-6

steps:
  250 / 500 / 750
```

第一轮只跑：

```text
1 init x 1 scorer x 1 lr x 250/500 steps
```

如果没有过 Gate Qa2-1，不扩展矩阵。

#### Qa2-B1：clean main

```text
init:
  best Qa2-B0

steps:
  1500 / 3000 / 6000 / 9000

eval:
  every 250 until 1500
  every 500 after 1500
```

#### Qa2-B2：scorer sweep

只在 B1 有明确提升后跑：

```text
latent_bm25
m310_latent_plus_sparse_dot w=0.1
m310_latent_plus_sparse_dot w=0.25
```

#### Qa2-B3：active profile sweep

只作为 diagnostic：

```text
q64/d96 primary
q96/d192 coverage probe
q32/d48 compact probe
q128/d256 capacity probe
```

### 8.5 Qa2 gates

```text
Gate Qa2-1 channel coverage:
  FIQA positive atom overlap > 0
  FIQA SAE posting candidate includes at least one qrel-positive
  macro R@100 > old Q2 best by >= 2x

Gate Qa2-2 ranking escape:
  macro NDCG@10 >= 0.02
  macro MAP@100 >= 0.01
  first_positive_top100 improves in every domain
  FIQA R@100 > 0

Gate Qa2-3 escape Q2 collapse:
  macro R@100   >= 0.20
  macro MRR@20  >= 0.05
  macro NDCG@10 >= 0.05
  macro MAP@100 >= 0.02

Gate Qa2-4 usable SAE:
  macro R@100   >= 0.45
  macro MRR@20  >= 0.20
  macro NDCG@10 >= 0.20
  macro MAP@100 >= 0.10

Gate Qa2-5 M310B 80%:
  R@100    >= 0.534654
  MRR@20   >= 0.475074
  NDCG@10  >= 0.403710
  MAP@100  >= 0.331015
```

---

## 9. Qa3：focused repair + base recovery

Qa3 只在 Qa2 证明 SAE channel 已恢复后启动。

### 9.1 触发条件

```text
Gate Qa2-1 pass
Gate Qa2-2 pass
cached-gate SAE-only improves
candidate smoke and cached-gate direction agree
FIQA not zero
```

如果 Qa2 仍 FIQA 为 0：

```text
不要进入 Qa3。
回到 Qa1 representation / active / capacity probe。
```

### 9.2 Qa3-R1：FIQA coverage repair

```text
data mix:
  50% base H160 clean rebuilt
  30% FIQA coverage safe rows
  10% official train/dev qrels mix
  10% safe pair root if audited, otherwise base rows

loss:
  CE(sae_scores)
  + optional 0.01~0.03 safe pair loss

steps:
  250 / 500 / 750 / 1000

gate:
  FIQA R@100 > 0
  FIQA MAP@100 > 0
  FIQA positive posting inclusion improves
  macro R@100 improves
  NFCorpus not down > 20%
  SciFact not down > 20%
```

### 9.3 Qa3-R2：SciFact top-rank repair

```text
data mix:
  50% base H160 clean rebuilt
  20% SciFact judged/adjudicated top-rank pairs
  15% FIQA retained coverage rows
  10% NFCorpus noharm rows
  5%  TREC/stress safe judged rows if available

loss:
  CE(sae_scores)
  + 0.03~0.05 NDCG-aware safe pair loss

gate:
  SciFact MRR@20 improves
  SciFact NDCG@10 improves
  SciFact R@100 not lower
  FIQA remains nonzero
  NFCorpus not down > 20%
```

### 9.4 Qa3-R3：NFCorpus / base recovery

每次 focused repair 后必须做 base recovery。

```text
data mix:
  70% base H160 clean rebuilt
  15% NFCorpus noharm rows
  10% FIQA retained rows
  5%  SciFact retained rows

loss:
  CE(sae_scores)
  pair loss <= 0.01 or disabled

steps:
  500 / 1000 / 1500

gate:
  macro does not regress
  NFCorpus noharm pass
  FIQA not back to 0
  SciFact top-rank retained
  high-DF / cost not extreme
```

### 9.5 Qa3 over-M310B run

```text
data mix:
  45% base H160 clean rebuilt
  25% official train/dev qrels
  10% FIQA coverage
  10% SciFact top-rank
  5%  NFCorpus noharm
  5%  safe TREC/stress/oldpos-qrel-valid rows

steps:
  2000 / 4000 / 6000 / 9000

primary selection:
  SAE-only macro NDCG@10
  then MAP@100
  then MRR@20
  then R@100

hard filters:
  FIQA nonzero
  no domain collapse
  no benchmark leakage
  official sparse not catastrophic
  cost/concentration not extreme
```

Qa3 over-M310B gate：

```text
R@100    >= 0.675000
MRR@20   >= 0.600000
NDCG@10  >= 0.510000
MAP@100  >= 0.420000
```

同时要求：

```text
3 consecutive checkpoint windows stable
no single-domain catastrophic regression
FIQA stable
SciFact top-rank stable
NFCorpus noharm acceptable
```

---

## 10. Qa4：final benchmark 与 compatibility

Qa4 不再调 recipe。Qa4 只做最终评估。

### 10.1 Final SAE-only benchmark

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

### 10.2 Compatibility eval

secondary，不可盖过 SAE-only：

```text
M311 fusion
official sparse
BM25+SAE fusion
runtime p50/p95/p99
serialized index size
true candidate docs opened
postings touched
per-query active atom distribution
high-DF mass tail
head-atom contribution tail
already-good noharm
entity-confusion stress
broad-topic stress
CN-T0 stress
```

---

## 11. Stop / escalation rules

```text
Stop 1: Qa1 representation 失败
  Condition:
    Qa1 q64/d96 与 q96/d192 都没有 FIQA positive atom overlap。
  Action:
    停止 Qa2。
    回到 Qa1 active profile / reconstruction / AuxK / 32k capacity / init audit。

Stop 2: Qa2 strict SAE-only 不动
  Condition:
    Qa2 750 steps 后 cached-gate macro 没有超过旧 Q2 best 的 2x。
  Action:
    不做 long training。
    检查 primary-loss-score、train/eval scorer parity、root labels、active profile、positive posting inclusion。

Stop 3: 只在 candidate smoke 上升
  Condition:
    candidate-surface metric improves, cached-gate SAE-only 不动。
  Action:
    不 promotion。
    检查 candidate overfit / full-corpus mismatch。

Stop 4: safe pair root 为空
  Condition:
    safe judged/adjudicated negative pairs = 0。
  Action:
    pair loss disabled。
    不使用 pseudo-pair 替代。

Stop 5: focused repair 造成域崩溃
  Condition:
    FIQA recovers but SciFact or NFCorpus drops > 20% relative。
  Action:
    停止 focused repair。
    进入 base recovery。

Stop 6: high-DF / cost 异常
  Condition:
    SAE-only 指标上升，但 top1% live share、DF Gini、postings/cost 极端恶化。
  Action:
    不直接加 weak high-DF proxy。
    先做 atom ablation、dynamic mask、rerank nonhead、DF-aware TopK bias probe。
```

---

## 12. 最小执行顺序

```text
Qa0.1
  Freeze old baselines and eval manifest.

Qa0.2
  Rebuild data split:
    train / dev / heldout / final
    query-disjoint
    domain-balanced

Qa0.3
  Build roots:
    qa_train_root
    qa_pair_root
    qa_diagnostic_root
    qa_eval_root

Qa0.4
  Implement strict SAE-only path:
    --primary-loss-score semantic

Qa1.1
  From-zero Stage-A A0 reproduction:
    CE only
    q96/d192 -> q64/d96

Qa1.2
  Health Stage-A:
    CE + reconstruction + AuxK

Qa1.3
  Multi-active Stage-A:
    q64 + q96 + q32 loss

Qa1.4
  Choose best Qa1 by health + posting coverage.

Qa2.1
  Strict SAE-only smoke:
    250 / 500 / 750 steps

Qa2.2
  Clean Stage-B main:
    1500 / 3000 / 6000 / 9000

Qa3.1
  FIQA coverage repair.

Qa3.2
  SciFact top-rank repair.

Qa3.3
  NFCorpus/base recovery.

Qa3.4
  over-M310B long run.

Qa4
  final cached-gate + full benchmark + compatibility.
```

---

## 13. Qa deliverables

### Qa0 deliverables

```text
qa0_frozen_baseline_manifest_v1.yaml
qa0_eval_manifest_v1.yaml
qa0_data_split_manifest_v1.yaml
qa0_train_root_manifest_v1.yaml
qa0_pair_root_manifest_v1.yaml
qa0_diagnostic_root_manifest_v1.yaml
qa0_heldout_proxy_manifest_v1.yaml
qa0_final_cached_gate_manifest_v1.yaml
qa0_scorer_manifest_v1.yaml
qa0_active_profile_manifest_v1.yaml
```

### Qa1 deliverables

```text
qa1_stagea_checkpoints/
qa1_sae_health_eval_v1.tsv
qa1_progressive_k_curve_v1.tsv
qa1_positive_posting_inclusion_v1.tsv
qa1_ablation_sparsity_v1.tsv
qa1_stageb_readiness_report_v1.md
```

### Qa2 deliverables

```text
qa2_strict_sae_train_patch.md
qa2_stageb_checkpoints/
qa2_cached_gate_sae_only_v1.tsv
qa2_train_eval_parity_report_v1.md
qa2_gate_report_v1.md
```

### Qa3 deliverables

```text
qa3_fiqa_coverage_repair_report_v1.md
qa3_scifact_toprank_repair_report_v1.md
qa3_nfcorpus_recovery_report_v1.md
qa3_over_m310b_gate_report_v1.md
```

### Qa4 deliverables

```text
qa4_final_full_benchmark_sae_only_v1.tsv
qa4_m311_fusion_compatibility_v1.tsv
qa4_official_sparse_v1.tsv
qa4_trec_oldpos_stress_v1.tsv
qa4_runtime_cost_v1.tsv
qa4_final_decision_report_v1.md
```

---

## 14. 判断标准

Qa 成功不是“训练能跑”，而是满足以下条件：

```text
1. Qa1 能证明 SAE dictionary/channel 健康。
2. Qa2 能证明 strict SAE-only full-corpus 指标脱离 Q2 collapse。
3. Qa3 能让 FIQA coverage、SciFact top-rank、NFCorpus recovery 同时成立。
4. Qa3/Qa4 能在三域 SAE-only macro 上超过 old M310B。
5. Qa4 能证明 full benchmark / stress / cost / compatibility 没有不可接受退化。
```

Qa 的失败也必须可解释。每一个 stop condition 都应产出失败诊断报告，而不是继续扩大训练矩阵。

---

## 15. 参考资料

1. OpenAI, **Scaling and evaluating sparse autoencoders**, 2024. 重点参考：TopK activation、dead latents / AuxK、feature quality metrics、Multi-TopK、capacity scaling。
2. `q2-rlt-sae-full-report.zh(1).md`。重点参考：Q2 freeze、A1-anneal、H160 clean、m310-style scorer、candidate gate 限制、high-DF audit、B16 pseudo-pair 负结果、dual-profile freeze。
