# Q2 RLT-SAE 完整实验报告与 Q3 起点

更新日期：2026-06-23  
范围：Q2 从 Stage-A 重新预训练到 Stage-B 冻结包；包含 Q2 背景、训练方法、数据、关键实验、结果、分析、经验、错误路径和 Q3 起点。

---

## 0. 一页结论

Q2 可以冻结。当前不应继续 B5 longer continuation、soup grid、high-DF 正则、pseudo-pair repair、oldpos positive-only repair 或 mined-hard overlay。Q2 的正确交付形态不是单一无条件 deployment checkpoint，而是双 profile：

```text
quality profile:
  q2_stageb_current = B5 step1500

safe/cost profile:
  q2_stageb_safe = B2 step6000

diagnostic:
  q2_stageb_official_diag = B5 step2500
```

最终 checkpoint：

| role | checkpoint | 定位 |
|---|---|---|
| `q2_stageb_current` | `/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt` | M311-main quality profile |
| `q2_stageb_safe` | `/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt` | strict fallback / lower-concentration / safe-cost profile |
| `q2_stageb_official_diag` | `/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt` | official/TREC/oldpos diagnostic |

B5 step1500 通过 M311 macro promotion gate，但 strict noharm、official sparse、TREC、cost gate 都是 mixed。因此它可以作为当前研究主候选，但不能写成“通过所有 strict gate”。B2 step6000 必须保留为 fallback。B5 step2500 只作 diagnostic。

Q3 可以启动，但 Q3 不应马上训练新 checkpoint。Q3 的第一阶段应该是：

```text
1. 冻结 Q2 manifest 和可复现配置；
2. 补真实 runtime / index size / candidate-open gate；
3. 构建 CN-T0、entity-confusion、broad-topic stress pack；
4. 构建 query-disjoint heldout full-corpus proxy；
5. 构建 judged/adjudicated safe pair root；
6. 只有 safe pair root 和 heldout proxy 都可用时，再考虑 Q3 targeted repair。
```

---

## 1. 项目背景

本项目目标是把 1024 维 dense embedding 中可用于检索的语义结构压缩成可倒排索引的稀疏 latent atom，并在低成本、可解释的前提下接近或超过 dense / BM25+dense 的检索质量。

早期路线中，SAE atom 更接近 dense embedding 的稀疏坐标，核心 scorer 是：

```text
sparse_dot(q_z, d_z)
```

simple-c6 证明了一个重要原则：在 Stage-B 排序训练里，简单目标比复杂多目标更稳定。simple-c6 只保留 multi-positive CE，并固定 fusion：

```text
final_score = 1.0 * normalized(SAE_sparse_dot)
            + 0.45 * normalized(BM25)
```

它在 MRR/MAP、SAE-only R@100、SAE@1000 ceiling 和 fanout/concentration 上优于 complex C6，说明干净 CE + 固定 fusion 是强基线。M106A 进一步排除了“只加大 qrel/pairwise 权重”这条路线；它没有显著超过 M105，提示监督面和数据质量比简单加压更关键。

随后，BM25-latent 路线提出新的解释：SAE atom 不一定只能作为 sparse coordinate，也可以作为 latent term vocabulary。对应 scorer 从 sparse dot 改成 collection-stat-aware latent-BM25：

```text
doc activation = latent tf
query activation = query impact
atom DF/IDF = latent collection statistics
score = sum(query impact * atom IDF * doc tf / saturation / policy)
```

多轮固定 SAE 实验说明：fixed-SAE latent-BM25 / latent-IDF score policy 可行；BM25 + latent fusion 是当前最稳定的实用形态；但 ungated global latent-BM25 replacement 不可行，NFCorpus、Webis 等反例域必须 fallback 或 gate。

Q1-DATA 分支证明：补数据有用，但必须是 source-balanced、query-split、candidate-source 与 hard-negative-source 分离的数据工程，而不是无差别混入更多 rows。H160 clean root + indexed doc bank + 足够 Stage-B 步数 + M311 full-corpus sweep 是 Q1-DATA 中真正能转化的轨迹。

RLT-Q1 分支证明：q64/d96 active profile、m310-style scorer、focused repair + base recovery、NDCG-aware explicit pair loss都有价值，但 candidate gate 不能作为 promotion gate。active-k 必须在 encode 阶段生效；q64/d96 是当前较优成本点；m310-style scorer 使用 binary doc tf、raw query transform、l0 length mode、b=0.0。

Q2 的设计就是把这些经验合并：

```text
Q2 = simple-c6 的简单训练原则
   + Q1-DATA 的 H160 clean 数据基础
   + RLT-Q1 的 q64/d96 active profile 和 m310-style scorer
   + latent-BM25 的 latent-term scoring 解释
   + full-corpus / noharm / cost / stress gate 的实验纪律
```

---

## 2. Q2 的核心问题

Q2 要回答四个问题：

1. 是否能从零训练出比旧 failed new_init 更强的 Stage-A init？
2. A1/A2 Stage-A 中，old-only / oldpos 信号应不应该进入预训练？
3. A1 init + H160 clean + q64/d96 + m310-style scorer 是否能形成可用 Stage-B checkpoint？
4. high-DF atom、oldpos gap、SciFact/TREC 等后续问题是继续训练的问题，还是 deployment/profile/gate 的问题？

Q2 的最终答案：

```text
1. A1-anneal 是 Stage-A 最佳。
2. A2 old-only / oldpos 有局部信号，但不能作为 Stage-A 主训练数据。
3. B5 step1500 是当前 M311-main 主候选。
4. B2 step6000 是必要 fallback。
5. high-DF 是风险特征，但当前未被证明为质量或 candidate-generation 主因。
6. pseudo-pair repair 只有工程链路价值，没有 promotion 价值。
7. Q2 应冻结，Q3 应先补 deployment validation 和 safe pair root。
```

---

## 3. 数据与评估面

### 3.1 主训练数据：H160 clean root

Q2 Stage-B 主训练继承 Q1-DATA 的 H160 clean root：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_train_pplx_candidate_root_h160_clean
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
```

关键属性：

| item | value |
|---|---:|
| candidate_k | 160 |
| train rows | 87,219 |
| gate rows | 13,081 |
| embedding model | `perplexity-ai/pplx-embed-v1-0.6B` |
| final embedding dim | 1024 |
| indexed doc bank | enabled |

Q1-DATA 已证明：H160 clean + indexed doc bank + 9k M311 sweep 可以超过 old_data old_init reference。早期 H80/candidate_k80 的 full-corpus 失败不能简单外推为 Q1-DATA 无效。

### 3.2 Stage-A old-only / oldpos 数据源

Stage-A A2 需要 old-only/A13 teacher fields，但 H160 clean train root 中不存在：

```text
old_only_positive_flag_present = no
old_teacher_pairwise_preferences_present = no
```

因此 Q2 做过三类 A2 变体：

1. A2-AUX：外挂 M330 teacher-v2 old-only AUX batch，只用于 gated old-only pairwise loss；
2. A2-S1：构建 integrated old-only CE root；
3. A2-PI：只把 old-only qrel positives 注入 H160 clean rows，避免 old-only denominator。

old-only 审计结果：

| metric | value |
|---|---:|
| old_only_rows | 10,070 |
| old_only_query_count | 3,479 |
| gate_overlap_old_only_queries | 0 |
| teacher_rank_pos_p50 | 2 |
| teacher_rank_pos_p90 | 23 |
| student_rank_pos_p50 | 40 |
| student_rank_pos_p90 | 124 |
| rank_gap_p50 | 36 |
| rank_gap_p90 | 96 |
| rows_with_pairwise_preferences | 0 |
| pair_preferences_total | 0 |
| judged_negative_count_old_only | 0 |
| unjudged_candidate_ratio_old_only | 0.9865367428 |
| unjudged_among_label_nonpositive_old_only | 1.0 |

解释：old-only rank gap 真实，但当前 old-only root 没有 safe negatives / pairwise；普通 CE denominator 几乎全是未标注候选，因此不能作为 CE root。

### 3.3 评估面

Q2 使用以下评估面：

| gate | 内容 | 作用 |
|---|---|---|
| candidate gate | train/eval candidate surface | smoke/debug，不作为 promotion |
| M311 full-corpus | SciFact / NFCorpus / FIQA macro | 主 full-corpus gate |
| official sparse | official sparse macro 和 per-domain delta | official-oriented gate |
| M313 runtime/cost proxy | postings touched、candidate docs opened proxy、DF/Gini | cost proxy，不是实际 latency |
| M311 noharm | already_good / first_positive non-demotion | noharm gate |
| TREC g0/g01 | TREC qrels heldout | qrels risk gate |
| oldpos | oldpos_all / oldpos_injected | old teacher gap bucket |
| stress | CN-T0/entity-confusion/broad-topic | Q2 未完成，Q3 前置缺口 |

需要强调：candidate metric 不能 promotion。Q1 和 RLT-Q1 都已经证明 candidate surface 与 official/full-corpus 排序会失配。

---

## 4. 模型与 scorer

### 4.1 模型结构

Q2 使用 1024 维 pplx dense embedding，经 AdaptiveTopKSAE 编码到 16,384 个 sparse latent atoms。

```text
d_model = 1024
n_features = 16384
query/doc shared dictionary
positive TopK activation
```

Stage-A 和 Stage-B 主要 active profile：

```text
q64/d96
```

Stage-A 使用过高容量起点：

```text
q96/d192 -> q64/d96 active-k annealing
```

active-k 必须在 encoder forward 阶段生效，不允许只在 eval 或 scorer 阶段截断。

### 4.2 m310-style latent scorer

Q2 从 Stage-A 开始使用 m310-style scorer，而不是早期 RLT 的 sqrt/sqrt/sum/b=0.75。

```text
latent_m310:
  doc tf = binary
  query transform = raw
  length mode = l0
  b = 0.0
  no hard DF cap in primary training
```

该设计吸收了 RLT-Q1 中 M423-M431 的经验：训练和 eval scorer 对齐后，FIQA/NFCorpus 有明显改善。

### 4.3 Stage-A score

Stage-A 使用：

```text
score_A = 1.0 * norm(latent_m310)
        + 0.5 * norm(sparse_dot)
```

BM25 不进入 Stage-A 梯度，以免 BM25 替随机/弱 SAE 承担排序信号。

### 4.4 Stage-B score

Stage-B 使用 q64/d96 + m310-profile 固定 score，核心是 latent_m310 + sparse_dot + BM25 的固定融合，不训练全局 fusion scale。结果表中 M311 主口径为：

```text
bm25_latent_bm25_score_fusion
```

Q2 的原则是保持 fixed score / clean CE，避免把收益转移到不可解释的 learned global scale。

---

## 5. Stage-A：计划、实验和结论

### 5.1 Stage-A 计划

Stage-A 的目标不是直接 promotion，而是训练出一个从零初始化、可进入 Stage-B 的强 init。

原始重写后的 Stage-A 计划：

```text
Q2-StageA-SimpleA13-LT

A0-direct:
  CE(score_A) only
  no warmup, no old pair

A1-anneal:
  CE(score_A)
  q96/d192 -> q64/d96 active-k annealing

A2-A13lite:
  A1 + 0.01 old-only pairwise gated

A3-usage-soft:
  A2 + 0.003 usage/DF soft regularizer, only if geometry unstable
```

核心原则：

```text
1. 一个主目标：multi-positive CE。
2. 一个小辅助：A13-lite old-only pairwise，仅在 old-only rows 上启用。
3. 其余 reconstruction、teacher-KL、complement、noharm、usage/DF/dead-atom 都先作为 monitor 或 gate。
```

### 5.2 A0 / A1 / A2 full training 结果

关键结果：

| run | best_metric | 结论 |
|---|---:|---|
| A1-anneal | 0.6982824802398682 | Stage-A 当前最佳 |
| A2-AUX | 0.6961190402507782 | old-only aux 生效，但质量不超过 A1 |
| A2-S1 | 0.695105254650116 | old-only CE root 负结果 |

A2-AUX：

```text
best step = 1500
old_only_aux_pair_count = 64 at eval
final high-DF atom 降到 1 个：13090
但综合指标未超过 A1
```

A2-AUX final：

| metric | value |
|---|---:|
| sae_mrr20 | 0.2505135536 |
| sae_hit20 | 0.4326886237 |
| bm25_sae_mrr20 | 0.2511898577 |
| bm25_sae_hit20 | 0.4421680272 |

解释：A2-AUX 证明 old-only pairwise 实现链路有效，但它是外挂微型 side-channel，不是强 Stage-A recipe。

### 5.3 A2-S1：old-only CE root 失败

A2-S1 是 integrated old-only CE root，pairwise=0。结果：

```text
best_metric = 0.695105254650116 < A1
S1 final bm25_sae_mrr20 = 0.2513318359851837
S1 final bm25_sae_hit20 = 0.44377341866493225
high-DF atom 从 step250 的 1 个恶化到 final 的 6 个
```

原因不是 old-only rank gap 不真实，而是 old-only rows 作为普通 CE 数据源错误。old-only denominator 中 98.65% 是 unjudged candidates，非正例中的 unjudged 比例为 100%。CE 会把这些未标注文档作为隐式 negative 压下去，产生错误负梯度。

保留结论：

```text
A2-S1 = old-only rows as ordinary CE source: fail
```

不继续在该 root 上跑 S2/S3。

### 5.4 A2-PI：positive injection 有短程修复，但不可持续

A2-PI 只把 old-only qrel positives 注入 H160 clean rows，不注入 old-only root 的 unjudged denominator。

结果：

| run | metric |
|---|---:|
| A1 best_metric | 0.6982824802398682 |
| PI-tail best step750 | 0.6985585987567902 |
| delta vs A1 | +0.0002761185 |
| PI-tail final step1500 | 0.6926257312297821 |
| PI recovery best step250 | 0.6975164711475372 |
| PI recovery final step1000 | 0.6930990666151047 |

oldpos bucket 确认有效：

| bucket metric | before | after |
|---|---:|---:|
| oldpos_injected bm25_sae_mrr20 | 0.02057 | 0.03474 |
| oldpos_injected hit20 | 0.2625 | 0.328125 |

但 PI-tail final 退化明显，high-DF 扩散到：

```text
3271, 10410, 11760, 13090
```

clean recovery 也没有保住 step750 收益。

结论：

```text
oldpos positive injection 有真实短程 targeted repair 信号；
但它不能形成稳定 Stage-A init；
它更适合作 Stage-B/Stage-C 的 eval bucket 或后期 repair seed。
```

### 5.5 Stage-A 最终结论

Stage-A 冻结为：

```text
promoted Stage-A init:
  A1-anneal best
```

A2 系列定位：

| run | 定位 |
|---|---|
| A2-AUX | old-only aux implementation validated, not quality positive |
| A2-S1 | unsafe CE denominator negative result |
| A2-PI | targeted oldpos repair diagnostic, unstable |
| A2 recovery | negative |

Stage-A 教训：

1. active-k annealing 是有效主线；
2. old-only rank gap 是真实信号，但当前没有 safe negatives；
3. old-only rows 不能作为普通 CE root；
4. oldpos positive-only CE 会产生短程修复和长期 high-DF shortcut；
5. Stage-A 应承担 clean atom geometry 形成，不应承担 repair 任务。

---

## 6. Stage-B：计划、训练和冻结

### 6.1 Stage-B 目标

Stage-B 的目标是把 A1 的 atom geometry 压缩成 full-corpus top100/top20 ranking 能力。

主线选择：

```text
A1 init
+ H160 clean root
+ q64/d96
+ m310-style latent scorer
+ fixed fusion
+ clean multi-positive CE
+ full-corpus checkpoint sweep
```

明确禁止：

```text
oldpos CE
old-only CE overlay
noharm loss
teacher-KL / dense-KL
reconstruction / complement
learned global fusion scale
mined-hard unjudged negatives
TREC explicit-negative objective
```

### 6.2 B2 main clean CE

B2 是主 Stage-B clean CE 长训：

```text
run:
  ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1

init:
  A1-anneal best

profile:
  q64/d96

data:
  H160 clean root

loss:
  CE_multi(score_B, qrels)

candidate_k:
  160

steps:
  9000
```

B2 step6000 最终保留为 strict fallback：

```text
/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt
```

B2 step6000 的定位不是最高 M311 macro，而是 official/sparse NDCG 稳、postings concentration、DF Gini、high-DF 更低，适合 strict noharm / cost / lower-concentration 场景。

### 6.3 B5 continuation

B5 是从 B2 step8000 做低 LR continuation：

```text
run:
  ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1

main candidate:
  step1500
```

B5 step1500 成为当前主推 checkpoint：

```text
/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt
```

理由：M311 macro 上 MRR/MAP 最好，SciFact 没 collapse，geometry 比 B2 step8000 更稳，oldpos bucket 也有提升。

M311 macro：

| checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.165708 | 0.180414 | 0.504613 | 0.109107 |
| B2 step6000 | 0.163219 | 0.178031 | 0.504517 | 0.106013 |
| B5 step2500 | 0.163996 | 0.178514 | 0.503339 | 0.108185 |

### 6.4 B5 step2500 diagnostic

B5 step2500：

```text
/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt
```

定位：official/sparse macro MRR/NDCG/MAP 最好，oldpos-all 也强；但 M311 不如 B5 step1500，geometry concentration 更重。因此不作为默认主推。

### 6.5 不选择的 checkpoint

| checkpoint / route | 不选原因 |
|---|---|
| B2 step8000 | B2 参考点很好，但被 B5 step1500 取代为主候选 |
| B5 step3000 | online / oldpos / TREC late 有些强，但 concentration 更差 |
| soup-b625 | 没超过 B5 step1500 / B2 step8000，停止 soup grid |

---

## 7. High-DF 消融与结论

### 7.1 问题定义

Stage-B 主线中，更好的 checkpoint 往往伴随 high-DF atom 增多。需要拆清：

```text
high-DF 是质量提升的副作用？
还是正在拖累 latent geometry / full-corpus cost 的原因？
```

### 7.2 B8：IDF-weighted sparse_dot

设计假设：如果 high-DF atom 扩散是因为 sparse_dot 对 common atom 给了太多打分收益，那么给 sparse_dot 分支加 IDF 权重，应该降低 broad atom 的得分吸引力。

实现：

```text
--sparse-dot-idf-mode none|query|symmetric
--sparse-dot-idf-gamma
默认：query, gamma=0.5
```

工程折中：最初想保持 normalized sparse_dot 语义，但太慢；后改为 B8-fast raw query-active IDF dot。

结果 step500 负向：

| metric | value |
|---|---:|
| selection_metric | 0.871001 |
| bm25_sae_mrr20 | 0.280985 |
| bm25_sae_hit20 | 0.590016 |
| high_df_atoms | [3271, 13090] |

结论：只改 sparse_dot score side，不能阻止 encoder 继续产生 high-DF atom。

### 7.3 B9：high-DF regularization

设计假设：如果问题是 doc encoder 形成过多 high-DF atom，那么对 batch docs 的 high-DF 使用率加弱正则，应能压住扩散。

实现 proxy：

```text
soft_presence = tanh(relu(doc_z))
soft_df_ratio = mean(soft_presence over batch docs)
loss = mean(relu(soft_df_ratio - threshold)^2)
lambda = 1e-4
threshold = 0.12
```

结果：

```text
step250: high_df_atoms = [3271, 13090]
step500: high_df_atoms = [3271, 13090]
step750: high_df_atoms = [3271, 11760, 13090]
step1000: high_df_atoms = [3271, 10410, 11760, 13090]
```

正则项极小：

```text
raw regularization ~ 1e-9 到 1e-7
lambda 后实际贡献 ~ 1e-13 到 1e-11
CE 是几的量级
```

结论：B9 proxy 太弱，且 soft proxy 与 hard high-DF 统计 `(doc_z > 0)` 不一致。

### 7.4 B10/B11/B12：high-DF causal audit

B10/B11/B12 完成 507 rows / 169 macro rows 审计。关键结果：

| audit | result |
|---|---|
| B10 fixed H4 mask on B5 step1500 | `delta_mrr20=0.000000`, `delta_map100=0.000000` |
| B10 dynamic `df>0.12` final-all | `delta_mrr20=+0.000303`, `delta_map100=+0.000290`, `delta_recall100=-0.001931` |
| B11 candidate-gen nonhead / rerank full | 与 full/full 相同 |
| B11 rerank nonhead | `delta_mrr20=-0.000006`, `delta_map100=+0.000002` |

结论：当前 high-DF 不是足够明确的质量或 candidate-generation failure cause，因此 B13/B14/B15 不启动。

### 7.5 High-DF 最终判断

B8/B9 没有否定“控制 high-DF 可能有用”，只说明两种方式不对：

```text
B8 negative:
  score-side sparse_dot IDF weighting 不对齐 encoder hard presence。

B9 negative:
  weak soft proxy 与 hard DF crossing 不对齐，且梯度量级约等于 0。
```

B10/B11/B12 进一步说明：在当前 B5 step1500 上，没有足够因果证据说明 high-DF 是主要质量或 candidate-generation 根因。

因此：

```text
high-DF 是风险特征，但不是当前继续训练的触发条件。
```

如果 Q3 中真实 runtime/cost 或 stress gate 证明 high-DF 是问题，再考虑 DF-aware TopK pre-selection bias 或 straight-through hard-presence penalty；当前不启动。

---

## 8. B16 targeted repair 前置审计

B16 是 SciFact / top-rank repair 方向的前置审计和工程验证，不是主线 promotion 训练。

结果：

| 子任务 | 状态 | 结论 |
|---|---|---|
| M311 top-rank gap audit | 已完成 | 可作为 targeted pair audit seed，不能直接训练 |
| judged pair audit | 已完成 | safe judged negative pairs = 0 |
| LLM pseudo adjudication | 已完成 | 60 pairs 中 55 个 weak negative candidates，只能作 weak seed |
| weak pseudo dataset | 已完成 | 55 included / 5 excluded；`trainable_without_additional_gate=false` |
| pseudo-pair candidate root | 已完成 | candidate_k=2、55 rows；loader dry-run 通过，但只是 root 验证 |
| 20-step GPU0 plumbing smoke | 已完成 | 链路打通；`promotion_status=do_not_promote` |

B16 smoke 输出：

```text
output=/home/huoju/leask/runs/ii42-q2-stageb-b16-pseudo-pair-plumbing-smoke-v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b16_pseudo_pair_plumbing_smoke_v1.log
```

Step 20：

| metric | value |
|---|---:|
| loss_row_pairwise_preference | 2.17109751701355 |
| hit@1 | 0.0181818176060915 |
| mrr@20 | 0.5090909004211426 |

结论：plumbing pass, quality no-improvement。后续不应基于该 pseudo-pair root 继续正式训练。

---

## 9. Step 2 proxy validation 结果

### 9.1 Gate A：Runtime / Cost Proxy

M313 只覆盖 proxy，不覆盖真实产品 latency。

| candidate | postings touched | candidate docs opened proxy | top1% live share | DF Gini | crossing atoms | active_k |
|---|---:|---:|---:|---:|---:|---|
| B5 step1500 | 2341.646 | 2175.657 | 0.226704 | 0.731386 | 51.333 | 64 / 96 |
| B2 step6000 | 2661.554 | 2460.553 | 0.211874 | 0.717373 | 47.333 | 64 / 96 |
| B5 step2500 | 2307.984 | 2145.509 | 0.228163 | 0.732761 | 53.000 | 64 / 96 |

判断：mixed。

B5 step1500 相比 B2 step6000 raw traversal proxy 更低，但 concentration / crossing 更高。B2 更适合 strict lower-concentration fallback；B5 不应因 cost proxy 被直接替换，也不应被宣称为 strict lower-risk profile。

缺失项：

```text
latency p50/p95/p99
serialized index size bytes
true candidate docs opened
per-query / per-doc active atom distribution
```

### 9.2 Gate B：M311 Noharm

口径：`bm25_latent_bm25_score_fusion` 相对 BM25 baseline 的 already-good retention 和 first-positive non-demotion。

| candidate | already_good@10 | already_good@20 | already_good@100 | first_positive top20 | first_positive top100 |
|---|---:|---:|---:|---:|---:|
| B5 step1500 | 814/1394 = 0.583931 | 1188/1815 = 0.654545 | 2391/2983 = 0.801542 | 22/848 = 0.025943 | 25/974 = 0.025667 |
| B2 step6000 | 824/1394 = 0.591105 | 1184/1815 = 0.652342 | 2398/2983 = 0.803889 | 22/848 = 0.025943 | 24/974 = 0.024641 |
| B5 step2500 | 812/1394 = 0.582496 | 1191/1815 = 0.656198 | 2382/2983 = 0.798525 | 22/848 = 0.025943 | 25/974 = 0.025667 |

判断：mixed / not global noharm。

B5 step1500 在 already_good@20 和 first_positive_top100 上不差，但 already_good@10 和 @100 弱于 B2 step6000。三个候选的 first-positive non-demotion pass rate 都很低，说明当前 latent fusion 不能作为 ungated global BM25 replacement。

### 9.3 Gate C：Official Sparse

Official sparse macro：

| candidate | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.161711 | 0.174871 | 0.506024 | 0.104730 |
| B2 step6000 | 0.161438 | 0.176995 | 0.505987 | 0.104592 |
| B5 step2500 | 0.162591 | 0.175809 | 0.506132 | 0.105905 |

B5 step1500 vs B2 step6000 per-domain delta：

| domain | MRR | NDCG | R@100 | MAP |
|---|---:|---:|---:|---:|
| FIQA | +0.002254 | +0.002067 | -0.005221 | +0.001504 |
| NFCorpus | -0.002059 | -0.000839 | +0.002175 | -0.000369 |
| SciFact | +0.007273 | +0.005922 | +0.003333 | +0.008145 |

判断：mixed。

SciFact 和 FIQA top-rank 支持 B5；NFCorpus 是反例域；B5 step2500 是 official/TREC 诊断参考，不替代 B5 step1500 主线。

### 9.4 Gate D：TREC / Oldpos

TREC qrels gate：B5 step1500 strict fail。

| candidate | qrels | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---|---:|---:|---:|---:|
| B5 step1500 | trec2020_g0 | 0.199995 | 0.140657 | 0.658845 | 0.130712 |
| B2 step6000 | trec2020_g0 | 0.204487 | 0.150976 | 0.660529 | 0.132074 |
| B5 step2500 | trec2020_g0 | 0.203941 | 0.147446 | 0.663861 | 0.133733 |
| B5 step1500 | trec2020_g01 | 0.175868 | 0.118907 | 0.609595 | 0.105138 |
| B2 step6000 | trec2020_g01 | 0.174971 | 0.123868 | 0.600411 | 0.108926 |
| B5 step2500 | trec2020_g01 | 0.181449 | 0.127548 | 0.604580 | 0.107084 |

Oldpos gate：

| candidate | all hit20 | all mrr20 | injected hit20 | injected mrr20 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.882056 | 0.683793 | 0.840625 | 0.539863 |
| B2 step6000 | 0.854114 | 0.634068 | 0.831250 | 0.501306 |
| B5 step2500 | 0.884073 | 0.690122 | 0.838542 | 0.542290 |

判断：TREC 不支持 B5 step1500 作为 TREC-first default；oldpos 支持 B5 family，但不支持 oldpos positive-only repair。

### 9.5 Stress Gate

CN-T0 / entity-confusion / broad-topic stress 未跑。

原因：当前 Q2 Stage-B 冻结包中没有可直接复用的正式 stress input/root 或 launcher。

判断：这不是 pass，也不是 fail；它是 final deployment promotion 前的缺口，应该作为 Q3 前置任务。

---

## 10. Q2 经验与教训

### 10.1 可保留经验

1. **简单主目标仍然最稳。**  
   Stage-B 主线应优先 clean CE + fixed score，不应优先堆 teacher-KL、noharm、reconstruction、complement、learned scale。

2. **从零 Stage-A 需要 active-k annealing。**  
   A1-anneal 胜出，说明 q96/d192 -> q64/d96 schedule 是合理的基础。

3. **m310-style scorer 必须前置到训练。**  
   binary doc tf、raw query、l0 length、b=0.0 是 Q2 的核心 scorer 形态。

4. **H160 clean root 仍是最可靠 Stage-B 数据基础。**  
   直接 overlay old-only / mined-hard / TREC / pseudo negative 都有风险。

5. **candidate metric 只能 smoke/debug。**  
   promotion 必须看 M311、official、TREC、oldpos、cost、stress。

6. **oldpos 是真实 bucket，但不是 Stage-A CE 数据源。**  
   oldpos positive injection 可以短程修复，但不稳定。

7. **high-DF 是风险特征，不是直接压制目标。**  
   B10/B11/B12 没证明它是当前主要失败原因。

8. **双 profile 是当前合理部署形态。**  
   B5 quality，B2 safe/cost；单 checkpoint 默认值需要真实 latency/stress gate 后再定。

### 10.2 已证明错误或应停止的方向

| 路线 | Q2 结论 |
|---|---|
| A2 old-only CE root | negative；denominator 几乎全 unjudged |
| A2 positive-only injection | targeted bucket 有短程信号，但 high-DF 扩散、recovery 不保留 |
| B8 score-side sparse_dot IDF | negative；不影响 encoder hard presence |
| B9 weak high-DF proxy | negative；proxy 不对齐 hard DF 且梯度接近 0 |
| B13/B14/B15 | B10/B11/B12 未触发，不启动 |
| B16 pseudo-pair repair | plumbing pass，quality no-improvement，不训练 |
| soup grid | 不超过主候选，停止 |
| B5 longer continuation | 不继续 |
| oldpos positive-only repair | 不做 |
| mined-hard / unjudged FP overlay | 不进主线 |

### 10.3 对 Q3 的硬约束

1. 任何新训练 recipe 必须同时过 M311 full-corpus 和 official sparse，不许只看 candidate gate。  
2. TREC g0/g01 继续作为 heldout qrels risk gate。  
3. stress pack 是 deployment 前置缺口，不可跳过。  
4. LLM pseudo negative 不能升格为 official qrel。  
5. safe pair repair 必须基于 judged/adjudicated negatives。  
6. 不再让 old-only / oldpos 作为普通 CE root。  
7. high-DF control 必须先有因果证据，再启动训练期正则。  
8. 双 profile 先作为 deployment frontier 管理，不要急着蒸馏成单 checkpoint。

---

## 11. Q2 冻结清单

### 11.1 Checkpoint manifest

```yaml
q2_stageb_current:
  role: quality profile / M311-main
  checkpoint: /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt
  status: promoted research candidate
  caveat: strict noharm / TREC / cost / official mixed

q2_stageb_safe:
  role: strict fallback / lower-concentration / safe-cost
  checkpoint: /home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt
  status: retained fallback

q2_stageb_official_diag:
  role: official/TREC/oldpos diagnostic
  checkpoint: /home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt
  status: diagnostic only
```

### 11.2 需要一并冻结的配置

```text
scorer config
active_k config
DF/IDF snapshot
doc length snapshot
M311 result pack
official sparse result pack
M313 cost proxy pack
TREC result pack
oldpos result pack
B10-B12 high-DF audit pack
B16 plumbing smoke pack
```

---

## 12. Q3 起点

Q3 的目标不应是继续微调 B5，而应是把 Q2 的双 profile 变成可验证 deployment policy，并为下一轮真正安全的 top-rank repair 准备 heldout full-corpus proxy 和 judged/adjudicated pair root。

### 12.1 Q3 Lane A：Deployment Validation

目标：决定 B5 step1500 和 B2 step6000 在真实部署条件下如何使用。

需要补：

```text
latency p50/p95/p99
serialized index size
true candidate docs opened
per-query postings distribution
per-query active atom distribution
query high-DF mass tail
head-atom contribution tail
CN-T0 stress
entity-confusion stress
broad-topic stress
already-good strict stress
```

输出：

```text
default profile proposal
fallback trigger
quality/cost frontier
stress pass/fail
noharm pass/fail
```

初始 policy 建议：

```text
default = B5 step1500
fallback = B2 step6000 when:
  expected cost / query high-DF mass too high
  BM25 already-good and latent strongly disagrees
  NFCorpus/TREC-like or stress-risk pattern detected
```

该 gate 必须在 heldout stress/runtime 上验证，不能在 M311 上调成刷分器。

### 12.2 Q3 Lane B：Research Foundation

训练前先构建两个 asset。

#### Q3-Heldout-FullCorpus-Proxy

要求：

```text
query-disjoint
domain-balanced
包含 scifact / nfcorpus / fiqa / trec / oldpos / stress buckets
每个 checkpoint 可复现 full-corpus eval
不能使用 candidate gate promotion
```

#### Q3-SafePair-Root-v1

要求：

```text
positive:
  qrel positive / graded high relevance

negative:
  judged nonrelevant
  graded lower relevance
  adjudicated hard negative

forbid:
  unjudged blocker as negative
  LLM pseudo negative as official qrel
  candidate_k=2 placeholder root
```

优先 bucket：

```text
SciFact top-rank
TREC g0/g01
entity-confusion
broad-topic
oldpos gap
NFCorpus fallback risk
```

### 12.3 Q3 训练触发条件

只有当 heldout proxy 和 safe pair root 都准备好，才考虑训练：

```text
init:
  B5 step1500

data:
  H160 clean + Q3-safe-pair-root

loss:
  clean CE + small NDCG-aware explicit pair loss

steps:
  250 / 500 / 750

then:
  clean recovery 250 / 500 / 1000
```

若没有 safe judged/adjudicated pairs，Q3 不应启动 repair training。

---

## 13. 最终总结

Q2 完成了一个完整闭环：

```text
A1 Stage-A from scratch
-> H160 clean Stage-B clean CE
-> B5 continuation
-> high-DF audit
-> repair audit
-> proxy validation
-> dual-profile freeze
```

它的主要成果不是“单一 checkpoint 全面上线”，而是把 Q2 收敛为一个明确的 deployment/research frontier：

```text
B5 step1500:
  M311-main quality profile

B2 step6000:
  strict fallback / lower-concentration safe profile

B5 step2500:
  official/TREC/oldpos diagnostic
```

Q2 的最大教训是：

```text
可用信号很多，但不是所有信号都应该进入训练 loss。
```

oldpos、high-DF、pseudo pairs、TREC、mined-hard 都有诊断价值；但在没有 safe labels、full-corpus proxy、runtime/stress gate 的情况下，直接训练会带来错误负梯度、broad atom shortcut 或 proxy overfit。

因此 Q3 的起点应是 validation/data infrastructure，而不是继续 checkpoint mutation。

---

## 14. 参考源文件

本报告根据以下项目报告和本轮实验记录整理：

- `simple-c6-m106a-training-report.zh.md`
- `sae-probe-eval-metrics-hypothesis-summary.zh.md`
- `bm25-latent-route-experiment-report.zh.md`
- `q1-data-full-retrospective-reproducible-trajectory.zh.md`
- `rlt-sae-q1-series-retrospective.zh.md`
- `q2-stageb-b5-b13-plan-completion-summary.zh.md`
- 本轮对话中提供的 Stage-A、Stage-B、A2、B8/B9、proxy validation 实验结果
