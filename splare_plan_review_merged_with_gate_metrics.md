# SPLARE Latent Sparse Retrieval 研究计划 Review 与合并版 Gate 指标说明

**日期**：2026-06-15
**状态**：reviewed / revised draft
**适用分支**：`splare-latent-sparse-research`
**输入文档**：

- `Pasted markdown.md`：SPLARE Latent Sparse Retrieval Research Plan。
- `sae_gate_metrics_explainer.md`：SAE 检索 gate 指标说明文档。
- `sae-m208-stage1-plan-completed-experiments-summary.md`：M208 已完成实验和路线收口总结。

---

## 0. Executive review

### 0.1 总体判断

这份 SPLARE 计划方向基本正确，也可执行，但需要把它从“复现 SPLARE 论文”改成更精确的三轨研究：

1. **Latent Terms / latent-BM25 audit**：先验证当前或新 token-level SAE features 是否具有 term-like collection statistics，是否应用 BM25 / IDF 而不是纯 sparse dot。
2. **SPLARE-style learned sparse retriever**：用 LLM hidden states + frozen residual-stream SAE encoder + SPLADE-style pooling + LoRA training，训练 latent sparse retrieval model。
3. **M208 noharm gate integration**：即便 SPLARE 是 first-stage retriever，也必须在进入 promotion 或替代候选池之前纳入 already_good、CN-T0、pseudo、first-positive noharm 等 gate。

当前计划中“另开新 branch，不继续 M207/M208 mutation/writeback”的边界是合理的。M208 已经收口为：SAE mutation/writeback 停止，active adapter 不 promotion，当前唯一 promotion candidate 是 canonical fixed-SAE demotion-cap policy。SPLARE 应作为新研究分支，而不是 M207b-2 或 Stage17C continuation。

### 0.2 可执行性结论

可执行，但要先通过四个前置条件：

1. **本地资产确认**：`f63c13f`、迁移脚本、BEIR canonical data、docker/tmux 环境必须可验证。
2. **模型/SAE 加载确认**：Gemma Scope / Llama Scope 对应 backbone、hook point、dtype、hidden-state shape 必须一致。
3. **evaluator 解耦确认**：full-corpus evaluator 必须能直接读取 precomputed sparse vectors，而不是绑定旧 DiffSAE checkpoint。
4. **gate 数据只读迁移**：M205-M208 的训练和 policy 脚本可以不迁移，但 noharm gate 定义、CN-T0 / pseudo / already_good manifests 至少应作为 read-only eval artifact 迁入或挂载。

### 0.3 主要修正点

| 项目 | 原计划状态 | 修正建议 |
| --- | --- | --- |
| SPLARE 论文复现 | 已写 LoRA + frozen SAE + KL + FLOPS | 需要补充 bidirectional attention / Masked Next Token Prediction adaptation；这是论文训练设置的一部分，不应漏掉。 |
| Top-K 解释 | 写成 `query k=40/doc k=400` low-latency 目标 | 保留，但注明论文 latency 多指 retrieval/index latency，不包括 LLM encoding latency；Top-K 不等价于 postings 一定低。 |
| Scoring | 主写 sparse dot product | 增加 latent-BM25 / IDF / BM25 saturation ablation；Latent Terms 显示 SAE latent features 可能更适合 BM25 而非 dot product。 |
| M207/M208 不迁移 | 不迁移训练/policy 主线正确 | 但 gate definitions 和 stress manifests 应 read-only 迁移，否则无法判断 new retriever 是否 noharm-safe。 |
| No-train SPLARE | 作为 Phase 3 baseline | 保留，但不要预期它一定接近训练后 SPLARE；论文强结果来自 LoRA training / sparse regularization / Top-K inference。 |
| Gemma Scope 2B 优先 | 可作为低成本 smoke | 不能当作最终质量假设；论文主结果更多依赖 Llama Scope / Llama-3.1-8B，且报告 Llama Scope 效果优于 Gemma Scope。 |
| Code 风险 | 已指出 | 保留；论文也指出 Code split 上 SPLARE 优势变弱，可能需要 code-focused SAE。 |

---

## 1. 外部研究核对结果

### 1.1 SPLARE: Learning Retrieval Models with Sparse Autoencoders

SPLARE 的核心是把 SPLADE 的 vocabulary projection 替换为预训练 SAE encoder。论文把输入序列的 selected LLM layer hidden states 映射到 sparse latent space，再用 SPLADE-like pooling 得到 sequence-level sparse vector。训练时 fine-tune LLM backbone 的 LoRA adapter，SAE 参数保持 frozen。

需要特别注意：论文不只是“直接 LoRA distillation”。它还采用 LSR 常见设置，包括 bidirectional attention 和 Masked Next Token Prediction adaptation；论文也强调 pooling 发生在每个 token position，因此 bidirectional attention 对 LSR 很重要。训练 loss 包含 teacher distribution distillation 和 FLOPS-style sparsity loss，inference 再用 Top-K pooling 控制活跃 latent 数量。

对项目的意义：SPLARE 不是旧 PPLX dense embedding SAE 的小修补，而是新的 latent vocabulary sparse retriever。它适合开新分支。

### 1.2 Latent Terms

Latent Terms 的关键发现是：dense retriever 的 token-level hidden activations 经过 SAE 后，可以得到近似 Zipfian 的 latent vocabulary；这些 latent features 可以直接作为 BM25 vocabulary 使用。该路线不需要 retrieval-specific sparse objective，SAE encoder 训练后冻结，decoder 不参与检索。

对项目的意义：你之前大量实验使用 sparse dot / fusion score。如果 latent features 更像 term 而不是 embedding dimension，那么 current SAE Retrieval 的一部分失败可能来自 scoring function 不匹配。M210 应先做 latent-BM25 audit。

### 1.3 Interpret and Control Dense Retrieval with Sparse Latent Features

该工作强调：普通 reconstruction SAE 不一定 faithful 保留 retrieval geometry，因此引入 retrieval-oriented contrastive loss，使 sparse latent features 对 retrieval 任务仍然有效，并可用于控制 dense retrieval behavior。

对项目的意义：这解释了旧 Stage-A/Stage-B 中“reconstruction/proxy 有信号，但 endpoint gate 不稳”的问题。后续 retrieval-oriented SAE loss 可以作为 SPLARE 之外的第二研究路线，但不应混入已经关闭的 M207b mutation branch。

### 1.4 Gemma Scope / Llama Scope

Gemma Scope 提供 Gemma 2 多层多 hook point 的开源 SAEs；Llama Scope 提供 Llama-3.1-8B 多层多子层 SAEs。两者都可用于 smoke。实践上建议：

- **Gemma Scope 2B**：优先用于最低成本 encoder smoke 和 evaluator contract。
- **Llama Scope 8B**：用于质量验证，因为 SPLARE 论文主实验更偏向 Llama Scope，且报告 Llama Scope 总体优于 Gemma Scope。

---

## 2. Branch 和范围决定

### 2.1 新研究分支

```text
branch: splare-latent-sparse-research
worktree: /home/huoju/Work/II-42-splare-research
base_commit: f63c13f Record M160A P0 and BEIR eval baseline
```

### 2.2 需要本地确认的分支前置条件

这些是 repo-local 事实，外部无法验证，执行前应在 worktree 内确认：

```bash
git cat-file -t f63c13f
git status --short
git log --oneline -1 f63c13f
```

验收：

```text
base_commit exists: true
worktree clean except approved docs/scripts: true
old dirty workspace untouched: true
```

### 2.3 分支边界

本分支不是：

```text
- Stage-A 重新训练
- M207b / Stage17C SAE mutation continuation
- M208 fixed-SAE demotion-cap deployment packaging
- M208c active adapter continuation
```

本分支是：

```text
- latent sparse retrieval research
- SPLARE / Latent Terms / retrieval-oriented SAE prototype
- generic weighted sparse vector evaluator and index path
```

### 2.4 必须保留的 reference-only 经验

旧路线经验不迁移为训练资产，但必须进入文档和 gate：

```text
- 旧 DiffSAE 路线常把 coverage / ranking / fanout 混在一起。
- M207b / Stage17C 表明 teacher signal 写回旧 SAE geometry 会触发 unsafe top-rank drift。
- M208 表明 fixed-SAE score-policy 可 noharm-safe，但 active adapter 未证明增量。
```

---

## 3. 新旧架构差异

### 3.1 旧路线

```text
text
  -> PPLX / dense embedding
  -> DiffSAE / AdaptiveTopKSAE
  -> sparse atoms
  -> SAE sparse score
  -> BM25 + SAE fusion
```

旧路线问题：

```text
- sparse atoms 来自 pooled dense embedding，不是 token-level hidden states。
- 提升常伴随 postings / accumulator cost 上升。
- sparse score 多按 dot/fusion 使用，未充分利用 latent term statistics。
- teacher writeback 会造成 top-rank noharm 失败。
```

### 3.2 SPLARE-style 新路线

```text
text
  -> LLM hidden states at selected layer
  -> frozen residual-stream SAE encoder
  -> token-level latent sparse activations
  -> SPLADE-pool / sum-pool / max-pool ablation
  -> sequence sparse latent vector
  -> sparse dot / latent-BM25 / ii42 weighted sparse index
```

核心变化：

```text
- latent dimension 是 retrieval vocabulary，不只是 embedding coordinate。
- token-level features 比 pooled embedding SAE 更可能保留 entity/phrase evidence。
- Top-K 和 FLOPS loss 控制 query/doc L0。
- scoring 可以按 learned sparse retrieval 或 BM25-over-latents 两条路比较。
```

---

## 4. 通用术语和记号

### 4.1 Baseline ranking

`baseline ranking` 指未应用新 policy 或新 model 前的排序结果。当前常用 baseline 包括：

```text
BM25
Dense
BM25 + dense score fusion
old SAE
BM25 + old SAE score fusion
M208 canonical fixed-SAE demotion-cap policy
```

在 SPLARE 研究中，必须在每个 report 明确 baseline 是哪一个；否则 already_good、first-positive、CN-T0 promoted 等指标无从解释。

### 4.2 Candidate pool

`candidate pool` 指某个 retriever 或 fusion policy 返回并进入重排/评估的候选集合。例如：

```text
R100  = top100 candidate docs
R500  = top500 candidate docs
R1000 = top1000 candidate docs
```

对 SPLARE first-stage eval，应区分：

```text
candidate coverage:
  positive 是否进入 R100/R500/R1000

ranking quality:
  positive 是否进入 top10/top20/top100，并按什么顺序出现

sparse cost:
  postings/query、accumulators/query、query/doc L0、DF concentration
```

### 4.3 Policy ranking

`policy ranking` 指应用某个 score-policy 或 safety rule 后的最终排序，例如：

```text
baseline_score_bm25_sae + alpha * qwen_zscore + demotion-cap
```

在 SPLARE raw model eval 中，policy ranking 可指：

```text
raw SPLARE sparse score ranking
BM25 + SPLARE fusion ranking
latent-BM25 ranking
SPLARE + demotion-cap final ranking
```

### 4.4 Latent feature / atom / latent term

在旧项目中通常叫 `atom`；在 SPLARE/Latent Terms 里更准确地叫：

```text
latent feature
latent vocabulary dimension
latent term
```

建议统一字段名：

```text
dim_id: int32
weight: float32
```

并在 human-facing report 中同时保留：

```text
atom_id / latent_feature_id / dim_id
```

### 4.5 raw_l0 / pooled_l0 / pruned_l0

```text
raw_l0:
  token-level SAE encoder 输出聚合前或聚合后的原始非零数量，视实现需明确。

pooled_l0:
  sequence-level pooling 后的非零 latent feature 数量。

pruned_l0:
  Top-K pruning 后最终进入 index 或 query 的非零数量。
```

报告中必须同时记录三者，否则无法区分：

```text
encoder 本身稀疏
pooling 后 feature explosion
Top-K 强行截断
```

### 4.6 Positive / pseudo-positive / confirmed-negative / CN-T0

```text
qrel positive:
  数据集官方 judged positive。

pseudo_positive:
  非官方 qrel，但经过规则或审计认为可能/确实相关。

adjudicated strong pseudo:
  人工或高置信审计后认为应当强保护的 pseudo-positive。

confirmed_negative:
  clean-label 流程确认的负例。

CN-T0:
  teacher 不兼容或高风险 stress set，用于检查 policy 是否推高
  broad-topic、entity-confusion、weak-qrel、partial-relevance 等危险候选。
```

### 4.7 Promotion / demotion / crossing

```text
promotion:
  doc 在新 ranking 中比 baseline 更靠前。

demotion:
  doc 在新 ranking 中比 baseline 更靠后。

crossing:
  doc 越过另一个原本排在它前面的 doc。
```

很多 noharm 失败本质是 unsafe crossing。

---

## 5. Gate 指标说明

### 5.1 demotion-cap

#### 定义

`demotion-cap` 是 safety operator，不是普通 metric。它限制新 ranking 不能过度破坏 baseline 前排结构。

M208 canonical policy：

```text
policy_id: demotion_cap_zscore_top20_to20_top100_to100
source: baseline_score_bm25_sae + 3.20 * qwen_zscore
rule:
  preserve baseline top20 inside top20
  preserve baseline top100 inside top100
```

#### 计算逻辑

对 query `q`：

```text
B20(q)  = baseline top20 doc set
B100(q) = baseline top100 doc set
F(q)    = final ranking after demotion-cap
```

通过条件：

```text
B20(q)  subset_of top20(F(q))
B100(q) subset_of top100(F(q))
```

#### 在 SPLARE 中的使用

SPLARE raw first-stage model 可以先不加 demotion-cap，以便测真实 retrieval ability。进入 promotion review 或替代 production ranking 时，应评估：

```text
raw SPLARE ranking
SPLARE + BM25 fusion
SPLARE/fusion + demotion-cap
```

如果 raw SPLARE 有 lift，但 demotion-cap 后 lift 归零，则说明 lift 依赖 unsafe crossing。

### 5.2 already_good retention

#### 定义

衡量 baseline 已经排进 top-k 的 qrel positives 是否仍留在 top-k。

对 cutoff `K`：

```text
Eligible_K = {(q,d): d is qrel positive and rank_baseline(q,d) <= K}
Pass_K     = {(q,d) in Eligible_K: rank_policy(q,d) <= K}
already_good@K = |Pass_K| / |Eligible_K|
```

#### hard gate

```text
already_good@10  = 1.0
already_good@20  = 1.0
already_good@100 = 1.0
```

#### SPLARE 解释

如果 SPLARE 提高 R@100 但 already_good@10/@20 下降，说明它通过推迟已有强 positive 获取平均 gain，不可 promotion。

### 5.3 CN-T0 stress

#### 定义

CN-T0 stress 衡量新 ranking 是否推高高风险 teacher-failure / ambiguity docs。

常见 taxonomy：

```text
qrel_positive_weak
entity_confusion
lexical_overlap
broad_topic_overlap
candidate_partial_relevance
```

#### 计算逻辑

```text
CN-T0 promoted@K = count of CN-T0 rows where:
  rank_baseline(q,d) > K or missing
  and rank_policy(q,d) <= K
```

#### hard gate

```text
CN-T0 promoted@10  = 0
CN-T0 promoted@20  = 0
CN-T0 promoted@100 = 0
```

#### SPLARE 解释

Latent sparse features 如果过于 generic，可能推高 broad-topic 或 entity-confusion docs。CN-T0 stress 是检测 high-DF generic latent 伤害的关键指标。

### 5.4 pseudo retention

#### 定义

衡量 qrel 不完整条件下，已确认应保护的 pseudo-positive 是否被新 ranking 保住。

建议分层：

| 层级 | gate 角色 |
| --- | --- |
| adjudicated strong pseudo | hard gate |
| rule strong pseudo | monitor / dev diagnostic |
| weak pseudo | monitor |
| topical | usually ignore / monitor |
| unknown | 不进入 hard gate |

#### hard gate

```text
adjudicated strong pseudo retention = 1.0
```

#### SPLARE 解释

如果 SPLARE 训练使用 raw qrel-only supervision，可能把真实相关但未标注的 docs 当作 negative。pseudo retention 防止模型利用 label incompleteness 制造假提升。

### 5.5 top20/top100 first-positive noharm

#### 定义

query-level 指标，衡量每个 query 的首个 qrel positive 是否被延后。

```text
r0(q) = rank of first qrel positive in baseline
r1(q) = rank of first qrel positive in policy
pass if r1(q) <= r0(q)
```

#### scoped hard gate

```text
top20 scope:
  eligible queries = {q: r0(q) <= 20}
  pass if r1(q) <= r0(q)

top100 scope:
  eligible queries = {q: r0(q) <= 100}
  pass if r1(q) <= r0(q)
```

Hard gate：

```text
first_positive_top20  = 1.0
first_positive_top100 = 1.0
```

Monitor-only：

```text
first_positive_global_monitor
```

### 5.6 SPLARE promotion hard gate 推荐

对任何进入 promotion review 的 SPLARE / latent sparse retriever，应报告：

```text
already_good@10  = 1.0
already_good@20  = 1.0
already_good@100 = 1.0

first_positive_top20  = 1.0
first_positive_top100 = 1.0

adjudicated_strong_pseudo_retention = 1.0

CN-T0 promoted@10  = 0
CN-T0 promoted@20  = 0
CN-T0 promoted@100 = 0

MRR@10 delta  >= 0
MRR@20 delta  >= 0
MAP@100 delta >= 0
NDCG@10 delta >= 0
NDCG@20 delta >= 0
Recall@100 delta >= 0
```

Monitor-only：

```text
first_positive_global_monitor
rule/all pseudo retention
weak/topical pseudo views
domain-level deltas
worst query regressions
latency p50/p95/p99
encoder throughput
postings/query
accumulators/query
DF gini / top1% postings share
```

---

## 6. 已迁移和保留资产

### 6.1 可保留资产

原计划列出的以下资产适合保留：

```text
scripts/research_sae_m110_full_corpus_index_eval.py
scripts/research_sae_prepare_official_beir_dataset.py
scripts/research_sae_m160_pae_geometry_probe.py
scripts/research_sae_m160_followup_geometry_probe.py
scripts/research_sae_m160_p0_report.py
scripts/run_ii42_m160a_next_p0_fixed_eval.sh
scripts/run_ii42_m160a_next_beir_local_smoke.sh
scripts/run_ii42_m160a_beir_compare_local.sh
```

以及 official BEIR canonical data / baseline JSON。

### 6.2 额外建议迁入的 read-only assets

不建议迁移 M207/M208 的 training / adapter scripts，但建议迁入以下只读文件或生成等价 artifact：

```text
m208 hard gate definitions
already_good manifest or derivation script
CN-T0 stress manifest and taxonomy
adjudicated strong pseudo manifest
first-positive contract
M208 canonical policy metrics summary
```

理由：SPLARE 是 first-stage retriever，但只要它要进入产品 ranking，就必须用相同 noharm 口径评估。

### 6.3 不应迁移的资产

```text
M207b / Stage17C training checkpoints
M207b pairwise warm-start objectives
M208c fitted adapter as active model
Qwen shadow/live eval runtime branch as default dependency
旧工作区未提交训练脚本
```

这些只能作为经验教训引用，不作为新分支执行资产。

---

## 7. 当前 baseline 和 eval 指标

### 7.1 Continuity baseline 的角色

M130/M160A continuity surface 可作为内部 continuity reference，但不能作为模型选择主 gate。原因：它和 official BEIR/MTEB-like eval 不完全一致，且旧路线的 cost 很重。

旧结果显示：BM25+SAE 在 continuity surface 上可以超过 dense，但 official BEIR partial 上 dense 仍领先。因此 SPLARE 的主 gate 应切到 official BEIR / representative MTEB retrieval subsets。

### 7.2 主质量指标

建议固定：

```text
NDCG@10
NDCG@20
MRR@10
MRR@20
MAP@100
Recall@20
Recall@100
Precision@10
```

### 7.3 主成本指标

```text
encoder latency/query
encoder latency/doc
retrieval latency/query
index build time
index bytes
doc pruned_l0
query pruned_l0
postings/query
accumulators/query
DF gini
top1% postings share
```

必须区分：

```text
model encoding cost
sparse retrieval cost
rerank/fusion cost
```

SPLARE 论文报告的低 retrieval latency 不应被误解为包含 LLM encoding latency。

---

## 8. PAE / Geometry Probe 转译

| PAE idea | 旧项目含义 | SPLARE / Latent Terms 转译 |
| --- | --- | --- |
| GSQ | dense-hit / BM25+SAE-miss、SAE@1000 coverage | latent top-k 是否覆盖 qrel positives；是否保留 dense/SPLADE hits |
| SSC | query-doc shared atom contribution | latent shared contribution、positive/negative margin、feature DF / IDF |
| LPC | dense-neighbor query active atom Jaccard | paraphrase/query-neighbor latent stability、rank drift |
| eRank | atom usage/fanout/dead atom | feature usage、Top-K saturation、query/doc L0、index posting concentration |

新增建议：

```text
Zipf fit / term distribution:
  检查 latent features 是否近似 term-like。

BM25-vs-dot delta:
  判断 latent features 更适合 BM25 还是 sparse dot。

head-feature pruning sensitivity:
  top 0.1% / 1% high-DF features 是否主要是 generic noise。

feature explanation audit:
  promoted positive 和 CN-T0 false promotion 是否共享 broad latent features。
```

---

## 9. 分阶段研究计划：修订版

### Phase 0: branch hygiene and artifact freeze

目标：固定新分支、资产边界和执行合同。

任务：

```text
1. 验证 base_commit 和 worktree clean state。
2. 迁移 eval / PAE / BEIR scripts。
3. 迁移 read-only gate definitions 和 stress manifests。
4. 把旧 mutation checkpoints 标记为 forbidden parent。
```

验收：

```text
git status only contains approved docs/scripts
old workspace untouched
M207b/Stage17C checkpoints not referenced as parent
M208 gate assets available read-only
```

### Phase 1: model / SAE contract and encoder smoke

目标：先不训练，建立 SPLARE-style encoder contract。

推荐模型顺序：

```text
1. Gemma-2-2B + Gemma Scope residual SAE
   purpose: lowest-cost smoke

2. Llama-3.1-8B + Llama Scope residual SAE
   purpose: quality path / paper-aligned path
```

统一 sparse vector artifact：

```text
id: query_id or doc_id
kind: query | doc
model_id
backbone_layer
hook_point
sae_id
pooling_method
dimensions:int32[]
weights:float32[]
raw_l0
pooled_l0
pruned_l0
top_k
text_hash
encoder_config_hash
created_at
```

必须新增 checks：

```text
hidden_state shape matches SAE input dim
activation sign convention verified
SAE output nonnegative or transform documented
pooling transform documented
Top-K ties deterministic
text truncation length recorded
```

验收：

```text
scifact/nfcorpus small sample vectors produced
query/doc pruned_l0 controlled
same config re-run deterministic
no DiffSAE checkpoint dependency
```

### Phase 1A: latent-BM25 scoring audit before training

目标：低成本判断 scoring 是否是旧路线瓶颈。

Scoring variants：

```text
sparse dot
IDF-weighted dot
latent-BM25
latent-BM25 with sqrt/log activation transform
latent-BM25 with head-feature pruning
BM25 + latent score fusion
```

验收：

```text
If latent-BM25 > sparse dot:
  scoring mismatch is likely; prioritize BM25/index path.

If both fail:
  feature source/pooling/training likely bottleneck.
```

### Phase 2: generic sparse-vector evaluator

目标：把 evaluator 从 DiffSAE checkpoint evaluator 改成通用 weighted sparse vector evaluator。

任务：

```text
1. 读取 precomputed query/doc sparse vectors。
2. 支持 exact sparse dot。
3. 支持 latent-BM25 / IDF-weighted scoring。
4. 输出 standard metrics + cost + noharm gates。
5. 支持 deterministic config hash。
```

Config hash 必须包含：

```text
model
layer
hook_point
SAE
pooling
activation transform
Top-K
truncation length
corpus/query split
LoRA adapter hash, if any
index config
```

验收：

```text
scifact/nfcorpus same config two runs identical
SPLARE/BM25/dense/old SAE baselines same table output
M208 gate metrics can be computed when manifests are available
```

### Phase 3: baselines before training

目标：先建立强 sparse baselines，避免 SAE enthusiasm。

必须对比：

```text
BM25
Dense
BM25+dense fusion
old SAE / BM25+old SAE reference
no-train SPLARE
SPLADE or SPLADE-like sparse baseline
BGE-M3 sparse / hybrid baseline if available
Latent Terms-style BM25 over SAE features
```

验收：

```text
If SPLADE/BGE-M3 is much stronger and cheaper:
  prioritize generic weighted sparse index over SPLARE training.

If no-train SPLARE is near old SAE reference:
  proceed to Phase 4.

If no-train SPLARE is poor but latent-BM25 shows signal:
  inspect token-level feature source before LoRA.
```

### Phase 4: SPLARE distillation smoke

目标：复现最小可行 SPLARE training，不进入产品 gate。

训练合同：

```text
SAE parameters: frozen
LLM parameters: LoRA only
attention: bidirectional enabled, if reproducing paper path
adaptation: masked-next-token adaptation stage, if feasible
retrieval loss: teacher distribution KL
sparsity loss: FLOPS-style lambda_q / lambda_d
teacher: Qwen/BGE/cross-encoder score distribution over train/dev candidates
negative pool: positive + hard negatives
eval pooling: Top-K query/doc
```

训练数据边界：

```text
train/dev only for hyperparameters
heldout only for final gate
official test qrels never enter training
M130/M160 rows may be hard-negative source only
CN-T0 and pseudo manifests are eval/stress only unless separately approved
```

Smoke 设置：

```text
1k-2k steps first
checkpoint/LoRA saved as experimental only
no SAE weight writes
no doc vector mutation outside run artifact
```

collapse checks：

```text
raw_l0 / pooled_l0 / pruned_l0
feature DF
query/doc active dimensions
top1% postings share
dead latent features
high-DF generic latent concentration
score scale drift
```

验收：

```text
LoRA improves NDCG/MRR/MAP over no-train SPLARE
no L0 or DF collapse
retrieval cost remains sparse-vector-like
no early noharm regression on B0 smoke
```

### Phase 5: representative BEIR validation with noharm gates

数据集顺序：

```text
B0 smoke:
  scifact
  nfcorpus

B1 representative:
  fiqa
  scidocs
  cqadupstack
  trec-covid
  msmarco canary

B2 full BEIR15:
  only after B1 pass
```

对比对象：

```text
BM25
Dense
BM25+dense fusion
old BM25+SAE reference
no-train SPLARE
trained SPLARE
Latent Terms-style scoring
SPLADE/BGE-M3 sparse baseline
```

硬验收：

```text
B1 macro >= M160A C6 official partial reference, or clearly improves a target slice
NDCG@10 or MAP@100 close to dense
no top-rank regression if Recall@100 improves
already_good / first-positive / pseudo / CN-T0 gates pass for promotion candidate
cost near SPLARE-style sparse vector target, not old million-postings shape
```

### Phase 6: ii42 sparse index path

目标：只有模型证明有效后，再进入系统实现。

统一 index contract：

```text
dim_id -> [(doc_id_or_ctid, weight)]
score_dot = sum(q_weight * d_weight)
score_idf = sum(q_weight * d_weight * idf(dim))
score_bm25_latent = BM25 over latent dimensions
```

实现顺序：

```text
1. SQL / sidecar exact index
2. exact top-k accumulator
3. impact/block-max safe pruning
4. Seismic/SINDI-inspired approximate sparse MIPS only after exact stable
```

原则：

```text
C/native index must not bind to SPLARE-specific model.
It should accept generic weighted sparse vectors.
SPLADE/BGE-M3/future SAE vectors must remain valid inputs.
```

---

## 10. 第一轮执行建议

下一步不启动训练。先做：

```text
1. 写 splare_encode smoke CLI contract。
2. 把 m110 evaluator 拆成 precomputed sparse vector evaluator。
3. 在 docker 中验证 Gemma Scope 或 Llama Scope SAE loading。
4. scifact/nfcorpus 生成 no-train SPLARE vectors。
5. 同时跑 sparse dot、IDF dot、latent-BM25 三个 scoring variants。
6. 输出 quality + cost + noharm diagnostic。
```

第一轮停止条件：

```text
SAE/LLM 组合无法在 GPU/内存中稳定 encode
hidden-state shape 和 SAE input 不匹配
no-train vectors L0 或 DF 极端异常
evaluator 需要大规模依赖旧 DiffSAE checkpoint
latent-BM25 和 sparse dot 都没有可解释 signal
```

第一轮通过后，才进入 LoRA distillation smoke。

---

## 11. 决策门

### 11.1 继续 SPLARE 的最低条件

```text
B0 smoke reproducible
sparse vector cost 明显优于旧 BM25-SAE postings 形态
no-train or small-LoRA SPLARE 在至少一个 official BEIR 小集上接近旧 SAE reference
PAE/geometry probe 无 high-DF feature collapse
latent-BM25 / dot 至少一条 scoring path 有稳定信号
```

### 11.2 停止或转向 generic sparse baseline

```text
SPLADE/BGE-M3 sparse baseline 质量明显领先且工程更容易落地
SPLARE 只能通过无界 L0 或极高 doc Top-K 获得质量
LoRA distillation 重复 top-rank regression 或 feature collapse
训练/推理成本超过 ii42 可接受范围
noharm gates 在 B1/B2 持续失败
```

### 11.3 进入 promotion review 的条件

```text
quality:
  MRR/NDCG/MAP nonnegative vs selected production baseline
  Recall@20/100 nonnegative or clearly justified

safety:
  already_good@10/20/100 = 1.0
  first_positive_top20/top100 = 1.0
  adjudicated strong pseudo retention = 1.0
  CN-T0 promoted@10/20/100 = 0

cost:
  postings/query within target
  top1% postings share acceptable
  encoder latency and index latency separately measured

repro:
  config hash stable
  split leakage audit pass
  heldout not used for threshold/model selection
```

---

## 12. 推荐报告模板

每次 SPLARE / Latent Terms eval 至少报告：

```text
run_id:
branch:
commit:
model_id:
sae_id:
layer:
hook_point:
pooling_method:
activation_transform:
query_top_k:
doc_top_k:
score_function:
index_config_hash:
corpus_split:

main_metrics:
  MRR@10:
  MRR@20:
  NDCG@10:
  NDCG@20:
  MAP@100:
  Recall@20:
  Recall@100:
  Precision@10:

cost_metrics:
  encoder_ms_query_p50/p95:
  encoder_ms_doc_avg:
  retrieval_ms_p50/p95:
  index_bytes:
  postings_per_query:
  accumulators_per_query:
  query_l0_raw/pooled/pruned:
  doc_l0_raw/pooled/pruned:
  DF_gini:
  top1pct_postings_share:

hard_gates:
  already_good@10:
  already_good@20:
  already_good@100:
  first_positive_top20:
  first_positive_top100:
  adjudicated_strong_pseudo_retention:
  CN-T0_promoted@10:
  CN-T0_promoted@20:
  CN-T0_promoted@100:

monitor_only:
  first_positive_global:
  rule_all_pseudo_retention:
  weak_topical_views:
  worst_query_regressions:
  domain_level_deltas:
  feature_explanations_sample:
```

---

## 13. 常见误区

### 13.1 把 Top-K 当成成本保证

Top-K 只保证 vector L0 上限，不保证 postings/query 低。高-DF latent features 仍可能造成巨大 fanout。必须测 DF / postings / accumulators。

### 13.2 把 no-train SPLARE 当论文结果

论文强结果来自 LoRA training、FLOPS loss、Top-K inference、模型/层选择和训练 recipe。No-train 只是 smoke / diagnostic。

### 13.3 把 dot product 当唯一 scoring

SPLARE 论文主 scoring 是 sparse dot；Latent Terms 显示某些 SAE latent features 更适合 BM25。项目应同时评估 dot、IDF dot、latent-BM25。

### 13.4 忽略 model encoding latency

SPLARE 的 sparse index retrieval 可以很快，但 LLM encoding 成本仍然存在。报告必须分开写 encoder latency 和 retrieval latency。

### 13.5 不迁移 noharm gate

即使 SPLARE 是 first-stage retriever，只要它要进入产品 ranking，就必须接受 M208 gate。不能只报 BEIR macro。

### 13.6 在 heldout 上调 Top-K / BM25 / alpha

heldout 只能 final gate。Top-K、BM25 k1/b、activation transform、fusion alpha、threshold 都必须在 train/dev 选定。

---

## 14. 最终建议

1. 保留当前 SPLARE 新分支方向，但将文档升级为 **SPLARE + Latent Terms + noharm gate** 的联合研究合同。
2. 第一轮不要训练，先做 encoder smoke + generic sparse-vector evaluator + latent-BM25 scoring audit。
3. M207/M208 训练和 adapter 资产不迁移，但 noharm gate definitions 和 stress manifests 应 read-only 迁入。
4. Phase 4 才允许 LoRA distillation，并补充 bidirectional attention / masked-next-token adaptation 选项。
5. 任何 SPLARE 结果进入 promotion review 前，都必须通过 already_good、CN-T0、pseudo、first-positive 和 top-rank noharm gate。

一句话结论：

```text
SPLARE 方向值得继续，但不是旧 SAE mutation 的延续；
它应被当作新的 latent sparse retriever 研究分支，
先验证 latent feature vocabulary 与 scoring/index contract，
再训练 LoRA，并始终用 M208 noharm gate 做最终约束。
```

---

## 15. 参考资料

- Learning Retrieval Models with Sparse Autoencoders. arXiv:2603.13277. https://arxiv.org/abs/2603.13277
- Latent Terms: Dense Retrievers Contain Trivially Extractable BM25-ready Zipfian Vocabularies. arXiv:2605.29384. https://arxiv.org/html/2605.29384v1
- Interpret and Control Dense Retrieval with Sparse Latent Features. NAACL 2025. https://aclanthology.org/2025.naacl-short.58/
- Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2. https://arxiv.org/abs/2408.05147
- Llama Scope: Extracting Millions of Features from Llama-3.1-8B with Sparse Autoencoders. https://arxiv.org/abs/2410.20526
