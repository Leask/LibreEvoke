# II-42 M160A SAE 下一阶段执行计划

版本：2026-06-05
目标：在 fixed-profile full-corpus evaluation 上，使 BM25+SAE / SAE 检索能力稳定超过 direct dense baseline，而不是单纯提高与 dense cosine 的相似度。

---

## 0. 当前结论与执行原则

### 0.1 当前主线判断

当前最有价值的 clean 主线不是复杂 C6，也不是 teacher-KL / reconstruction / complement 主导的版本，而是：

```text
simple_fused_qrel_ce + low_recall_regularizer
```

现有消融显示：

```text
b2-recall020-broad-step12000
```

是当前 clean broad-init 路线中最值得作为下一阶段 base 的 checkpoint。它在自动 best fixed eval 上优于 clean 9000-step `b2-recall020`，同时 postings touched 更低。

关键事实：

```text
b2-recall020-broad-step12000-best12000
BM25+SAE MRR@20      0.342874
BM25+SAE MAP@100     0.167841
BM25+SAE NDCG@10     0.249029
BM25+SAE R@100       0.345412
SAE R@100            0.344541
SAE postings touched 1,982,764.9
```

同时需要保留一个重要注意事项：`b2-recall020-broad-step12000-best12000` 与单独 `step12000` checkpoint tensor 相同，但 fixed eval 的 BM25+SAE top-rank 指标存在重跑差异。因此进入新阶段前，必须先做 deterministic re-eval / ranking hash / bootstrap CI。

### 0.2 对 `multi_ce` 的命名修正

后续计划中的 `multi_ce` 不再指复杂 C6 的多目标模式，而是指 simple C6 成功的主目标：

```text
L_fused_qrel_ce = multi-positive CE(BM25+SAE fused scores, qrels)
```

标准主 loss 应写成：

```text
loss = simple_fused_qrel_ce + small_recall + optional_regularizer
```

不要写成或理解成：

```text
complex_C6 = multi_ce + high_recall + teacher_KL + complement + scale_regularization
```

复杂 C6 的问题不在于 multi-positive CE，而在于多个强约束同时拉扯 sparse latent geometry。

### 0.3 下一阶段优先级

新的优先级调整为：

```text
P0  评估卫生与 dense 同表基线
P1  query/doc 非对称化：doc frozen + query-side adapter
P2  query adapter 上的 selective REPA
P3  recall020 附近窄 sweep，作为 baseline control
P4  atom relation graph / query-time atom expansion
P5  dense-error / dense-blind 数据挖掘
P6  late-stage 低权重 cost regularizer
```

理由：query/doc 非对称化最容易实现，变量最少，不需要重建 doc index，而且当前 probe 已经显示 query 侧 atom 使用不足：

```text
b2-recall020-broad-step12000 follow-up
query_live_atoms      10362
query_dead_atom_ratio 0.3676
doc_live_atoms        14898
dead_doc_atom_ratio   0.0907
```

因此第一优先级应是提高 query 侧 intent 表达，而不是立刻引入 atom-pair scoring。

---

## 1. 固定路径、基线与评估 profile

### 1.1 固定环境变量

```bash
export WORKSPACE=/home/huoju/Work/II-42-dev
export RUNTIME_ROOT=/home/huoju/leask
export RUNS_ROOT=/home/huoju/leask/runs
export LOG_ROOT=/home/huoju/leask/logs

export TRAIN_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows
export EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
export EVAL_CORPUS=/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus

export INIT_BROAD=/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt
export SIMPLE_C6=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt
export MAIN_B2_RECALL020=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-v1/bm25sae_stageb_best.pt
export MAIN_BROAD12000=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt

export FIXED_EVAL_ROOT=/home/huoju/leask/runs/ii42-m160a-next-fixed-eval-v1
export GEOMETRY_ROOT=/home/huoju/leask/runs/ii42-m160a-next-geometry-v1
```

### 1.2 固定 eval profile

所有模型必须用同一 profile 评估：

```text
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
score_fusion_sae_weight=1.0
score_fusion_bm25_weight=0.45
top_k=100
fusion_normalize_sae=true
```

除非某个实验明确测试 dynamic query-k，否则 doc side 和 index side 固定不变。

### 1.3 必须同表比较的 checkpoint

```text
1. dense-only baseline
2. BM25+dense baseline
3. simple_c6
4. b2-recall020
5. b2-recall020-broad-step12000
6. b2-finalhard005             # low-cost control
7. b2-saehard010               # lowest-fanout sparse geometry control
8. b2-recall050-teacherkl005   # recall-control / continuity control
```

如果 direct dense baseline 当前没有同 profile 结果，P0 必须先补齐。否则后续“超过 dense”的判断没有有效参照。

### 1.4 标准训练 loss 参数

所有新训练默认继承 simple C6 的干净目标：

```text
--fusion-normalize-sae
--weighted-row-sampling
--freeze-fusion-scales
--initial-sae-scale 1.0
--initial-bm25-scale 0.45

--loss-multi-ce 1.0
--loss-recall 0.20
--loss-single-ce 0.0
--loss-teacher-kl 0.0
--loss-complement 0.0
--loss-final-hard-pairwise 0.0
--loss-sae-hard-pairwise 0.0
--loss-reconstruction 0.0
--loss-k-budget 0.0
--loss-scale-regularization 0.0
```

如果某个实验添加新 regularizer，必须显式写出所有其他 loss 仍为 0，避免继承复杂 C6 默认值。

### 1.5 标准评估产物

每个 run 完成后必须生成：

```text
<fixed_eval_output>/m110_full_corpus_index_eval.json
<fixed_eval_output>/m110_full_corpus_rankings.jsonl
<fixed_eval_output>/bm25sae_miss_taxonomy.json

<geometry_output>/pae_rankings_top100/geometry_matrix.json
<geometry_output>/followup/<run_key>/m160_followup_geometry_probe.json
```

同时刷新矩阵：

```bash
python3 scripts/research_sae_m160_ablation_matrix.py \
  --eval-root $FIXED_EVAL_ROOT
```

---

## 2. P0：评估卫生与 dense 同表基线

### 2.1 目的

先确认当前最强 clean checkpoint 的真实位置，避免继续在不稳定指标或不同 profile 上做决策。

### 2.2 必做任务

#### P0.1 deterministic re-eval

对以下 checkpoint 做至少 3 次 deterministic fixed-profile eval：

```text
simple_c6
b2-recall020
b2-recall020-broad-step12000
```

每次输出：

```text
ranking_hash
metric_json_hash
config_hash
num_queries
num_docs
num_ranked_docs
```

如果相同 checkpoint 的 SAE-only 指标一致但 BM25+SAE top-rank 不一致，需要检查：

```text
1. tie-break 是否稳定；
2. BM25 score loading 是否稳定；
3. accumulator 排序是否使用非确定性遍历；
4. JSONL rankings 是否存在未排序或 equal-score 随机顺序；
5. full eval 是否读取了 checkpoint 内 scale，还是外部 fixed scale。
```

#### P0.2 dense 同表

补齐：

```text
dense-only
BM25+dense
```

要求：

```text
same query set
same qrels
same corpus
same top_k=100
same MRR@20 / MAP@100 / NDCG@10 / R@100 definition
```

最终表必须包含：

```text
checkpoint/model
BM25+X MRR@20
BM25+X MAP@100
BM25+X NDCG@10
BM25+X R@100
X-only MRR@20
X-only MAP@100
X-only R@100
serving cost proxy
```

其中 dense 的 cost proxy 可以记录：

```text
ANN candidate count
embedding dimension
index type
latency if available
memory if available
```

#### P0.3 bootstrap CI

对以下指标做 query bootstrap：

```text
MRR@20
MAP@100
NDCG@10
R@100
SAE R@100
SAE R@1000
```

输出：

```text
mean
95% CI
paired delta vs dense
paired delta vs b2-recall020-broad-step12000
```

### 2.3 P0 通过条件

进入 P1 的条件：

```text
1. b2-recall020-broad-step12000 的 fixed eval 可复现，或已定位并修复非确定性；
2. dense-only / BM25+dense 同表结果存在；
3. 已确认当前与 dense 的差距主要来自哪个指标：MRR、MAP、NDCG、R@100 或 cost。
```

如果 P0 发现 `b2-recall020` 比 `b2-recall020-broad-step12000` 更稳定，则 P1 的 base 改为 `b2-recall020`，但仍保留 broad12000 作为对照。

### 2.4 P0 执行结果（2026-06-05）

产物位置：

```text
/home/huoju/leask/runs/ii42-m160a-next-fixed-eval-v1
/home/huoju/leask/runs/ii42-m160a-next-geometry-v1
/home/huoju/leask/runs/ii42-m160a-next-fixed-eval-v1/_p0_report/p0_bootstrap_report.md
/home/huoju/leask/runs/ii42-m160a-next-fixed-eval-v1/_p0_report/p0_bootstrap_report.json
/home/huoju/leask/runs/ii42-m160a-next-fixed-eval-v1/_p0_report/ablation_matrix.md
```

确定性结论：

```text
simple_c6                         3/3 ranking_hash / metric_json_hash / config_hash stable
b2-recall020                      3/3 ranking_hash / metric_json_hash / config_hash stable
b2-recall020-broad-step12000      3/3 ranking_hash / metric_json_hash / config_hash stable

num_queries     886
num_docs        993336
num_ranked_docs 616262
```

同表主结果：

| model | BM25+X MRR@20 | BM25+X MAP@100 | BM25+X NDCG@10 | BM25+X R@100 | X-only R@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense-only | 0.290405 | 0.152180 | 0.224386 | 0.313172 | 0.313172 |
| BM25+dense | 0.290096 | 0.149776 | 0.223604 | 0.317108 | 0.313172 |
| simple_c6 | 0.323818 | 0.162957 | 0.241249 | 0.333429 | 0.337832 |
| b2-recall020 | 0.323808 | 0.163112 | 0.241832 | 0.342200 | 0.342714 |
| b2-recall020-broad-step12000 | 0.326678 | 0.168120 | 0.245840 | 0.345398 | 0.344541 |
| b2-finalhard005 | 0.323438 | 0.163252 | 0.239729 | 0.338213 | 0.338679 |
| b2-saehard010 | 0.319764 | 0.163069 | 0.240611 | 0.337397 | 0.338120 |
| b2-recall050-teacherkl005 | 0.324000 | 0.163699 | 0.241643 | 0.341406 | 0.344263 |

bootstrap 结论：

```text
b2-recall020-broad-step12000 BM25+SAE vs dense-only
MRR@20  delta=+0.036273  95% CI [+0.021166, +0.051633]
MAP@100 delta=+0.015940  95% CI [+0.007815, +0.024515]
NDCG@10 delta=+0.021453  95% CI [+0.012596, +0.030642]
R@100   delta=+0.032227  95% CI [+0.019788, +0.044751]

b2-recall020-broad-step12000 SAE R@1000
mean=0.492822  95% CI [0.467792, 0.518227]
delta vs dense@1000=+0.051765  95% CI [+0.038035, +0.065736]
```

P0 判定：

```text
通过。broad12000 fixed eval 非确定性已通过稳定 tie-break / ranking hash 复现验证解决。
P1 base 继续使用 b2-recall020-broad-step12000。
当前相对 dense 的 gap 不是负 gap；BM25+SAE 在 MRR/MAP/NDCG/R@100 上均显著高于 dense-only 和 BM25+dense。
后续优化重点从“追上 dense”改为在保持 broad12000 主指标的同时降低 fanout/cost，或继续提高 MAP/R@100。
```

---

## 3. P1：query/doc 非对称化

### 3.1 目的

让 query 侧学到更适合 intent 表达的 atom activation，而 doc index 保持不变。当前 query 侧 live atoms 明显少于 doc 侧，说明共享 SAE 对 query 分布可能过于保守。

### 3.2 总体约束

```text
doc_sae = frozen base SAE
query_sae = base SAE + query-only adapter
doc index = 不重建或重建后 hash 等价
fusion scale = frozen 1.0 / 0.45
main loss = simple_fused_qrel_ce + recall020
```

第一轮不要训练完整 separate query SAE。先只训练 query 侧小参数，降低变量数量。

### 3.3 代码改动

新增或修改以下模块：

```text
QueryAdapterSAE
QueryBiasAdapter
QueryBiasTempAdapter
QueryLoRAAdapter
```

接口目标：

```python
query_sae = QueryAdapterSAE(base_sae, adapter=...)
doc_sae = frozen_base_sae
retriever = DifferentiableSparseRetriever(query_sae=query_sae, doc_sae=doc_sae, ...)
```

新增 CLI flags：

```text
--query-doc-asymmetry true
--freeze-doc-sae true
--freeze-base-query-sae true|false
--train-query-adapter-only true

--query-adapter none|bias|bias_temp|lora
--query-adapter-rank 16
--query-adapter-alpha 16
--query-adapter-dropout 0.0
--query-temperature-mode scalar|per_atom
```

实现细节：

#### A. query bias

```text
query_logits = base_encoder(x_q) + b_q
```

新增参数：

```text
b_q: 16384
```

#### B. query bias + temperature

```text
query_logits = (base_encoder(x_q) + b_q) / tau_q
```

可选：

```text
tau_q = scalar
tau_q = per-atom positive vector
```

#### C. query LoRA / low-rank adapter

```text
query_logits = W_base x_q + alpha/r * B(A x_q) + b_q
```

推荐 rank：

```text
r=16
r=32
```

新增参数估算：

```text
r=16: 约 278K
r=32: 约 557K
```

相对 33.6M SAE 参数很小。

### 3.4 单元测试 / sanity checks

每个 adapter run 启动前必须通过：

```text
1. doc_sae parameters require_grad=false；
2. doc encoded atoms hash 与 base checkpoint 相同，或差异为 0；
3. query encoded atoms 与 base checkpoint 存在非零差异；
4. fusion scale 固定为 1.0 / 0.45；
5. all non-target losses 显式为 0；
6. metadata 写入 adapter 类型、rank、alpha、trainable parameter count。
```

### 3.5 实验矩阵

base checkpoint 优先使用：

```text
$MAIN_BROAD12000
```

如果 P0 发现 broad12000 eval 非确定性未解决，则改用：

```text
$MAIN_B2_RECALL020
```

第一批 P1 run：

```text
p1-qasym-bias
p1-qasym-bias-temp-scalar
p1-qasym-lora-r16
p1-qasym-lora-r32
```

建议训练设置：

```text
steps=6000
eval_every=1000
save_checkpoint_steps=1000,3000,6000
batch_size=10
candidate_k=160
loss_multi_ce=1.0
loss_recall=0.20
```

如果 6000 steps 仍持续上升，再追加：

```text
p1-qasym-best-continue-step9000
```

### 3.6 运行命名

```text
ii42-m160a-next-p1-qasym-bias-v1
ii42-m160a-next-p1-qasym-bias-temp-scalar-v1
ii42-m160a-next-p1-qasym-lora-r16-v1
ii42-m160a-next-p1-qasym-lora-r32-v1
```

### 3.7 评估指标

主指标：

```text
BM25+SAE MRR@20
BM25+SAE MAP@100
BM25+SAE NDCG@10
BM25+SAE R@100
```

query-side 指标：

```text
query_live_atoms
query_dead_atom_ratio
query_hit@100
query_hit@1000
query_active_atom_jaccard
query_weighted_sparse_cosine
```

成本指标：

```text
SAE postings touched
accumulator entries
top1% postings share
doc DF Gini
```

### 3.8 P1 通过条件

主线候选条件：

```text
BM25+SAE MRR@20 >= base + 0.002
或 BM25+SAE MAP@100 >= base + 0.0015
且 BM25+SAE R@100 不低于 base - 0.001
且 SAE postings touched <= base * 1.10
且 query_dead_atom_ratio 下降
```

强候选条件：

```text
同时超过 dense-only 或 BM25+dense 的对应主指标，且 bootstrap CI 不跨 0。
```

淘汰条件：

```text
MRR/MAP 下滑，query_live_atoms 上升但 R@100 不升；
或 query_hit 上升但 postings touched > 1.15x；
或只提升 candidate-row metric，不提升 full-corpus fixed eval。
```

### 3.9 P1 产出

```text
1. p1_qasym_matrix.md/json
2. 每个 adapter 的 trainable parameter count
3. doc index hash / query activation diff hash
4. 最佳 p1 checkpoint
5. 是否继续 P2 selective REPA 的决策
```

---

## 4. P2：query adapter 上的 selective REPA

### 4.1 目的

利用 dense embedding teacher 作为局部 latent geometry regularizer，但不复制 dense ranking。已有 teacher-KL 单项和组合项显示：teacher 类信号能改善 coverage / continuity，但容易损害 final fused ranking。因此新 REPA 必须是选择性的、低权重的、中间层的。

### 4.2 REPA 与 teacher-KL 的区别

不要做：

```text
global teacher KL over all candidate docs
final fused score KL to dense ordering
large teacher weight
```

要做：

```text
local reliable-neighborhood alignment
pre-topk logits / adapter hidden alignment
qrel-conflict masking
small weight + warmup/decay
```

### 4.3 样本 mask

对每个 query 的 candidate docs 构造三类集合：

```text
P_pos:
  qrel positive docs

P_reliable_dense:
  dense top-k 中未标注为 hard negative、且不与 qrel 冲突的 docs

N_excluded:
  qrel hard negatives
  dense high-score false positives
  BM25 false positives
  当前 SAE false positives
```

Selective REPA 只在：

```text
P_pos ∪ P_reliable_dense
```

内对齐局部关系，不约束 `N_excluded` 的 dense ordering。

### 4.4 loss 形式

第一版实现两个候选，优先实现 A。

#### A. local relation REPA

在 batch 内计算 dense teacher 相似度：

```text
s_dense(q, d) = cosine(e_q, e_d)
```

计算 SAE 或 query-adapter 侧局部相似度：

```text
s_sae(q, d) = sparse_score(q, d)
```

只在 reliable mask 上做温度归一化：

```text
p_dense = softmax(s_dense / T)
p_sae   = softmax(s_sae / T)
L_repa  = KL(stopgrad(p_dense) || p_sae)
```

约束：

```text
不包含 hard negatives
不包含 qrel 冲突样本
不作用于最终 BM25+SAE fused score
```

#### B. latent activation REPA

对 query adapter 的 pre-topk logits 做局部稳定约束：

```text
h_q = query_adapter_pretopk_logits(x_q)
```

目标不是重建 embedding，而是保持与可靠 positive/reliable docs 的 latent relation：

```text
L_repa = relation_loss(h_q, h_d_reliable)
```

其中 doc side frozen。

### 4.5 权重和 schedule

第一批只跑低权重：

```text
lambda_repa ∈ {0.002, 0.005, 0.010}
```

schedule：

```text
warmup_steps=1000
hold_until=3000
decay_to=0.0 by final step
```

训练总 loss：

```text
L = L_fused_qrel_ce
  + 0.20 * L_recall
  + lambda_repa(t) * L_selective_repa
```

### 4.6 实验矩阵

以 P1 最佳 adapter 为 base：

```text
p2-qasym-best-repa0002
p2-qasym-best-repa0005
p2-qasym-best-repa0010
```

如果 P1 全部失败，但仍想验证 REPA，可对 `b2-recall020-broad-step12000` 跑无 adapter REPA：

```text
p2-base-repa0002
p2-base-repa0005
```

但这组优先级低于 query adapter REPA。

### 4.7 P2 通过条件

REPA 进入主线的条件：

```text
1. 相对 P1 best，MRR/MAP/NDCG 至少一项提升；
2. R@100 不下降；
3. query_hit@100 或 query_hit@1000 提升；
4. 不出现 b2-teacherkl005 那种 candidate metric 上升但 full-corpus MRR 下滑；
5. dense preservation 可以上升，但不能以 fused MRR/MAP 下降为代价。
```

如果 REPA 只提升：

```text
SAE R@1000
query_hit@1000
rank_drift
```

但不提升 BM25+SAE MRR/MAP，则保留为 recall-control / continuity-control checkpoint，不进入主线。

---

## 5. P3：recall020 附近窄 sweep

### 5.1 目的

确认 `loss_recall=0.20` 是否已经是最优甜点，或 true broad-init 12k 下更低/略高权重更好。

已有结果说明：

```text
loss_recall=0.20 优于 0.50 / 1.00 的最终 fused ranking
loss_recall=1.00 更像 dense，也有更深 SAE@1000，但 full-corpus fused ranking 不如 0.20
```

因此只做窄 sweep，不再大范围搜索。

### 5.2 实验矩阵

从 clean broad Stage-B initializer 出发：

```text
p3-recall012-step12000
p3-recall016-step12000
p3-recall020-step12000-control
p3-recall024-step12000
p3-recall030-step12000
```

训练配置：

```text
init_checkpoint=$INIT_BROAD
steps=12000
eval_every=1000
save_checkpoint_steps=3000,6000,9000,12000
loss_multi_ce=1.0
loss_recall ∈ {0.12,0.16,0.20,0.24,0.30}
all_other_losses=0.0
freeze_fusion_scales=true
```

### 5.3 P3 通过条件

替代当前 main 的条件：

```text
BM25+SAE MRR@20 或 MAP@100 超过 b2-recall020-broad-step12000；
R@100 不下降；
SAE postings touched 不高于 base * 1.05；
query_hit@100 不下降；
bootstrap paired delta 为正或接近显著。
```

如果所有 sweep 都不超过 `0.20`，冻结 `loss_recall=0.20`，后续不再调整 recall 权重。

---

## 6. P4：atom relation graph / query-time atom expansion

### 6.1 目的

突破当前 sparse score 的 diagonal 限制。

当前打分近似为：

```text
score(q,d) = Σ_i q_i * d_i
```

只有 query 和 doc 共享同一个 atom 时才有贡献。Phase 4 改成：

```text
score(q,d) = Σ_a Σ_b q_a * C_ab * d_b
where b ∈ neighbors(a)
```

即 query atom 可以命中少量 related doc atoms。

### 6.2 atom 数量和倒排索引影响

atom vocabulary 不增加，仍然是：

```text
n_features=16384
```

新增的是稀疏 relation edges：

```text
edges = 16384 * M
```

| M | 新增 atom 数 | 新增 relation edges | 理论 query terms 上限，query_k=96 |
|---:|---:|---:|---:|
| 2 | 0 | 32,768 | 288 |
| 4 | 0 | 65,536 | 480 |
| 8 | 0 | 131,072 | 864 |

第一轮只做：

```text
M=2
M=4
```

doc inverted index 不变。query-time expansion 流程：

```text
1. 编码 query active atoms；
2. 对每个 query atom a 查 C[a] 的 top-M related doc atoms；
3. 对 expanded doc atoms 查原有 postings list；
4. 用 q_a * C_ab * d_b 累加 doc score；
5. 继续使用 max_df_ratio / weight pruning / accumulator cap。
```

不能做：

```text
为每个 atom pair 建 virtual postings list
```

这会膨胀 index，第一轮没有必要。

### 6.3 C graph 训练方式

第一版 freeze SAE，只训练 C：

```text
base SAE frozen
query/doc encoding frozen
C trainable sparse adjacency
```

构造候选 edges：

```text
1. qrel positive pairs 的 query atom -> doc atom co-occurrence；
2. reliable dense neighborhood 的 query atom -> doc atom co-occurrence；
3. hard negatives 中高共现但错误的 atom pair 作为 negative suppression；
4. 保留 diagonal edge C_aa，初始化为 1.0。
```

训练目标：

```text
L = L_fused_qrel_ce_over_expanded_sparse_score
  + lambda_diag * ||C_offdiag||
  + lambda_neg * hard_negative_pair_suppression
```

建议初始：

```text
lambda_diag=0.01
lambda_neg=0.02
```

### 6.4 实验矩阵

```text
p4-atomgraph-m2-freeze-sae
p4-atomgraph-m4-freeze-sae
```

如果 P1/P2 得到明确 query adapter best，再加：

```text
p4-qasymbest-atomgraph-m2
p4-qasymbest-atomgraph-m4
```

### 6.5 评估与成本 gate

除了标准指标，必须记录：

```text
expanded_query_terms_mean
expanded_query_terms_p95
postings_touched_mean
postings_touched_p95
accumulator_entries_mean
accumulator_entries_p95
DF-capped expanded atom ratio
edge utilization entropy
```

成本 gate：

```text
M=2: SAE postings touched <= base * 1.30
M=4: SAE postings touched <= base * 1.50
```

质量 gate：

```text
BM25+SAE MRR@20 >= base + 0.003
或 MAP@100 >= base + 0.002
或 R@100 >= base + 0.004 且 MRR/MAP 不下降
```

如果 M=2 没有任何质量收益，不跑 M=8。
如果 M=4 质量提升但成本过高，回到 M=2 并做 edge pruning / DF-aware training。

---

## 7. P5：dense-error / dense-blind 数据挖掘

### 7.1 目的

C6 official dense-miss 主要在“dense 能找到但 BM25+SAE 没排好”的 surface 上训练。这个数据适合追 dense，但不一定适合超过 dense。

要超过 dense，需要加入 dense 本身会犯错的样本。

### 7.2 新数据集 D7

新建：

```text
ii42-m160a-stageb-direct-d7-dense-error-v1-candidate-rows
ii42-m160a-stageb-direct-d7-dense-error-v1-eval-candidate-rows
```

采样来源：

#### A. dense false positives

```text
dense top-k 高分
qrel negative 或 confirmed non-relevant
BM25/SAE/reranker 不支持
```

目的：让 SAE 学会背离 dense false-positive ordering。

#### B. dense miss but lexical/qrel positive

```text
BM25 命中
qrel positive
dense rank 很低或 miss
```

目的：补 dense 的 lexical-intent blind spot。

#### C. current SAE false positives

```text
当前 best SAE/BM25+SAE 排高
qrel negative 或 non-relevant
```

目的：直接压当前 sparse geometry 的错误 shared-atom relation。

#### D. dense/SAE disagreement rows

```text
dense 高、SAE 低
SAE 高、dense 低
BM25 高、dense/SAE 低
```

按 qrel 或人工/teacher-reranker 判定取样。

#### E. optional reranker positives

如果已有 cross-encoder / reranker：

```text
reranker high relevance
dense low rank
SAE low rank
```

这类样本尤其有利于超过 dense。

### 7.3 D7 row 配比

第一版建议：

```text
40% dense false positives
25% dense miss lexical positives
20% current SAE false positives
15% disagreement / reranker positives
```

每个 query 限制：

```text
positives >= 1
hard negatives >= 4
dense false positives >= 2 if available
BM25 false positives >= 2 if available
```

### 7.4 D7 训练配置

base 使用当前最佳 P1/P2/P4 checkpoint；如果前面都没有超过主线，则使用：

```text
b2-recall020-broad-step12000
```

loss：

```text
L = simple_fused_qrel_ce
  + 0.20 * recall_loss
  + 0.02 * negative_shared_atom_suppression
```

其中 `negative_shared_atom_suppression` 只压：

```text
current SAE false positives
dense false positives confirmed negative
BM25 false positives confirmed negative
```

不要压 qrel unknown。

### 7.5 D7 实验矩阵

```text
p5-d7-simple-recall020
p5-d7-simple-recall020-negshare002
p5-d7-mixed-c6d7-recall020
```

其中 mixed 训练 rows：

```text
70% C6 official dense-miss
30% D7 dense-error
```

如果 D7-only 提升 dense-error eval 但伤 C6 eval，则优先 mixed。

### 7.6 D7 评估

必须同时评估：

```text
1. 原 C6 eval rows
2. D7 heldout eval rows
3. full-corpus fixed eval
4. dense-error taxonomy
5. dense 同表 delta
```

D7 进入主线的条件：

```text
full-corpus BM25+SAE MRR/MAP 不低于当前 main；
D7 heldout 显著提升；
dense false-positive cases 明显减少；
R@100 不下降；
postings touched <= base * 1.10。
```

如果 D7 只改善 dense-error 但伤 full-corpus，可作为 specialized rerank / second-stage training data，不进入主 checkpoint。

---

## 8. P6：late-stage 低权重 cost regularizer

### 8.1 目的

已有结果显示：

```text
b2-finalhard005: quality drop 小，fanout 下降
b2-saehard010: fanout 和 DF 集中度最低，但主 ranking 不如 recall020
```

因此 hard-pairwise 不应作为主训练目标，但可以作为 late-stage cost regularizer。

### 8.2 实验矩阵

对当前最佳 checkpoint 做短程微调：

```text
p6-best-finalhard002-late2k
p6-best-finalhard005-late2k
p6-best-saehard002-late2k
p6-best-saehard005-late2k
```

训练：

```text
steps=2000
eval_every=500
loss_multi_ce=1.0
loss_recall=0.20
loss_final_hard_pairwise or loss_sae_hard_pairwise ∈ {0.002,0.005}
all_other_losses=0.0
```

### 8.3 P6 通过条件

只在以下情况下接受：

```text
postings touched 下降 >= 3%
BM25+SAE MRR@20 下降 <= 0.001
MAP@100 下降 <= 0.001
R@100 不下降超过 0.001
query_hit@1000 不下降
```

如果 quality 下降超过阈值，hard regularizer 仅作为 low-cost variant，不替代主模型。

---

## 9. 汇总决策表模板

每完成一个 phase，追加以下表。

### 9.1 full-corpus 表

| checkpoint | BM25+SAE MRR@20 | MAP@100 | NDCG@10 | R@100 | SAE MRR@20 | SAE MAP@100 | SAE R@100 | SAE R@1000 | postings | accum entries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | | | | | | | | | | |
| new | | | | | | | | | | |
| delta | | | | | | | | | | |

### 9.2 geometry 表

| checkpoint | query_live_atoms | dead_query_ratio | query_hit@100 | query_hit@1000 | rank_drift | atom_jaccard | top1% postings share | doc DF Gini |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | | | | | | | | |
| new | | | | | | | | |

### 9.3 dense delta 表

| model | vs dense MRR@20 | vs dense MAP@100 | vs dense NDCG@10 | vs dense R@100 | bootstrap 95% CI | decision |
|---|---:|---:|---:|---:|---|---|
| base | | | | | | |
| new | | | | | | |

---

## 10. 最终 checkpoint 选择规则

### 10.1 主模型优先级

```text
1. full-corpus BM25+SAE MRR@20 / MAP@100
2. NDCG@10
3. BM25+SAE R@100
4. SAE R@100 / SAE R@1000
5. query_hit@100 / query_hit@1000
6. postings touched / accumulator entries
7. top1% postings share / doc DF Gini
8. dense-error taxonomy
```

### 10.2 进入主线条件

一个新 checkpoint 可以替代当前 main，必须满足：

```text
MRR@20 或 MAP@100 明确超过当前 main；
NDCG@10 不下降；
R@100 不下降；
SAE postings touched 不超过 1.10x；
query-side utilization 有改善或不退化；
bootstrap paired delta 支持提升，不是单次重跑噪声。
```

### 10.3 保留为对照但不进主线的条件

```text
1. 只提升 SAE R@1000，但不提升 fused MRR/MAP；
2. 只更像 dense，但 full-corpus ranking 不升；
3. 只降低 fanout，但 MRR/MAP 明显下降；
4. 只提升 candidate-row metric，但 full-corpus 不升；
5. 只改善 local continuity，但 positive rank / R@100 不升。
```

---

## 11. 推荐执行顺序

### Week 1 / 第一执行批次

```text
P0.1 deterministic re-eval
P0.2 dense-only / BM25+dense 同表
P1.1 query bias
P1.2 query bias + scalar temperature
P1.3 query LoRA r16
P1.4 query LoRA r32
```

第一批结束后立即做 gating：

```text
如果 P1 有主线提升：进入 P2 selective REPA
如果 P1 无主线提升但 query utilization 改善：进入 P4 atom graph 前先分析 query cases
如果 P1 完全无效：优先 P4 atom graph，说明瓶颈可能不是 query activation
```

### Week 2 / 第二执行批次

```text
P2.1 best query adapter + REPA 0.002
P2.2 best query adapter + REPA 0.005
P2.3 best query adapter + REPA 0.010
P3.1 recall 0.16 / 0.24 control
```

### Week 3 / 第三执行批次

```text
P4.1 atom graph M=2 freeze SAE
P4.2 atom graph M=4 freeze SAE
P4.3 best qasym + atom graph M=2, only if P1 positive
```

### Week 4 / 第四执行批次

```text
P5.1 构造 D7 dense-error candidate rows
P5.2 D7 heldout eval rows
P5.3 mixed C6/D7 training
P6.1 late finalhard002 / saehard002 cost regularizer, only if needed
```

---

## 12. 明确不优先继续的方向

当前不建议继续投入：

```text
teacher_kl=0.03/0.15/0.30 形式的 global teacher KL
complement loss 单项加权
reconstruction loss 加权
unfreeze fusion scale 作为主训练方式
high recall >= 1.0
standalone hard-pairwise 主训练
full separate query/doc SAE 第一轮直接训练
M=8/M=16 atom graph 直接上大 expansion
```

原因：已有消融已经显示这些方向可能改善 dense-like 指标、deep recall、fanout 或 candidate metric，但没有稳定转化为 full-corpus BM25+SAE MRR/MAP/NDCG/R@100。

---

## 13. 每个 run 的执行记录模板

```text
run_key=
run_name=
phase=
base_checkpoint=
init_checkpoint=
train_rows=
eval_rows=
eval_corpus=
output_dir=
fixed_eval_output=
geometry_output=
started_at=
finished_at=
container=
clearml_task_id=

trainable_params=
frozen_params=
query_adapter_type=
query_adapter_rank=
query_adapter_alpha=
loss_multi_ce=
loss_recall=
loss_selective_repa=
loss_final_hard_pairwise=
loss_sae_hard_pairwise=
loss_reconstruction=
freeze_fusion_scales=
scale_sae=
scale_bm25=

best_step=
best_candidate_metric=
fixed_eval_ranking_hash=
full_eval_metrics=
geometry_metrics=
bootstrap_delta_vs_base=
bootstrap_delta_vs_dense=

decision=main_candidate|control|rejected|needs_rerun
reason=
```

---

## 14. 当前立即执行清单

按顺序执行：

```text
[x] 1. 对 b2-recall020-broad-step12000 做 3 次 deterministic fixed eval。
[x] 2. 补齐 dense-only 与 BM25+dense 同 profile eval。
[x] 3. 生成 bootstrap CI 与 ranking hash 报告。
[ ] 4. 实现 QueryAdapterSAE：bias / bias_temp / LoRA。
[ ] 5. 加 doc_sae frozen 与 query_sae adapter 的 sanity checks。
[ ] 6. 跑 p1-qasym-bias。
[ ] 7. 跑 p1-qasym-bias-temp-scalar。
[ ] 8. 跑 p1-qasym-lora-r16。
[ ] 9. 跑 p1-qasym-lora-r32。
[ ] 10. 生成 P1 matrix + geometry probe。
[ ] 11. 只对 P1 best 跑 selective REPA 0.002 / 0.005 / 0.010。
[ ] 12. 如果 P1/P2 无效，启动 atom graph M=2。
[ ] 13. 如果 M=2 有收益且成本可控，启动 M=4。
[ ] 14. 构造 D7 dense-error rows，进入超过 dense 的数据面训练。
```
