# SAE MTEB English Retrieval 弱项诊断与下一步计划

日期：2026-06-23

## 背景

本轮目标是把当前 II-42 SAE 检索模型放到 MTEB leaderboard 风格的英文
Retrieval 任务上做本地定位，暂不考虑官方提交。当前已经完成
`MTEB(eng, v2)` Retrieval 的 10 个 task 本地评估：

```text
ArguAna
CQADupstackGamingRetrieval
CQADupstackUnixRetrieval
ClimateFEVERHardNegatives
FEVERHardNegatives
FiQA2018
HotpotQAHardNegatives
SCIDOCS
TRECCOVID
Touche2020Retrieval.v3
```

评估入口和结果目录：

```text
script=scripts/research_sae_mteb_retrieval_eval.py
runner=scripts/run_mteb_eng_v2_historical_checkpoints_local_tmux.sh
run_root=/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1
summary=/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_report/history_checkpoint_comparison.json
```

本轮使用 PPLX embedding：

```text
model=perplexity-ai/pplx-embed-v1-0.6B
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
top_k=1000
```

参与对比的历史 checkpoint：

| Label | Checkpoint |
|---|---|
| `b2_recall020_broad_step12000` | `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt` |
| `m438a_wide_policy_ndcggap` | `/home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt` |
| `m150_a1_c6_dense_miss` | `/home/huoju/leask/runs/bm25sae-m150-a1-c6-official-dense-miss-v1/bm25sae_stageb_best.pt` |
| `simple_c6` | `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt` |

## 10-task Macro 结果

主指标为每个 task 的 `NDCG@10`，macro 为 10 个 task 均值。

| Checkpoint | BM25+SAE | SAE | Dense | BM25+Dense | BM25 |
|---|---:|---:|---:|---:|---:|
| `m150_a1_c6_dense_miss` | **0.53492** | 0.47950 | 0.57263 | 0.56647 | 0.39282 |
| `b2_recall020_broad_step12000` | 0.52722 | **0.48666** | 0.57263 | **0.58275** | 0.39282 |
| `simple_c6` | 0.52603 | 0.48474 | 0.57263 | 0.58275 | 0.39282 |
| `m438a_wide_policy_ndcggap` | 0.51969 | 0.47021 | 0.57263 | 0.58275 | 0.39282 |

结论：

1. `m150_a1_c6_dense_miss` 仍是 4 个历史 checkpoint 中最好的 `BM25+SAE`
   checkpoint，macro `0.53492`。
2. `b2_recall020_broad_step12000` 是最好的 SAE-only checkpoint，macro
   `0.48666`。这和 5-task 子集结论不同；新增的 CQADupStack、FEVER 和
   HotpotQA 对 `b2` 更友好。
3. 所有 SAE-only 和 BM25+SAE 结果仍低于 PPLX dense baseline。最佳
   BM25+SAE 比 dense 低 `0.03771`。
4. 最佳 BM25+SAE 比最佳 BM25+Dense 低 `0.04783`。当前 SAE 还没有替代 dense
   在 hybrid fusion 中的互补作用。
5. BM25-only macro `0.39282` 明显低于 SAE-only，但在 `TRECCOVID` 和
   `Touche2020Retrieval.v3` 上仍能暴露 SAE 的 lexical/topic recall 缺口。

## 分数据集结果

### BM25+SAE by checkpoint

| Dataset | `m150` | `b2` | `simple_c6` | `m438a` | Winner |
|---|---:|---:|---:|---:|---|
| ArguAna | **0.43275** | 0.41903 | 0.41948 | 0.41121 | `m150` |
| CQADupstackGamingRetrieval | 0.56157 | **0.57258** | 0.57074 | 0.56013 | `b2` |
| CQADupstackUnixRetrieval | **0.41442** | 0.41410 | 0.40944 | 0.39763 | `m150` |
| ClimateFEVERHardNegatives | **0.32982** | 0.31019 | 0.31665 | 0.30840 | `m150` |
| FEVERHardNegatives | 0.85643 | **0.86725** | 0.86086 | 0.86436 | `b2` |
| FiQA2018 | **0.47945** | 0.46087 | 0.46032 | 0.45883 | `m150` |
| HotpotQAHardNegatives | 0.69804 | **0.71973** | 0.71773 | 0.69952 | `b2` |
| SCIDOCS | 0.19577 | **0.20681** | 0.20653 | 0.20019 | `b2` |
| TRECCOVID | **0.67298** | 0.63318 | 0.61205 | 0.65248 | `m150` |
| Touche2020Retrieval.v3 | **0.70792** | 0.66843 | 0.68650 | 0.64416 | `m150` |

`m150` 在 6/10 个 task 上是最佳 BM25+SAE；`b2` 在 4/10 个 task 上胜出，
主要是 CQADupStack、FEVER、HotpotQA 和 SCIDOCS。

### SAE-only by checkpoint

| Dataset | `m150` | `b2` | `simple_c6` | `m438a` | Winner |
|---|---:|---:|---:|---:|---|
| ArguAna | **0.42401** | 0.40778 | 0.41013 | 0.39857 | `m150` |
| CQADupstackGamingRetrieval | 0.50346 | **0.53428** | 0.53422 | 0.50688 | `b2` |
| CQADupstackUnixRetrieval | 0.38646 | **0.38938** | 0.38534 | 0.36920 | `b2` |
| ClimateFEVERHardNegatives | **0.31592** | 0.29473 | 0.30329 | 0.28154 | `m150` |
| FEVERHardNegatives | 0.82195 | **0.83987** | 0.83743 | 0.82983 | `b2` |
| FiQA2018 | **0.46071** | 0.43921 | 0.43976 | 0.43577 | `m150` |
| HotpotQAHardNegatives | 0.56112 | **0.65165** | 0.65066 | 0.60423 | `b2` |
| SCIDOCS | 0.17619 | 0.19575 | **0.19729** | 0.19071 | `simple_c6` |
| TRECCOVID | **0.57632** | 0.55300 | 0.52602 | 0.56617 | `m150` |
| Touche2020Retrieval.v3 | **0.56882** | 0.56092 | 0.56322 | 0.51917 | `m150` |

SAE-only 的 checkpoint 选择不应只看 `m150`。如果目标是 representation 本身，
`b2` 更值得作为后续训练和 ablation 的第二个起点。

### Best SAE vs controls

| Dataset | Best SAE | SAE CKPT | Dense | BM25 | SAE - Dense | SAE - BM25 |
|---|---:|---|---:|---:|---:|---:|
| ArguAna | 0.42401 | `m150` | 0.45573 | 0.34200 | -0.03172 | +0.08201 |
| CQADupstackGamingRetrieval | 0.53428 | `b2` | 0.62516 | 0.47610 | -0.09088 | +0.05818 |
| CQADupstackUnixRetrieval | 0.38938 | `b2` | 0.47787 | 0.28531 | -0.08849 | +0.10407 |
| ClimateFEVERHardNegatives | 0.31592 | `m150` | 0.38527 | 0.13860 | -0.06935 | +0.17732 |
| FEVERHardNegatives | 0.83987 | `b2` | 0.91027 | 0.52576 | -0.07040 | +0.31411 |
| FiQA2018 | 0.46071 | `m150` | 0.51808 | 0.23755 | -0.05737 | +0.22316 |
| HotpotQAHardNegatives | 0.65165 | `b2` | 0.74637 | 0.56629 | -0.09472 | +0.08536 |
| SCIDOCS | 0.19729 | `simple_c6` | 0.22582 | 0.15042 | -0.02853 | +0.04687 |
| TRECCOVID | 0.57632 | `m150` | 0.75076 | 0.58265 | **-0.17444** | -0.00633 |
| Touche2020Retrieval.v3 | 0.56882 | `m150` | 0.63097 | 0.62349 | -0.06215 | **-0.05467** |

只看 SAE-only，最明显弱项是：

1. `TRECCOVID`：对 dense 差 `0.17444`，对 BM25 也略低。
2. `HotpotQAHardNegatives`、`CQADupstackGamingRetrieval`、`CQADupstackUnixRetrieval`：
   对 dense 差约 `0.088` 到 `0.095`。
3. `FEVERHardNegatives`、`ClimateFEVERHardNegatives`、`Touche2020Retrieval.v3`：
   对 dense 差约 `0.062` 到 `0.070`。
4. `SCIDOCS` 对 dense gap 最小，但绝对分数最低，仍是需要单独处理的学术相关性任务。

### Best BM25+SAE vs dense controls

| Dataset | Best BM25+SAE | CKPT | Dense | BM25+Dense | Gap to Dense | Gap to BM25+Dense |
|---|---:|---|---:|---:|---:|---:|
| ArguAna | 0.43275 | `m150` | 0.45573 | 0.45439 | -0.02298 | -0.02164 |
| CQADupstackGamingRetrieval | 0.57258 | `b2` | 0.62516 | 0.62204 | -0.05258 | -0.04946 |
| CQADupstackUnixRetrieval | 0.41442 | `m150` | 0.47787 | 0.46138 | -0.06345 | -0.04696 |
| ClimateFEVERHardNegatives | 0.32982 | `m150` | 0.38527 | 0.36637 | -0.05545 | -0.03655 |
| FEVERHardNegatives | 0.86725 | `b2` | 0.91027 | 0.90026 | -0.04302 | -0.03301 |
| FiQA2018 | 0.47945 | `m150` | 0.51808 | 0.50827 | -0.03863 | -0.02882 |
| HotpotQAHardNegatives | 0.71973 | `b2` | 0.74637 | 0.77359 | -0.02664 | -0.05386 |
| SCIDOCS | 0.20681 | `b2` | 0.22582 | 0.21961 | -0.01901 | -0.01280 |
| TRECCOVID | 0.67298 | `m150` | 0.75076 | 0.80692 | -0.07778 | **-0.13394** |
| Touche2020Retrieval.v3 | 0.70792 | `m150` | 0.63097 | 0.71944 | **+0.07695** | -0.01152 |

Touche 是当前唯一一个 best BM25+SAE 超过 dense 的 task，但仍略低于
BM25+Dense。TRECCOVID 是 BM25+SAE 相对 BM25+Dense 的最大缺口。

## 任务形态统计

本地 materialized task 的基础统计如下。token 统计是 whitespace split 的粗粒度
形态指标，只用于判断 query/doc 长短，不作为模型指标。

| Dataset | Queries | Docs | Relevant / Query Mean | Query Tokens Mean | Doc Tokens Median |
|---|---:|---:|---:|---:|---:|
| ArguAna | 1401 | 8674 | 1.0 | 193.4 | 150 |
| CQADupstackGamingRetrieval | 1595 | 45301 | 1.4 | 9.0 | 70 |
| CQADupstackUnixRetrieval | 1072 | 47382 | 1.6 | 8.9 | 101 |
| ClimateFEVERHardNegatives | 1000 | 47416 | 3.0 | 20.0 | 182 |
| FEVERHardNegatives | 1000 | 163698 | 1.2 | 8.5 | 85 |
| FiQA2018 | 648 | 57638 | 2.6 | 10.9 | 90 |
| HotpotQAHardNegatives | 1000 | 225621 | 2.0 | 15.9 | 52 |
| SCIDOCS | 1000 | 25657 | 4.9 | 9.4 | 161 |
| TRECCOVID | 50 | 171332 | 493.5 | 10.6 | 168 |
| Touche2020Retrieval.v3 | 49 | 303732 | 34.9 | 6.6 | 185 |

## SAE 弱项任务形态

### 明显弱项 1：短 query、topic-level、多 relevant docs、高召回任务

代表：`TRECCOVID`、`Touche2020Retrieval.v3`。

这类任务 query 很短，但一个 query 对应很多 relevant documents：

```text
TRECCOVID: 50 queries, avg relevant/query=493.5
Touche: 49 queries, avg relevant/query=34.9
```

任务目标不是精确找到一个语义匹配答案，而是覆盖一个 topic 下的大量相关文档。
BM25 可以依靠 query keyword、IDF 和词面重复覆盖大量同主题文档；SAE-only
当前更像 dense geometry 的稀疏近似，容易把 topic surface 收窄到部分语义邻域，
导致召回面不足。

Touche 上 BM25 本身接近 dense：

```text
Touche BM25=0.62349, dense=0.63097, best SAE=0.56882
```

这解释了为什么 Touche 上 BM25 表现好：query 多是短争议议题标题，关键词判别性强，
相关文档也围绕同一组 topic anchors 展开。BM25+SAE 能到 `0.70792`，说明 SAE
有补充价值，但 SAE-only 没有充分保留 exact lexical anchors。

### 明显弱项 2：短问句 QA / forum QA 的 dense-neighbor ranking

代表：`CQADupstackGamingRetrieval`、`CQADupstackUnixRetrieval`、
`HotpotQAHardNegatives`。

这些任务的 query 较短，relevant/query 不高，但 dense 明显强于 SAE：

```text
CQADupstackGaming: best SAE - dense = -0.09088
CQADupstackUnix:   best SAE - dense = -0.08849
HotpotQA:          best SAE - dense = -0.09472
```

这里的问题不是 BM25 强，而是 SAE 压缩后缺少 dense 对 paraphrase、实体组合、
多跳线索和问答意图的细粒度排序能力。`b2` 在这类任务上明显好于 `m150`，说明
训练数据或 objective 的 recall-broad 配置确实影响了 QA-like retrieval。

### 明显弱项 3：claim / fact verification retrieval

代表：`FEVERHardNegatives`、`ClimateFEVERHardNegatives`。

FEVER 类任务 BM25 很弱，但 dense 很强，SAE 介于两者之间：

```text
FEVER:        best SAE=0.83987, dense=0.91027, BM25=0.52576
ClimateFEVER: best SAE=0.31592, dense=0.38527, BM25=0.13860
```

这类任务需要把 claim 映射到支持或反驳证据，往往涉及实体、事实关系和同义表达。
SAE 保住了一部分语义能力，但稀疏化后的 representation 还没有完全覆盖 dense
teacher 的事实匹配能力。

### 弱项 4：科学 citation / related-paper matching

代表：`SCIDOCS`。

SCIDOCS 的绝对分数低，best SAE 只有 `0.19729`，dense 为 `0.22582`。但 SAE
仍高于 BM25 `0.15042`，所以这里不是 lexical 任务，而是当前 SAE 对学术语义、
引用意图、术语实体结构的表达还不够。

SCIDOCS gap 不大，但它是不同问题：不应只靠 generic dense distillation，
需要 citation intent 和学术实体/术语结构。

### 相对不弱但仍低于 dense：ArguAna 和 FiQA

ArguAna 和 FiQA 上 SAE 明显高于 BM25：

```text
ArguAna: best SAE=0.42401 vs BM25=0.34200
FiQA:    best SAE=0.46071 vs BM25=0.23755
```

但仍低于 dense，说明 SAE 保住了一部分语义能力，但稀疏化后的表达容量、
query/doc active atom 分配和 ranking calibration 还没达到 dense 上限。

## 当前项目状态判断

当前项目已经具备三件关键基础设施：

1. `m110` full-corpus sparse evaluator 可以同时输出 BM25、dense、BM25+dense、
   SAE、BM25+SAE，以及 rankings JSONL。
2. `research_sae_mteb_retrieval_eval.py` 可以把 MTEB retrieval task materialize
   到现有 corpus format，并复用现有 evaluator。
3. 当前训练主线已经有多种 Stage-B objective、BM25-aware fusion scale、
   noharm loss、pairwise/listwise 变体、latent-BM25 / M310-style scoring 等基础。

因此下一阶段不应只继续做 checkpoint sweep 或 fusion weight sweep。当前证据更像
data/objective mismatch：

```text
SAE 对 short-topic / high-recall 的训练覆盖不足；
SAE 对 short-QA / multi-hop / fact-verification 的 dense-neighbor ranking 不足；
SAE 对 scientific related-paper 语义结构也不足；
固定 fusion 能缓解一部分问题，但不能改善 SAE-only 的 representation 弱项。
```

## 下一步改进思路

### 1. 构建弱项形态专用训练数据

建议新增一个 `MTEB weak-shape` 训练/验证 surface，不直接把当前 test 当训练集，
而是按任务形态构造同分布或邻近分布数据。

#### 1.1 Topic recall 数据

目标任务形态：`TRECCOVID`、`Touche`。

数据构造：

1. 从 TREC-COVID、Touche/Webis、TREC-DL、BEIR `webis-touche2020`、NFCorpus
   等有 topic/qrels 的语料抽取短 query topic。
2. 每个 query 保留多 positive，而不是只采一个 top positive。
3. Candidate pool 使用：

```text
BM25 top1000
PPLX dense top1000
BM25+dense top1000
当前 BM25+SAE top1000
```

4. 将 positives 分成三类：

```text
bm25_hit_positive
dense_only_positive
bm25_dense_overlap_positive
```

5. hard negatives 分成：

```text
lexical_false_positive: BM25 high but qrel=0
semantic_false_positive: dense high but qrel=0
topic_neighbor_negative: 同主题词但 stance / answer / entity 不匹配
```

训练样本应保留每 query 的多 positive 列表和 graded qrels，不要压扁成单一正例。

#### 1.2 Short-QA / multi-hop dense-neighbor 数据

目标任务形态：CQADupStack、HotpotQA、FEVER-like retrieval。

数据构造：

1. 从 CQADupStack train/dev、HotpotQA train/dev、FEVER train/dev 或邻近语料构造
   question/claim -> evidence positives。
2. Candidate pool 用 dense top1000、BM25 top1000、BM25+dense top1000 和当前
   SAE top1000 的 union。
3. positives 标记为：

```text
entity_overlap_positive
paraphrase_positive
multi_hop_bridge_positive
claim_evidence_positive
```

4. hard negatives 标记为：

```text
dense_false_positive: dense high but qrel=0
entity_confounder: entity overlap but relation wrong
lexical_false_positive: BM25 high but evidence wrong
bridge_missing_negative: multi-hop 中只满足一跳
```

这类数据的训练目标不是复制 BM25，而是减少 SAE 相对 dense 的语义排序损失。

#### 1.3 Lexical-anchor preservation 数据

目标任务形态：Touche-style strong keyword topics、TRECCOVID topic recall。

数据构造：

1. 为 query 提取 high-IDF terms 和 noun phrases。
2. 标记 documents 中是否覆盖这些 terms 或近似 phrase。
3. 对高 BM25 且 qrel positive 的 doc 加上 lexical anchor label。
4. 对高 BM25 但 qrel negative 的 doc 加上 lexical false-positive label。

这类数据的目的不是让 SAE 复制 BM25，而是让 SAE 学会保留“不可丢”的 topic
anchors，同时通过 qrels 区分 lexical false positives。

#### 1.4 Scientific related-paper 数据

目标任务形态：SCIDOCS。

数据构造：

1. 用标题/摘要 -> cited paper、co-citation、same venue/topic 的 pairs 构造 positives。
2. 从 dense top-k 中采 hard negatives，要求同领域但不同贡献/不同实体。
3. 从 BM25 top-k 中采 terminology-overlap negatives，要求共享术语但不相关。
4. 加入 title-only query、abstract-first-sentence query、citation-context query 三种 query view。

SCIDOCS 不应只靠 generic dense distillation；需要 citation intent 和学术实体/术语结构。

### 2. 修改训练目标

#### 2.1 Multi-positive coverage loss

当前弱项的核心之一不是 top1，而是每 query 有多个 positives 时的覆盖面。建议在
Stage-B 加入 query-local coverage objective：

```text
L = multi_ce + lambda_recall * positive_coverage_loss
```

coverage loss 关注：

```text
positive should enter SAE topK or BM25+SAE topK
not only one positive should be ranked high
```

在 TRECCOVID/Touche-style rows 上，positive sampling 应覆盖多个 relevant docs，
避免训练只学到一个代表性正例。

#### 2.2 BM25+dense teacher coverage

当前 `BM25+dense` 是 10-task 最强 control。训练时不应只蒸馏 dense，也应蒸馏
BM25+dense 的 candidate surface：

```text
teacher = union(PPLX dense topK, BM25+dense topK, qrel positives)
target = make SAE or BM25+SAE cover teacher positives
```

这样可以直接针对当前 gap：BM25+SAE 低于 BM25+dense。

#### 2.3 High-IDF lexical noharm

已有 noharm 目标没有解决 Q1 平台期，但可以换成更局部的 lexical noharm：

```text
If doc is qrel-positive and BM25-high because of high-IDF query anchors,
SAE score should not push it below lexical false positives.
```

这不是保护所有 BM25 positives，而是保护“高 IDF topic anchor 命中且 qrel
positive”的子集，主要服务 Touche/TREC-style topic tasks。

#### 2.4 Dense-neighbor listwise distillation

针对 CQADupStack、HotpotQA 和 FEVER 类任务，建议加入 listwise dense-neighbor
distillation：

```text
candidate_pool = dense topK union hard negatives union qrel positives
target_distribution = calibrated dense teacher scores, corrected by qrels when available
loss = KL / listwise CE over candidate_pool
```

重点不是让 SAE 与 dense 分数完全一致，而是让 dense top region 中的 relative
ordering 不被稀疏化破坏。

#### 2.5 Query-shape conditional objective

不同 query 形态需要不同损失权重：

| Query Shape | 特征 | 训练侧重点 |
|---|---|---|
| short-topic | query tokens < 12, relevant/query 高 | coverage, lexical anchor, recall |
| short-QA | query 短, positives 少, dense 强 | dense-neighbor listwise, entity/relation hard negatives |
| claim-verification | claim -> evidence | fact relation, entity disambiguation, dense teacher |
| long-argument | query 很长, positives 少 | semantic compression, contradiction/stance |
| citation | title/abstract/citation context | terminology + citation intent |

可以先不改模型结构，只在 data loader 中按 query shape 设 loss weights。

#### 2.6 Query-adaptive active-k / DF cap probe

当前 eval 固定：

```text
query_active_k=96
doc_active_k=96
max_df_ratio=0.12
```

短 topic query 可能需要更宽的 query expansion 或更强的 high-IDF atom 保留。建议做
一个只评估不训练的 probe：

```text
query_active_k: 64, 96, 128, 192
doc_active_k: 96
max_df_ratio: 0.08, 0.12, 0.20
```

如果 Touche/TRECCOVID 对 query_active_k 或 DF cap 很敏感，说明弱点部分来自
inference profile，而不是 checkpoint 本体。

### 3. 修改融合与校准

虽然本报告聚焦 SAE-only 弱项，但实际产品形态是 BM25+SAE。当前固定融合权重
不能适配所有 task：

```text
Touche: BM25+SAE 明显超过 dense
TRECCOVID: BM25+SAE 仍明显低于 BM25+dense
CQADupStack/HotpotQA: BM25+SAE 低于 dense 和 BM25+dense
FiQA/SCIDOCS: BM25+SAE 低于 dense
```

建议增加 query-adaptive calibration head，输入简单、可解释的 query/runtime 特征：

```text
query length
BM25 top score / score gap / entropy
SAE top score / score gap / entropy
BM25-SAE candidate overlap
high-IDF query term count
estimated relevant-cardinality bucket
```

输出：

```text
bm25_weight(q)
sae_weight(q)
optional dense-teacher-calibrated bias(q)
```

这可以先作为 frozen-SAE 后处理实验，用来判断问题是 SAE representation 还是
fixed fusion calibration。

## 优先实验路线

### P0：固定 10-task local eval gate

完整 10-task 已完成，后续训练应固定为本地回归 gate：

```text
10-task macro NDCG@10
SAE-only vs dense gap by task
BM25+SAE vs BM25+dense gap by task
task-shape taxonomy table
```

当前 gate baseline：

```text
best BM25+SAE macro = 0.53492  (m150_a1_c6_dense_miss)
best SAE macro      = 0.48666  (b2_recall020_broad_step12000)
dense macro         = 0.57263
best BM25+dense     = 0.58275
```

### P1：Weak-shape candidate root builder

新增一个数据构建脚本，生成 topic、short-QA、claim-verification、lexical、
citation 五类 rows：

```text
output=/home/huoju/leask/runs/ii42-mteb-weakshape-candidate-roots-v1
sources=Touche-like,TREC-COVID-like,CQADupStack-like,HotpotQA-like,FEVER-like,SCIDOCS-like
teacher=PPLX dense + BM25+dense
```

每行至少包含：

```text
query_id
doc_id
qrel_grade
bm25_rank/score
dense_rank/score
bm25_dense_rank/score
current_sae_rank/score
candidate_bucket
query_shape
high_idf_anchor_features
```

当前已经完成第一版本地实现：

```text
script=scripts/research_sae_mteb_weakshape_candidate_root.py
output=/home/huoju/leask/runs/ii42-mteb-weakshape-candidate-roots-v1
teacher_score_source=bm25_dense_score_fusion
source_top_k=200
max_candidates=192
max_qrel_positives_per_query=64
labels=m150_a1_c6_dense_miss,b2_recall020_broad_step12000
```

每个 label 输出：

```text
candidate_rows.jsonl
rich_candidate_rows.jsonl
quality_qrels.json
weakshape_candidate_summary.json
```

其中 `candidate_rows.jsonl` 尽量兼容现有 `m109/m130` candidate root loader；
`rich_candidate_rows.jsonl` 保留每个候选在 BM25、dense、BM25+dense、SAE、
BM25+SAE 中的 rank/score 和 bucket，主要用于审计和后续数据过滤。

验收结果：

| Label | Rows | Candidate / Row | Qrels Queries | Unique Candidate Docs | No-positive Rows | Pairwise Rows |
|---|---:|---:|---:|---:|---:|---:|
| `m150_a1_c6_dense_miss` | 8815 | 192 | 8815 | 451488 | 0 | 8815 |
| `b2_recall020_broad_step12000` | 8815 | 192 | 8815 | 451491 | 0 | 8815 |

按任务形态的 row 分布：

| Shape | Rows |
|---|---:|
| `short_qa_dense_neighbor` | 3667 |
| `claim_fact_verification` | 2000 |
| `long_argument` | 1401 |
| `citation_related_paper` | 1000 |
| `finance_semantic_qa` | 648 |
| `short_topic_high_recall` | 99 |

注意：当前 v1 为 rows-only 构建，没有复制 embedding JSONL。若要直接喂给
`m130` 训练，需要重跑 builder 加 `--write-embeddings`，或者按 label 过滤
`_shared/tasks/*/queries.jsonl` 和 `documents.jsonl` 后生成对应 root。

已经完成 training-ready root：

```text
output=/home/huoju/leask/runs/ii42-mteb-weakshape-training-ready-roots-v1
log=/home/huoju/leask/logs/mteb_weakshape_training_ready_v1.log
mode=shared_embeddings
```

该目录保留每个 label 各自的 `candidate_rows.jsonl` 和 `rich_candidate_rows.jsonl`，
但共用一份 embedding bank：

```text
_shared_embeddings/queries.jsonl      rows=8815
_shared_embeddings/documents.jsonl    rows=451676
m150_a1_c6_dense_miss/queries.jsonl   -> ../_shared_embeddings/queries.jsonl
m150_a1_c6_dense_miss/documents.jsonl -> ../_shared_embeddings/documents.jsonl
b2_recall020_broad_step12000/queries.jsonl   -> ../_shared_embeddings/queries.jsonl
b2_recall020_broad_step12000/documents.jsonl -> ../_shared_embeddings/documents.jsonl
```

现有 `m109/m130` loader 验收：

```text
candidate_k=80
max_rows=16
m150 kept_rows=16, missing_query_embedding=0, missing_doc_embedding=0
b2   kept_rows=16, missing_query_embedding=0, missing_doc_embedding=0
```

另做了一个 `m130` 1-step smoke train，只验证 root 可训练：

```text
output=/home/huoju/leask/runs/ii42-mteb-weakshape-m130-smoke-v1
train_root=.../m150_a1_c6_dense_miss
eval_root=.../b2_recall020_broad_step12000
steps=1
max_train_rows=8
max_eval_rows=8
candidate_k=80
device=cpu
status=ok
```

边界：这批 root 来自当前 MTEB local eval/test qrels。它适合作 canary、数据审计、
loss smoke 和训练管线验证；不应直接用来训练一个再回到同一 10-task gate 宣称提升的
模型。真正 P2 短训应优先构造邻近 train/dev split 或外部同形态数据 root。

### P2：从 `m150` 和 `b2` 各做短训

10-task 结果显示 `m150` 是最强 BM25+SAE，而 `b2` 是最强 SAE-only。下一组短训
不应只从 `m150` 出发，建议两条 init 都跑小规模 variant。

第一组短训只验证方向，不做大规模 sweep：

| Variant | 目标 |
|---|---|
| `weakshape_coverage02` | `multi_ce + 0.2 coverage` |
| `weakshape_dense_neighbor02` | short-QA / FEVER dense-neighbor listwise distillation |
| `weakshape_coverage_lexical02` | 加 high-IDF lexical noharm |
| `weakshape_teacher_union02` | 蒸馏 BM25+dense teacher union |

硬 gate：

```text
10-task BM25+SAE macro > 0.53492
10-task SAE macro > 0.48666
TRECCOVID SAE >= 0.57632
Touche SAE >= 0.56882
HotpotQA SAE >= 0.65165
CQADupstackGaming SAE >= 0.53428
CQADupstackUnix SAE >= 0.38938
SCIDOCS SAE >= 0.19729
ArguAna/FiQA no regression > 0.005
```

### P3：Frozen-SAE calibration probe

训练一个轻量 query-adaptive fusion head，不动 SAE checkpoint：

```text
init=m150_a1_c6_dense_miss,b2_recall020_broad_step12000
train=weakshape heldout train rows
eval=current 10-task local gate
```

如果 frozen calibration 能大幅逼近 BM25+dense，说明主要问题是 fusion/calibration；
如果不能，说明必须改 SAE representation 和 training data。

## 风险与注意事项

1. 不要直接用当前 MTEB test qrels 做训练；可以用它做 local canary/gate，
   但训练数据应来自邻近数据或 train/dev split。
2. Topic recall 任务容易被 BM25 dominance 掩盖。必须同时报告 SAE-only、
   BM25+SAE、BM25+dense，而不是只看最终 fusion。
3. 高召回任务不能只优化 MRR/top1。需要 Recall@100、NDCG@10、MAP@100 和
   per-query positive coverage。
4. 如果只加大 active-k，可能提升召回但显著增加 postings cost。所有 profile
   probe 都要同时记录 postings/accumulator。
5. SCIDOCS 的改进路线与 Touche/TRECCOVID 不同，不应把 scientific related-paper
   任务混进同一个 lexical noharm recipe 后直接判断失败。
6. `m150` 与 `b2` 的优势任务不同，后续训练如果只保留一个 init，可能误判数据或
   objective 的效果。

## 当前建议

下一步最有性价比的是：

```text
1. 固定当前 10-task gate 和 per-shape 诊断表；
2. 构建 weak-shape candidate roots；
3. 从 m150 和 b2 各做 4 个短训 variant；
4. 同步做 frozen-SAE query-adaptive calibration probe。
```

如果只做一个训练方向，优先选：

```text
BM25+dense teacher union + multi-positive coverage + dense-neighbor listwise + query-shape weighting
```

原因是它同时对应当前两个最大 gap：

```text
1. short-topic / high-recall 任务上 SAE-only coverage 不足；
2. short-QA / HotpotQA / FEVER 任务上 SAE 相对 dense-neighbor ranking 损失明显。
```

## 2026-06-23：realdata 小训练路径

当前 MTEB 10-task root 可做 canary，但它来自 gate/test 排名，不能作为真实提升证据。
因此已补一条非 test 的真实小训练路径：

```text
builder: scripts/research_sae_beir_weakshape_realdata_root.py
embed:   scripts/run_mteb_weakshape_realdata_v1_embed_tmux.sh
train:   scripts/run_mteb_weakshape_realdata_m150_small_train_tmux.sh
root:    /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v1
```

`realdata-v1` 使用本地 BEIR official 的 train/dev qrels 构建候选 root：

| Split | Rows | Docs | Queries | Shapes |
|---|---:|---:|---:|---|
| train | 1280 | 48126 | 1280 | HotpotQA/FEVER/FiQA/NFCorpus/SciFact |
| dev | 1024 | 43073 | 1024 | HotpotQA/FEVER/FiQA/NFCorpus |

候选构成是 qrel positives + sampled-pool BM25 hard negatives + random negatives，
每行 80 candidates。embedding 后会用候选集内 PPLX cosine 回填 `dense_scores`。
第一轮训练从 `m150_a1_c6_dense_miss` 初始化，跑 800 steps，只用 realdata dev
candidate-surface 判断是否值得进入完整 10-task MTEB gate。

这个实验的验收顺序：

```text
1. loader 能完整读取 train/dev，missing embedding = 0；
2. m150 init 在 realdata dev 上的 baseline 事件可复现；
3. 800-step 后 realdata dev 的 BM25+SAE / SAE candidate metrics 有提升；
4. 若 3 成立，再把新 checkpoint 跑完整 10-task MTEB gate。
```

### realdata-m150-small-v1 结果

第一轮 800-step 小训练已完成：

```text
run:  /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-m150-small-v1
init: /home/huoju/leask/runs/bm25sae-m150-a1-c6-official-dense-miss-v1/bm25sae_stageb_best.pt
best: /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-m150-small-v1/bm25sae_stageb_best.pt
best_step: 600
best_selection_metric: 1.692388
```

对比 step 1 baseline 与 best step 600：

| Slice | BM25+SAE Hit@10 base | BM25+SAE Hit@10 best | Delta | BM25+SAE MRR@10 base | BM25+SAE MRR@10 best | Delta | SAE Hit@10 base | SAE Hit@10 best | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 0.904297 | 0.909180 | +0.004883 | 0.785164 | 0.783209 | -0.001955 | 0.920898 | 0.926758 | +0.005859 |
| finance_semantic_qa | 0.875000 | 0.875000 | +0.000000 | 0.686286 | 0.678869 | -0.007417 | 0.902344 | 0.906250 | +0.003906 |
| short_topic_high_recall | 0.753906 | 0.773438 | +0.019531 | 0.492766 | 0.498941 | +0.006176 | 0.796875 | 0.812500 | +0.015625 |
| short_qa_dense_neighbor | 0.996094 | 0.996094 | +0.000000 | 0.977229 | 0.971300 | -0.005929 | 0.992188 | 0.996094 | +0.003906 |
| claim_fact_verification | 0.992188 | 0.992188 | +0.000000 | 0.984375 | 0.983724 | -0.000651 | 0.992188 | 0.992188 | +0.000000 |

判断：数据构建和训练链路可用，但当前 objective 只在 `short_topic_high_recall`
有一致提升；整体提升很小，并且 BM25+SAE 的 MRR 有轻微回退。这个 checkpoint
可以作为 pipeline smoke，不建议直接作为候选主线进入完整 10-task gate。
下一版应降低泛化风险：缩短 steps 或 early stop、减少 reconstruction/CE 过拟合，
增加 heldout split 或加入 MS MARCO/Quora 作为更稳定的 dense-neighbor proxy。

### realdata-m150-small-v2 结果

第二轮使用更保守的训练配方：降低学习率，缩短训练步数，去掉 reconstruction/k-budget，
降低 teacher KL 与 pairwise 项权重，取消 weighted row sampling。

```text
run:  /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-m150-small-v2
init: /home/huoju/leask/runs/bm25sae-m150-a1-c6-official-dense-miss-v1/bm25sae_stageb_best.pt
best: /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-m150-small-v2/bm25sae_stageb_best.pt
best_step: 250
best_selection_metric: 1.692468
```

对比 step 1 baseline 与 best step 250：

| Slice | BM25+SAE Hit@10 base | BM25+SAE Hit@10 best | Delta | BM25+SAE MRR@10 base | BM25+SAE MRR@10 best | Delta | SAE Hit@10 base | SAE Hit@10 best | Delta | SAE MRR@10 base | SAE MRR@10 best | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 0.904297 | 0.906250 | +0.001953 | 0.785434 | 0.786218 | +0.000784 | 0.920898 | 0.923828 | +0.002930 | 0.795631 | 0.797526 | +0.001894 |
| short_topic_high_recall | 0.757812 | 0.761719 | +0.003906 | 0.492152 | 0.497225 | +0.005073 | 0.796875 | 0.804688 | +0.007812 | 0.517240 | 0.526070 | +0.008829 |
| finance_semantic_qa | 0.871094 | 0.875000 | +0.003906 | 0.686026 | 0.684284 | -0.001742 | 0.902344 | 0.906250 | +0.003906 | 0.722707 | 0.719502 | -0.003206 |
| short_qa_dense_neighbor | 0.996094 | 0.996094 | +0.000000 | 0.977229 | 0.977034 | -0.000195 | 0.992188 | 0.992188 | +0.000000 | 0.969271 | 0.969271 | +0.000000 |
| claim_fact_verification | 0.992188 | 0.992188 | +0.000000 | 0.986328 | 0.986328 | +0.000000 | 0.992188 | 0.992188 | +0.000000 | 0.973307 | 0.975260 | +0.001953 |

判断：v2 比 v1 更适合作为后续小训练 recipe。它的整体收益略小于 v1 的
Hit@10 增益，但 BM25+SAE 和 SAE 的 overall MRR 都为正，`short_topic_high_recall`
仍是最稳定的受益 slice。风险是收益绝对值仍很小，而且 finance slice 的 SAE MRR
仍有轻微回退；因此它还不是一个可以直接宣称 10-task gate 会提升的 checkpoint。

下一步应把同一 v2 recipe 跑在 `b2_recall020_broad_step12000` 初始化上。原因是
10-task gate 中 `b2` 是最强 SAE-only checkpoint，且在 CQADupStack、FEVER、
HotpotQA、SCIDOCS 上更强；如果 realdata-v1 对 `b2` 也能稳定提升，再进入完整
10-task MTEB gate 更合理。

### realdata-b2-small-v2 结果

同一 conservative-v2 recipe 已跑在 `b2_recall020_broad_step12000` 初始化上：

```text
run:  /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-b2-small-v2
init: /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt
log:  /home/huoju/leask/logs/ii42_mteb_weakshape_realdata_b2_small_v2.log
best_step: 1
best_selection_metric: 1.691067
```

`events.jsonl` 共 11 个 eval event，最高 selection metric 就是 step 1 baseline。
后续训练没有超过初始化，step 500 为 `1.690360`。

| Slice | BM25+SAE Hit@10 base/best | BM25+SAE MRR@10 base/best | SAE Hit@10 base/best | SAE MRR@10 base/best |
|---|---:|---:|---:|---:|
| all | 0.904297 / 0.904297 | 0.786770 / 0.786770 | 0.924805 / 0.924805 | 0.799004 / 0.799004 |
| short_topic_high_recall | 0.769531 / 0.769531 | 0.490106 / 0.490106 | 0.824219 / 0.824219 | 0.524023 / 0.524023 |
| finance_semantic_qa | 0.855469 / 0.855469 | 0.686598 / 0.686598 | 0.882812 / 0.882812 | 0.711902 / 0.711902 |
| short_qa_dense_neighbor | 0.992188 / 0.992188 | 0.974284 / 0.974284 | 0.992188 / 0.992188 | 0.970508 / 0.970508 |
| claim_fact_verification | 1.000000 / 1.000000 | 0.996094 / 0.996094 | 1.000000 / 1.000000 | 0.989583 / 0.989583 |

判断：

1. `b2` baseline 在 realdata-v1 dev 上 SAE-only 更强：
   `SAE Hit@10=0.924805, MRR@10=0.799004`，均高于 m150-v2 的 step 1
   `SAE Hit@10=0.920898, MRR@10=0.795631`。
2. 但 conservative-v2 训练没有改善 `b2`，说明这套 objective/data 对已较强的
   SAE-only 起点没有提供额外泛化信号。
3. 当前不应因为 m150-v2 的小幅提升就直接投入完整 10-task gate；更合理的是先补
   realdata-v2，把数据本身做得更接近弱项任务。

下一步建议从数据而不是继续调 step/lr 开始：

```text
realdata-v2:
  add MS MARCO / Quora train-dev rows as short-QA dense-neighbor proxy
  increase short_topic_high_recall coverage beyond NFCorpus
  add per-query multi-positive coverage labels
  preserve dense top-k and BM25+dense top-k bucket labels in rich rows
```

训练侧先只保留 conservative-v2 作为 smoke recipe；等 realdata-v2 在 `m150` 和
`b2` 两个初始化上都出现非 step-1 的稳定 dev 改善，再跑完整 10-task MTEB gate。

### realdata-v2 构建状态

已新增 build launcher：

```text
script: scripts/run_mteb_weakshape_realdata_v2_build_tmux.sh
root:   /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v2
log:    /home/huoju/leask/logs/ii42_mteb_weakshape_realdata_v2_build.log
```

`realdata-v2` 在 v1 的 HotpotQA/FEVER/FiQA/NFCorpus/SciFact 基础上加入：

```text
MS MARCO train/dev -> short_qa_dense_neighbor train + dev
Quora dev          -> short_qa_dense_neighbor heldout dev proxy
```

本地 `quora/train`、`scifact/dev`、TREC-COVID、Touche、CQADupStack、SCIDOCS
都没有非 test qrels，因此没有用作真实训练来源。

构建结果：

| Split | Rows | Docs | Queries | Qrels | Shape Counts |
|---|---:|---:|---:|---:|---|
| train | 1536 | 61277 | 1536 | 4554 | short-QA 512, claim 256, finance 256, topic 256, citation 256 |
| dev | 1536 | 70127 | 1536 | 4634 | short-QA 768, claim 256, finance 256, topic 256 |

root 校验：

```text
train bad_len=0 no_pos=0
dev   bad_len=0 no_pos=0
```

embedding 命令与日志：

```text
session: ii42_mteb_weakshape_realdata_v2_embed
log:     /home/huoju/leask/logs/ii42_mteb_weakshape_realdata_v2_embed.log
model:   perplexity-ai/pplx-embed-v1-0.6B
```

embedding 已完成：

| Split | Documents | Doc Embed Time | Doc Rows/s | Queries | Query Embed Time |
|---|---:|---:|---:|---:|---:|
| train | 61277 | 1825.4s | 33.57 | 1536 | 5.6s |
| dev | 70127 | 1546.6s | 45.34 | 1536 | 5.2s |

dense score refresh 结果：

```text
train updated_rows=1536 missing_doc_rows=0 missing_query_rows=0
dev   updated_rows=1536 missing_doc_rows=0 missing_query_rows=0
root_size=1.2G
```

训练 loader 验收：

```text
train kept_rows=1536 dropped_rows=0 positive_at_zero_rate=0.02995
dev   kept_rows=1536 dropped_rows=0 positive_at_zero_rate=0.02799
```

### realdata-v2 小训练结果

继续使用 conservative-v2 recipe，分别从 `m150_a1_c6_dense_miss` 和
`b2_recall020_broad_step12000` 初始化。

#### m150 on realdata-v2

```text
run:  /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v2-m150-small-v2
best: /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v2-m150-small-v2/bm25sae_stageb_best.pt
best_step: 250
best_selection_metric: 1.783007
base_selection_metric: 1.781050
delta: +0.001957
```

| Slice | BM25+SAE Hit@10 | BM25+SAE MRR@10 | SAE Hit@10 | SAE MRR@10 |
|---|---:|---:|---:|---:|
| all | 0.936198 -> 0.936849 (+0.000651) | 0.844852 -> 0.846158 (+0.001306) | 0.947266 -> 0.949219 (+0.001953) | 0.849183 -> 0.850774 (+0.001591) |
| short_topic_high_recall | 0.757812 -> 0.761719 (+0.003906) | 0.491826 -> 0.498610 (+0.006783) | 0.796875 -> 0.800781 (+0.003906) | 0.517138 -> 0.524591 (+0.007453) |
| finance_semantic_qa | 0.871094 -> 0.871094 (+0.000000) | 0.685896 -> 0.687274 (+0.001378) | 0.902344 -> 0.910156 (+0.007812) | 0.722707 -> 0.724346 (+0.001638) |
| short_qa_dense_neighbor | 0.998698 -> 0.998698 (+0.000000) | 0.968354 -> 0.968896 (+0.000543) | 0.997396 -> 0.997396 (+0.000000) | 0.960648 -> 0.959497 (-0.001150) |
| claim_fact_verification | 0.992188 -> 0.992188 (+0.000000) | 0.986328 -> 0.984375 (-0.001953) | 0.992188 -> 0.992188 (+0.000000) | 0.973307 -> 0.977214 (+0.003906) |

判断：相比 realdata-v1，v2 的 m150 结果更合理。`short_topic_high_recall`
仍然是最稳定收益；finance 也从 v1 的 MRR 回退变成小幅正向。但 short-QA 的
SAE MRR 和 claim 的 BM25+SAE MRR 仍有轻微回退，说明 recipe 还不是全局稳健。

#### b2 on realdata-v2

```text
run:  /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v2-b2-small-v2
best: /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v2-b2-small-v2/bm25sae_stageb_best.pt
best_step: 250
best_selection_metric: 1.784012
base_selection_metric: 1.783758
delta: +0.000253
```

| Slice | BM25+SAE Hit@10 | BM25+SAE MRR@10 | SAE Hit@10 | SAE MRR@10 |
|---|---:|---:|---:|---:|
| all | 0.935547 -> 0.936198 (+0.000651) | 0.848211 -> 0.847814 (-0.000398) | 0.949870 -> 0.949870 (+0.000000) | 0.856259 -> 0.856267 (+0.000008) |
| short_topic_high_recall | 0.769531 -> 0.769531 (+0.000000) | 0.490431 -> 0.485874 (-0.004557) | 0.824219 -> 0.824219 (+0.000000) | 0.524023 -> 0.525358 (+0.001335) |
| finance_semantic_qa | 0.855469 -> 0.855469 (+0.000000) | 0.686598 -> 0.687629 (+0.001031) | 0.882812 -> 0.882812 (+0.000000) | 0.712032 -> 0.712698 (+0.000666) |
| short_qa_dense_neighbor | 0.996094 -> 0.997396 (+0.001302) | 0.972049 -> 0.972429 (+0.000380) | 0.997396 -> 0.997396 (+0.000000) | 0.970638 -> 0.969987 (-0.000651) |
| claim_fact_verification | 1.000000 -> 1.000000 (+0.000000) | 0.996094 -> 0.996094 (+0.000000) | 1.000000 -> 1.000000 (+0.000000) | 0.989583 -> 0.989583 (+0.000000) |

判断：`b2` baseline 本身更强，realdata-v2 训练只带来噪声级增益。它仍适合作
SAE-only 的强基线，但当前 conservative-v2 recipe 没有明显改进 `b2`。

综合判断：`realdata-v2 + m150` 是目前唯一有一致小幅正向信号的真实数据短训，
但收益仍小，不能直接视为 10-task gate 会提升。因此已继续做一次完整 10-task
local gate canary，只跑 `m150 realdata-v2 best`，验证这种真实数据信号是否能迁移
到 MTEB leaderboard-style tasks。

### realdata-v2 m150 完整 10-task canary

完整 gate 已完成：

```text
run:    /home/huoju/leask/runs/mteb-eng-v2-retrieval-realdata-v2-m150-canary-v1
report: /home/huoju/leask/runs/mteb-eng-v2-retrieval-realdata-v2-m150-canary-v1/_report/history_checkpoint_comparison.json
ckpt:   /home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v2-m150-small-v2/bm25sae_stageb_best.pt
label:  m150_realdata_v2_small_v2
```

第一次跑到 `Touche2020Retrieval.v3` 时 `doc_batch_size=2048` 触发 CUDA OOM；
已用 `doc_batch_size=1024` 重跑该 task 并完成汇总。最终 gate 口径使用
`mteb_retrieval_scores.json` 的 `ndcg_at_10`，即本地 MTEB-style 汇总口径。
`m110_full_corpus_index_eval.json` 中的 raw `ndcg@10` 把 qrels 当作 binary
relevance；Touche/TREC-COVID 这类 graded qrels task 上会高于最终汇总口径，
因此不作为本节主结论。

Macro 对比：

| Label | BM25+SAE | SAE | Dense | BM25+Dense | BM25 |
|---|---:|---:|---:|---:|---:|
| `m150_realdata_v2_small_v2` | 0.52893 | 0.47883 | 0.57263 | 0.55151 | 0.39282 |
| historical `m150_a1_c6_dense_miss` | **0.53492** | 0.47950 | 0.57263 | 0.56647 | 0.39282 |
| historical `b2_recall020_broad_step12000` | 0.52722 | **0.48666** | 0.57263 | **0.58275** | 0.39282 |

结论：`realdata-v2 m150` 没有通过完整 gate。相对历史 `m150`：

```text
BM25+SAE macro: 0.52893 vs 0.53492  delta=-0.00599
SAE macro:      0.47883 vs 0.47950  delta=-0.00067
```

按数据集对比历史 `m150`：

| Dataset | Canary BM25+SAE | Hist m150 BM25+SAE | Delta | Canary SAE | Hist m150 SAE | Delta |
|---|---:|---:|---:|---:|---:|---:|
| ArguAna | 0.43528 | 0.43275 | +0.00253 | 0.42429 | 0.42401 | +0.00028 |
| CQADupstackGamingRetrieval | 0.55970 | 0.56157 | -0.00187 | 0.50186 | 0.50346 | -0.00160 |
| CQADupstackUnixRetrieval | 0.39811 | 0.41442 | -0.01631 | 0.38594 | 0.38646 | -0.00052 |
| ClimateFEVERHardNegatives | 0.30454 | 0.32982 | -0.02528 | 0.31603 | 0.31592 | +0.00011 |
| FEVERHardNegatives | 0.83737 | 0.85643 | -0.01906 | 0.81886 | 0.82195 | -0.00309 |
| FiQA2018 | 0.43953 | 0.47945 | -0.03992 | 0.45895 | 0.46071 | -0.00176 |
| HotpotQAHardNegatives | 0.71547 | 0.69804 | +0.01743 | 0.56205 | 0.56112 | +0.00093 |
| SCIDOCS | 0.19446 | 0.19577 | -0.00131 | 0.17699 | 0.17619 | +0.00080 |
| TRECCOVID | 0.69669 | 0.67298 | +0.02371 | 0.57574 | 0.57632 | -0.00058 |
| Touche2020Retrieval.v3 | 0.70811 | 0.70792 | +0.00019 | 0.56755 | 0.56882 | -0.00127 |

对历史每 task 最优 checkpoint 来看，canary 只在 `ArguAna` 和 `TRECCOVID` 的
BM25+SAE 上超过历史 best；在 `HotpotQA` 虽高于历史 `m150`，但仍低于历史 `b2`。
SAE-only 基本没有实质提升。

这说明 realdata-v2 的 dev candidate-surface 小幅收益主要没有转化成 full-corpus
SAE representation 改善；BM25+SAE 的提升更像局部 fusion/score-scale 变化。
当前最大回退集中在：

```text
FiQA2018                 BM25+SAE -0.03992
ClimateFEVERHardNegatives BM25+SAE -0.02528
FEVERHardNegatives       BM25+SAE -0.01906
CQADupstackUnixRetrieval BM25+SAE -0.01631
```

因此该 checkpoint 不应替换历史 `m150_a1_c6_dense_miss`，也不应作为新的训练基线。
下一步不建议继续沿同一 conservative-v2 recipe 做更长训练；更合理的是转向两类
实验：

```text
1. frozen-SAE query-adaptive fusion/calibration probe：
   先判断 full gate 回退是否主要来自固定融合权重和 score-scale 漂移。

2. shape-conditioned objective：
   对 FiQA/FEVER/CQADupStack 这类回退 task 加强 dense-neighbor listwise loss，
   同时对 TRECCOVID/Touche 只保留 coverage/lexical-anchor 的局部收益，避免
   topic-recall 改善以牺牲 finance/fact/QA 排序为代价。
```
