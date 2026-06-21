可以采用，但需要按 Q1 的公平比较框架改写。你这份数据扩展计划的方向是对的：**Q1 如果只换 pretrain / scorer，而训练数据仍主要来自 C6 dense-miss surface，就很难判断 RLT-SAE 的真实质量上限。** 但是不能把它作为“直接混更多数据”的方案执行，否则会把数据收益、训练步数收益、Stage-B continuation 收益、scorer/gate 收益混在一起。

我建议把它改成一个独立子计划：

```text
RLT-SAE-Q1-DATA
= source-balanced data bank
+ typed hard-negative bank
+ noharm/failure-domain bank
+ frozen split / lineage tracking
+ matched Stage-B data ablation
```

结论是：

```text
采用，但要修改。
```

---

# 1. 这份数据计划中可以直接保留的判断

你提出的核心判断成立：

```text
当前数据面偏窄，不适合直接支撑 latent-BM25 / latent-term SAE 的质量上限探索。
```

原因不只是 query 数少，而是 RLT-SAE 的训练目标已经从 `sparse_dot coordinate geometry` 变成了：

```text
atom = latent term
doc activation = latent tf / evidence strength
query activation = query impact
score = BM25-style DF/IDF/tf saturation/length norm
```

这种设置确实比 simple_c6 更依赖跨域的 term statistics、head-tail 分布、high-DF false positive 模式和 fallback 域。项目内部 BM25 latent 报告已经证明 fixed-SAE latent-BM25 可行，但不能做 ungated global replacement；`nfcorpus`、`webis_touche2020` 是明确反例，`dbpedia_entity` 也有 top-rank 与 MAP/R@100 不一致的问题。

你提出的“补的是域、任务、失败模式和 candidate source 的多样性，而不是单纯更多 rows”也正确。M106A 已经说明只加大 qrel/pairwise pressure 无效；M106C 的正信号来自扩大 human-qrel / candidate surface，而不是继续调 loss 权重。  近期文献综述也支持这一点：LACONIC 类两阶段 sparse retrieval 经验更强调 supervision surface 和 hard-negative schedule，而不是单纯增加某个 loss。

---

# 2. 必须修改的地方

## 2.1 数据扩展不能直接并入主训练

原计划如果直接变成：

```text
new pretrain + new data + new scorer + new gate
```

会导致结果不可归因。Q1 的关键修正是“不把 fresh Stage-A 直接和 simple_c6 比”，同样也不能把“新数据”和“新 pretrain”混在一起判断。

应该做四个对照：

```text
A. old_init + old_data + identical Stage-B
B. old_init + new_data + identical Stage-B
C. new_init + old_data + identical Stage-B
D. new_init + new_data + identical Stage-B
```

这样才能回答：

```text
new_data 是否单独有效？
new_pretrain 是否单独有效？
new_pretrain 和 new_data 是否有交互增益？
```

否则即使 D 超过了 simple_c6，也不知道是数据、pretrain、scorer 还是训练预算带来的。

## 2.2 数据集要分角色，不要都进 train

你的数据列表基本合理，但角色需要更严格划分。

建议分为四类：

```text
Train:
  用于 Stage-A / Stage-B 训练。

Mining:
  用于 candidate source / hard negative source。

Gate-dev:
  用于 scorer/gate policy 选择。

Final-heldout:
  只用于最终质量验证，不参与训练、调参和 profile 选择。
```

例如：

```text
MS MARCO:
  适合作 weak supervision / hard-negative mining；
  不适合作高权重主监督。

TREC DL:
  更适合作 deep-qrel eval / gate-dev / heldout；
  不建议大量混入 train。

BRIGHT:
  更适合作 reasoning-heavy heldout stress；
  不建议第一轮进主训练。

NFCorpus / Webis:
  是 failure-domain / fallback-domain；
  不应该强迫 latent-BM25 在这些域全局胜出。
```

MS MARCO passage 数据很大，ir_datasets 说明它有 8.8M passages，且大多数 relevance judgments 很浅，通常每个 query 只有 1–2 个相关项；TREC Deep Learning track 提供更深 judgments。([IR Datasets][1])  所以 MS MARCO 适合提供 query 分布、weak positives 和 hard negatives，但不能压过多域 human qrels。

## 2.3 不能把 BEIR / MTEB 全量等权混入

BEIR 确实适合做 Q1 的多域来源。BEIR 官方描述它是 heterogeneous benchmark，包含 diverse IR tasks，并提供统一评估框架。([GitHub][2])  BEIR 论文也说明它包含 18 个公开 retrieval datasets，覆盖 fact checking、citation prediction、duplicate question retrieval、argument retrieval 等九类任务。([NeurIPS Proceedings][3])

但 BEIR 不应该“全量等权混入”。原因是不同 BEIR 子集的任务形态、qrel 深度、语料规模、BM25 强弱完全不同。Q1 应该按 task-type 和 failure-type 分层采样，而不是按原始 query 数采样。

建议：

```text
每个 task_type 有最大采样占比；
每个 dataset_id 有最大采样占比；
每个 failure_tag 有最低覆盖；
human qrel rows 高于 pseudo rows；
known failure domains 单独建 gate/noharm slice。
```

## 2.4 collection statistics 必须按 corpus/domain 记录

这是 latent-BM25 特有的问题。

不同数据集的 corpus 是不同 collection。`atom_df`、`atom_idf`、`doc_latent_length` 不能无脑跨 corpus 合并成一个全局统计，否则训练时学到的 IDF 可能和 eval/serving 时的 IDF 不一致。

每条 row 必须记录：

```text
corpus_id
dataset_id
domain_id
task_type
collection_size
atom_df_source
idf_scope
doc_length_scope
```

建议同时维护三套统计：

```text
local_idf:
  当前 corpus 内的 atom IDF。

domain_idf:
  同 domain family 聚合后的 atom IDF。

global_train_idf:
  只用于诊断，不作为默认 scorer 的唯一 IDF。
```

Q1 scorer audit 里要比较：

```text
latent_BM25(local_idf)
latent_BM25(domain_idf)
latent_BM25(global_train_idf)
```

这比只说“扩大数据集让 IDF 更稳定”更安全。

## 2.5 Q1 阶段不要把成本指标当 hard gate

你原计划里写了：

```text
top1% postings share / DF Gini 不恶化
```

这可以保留为诊断，但在 Q1 质量优先阶段不应作为早期 hard stop。Q1 当前目标是质量上限探索，不优化 postings、QD-FLOPs、latency、index footprint。

可以改成：

```text
记录 top1% postings share、DF Gini、query high-DF mass；
如果出现明显 atom collapse，标记为 geometry failure；
但不要因为 postings 稍高就淘汰质量明显更强的 Q1 candidate。
```

项目 probe 总结也强调：PAE / DF / fanout / atom card 这类指标有诊断价值，但最终 promotion 仍要靠 full-corpus quality、noharm、domain robustness 和 cost gate；在 Q1 里，cost gate 应延后到 Q2。

---

# 3. 改写后的 Q1-DATA 计划

## 3.1 目标

```text
构造一个可归因、可控、source-balanced 的数据面，
用于验证 RLT-SAE-Q1 的质量上限。
```

核心问题：

```text
1. 新数据面是否单独提升 old_init 的 Stage-B 质量？
2. 新 pretrain 是否在 old_data 上优于 old_init？
3. 新 pretrain + new_data 是否有叠加收益？
4. 更广的数据面是否改善 latent-BM25 的 domain robustness 和 noharm？
```

不以以下目标为主：

```text
最大化 row 数
最大化 query 数
让所有数据集等权
让 MS MARCO 主导训练
让 latent-BM25 在所有域全局胜出
```

---

# 4. 数据分层

## Tier 0：连续性数据，必须保留

用途：

```text
保持和 simple_c6 / C6 surface 的可比性。
```

包含：

```text
fiqa
scifact
nfcorpus
quora dev/eval slice
C6 dense-miss rows
candidate_hit_score_low rows
not_retrieved_by_controls rows
bm25_sae_hit / already-good rows
```

原因：simple_c6 的训练主要复用 official dense-miss rows，train split 集中在 `fiqa:train,nfcorpus:train,scifact:train`，它是当前最清晰的多段 Stage-B baseline。  Q1 不能丢掉这条连续性，否则和 simple_c6 的最终比较会变弱。

建议占比：

```text
15%–20%
```

---

## Tier 1：BEIR / MTEB retrieval 多域数据，优先加入

用途：

```text
补 domain diversity、task diversity、failure-domain diversity。
```

建议第一批：

```text
trec-covid
nq
hotpotqa
dbpedia-entity
fever
climate-fever
scidocs
arguana
webis-touche2020
cqadupstack
quora
```

注意：

```text
nfcorpus、webis、dbpedia 不只是 train source；
它们还是 failure-domain / fallback-domain。
```

其中，NQ 来自真实 Google search questions，并由 annotators 在 Wikipedia 中找答案。([GitHub][4])  HotpotQA 是 113k Wikipedia-based multi-hop QA pairs，并包含 supporting facts。([arXiv][5])  FEVER 有 185,445 claims，标签包括 Supported、Refuted、NotEnoughInfo，并为 Supported/Refuted 记录 evidence sentences。([Fever][6])

建议占比：

```text
35%–40%
```

---

## Tier 2：MS MARCO / TREC DL，弱监督与 web-search 分布

用途：

```text
补短 query、web-search intent、single-answer passage ranking、BM25 noharm。
```

建议：

```text
MS MARCO:
  weak Stage-A / weak Stage-B / hard-negative mining
  低权重

TREC DL:
  deep-qrel eval / gate-dev / heldout
  少量 train 或不进 train
```

SentenceTransformers 文档称 MS MARCO Passage Ranking 包含约 500k Bing search queries。([SentenceTransformers][7])  但由于 MS MARCO qrels 较浅，不能让它覆盖多域 human qrels。([IR Datasets][1])

建议占比：

```text
10%–15%
```

如果第一版数据工程资源有限，MS MARCO 可以先只作为：

```text
candidate source
hard-negative source
weak positive source
```

而不是主 qrel 训练源。

---

## Tier 3：LoTTE / StackExchange / long-tail 数据

用途：

```text
补 long-tail topics、StackExchange 风格自然问题、domain-specific attribute matching。
```

LoTTE 是 Long-Tail Topic-stratified Evaluation，用于 out-of-domain evaluation，来自多个 StackExchange；ir_datasets 也说明 LoTTE dev/test corpora disjoint，用于避免 leakage。([IR Datasets][8])  ColBERT 的 LoTTE 文档说明它包含 12 个 domain-specific datasets，覆盖 writing、recreation、science、technology、lifestyle 等主题。([GitHub][9])

建议加入：

```text
LoTTE search queries
LoTTE forum queries
CQADupStack
selected StackExchange duplicate / accepted-answer style data
```

建议占比：

```text
10%–15%
```

这类数据对 RLT-SAE 很有价值，因为它容易暴露：

```text
topic-similar but answer-bearing false positive
attribute mismatch
broad atom overreach
entity + relation binding failure
```

---

## Tier 4：Reasoning / stress-only 数据

用途：

```text
heldout stress，不作为第一轮主训练源。
```

建议：

```text
BRIGHT
selected multi-hop reasoning stress
selected code/math/economics/psychology retrieval stress
```

BRIGHT 项目页称其包含 1,385 个 real-world queries，来自 StackExchange、LeetCode、数学竞赛等，需要 deliberate reasoning 才能识别相关文档。([Bright Benchmark][10])  这对最终质量评估有价值，但第一轮不要大量进 train，否则会改变 Q1 主任务分布。

建议角色：

```text
Final-heldout / stress test
不要作为 Q1-DATA v1 主训练占比
```

---

## Tier 5：多语言数据，暂缓

MIRACL 是很强的数据源，覆盖 18 种语言，有 78k queries 和 726k high-quality relevance judgments。([ACL Anthology][11])  但如果当前 Q1 目标仍是英文 SAE / 英文 retrieval quality，多语言数据不应进入第一轮主线。

建议：

```text
MIRACL / Mr.TyDi = Q1.5 或 Q2 multilingual branch
```

只有在产品目标明确包含多语言 retrieval 时，才把 MIRACL 提前。

---

# 5. Q1-DATA v1 推荐配比

我建议把你原来的配比改成下面这个更适合 Q1 的版本。

```text
20%  C6 continuity rows
     fiqa / scifact / nfcorpus / quora
     dense-miss / candidate_hit_score_low / already-good

25%  BEIR QA + fact/evidence
     nq / hotpotqa / fever / climate-fever

15%  scientific / biomedical / technical
     scifact / scidocs / trec-covid / nfcorpus

10%  entity / finance
     dbpedia-entity / fiqa

10%  long-tail / StackExchange
     LoTTE / CQADupStack

8%   web-search weak rows
     MS MARCO weak rows / TREC DL limited rows

7%   argument / known failure domains
     arguana / webis-touche2020 / nfcorpus fallback rows

5%   noharm / already-good / first-positive retention rows
```

这个配比比你原来的版本更保守，因为它把 MS MARCO 压低，把 C6 continuity 和 noharm 留出来，并把 failure domains 独立成 slice。

---

# 6. 每条 row 必须新增的 metadata

这部分非常重要。没有 metadata，后续无法判断数据到底有没有用。

每条 row 建议记录：

```json
{
  "query_id": "...",
  "dataset_id": "fiqa|scifact|nq|hotpotqa|...",
  "corpus_id": "...",
  "domain_id": "finance|scientific|qa|entity|argument|...",
  "task_type": "web_search|qa|fact_verification|entity|argument|duplicate|long_tail|multi_hop",
  "split_role": "train|dev|gate_dev|heldout|stress",
  "row_category": "dense_miss|sparse_miss|bm25_miss|top100_compression|already_good|...",
  "candidate_source": ["bm25", "dense", "bm25_dense", "sparse_dot", "latent_bm25", "head_pruned_latent", "splade"],
  "hard_negative_type": ["high_df_collision", "entity_intruder", "broad_topic_intruder", "dense_neighbor_nonrel"],
  "positive_source": "human_qrel|trec_deep_qrel|strong_pseudo|dense_teacher|heuristic",
  "label_priority": 0,
  "failure_tag": ["nfcorpus_fallback", "webis_broad_topic", "dbpedia_tail_map"],
  "idf_scope": "local|domain|global",
  "collection_size": 0
}
```

label priority 建议：

```text
0 human qrel
1 TREC deep qrel / adjudicated qrel
2 strong pseudo
3 dense teacher positive
4 heuristic pseudo
```

规则：

```text
低优先级 label 不能覆盖高优先级 human qrel。
```

---

# 7. Candidate bank 设计

你的 candidate source 方向正确，但 Q1 应该固定为可复现实验。

每个 query 的候选来源建议：

```text
BM25 top300
dense top300
BM25+dense top300
simple_c6 sparse_dot top300
current RLT latent_BM25 top300
head-pruned latent_BM25 top300
known failure-domain candidates
high-DF atom collision candidates
entity intruders
broad-topic intruders
already-good positive-preserving candidates
```

可选：

```text
SPLADE / learned sparse top300
ColBERT / late-interaction top300
cross-encoder reranked candidates
token-level latent teacher candidates
```

但这些第一轮只作为：

```text
candidate source
hard-negative source
teacher diagnostic
```

不要作为主 loss 的 KL teacher。项目 probe 总结已经多次说明 dense preservation、teacher-KL、reconstruction、complement 都不能作为主线目标。

---

# 8. Q1-DATA 实验矩阵

把数据计划并入 Q1 后，我建议新增下面这些实验。

| 实验 | 初始化                  | 数据                                | Stage-B steps | 目的                   |
| -- | -------------------- | --------------------------------- | ------------: | -------------------- |
| D0 | old_init             | old C6 data                       |  2k / 5k / 9k | 复现 simple path 学习曲线  |
| D1 | old_init             | Q1-DATA v1                        |  2k / 5k / 9k | 测新数据单独收益             |
| D2 | new_init             | old C6 data                       |  2k / 5k / 9k | 测新 pretrain 单独收益     |
| D3 | new_init             | Q1-DATA v1                        |  2k / 5k / 9k | 测组合收益                |
| D4 | new_init             | Q1-DATA minus MS MARCO            |            5k | 测 MS MARCO 是否污染      |
| D5 | new_init             | Q1-DATA minus failure rows        |            5k | 测 failure rows 是否必要  |
| D6 | new_init             | Q1-DATA minus noharm rows         |            5k | 测 noharm rows 是否必要   |
| D7 | new_init             | Q1-DATA with typed hard negatives |       5k / 9k | 测 hard-negative 类型收益 |
| D8 | frozen D3 checkpoint | scorer/gate dev                   |             0 | 测 quality-only gate  |
| D9 | frozen D3 checkpoint | final heldout                     |             0 | 最终质量验证               |

关键是 D1、D2、D3。它们能判断：

```text
数据收益
pretrain 收益
数据 + pretrain 交互收益
```

---

# 9. 修改后的成功标准

## 9.1 Q1-DATA v1 通过标准

不要要求一开始超过 simple_c6。正确标准是：

```text
old_init + Q1-DATA
>
old_init + old_data
```

在 matched Stage-B budget 下，至少提升：

```text
MRR@20
NDCG@10
MAP@100
first_positive@20
latent-only R@100 / R@1000
failure-domain noharm
```

如果 `old_init + Q1-DATA` 都没有提升，说明数据计划本身需要回滚，不要急着上 new pretrain。

## 9.2 Q1 full 通过标准

最终才比较：

```text
new_init + Q1-DATA + full Stage-B + quality gate
>
simple_c6
```

目标线仍然可以保留：

```text
MRR@20  > 0.3342
MAP@100 > 0.1599
SAE/latent R@100 > 0.3378
SAE/latent R@1000 > 0.4960
```

这些来自 simple_c6 的 full-corpus fixed-profile 和 geometry probe。

## 9.3 noharm / failure-domain 标准

这些必须保留，因为它们是质量问题，不是性能问题：

```text
already_good@10/@20 不下降
first_positive 不后移
strong pseudo retention 不明显下降
entity intruder 不上升
broad-topic false positive 不上升
nfcorpus / webis 不 top-rank collapse
dbpedia MAP/R@100 不被 NDCG/MRR 掩盖
```

---

# 10. 对原计划逐条修正

## 可以保留

```text
source-balanced candidate bank
domain-balanced sampling
high-DF false-positive rows
failure-domain rows
already-good/noharm rows
heldout full-corpus gate
BEIR/MTEB 多域补充
MS MARCO 低权重使用
LoTTE / CQADupStack 补 long-tail
BRIGHT 作 stress test
pseudo labels 不能覆盖 human qrels
```

## 需要修改

```text
“BEIR full suite / MTEB retrieval 子集立即加入 E4”
```

改成：

```text
BEIR/MTEB 分 task_type 加入 Q1-DATA；
known failure domains 单独标记；
部分数据只进 gate-dev / heldout。
```

```text
“MS MARCO / TREC DL 加入 Stage-B”
```

改成：

```text
MS MARCO 低权重 weak rows + hard-negative mining；
TREC DL 优先 gate-dev / heldout，少量 train 需隔离。
```

```text
“top1% postings share / DF Gini 不恶化作为成功标准”
```

改成：

```text
Q1 记录这些指标；
只有出现明显 atom collapse 才 hard fail；
成本优化留给 Q2。
```

```text
“dynamic sampling 按训练现象调整”
```

改成：

```text
Q1-DATA v1 先用冻结 sampling schedule；
dynamic sampling 作为 Q1-DATA v2 ablation，避免在线调参污染结论。
```

## 应删除或后移

```text
MIRACL / Mr.TyDi 主线加入
```

后移到：

```text
Q1.5 / Q2 multilingual branch
```

```text
BRIGHT 大量混入 train
```

后移到：

```text
heldout stress / late-stage validation
```

```text
teacher/cross-encoder full KL distillation
```

保留为：

```text
candidate source / hard-negative source / pseudo label low-weight branch
```

---

# 11. 最终版 Q1-DATA 一句话

```text
Q1-DATA 不是“多加数据”，而是构造一个可归因的 source-balanced 数据面：
用 C6 continuity rows 保持可比性，
用 BEIR/MTEB/LoTTE/MS MARCO/TREC DL 扩大任务和失败模式，
用 typed hard negatives 修 high-DF/entity/broad-topic false positives，
用 noharm/failure-domain rows 保护 top-rank，
并通过 old_init/new_init × old_data/new_data 的 matched Stage-B 对照，
公平判断数据扩展和新 pretrain 是否真正提高 RLT-SAE-Q1 的质量上限。
```

我建议采用你的方案，但按上面的 Q1-DATA v1 执行。第一步不要直接训练最终模型，而是先跑：

```text
old_init + old_data
old_init + Q1-DATA
new_init + old_data
new_init + Q1-DATA
```

每个都做 `2k / 5k / 9k` matched Stage-B continuation。这样数据扩展是否有效、新 pretrain 是否有效、两者是否叠加，都会变得可判断。

[1]: https://ir-datasets.com/msmarco-passage.html?utm_source=chatgpt.com "ir_datasets : MSMARCO (passage)"
[2]: https://github.com/beir-cellar/beir?utm_source=chatgpt.com "beir-cellar/beir: A Heterogeneous Benchmark for ..."
[3]: https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/65b9eea6e1cc6bb9f0cd2a47751a186f-Paper-round2.pdf?utm_source=chatgpt.com "BEIR: A Heterogeneous Benchmark for Zero-shot ..."
[4]: https://github.com/google-research-datasets/natural-questions?utm_source=chatgpt.com "google-research-datasets/natural-questions ..."
[5]: https://arxiv.org/abs/1809.09600?utm_source=chatgpt.com "HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering"
[6]: https://fever.ai/dataset/fever.html?utm_source=chatgpt.com "FEVER Dataset"
[7]: https://sbert.net/examples/sparse_encoder/training/ms_marco/README.html?utm_source=chatgpt.com "MS MARCO — Sentence Transformers documentation"
[8]: https://ir-datasets.com/lotte.html?utm_source=chatgpt.com "ir_datasets : LoTTE"
[9]: https://github.com/stanford-futuredata/ColBERT/blob/main/LoTTE.md?utm_source=chatgpt.com "LoTTE.md - stanford-futuredata/ColBERT"
[10]: https://brightbenchmark.github.io/?utm_source=chatgpt.com "BRIGHT: A Realistic and Challenging Benchmark for ..."
[11]: https://aclanthology.org/2023.tacl-1.63/?utm_source=chatgpt.com "MIRACL: A Multilingual Retrieval Dataset Covering 18 ..."
