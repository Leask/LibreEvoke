# RLT-SAE 近半年文献技术综述

日期：2026-06-18

本文整理 2025-12-18 到 2026-06-18 之间与当前 RLT-SAE / latent-BM25
方向相关的论文。检索来源为 II-Commons arXiv 搜索。本文不再重复论证
`sparse_dot` 与 `latent_BM25` 的优劣；项目内已有实验已经证明
`latent_BM25` 有效。这里重点看还有哪些训练、成本控制、gate、DF 约束、
索引侧经验可以吸收。

对照的项目文档：

- `scoer-aware-plan-stage1.md`
- `docs/research-reports/simple-c6-m106a-training-report.zh.md`

## 1. 项目当前基线

当前 stage1 的核心方向是：

```text
Retrieval-native Latent-Term SAE
= sparse atom vocabulary
+ latent-BM25 scorer
+ domain/query gated score policy
+ cost-aware postings training
+ atom-level explanation contract
```

关键前提：

1. `simple_c6` 说明干净的 multi-positive CE、固定/受限 fusion、少量目标，比复杂
   多 loss 更稳。
2. M106A 说明只加大 qrel/pairwise/teacher 权重没有解决问题。
3. M106C 说明扩大 human-qrel / candidate surface 比单纯调 loss 权重更有效。
4. 现阶段问题不在于要不要用 `latent_BM25`，而在于如何训练出 DF 可控、postings
   可控、domain/query 可控的 latent term vocabulary。

本文把文献结论按可吸收程度分为三类：

- A 类：应直接进入 stage1 实验设计。
- B 类：应作为 ablation / 诊断指标吸收。
- C 类：主要是工程或长期启发，不应阻塞当前训练主线。

## 2. 可用论文总表

| 等级 | 论文 | 链接 | 与项目关系 | 应吸收内容 |
| --- | --- | --- | --- | --- |
| A | Latent Terms: Dense Retrievers Contain Trivially Extractable BM25-ready Zipfian Vocabularies | <https://arxiv.org/abs/2605.29384> | 最直接对齐 RLT-SAE | BM25 over SAE features、Zipf/DF 检查、head prune 敏感性、sqrt/log tf transform |
| A | From Tokens to Concepts: Leveraging SAE for SPLADE | <https://arxiv.org/abs/2604.21511> | SAE vocabulary + learned sparse retrieval | SAE 与 IR 分阶段训练、QD-FLOPs、TopK 不等于低成本 |
| A | Learning Retrieval Models with Sparse Autoencoders / SPLARE | <https://arxiv.org/abs/2603.13277> | SAE latent 作为 sparse retrieval basis | frozen SAE / shared latent basis、FLOPS 正则、TopK query/doc budget |
| A | LACONIC: Dense-Level Effectiveness for Scalable Sparse Retrieval via a Two-Phase Training Curriculum | <https://arxiv.org/abs/2601.01684> | 训练 curriculum 与 hard negatives | 两阶段 curriculum、扩大 supervision surface、hard-negative schedule |
| A | CSRv2: Unlocking Ultra-Sparse Embeddings | <https://arxiv.org/abs/2602.05735> | 低 k sparse embedding 训练稳定性 | progressive k-annealing、dead atom 控制、usage balance |
| B | Visual Words Meet BM25: Sparse Auto-Encoder Visual Word Scoring for Image Retrieval | <https://arxiv.org/abs/2603.05781> | 跨模态但 BM25-over-SAE 机制相同 | k 过大导致 DF/IDF 塌陷、two-stage sparse candidate + dense rerank |
| B | Understanding Wacky Weights: A Dissection of SPLADE's Learned Term Importance | <https://arxiv.org/abs/2605.19628> | 高频/奇怪 term 的 in-domain 与 OOD 风险 | high-DF atom 不直接删除，必须 gate/noharm |
| B | Beyond Correlations: A Downstream Evaluation Framework for Query Performance Prediction | <https://arxiv.org/abs/2601.17339> | gate / routing 评估 | gate 按 downstream gain 评估，不按 oracle profile accuracy |
| B | The Role of Vocabularies in Learning Sparse Representations for Ranking | <https://arxiv.org/abs/2509.16621> | latent vocabulary size 与 pruning | 大 vocabulary 可以有用，但必须结合 pruning/cost |
| B | Efficiency Optimizations for Superblock-based Sparse Retrieval | <https://arxiv.org/abs/2602.02883> | index cost replay | block/superblock pruning 指标、skip ratio、tail latency |
| C | Forward Index Compression for Learned Sparse Retrieval | <https://arxiv.org/abs/2602.05445> | index footprint | forward index 压缩、StreamVByte/DotVByte 类布局 |
| C | SINDI: an Efficient Index for Approximate Maximum Inner Product Search on Sparse Vectors | <https://arxiv.org/abs/2509.08395> | 稀疏向量系统优化 | value-storing inverted list、SIMD、vector pruning |
| C | Lightweight Query Routing for Adaptive RAG | <https://arxiv.org/abs/2604.03455> | 轻量 query router | 小模型 gate 足够作为第一版 |
| C | Can QPP Choose the Right Query Variant? | <https://arxiv.org/abs/2604.22661> | query variant / RAG routing | pre-retrieval features 可先做 baseline |
| C | On the Challenges and Opportunities of Learned Sparse Retrieval for Code | <https://arxiv.org/abs/2603.22008> | domain-specific learned sparse | 长文档/代码域会改变 sparsity 与 latency |

## 3. 逐篇细节与项目对照

## 3.1 Latent Terms

论文：Latent Terms: Dense Retrievers Contain Trivially Extractable BM25-ready
Zipfian Vocabularies

链接：<https://arxiv.org/abs/2605.29384>

论文细节：

- 在冻结 dense retriever activation 上训练 TopK SAE。
- SAE feature 被视为 latent term，直接用 BM25 打分。
- latent feature 的 DF 分布呈 Zipf-like 结构，因此可以套用 IDF。
- 论文中的默认 BM25 设定包括较高 `k1`、`b` length norm，以及 query/doc activation
  的 sqrt transform。
- 附录里比较了 BM25 与 dot product：对这类 SAE latent term，BM25 明显更适合；
  dot product 不是合适的默认 scorer。
- 高频 feature pruning 结果很关键：只剪 top 1% 高频 feature 损失很小，但剪
  5% 或 10% 会快速伤质量。

与当前项目对照：

- stage1 的 latent-BM25 主线与该论文高度一致。
- 当前项目已经通过内部实验确认 `latent_BM25` 有效，因此不需要再把
  `sparse_dot vs latent_BM25` 作为核心问题。
- 需要吸收的是论文对 DF 分布、head-prune 敏感性、tf transform、BM25 参数的
  系统检查方式。

建议吸收：

1. 在 E0/E1 中固定加入 latent term 统计报告：
   `df histogram`、`idf histogram`、`Zipf slope`、`top1/top5/top10% postings share`。
2. head pruning 不要默认扩大到 5% 或 10%。先把 top 1% prune 作为 conservative
   profile。
3. 把 `raw/sqrt/log1p/binary` transform 做成固定 ablation，并记录每种 transform
   下的 DF、R@100、MRR、MAP、postings、nfcorpus/webis noharm。
4. BM25 参数不要只沿用 lexical BM25 常识，应对 latent term 单独扫 `k1/b`。

## 3.2 SAE-SPLADE

论文：From Tokens to Concepts: Leveraging SAE for SPLADE

链接：<https://arxiv.org/abs/2604.21511>

论文细节：

- 先训练 SAE 学 concept vocabulary，再把 decoder 移除，接入 SPLADE-style retrieval
  head。
- 作者指出 joint SAE reconstruction + IR training 在他们的设置中效果不好，
  因为 reconstruction 目标与 retrieval 目标存在错位。
- TopK SAE 本身不足以保证最终倒排成本可控。token/sequence 聚合后，doc/query
  sparse vector 仍可能变得很宽。
- 论文使用 FLOPS / QD-FLOPs 类成本指标来约束 query-doc term interaction。
- QD-FLOPs 的本质是估计 query term 与 document term 的 posting interaction，
  比只看单条向量 active k 更接近真实检索成本。
- 论文还讨论了 vocabulary size 与 TopK 的 tradeoff：更大 vocabulary 可能提高表达力，
  但 encoding latency 与 postings 成本也会上升。

与当前项目对照：

- stage1 已经决定 decoder 只做 audit / dead atom / low-dose local geometry，
  不做主目标；这与论文经验一致。
- stage1 当前有 `expected_postings`，但还可以更明确地引入 QD-FLOPs 风格指标。
- 当前候选模型是 `n_atoms=16384/32768`、`q_k=32/48`、`d_k=64/96`。论文提醒：
  不能只用 active k 判断成本，必须看 query-doc interaction。

建议吸收：

1. Stage A/B 的 promotion gate 增加 `QD-FLOPs` 或等价的
   `E_q,d sum_a 1[q_a>0] * 1[d_a>0]` 估计。
2. `expected_postings` 分 query-side、doc-side、interaction-side 三个口径记录。
3. 任何 `n_atoms=32768` 的提升，都必须同时报告 encoding latency、postings、
   QD-FLOPs、top atom concentration。
4. 不做 joint reconstruction-heavy 训练。若加 reconstruction，只保留低剂量稳定项。

## 3.3 SPLARE

论文：Learning Retrieval Models with Sparse Autoencoders

链接：<https://arxiv.org/abs/2603.13277>

论文细节：

- SPLARE 使用 SAE latent features 作为 learned sparse retrieval 表示基础。
- 它把 SAE 引入 LLM 中间层，并通过 SPLADE-style pooling 得到 sparse retrieval
  vector。
- SAE 可以 frozen，检索训练主要调整上游或 adapter。
- 即使 SAE 层本身是 sparse，最终 sequence-level sparse representation 仍需要 FLOPS
  正则。
- 论文区分 query 与 document 的 TopK budget，例如 query 更小、document 更大。

与当前项目对照：

- stage1 的 `shared atom basis + query/doc adapters` 与 SPLARE 的思路一致：
  atom vocabulary 保持共享，两侧使用方式不同。
- 当前项目不是直接训练 LLM sparse retriever，而是在 frozen 1024-d dense embedding
  上训练 SAE；因此不应照搬 SPLARE 的 LLM/LoRA 训练栈。
- 但 query/doc 不同 k、共享 latent vocabulary、FLOPS 正则都可以直接吸收。

建议吸收：

1. 保留 shared atom dictionary，但允许 query/doc adapter 或独立 calibration head。
2. 不强求 query/doc `k` 相同。当前 `q_k=32/48`、`d_k=64/96` 的设计合理。
3. Stage A 记录 query-side atom entropy 与 doc-side atom entropy，避免 query 侧被
   少数 macro atom 吞掉。
4. FLOPS/QD-FLOPs 作为训练期约束，而不是只在服务期筛 checkpoint。

## 3.4 LACONIC

论文：Dense-Level Effectiveness for Scalable Sparse Retrieval via a Two-Phase
Training Curriculum

链接：<https://arxiv.org/abs/2601.01684>

论文细节：

- 学习型 sparse retriever 通过两阶段 curriculum 接近 dense-level effectiveness。
- 第一阶段用大规模弱监督 pairs 做预适配。
- 第二阶段用高信号 hard negatives 做 fine-tuning。
- 训练目标包含 contrastive / InfoNCE 与 sparsity 正则。
- hard negative 的质量和覆盖面对最终效果非常关键。

与当前项目对照：

- `simple_c6` 的成功说明简单目标有效，但它仍受 C6 candidate surface 限制。
- M106A 失败说明“加 loss 权重”不是解法。
- M106C 扩大 human-qrel 训练面后变好，与 LACONIC 的结论一致。

建议吸收：

1. Stage A 不只做 reconstruction 或 dense preservation，而是做 retrieval-native
   sparse pretraining。
2. Stage B 的 row surface 应扩大为：
   human qrel、dense-miss、sparse-miss、top100 compression、high-DF false positive、
   noharm、failure-domain、pseudo 少量补充。
3. hard negatives 需要分类型进入候选池：
   high-DF atom collision、entity intruder、broad-topic intruder、dense-neighbor
   non-relevant。
4. 不再把 `qrel_weight`、`pairwise_weight` 当主调参旋钮。

## 3.5 CSRv2

论文：CSRv2: Unlocking Ultra-Sparse Embeddings

链接：<https://arxiv.org/abs/2602.05735>

论文细节：

- ultra-sparse embedding 在很低 k 时容易出现大量 dead neurons。
- 论文使用 progressive k-annealing：先用较高 k 训练，让更多维度被激活，再逐步降到
  目标 k。
- 还使用 supervised contrastive objective 与 usage 控制来减少 dead dimension。

与当前项目对照：

- stage1 准备从 `simple_c6` 的 `k=96` 转到更低的 `q_k=32/48`、`d_k=64/96`。
- 直接从低 k 起训可能导致 atom 使用不足、macro atom 过强或 dead atom 增多。
- stage1 已有 `dead_atom_revival`、`usage_balance`，但还缺少明确的 k-annealing
  schedule。

建议吸收：

1. Stage A 增加 progressive k schedule，例如：

   ```text
   warmup: q_k=96, d_k=128
   mid:    q_k=64, d_k=96
   final:  q_k=32/48, d_k=64/96
   ```

2. 每个阶段记录 dead atom ratio、revived atom ratio、top1% postings share、doc DF Gini。
3. 不要只在最终 k 下看一次 full-corpus 指标；要看 annealing 过程中 DF 分布是否突然塌陷。

## 3.6 Visual Words Meet BM25

论文：Visual Words Meet BM25: Sparse Auto-Encoder Visual Word Scoring for Image
Retrieval

链接：<https://arxiv.org/abs/2603.05781>

论文细节：

- 在图像 patch activation 上训练 SAE，把 SAE feature 当 visual word。
- doc tf 来自 SAE activation 聚合，IDF 来自 visual word 的 document frequency。
- BM25 可以直接作用在这些非文本 latent words 上。
- 论文显示 k 太大时，很多 visual words 的 DF 趋同，IDF 区分能力下降，检索质量会塌。
- 稀疏召回 topK 后再用 dense rerank，可以接近 dense retrieval 精度。

与当前项目对照：

- 虽然是视觉检索，但“SAE feature -> BM25 term”的统计结构与 RLT-SAE 相同。
- 对 stage1 最有价值的是 k/DF 关系：更高 active k 不一定更好，可能破坏 IDF。
- 当前项目的 macro atom / high-DF false positive 问题与该论文的 DF collapse 风险一致。

建议吸收：

1. `q_k/d_k` sweep 必须同时看 DF entropy、IDF effective range、top postings concentration。
2. 不能因为 `d_k=96` 在 sparse_dot 下有用，就默认它在 latent-BM25 下最优。
3. 保留 two-stage 思路：latent-BM25 做 candidate expansion，BM25/dense/SAE profile 或 rerank
   做最终排序。

## 3.7 Wacky Weights

论文：Understanding Wacky Weights: A Dissection of SPLADE's Learned Term Importance

链接：<https://arxiv.org/abs/2605.19628>

论文细节：

- SPLADE expansion 中存在看似不可解释或奇怪的高权重 token。
- 这些 token 有时提升 in-domain effectiveness，但对 OOD generalization 不一定有帮助。
- 更强 sparsity / DF-oriented regularization 可以减少 stopword-like 或高频 term 的影响。
- 论文提醒：可解释性差不等于完全没用；但泛化风险更高。

与当前项目对照：

- stage1 的 macro/high-DF atoms 可能是类似现象。
- 不能简单把 macro atom 全删，因为它们可能对 in-domain 有排序价值。
- 但也不能让 macro atom 无条件参与 candidate generation，否则 nfcorpus/webis 这类域容易崩。

建议吸收：

1. macro atom 只进入 gated expansion / rerank feature，不进入默认 candidate generator。
2. 每个 macro atom 要有 noharm 统计：在哪些 domain/query family 上提升，在哪些上破坏。
3. atom card 不只看语义标签，还要看：
   DF、postings share、positive/negative overlap、OOD harm、gate 使用频率。

## 3.8 QPP downstream evaluation

论文：Beyond Correlations: A Downstream Evaluation Framework for Query Performance
Prediction

链接：<https://arxiv.org/abs/2601.17339>

论文细节：

- QPP 传统上常用与真实 AP/NDCG 的 correlation 评估。
- 论文指出 correlation 高不代表下游使用有效。
- 他们把 QPP 用作 retrieval fusion prior，并用最终 fusion 效果评估 QPP。

与当前项目对照：

- stage1 的 gate 本质上是 query/domain-level routing 或 fusion policy。
- 不应把 gate 训练成“预测哪个 profile 是 oracle best”的分类器后只看 accuracy。
- 真正要看的是 gate 后的 full-corpus R@100、MRR、MAP、postings、noharm。

建议吸收：

1. gate eval 使用 downstream utility：

   ```text
   utility = quality_gain - lambda_cost * cost - lambda_harm * noharm_violation
   ```

2. gate baseline 包括：
   domain-static、query-feature linear、monotonic tree、oracle upper bound。
3. gate 特征优先使用可审计特征：
   query high-DF mass、idf mean、macro ratio、BM25 margin、latent-vs-BM25 disagreement、
   expected postings、domain DF Gini。

## 3.9 Vocabulary size and pruning

论文：The Role of Vocabularies in Learning Sparse Representations for Ranking

链接：<https://arxiv.org/abs/2509.16621>

论文细节：

- 扩大 sparse retrieval vocabulary 可以提高表达能力。
- 但必须配合 logit pruning 或类似机制，否则成本不可控。
- 预训练过的 output vocabulary 优于随机 vocabulary。

与当前项目对照：

- stage1 的 `n_atoms=32768` 可能比 `16384` 更好，但不是免费收益。
- SAE atom dictionary 的“质量”比单纯数量更重要。
- 更大 atom 数应该降低单个 atom 的 broadness，而不是增加 query/doc 打开面。

建议吸收：

1. `n_atoms=32768` 的 promotion 条件必须包含 cost 和 concentration 指标。
2. 比较 `16384@d_k=64/96` 与 `32768@d_k=64/96` 时，不只看 R@100，也看：
   top1% postings share、doc DF Gini、dead atom ratio、encoding latency。
3. 若 32768 只提高 recall 但显著增加 macro/high-DF atom，不应 promotion。

## 3.10 Superblock sparse retrieval optimization

论文：Efficiency Optimizations for Superblock-based Sparse Retrieval

链接：<https://arxiv.org/abs/2602.02883>

论文细节：

- 针对 learned sparse retrieval 的倒排检索效率优化。
- 使用 block/superblock 级别 bound 来减少访问。
- 讨论 threshold-driven pruning、static pruning、query term pruning 等策略。
- 重点不只是 postings 总数，而是 block visit、bound tightness、skip ratio、tail latency。

与当前项目对照：

- stage1 已经把 postings 成本作为 promotion 条件之一。
- 但如果服务层有 WAND/block-max/superblock 机制，训练期成本指标应该更贴近真实执行路径。
- 只看 postings count 可能错过“postings 多但易跳过”和“postings 少但 bound 差”的差异。

建议吸收：

1. Stage D full-corpus replay 增加物理成本指标：
   postings touched、block visited、superblock visited、skip ratio、max impact bound tightness、
   p95/p99 latency。
2. high-DF atom 的 cost 不能只按 DF 惩罚，也要看 block-level upper bound 是否导致无法跳过。
3. gate 的 `expected_postings` 可以升级为 `expected_cost`，由 postings + block visit 共同估计。

## 3.11 Forward index compression

论文：Forward Index Compression for Learned Sparse Retrieval

链接：<https://arxiv.org/abs/2602.05445>

论文细节：

- learned sparse retrieval 系统中 forward index 也会占显著空间。
- 比较通用压缩与针对 inner product 的压缩布局。
- StreamVByte / DotVByte 类方法可以在空间和解码效率之间取得较好平衡。

与当前项目对照：

- 当前 stage1 主要关注训练和 postings 行为，不应被 forward index 优化分散。
- 但如果后续要做 native rerank / doc vector rerank，forward payload 会成为成本项。

建议吸收：

1. 作为 Stage D 或 index 工程后续项，不进入 Stage A/B 训练主线。
2. doc latent vector payload 设计时预留 quantized weight 与 compact forward layout。
3. rerank profile 要单独报告 forward decode cost。

## 3.12 SINDI

论文：SINDI: an Efficient Index for Approximate Maximum Inner Product Search on
Sparse Vectors

链接：<https://arxiv.org/abs/2509.08395>

论文细节：

- 面向 sparse vector MIPS。
- 使用 value-storing inverted index、SIMD batched inner product、sequential list access、
  vector pruning。
- 目标是高 Recall@K 下提升 QPS。

与当前项目对照：

- RLT-SAE 默认 scorer 是 latent-BM25，不是纯 MIPS。
- 但 sparse_dot fallback、rerank、P0 profile 仍可能受益于类似系统设计。
- 对 BM25-style scorer，SINDI 的 value-storing / SIMD 思路可以作为物理布局启发，
  但不应直接替代 latent-BM25 index 设计。

建议吸收：

1. 只作为 sparse_dot fallback / value payload 物理优化参考。
2. 不把当前训练目标拉回 sparse inner product。

## 3.13 Lightweight query routing / QPP variants

论文：

- Lightweight Query Routing for Adaptive RAG: <https://arxiv.org/abs/2604.03455>
- Can QPP Choose the Right Query Variant?: <https://arxiv.org/abs/2604.22661>

论文细节：

- 轻量 query-side classifier / router 在 RAG routing 中已经能取得不错效果。
- pre-retrieval features 有时接近更贵的 post-retrieval predictors。
- 但 retrieval metric 与最终生成质量存在 gap。

与当前项目对照：

- stage1 的 gate 不需要一开始就是复杂 MLP。
- 由于当前目标是检索质量和成本，不是 RAG answer quality，评估指标应保持在
  R@100/MRR/MAP/noharm/cost。

建议吸收：

1. gate 第一版用 linear / monotonic tree / domain-static baseline。
2. query-only features 可作为 cheap baseline，但必须与 post-retrieval features 对照。
3. 不引入重模型 router，避免让 gate 变成不可审计的新黑箱。

## 3.14 Learned sparse retrieval for code

论文：On the Challenges and Opportunities of Learned Sparse Retrieval for Code

链接：<https://arxiv.org/abs/2603.22008>

论文细节：

- learned sparse retrieval 在代码域会遇到长文档、标识符、结构化 token、domain mismatch
  等问题。
- 长文档会改变 sparse representation 的密度和 latency。
- expansion 对代码检索有价值，但需要处理 domain-specific false positives。

与当前项目对照：

- ii42 面向 arXiv、PubMed、policy、memory 等多域，domain shift 是常态。
- nfcorpus/webis 失败域与代码域问题类似：长文档、专业术语、broad semantic atom
  都可能改变 DF/cost。

建议吸收：

1. failure-domain rows 不只是临时补丁，应长期保留。
2. domain-level DF statistics 进入 gate。
3. full-corpus replay 分 domain 报告，不只看 macro average。

## 4. 对 stage1 的具体改动建议

## 4.1 Stage A：增加 k-annealing 与 QD-FLOPs

当前 stage1 的 Stage A 已包含：

```text
low-dose recon
local contrast
atom margin
DF budget
usage balance
dead atom revival
```

建议改成：

```text
Stage A additions:
  progressive k-annealing
  QD-FLOPs / expected interaction budget
  per-domain DF histogram replay
  top1% head atom sensitivity probe
```

验收指标增加：

```text
dead_atom_ratio
revived_atom_ratio
query_atom_entropy
doc_atom_entropy
QD_FLOPs_estimate
top1/top5/top10% postings share
Zipf slope
domain_df_gini
```

## 4.2 Stage B：扩大 candidate surface，而不是加 loss 权重

M106A 的负面结果与 LACONIC 一致：只加权重不够。建议 Stage B 的训练 row
继续采用 stage1 已写的 source-balanced 方案，并把 hard negatives 细化为：

```text
high-DF atom collision negatives
entity intruder negatives
broad-topic intruder negatives
dense-neighbor non-relevant negatives
BM25 high-rank non-relevant negatives
latent-BM25 high-rank false positives
```

每类 negative 要在 eval 中单独报告 false positive rate。

## 4.3 Gate：按真实 utility 评估

gate 不应只输出 profile label。建议每个 profile 都有独立 score trace：

```text
P0 conservative_sparse
P1 latent_bm25_default
P2 latent_bm25_head_prune
P3 lexical_guarded
```

评估时记录：

```text
per-query chosen profile
profile score margin
quality delta vs best fixed profile
cost delta vs best fixed profile
noharm violations
domain breakdown
```

gate 的 promotion 条件应是：

```text
quality >= best fixed profile within tolerance or better
postings/cost <= budget
noharm violation <= threshold
nfcorpus/webis no top-rank collapse
```

而不是 profile classification accuracy。

## 4.4 High-DF / macro atom 策略

综合 Latent Terms、Visual Words、Wacky Weights：

1. high-DF atom 不是必删项。
2. top 1% pruning 可以作为 conservative profile。
3. 5%-10% pruning 风险较高，除非项目内 full-corpus replay 证明无害。
4. macro atom 可能有 in-domain 排序价值，但 OOD 风险高。

建议 stage1 写死以下约束：

```text
default candidate generation:
  micro + meso atoms

gated expansion / rerank:
  selected macro atoms allowed

never promote:
  ungated macro-heavy global latent_BM25
```

## 4.5 物理成本 replay

当前 promotion 里已有：

```text
postings <= simple_c6
top1% postings share <= simple_c6
doc DF Gini <= simple_c6
```

建议 Stage D 增加：

```text
postings_touched
block_visits
superblock_visits
skip_ratio
max_impact_bound_tightness
forward_payload_decode_cost
p95_latency
p99_latency
```

这能把训练期 `expected_postings` 与真实 index 成本接起来。

## 5. 不建议吸收的部分

1. 不建议把 SPLARE 的 LLM/LoRA 训练栈直接搬过来。当前项目优先级是 frozen
   dense embedding 上的 RLT-SAE。
2. 不建议重新把 reconstruction 变成主目标。SAE-SPLADE 的经验与 simple_c6 都不支持。
3. 不建议把 SINDI/MIPS 方向当成主 scorer。它可用于 sparse_dot fallback 或物理布局，
   但不能替代 latent-BM25。
4. 不建议激进删除 high-DF atoms。top 1% 可以试，5%-10% 必须谨慎。
5. 不建议用复杂 MLP gate 起步。小模型 gate 更符合当前可审计与 noharm 约束。

## 6. 推荐近期实验清单

按优先级：

1. **E1-k-anneal**：在 Stage A 加 progressive k-annealing，比较直接低 k 起训。
2. **E1-QD-FLOPs**：在 Stage A/B 记录并约束 QD-FLOPs，比较只约束 postings 的版本。
3. **E2-expanded-surface**：按 stage1 row 配比扩大 candidate surface，重点加入
   high-DF false positives 与 failure-domain rows。
4. **E3-head-profile**：固定 latent-BM25 有效前提，只比较 default、top1% head-pruned、
   macro-gated 三个 profile。
5. **E4-downstream-gate**：按 downstream utility 训练/选择 gate，报告 profile chosen
   trace 与 noharm。
6. **E5-physical-replay**：在 full-corpus replay 加 block/superblock/skip/tail latency
   成本项。

推荐停止条件：

- 如果 k-annealing 无法降低 dead atom 或 top postings concentration，不继续扩大
  `n_atoms`。
- 如果 QD-FLOPs 降低但 R@100/MRR 明显掉，说明成本正则过强，应回到 softer penalty。
- 如果 gate 相对 best fixed profile 只降成本不保质量，不 promotion。
- 如果 macro-gated profile 在 nfcorpus/webis 出现 top-rank collapse，不 promotion。

## 7. 总结

最近半年的文献整体支持当前 stage1 的方向，但更重要的是补齐四件事：

1. **训练稳定性**：用 k-annealing、usage balance、dead atom revival 防止低 k 训练塌陷。
2. **成本可训练**：用 QD-FLOPs / expected interaction，而不是只看 active k。
3. **数据面优先**：沿 M106C 和 LACONIC 的经验扩大 supervision/candidate surface。
4. **gate 按下游验收**：用真实 quality-cost-noharm utility 评估，而不是 profile 分类准确率。

这些经验都能在不推翻当前 RLT-SAE / latent-BM25 主线的前提下吸收。
