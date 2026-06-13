新的下一轮主计划

我建议下一轮改成 M202/M203，而不是继续 M201-F 系列。

M202-A：external reranker audit

目的：

测 R@1000 -> R@100/R@20 的 ranking upper bound。

输入 candidate pool：

m200_v2_latest SAE@1000
BM25 top200
PPLX dense top200
qrel positives
rank80-150 boundary intruders
already_good / compressible / absent_1000 split

教师可以先选一个轻量 reranker 和一个强 reranker：

Qwen3-Reranker-0.6B / 4B
BAAI/bge-reranker-v2-m3

只做 audit，不训练 SAE。

指标：

reranker MRR@20 within SAE@1000
reranker R@100 within SAE@1000
compressible->100
compressible->20
already_good retention
positive/intruder margin
domain split: fiqa / nfcorpus / quora

关键判断：

如果 reranker 能显著压缩 SAE@1000 positives：
  说明问题确实是 ranking，可继续 PPLX-R / teacher margin。

如果 reranker 也不能压缩：
  说明 qrel、candidate granularity、文本字段或 pool 质量本身有问题；
  不应继续训练 SAE。
M202-B：PPLX-R adapter

目的：

测试 PPLX 1024d 里是否已经含有可学习的 ranking 信息。

它不需要 SAE checkpoint 参与模型，只用 SAE checkpoint 定义 fixed pool：

SAE checkpoint:
  只负责生成 SAE@1000 / compressible / already_good / intruder pool

PPLX-R adapter:
  只读取 q/doc PPLX embeddings
  不读取 SAE score
  不读取 atom overlap
  不读取 BM25 score

模型先用最小版本：

shared residual adapter:
  y = normalize(x + α * W x)

或 low-rank:
  y = normalize(x + α * B A x)
  rank = 32 / 64

loss：

L =
  pairwise_margin(deep positive vs deep negative)
+ listwise_CE(candidate group)
+ already_good_retention
+ embedding_drift_penalty

重点 pair：

1. positive in SAE@101-1000
   vs negative in SAE@1-100

2. positive in SAE@101-1000
   vs negative in SAE@101-1000

3. already_good positive
   vs boundary intruder

第二类尤其重要。历史 P4/P4c 失败的关键就是：旧 top100-local 区分有信号，但真正 deep-positive vs deep-negative 泛化弱。

PPLX-R 通过标准：

within fixed SAE@1000 pool:

compressible->100 明显高于 PPLX cosine
compressible->20 明显高于 PPLX cosine
already_good retention >= 95%
positive/intruder margin 提升
embedding drift 可控
dev/heldout 都有效

如果 PPLX-R 成功，说明：

PPLX embedding 里还有可挖 ranking 信息；
当前 SAE sparse projection 没有用好。

如果 PPLX-R 失败，但 external reranker 成功，说明：

PPLX 1024d 本身可能不足以表达这些 ranking distinctions；
需要 text-aware teacher / stronger embedding replacement。
M202-C：PPLX-R 成功后再回 SAE

只有 PPLX-R 成功，才进入：

PPLX-R materialization
-> B0 SAE Stage-A small run
-> fixed-profile eval
-> P2/SSC/GSQ gate

或者更轻量：

用 PPLX-R score 生成 pairwise teacher margin
-> 蒸馏进 m200_v2_latest SAE

但这里必须继续使用 M201 hard gate：

postings <= baseline * 1.05~1.10
accum <= baseline * 1.05~1.10
margin 不下降
already_good 不下降

M201 的价值就是这些 gate 和统计现在已经成型了。

M203：teacher audit，再决定 REPA / reranker margin

不要现在直接做 REPA 训练。先做 teacher audit：

teacher candidates:
  reranker teacher
  sparse lexical teacher
  stronger dense embedding teacher
  multi-vector teacher

对每个 teacher 只测：

teacher_boundary_win_rate
teacher_noharm_rate
teacher_disagreement_advantage_vs_PPLX
teacher high-confidence pair qrel precision
compressible cases improvement
already_good damage

通过之后才训练。

项目原计划里 teacher 也是逐项加入，并且 teacher 停止规则包括：already_good 下降、positive/intruder margin 恶化、postings 增加 5-10%、SAE R@100 不升、只提升 dense preservation/reconstruction、BM25+SAE MRR/MAP 明显下降。

M201 之后，这些停止规则应该更严格，而不是放松。

6. REPA / RAEv2 计划怎么改

M201 的结果对 REPA 计划有影响。

原本可以考虑：

Selective REPA
Sparse teacher
Reranker margin teacher
Alternative dense teacher

现在顺序应调整为：

1. external reranker audit
2. PPLX-R adapter
3. reranker margin teacher
4. sparse lexical teacher
5. selective REPA
6. alternative dense replacement

也就是说，REPA 不应作为下一轮第一主实验。

原因是 REPA 本质还是 representation alignment。如果 teacher alignment 又主要提高 dense-like continuity / coverage，很可能复现 A2 的问题：

deep coverage 上升；
fanout / margin / noharm 损伤。

所以 REPA 只有在 audit 证明 teacher 对 boundary/intruder 有真实优势后，才做 selective 版本：

只对 reliable boundary pairs
只对 qrel-consistent positives
不做 full dense-neighborhood KL
不做 global representation reconstruction
late training anneal 到 0

项目报告中原本也要求 Selective REPA 只对齐 pre-topk/gate/value projection，不直接对齐 final rank，并且只用 reliable pairs。

7. B4 / B5 是否现在该跑

可以作为 sidecar，但不应取代 ranking diagnostic。

B4/B5 的意义是：

B4 JumpReLU:
  测更好的 sparsity mechanism

B5 BatchTopK:
  测 adaptive active count 是否减少 simple queries false positives

报告里 B5 的设计目的就是测试 per-sample active count 是否减少 simple queries 的 false positives。

但 M201 的失败不是单纯 fixed top-k 的问题，而是：

A2 coverage signal 被 fanout controls 压掉；
iso-cost retrieval 不成立。

所以我建议：

主线:
  M202 reranker audit + PPLX-R

sidecar:
  B5 BatchTopK smoke, no A2, no teacher, 5k/10k only

B5 sidecar 的配置应非常保守：

sampling:
  use m200_v2 / original baseline mix
  not A2 balanced

target avg active:
  64 / 80 / 96

hard max:
  96 or 128

gate:
  same m200_v2_latest baseline

如果 B5 不能在 no-teacher smoke 中改善 postings/noharm 且不伤 MRR，就停。不要把 B4/B5 做成新大矩阵。

8. 现在不要做的事

这轮结果之后，我不建议做：

1. 继续 F4 到 20k/60k
2. 给 F0-F4 加 seeds
3. 再调 A2-lite 比例
4. raw A2 进 Stage-B 主线
5. A2-F + teacher 混合
6. 直接做 global REPA / dense KL
7. 直接换 embedding full materialization 大跑
8. 继续 post-hoc idf/prune sweep 试图救 A2

特别是第 8 点：post-hoc sweep 的信息已经足够。m200 已经显示 near-cost 后 A2 retrieval/margin 不成立；M201 又显示 train-time 控制也没形成可用 Pareto。继续 sweep 只会消耗预算。

9. 新的执行顺序

我建议下一轮改成：

P0. 冻结结论
    m200_v2_latest = current Stage-A baseline
    A2 family = diagnostic only
    M201-F = failed fanout-control branch

P1. 构造 fixed ranking diagnostic pool
    from m200_v2_latest:
      SAE@1000
      BM25 top200
      dense top200
      boundary rank80-150
      already_good / compressible / absent split

P2. External reranker audit
    不训练 SAE；
    测 R@1000 -> R@100/R@20 upper bound

P3. PPLX-R adapter
    只用 PPLX embeddings；
    不用 SAE features；
    测 PPLX 本身是否承载 ranking signal

P4. 根据结果分支
    if reranker pass && PPLX-R pass:
      distill ranking margin into SAE 或 train SAE on PPLX-R

    if reranker pass && PPLX-R fail:
      PPLX 信息不足，转 stronger embedding / text-aware teacher

    if reranker fail:
      检查 qrels、candidate text、pool construction；
      不继续 SAE training

P5. 可选 sidecar
    B5 BatchTopK no-teacher smoke
10. 最终判断

这轮 M201 结果使下一步计划需要修改。

原计划：

继续 A2-F / fanout-controlled Stage-A

现在应改为：

停止 A2-F；
保留 M201 infra 作为 gate；
转向 ranking diagnostic 和 PPLX-R。

核心判断是：

A2 的收益不是一个可以被 fanout loss 简单净化的 sparse geometry improvement。
它更像是高 fanout semantic hub 带来的 coverage/retrieval tradeoff。

既然 R@1000 已经有足够 positive，
下一轮应验证 ranking 能否解决 compression；
而不是继续在 Stage-A manifold 上挤压 A2。

如果 PPLX-R 或 reranker audit 证明 R@1000 可以稳定压到 R@100/R@20，再把这个信号蒸馏回 SAE；如果它们也失败，就说明当前瓶颈不在 Stage-A fanout，也不在简单 ranking adapter，而要检查 teacher、文本、qrel 或底层 embedding 信息上限。
