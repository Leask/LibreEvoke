# II-42 M160A SAE 当前状态与 Simple C6 决策报告

日期：2026-06-04

本报告是 M160A SAE 主线的当前总览，覆盖项目背景、模型架构、数据与训练
方法、评估方法、主要 checkpoint 节点的决策变化，以及为什么当前应把
`simple_c6` 作为最佳主 checkpoint。更细的 PAE-style geometry probe 结果见：

```text
docs/research-reports/ii42-m160a-simple-loss-pae-probe-report.zh.md
docs/research-reports/ii42-m160a-pae-geometry-probe-plan.md
```

## 1. 项目背景

M160A 是 II-42 当前 SAE 检索主线。它的目标不是直接替代 BM25 的倒排索引
机制，而是把 dense embedding 的一部分 score geometry 学成可索引的稀疏
atoms：

```text
dense embedding -> SAE encoder -> top-k sparse atoms -> sparse inverted index
```

在线检索形态可以理解为：

```text
BM25 候选/得分 + SAE sparse atoms 候选/得分 -> fixed score fusion -> top-k
```

因此，SAE 在工程上更接近一种 learned sparse expansion / learned sparse
semantic term system。它把原本需要 dense vector ANN 才能表达的相似性关系，
压缩到 `16384` 个 latent atoms 中，再用每条 query/doc 的 top-k active atoms
进入倒排索引式检索。最终的目标是：

- 保留 dense embedding 的语义覆盖能力；
- 让检索仍然可以落在 BM25/倒排索引友好的稀疏结构上；
- 降低 dense vector serving 和存储压力；
- 通过 Stage-B/C 训练把 sparse score geometry 从“相似性”进一步推向 qrel
  relevance ranking。

当前项目中的关键理解是：SAE 学到的是 embedding score geometry 的一个稀疏
近似和重塑版本，而不是一个纯文本生成模型。它能否超过 dense-only，取决于
后续监督是否能把 embedding 的相似性结构改写成更适合搜索排序的结构。

## 2. 模型架构

当前 M160A 使用 `diffsae` 中的 `AdaptiveTopKSAE` 和
`DifferentiableSparseRetriever`：

```text
SAE backbone: AdaptiveTopKSAE
d_model: 1024
n_features: 16384
feature_k: 96
dynamic_k: false
scoring: SparseDotConfig(normalize=true, score_scale=20.0)
```

工程实现中的结构是：

```text
输入 embedding x [1024]
  -> encoder: Linear(1024, 16384)
  -> activation + top-k mask
  -> sparse latent z, 固定保留 96 个 active atoms
  -> decoder: Linear(16384, 1024), 用于 Stage-A/训练期 reconstruction
  -> sparse dot score, 用于 query-doc 检索打分
```

`DifferentiableSparseRetriever` 有 `query_sae` 和 `doc_sae` 两侧接口，但当前
M160A 构建时只传入一套 `AdaptiveTopKSAE`，`doc_sae` 默认与 `query_sae`
共享权重。因此 query 和 doc 是两侧编码、同一套 atoms 空间、同一套 SAE 参数。

参数量量级由 encoder/decoder 两个大矩阵决定：

```text
encoder weight: 1024 * 16384
decoder weight: 16384 * 1024
bias: 16384 + 1024
独立 SAE 参数量约 33.6M
```

训练和评估时会固定：

```text
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
score_fusion_sae_weight=1.0
score_fusion_bm25_weight=0.45
```

这里的 `96` 是实际进入稀疏检索的 active atom 数量，不是 16384 维全量向量
都被存储或参与 postings 遍历。16384 是可用 latent vocabulary 的容量。

## 3. 数据与训练方法

当前本地训练和评估环境在：

```text
workspace=/home/huoju/Work/II-42-dev
runtime_root=/home/huoju/leask
runs_root=/home/huoju/leask/runs
eval_corpus=/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus
```

M160A 的训练分成三个关键阶段。

### 3.1 Stage-A: broad sparse geometry pretrain

Stage-A 用大规模 PPLX embedding surface 训练 SAE，使 1024 维 dense embedding
能够被 16384 atoms、top-96 active atoms 的 sparse representation 近似。核心
loss 包括 reconstruction、cosine、dense-neighborhood KL/MSE、activation L1
和 fanout regularization。

Stage-A 的作用是形成基础 atom vocabulary 和 sparse neighborhood，不直接以
最终 qrel ranking 为唯一目标。

主要 checkpoint：

```text
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_best.pt
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_latest.pt
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_latest.pt
```

### 3.2 Broad Stage-B: retrieval alignment

Broad Stage-B 从 Stage-A checkpoint 出发，在 candidate rows 上训练
`DifferentiableSparseRetriever`，把 Stage-A 学到的 sparse neighborhood 对齐
到检索 ranking。它开始显式使用 BM25+SAE fusion 和 qrel/dense supervision，
是从“可重建的 sparse embedding”到“可用检索器”的关键转折。

当前 clean broad Stage-B checkpoint：

```text
/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt
```

这个 checkpoint 是后续 simple C6 的 initializer，也是判断 C6 是否真正带来
geometry 改善的干净 baseline。

### 3.3 C6 official dense-miss: hard surface training

C6 official dense-miss rows 的目标是补上 dense 能 recall 到、但当前 BM25+SAE
无法正确覆盖或排序的样本。训练数据路径：

```text
train_rows=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows
eval_rows=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
```

这里产生了两条 C6 分支：

复杂 C6：

```text
checkpoint=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt
loss_recall=1.35
loss_multi_ce=1.0
loss_teacher_kl=0.65
loss_complement=0.75
loss_scale_regularization=0.01
```

复杂 C6 的设计意图是同时保护 coverage、qrel ranking、dense teacher geometry、
BM25 complement 和 score scale 稳定。它更像一个多目标平衡版本。

Simple C6：

```text
checkpoint=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt
init_checkpoint=/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt
steps=9000
eval_every=1000
initial_sae_scale=1.0
initial_bm25_scale=0.45
freeze_fusion_scales=true
loss_multi_ce=1.0
all_other_losses=0.0
```

Simple C6 的实际目标可以写成：

```text
L = multi-positive CE(BM25+SAE fused scores, qrels)
```

它去掉 teacher KL、complement、recall auxiliary、reconstruction、hard pairwise
和 scale regularization，并冻结 fusion scale。这样做的意义是把 C6 变成一次
清晰的 loss probe：只观察 qrel multi-positive CE 对 sparse score geometry
本身的改写效果。

## 4. 评估方法

当前所有关键 checkpoint 都用同一个 fixed-profile full-corpus eval 横向比较：

```text
full_eval_root=/home/huoju/leask/runs/ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1
corpus_root=/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
score_fusion_sae_weight=1.0
score_fusion_bm25_weight=0.45
top_k=100
```

固定 profile 很重要，因为旧结果里可能使用过不同 active-k、DF cap 或 fusion
权重。当前决策只看同一 profile 下的 checkpoint 差异，避免把部署参数差异误
认为模型差异。

主要检索指标：

- `BM25+SAE R@100`：最终 fusion 检索覆盖能力；
- `MRR@20`：首个正例前排能力；
- `MAP@100`：top100 内整体排序质量；
- `SAE R@100`：不依赖 BM25 后 SAE 自身的检索能力；
- `SAE postings`：serving fanout / sparse index 成本 proxy。

此外，本次还做了 PAE-style geometry probe。PAE 原论文关心 latent manifold
是否适合 diffusion denoiser；本项目没有 denoiser，因此指标被转译为检索版：

- `GSQ-R`：qrel / dense-neighborhood 在 SAE ranking 中是否保留；
- `SSC-R`：query-doc shared atoms 对正例和负例是否有判别 margin；
- `LPC-R`：相近 query 的 active atoms 和 ranking 是否稳定；
- `eRank-R / P2`：atom 使用率、dead atoms、DF concentration、postings fanout。

probe 产物：

```text
pae_probe_root=/home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1
followup_probe_root=/home/huoju/leask/runs/ii42-m160a-followup-geometry-probes-v1
```

## 5. Checkpoint 节点与决策变化

### 5.1 Stage-A v1 best: 稀疏结构成立，但 retrieval 还不够

`stagea_v1_best` 的 fanout 低、top1% postings share 低，但 full-corpus 检索
质量也低：

```text
BM25+SAE R@100=0.2950
MRR@20=0.2538
SAE R@100=0.2724
SAE R@1000=0.3911
```

决策含义：Stage-A best 证明 sparse atoms 可以工作，但它还只是
retrieval-unaware 的基础 geometry，不能作为主检索 checkpoint。

### 5.2 Stage-A v1 latest: coverage 提升，但 fanout 明显上升

`stagea_v1_latest` 相比 best 提升了 R@100 和 SAE deep coverage：

```text
BM25+SAE R@100: 0.2950 -> 0.3067
SAE R@1000: 0.3911 -> 0.4154
SAE postings: 1.01M -> 1.85M
top1% postings share: 0.0922 -> 0.1644
```

决策含义：继续训练 Stage-A 能扩大覆盖，但有明显高频 atom / fanout 代价。
这提示单靠 Stage-A 不足以得到好的 serving geometry，需要 Stage-B 做
retrieval alignment。

### 5.3 Stage-A continuation E3: 成为更好的 Stage-B initializer

`stagea_cont_e3_best/latest` 的 deep coverage 接近 broad Stage-B，但 top100
排序仍不足：

```text
stagea_cont_e3_best:  BM25+SAE R@100=0.3069, MRR@20=0.2742, SAE R@1000=0.4294
stagea_cont_e3_latest: BM25+SAE R@100=0.3066, MRR@20=0.2744, SAE R@1000=0.4321
```

决策含义：E3 continuation 已经提供较好的 latent coverage，best/latest 差异
很小，因此不需要继续在 Stage-A 末端消耗太多训练预算。它的主要价值是作为
Stage-B 的基础。

### 5.4 Broad Stage-B: 从 sparse autoencoder 变成 retrieval-aligned retriever

`broad_stageb` 相比 Stage-A continuation 有稳定提升：

```text
BM25+SAE R@100=0.3114
MRR@20=0.2784
MAP@100=0.1412
SAE R@100=0.2943
SAE R@1000=0.4387
```

决策含义：broad Stage-B 是当前 C6 的干净起点。它保留较多 dense-like
geometry，但已经把 Stage-A coverage 更好地压缩进 top100 排序。后续所有 C6
判断都应该相对这个 clean broad checkpoint 进行，而不是相对已经经过复杂 C6
训练的 checkpoint。

### 5.5 Complex C6: recall 最高，但排序和成本不占优

`complex_c6` 在 fixed-profile full eval 中有最高 BM25+SAE R@100：

```text
BM25+SAE R@100=0.3354
MRR@20=0.2980
MAP@100=0.1504
SAE R@100=0.3279
SAE R@1000=0.4903
SAE postings=2.32M
```

决策含义：复杂 C6 的多目标 loss 确实提升 coverage，但它没有把提升很好地转化
成前排排序质量。它更像一个 recall-control checkpoint，可以保留作对照，但不
适合作为当前主线最佳。

### 5.6 Simple C6: 当前主 checkpoint

`simple_c6` 的 R@100 略低于 complex C6，但排序、SAE-only 和 fanout 都更好：

```text
BM25+SAE R@100=0.3334
MRR@20=0.3342
MAP@100=0.1599
SAE R@100=0.3378
SAE R@1000=0.4960
SAE postings=2.09M
```

决策含义：simple C6 不是只在某个 top100 排序上偶然胜出。它同时提高
SAE-only coverage、deep SAE ceiling、前排排序质量，并降低 fanout，因此当前
应作为 M160A 主 checkpoint。

## 6. Fixed-Profile 结果总表

| checkpoint | BM25+SAE R@100 | MRR@20 | MAP@100 | SAE R@100 | SAE postings |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stagea_v1_best` | 0.2950 | 0.2538 | 0.1286 | 0.2724 | 1005972 |
| `stagea_v1_latest` | 0.3067 | 0.2594 | 0.1311 | 0.2887 | 1852833 |
| `stagea_cont_e3_best` | 0.3069 | 0.2742 | 0.1381 | 0.2896 | 1953375 |
| `stagea_cont_e3_latest` | 0.3066 | 0.2744 | 0.1356 | 0.2911 | 1963263 |
| `broad_stageb` | 0.3114 | 0.2784 | 0.1412 | 0.2943 | 2241565 |
| `complex_c6` | 0.3354 | 0.2980 | 0.1504 | 0.3279 | 2318261 |
| `simple_c6` | 0.3334 | 0.3342 | 0.1599 | 0.3378 | 2093146 |

关键读法：

- Stage-A 到 broad Stage-B 的主要收益是 retrieval alignment；
- broad Stage-B 到 C6 的主要收益是 hard dense-miss surface 上的 coverage 和
  ranking 改善；
- complex C6 的 R@100 比 simple C6 高 `0.0019`，但 MRR@20 低 `0.0362`，
  MAP@100 低 `0.0095`；
- simple C6 的 SAE-only R@100 和 SAE R@1000 都是最高，说明它不是靠 BM25
  fusion 掩盖 SAE 本体弱点；
- simple C6 的 postings 低于 broad Stage-B 和 complex C6，说明质量提升没有
  依赖更大的 sparse fanout。

## 7. Geometry Probe 摘要

Deep coverage：

| checkpoint | SAE R@100 | SAE R@1000 | query hit@1000 |
| --- | ---: | ---: | ---: |
| `broad_stageb` | 0.2943 | 0.4387 | 0.8002 |
| `complex_c6` | 0.3279 | 0.4903 | 0.8679 |
| `simple_c6` | 0.3378 | 0.4960 | 0.8725 |

Atom utility：

| checkpoint | pos contrib | neg contrib | margin | positive query hit |
| --- | ---: | ---: | ---: | ---: |
| `broad_stageb` | 0.3534 | 0.2315 | 0.1219 | 0.6986 |
| `complex_c6` | 0.3496 | 0.2304 | 0.1192 | 0.7517 |
| `simple_c6` | 0.3492 | 0.2238 | 0.1253 | 0.7517 |

Utilization / fanout：

| checkpoint | top1% postings share | doc DF Gini | dead doc atom ratio |
| --- | ---: | ---: | ---: |
| `broad_stageb` | 0.1582 | 0.7478 | 0.0897 |
| `complex_c6` | 0.1536 | 0.7532 | 0.0902 |
| `simple_c6` | 0.1461 | 0.7231 | 0.0905 |

Local continuity：

| checkpoint | active atom Jaccard | sparse cosine | SAE top100 Jaccard |
| --- | ---: | ---: | ---: |
| `broad_stageb` | 0.1482 | 0.3447 | 0.0619 |
| `complex_c6` | 0.1510 | 0.3608 | 0.0597 |
| `simple_c6` | 0.1475 | 0.3521 | 0.0669 |

probe 结论：

- simple C6 的 deep SAE@1000 ceiling 最高；
- simple C6 的 atom margin 最高，主要来自更低的 false-positive atom
  contribution；
- simple C6 的 top1% postings share 和 doc DF Gini 都低于 broad/complex；
- simple C6 没有出现 local continuity collapse；
- C6 相比 broad Stage-B 明显改变 dense ordering，但 simple 的改变更能转化为
  qrel ranking 质量。

## 8. 为什么 Simple 目前最佳

当前选择 simple C6，不是因为它的 loss 更“优雅”，而是因为它在目标、证据和
部署成本三方面同时更一致。

第一，simple loss 直接对齐当前 serving 排序目标。当前线上形态是固定
`SAE=1.0, BM25=0.45` 的 BM25+SAE fusion，simple C6 直接用
multi-positive CE 优化 qrel 正例在同 query candidate set 内的位置。它不要求
SAE 继续复制 dense teacher 的完整排序，也不要求重建 embedding。对于 dense
miss surface，这个目标更接近真实问题：把 dense 能找到、但 sparse/fused 检索
排不好的正例推到前面。

第二，冻结 fusion scale 排除了 calibrator 混杂。simple C6 没有通过学习全局
BM25/SAE 权重来刷指标，而是在固定 fusion 下改写 atoms 和 sparse scores。
因此 MRR/MAP/SAE-only 的提升更能说明 sparse score geometry 本身变好了。

第三，simple 没有牺牲 deep coverage。它不仅 BM25+SAE 排序好，SAE-only
R@100 和 R@1000 也是最高。这说明 simple 不是只在 top100 做了局部重排，而是
扩大了 SAE 本体能覆盖的相关文档集合。

第四，simple 的收益不是高 fanout 换来的。相比 complex C6，simple C6 的
postings touched 更少，top1% postings share 更低，doc DF Gini 更低。这对
实际倒排索引 serving 很关键，因为高频 atoms 会直接放大 postings 扫描和
accumulator 成本。

第五，simple 改善的是判别性而不是粗暴提高正例分数。atom utility probe 显示
simple 的正例 contribution 不是最高，但负例 contribution 最低，最终 margin
最高。这和 MRR/MAP 提升一致：它更像是在降低 false positives 的 shared-atom
得分，而不是简单扩大所有相关语义邻域。

第六，simple 没有明显 geometry 崩坏。它的 active atom Jaccard、sparse
cosine、SAE top100 Jaccard 与 broad/complex 接近，不支持“simple 只是过拟合
导致局部结构破碎”的解释。

因此当前主线建议是：

```text
主 checkpoint:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt

recall-control 对照:
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt

clean baseline:
/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt
```

后续如果继续训练，应该优先围绕 simple C6 做小幅、可解释的 ablation，而不是
直接回到复杂多项 loss。最有价值的下一步是：保持 frozen fusion scale 和
multi-positive CE 主目标，只单独恢复一个辅助项，观察它对 `MRR@20`、
`SAE R@1000`、atom margin、top1% postings share 的边际影响。
