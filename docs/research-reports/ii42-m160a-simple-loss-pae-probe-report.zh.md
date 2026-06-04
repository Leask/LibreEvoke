# M160A Simple-Loss 与 PAE-Style Geometry Probe 报告

日期：2026-06-04

本报告记录 M160A 当前三组 checkpoint 的 fixed-profile full eval 和
PAE-style geometry probe 结果，并解释为什么 `simple_c6` 可能比复杂 C6
loss 更有效。

相关产物：

```text
full_eval_root=/home/huoju/leask/runs/ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1
probe_root=/home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1
probe_script=scripts/research_sae_m160_pae_geometry_probe.py
plan_doc=ii42-m160a-pae-geometry-probe-plan.md
```

PAE 参考论文：

```text
https://arxiv.org/html/2605.07915
```

## 1. 测试目标

这次测试不是为了证明某个 checkpoint 在所有场景下绝对最好，而是为了回答一个更具体的问题：

```text
在相同 full-corpus 检索 profile 下，simple-loss C6 和复杂 C6 分别怎样改变 SAE sparse score geometry？
```

因此所有 checkpoint 使用同一套配置：

```text
corpus_root=/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
score_fusion_sae_weight=1.0
score_fusion_bm25_weight=0.45
top_k=100
```

这个固定 profile 很重要。旧 full eval 里有不同的 `active_k`、DF 阈值和
fusion 权重，不能直接比较。

## 2. Simple-Loss 的简化逻辑

`simple_c6` 使用和复杂 C6 相同的 C6 official dense-miss candidate rows，但从干净的 broad Stage-B checkpoint 启动：

```text
init_checkpoint=/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt
train_rows=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows
```

复杂 C6 的训练目标包含多项：

```text
loss_recall=1.35
loss_multi_ce=1.0
loss_teacher_kl=0.65
loss_complement=0.75
loss_scale_regularization=0.01
```

这些项大致对应：

- `recall`：让正例进入候选集合；
- `multi_ce`：让 qrel 正例在同一 query 的候选里排到更高；
- `teacher_kl`：维持与 teacher/dense score 分布的相似性；
- `complement`：强调 BM25 不足处的补充能力；
- `scale_regularization`：约束 SAE/BM25 score scale 不要漂移太大。

`simple_c6` 则把目标收缩为：

```text
L = multi-positive CE(BM25+SAE fused scores, qrels)
```

实际参数：

```text
loss_recall=0.0
loss_single_ce=0.0
loss_multi_ce=1.0
loss_teacher_kl=0.0
loss_complement=0.0
loss_final_hard_pairwise=0.0
loss_sae_hard_pairwise=0.0
loss_reconstruction=0.0
loss_k_budget=0.0
loss_scale_regularization=0.0
initial_sae_scale=1.0
initial_bm25_scale=0.45
freeze_fusion_scales=true
```

这相当于一次有意的 probe：

```text
只问一个问题：如果不保护 dense geometry、不训练全局 scale、不加补充项，
仅用 qrel multi-positive CE 更新 SAE 表征，geometry 会往哪里走？
```

## 3. Simple 可能更有效的原因

### 3.1 目标更直接

当前服务形态最终关心的是：

```text
BM25 候选 + SAE sparse 候选 -> fixed score fusion -> top-k ranking
```

`multi_ce` 直接优化同一 query 内 qrel 正例相对负例的位置。它不要求 SAE 继续像 dense embedding，也不要求重建原 embedding。对于 C6 dense-miss 场景，这种目标更贴近“把 dense 能找到但 SAE/BM25 没排好的正例推上去”。

复杂 C6 中的 `teacher_kl` 和 reconstruction 类目标可能会保留原 dense score geometry。但如果 dense geometry 本身并不是 qrel ranking 的最优几何，过强的保留会限制 SAE 往更适合检索 qrel 的方向移动。

### 3.2 固定 fusion scale 消除了一个混杂因素

simple-loss 冻结 `SAE=1.0, BM25=0.45`，因此训练不能靠全局调 scale 来改善指标，只能改变 sparse representation 本身。

这让 simple run 的收益更容易解释：

```text
如果指标提升，主要来自 atoms/score geometry 的变化，而不是第二个 calibrator。
```

### 3.3 C6 数据本身是 hard surface

C6 official dense-miss 数据不是普通随机样本，而是针对 dense 能 recall、SAE/BM25 不能很好处理的困难面。因此 simple-loss 的梯度集中在真正需要修正的区域：

```text
正例已经在 dense neighborhood 中有信号，
但 SAE sparse geometry 没把它转成可检索或可排序的 atom overlap。
```

在这种数据上，额外的 teacher/regularization 项可能会稀释主要梯度。

### 3.4 风险

simple-loss 更有效并不意味着复杂 loss 永远没价值。风险包括：

- 可能过拟合 C6 candidate rows；
- 可能降低与 dense embedding 的整体排序一致性；
- 可能改善 top100 ranking，但深层 SAE@1000 coverage 没变；
- 可能依赖少量高效 atoms，需要 atom-level utility probe 确认。

本次 full-corpus eval 和 PAE-style probe 的意义，是检查这些风险是否已经在全库评估中显现。

## 4. PAE 理论与本项目的指标映射

PAE 的核心观点是：autoencoder 的 latent space 不能只看 reconstruction fidelity，还要看 latent manifold 是否适合下游模型学习。PAE 论文把 diffusion-friendly latent manifold 拆成三个主要性质：

```text
SSC: Spatial Structure Coherence
LPC: Local Perceptual Continuity
GSQ: Global Semantic Quality
```

并把 `eRank` 作为 latent capacity utilization 的补充诊断。

本项目没有 diffusion denoiser，SAE 的下游是 sparse inverted index retrieval。因此不能照搬图像领域指标，而要映射成检索版 geometry 指标。

### 4.1 GSQ-R：全局语义邻域质量

PAE 中 GSQ 关心“语义相近样本是否在 latent manifold 中组织得更紧凑”。在检索里，对应的是：

```text
SAE/BM25+SAE top-k 里是否包含 qrel 正例？
dense 能命中的正例是否仍被 SAE/BM25+SAE 保留？
first positive 是否更靠前？
```

本次使用的 GSQ-R 指标：

- BM25+SAE `R@100`；
- BM25+SAE query hit rate；
- dense-hit / BM25+SAE-miss rate；
- dense positives preserved；
- first positive rank bucket。

这是当前最重要的 probe，因为它直接对应检索质量。

### 4.2 SSC-R：atom 结构与判别性

PAE 中 SSC 关心 latent token 的结构一致性和实例区分能力。映射到 SAE 检索，就是：

```text
query 和正例 document 共享的 atoms 是否有判别性？
这些 atoms 是否也大量出现在 hard negatives 上？
```

理想的 SSC-R 是：

- 正例共享 atoms contribution 高；
- false positive 共享 atoms contribution 低；
- 高 DF atoms 不主导 score；
- atom win/loss utility 清晰。

本次 rankings-artifact probe 没有重算 atom-level contribution，因此 SSC-R 只通过 fanout 和 ranking 侧面观察。后续如果需要更强证据，应补 atom utility probe。

### 4.3 LPC-R：局部连续性

PAE 中 LPC 关心 latent manifold 的局部平滑：邻近 latent 点的 decoded output 不应突然跳变。检索里对应的是：

```text
相近 query 或同意图 paraphrase 的 active atoms、top-k ranking、scores 是否稳定？
```

但 LPC-R 在本项目中不是第一优先级。搜索允许边界是尖锐的，只要 intent 变化真实存在。因此 LPC-R 更适合作为 brittleness probe，而不是主优化目标。

### 4.4 eRank-R / P2：容量利用与 fanout

PAE 中 eRank 用于辅助判断 latent 维度是否被有效利用。SAE 检索里不要求 16384 atoms 均匀使用，因为 serving 只取 top-k atoms。真正需要关心的是：

```text
是否有 collapse？
是否少数高 DF atoms 占据大量 postings？
是否 fanout 变大导致成本上升？
```

本次 P2 只使用 full evaluator 已有的 serving-side proxy：

- SAE postings touched；
- accumulator entries。

这不是完整 eRank-R。完整版本还需要 atom DF entropy、Gini、dead atom ratio、top-1% postings share。

## 5. Full Eval 结果

| checkpoint | BM25+SAE R@100 | MRR@20 | NDCG@10 | MAP@100 | SAE-only R@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `broad_stageb` | 0.3114 | 0.2784 | 0.2066 | 0.1412 | 0.2943 |
| `complex_c6` | 0.3354 | 0.2980 | 0.2249 | 0.1504 | 0.3279 |
| `simple_c6` | 0.3334 | 0.3342 | 0.2416 | 0.1599 | 0.3378 |

基础结论：

- `complex_c6` 的 BM25+SAE `R@100` 最高，但只比 `simple_c6` 高 `0.0019`。
- `simple_c6` 的排序质量显著最好：MRR@20、NDCG@10、MAP@100 全部最高。
- `simple_c6` 的 SAE-only `R@100` 也最高，说明提升不是只来自 BM25 fusion，而是 SAE sparse geometry 本身变强。

这说明 simple-loss 的主要收益不是“多找了一点 candidate”，而是“把相关文档排到了更靠前的位置”。

## 6. GSQ-R Probe 结果

| checkpoint | query hit rate | dense-hit / BM25+SAE-miss | dense positives preserved |
| --- | ---: | ---: | ---: |
| `broad_stageb` | 0.6986 | 0.0406 | 0.7443 |
| `complex_c6` | 0.7517 | 0.0237 | 0.7637 |
| `simple_c6` | 0.7517 | 0.0214 | 0.7779 |

解释：

- C6 训练确实改善了全局语义邻域质量。两个 C6 checkpoint 的 query hit rate 都从 `0.6986` 提升到 `0.7517`。
- `simple_c6` 的 dense-hit/BM25+SAE-miss rate 最低，说明 dense 能找到但 BM25+SAE 漏掉的查询更少。
- `simple_c6` 保留 dense-hit 正例的比例最高，说明它没有简单背离 dense 的 useful positives，而是更好地把这些 positive 放进了 sparse/fused top100。

first positive rank bucket 更能解释排序差异：

| checkpoint | rank 1-10 | rank 11-20 | rank 21-50 | rank 51-100 | miss |
| --- | ---: | ---: | ---: | ---: | ---: |
| `broad_stageb` | 427 | 58 | 72 | 62 | 267 |
| `complex_c6` | 477 | 62 | 80 | 47 | 220 |
| `simple_c6` | 508 | 54 | 71 | 33 | 220 |

`simple_c6` 和 `complex_c6` 的 miss 数相同，都是 `220`。差别在于 `simple_c6` 把更多 query 的 first positive 推进了 top10：

```text
simple_c6 top10 first-hit = 508
complex_c6 top10 first-hit = 477
```

这正是 `simple_c6` MRR@20 明显更高的主要原因。

## 7. Dense Geometry Preservation 结果

| checkpoint | Dense/BM25+SAE Jaccard | Spearman union | Pairwise inversion |
| --- | ---: | ---: | ---: |
| `broad_stageb` | 0.3428 | 0.2933 | 0.2965 |
| `complex_c6` | 0.3358 | 0.2754 | 0.3014 |
| `simple_c6` | 0.3268 | 0.2571 | 0.3026 |

这个结果表明：

- `broad_stageb` 最接近 dense ordering；
- `simple_c6` 最不像 dense ordering；
- C6 训练都会改变 dense geometry，其中 simple 改得更多。

这不是负面结论。当前 full eval 显示 `simple_c6` 的 qrel ranking 最好，因此更合理的解释是：

```text
simple-loss 没有努力复制 dense，而是把 sparse score geometry 推向了更适合 qrel relevance 的方向。
```

这也支持我们之前的假设：embedding dense geometry 只优化相似性，不一定等价于搜索中的准确性。SAE 如果只是蒸馏 dense，理论上上限可能受 dense 限制；但如果利用 qrel/hard negative supervision 改写 score geometry，就可能在排序质量上超过 dense。

## 8. P2 Fanout / Serving Shape

| checkpoint | SAE postings touched | accumulator entries |
| --- | ---: | ---: |
| `broad_stageb` | 2,241,565 | 817,419 |
| `complex_c6` | 2,318,261 | 826,250 |
| `simple_c6` | 2,093,146 | 797,101 |

这是 simple-loss 的一个重要正信号：

```text
simple_c6 质量最好，同时 sparse fanout 最低。
```

如果 simple-loss 的收益来自泛化很差的高 DF atoms，通常会看到 postings touched 或 accumulator entries 上升。但这次相反：`simple_c6` 的 fanout 比 broad 和 complex 都低。

因此一个合理猜测是：

```text
simple-loss 不是通过激活更多泛化 atoms 获得收益，
而是让 top-k active atoms 更集中、更有效地区分 qrel positives。
```

这个猜测仍需要 atom-level utility probe 验证。

## 9. Checkpoint-by-Checkpoint 分析

### 9.1 broad_stageb

特性：

- 最接近 dense geometry；
- dense/BM25+SAE Jaccard 和 Spearman 最高；
- pairwise inversion 最低；
- 但 GSQ-R 和 full eval 指标最低。

猜测：

```text
broad_stageb 仍然主要是一个干净、通用、dense-like 的 sparse projection。
它保留了 embedding 的相似性结构，但没有针对 C6 dense-miss/hard qrel 面做足够排序修正。
```

它适合作为稳定 initializer 和对照，不适合作为当前最终主线 checkpoint。

### 9.2 complex_c6

特性：

- BM25+SAE `R@100` 最高；
- query hit rate 和 simple 相同；
- miss 数和 simple 相同；
- 但 top10 first-hit 明显少于 simple；
- fanout 最高；
- dense geometry preservation 介于 broad 和 simple 之间。

猜测：

```text
complex loss 的 recall/complement/teacher 项确实扩大了 coverage，
但也让 ranking geometry 更保守或更分散。
```

它可能在 tail recall 上略有优势，但没有把更多正例推到 top10。复杂目标中的 teacher-preservation 和 complement 项可能在保护 dense-like geometry、补 BM25 短板、优化 qrel CE 之间产生冲突。

另一个可能性是：complex loss 让更多 atoms 或更高 fanout 参与检索，带来一点 R@100，但这些新增候选的排序质量不够高。

### 9.3 simple_c6

特性：

- MRR@20、NDCG@10、MAP@100 最高；
- SAE-only R@100 最高；
- dense-hit/BM25+SAE-miss 最低；
- dense positives preserved 最高；
- top10 first-hit 最多；
- fanout 最低；
- 与 dense ordering 最不一致。

猜测：

```text
simple_c6 学到的是更 retrieval-specific 的 sparse score geometry。
它没有把 dense 排序当作必须保留的目标，而是直接利用 C6 qrel supervision
重排了 atoms/score，使正例更早出现。
```

这解释了为什么它的 dense-rank preservation 指标较低，但 full eval 排序质量更高。

## 10. 当前结论

当前证据支持把 `simple_c6` 作为 M160A 的主 checkpoint：

```text
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt
```

理由：

- full-corpus 排序指标最好；
- SAE-only 本身也最好；
- dense-hit miss 最低；
- top10 first positive 最多；
- sparse fanout 最低；
- 没有看到 simple-loss 用更差 serving shape 换质量的迹象。

`complex_c6` 应保留为 recall-control checkpoint：

```text
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt
```

它的价值是验证复杂 loss 是否在更大评估集、更深候选池或不同 fusion profile 下仍能带来 recall 优势。

## 11. 后续建议

优先级最高的后续 probe：

1. Atom-level utility probe

   验证 `simple_c6` 的收益是否来自更有判别性的 shared atoms，而不是少数偶然高分 atoms。

2. Deep SAE@1000 coverage

   检查 `complex_c6` 的 R@100 微弱优势是否代表更大的 deep recall ceiling。

3. Stage-A checkpoint 加入矩阵

   同步 remote Stage-A best/latest 后，看从 Stage-A 到 broad Stage-B 到 C6 的 geometry 演化。

4. Query local continuity

   只作为 brittleness probe。当前搜索任务不要求像 diffusion latent 那样平滑，但同意图 query 的 active atoms 不应完全跳变。

## 12. 一句话总结

`simple_c6` 的结果更像是一次有效的 geometry rewrite：它牺牲了一部分 dense-ordering preservation，但换来了更好的 qrel ranking、更低的 dense-hit miss 和更低的 sparse fanout。对于当前 BM25+SAE sparse retrieval 目标，这比复杂 loss 的轻微 recall 优势更有价值。
