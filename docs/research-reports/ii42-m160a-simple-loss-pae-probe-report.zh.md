# M160A Simple-Loss 与 PAE-Style Geometry Probe 报告

日期：2026-06-04

本报告记录 M160A SAE 检索线的 simple-loss C6、复杂 C6、broad Stage-B、
Stage-A 系列 checkpoint 的 fixed-profile full eval 和后续 geometry probe
结果。重点问题是：

```text
simple-loss 为什么可能比复杂 loss 更有效？
这种有效性是来自真实 sparse score geometry 改善，还是来自偶然的 top100 排序变化？
```

相关产物：

```text
full_eval_root=/home/huoju/leask/runs/ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1
pae_probe_root=/home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1
followup_probe_root=/home/huoju/leask/runs/ii42-m160a-followup-geometry-probes-v1
pae_probe_script=scripts/research_sae_m160_pae_geometry_probe.py
followup_probe_script=scripts/research_sae_m160_followup_geometry_probe.py
```

PAE 参考论文：

```text
https://arxiv.org/html/2605.07915
```

## 1. 测试目标

这次测试固定同一个 full-corpus 检索 profile：

```text
corpus_root=/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
score_fusion_sae_weight=1.0
score_fusion_bm25_weight=0.45
top_k=100
```

这样可以避免把 checkpoint 几何差异和部署参数差异混在一起。旧 full eval
里有不同的 active-k、DF 阈值或 fusion 权重，不作为本次横向比较依据。

## 2. Simple-Loss 的简化逻辑

`simple_c6` 使用复杂 C6 相同的 C6 official dense-miss candidate rows，但
从干净 broad Stage-B checkpoint 启动：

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

这些项分别试图兼顾 candidate coverage、qrel 排序、teacher/dense score
分布保持、BM25 complement 和 scale 稳定。

simple-loss 则把目标收缩为：

```text
L = multi-positive CE(BM25+SAE fused scores, qrels)
```

实际训练参数：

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

因此 simple run 是一次很干净的 loss probe：

```text
不保护 dense geometry；
不学习全局 fusion scale；
不加 reconstruction/complement/recall 辅助项；
只看 qrel multi-positive CE 会怎样改写 SAE score geometry。
```

## 3. Simple 可能更有效的原因

### 3.1 目标直接对齐最终排序

当前 serving 形态是：

```text
BM25 候选 + SAE sparse 候选 -> fixed score fusion -> top-k ranking
```

`multi_ce` 直接优化同一 query 内 qrel 正例相对负例的位置，不要求 SAE
继续复制 dense embedding 的排序，也不要求重建原 embedding。对 C6
dense-miss surface 来说，这个目标更贴近真实问题：把 dense 能找到、但
BM25+SAE 没排好的正例推上去。

### 3.2 避免 teacher geometry 牵制

如果 dense embedding 的 geometry 只表达语义相似性，而 qrel relevance
需要更强的检索判别性，那么过强的 `teacher_kl` / reconstruction 会保护
一个不完全适合搜索的 geometry。simple-loss 允许 sparse geometry 更自由地
向 qrel ranking 移动。

### 3.3 固定 scale 排除了 calibrator 混杂

simple-loss 冻结 `SAE=1.0, BM25=0.45`。如果指标提升，主要来自 atoms
和 sparse score geometry 的变化，而不是学到了另一个全局 score calibrator。

### 3.4 风险

simple-loss 的风险也很明确：

- 可能过拟合 C6 candidate rows；
- 可能只改善 top100 排序，deep coverage 没变；
- 可能依赖高 DF atoms，导致 serving fanout 变差；
- 可能牺牲 query 局部连续性；
- 可能只是 dense-ordering preservation 下降后的偶然 qrel 增益。

后续 probe 正是为了检查这些风险。

## 4. PAE 理论与检索指标映射

PAE 论文的核心观点是：autoencoder 的 latent space 不能只看
reconstruction fidelity，还要看 latent manifold 是否适合下游模型学习。
PAE 把 diffusion-friendly latent manifold 拆成：

```text
SSC: Spatial Structure Coherence
LPC: Local Perceptual Continuity
GSQ: Global Semantic Quality
eRank: latent capacity utilization
```

本项目没有 diffusion denoiser，下游是 sparse inverted index retrieval，
所以指标需要转译。

### 4.1 GSQ-R：全局语义邻域质量

检索版 GSQ-R 关心：

```text
SAE/BM25+SAE top-k 是否包含 qrel 正例？
dense 能命中的正例是否被 sparse/fused ranking 保留？
first positive 是否更靠前？
```

对应指标：

- BM25+SAE R@100；
- SAE-only R@100 / R@1000；
- dense-hit / BM25+SAE-miss rate；
- dense positives preserved；
- first positive rank bucket。

### 4.2 SSC-R：atom 结构与判别性

检索版 SSC-R 关心：

```text
query 和正例 document 共享的 atoms 是否贡献更高？
这些 atoms 是否也大量给 false positives 加分？
```

对应指标：

- positive shared atom contribution；
- negative shared atom contribution；
- positive-negative contribution margin；
- top positive atoms 与 top negative atoms 的重叠；
- 高 DF atoms / fanout。

### 4.3 LPC-R：局部连续性

检索版 LPC-R 关心相近 query 的 active atoms 和 ranking 是否稳定：

- dense-neighbor query active atom Jaccard；
- weighted sparse cosine；
- SAE top100 Jaccard；
- first positive rank drift。

它在本项目中是 brittleness probe，不是主优化目标。搜索允许边界尖锐，
但同意图 query 不应完全跳变。

### 4.4 eRank-R / P2：容量利用与 fanout

本项目不要求 16384 atoms 均匀使用，因为 serving 只暴露 top-k atoms。
真正关心的是：

- dead atom ratio；
- atom DF entropy / Gini；
- top 1% atoms postings share；
- postings touched；
- accumulator entries。

## 5. Fixed-Profile Full Eval

| checkpoint | BM25+SAE R@100 | MRR@20 | MAP@100 | SAE R@100 | SAE postings |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stagea_v1_best` | 0.2950 | 0.2538 | 0.1286 | 0.2724 | 1005972 |
| `stagea_v1_latest` | 0.3067 | 0.2594 | 0.1311 | 0.2887 | 1852833 |
| `stagea_cont_e3_best` | 0.3069 | 0.2742 | 0.1381 | 0.2896 | 1953375 |
| `stagea_cont_e3_latest` | 0.3066 | 0.2744 | 0.1356 | 0.2911 | 1963263 |
| `broad_stageb` | 0.3114 | 0.2784 | 0.1412 | 0.2943 | 2241565 |
| `complex_c6` | 0.3354 | 0.2980 | 0.1504 | 0.3279 | 2318261 |
| `simple_c6` | 0.3334 | 0.3342 | 0.1599 | 0.3378 | 2093146 |

结论：

- Stage-A v1 best 是低 fanout、低检索质量的早期 sparse geometry。
- Stage-A v1 latest 提升了 coverage，但 postings 从约 `1.01M` 升到
  `1.85M`，代价明显。
- Stage-A continuation E3 已经接近 broad Stage-B 的 MRR，但 R@100 和
  SAE-only R@100 仍低。
- broad Stage-B 继续改善 top100 ranking，是从 Stage-A 到 retrieval
  alignment 的关键步骤。
- complex C6 的 R@100 最高，但只比 simple C6 高 `0.0019`。
- simple C6 的 MRR@20、MAP@100、SAE-only R@100 都最高。

## 6. Deep SAE@1000 Coverage

| checkpoint | SAE R@100 | SAE R@1000 | query hit@1000 |
| --- | ---: | ---: | ---: |
| `stagea_v1_best` | 0.2724 | 0.3911 | 0.7585 |
| `stagea_v1_latest` | 0.2887 | 0.4154 | 0.7743 |
| `stagea_cont_e3_best` | 0.2896 | 0.4294 | 0.7844 |
| `stagea_cont_e3_latest` | 0.2911 | 0.4321 | 0.7912 |
| `broad_stageb` | 0.2943 | 0.4387 | 0.8002 |
| `complex_c6` | 0.3279 | 0.4903 | 0.8679 |
| `simple_c6` | 0.3378 | 0.4960 | 0.8725 |

这个结果很关键：simple C6 不只是 top100 排序更好，它的 SAE@1000
deep coverage ceiling 也最高。complex C6 没有在 deep coverage 上反超
simple C6。

解释：

```text
Stage-A -> broad Stage-B：主要改善 retrieval alignment 和 top100 压缩；
broad Stage-B -> C6：显著提高 deep coverage 和 top100 ranking；
complex C6 -> simple C6：simple 同时保留更高 SAE@1000 ceiling 和更好 top20 排序。
```

## 7. Atom-Level Utility Probe

这里看 BM25+SAE top100 中，query-doc shared atoms 对正例和负例的贡献。

| checkpoint | pos contrib | neg contrib | margin | top50 pos/neg overlap | positive query hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stagea_v1_best` | 0.3515 | 0.2358 | 0.1156 | 16 | 0.6637 |
| `stagea_v1_latest` | 0.3553 | 0.2502 | 0.1052 | 22 | 0.6738 |
| `stagea_cont_e3_best` | 0.3688 | 0.2503 | 0.1186 | 20 | 0.6896 |
| `stagea_cont_e3_latest` | 0.3683 | 0.2498 | 0.1184 | 20 | 0.6874 |
| `broad_stageb` | 0.3534 | 0.2315 | 0.1219 | 16 | 0.6986 |
| `complex_c6` | 0.3496 | 0.2304 | 0.1192 | 20 | 0.7517 |
| `simple_c6` | 0.3492 | 0.2238 | 0.1253 | 23 | 0.7517 |

simple C6 的正例贡献不是最高，但负例贡献最低，因此正负 margin 最高。
这提示 simple-loss 的收益可能不是“更猛烈地推高正例 atom score”，而是：

```text
更好地压低 BM25+SAE top100 中 false positives 的 shared-atom contribution。
```

这和 full eval 中 MRR/MAP 提升一致：它更会排序，而不只是扩大候选覆盖。

## 8. Local Continuity Probe

| checkpoint | active atom Jaccard | sparse cosine | SAE top100 Jaccard |
| --- | ---: | ---: | ---: |
| `stagea_v1_best` | 0.1321 | 0.2794 | 0.0713 |
| `stagea_v1_latest` | 0.1182 | 0.3023 | 0.0689 |
| `stagea_cont_e3_best` | 0.1271 | 0.3385 | 0.0705 |
| `stagea_cont_e3_latest` | 0.1278 | 0.3383 | 0.0705 |
| `broad_stageb` | 0.1482 | 0.3447 | 0.0619 |
| `complex_c6` | 0.1510 | 0.3608 | 0.0597 |
| `simple_c6` | 0.1475 | 0.3521 | 0.0669 |

simple C6 没有表现出明显局部连续性崩坏：

- active atom Jaccard 与 broad/complex 接近；
- sparse cosine 高于 broad，低于 complex；
- SAE top100 Jaccard 高于 complex。

因此当前没有证据表明 simple-loss 带来了严重 brittleness。

## 9. Utilization / Fanout Probe

| checkpoint | top1% postings share | doc DF Gini | dead doc atom ratio |
| --- | ---: | ---: | ---: |
| `stagea_v1_best` | 0.0922 | 0.4164 | 0.1194 |
| `stagea_v1_latest` | 0.1644 | 0.6861 | 0.1178 |
| `stagea_cont_e3_best` | 0.1355 | 0.6915 | 0.0964 |
| `stagea_cont_e3_latest` | 0.1374 | 0.6901 | 0.0906 |
| `broad_stageb` | 0.1582 | 0.7478 | 0.0897 |
| `complex_c6` | 0.1536 | 0.7532 | 0.0902 |
| `simple_c6` | 0.1461 | 0.7231 | 0.0905 |

simple C6 的 serving shape 很健康：

- top1% postings share 低于 broad 和 complex；
- doc DF Gini 低于 broad 和 complex；
- postings touched 也低于 broad 和 complex。

所以 simple C6 没有通过少数高频 atoms 刷指标。相反，它在提升质量的同时让
doc atom 分布略微更均衡。

## 10. Checkpoint 解释

### stagea_v1_best

低 fanout、低 concentration，但检索质量和 deep coverage 都低。它更像一个
还未 retrieval-aligned 的 sparse autoencoder 几何。

### stagea_v1_latest

相对 best 提升了 R@100 和 SAE@1000，但 top1% postings share 明显上升。
这像是 Stage-A 后段通过更高频 atoms 扩大覆盖，质量收益有限。

### stagea_cont_e3_best/latest

deep coverage 已接近 broad Stage-B，但 top100 recall 和 SAE-only R@100 仍低。
说明 continuation Stage-A 已经有较多潜在覆盖，Stage-B 的主要作用是把这些
覆盖压缩进更可用的 top100 排序。

best 和 latest 很接近，continuation 后段没有明显继续提升。

### broad_stageb

比 Stage-A 更 retrieval-aligned，full eval 指标提升，但仍偏 dense-like。
它是稳定 initializer，但不是当前最好的 serving checkpoint。

### complex_c6

R@100 最高，但 MRR/MAP 不高，fanout 最大，doc DF Gini 最高。它可能更偏
coverage/recalibration，但排序 geometry 不如 simple。

### simple_c6

simple C6 是当前最优主线：

- SAE@1000 ceiling 最高；
- SAE-only R@100 最高；
- BM25+SAE MRR@20 和 MAP@100 最高；
- dense-hit miss 最低；
- atom utility margin 最高；
- postings/fanout 低于 broad 和 complex；
- continuity 没有明显劣化。

## 11. 当前结论

当前证据支持把 `simple_c6` 作为 M160A 主 checkpoint：

```text
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt
```

`complex_c6` 保留为 recall-control checkpoint：

```text
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt
```

最重要的新结论是：

```text
simple C6 的优势不是 top100 偶然排序。
它同时提高 SAE@1000 deep coverage、降低 false-positive atom contribution、
降低 fanout/concentration，并保持可接受的局部连续性。
```

这更像是一次有效的 retrieval-specific geometry rewrite，而不是简单蒸馏
dense embedding。

## 12. 后续工作

目前四项建议已经完成第一轮：

1. Atom-level utility probe：已完成。
2. Deep SAE@1000 coverage：已完成。
3. Stage-A checkpoint 加入矩阵：已完成，同步并评估 best/latest。
4. Query local continuity：已完成，作为 brittleness probe。

后续可以继续做的不是更多 probe，而是训练策略验证：

- 以 simple-loss 为主线做更大/更多样的 hard surface；
- 尝试在 simple-loss 上只加很轻的 fanout/DF regularization，而不是恢复完整复杂 loss；
- 保存 interval checkpoints，观察 simple-loss geometry rewrite 的时间轨迹；
- 用 atom utility 结果构造更直接的 hard-negative weighting。
