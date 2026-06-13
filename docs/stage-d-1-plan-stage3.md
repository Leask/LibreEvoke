## 1. 总体判断

这轮实验没有得到可直接采用的 Stage-D checkpoint，但结果比“失败”更有信息量：

```text
Stage-D 能显著移动 shared SAE geometry；
它能提高 SAE R@100、BM25+SAE MRR，并降低 postings / DF concentration；
主要问题是 already_good@100 被挤出，不是 SAE 训练无效。
```

D4/D5/D6/D7 的 best checkpoint 全部未过原先 soft pass，原因是 `already_good@100` 掉得太多。但它们同时显示，Stage-D 方向确实在改善 SAE 排名面和稀疏分布。例如 D7-best 把 `SAE R@100` 从 D0 的 `0.749485` 提到 `0.776734`，`BM25+SAE MRR@20` 从 `0.654207` 提到 `0.690779`，postings 从 `1,129,895.1` 降到 `964,094.7`，top1% postings 和 doc DF gini 也同步下降。

所以当前结论应是：

```text
Stage-D 路线有效；
Stage-D 当前 loss / 采样 / checkpoint 选择没有守住 rank100 noharm；
下一轮应围绕 boundary-fragile already_good 做 targeted guard。
```

---

## 2. 主实验 D4/D5/D6/D7 的读法

### 2.1 直接训练版本都太激进

四个 direct best 的 noharm 都不合格：

```text
d4_best: already_good@100 = 22/32, compressible->100 = 7/54
d5_best: already_good@100 = 23/32, compressible->100 = 4/54
d6_best: already_good@100 = 23/32, compressible->100 = 5/54
d7_best: already_good@100 = 25/32, compressible->100 = 4/54
```

它们说明：

```text
D4/D5/D6/D7 都能推动 SAE geometry；
但直接训练会把一批原本在 SAE@100 内的 positives 推到边界外。
```

这不是 collapse。因为各项主指标和分布指标多数变好：

```text
SAE R@100 上升；
SAE MAP@100 上升；
BM25+SAE MRR@20 上升；
postings 下降；
top1% postings share 下降；
doc DF gini 下降。
```

换句话说，模型没有变差成“噪声 retriever”，而是新的排序面替换了旧排序面，其中一部分 already_good query 被牺牲。

---

### 2.2 D7 方向最强，但也最容易越界

D7-best 是直接训练中主指标最强：

```text
SAE R@100 = 0.776734
SAE MAP@100 = 0.615377
BM25+SAE MRR@20 = 0.690779
postings = 964,094.7
top1% postings = 0.1590
doc DF gini = 0.6706
```

相对 D0：

```text
SAE R@100 +0.027249
BM25+SAE MRR@20 +0.036572
postings -14.67%
doc DF gini -0.0302
```

但 D7-best 只保住 `25/32` already_good。它是一个很强的 geometry movement vector，不是可直接部署 checkpoint。

D7 插值结果更有价值，因为它给出了一条可控曲线：

```text
d0_d7_a020:
  compressible->100 = 3/54
  already_good@100 = 32/32
  absent->1000 = 2/25
  SAE R@100 = 0.755935
  BM25+SAE MRR@20 = 0.663280
  postings = 1,106,243.3

d0_d7_a030:
  compressible->100 = 4/54
  already_good@100 = 30/32
  absent->1000 = 4/25
  SAE R@100 = 0.760399
  BM25+SAE MRR@20 = 0.667841
  postings = 1,097,331.4

d0_d7_a050:
  compressible->100 = 3/54
  already_good@100 = 30/32
  absent->1000 = 5/25
  SAE R@100 = 0.763883
  BM25+SAE MRR@20 = 0.672461
  postings = 1,037,926.7
```

如果必须保守，`d0_d7_a020` 是最安全的 noharm candidate。
如果允许 `30/32` noharm，`d0_d7_a030` 是当前最好的 compression / safety 折中。
如果更看重 BM25+SAE MRR 和 postings，`d0_d7_a050` 是有价值的分析点。

---

### 2.3 D6 也有信号，但插值不如 D7 清楚

D6-best：

```text
compressible->100 = 5/54
already_good@100 = 23/32
BM25+SAE MRR@20 = 0.684095
postings = 955,062.6
```

它的 full movement 很强，但插值区间里 noharm 与 compression 的折中不如 D7：

```text
d0_d6_a020:
  compressible->100 = 2/54
  already_good@100 = 30/32
  BM25+SAE MRR@20 = 0.661418

d0_d6_a050:
  compressible->100 = 3/54
  already_good@100 = 27/32
  BM25+SAE MRR@20 = 0.674060
```

D6 可保留为对照，但下一轮优先级低于 D7。

---

## 3. 插值实验的意义

插值结果说明一个重要事实：

```text
D0 -> Stage-D 方向不是随机破坏；
存在连续 tradeoff。
```

随插值系数增加，通常出现：

```text
SAE R@100 上升；
BM25+SAE MRR 上升；
postings 下降；
top1% postings share 下降；
doc DF gini 下降；
compressible->100 上升；
already_good@100 下降。
```

这是一条清楚的可控曲线，不是训练不稳定导致的随机指标波动。

但还没有找到原计划里的 clean pass：

```text
compressible->100 >= 5/54
already_good@100 >= 30/32
```

最接近的两个点是：

```text
d0_d7_a030:
  4/54 compression, 30/32 noharm

d0_d7_a050:
  3/54 compression, 30/32 noharm, 更强 MRR / postings
```

这说明下一轮目标不是再扩大 Stage-D 强度，而是让已经存在的 D7-style direction 在 noharm 保护下多拿 1~2 个 compressible query。

---

## 4. Lost-good taxonomy 的关键信息

lost-good taxonomy 非常重要，因为它说明 noharm 失败的主要机制不是 positive score 全面坍缩，而是 rank100 边界脆弱。

direct runs 的 lost-good 模式：

```text
d4_best:
  lost_good = 10/32
  C_boundary_fragile_101_150 = 6

d5_best:
  lost_good = 9/32
  C_boundary_fragile_101_150 = 5

d6_best:
  lost_good = 9/32
  A_positive_score_down = 2
  B_rank100_boundary_up = 3
  C_boundary_fragile_101_150 = 2

d7_best:
  lost_good = 7/32
  C_boundary_fragile_101_150 = 4
```

插值点的 lost-good 也主要是 C 类：

```text
d0_d2_a025:
  lost_good = 1/32
  C_boundary_fragile_101_150 = 1

d0_d6_a020:
  lost_good = 2/32
  C_boundary_fragile_101_150 = 2

d0_d7_a050:
  lost_good = 2/32
  B_rank100_boundary_up = 1
  C_boundary_fragile_101_150 = 1
```

这说明 already-good 的损失主要来自：

```text
原本接近 rank100 边界的 positive，被新排序面中 rank101~150 附近的文档挤出去。
```

而不是：

```text
positive score 被大幅压低；
query 表征彻底坏掉；
doc index 崩坏。
```

taxonomy 文件也明确说明，当前 taxonomy 只基于 rank/score/boundary，尚未包含 atom overlap、shared contribution retention、DF-cap crossing。后续需要补这几个诊断。

---

## 5. Stable lost queries 的含义

一些 query 在多个 run 中反复丢失，例如：

```text
beir15:nfcorpus:q:PLAIN-1886
beir15:nfcorpus:q:PLAIN-3260
beir15:fiqa:q:2771
beir15:nfcorpus:q:PLAIN-1994
beir15:fiqa:q:2591
beir15:nfcorpus:q:PLAIN-1720
beir15:nfcorpus:q:PLAIN-2300
```

这些 stable lost queries 说明 noharm 不是随机噪声。它集中在一小批边界脆弱 query 上。

这对下一步很重要：

```text
不需要对所有 already_good 施加强 noharm；
应该对 stable-lost / boundary-fragile queries 加强 rank-boundary guard。
```

更具体：

```text
already_good 中 rank margin 大的 query 可以少管；
rank100 附近的 fragile already_good 必须重点采样和加大 loss。
```

这比简单把 `L_noharm` 从 0.6 加到更高更合理。

---

## 6. 当前最有价值的候选点

按不同目标，可以这样选。

### 6.1 最保守候选：`d0_d7_a020`

```text
compressible->100 = 3/54
already_good@100 = 32/32
absent->1000 = 2/25
SAE R@100 = 0.755935
BM25+SAE MRR@20 = 0.663280
postings = 1,106,243.3
```

用途：

```text
证明可以在 strict noharm 下保留一部分 Stage-D 收益。
```

它是保守 baseline，不是最终主线。

---

### 6.2 最好的 noharm-constrained tradeoff：`d0_d7_a030`

```text
compressible->100 = 4/54
already_good@100 = 30/32
absent->1000 = 4/25
SAE R@100 = 0.760399
BM25+SAE MRR@20 = 0.667841
postings = 1,097,331.4
```

用途：

```text
下一轮 D7-style constrained fine-tune 的主要对照。
```

它距离 clean pass 只差 1 个 compressible query，如果原 soft pass 维持 `5/54`。

---

### 6.3 MRR / postings 较优候选：`d0_d7_a050`

```text
compressible->100 = 3/54
already_good@100 = 30/32
absent->1000 = 5/25
SAE R@100 = 0.763883
BM25+SAE MRR@20 = 0.672461
postings = 1,037,926.7
```

用途：

```text
如果最终目标包含更低 postings 和更高 fused MRR，它值得保留为分析候选。
```

但它 compression 不如 `d0_d7_a030`。

---

### 6.4 高 movement 对照：`d7_best`

```text
compressible->100 = 4/54
already_good@100 = 25/32
SAE R@100 = 0.776734
BM25+SAE MRR@20 = 0.690779
postings = 964,094.7
```

用途：

```text
作为 upper movement / recall-control checkpoint。
```

不应作为主 checkpoint。

---

## 7. 对实验情况的总体评价

### 好消息

```text
1. Stage-D 明显有效。
2. SAE R@100、MAP、BM25+SAE MRR、postings、top1% postings、DF gini 多数同步变好。
3. 插值曲线平滑，说明不是随机噪声。
4. lost-good 主要是 rank100 边界脆弱，不是整体 score collapse。
5. 稳定 lost query 集合较小，可以做 targeted guard。
```

### 问题

```text
1. direct Stage-D 太激进，already_good 掉太多。
2. 插值虽然改善 noharm，但 compression 还没到 clean pass。
3. compressible->20 几乎没动，说明 Stage-D 当前主要只影响 final@100 边界，不提升前排。
4. noharm 损失集中在 boundary_fragile_101_150，说明 rank100 附近竞争被扰动。
5. taxonomy 还缺 atom-level 解释，不能直接判断是否 DF-cap、shared atom 或 positive atom overlap 导致。
```

---

## 8. 下一步不建议做什么

当前不建议继续：

```text
1. 直接加大 D4/D5/D6/D7 强度。
2. 继续追 D3/D7-best 这类高 movement checkpoint。
3. 简单继续提高全局 L_noharm 权重。
4. 回到 P4 reranker / P4c selector。
5. 回到 query/doc split adapter。
6. 使用 union@1000 作为主线。
```

理由：
这批数据已经证明主问题是 shared SAE rank-boundary guard，而不是 candidate-level rerank 或 query adapter。P4/P4c 之前已经无法稳定 deep selection；Stage-D 是目前唯一能显著改善 SAE ranking 面的路线。

---

## 9. 下一步建议

## 9.1 先补 atom-level lost-good probe

当前 lost-good taxonomy 明确不包含：

```text
atom overlap
shared contribution retention
DF-cap crossing
```

这些必须补。否则无法判断 C_boundary_fragile 的真实原因。

对 stable lost queries 输出：

```text
base positive shared atoms
new positive shared atoms
positive shared contribution delta
top intruder shared contribution
intruder atoms 与 query overlap
lost positive 是否被 max_df_ratio 过滤
lost positive doc atoms 是否仍 active
query active atoms 是否变化
高 DF atom contribution 是否上升
```

重点比较：

```text
D0
d0_d7_a020
d0_d7_a030
d0_d7_a050
d7_best
```

这一步会决定 noharm guard 该写在 score margin 还是 atom contribution 上。

---

## 9.2 做 D9：boundary-fragile noharm targeted training

以 D7 loss 方向为主，但只对 fragile already-good 加强保护。

建议从 D0 初始化，或者从 `d0_d7_a020` 做短续训对照。主版本从 D0 更干净。

### 训练采样

```text
40% compressible_200/500
30% boundary-fragile already_good
20% false-positive / boundary negatives
5% absent
5% regular already_good
```

减少：

```text
compressible_1000
absent
```

因为它们更容易造成大 geometry shift。

### Loss

```text
L =
  0.30 * L_sae_ce
  + 0.80 * L_boundary
  + 0.20 * L_recall
  + 0.80 * L_fragile_noharm
  + 0.30 * L_good_margin_distill
```

其中：

```text
L_fragile_noharm:
  good positive > current top100/top150 intruders

L_good_margin_distill:
  保持 D0 中 good positive 对 rank80~150 negatives 的 margin
```

注意：不要对所有 already_good 一刀切高 noharm。只保护 fragile set 和 stable lost set。

---

## 9.3 做 D10：从 d0_d7_a020 短续训

`d0_d7_a020` 已经保住 32/32 noharm，有 3/54 compression。它适合作为 safe starting point。

目标：

```text
在不破坏 noharm 的前提下，把 compression 从 3/54 提到 4~5/54。
```

设置：

```text
init = d0_d7_a020
lr = 低于原 Stage-D，PLACEHOLDER
steps = 500/1000/1500
strong fragile noharm
compressible_200/500 only
```

如果能得到：

```text
compressible->100 >= 5/54
already_good@100 >= 31/32
```

它会成为第一个 clean Stage-D pass candidate。

---

## 9.4 做 D11：rank100-threshold guard

针对 C_boundary_fragile_101_150，显式控制 rank100 边界上移。

对 fragile already-good query：

```text
t100_base = D0 rank100 score
positive_good_score_new >= t100_new + margin
positive_good_score_new >= score_new(intruders_rank101_150) + margin
```

或者更窄：

```text
只约束 D0 rank80~150 的 hard negatives
```

这比普通 noharm 更贴近 taxonomy。

---

## 9.5 继续做 interpolation，但只围绕 D7

D0->D7 已经最有希望。可以补更细粒度：

```text
α = 0.022, 0.024, 0.026, 0.028, 0.032, 0.035
```

不过这一步的收益可能有限，因为已有：

```text
a020: 3/54, 32/32
a030: 4/54, 30/32
```

如果想找 `4/54, 31/32` 的点，可以做。
但如果目标是 `5/54, 30/32+`，需要 targeted training，不只是插值。

---

## 10. 是否已有可用 checkpoint？

看目标。

### 如果必须严格 noharm

当前最可用：

```text
d0_d7_a020
```

它不是原计划 pass，但它相对 D0 有明确提升：

```text
compressible->100: 0 -> 3
already_good@100: 32/32 保持
SAE R@100: +0.00645
BM25+SAE MRR@20: +0.00907
postings: -2.09%
```

可以作为 interim safe candidate。

### 如果允许 30/32 noharm

当前最值得继续：

```text
d0_d7_a030
```

它更接近 compression 目标：

```text
compressible->100 = 4/54
already_good@100 = 30/32
```

### 如果看 fused MRR / postings

```text
d0_d7_a050
```

但它 compression 不高，只适合作分析候选。

---

## 11. 当前结论

这批实验把 Stage-D 的问题定位得更清楚：

```text
Stage-D 能改善 SAE ranking geometry；
Stage-D 同时会扰动 rank100 边界；
lost-good 主要来自 boundary-fragile already_good，被 rank101~150 附近候选挤出；
D7 插值方向最有希望；
下一轮应做 boundary-fragile targeted noharm，而不是更强全局 noharm。
```

最终建议：

```text
1. 保留 d0_d7_a020 作为 strict-safe interim。
2. 以 d0_d7_a030 为主要 tradeoff target。
3. 补 atom-level lost-good probe。
4. 跑 D9/D10/D11：targeted fragile noharm + boundary-first compression。
5. 如果仍无法达到 5/54 compression 且 >=31/32 noharm，再考虑结构改造，如 atom relation graph。
```

