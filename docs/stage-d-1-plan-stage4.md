## 核心结论

这轮 D9/D10/D11 没有找到比插值更好的 Stage-D 解。更准确地说：

```text
Stage-D 方向仍然有效；
但 D9/D10/D11 这类继续训练没有改善 compression/noharm 的 Pareto frontier；
目前最好的可控方向仍是 D0 -> D7 的 checkpoint interpolation；
下一轮不应继续普通 Stage-D 训练，而应改成“intruder-aware noharm”。
```

D9/D10/D11 的共同问题是：compression 稍微上升时，already_good 很快掉；同时 SAE R@100、BM25+SAE MRR 或 MAP 没有稳定超过已有插值点。

---

## 1. 新一轮 D9/D10/D11 结果怎么读

### 1.1 D9：没有保住 noharm，也没有提升主指标

D9 的变化大致是：

```text
d9_step500:
  compressible->100 = 1/54
  already_good@100 = 30/32
  SAE R@100 = 0.749643
  BM25+SAE MRR@20 = 0.652299

d9_step3000:
  compressible->100 = 3/54
  already_good@100 = 26/32
  SAE R@100 = 0.748769
  BM25+SAE MRR@20 = 0.640864
```

D9 随训练推进，compression 从 1 提到 3，但 noharm 从 30/32 掉到 26/32，BM25+SAE MRR 也低于 D0 的 0.654207。这个方向没有超过 D0，也没有超过前一轮 D0-D7 插值。

读法：

```text
D9 的 targeted guard 不够有效；
训练主要在降低 postings / 改分布，但没有形成有用的 ranking tradeoff。
```

---

### 1.2 D10：能推动 compression，但 noharm 损失太大

D10 是新一轮里 compression 最强的：

```text
d10_step1500:
  compressible->100 = 6/54
  already_good@100 = 25/32
  SAE R@100 = 0.753693
  BM25+SAE MRR@20 = 0.656191
```

但它没有 clean pass，因为 noharm 只有 25/32。更早的 D10 step500 已经掉到 27/32：

```text
d10_step500:
  compressible->100 = 2/54
  already_good@100 = 27/32
  BM25+SAE MRR@20 = 0.660603
```

这说明从 safe interpolation 点继续训练时，模型会很快重新打开 already_good 破坏。D10 有 movement，但不是可用 tradeoff。

---

### 1.3 D11：rank100 guard 没解决边界问题

D11 也没有找到新 frontier：

```text
d11_step500:
  compressible->100 = 2/54
  already_good@100 = 29/32
  BM25+SAE MRR@20 = 0.650705

d11_step3000:
  compressible->100 = 3/54
  already_good@100 = 26/32
  BM25+SAE MRR@20 = 0.641644
```

它和 D9 类似：训练越久，noharm 越差，BM25+SAE MRR 下降。说明当前 rank100-threshold guard 的写法没有抓住真实 noharm 失败机制。

---

## 2. 和前一轮插值相比

前一轮 D0-D7 interpolation 仍然更好：

```text
d0_d7_a020:
  compressible->100 = 3/54
  already_good@100 = 32/32
  SAE R@100 = 0.755935
  BM25+SAE MRR@20 = 0.663280
  postings = 1,106,243.3

d0_d7_a030:
  compressible->100 = 4/54
  already_good@100 = 30/32
  SAE R@100 = 0.760399
  BM25+SAE MRR@20 = 0.667841
  postings = 1,097,331.4

d0_d7_a050:
  compressible->100 = 3/54
  already_good@100 = 30/32
  SAE R@100 = 0.763883
  BM25+SAE MRR@20 = 0.672461
  postings = 1,037,926.7
```

相比之下，D9/D10/D11 没有任何点同时超过这些插值点的 noharm、compression 和 MRR。

所以现在应该把 D0-D7 插值曲线视为当前 Stage-D Pareto frontier：

```text
strict noharm:
  d0_d7_a020

better compression:
  d0_d7_a030

better MRR / postings:
  d0_d7_a050
```

D9/D10/D11 没有替代它们。

---

## 3. Atom lost-good probe 的关键含义

atom probe 给出了更明确的失败机制。

在 14 个 stable lost queries 上，positive 和 top intruder 的 shared contribution margin 从 D0 开始就是负的：

```text
D0:
  positive contrib mean = 0.182298
  top intruder contrib mean = 0.280364
  margin = -0.098066

d0_d7_a020:
  margin = -0.106552

d0_d7_a030:
  margin = -0.112426

d0_d7_a050:
  margin = -0.116158

d7_best:
  margin = -0.129691
```

也就是说，Stage-D 方向不是简单把 positive score 压低，而是让 intruder contribution 增得更快，positive/intruder margin 进一步变差。

这解释了为什么普通 noharm / rank100 guard 效果不好：

```text
already_good 的 positive 本来就未必强于 top intruder；
它只是还在 top100 内。
Stage-D 继续强化某些 intruder atoms 后，
这些边界脆弱 query 被挤出 top100。
```

lost-good taxonomy 也支持这一点。此前的 lost-good 模式主要是：

```text
C_boundary_fragile_101_150
```

也就是 positive 被 rank101~150 附近的边界竞争者挤掉，而不是整体崩溃。

---

## 4. 当前的主要诊断

### 4.1 Stage-D 的方向是对的

D7 / D6 / D5 等强 movement checkpoint 显示：

```text
SAE R@100 可显著上升；
BM25+SAE MRR 可上升；
postings 可显著下降；
top1% postings share 和 doc DF gini 可下降。
```

这些不是随机噪声。Stage-D 确实在改写 shared SAE geometry。

---

### 4.2 但现有 noharm 约束写错了重点

D9/D11 已经尝试了 targeted guard / rank100 guard，但没有改善 frontier。原因可能是：

```text
1. noharm 约束仍然太粗；
2. 约束目标可能是 positive rank，而不是 intruder contribution；
3. lost-good 主要由 intruder contribution 增长造成；
4. stable lost queries 很集中，但训练未显式压制这些 intruder atoms；
5. 对所有 already_good 统一加强 noharm，容易压掉 compression；
6. 从 safe interpolation 继续训练会重新放大 intruder。
```

因此下一轮不应继续“更强 noharm”。需要改成：

```text
intruder-aware noharm
```

---

## 5. 当前可用 checkpoint

### 5.1 Strict safe candidate

```text
d0_d7_a020
```

理由：

```text
compressible->100 = 3/54
already_good@100 = 32/32
BM25+SAE MRR@20 = 0.663280
postings 低于 D0
```

它适合作为保守候选。

---

### 5.2 Tradeoff candidate

```text
d0_d7_a030
```

理由：

```text
compressible->100 = 4/54
already_good@100 = 30/32
BM25+SAE MRR@20 = 0.667841
```

它是当前最接近目标的 tradeoff。

---

### 5.3 Movement / analysis candidate

```text
d7_best
```

理由：

```text
SAE R@100 = 0.776734
BM25+SAE MRR@20 = 0.690779
postings = 964,094.7
```

但 noharm 只有 25/32，只能作为分析 checkpoint。

---

## 6. 下一步计划

## 6.1 停止 D9/D10/D11 这类训练

这轮实验已经说明：

```text
targeted noharm / continuation / rank100 guard
没有超过 interpolation frontier。
```

继续在这类 loss 上调权重，预计只会产生类似结果：

```text
compression 小幅增加；
already_good 快速下降；
BM25+SAE MRR 不稳定。
```

---

## 6.2 先做更细的 D0-D7 interpolation

由于当前最好的 frontier 来自 D0-D7 插值，应先补细粒度：

```text
α = 0.020, 0.022, 0.024, 0.026, 0.028, 0.030, 0.032, 0.035
```

目标：

```text
找 4/54 compression 且 already_good >=31/32 的点；
或者找 5/54 compression 且 already_good >=30/32 的点。
```

这比继续训练便宜，也更有可能找到稳定 tradeoff。

当前已有：

```text
a020: 3/54, 32/32
a030: 4/54, 30/32
```

中间可能存在：

```text
3~4/54, 31/32
```

如果找到，就可作为短期 clean candidate。

---

## 6.3 做 D12：intruder-contribution noharm

这是下一轮最重要的新训练方向。

### 核心思想

不要要求 already_good positive 打败所有 top intruders。很多 positive 在 D0 本来就比 top intruder contribution 低。正确目标是：

```text
不要让 intruder contribution 比 D0 增长太多；
不要让 positive contribution 比 D0 下降太多；
保护 rank100 边界附近的 fragile positives。
```

### Loss 设计

对 stable lost / boundary-fragile already_good query，记录 D0 下：

```text
positive contribution base
boundary intruder contribution base
top intruder contribution base
rank80~150 hard negatives
```

训练时加：

```text
L_pos_retention =
  relu(contrib_pos_base - contrib_pos_new + margin)

L_intruder_no_increase =
  relu(contrib_intruder_new - contrib_intruder_base - tolerance)

L_boundary_rank_guard =
  relu(score_intruder_new - score_pos_new + boundary_margin)
```

但 `L_boundary_rank_guard` 只用于 rank80~150 / boundary intruders，不要用于 rank1 top intruder。因为 atom probe 中很多 top intruder rank=1，本来就强于 positive；强行让 positive 超过它会扭曲排序。

### D12 loss 建议

```text
L =
  0.30 * L_sae_ce
  + 0.80 * L_boundary
  + 0.20 * L_recall
  + 0.50 * L_pos_retention
  + 0.50 * L_intruder_no_increase
  + 0.30 * L_boundary_rank_guard
```

训练采样：

```text
40% compressible_200/500
30% boundary-fragile already_good
20% false-positive / boundary negatives
5% absent
5% regular already_good
```

重点减少：

```text
compressible_1000
absent
```

它们需要更大 geometry shift，容易破坏 noharm。

---

## 6.4 做 D13：intruder-mined boundary training

D12 是 contribution guard。D13 是 hard-negative mining。

### 数据

从以下 checkpoint 中收集 intruder docs：

```text
d0_d7_a020
d0_d7_a030
d0_d7_a050
d7_best
D10 step500 / step1000
```

对每个 lost-good query，记录：

```text
positive doc
boundary intruders: rank80~150
new intruders: 把 positive 挤出 top100 的 docs
top shared-atom intruders
```

### Loss

```text
positive_good
>
new boundary intruders
```

但只要求：

```text
positive stays within top100
```

不要要求：

```text
positive beats rank1 intruder
```

这点很重要。当前 atom probe 的 worst margins 很多 intruder rank=1，不适合作为直接 pairwise target。

---

## 6.5 做 D14：two-stage constrained fine-tune

如果 D12/D13 单独训练仍然不稳，可以做两阶段：

### Stage 1：compression-only short move

```text
compressible_200/500
boundary loss
low recall
短步数
```

得到一个轻微 movement checkpoint。

### Stage 2：noharm repair

固定或低学习率继续训练：

```text
boundary-fragile already_good
intruder no-increase
positive contribution retention
```

目标不是继续 compression，而是把 already_good 拉回。

但从 D10 的结果看，继续训练 safe interpolation 会很快破坏 noharm；所以 D14 只有在 D12/D13 证明有效后再做。

---

## 7. 是否还要做 atom relation graph？

还不到立刻做的时候，但它已经是下一个结构方向。

如果 D12/D13 仍然不能得到：

```text
compressible->100 >= 4~5/54
already_good@100 >= 31/32
```

则说明 shared SAE fine-tune 在 exact shared-atom score 下存在结构冲突。那时应考虑：

```text
atom relation graph
```

因为当前问题可能是：

```text
compressible positives 需要某些 atom interaction；
already_good fragile queries 被同一批 intruder atoms 干扰；
单纯 shared dot 无法同时满足。
```

atom relation graph 可以让 query atom 匹配少量 related doc atoms，而不是只依赖 exact same-atom overlap。

---

## 8. 当前阶段的判断表

| 项目                  | 判断                                              |
| ------------------- | ----------------------------------------------- |
| D9/D10/D11          | 未超过插值 frontier，应停止                              |
| D0-D7 interpolation | 当前最好的 Pareto 方向                                 |
| Stage-D 路线          | 仍有效                                             |
| No-harm 问题          | 主要是 boundary-fragile / intruder contribution 增长 |
| 普通 stronger noharm  | 不够精确                                            |
| 下一步训练               | D12 intruder-contribution noharm                |
| 下一步非训练              | 细粒度 D0-D7 interpolation                         |
| 当前可用候选              | d0_d7_a020 / a030                               |
| 是否回 P4/P4c          | 不建议                                             |
| 是否立即 atom graph     | 暂不，D12/D13 失败后再进入                               |

---

## 9. 最短执行顺序

```text
1. 补 D0-D7 fine interpolation:
   α = 0.020~0.035，步长 0.002~0.005。

2. 从 atom probe 里扩展 boundary intruder probe:
   不只看 top intruder rank1；
   重点看 rank80~150 和 actual displacing docs。

3. 训练 D12:
   intruder contribution no-increase
   positive contribution retention
   boundary-fragile already_good sampling。

4. 如果 D12 不够，训练 D13:
   intruder-mined hard negative noharm。

5. 若 D12/D13 仍不能超过 d0_d7_a030，
   停止 Stage-D loss 微调，转 atom relation graph。
```

一句话：**新一轮实验说明 D9/D10/D11 没有找到更好的训练解；当前应回到 D0-D7 插值方向，并把 noharm 从“保护 already_good”改成更精确的“不要放大 boundary intruders”。**

