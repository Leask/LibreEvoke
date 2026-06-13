## 核心判断

Stage-D 不应判为“路线失败”。它已经证明 shared SAE geometry 可以被有效移动：

```text
SAE R@100:
  D0 0.344541
  D1 0.356699
  D2 0.360088
  D3 0.362945

BM25+SAE MRR@20:
  D0 0.326678
  D2 0.337779

postings:
  D0 1,982,764.9
  D2 1,742,449.5
```

这比 P4 rerank 系列强得多。P4/P4c 已经显示，deep pool 内部的 positive 很难靠 candidate-level features 稳定选出；Stage-D 至少能直接移动 SAE ranking 和 coverage。此前 P4 诊断也显示，rerank 层的 delta 在 old top100-local 分离上很强，但 deep-only selection 很弱，因此 rerank 层已经不适合作为主线。

但 Stage-D 当前版本也不能接受为主 checkpoint，原因是 noharm 明显失败：

```text
already_good@100:
  D0 32/32
  D1 23/32
  D2 26/32
  D3 23/32
```

所以现在的问题很明确：

```text
Stage-D 有效，但太激进。
下一步不是换路线，而是做 noharm-constrained Stage-D。
```

---

## 2. 最重要的下一步：先做 interpolation 和 step sweep

在继续训练前，先做两个低成本实验。它们很可能比重新训练更快找到 tradeoff。

---

### 2.1 Step sweep

如果 D1/D2/D3 保存了 step checkpoints，先评估：

```text
step 500
step 1000
step 2000
step 3000
step 6000
latest / best
```

每个 step 输出：

```text
compressible->100
already_good@100
absent->1000
SAE R@100
BM25+SAE MRR@20
postings
top1% postings share
doc DF gini
```

目标是找：

```text
already_good@100 >= 30/32
同时 compressible->100 >= 5/54
```

原因：当前 D2 最终点可能已经过度移动。早期 checkpoint 可能保留大部分 noharm，同时已有部分 compression 和 postings 降低。

---

### 2.2 Weight interpolation

用 D0 和 D2 做 checkpoint weight interpolation：

```text
θ_mix = (1 - α) * θ_D0 + α * θ_D2

α ∈ {0.10, 0.20, 0.30, 0.40, 0.50, 0.70}
```

再对每个 `θ_mix` 重建 doc index、跑同样 eval。

优先做：

```text
D0 -> D2 interpolation
```

其次：

```text
D0 -> D3 interpolation
```

目标：

```text
α 小时保住 already_good；
α 增大时继承 D2/D3 的 SAE R@100、postings 降低和 compression。
```

这是非常值得做的，因为 D2 相比 D0 不是坏方向，而是走得太远。权重插值有机会得到：

```text
compressible->100 = 5~7/54
already_good@100 = 30~32/32
SAE R@100 > D0
postings < D0
```

如果 interpolation 成功，就先不需要新训练。

---

## 3. 如果 interpolation 还不够，再跑 Stage-D.1

Stage-D.1 的目标：

```text
保留 D2 的 shared geometry movement；
把 noharm 拉回 30/32 以上。
```

不要扩大模型，不加 teacher-KL，不加 reconstruction，不加 complement，不解冻 scale。当前 M160A 主线仍是 shared SAE atoms 和 fixed-profile sparse retrieval；Stage-D 只应继续改 shared SAE geometry。

---

# Stage-D.1 实验矩阵

## D4：D2 + stronger noharm

从 D0 初始化，不从 D2 继续。

```text
L =
  1.00 * L_sae_ce
  + 0.50 * L_boundary
  + 0.20 * L_recall
  + 0.60 * L_noharm
```

去掉：

```text
L_atom_margin
```

原因：D3 显示 atom margin 会增强 compression，但 noharm 和 fused MRR 变差。第一轮先不要用它。

预期：

```text
compressible->100 接近 D2 的 5/54
already_good@100 提升到 30/32 左右
```

---

## D5：D2 + base-rank distillation on already_good

在 D4 基础上加 base ranking distillation，但只用于 already_good rows。

```text
L =
  D4
  + 0.30 * L_base_rank_distill_good
```

`L_base_rank_distill_good` 可以是：

```text
top100 base SAE score KL
或
top100 pairwise order distillation
或
positive-vs-neg base margin preservation
```

推荐最简单的 margin preservation：

```text
base_margin = score_D0(pos_good) - score_D0(neg)

L_keep_margin =
  relu(base_margin - (score_new(pos_good) - score_new(neg)) + margin)
```

作用：

```text
不要求整个 ranking 不变；
只要求 already_good 的 positive 不被 top100 negatives 超过。
```

这比普通 delta L2 更贴近 noharm。

---

## D6：Boundary-first，不用全量 SAE CE

D1 已说明 `L_sae_ce` 作用面太宽。D6 测试是否可以只靠 boundary loss 推 compressible。

```text
L =
  0.20 * L_sae_ce
  + 0.75 * L_boundary
  + 0.20 * L_recall
  + 0.60 * L_noharm
```

解释：

```text
降低 CE 的全局重排；
加强 positive in 101~1000 > top100 false positives 的直接目标。
```

如果 D6 noharm 好于 D4，同时 compression 接近 D2，它会成为更干净的 Stage-D 主线。

---

## D7：Boundary-only strict noharm

更激进地测试 CE 是否是 noharm 破坏源：

```text
L =
  1.00 * L_boundary
  + 0.10 * L_recall
  + 0.80 * L_noharm
```

不使用：

```text
L_sae_ce
L_atom_margin
```

这个实验的作用是诊断。
如果 D7 能保住 noharm，但 compression 不动，说明 CE 仍然必要。
如果 D7 有 compression 且 noharm 好，后续就应围绕 boundary-only 继续。

---

## D8：D2 + weak atom margin

D3 的 atom margin 太伤 noharm。可以测低权重版本：

```text
L =
  1.00 * L_sae_ce
  + 0.50 * L_boundary
  + 0.20 * L_recall
  + 0.05 * L_atom_margin
  + 0.60 * L_noharm
```

只在 D4/D5 noharm 过关但 compression 不够时跑。
不建议第一批就跑。

---

## 4. 采样策略也要改

当前 Stage-D 的 noharm 掉很多，说明 already_good 在训练中保护不足。下一轮采样建议：

```text
40% compressible
35% already_good
20% false_positive / boundary
5% absent
```

compressible 内部：

```text
compressible_200: 45%
compressible_500: 40%
compressible_1000: 15%
```

理由：

```text
1. already_good 需要更高采样权重；
2. compressible_1000 的 gap 大，容易推坏整体几何；
3. absent 只保留很低权重，D1/D2 已经能拉 absent，但这也可能扰动 noharm。
```

---

## 5. 选择 checkpoint 的规则要改

不能再用单一 SAE R@100 或 BM25+SAE MRR 选。
当前 D2/D3 说明：主指标可以变好，但 noharm 失败。

建议 composite：

```text
hard gate:
  already_good@100 >= 30/32
  postings <= D0 * 1.05
  BM25+SAE MRR@20 >= D0 - 0.002

selection score:
  + 2.0 * compressible_to_100
  + 1.0 * SAE_R@100_delta
  + 1.0 * BM25_SAE_MRR_delta
  + 0.5 * absent_to_1000
  - 3.0 * already_good_loss_count
  - 1.0 * postings_increase_ratio
```

其中 hard gate 最重要。
只要 already_good 低于 30/32，就不能作为主 checkpoint，只能作为 analysis checkpoint。

---

## 6. Stage-D 继续 但要收紧

当前 Stage-D 的失败主要是：

```text
already_good 被破坏。
```

所以 Stage-D.1 的重点不是更强 compression，而是：

```text
在保住 already_good 的条件下，保留 D2 的一部分收益。
```

## 9. 最终判断

当前 Stage-D 结果的正确解释是：

```text
shared SAE fine-tune 很有效，但没有约束好 noharm。
```

不是：

```text
Stage-D 无效。
```

下一步应该围绕 D2 做保守化：

```text
早停
weight interpolation
更强 noharm
already-good base-rank distillation
降低全局 CE 作用面
减少 compressible_1000 / absent 权重
```

一句话：**D2 已经给出正确方向，下一轮目标是把 D2 的收益“减速”和“加护栏”，而不是继续增强 compression。**

