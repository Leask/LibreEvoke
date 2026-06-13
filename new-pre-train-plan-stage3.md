```text
Raw B0 + A2 balanced 应停止作为 Stage-A endpoint 候选。
它只能保留为 diagnostic upper bound：证明 balanced sampling 能买到 GSQ / deep coverage / retrieval proxy，
但代价是不可接受的 postings / accumulator / DF fanout。
```

这次 m200 结果不是“还需要再调一调 post-hoc 参数”，而是说明 **A2 的收益机制本身主要依赖高 fanout support**。因此下一步不应继续扩大 A2，也不应直接启动原计划里的 A2-F 训练矩阵；应该先补训练代码里的全局 DF / scan-cost 控制能力。

---

## 1. 新结果确认了什么

### 1.1 Raw A2 的 retrieval 提升仍然存在，但不是免费收益

best retrieval rows 里，A2 seed207 / seed208 的 MRR@20、R@100、SAE hit@1000、dense preserved 都高于 baseline：

```text
baseline:
  MRR@20 = 0.5229
  R@100 = 0.6838
  SAE hit@1000 = 0.8975
  postings = 744,753
  accum = 316,502

A2 seed207 best retrieval:
  MRR@20 = 0.5252
  R@100 = 0.6862
  SAE hit@1000 = 0.9100
  postings = 1,175,081
  accum = 444,847

A2 seed208 best retrieval:
  MRR@20 = 0.5259
  R@100 = 0.6881
  SAE hit@1000 = 0.9140
  postings = 1,178,605
  accum = 445,858
```

也就是：

```text
A2 seed207:
  MRR@20 +0.0023
  R@100 +0.0024
  SAE hit@1000 +0.0125
  postings +57.8%
  accum +40.6%

A2 seed208:
  MRR@20 +0.0030
  R@100 +0.0043
  SAE hit@1000 +0.0165
  postings +58.2%
  accum +40.9%
```

m200 报告也明确总结：Raw A2 仍然赢 retrieval 和 dense-positive preservation，但只是在约 1.58x postings、1.41x accumulator entries 的代价下做到。

这不是可接受的 sparse endpoint。

---

### 1.2 Iso-cost 后，A2 的收益基本消失

iso-cost rows 是这轮最关键的证据。

A2 seed207 通过 df cap 拉到更低 postings：

```text
A2 seed207 df=0.04:
  MRR@20 = 0.4990
  R@100 = 0.6649
  SAE hit@1000 = 0.9030
  postings = 612,634
  accum = 329,215
  margin = 0.1013
```

它的 postings 比 baseline 低，但 MRR、R@100、dense preserved、margin 全部显著低于 baseline。

A2 seed208 通过 query high-DF pruning 拉近成本：

```text
A2 seed208 prune=10%:
  MRR@20 = 0.5185
  R@100 = 0.6739
  SAE hit@1000 = 0.9075
  postings = 784,470
  accum = 367,430
  margin = 0.1185
```

它保住了一点 deep coverage，但 MRR / R@100 / margin 都不够，accumulator 仍然高。m200 报告的解释是：A2 接近 baseline cost 后 retrieval 低于 baseline，margin 也仍低于 baseline；query high-DF pruning 能降低 postings，但 retrieval 和 margin 不能保持竞争力。

这说明 A2 的收益不是“更好的低 fanout sparse geometry”，而是“扫了更多、更集中的 semantic hub postings”。

---

### 1.3 IDF score downweight 有用，但只修 value，不修 support

seed207 的 IDF scoring 很有意思：

```text
A2 seed207, idf=0.25, prune=0%:
  MRR@20 = 0.5252
  R@100 = 0.6862
  SAE hit@1000 = 0.9100
  postings = 1,175,081
  accum = 444,847
  margin = 0.2021
```

margin 从 baseline 的 0.1510 提高到 0.2021，但 scan cost 完全没有解决。报告也指出，IDF score downweight 可以改善 contribution margin，但不能降低 scan cost。

这给出的诊断很清楚：

```text
A2 有两种 debt：

1. support debt:
   query/doc top-k 选中了太多高 DF atoms；
   这决定 postings / accumulator。

2. value debt:
   高 DF atoms 对 negatives / intruders 的 contribution 太大；
   IDF scoring 可以部分修这个。
```

现在 post-hoc IDF 只修了第二个问题，没有修第一个问题。下一步必须把 IDF / DF 信息移到 **TopK selection** 和 **训练期 loss**，而不是只放在 final score 上。

---

### 1.4 没有可恢复的 early Pareto checkpoint

P2 也很关键。现有文件不能恢复完整 2.5k / 10k / 15k / 20k sweep；训练只保留了 `best.pt` 和覆盖式 `latest.pt`，没有 step-named checkpoints。并且 `seed207-5k best.pt` 实际是 step 1，不是真正 5k endpoint；真正 5k endpoint 是 `seed207-5k latest.pt`。

P2 数据：

```text
baseline:
  MRR@20 = 0.5226
  R@100 = 0.6839
  SAE R@100 = 0.6852
  SAE hit@1000 = 0.8975
  postings = 744,753
  accum = 316,502
  margin = 0.1509

A2 seed207 5k best, actually step 1:
  MRR@20 = 0.5210
  R@100 = 0.6569
  SAE R@100 = 0.6409
  SAE hit@1000 = 0.8520
  postings = 463,683
  accum = 305,337
  margin = 0.1334

A2 seed207 true 5k endpoint:
  MRR@20 = 0.5017
  R@100 = 0.6708
  SAE R@100 = 0.6579
  SAE hit@1000 = 0.8890
  postings = 1,300,987
  accum = 464,446
  margin = 0.1315
```

这说明两件事：

```text
1. step-1 checkpoint 只是 undertrained low-cost point，不是 Pareto point。
2. true 5k endpoint 已经 fanout 失控，而且 retrieval 还没追上 baseline。
```

报告也明确写出：现有 A2 文件中没有可恢复的 early Pareto checkpoint；低成本 5k best 是 step-1 undertrained checkpoint，true 5k endpoint 已经比 baseline 更差的 retrieval 和更差的 fanout。

所以“早停救 A2”这条路目前没有证据。

---

## 2. 更新后的判断

我会把当前状态写成：

```text
m200_v2_latest:
  当前 Stage-A endpoint baseline，继续保留。

raw B0 + A2 balanced:
  retrieval proxy: pass
  GSQ / deep coverage: pass
  iso-cost retrieval: fail
  P2 / fanout: fail
  SSC margin: mixed; raw seed208 fail，IDF seed207 可修 value
  endpoint readiness: fail
  Stage-B readiness: fail，除非只作为 diagnostic upper bound

A2 post-hoc pruning / df cap:
  不能把 A2 变成 endpoint。

A2 early checkpoint:
  现有文件中没有可用 Pareto point。

A2-F training:
  当前代码不能直接启动，因为缺少真正需要的 train-time controls。
```

这个判断和项目原有 baseline pass 规则一致：baseline 选择规则本来就要求 postings 不超过 B0 约 1.05 倍，positive/intruder margin 不恶化，并把 postings、top1% postings、doc DF gini、margin、atom stability 放进主指标。 当前 raw A2 明显不满足。

---

## 3. 为什么不能直接跑 A2-F 矩阵

m200 报告已经指出当前 train script 只有 batch-level fanout loss，缺少原计划真正需要的控制项：

```text
document DF EMA cap
query scan-cost loss
top-mass / concentration proxy
high-DF value penalty
IDF-aware TopK selection
step checkpoint persistence
```

因此不应从当前状态直接启动 A2-F training matrix。

原因很具体：这次失败不是 batch 内 fanout 的问题，而是 **global doc DF concentration + query high-DF atom selection** 的问题。batch-level fanout loss 很难看到：

```text
某些 atoms 在全 corpus 文档侧变成高 DF hubs；
query 侧又高频选择这些 hubs；
于是 postings touched 和 accumulator entries 爆炸。
```

这必须用全局或 reservoir 级别的 DF / scan-cost 反馈来控制。

---

## 4. 下一步调整：先做 M201 infra，不做新大训练

建议下一步改为：

```text
M201 = Stage-A fanout-aware training/eval infrastructure
```

目标不是再证明 A2 raw 有信号，而是让训练系统能真正优化 P2 / SSC / scan cost。

### 4.1 必须先修 checkpoint 保存

现在的 `best.pt` 会误导分析。`seed207-5k best.pt` 实际是 step 1，这说明后续所有 Stage-A 实验必须保存 step-named checkpoints，并且 best selection 要有 warmup floor。

建议改成：

```text
save_step_checkpoints:
  every 1000 or 2500 steps

保存:
  step_0001000.pt
  step_0002500.pt
  step_0005000.pt
  step_0010000.pt
  ...
  best_retrieval.pt
  best_p2_gated.pt
  latest.pt

best eligibility:
  min_step >= 2500
  dense_preserved >= baseline - tolerance
  SAE_hit@1000 >= baseline - tolerance
  margin >= baseline - 0.01
  postings <= baseline * 1.15
```

否则 selection 很容易把 undertrained low-cost checkpoint 当成 sparse-friendly point。

---

### 4.2 加 global / reservoir DF 统计

需要维护一个训练期可用的 doc-side DF 估计：

```text
df_ref_i:
  由固定 doc reservoir 周期性编码得到

df_ema_i:
  训练 batch / reservoir eval 的 EMA

top_mass_ref:
  top 1% atoms postings share proxy

gini_ref:
  doc atom DF gini proxy
```

建议每 1k 或 2.5k steps 对固定 reservoir 做一次轻量编码：

```text
reservoir_docs:
  100k - 500k docs

reservoir_queries:
  2k - 10k queries

输出:
  atom_df
  top1_mass
  doc_df_gini
  query_scan_cost
  active atom entropy
```

固定 profile eval 本来就是为了防止 active-k、DF cap、fusion scale 差异混入模型比较；PAE-style probe 也已经把 eRank-R / P2 定义为 atom 使用率、DF concentration 和 postings fanout。 现在要把这些从 eval 指标前移为训练反馈。

---

### 4.3 实现 IDF-aware TopK selection

这是当前最优先的训练机制。

不要只做：

```text
score(q,d) = Σ q_i d_i * idf_i^α
```

因为这不减少 postings。

应改成：

```text
selection_logit_i =
  raw_logit_i - α * stopgrad(log1p(df_ref_i))

active = TopK(selection_logit, k=96)

value_i = raw_logit_i
```

也就是：

```text
用 IDF / DF 影响 atom 是否进入 top-k；
但仍用原始 logit 作为 value。
```

这样保留 B0 的 tied logit/value inductive bias，不重回 B2/B3 的 gate/value 冷启动问题，同时直接作用在 support 上。

建议 first sweep：

```text
α_query ∈ {0.05, 0.10, 0.20}
α_doc   ∈ {0.02, 0.05, 0.10}
```

query 侧可以更强，因为 scan cost 主要由 query 选到的 doc-high-DF atoms 决定；doc 侧要更温和，避免低 DF alternatives 尚未学好时破坏 coverage。

---

### 4.4 加 query scan-cost loss

核心 loss：

```text
L_qscan =
  E_q [ mean_{i ∈ TopK(q)} stopgrad(log1p(df_ref_i)) ]
```

或者更硬一点：

```text
L_qscan =
  E_q [ mean_{i ∈ TopK(q)} ReLU(log1p(df_ref_i) - τ_q) ]
```

这个 loss 直接控制 query 会扫到多大的 postings list。

建议权重从小开始：

```text
λ_qscan ∈ {0.01, 0.03, 0.05}
```

不要一开始上 0.10 以上。iso-cost 结果显示 hard pruning 会损伤 retrieval 和 margin，所以训练期应做软约束，而不是硬砍 high-DF atoms。

---

### 4.5 加 document DF cap / top-mass proxy

doc 侧要避免少数 atoms 成为 semantic hubs：

```text
L_df_cap =
  mean_i ReLU(df_ema_i - τ_df)^2
```

`τ_df` 建议从 baseline 分布取，不要手拍：

```text
τ_df = baseline atom_df p99
或
τ_df = 使 top1% postings share ≈ baseline + 0.01 的阈值
```

另加 top-mass proxy：

```text
L_topmass =
  ReLU(top1_mass_ema - target_top1_mass)^2
```

第一轮 target 不要太激进：

```text
target_top1_mass = baseline + 0.02
```

严格 endpoint 再压到：

```text
target_top1_mass = baseline + 0.01
```

---

### 4.6 加 high-DF value penalty

IDF scoring 提示 value debt 可被修复；因此训练期也应压 high-DF atom 的 contribution magnitude：

```text
L_highdf_value =
  E_x [ Σ_{i ∈ TopK(x)} z_i^2 * stopgrad((df_ref_i / mean_df)^γ) ]

γ ∈ {0.5, 1.0}
```

这项主要服务 SSC margin，不直接服务 postings。它和 IDF-aware TopK 是互补的：

```text
IDF-aware TopK:
  修 support / scan cost

high-DF value penalty:
  修 contribution / margin
```

---

## 5. 新实验矩阵：缩小，不要大铺

等 M201 infra 做完后，建议只跑 4 个短实验，每个 5k smoke，通过 hard gate 再到 20k。

### F0：control rerun

```text
m201-f0-b0-a2-control-stepckpt

目的:
  验证新 checkpoint persistence / hard gate / P2 logging 正常。

训练:
  raw A2 balanced
  不加新 loss

预期:
  应复现 fanout fail。
```

如果 F0 不能复现 m200 现象，先修 pipeline。

---

### F1：IDF-aware TopK only

```text
m201-f1-b0-a2-idftopk

改动:
  selection_logit = raw_logit - α * log1p(df_ref)

不加:
  qscan loss
  highdf value loss
```

目的：隔离判断“把 IDF 从 score 移到 TopK selection”是否能降低 postings，同时保留 A2 coverage。

这是最重要的 first variant。

---

### F2：IDF-aware TopK + query scan loss

```text
m201-f2-b0-a2-idftopk-qscan

改动:
  IDF-aware TopK
  + L_qscan
```

目的：直接压 query-side scan cost。

通过标准：

```text
postings <= baseline * 1.10
accum <= baseline * 1.10
MRR@20 >= baseline
R@100 >= baseline
SAE hit@1000 >= baseline + 0.005
margin >= baseline - 0.005
```

---

### F3：IDF-aware TopK + qscan + highDF value penalty

```text
m201-f3-b0-a2-idftopk-qscan-value

改动:
  IDF-aware TopK
  + L_qscan
  + L_highdf_value
```

目的：同时修 support debt 和 value debt。

这是最有希望变成 endpoint 的 variant。

---

### F4：A2-lite schedule

```text
m201-f4-b0-a2lite-idftopk-qscan-value
```

采样不要再用 full A2 balanced。建议：

```text
0k-5k:
  A0/A1 original 或 70% original + 30% A2

5k-20k:
  50% original + 50% A2
  with IDF-aware TopK + qscan + value penalty
```

原因：m200 true 5k endpoint 已经 fanout 失控，说明从随机权重开始直接 A2 balanced 很容易早期形成 semantic hubs。更稳的方式是先形成低 fanout dictionary，再逐步引入 query-balanced / BEIR-aware relation。

---

## 6. 新 hard gate

以后 Stage-A checkpoint 不应只看 retrieval score。建议以 `m200_v2_latest` 为当前 gate baseline：

```text
baseline:
  MRR@20 = 0.5229
  R@100 = 0.6838
  SAE hit@1000 = 0.8975
  postings = 744,753
  accum = 316,502
  dense preserved = 0.8106
  margin = 0.1510
```

### Smoke gate

```text
MRR@20 >= 0.5229
R@100 >= 0.6838
SAE hit@1000 >= 0.9025
postings <= 819,228       # baseline * 1.10
accum <= 348,152          # baseline * 1.10
margin >= 0.1460          # baseline - 0.005
```

### Endpoint gate

```text
MRR@20 >= 0.5244          # baseline + 0.0015
R@100 >= 0.6858           # baseline + 0.0020
SAE hit@1000 >= 0.9050
postings <= 781,991       # baseline * 1.05
accum <= 332,327          # baseline * 1.05
margin >= 0.1510
```

如果一个 checkpoint 只提升 `SAE hit@1000` / dense preserved，但 postings 和 margin 不过 gate，直接判为 diagnostic，不进入 Stage-B。项目历史已经多次出现“coverage / dense-like surface 上升，但 fanout、DF concentration 或 full-corpus ranking 不稳”的模式。

---

## 7. 是否还做 B4 / B5

可以，但不应抢在 M201 infra 前面。

B4 JumpReLU 和 B5 BatchTopK 的价值现在变高了，因为当前问题与 fixed top-96 support、低价值 high-DF atoms、simple query false positives 相关。项目计划里 B4 的目的就是测试更合适的 sparsity mechanism 是否改善 atom stability 和 reconstruction / retrieval tradeoff，B5 则测试 per-sample active count 是否减少 simple queries 的 false positives。

建议顺序：

```text
先做:
  B0 + IDF-aware TopK + qscan

如果失败:
  B4 JumpReLU + same hard gate
  B5 BatchTopK + same hard gate
```

不要现在重开 B2/B3。B2/B3 失败是 support/value 分离冷启动问题；当前 m200 暴露的是 global DF / scan-cost 控制问题。两个问题不同。

---

## 8. Stage-B 怎么处理

当前不建议把 raw A2 作为正常 Stage-B init。

可以保留一个 diagnostic：

```text
Stage-B diagnostic only:
  raw A2 seed207 with IDF score
```

目的不是部署，而是回答：

```text
如果忽略 scan cost，A2 的 coverage / margin 能否帮助 downstream alignment？
```

但正式 Stage-B 候选应只有：

```text
C0:
  m200_v2_latest baseline

C1:
  m201 F2/F3/F4 中通过 endpoint gate 的 checkpoint
```

如果没有 F2/F3/F4 通过 gate，则不要因为 raw A2 retrieval proxy 高就进入 Stage-B 主线。

---

## 9. 最终决策

我建议把当前阶段决策写成：

```text
1. m200_v2_latest 继续作为当前 Stage-A endpoint baseline。

2. raw B0 + A2 balanced 归档为 diagnostic upper bound：
   它证明 balanced sampling 可以提高 retrieval proxy / GSQ / deep coverage，
   但收益依赖高 fanout support，不满足 sparse endpoint 要求。

3. post-hoc df cap / high-DF pruning 不能救 raw A2；
   iso-cost 后 retrieval 和 margin 都不够。

4. IDF score downweight 有价值，但只能修 contribution margin，不能修 scan cost；
   下一步应把 IDF / DF 引入 TopK selection 和训练期 loss。

5. 不启动当前代码下的 A2-F 大矩阵；
   先做 M201 infra：
     step checkpoint persistence
     doc DF EMA / reservoir
     query scan-cost loss
     top-mass proxy
     high-DF value penalty
     IDF-aware TopK selection
     hard P2 gate

6. M201 完成后只跑小矩阵：
   F0 control
   F1 IDF-aware TopK
   F2 IDF-aware TopK + qscan
   F3 IDF-aware TopK + qscan + highDF value
   F4 A2-lite schedule
```
