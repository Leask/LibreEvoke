# QA Recall Lineage Summary: Qa1/M1 到 M7/Stage2

日期：2026-06-29

## 目的

这份文档补齐 QA recall 系列的阶段衔接记录。现有资料中，M1/M1b、M7 和
Stage2 有独立报告，但 M2/M3/M4/M5/M6 主要写在同一份长执行日志里，不适合
快速追溯。本文件作为索引和决策链总结，回答两个问题：

1. Qa1 到 Qa4 是否有报告。
2. Qa4 如何过渡到当前 M6E/M7/Stage2 实验状态。

命名说明：

```text
口语中的 Qa1-Qa4，在现有文件里主要对应：
  Qa1 baseline / M1 / M1b
  M2 / M2a
  M3
  M4a / M4b / M4c

后续继续为：
  M5 recall-first training-method experiments
  M6 recall-first followups, ending at M6E step4000
  M7 recall round
  M7 Stage2 candidate-pool / rerank diagnostics
```

## 报告入口

已有独立报告：

| 阶段 | 文件 | 作用 |
| --- | --- | --- |
| Qa pre-M1 no-harm plan | `docs/research-reports/qa-next-noharm-experiment-plan.zh.md` | 记录为什么停止普通 continuation，转向 no-harm / from-zero |
| M1 | `docs/research-reports/qa-medium-mixed-fromzero-m1-report.zh.md` | 小规模 leakage-safe source-doc from-zero 混训 |
| M1b | `docs/research-reports/qa-medium-mixed-fromzero-m1b-fullold-report.zh.md` | full old QA + new source-doc from-zero，产生第一个 accepted recall-stage checkpoint |
| M1b checkpoint marker | `docs/research-reports/qa-m1b-step3000-best-recall-do-not-delete.zh.md` | 标记 M1b step3000 不得删除 |
| M7 recall round | `docs/research-reports/qa-m7-recall-round-summary.zh.md` | M7A-M7I 总结，确认保留 M6E |
| Canonical best checkpoints | `docs/research-reports/sae-best-checkpoints.zh.md` | M6E recipe 和当前 best checkpoint 入口 |
| Stage2 summary | `docs/research-reports/qa-m7-stage2-summary-next-plan.zh.md` | M7 Stage2 / B 系列总结和当前下一步 |

合并式长日志：

| 覆盖范围 | 文件 | 说明 |
| --- | --- | --- |
| M2 到 M7 plan/results | `docs/research-reports/qa-m2-large-hit-oriented-plan.zh.md` | 包含 M2/M2a、M3、M4、M5、M6、M7 计划与执行结果 |

当前缺口：

```text
没有单独的 qa-m2-report / qa-m3-report / qa-m4-report 文件。
M2-M6 的细节不是缺失，而是被记录在 qa-m2-large-hit-oriented-plan.zh.md 中。
本文件补充为可检索的 lineage 总结。
```

## 阶段时间线

### 0. Qa1 Baseline

Qa1 baseline 是旧 QA sparse-dot-first 路线，主要通过后续报告引用：

```text
old train root =
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_train_root_v2

old dev root =
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_dev_proxy_v2

heldout root =
  /home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1/data/qa_heldout_fullcorpus_proxy_v2

baselines used later:
  qa1_savedbest
  qa1_savepeak_step1000
```

关键上下文：

- 普通 continuation、mix-replay、anchored no-harm smoke 都出现过 `qa_dev`
  上涨但 `qa_heldout` 回退。
- 因此后续不再把继续训练 Qa1/simple_c6 当作主要方向，而改为 from-zero 混训和
  no-harm gate。

### 1. M1: Medium Mixed From-Zero

目标：验证 leakage-safe source-doc 数据是否能在 from-zero 混训中提供正向信号。

配方：

```text
new data = trec-covid, scidocs, cqadupstack, nq source-doc rows
old QA replay : new rows = 4 : 1
model = Stage-A sparse-dot CE
active = q128/d256
max_steps = 3000
```

结论：

```text
M1 是正向机制信号，不是 promotion。

best practical candidate = m1_step2000
vs qa1_savedbest, MRR@20:
  medium_dev +0.012595
  qa_heldout +0.001734
  mix_dev    -0.000082
  qa_dev     -0.002576
```

原因：目标 medium_dev 和 qa_heldout 有提升，但 qa_dev 仍低于 qa1_savedbest。
M1 只说明小规模混合机制有效，不能替代 Qa1。

### 2. M1b: Full-Old + New From-Zero

目标：保留完整 Qa1 old 数据，再加入 M1 的 leakage-safe source-doc rows，
验证新增数据在完整旧分布上是否仍有效。

数据：

```text
old QA train_root_v2 = 87,219 rows
new medium train     = 11,233 rows
total                = 98,452 rows
active               = q128/d256
batch_size           = 384
lr                   = 1e-4
max_steps            = 6000
```

关键结果：

```text
M1b step3000:
  role = first accepted recall-stage candidate
  selection = four-surface sae_model.hit@100 average

qa1_savedbest avg hit@100     = 0.993125
m1b_step3000 avg hit@100      = 0.994457
```

判断：

- `m1b_step3000` 相对 qa1_savedbest 没有伤旧能力，并提升 medium target。
- 3000 之后继续训练没有稳定收益，5000/6000 尤其伤 `qa_heldout`。
- 因此 M1b step3000 成为后续 M2/M3 的 recall-stage baseline。

### 3. M2 / M2a: Large Merged Hit-Oriented

M2 目标：在 M1b step3000 作为 baseline 的前提下，扩大数据并把训练目标从
普通 sparse-dot CE 推向 hit/admission-oriented。

M2 数据盘点后覆盖：

```text
old QA train rows                 = 87,219
M1/M1b medium source-doc train    = 11,233
M1b full-old + new train          = 98,452
M2/M2a weighted train later       = 104,521
```

M2 medium probe 结果：

```text
metric = sae_model.hit@100
baseline = m1b_step3000

M2 step1000:
  qa_dev          +0.000076
  qa_heldout      -0.001596
  medium_dev      +0.001069
  mix_dev_fullold -0.000126
  average         -0.000103

gate = NOT PASSED
```

M2a no-harm repair：

```text
row weights:
  old = 1.10
  new = 0.75
rows = 104,521

closest checkpoint = m2a_step1000
  qa_dev          +0.000306
  qa_heldout      -0.001995
  medium_dev      +0.000713
  mix_dev_fullold +0.000000
  average         -0.000122

gate = NOT PASSED
```

诊断结论：

- M2/M2a 的失败不是整体 recall 崩溃。
- 主要是 top50/top100 边界换位，scidocs / hotpotqa / climate-fever /
  cqadupstack 等 family 累积造成 no-harm 失败。
- 单纯 old/new row_weight 调整可以修一部分 mix_dev，但不能保护 qa_heldout。

决策：暂停 M2 full route，转向更窄的 row-level / boundary 机制实验。

### 4. M3: Multi-Strategy From-Zero Probes

M3 目标：在 q128/d256 下，用多个低成本 from-zero probe 排查 top100 / top50
边界损失的训练机制。

实验矩阵：

```text
M3a = targeted replay
M3b = top100 boundary hit
M3c = rank-neutral top100
M3d = family-balanced top100
```

初始 M3 结论：

```text
m3_passed = []
没有任何 M3 checkpoint 同时满足：
  qa_heldout hit@100/hit@50 >= m1b_step3000
  mix_dev_fullold hit@100/hit@50 >= m1b_step3000
```

后续 M3c fixed coverage 修复：

```text
核心发现：
  旧 coverage sampling 只反复训练固定小 bank。
  改成 stratified + rotating shard 后，M3c from-zero 在 hit@100/hit@50
  hard gate 上通过 m1b_step3000。

best recall-stage candidate:
  m3c_fixed_step7000

limitation:
  rank/MRR 仍低于 m1b_step3000，尤其 qa_heldout hit@1 / mrr@20 下降明显。
```

M3c step7000 -> step10000 衰减：

```text
avg hit@100: 0.994605 -> 0.993507 (-0.001098)
avg hit@50 : 0.981503 -> 0.980355 (-0.001148)
```

诊断：10k 回退是真实的，集中在 scidocs / cqadupstack / hotpotqa /
climate-fever 和 mix 的 nfcorpus / fiqa。当前不应继续同一 M3c objective 堆步数。

### 5. M4: Family Guard And Training-Method Fix

M4 是从 M3c fixed coverage 的失败形态出发，尝试用 family guard 和 no-harm
训练方法修复 7k -> 10k recall 回退。

实验：

```text
M4a = family guard replay
M4b = family-balanced coverage batch
M4c = top100 admission no-harm
```

结论：

- M4a 没有移除 top100 recall regression。
- M4b 说明单纯 family-balanced batch 不是充分修复；它能拿到 M4 系列较高
  avg hit@100，但 10k 仍回退。
- M4c 让 10k 更稳定，但 peak recall 低于 M3c/M4b；no-harm hinge 几乎没有施力。

M4 到 M5 的关键判断：

```text
问题更像 objective / gradient allocation 的取舍，
不是简单数据配比或 batch family balance 能完全解决。

下一轮应设计真正会触发的 active boundary / admission loss：
  - 覆盖 positive 当前不在 top100 的 rows；
  - 对 near-boundary rows 加正 margin；
  - 直接优化 positive 与 top100/top50 boundary hard negatives 的 pairwise margin。
```

### 6. M5: Recall-First Training-Method Experiments

M5 基于 M4 的结论，转向 recall-first 训练方法，目标是解决 top100/top50
后段取舍，而不是先追 rank。

主要结果：

```text
M5a active boundary:
  有效，但不是整体最佳 checkpoint。

M5b recall memory:
  step9000 成为新的 recall-best。

M5c staged rank:
  能改善 rank/MRR，但守不住 M5b recall。

M5D dynamic hard-negative:
  机制有效，rank 有收益，但没有超过 M5b recall。

M5E/M5F/M5H followups:
  没有任何一个超过 M5b step9000。
```

M5b step9000：

```text
hard gate vs m1b_step3000 = pass

qa_heldout:
  hit@100 = 0.993536
  hit@50  = 0.973905
  mrr@20  = 0.707996

mix_dev_fullold:
  hit@100 = 0.995468
  hit@50  = 0.987349
  mrr@20  = 0.831735

avg hit@100 = 0.994502
```

代价：rank/MRR 明显低于某些 rank-oriented checkpoint，尤其 qa_heldout。

M5.5 关键发现：

```text
true recall-error rows are scarce:
  only 631 rows have teacher positive rank >= 51

family balancing narrows the gap and fixes hit@50,
but does not recover hit@100.
```

决策：M5b step9000 保持为 recall-best，下一轮继续 recall-first followup。

### 7. M6: Recall-First Followups And M6E

M6 以 M5b step9000 为 hard anchor，验收标准是两个 gate surface 的 hit@100
和 hit@50 都不低于 M5b。

实验路径：

```text
M6A = recall-bucket oversampling
M6C = routing diagnostic
M6D = threshold-focused objective
M6E = active-capacity probe q192/d384
```

M6A/M6D 结论：

- M6A oversample 631 recall-error rows 到 16k，有正向但未超过 M5b。
- M6D 调整 threshold/admission objective，仍未通过 M5b no-harm gate。

M6E 关键变化：

```text
data = M6A oversampled recall-memory root
objective = M5D-like recall recipe
active = q192/d384
from-zero
max_steps = 10000
batch_size = 384
lr = 5.0e-5
```

M6E 结论：

```text
Capacity was the missing lever.
Keeping M6A data and M5D-like loss recipe, increasing active sparse capacity
to q192/d384 produced multiple checkpoints that pass strict two-surface
hit@100/hit@50 no-harm gate vs M5b step9000.
```

M6E step4000 替代 M5b：

```text
qa_heldout:
  hit@100 = 0.994892657
  hit@50  = 0.979411066
  mrr@20  = 0.744073689

mix_dev_fullold:
  hit@100 = 0.995782971
  hit@50  = 0.988104224
  mrr@20  = 0.847821712

avg hit@100 = 0.995337814
avg hit@50  = 0.983757645
avg mrr@20  = 0.795947701
```

当前 canonical label：

```text
qa_recall_gate_best_m6e_step4000
checkpoint =
  /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
```

### 8. M7: Attempt To Replace M6E

M7 以 M6E step4000 为 hard promotion anchor。

M7 实验范围：

```text
M7-0 = broad validation of M6E
M7A = M6E seed repeat
M7B = q224/d448 and q256/d512 capacity smokes
M7C = M6E-teacher unique recall-error rows
M7F = old/new recall-memory fixed-budget union
M7G = full old memory + low-weight new memory
M7H = old-tail guarded objective
M7I = family-guard replay
```

结论：

```text
Do not promote M7A/M7B/M7C/M7F/M7G/M7H/M7I.
Keep M6E step4000 as Qa recall anchor.
```

关键观察：

- q192/d384 是真实有效杠杆，但 M6E step4000 的 exact frontier 没被复现或超过。
- 继续加 capacity、加 M6E-teacher unique rows、做 old/new memory union、加强
  old-tail loss、做 family replay，都能改善某些面向，尤其 hit@50/MRR。
- 但没有任何单 checkpoint 通过 M6E hard no-harm gate。
- M7I 最接近，但本质是把 recall mass 从一个 surface/family 挪到另一个：
  qa_heldout 可改善，mix_dev_fullold 会退化。

M7 后的建议：

```text
1. 不继续 q224/q256 full run。
2. 不继续调 old/new replay 比例。
3. 不继续只加 family row_weight 或 duplicate rows。
4. 不用同一目标同时追 hit@100 和 MRR。
5. 转向机制诊断和 constrained recall selection。
```

### 9. M7 Stage2: Candidate Pool And Rerank Diagnostics

Stage2 不再优先训练一个新的单 checkpoint。它利用 M6E/M7F/M7I 的互补性，
构造 multi-profile candidate pool，再评估是否能把新增 coverage 转成 topK。

关键结论：

```text
M6E + M7F + M7I full-corpus union 提高 candidate-pool coverage。
B800 RRF 是当前最强 no-training retrieval baseline。
B8c/B8d/B10b 等 calibrated / supervised / feature rerank 没有 promotion。
B10c 确认 global lexical/evidence rerank 会伤 RRF-hit controls。
```

当前决策：

```text
暂时放弃 reranking。
暂不做 cost/speed audit。
不启动重型 Stage-C。
当前 next 应回到 quality-only base retriever proposal，而不是继续 B10d gate。
```

## Qa4 到当前实验的过渡

Qa4/M4 的核心结论不是“family guard 失败，所以继续堆数据”，而是：

```text
M4b/M4c 共同指出：
  - 单纯 family balance 不够；
  - 当前 no-harm hinge 没有实际施力；
  - 问题在 objective / gradient allocation；
  - 需要 active boundary / admission loss。
```

这个结论直接触发 M5：

```text
M5a active boundary 验证 active boundary loss 有效。
M5b recall memory 找到新的 recall-best step9000。
M5D/M5E/M5F/M5H 证明 hard-negative / family balance 有用但不能超过 M5b。
```

M5 的瓶颈触发 M6：

```text
M5E/M6A 说明 true recall-error rows 很少，oversampling 有帮助但不够。
M6D 说明只改 threshold/admission objective 不够。
M6E 说明真正突破来自 active sparse capacity q192/d384。
```

M6E 触发 M7：

```text
M7 尝试复现、加大 capacity、替换/叠加 memory、guard old tail 和 family replay。
结果没有单 checkpoint 超过 M6E；M7I 等 checkpoint 只显示 family-specific
recall mass exchange。
```

M7 触发 Stage2：

```text
既然 M7F/M7I 不能替代 M6E，但能补充 candidate coverage，
Stage2 改为 multi-profile candidate pool：
  M6E stable anchor
  + M7F/M7I expansion profiles
  + RRF no-training baseline
```

Stage2 触发当前决策：

```text
B10c 证明 headroom 真实存在，但 global rerank 不安全。
因此当前暂停 reranking/cost-speed，回到 base retriever 质量路线。
```

## 当前状态

Canonical QA recall checkpoint：

```text
label = qa_recall_gate_best_m6e_step4000
checkpoint =
  /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
```

当前已否决：

```text
M2 full route
M3 continued training beyond fixedcov step7000
M4 family-balance / inactive no-harm hinge as sufficient fix
M5D/M5E/M5F/M5H as recall-best replacements
M7A-M7I as M6E replacements
Stage2 global rerank / shallow feature policy promotion
cost/speed audit as immediate next step
```

当前应保留为参考：

```text
M1b step3000 = first accepted recall-stage sample
M5b step9000 = pre-M6E recall-best
M6E step4000 = current canonical recall-best
M7F/M7I = expansion profiles, not single-checkpoint replacements
B800 RRF = no-training candidate-pool baseline
```

当前下一步：

```text
M8A quality-only base retriever proposal:
  - 不做 serving-time rerank；
  - 不以 cost/speed 为目标；
  - 把 B9/B10 headroom/error pattern 转成训练数据、采样权重或 objective 约束；
  - hard gate 继续以 M6E step4000 为 no-harm anchor。
```

## 维护说明

这份文件是 lineage/index report，不替代原始实验报告。更新规则：

1. 新实验如果改变 canonical checkpoint，必须同步更新本文件和
   `docs/research-reports/sae-best-checkpoints.zh.md`。
2. 新实验如果只改变 Stage2 candidate/rerank 方向，不应改写 M1-M7 历史结论。
3. 若将来恢复 reranking，B10d 应记录为 Stage2 deferred branch，而不是
   base retriever 主线。
