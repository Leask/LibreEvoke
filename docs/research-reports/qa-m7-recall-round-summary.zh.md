# Qa M7 Recall 实验回合总结

日期：2026-06-28

## 结论

这一轮 M7 实验没有产生可替换当前 Qa recall anchor 的 checkpoint。当前
canonical recall-best 仍然是：

```text
qa_recall_gate_best_m6e_step4000
checkpoint = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
```

M7 系列确认了几个关键事实：

1. q192/d384 active sparse capacity 是真实有效的 recall 提升杠杆，但 M6E
   step4000 的 exact recall frontier 没有被后续 seed/capacity/data/loss/replay
   组合超过。
2. 继续加大 active capacity、加入 M6E-teacher unique rows、做 old/new memory
   union、加强 old-tail loss、做 family replay，都可以改善某些面向，尤其
   hit@50 和 MRR，但没有通过 hit@100 hard no-harm gate。
3. M7I 最接近，但它只是把 recall 从一个 surface/family 挪到另一个：
   qa_heldout overall hit@100 略高于 M6E，但 mix_dev_fullold 退化，主要伤在
   c6/fiqa、entity/fiqa 和少量 StackExchange tail。
4. 当前问题更像是一个全局 checkpoint 下的 family-specific recall mass 交换，
   而不是简单的数据量、replay 比例、loss 权重或 active capacity 不够。

因此本轮决定：

```text
Do not promote M7A/M7B/M7C/M7F/M7G/M7H/M7I.
Keep M6E step4000 as Qa recall anchor.
Stop replay-only and global loss-weight variants for now.
Next work should move to mechanism diagnostics and constrained recall selection.
```

## Anchor 和 Gate

M7 全部实验以 M6E step4000 为 hard promotion anchor：

```text
M6E step4000:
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

Promotion 条件：

```text
same checkpoint must:
  avg hit@100 > 0.995337814
  qa_heldout hit@100 >= M6E step4000
  mix_dev_fullold hit@100 >= M6E step4000
  qa_heldout hit@50 >= M6E step4000
  mix_dev_fullold hit@50 >= M6E step4000
```

没有任何 M7 checkpoint 通过这个 hard gate。

## 实验总表

| 实验 | 目标 | 最接近/最好结果 | Gate 结论 |
| --- | --- | --- | --- |
| M7-0 | 扩展验证 M6E step4000 和 step10000 | M6E step4000 broad no-harm；step10000 MRR 更高但相对 step4000 有 hit 退化 | 保留 M6E step4000 |
| M7A | 复现 M6E，换 seed 42626 | best avg hit@100 = 0.995003998，低于 M6E 0.995337814 | 不 promote |
| M7B q224/d448 | 更大 active capacity smoke | step1000 qa_heldout 提升，但 mix_dev_fullold hit@100 -0.001321733 | 不跑 full 10k |
| M7B q256/d512 | 更大 active capacity smoke | avg hit@50/MRR 提升，mix_dev_fullold hit@100 -0.001132905 | 不跑 full 10k |
| M7C | 用 M6E teacher mined unique recall-error rows 替换旧 memory | best avg hit@100 delta = -0.000320852；hit@50/MRR 有正信号 | 不 promote |
| M7F | old/new recall-memory 固定 16k union | best avg hit@100 delta = -0.000006169，几乎追平 | 不 promote |
| M7G | full old 16k + new 2k low-weight additive | best avg hit@100 delta = -0.000339985；hit@50/MRR 有正信号 | 不 promote |
| M7H | M7G 数据 + old-tail guarded objective | best avg hit@100 delta = -0.000302345；MRR 提升 | 不 promote |
| M7I | M7G 数据 + family-guard hard-row replay | best avg hit@100 delta = -0.000274807；qa_heldout 正，mix 负 | 不 promote |

## 各实验结果

### M7-0: broad validation

目的：确认 M6E step4000 不是只在两面 gate 上偶然占优。

输出：

```text
/home/huoju/leask/runs/ii42-qa-m7-0-broad-validation-v1/broad_validation_summary.json
/home/huoju/leask/runs/ii42-qa-m7-0-broad-validation-v1/broad_validation_summary.md
```

结果：

```text
M6E step4000:
  roots = 14
  avg hit@100 = 0.998962398
  avg hit@50  = 0.992232748
  avg mrr@20  = 0.931409802
  negative hit@100 roots vs M5B step9000 = 0
  negative hit@50 roots vs M5B step9000 = 0
  broad no-harm vs M5B = yes

M6E step10000:
  avg hit@100 = 0.998933954
  avg hit@50  = 0.995196457
  avg mrr@20  = 0.936236756
  broad no-harm vs M5B = yes
  no-harm vs M6E step4000 = no
```

判断：M6E step4000 是 recall anchor；M6E step10000 可作为 rank/MRR 参考，但
不能替代 step4000。

### M7A: M6E seed repeat

目的：验证 q192/d384 的收益是否可复现。

运行：

```text
train run = /home/huoju/leask/runs/ii42-qa-m7a-m6e-seed-repeat-q192d384-fromzero-b10000-v1
eval = /home/huoju/leask/runs/ii42-qa-m7a-m6e-seed-repeat-gate-eval-v1/eval_summary.json
seed = 42626
```

结果：

```text
best checkpoint = m7a_m6e_seed_repeat_q192d384_step8500
avg hit@100 = 0.995003998
avg hit@50  = 0.983736843
avg mrr@20  = 0.795803994

M6E step4000:
avg hit@100 = 0.995337814
avg hit@50  = 0.983757645
avg mrr@20  = 0.795947701
```

判断：q192/d384 是真实杠杆，但 M6E step4000 的 frontier 没有被 seed repeat
超过。

### M7B: larger capacity smokes

目的：判断 q192/d384 是否仍然 capacity-limited。

q224/d448 smoke：

```text
run = /home/huoju/leask/runs/ii42-qa-m7b-q224d448-smoke-fromzero-b1000-v1
eval = /home/huoju/leask/runs/ii42-qa-m7b-q224d448-smoke-gate-eval-v1/eval_summary.json
peak observed memory ~= 7.1 GiB

step1000:
  avg hit@100 = 0.994956255
  avg hit@50  = 0.983775079
  avg mrr@20  = 0.798394889
  qa_heldout hit@100 delta = +0.000558615
  mix_dev_fullold hit@100 delta = -0.001321733
```

q256/d512 smoke：

```text
run = /home/huoju/leask/runs/ii42-qa-m7b-q256d512-smoke-fromzero-b1000-v1
eval = /home/huoju/leask/runs/ii42-qa-m7b-q256d512-smoke-gate-eval-v1/eval_summary.json
peak observed memory ~= 7.1 GiB

step1000:
  avg hit@100 = 0.994851172
  avg hit@50  = 0.984858006
  avg mrr@20  = 0.801797152
  qa_heldout hit@100 delta = +0.000159621
  mix_dev_fullold hit@100 delta = -0.001132905
```

判断：更大 active capacity 改善 hit@50/MRR，但 old-Qa tail recall 退化，不能
作为下一步 full 10k recall-anchor 尝试。

### M7C: M6E-teacher unique recall-error rows

目的：在 q192/d384 capacity 下，测试 M6E teacher 挖出的 unique recall-error rows
是否能继续提升。

数据：

```text
mined root = /home/huoju/leask/runs/ii42-qa-m7c-m6e-recall-only-hardneg-v1/data/train_weighted
oversampled root = /home/huoju/leask/runs/ii42-qa-m7c-m6e-recall-only-oversample-v1/data/train_weighted
base rows = 104,521
mined memory rows = 1,465
oversampled memory rows = 16,000
total rows = 120,521
```

训练和 eval：

```text
train run = /home/huoju/leask/runs/ii42-qa-m7c-m6e-unique-q192d384-fromzero-b10000-v1
focused gate = /home/huoju/leask/runs/ii42-qa-m7c-m6e-unique-m6e-anchor-focused-gate-eval-v1/m6e_anchor_focused_summary.json
```

结果：

```text
best avg hit@100 checkpoint = m7c_step7500
avg hit@100 = 0.995016962
avg hit@50  = 0.983510405
avg mrr@20  = 0.795010269
avg delta hit@100 = -0.000320852

best avg hit@50 checkpoint = m7c_step10000
avg delta hit@50 = +0.000927836
avg delta mrr@20 = +0.005312443
```

诊断：新 rows 对 hit@50/MRR 有用，但替换原有 M6A/M5E recall memory 会伤 old
tail recall。

判断：不 promote；下一步改为 anchor-preserving union。

### M7F: anchor-preserving fixed-budget union

目的：判断 M7C rows 是否本身有害，还是替换旧 memory 才有害。

数据：

```text
root = /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-recall-memory-v1/data/train_weighted
base rows = 104,521
old_m6a_m5e replay rows = 12,000
m7c_new replay rows = 4,000
total rows = 120,521
row_weight = 6.0
```

训练和 eval：

```text
train run = /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1
focused gate = /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-m6e-anchor-focused-gate-eval-v1/m6e_anchor_focused_summary.json
```

结果：

```text
best avg hit@100 checkpoint = m7f_step5000
avg hit@100 = 0.995331645
avg hit@50  = 0.983317643
avg mrr@20  = 0.795609504
avg delta hit@100 = -0.000006169
qa_heldout hit@100 delta = +0.000239432
mix_dev_fullold hit@100 delta = -0.000251770
```

判断：M7C rows 本身不是有害的。M7F 几乎追平 M6E，但因为 old memory 从 16k
降到 12k，仍然伤 old c6/nfcorpus/fiqa tail。

### M7G: full old memory plus low-weight new memory

目的：保留完整 old 16k memory，再添加少量 M7C new memory。

数据：

```text
root = /home/huoju/leask/runs/ii42-qa-m7g-additive-recall-memory-v1/data/train_weighted
base rows = 104,521
old_m6a_m5e replay rows = 16,000, row_weight = 6.0
m7c_new replay rows = 2,000, row_weight = 3.0
total rows = 122,521
```

训练和 eval：

```text
train run = /home/huoju/leask/runs/ii42-qa-m7g-additive-q192d384-fromzero-b10000-v1
focused gate = /home/huoju/leask/runs/ii42-qa-m7g-additive-m6e-anchor-focused-gate-eval-v1/m6e_anchor_focused_summary.json
```

结果：

```text
best avg hit@100 checkpoint = m7g_step5000
avg hit@100 = 0.994997829
avg hit@50  = 0.984775960
avg mrr@20  = 0.795313478
avg delta hit@100 = -0.000339985
qa_heldout hit@100 delta = -0.000239372
mix_dev_fullold hit@100 delta = -0.000440598

best avg hit@50 checkpoint = m7g_step8500
avg delta hit@50 = +0.002086610

best avg mrr@20 checkpoint = m7g_step9000
avg delta mrr@20 = +0.007836878
```

判断：低权重新数据能提升 hit@50/MRR，但 hard recall 仍失败；损失同时出现在
old c6/fiqa/nfcorpus 和 qa_heldout scidocs/fever/cqadupstack，不只是 old
memory budget 问题。

### M7H: old-tail guarded objective

目的：测试 M7G 的剩余 recall 损失是否可由更强 old-tail objective guard 修复。

数据和训练：

```text
data root = /home/huoju/leask/runs/ii42-qa-m7g-additive-recall-memory-v1/data/train_weighted
train run = /home/huoju/leask/runs/ii42-qa-m7h-oldtail-guard-q192d384-fromzero-b10000-v1
recipe = M7G q192/d384 + family_balanced + admission_noharm + old_pairwise guard
```

focused gate：

```text
/home/huoju/leask/runs/ii42-qa-m7h-oldtail-guard-m6e-anchor-focused-gate-eval-v1/m6e_anchor_focused_summary.json
```

结果：

```text
best avg hit@100 checkpoint = m7h_step5000
avg hit@100 = 0.995035470
avg hit@50  = 0.983847558
avg mrr@20  = 0.799534827
avg delta hit@100 = -0.000302345
qa_heldout hit@100 delta = -0.000478804
mix_dev_fullold hit@100 delta = -0.000125885

best avg mrr@20 checkpoint = m7h_step10000
avg delta mrr@20 = +0.004242688
```

诊断：

```text
m7h_step5000 losses:
  qa_heldout scidocs d_hit@100 = -0.024316132
  qa_heldout fever d_hit@100 = -0.001594901
  mix c6/nfcorpus d_hit@100 = -0.018404901
  mix entity/fiqa d_hit@100 = -0.003699124
  mix c6/fiqa d_hit@100 = -0.003521144
```

判断：old-tail objective guard 只小幅缩小 gap，不能解决 family-specific recall
互斥。

### M7I: family-guard replay

目的：显式 replay M7H 诊断中反复退化的 families。

数据构建：

```text
base root = /home/huoju/leask/runs/ii42-qa-m7g-additive-recall-memory-v1/data/train_weighted
output root = /home/huoju/leask/runs/ii42-qa-m7i-familyguard-replay-v1/data/train_weighted
summary = /home/huoju/leask/runs/ii42-qa-m7i-familyguard-replay-v1/data/train_weighted/family_guard_replay_summary.json

base rows = 122,521
duplicated hard rows = 11,780
total rows = 134,301
```

主要 replay：

```text
scidocs = 2,880 duplicated rows
c6_continuity:nfcorpus = 2,400
c6_continuity:fiqa = 2,000
entity_finance:fiqa = 1,500
climate-fever = 1,500
cqadupstack = 1,500
```

训练和 eval：

```text
train run = /home/huoju/leask/runs/ii42-qa-m7i-familyguard-q192d384-fromzero-b10000-v1
focused gate = /home/huoju/leask/runs/ii42-qa-m7i-familyguard-m6e-anchor-focused-gate-eval-v1/m6e_anchor_focused_summary.json
```

结果：

```text
best avg hit@100 checkpoint = m7i_step10000
avg hit@100 = 0.995063007
avg hit@50  = 0.984834969
avg mrr@20  = 0.799077451
avg delta hit@100 = -0.000274807
avg delta hit@50  = +0.001077324
avg delta mrr@20  = +0.003129750

qa_heldout hit@100 delta = +0.000079811
mix_dev_fullold hit@100 delta = -0.000629425
```

family 诊断：

```text
M7I step10000 improves qa_heldout overall, but still loses:
  qa_heldout scidocs d_hit@100 = -0.015197575
  qa_heldout argument/nfcorpus d_hit@100 = -0.002336442
  qa_heldout fever d_hit@100 = -0.001594901
  qa_heldout cqadupstack d_hit@100 = -0.000793934

M7I step10000 loses mix_dev_fullold mainly on:
  c6_continuity:fiqa rows=284 d_hit@100 = -0.028169036
  stackexchange-accepted-answer rows=37 d_hit@100 = -0.027027011
  entity_finance:fiqa rows=811 d_hit@100 = -0.004932165
  hotpotqa rows=3160 d_hit@100 = -0.000949383

M7I step10000 gains:
  qa_heldout scientific_biomedical_technical:nfcorpus d_hit@100 = +0.007042289
  qa_heldout climate-fever d_hit@100 = +0.001422465
  mix argument_failure:nfcorpus d_hit@100 = +0.000851810
  mix scientific_biomedical_technical:nfcorpus d_hit@100 = +0.000668883
```

判断：M7I 是 M7G/M7H/M7I 中 avg hit@100 最接近 M6E 的实验，并证明 family
replay 能修 qa_heldout overall；但它把损失转移到 mix old tail，仍不可 promote。

## 横向观察

### 1. M6E 为什么仍然强

M6E 的组合比较特殊：

```text
data:
  M5E/M6A recall-memory replay root
  104,521 base rows + 16,000 duplicated recall-memory rows
  duplicated memory row_weight floor = 6.0

objective:
  coverage_recall = 0.25
  old_pairwise = 0.05
  admission_noharm = 0.03
  admission_margin = 4.0

capacity:
  q192/d384

checkpoint:
  step4000, not later step
```

它不是“训练得更多”赢，而是在 step4000 形成了一个很窄的 recall 平衡点：
qa_heldout 和 mix_dev_fullold 的 hit@100/hit@50 同时 no-harm。后续训练、更大
capacity、数据替换、数据补充、replay 加强，都容易把这个平衡推向某一组 family。

### 2. hit@50/MRR 和 hit@100 已经分离

多组实验显示：

```text
M7B: larger capacity improves hit@50/MRR but loses old-tail hit@100.
M7C: unique M6E rows improve hit@50/MRR but replacing old memory loses recall.
M7G: additive low-weight new memory improves hit@50/MRR but recall gate fails.
M7H: old-tail guard improves MRR but recall gate fails.
M7I: family replay improves qa_heldout and hit@50/MRR but hurts mix.
```

因此下一阶段应明确分层：

```text
Phase 1: 保 recall / hit@100 frontier.
Phase 2: 在 frozen recall frontier 上做 rank/MRR。
```

继续用同一个 checkpoint 同时优化 recall 和 rank，会混淆判断。

### 3. replay 不是净增能力，而是重分配

M7F-M7I 形成了比较清晰的证据链：

```text
M7F:
  新 M7C rows 不是天然有害；固定 16k 预算中减少 old memory 后，old tail 掉。

M7G:
  保留 old 16k，再加 low-weight new 2k，仍然不能越过 M6E。

M7H:
  对 old tail 加 objective guard，只能小幅改善。

M7I:
  显式 family replay 能把 qa_heldout 拉正，但 mix old tail 掉。
```

这说明当前训练方式下，模型在多个 hard families 之间存在竞争。单纯加数据或加权
会改变竞争分布，但不一定扩大整体 recall frontier。

## 下一步建议

不建议继续做以下方向：

```text
1. 继续加大 q224/q256 full run。
2. 继续调 old/new replay 比例。
3. 继续只加 family row_weight 或 duplicate rows。
4. 继续用同一目标同时追 hit@100 和 MRR。
```

建议下一步改为机制诊断和约束式方案：

```text
1. 对 M6E vs M7I 做 per-query 诊断：
   - 哪些 query 从 M6E 命中变成 M7I miss；
   - 哪些 query 从 M6E miss 变成 M7I hit；
   - 正例 rank 是从 top100 外进入 top100，还是 top100 内排序移动；
   - c6/fiqa、entity/fiqa、scidocs、climate-fever、cqadupstack 之间是否共享
     candidate negatives 或 latent feature。

2. 测试 recall-only selector / checkpoint union：
   - M6E step4000 负责 old mix 稳定；
   - M7I step10000 负责 qa_heldout/new/scidocs/climate 改善；
   - 先看 union top100 是否提高 oracle hit@100，再决定是否训练 selector。

3. 如果必须继续单 checkpoint：
   - 只做 M7I-lite，不再加 replay；
   - 减小 scidocs/cqadupstack/climate duplicate 强度；
   - 对 c6/fiqa/entity/fiqa 加 no-regression validation stop，而不是再加总量。

4. rank/MRR 暂时拆到第二阶段：
   - 使用 M6E step4000 或 future recall-best frozen encoder；
   - 只在 top100 内做 rank calibration。
```

## 关键产物

计划和滚动记录：

```text
docs/research-reports/qa-m2-large-hit-oriented-plan.zh.md
```

本轮总结：

```text
docs/research-reports/qa-m7-recall-round-summary.zh.md
```

canonical best checkpoint 入口：

```text
docs/research-reports/sae-best-checkpoints.zh.md
```

当前 Qa recall-best：

```text
/home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
```

