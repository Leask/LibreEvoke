# RankStage-L2 Root-Cause OOD Closure 简明实验报告

## 1. 研究问题

上一轮 hidden gate 证明可以筛掉一部分高风险 rerank，但它没有解释 rank head 为什么会在 OOD 上出错。本轮实验的目标不是继续调 gate，而是定位 OOD 表现差的根因，并判断哪些修复方向是有效的。

核心问题可以概括为：

```text
rank head 在 synthetic / ID 目标上能学到 teacher-pseudo 排序，
但这个目标允许模型依赖 BM25、rank、source、positive-position、pseudo-label 等不稳定信号。
这些信号在 human/weak qrel OOD 上失效后，会导致不必要重排和正例 demotion。
```

## 2. 数据与评估切面

本轮统一 root-cause registry 覆盖 14136 个 query/slate。主要切面如下：

| 切面 | rows |
| --- | ---: |
| train | 2500 |
| id_eval | 800 |
| domain_transfer | 3309 |
| strict_ood | 5027 |
| heldout | 2500 |

标签来源：

| label source | rows |
| --- | ---: |
| qwen_pseudo | 5638 |
| human_qrel | 4046 |
| weak_qrel | 190 |
| unknown | 4262 |

positive-position 分布：

| bucket | rows |
| --- | ---: |
| positive@0 | 10257 |
| positive@1-4 | 1634 |
| positive@5-9 | 515 |
| positive@10-19 | 495 |
| none | 1235 |

本轮还构建了 V0-V6 validation pack，用于把 ID imitation、source balance、positive-position、base/teacher no-op、teacher/base conflict、domain transfer、strict-OOD 分开评估。

## 3. 主要实验结果

### 3.1 BM25 / rank / scalar ablation

同一 S31 checkpoint 下，zero-BM25 是最稳定的 scoring 方式：

| setting | mean ΔNDCG@20 | negative rows | large loss rows | rank1 demotion rows |
| --- | ---: | ---: | ---: | ---: |
| zero BM25 scalar | +0.032256 | 921 | 622 | 296 |
| full scalar | +0.017057 | 1721 | 1297 | 722 |
| zero rank scalar | +0.017107 | 1785 | 1214 | 563 |
| atom-only / no scalar | +0.012245 | 1031 | 567 | 230 |
| zero BM25+rank scalar | +0.020932 | 1226 | 742 | 300 |

单特征 probe 也支持这个判断：

| probe | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: |
| head model, zero BM25 | +0.032256 | 921 | 296 | 622 |
| original / rank prior | +0.031955 | 585 | 233 | 415 |
| BM25 only | -0.007447 | 1506 | 483 | 1211 |
| teacher dense | +0.106400 | 336 | 139 | 248 |

分析：

BM25 scalar 是明确 shortcut。保留 BM25 会让 mean 减半，并显著增加 negative、large-loss 和 rank1 demotion。rank scalar 不是同类 shortcut：zero-rank、zero-BM25+rank、atom-only 都不如 zero-BM25-only，说明 rank prior 仍提供稳定排序信息，不能一刀切删除。

### 3.2 Counterfactual feature stress

对同一 slate 做 label-invariant 特征扰动：

| perturbation | CF ΔNDCG@20 vs baseline | perturbed Δ vs M6E | rank1 demotion change | large-loss change | top1 changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 clip margin | -0.002415 | +0.014641 | +0.003042 | +0.007711 | 0.008630 |
| BM25 permute slate | +0.000799 | +0.017856 | -0.005518 | -0.001132 | 0.071732 |
| BM25 permute source | +0.001511 | +0.018567 | +0.002688 | +0.002264 | 0.061474 |
| rank permute slate | -0.004716 | +0.012341 | -0.005306 | +0.005518 | 0.086729 |

zero-BM25 后，BM25 permutation / clipping 对输出完全变成 0；但 rank permutation 变得更伤，CF ΔNDCG@20 从 -0.004716 变成 -0.020737。

分析：

BM25 的作用路径就是 scalar channel。BM25 在 train 上有用，但 OOD 上不稳定；rank 则更像 preservation prior。去掉 BM25 后模型更依赖 rank 来维持稳定排序，所以 rank 不能 hard remove，只能被约束。

### 3.3 Hidden gate 作为诊断标签

hidden gate 能切出 failure distribution：

| gate bucket | rows | mean ΔNDCG@20 | failure rate | large loss rate | rank1 demotion rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| gate accept | 8973 | +0.014757 | 3.04% | 2.03% | 0.87% |
| gate reject | 1070 | -0.036627 | 38.04% | 25.14% | 12.62% |

分析：

gate reject 行确实是高风险 failure distribution。但 full scalar 会同时污染 gate accept 和 gate reject，说明问题不是 admission gate 本身，而是 rank head scoring 函数内部依赖了不稳定特征。

### 3.4 V0-V6 validation pack

VPack baseline 能复现并放大 zero-BM25 与 full scalar 的差异：

| pack | zero BM25 scalar | full scalar | 结论 |
| --- | ---: | ---: | --- |
| V0 ID imitation | +0.015718 | +0.010818 | zero BM25 更好 |
| V1 source-balanced | +0.008311 | +0.000035 | zero BM25 明显更好 |
| V2 position-stratified | +0.027246 | +0.031173 | full scalar 略好 |
| V3 no-op monitor | -0.005893 | -0.022533 | 两者都失败，full 更差 |
| V4 teacher/base conflict | +0.092112 | +0.051445 | zero BM25 明显更好 |
| V5 domain-transfer qrel | +0.012621 | +0.000168 | zero BM25 更好 |
| V6 strict-OOD qrel | +0.009417 | -0.007414 | zero BM25 正向，full 负向 |

分析：

旧 ID holdout 无法暴露 no-op / domain transfer / strict-OOD 风险。V3/V5/V6 必须作为 promotion gate 的核心切面；只看 ID imitation 会继续 promote 错误方向。

### 3.5 训练修复尝试

本轮尝试了多种不依赖 gate 的训练修复，但没有产生可 promote checkpoint。

| 实验方向 | 结果 |
| --- | --- |
| positive-position matched sampling | rejected；单独重采样会学坏 preserve/OOD rows |
| preservation-aware loss | rejected；weighted no-op loss 不足以表达 hard no-harm |
| action-aware objective | rejected；best 仍是 step0 |
| group-balanced / worst-group selection | selection 机制 accepted，但训练 checkpoint rejected |
| semantic train mix | useful direction；显著降低退化幅度，但仍未超过 step0 |
| binary qrel pairwise | rejected；通用 labels<=0 negative 不是正确目标 |
| teacher-positive CE / qrel-compatible teacher mask | rejected；单独修 teacher target 不够 |
| multi-eval selection | accepted as gate；能阻止坏 checkpoint promote |
| rollback guard | accepted as guard；能挡坏更新，但不能制造好更新 |
| guarded-qrel pairwise | rejected；局部 pairwise guard 仍不能修复训练方向 |
| targeted atom dropout | rejected；regression 收窄但无 accepted update |
| mask/unmask consistency | rejected；consistency 梯度太弱 |
| rank scalar dropout | rejected；每个 eval window 都 rollback |

关键训练结果：

| 实验 | 代表性结果 |
| --- | --- |
| S63 positive-position matched | V3 -0.044740，root-cause mean -0.022898 |
| S64 preservation-aware | V3 -0.060265，root-cause mean -0.028374 |
| corrected S64c action-aware | V3 -0.095970，best step0 |
| S65 group-balanced | step500 V3 -0.098506，worst q1_ood_test -0.130524 |
| S66b semantic mix | 退化从 V3 -0.098506 缓解到 -0.033577，但 best 仍是 step0 |
| S68 rollback | 所有 eval window rollback，accepted_step=0 |
| S69 guarded qrel | 所有 eval window rollback，best_step=0 |
| S71 targeted atom dropout | step100 selection_metric 约 -0.002674，best_step=0 |
| S72 consistency | step100 selection_metric -0.002902，best_step=0 |
| S75 rank dropout | step100 selection_metric 约 -0.002674，best_step=0 |

分析：

这些结果排除了几个简单解释：

```text
不是只缺 positive-position 重采样。
不是只缺 preserve/no-op weighted loss。
不是只缺 group balancing。
不是只缺局部 qrel pairwise。
不是只缺 atom dropout / rank dropout / consistency regularization。
```

当前训练更新的污染路径更像是目标语义本身不够严格：non-qrel candidates 不一定是 judged negatives，weak/unknown label 不能当强监督，preserve/rescue/conflict 共享 head 后会互相污染。

### 3.6 Atom-level shortcut audit

full atom audit 覆盖 14136 rows，生成 945594 个 enrichment candidate 和 70680 个 mask-stress rows。

mask stress overall：

| mask set | mean mask ΔNDCG@20 | masked Δ vs M6E | large-loss change | rank1-demotion change | top1 changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| failure_mi | +0.000540 | +0.032797 | -0.004740 | -0.002264 | 0.042799 |
| large_loss_mi | +0.000604 | +0.032861 | -0.003820 | -0.002405 | 0.046619 |
| rank1_demotion_mi | +0.000321 | +0.032578 | -0.005376 | -0.002051 | 0.045557 |
| source_mi | -0.000073 | +0.032183 | -0.004244 | -0.001627 | 0.046619 |
| union_mi | -0.000073 | +0.032183 | -0.004244 | -0.001627 | 0.046619 |

surface 分解显示同一个 mask 对不同场景作用相反：

| mask set | surface | mean mask ΔNDCG@20 | large-loss change |
| --- | --- | ---: | ---: |
| failure_mi | strict_ood | +0.002945 | -0.007758 |
| failure_mi | train | -0.006277 | -0.002000 |
| source_mi | strict_ood | +0.002791 | -0.008355 |
| source_mi | train | -0.010488 | -0.000400 |

positive-position 分解也显示了同样的冲突：

| mask set | bucket | mean mask ΔNDCG@20 |
| --- | --- | ---: |
| failure_mi | positive@0 | +0.003238 |
| failure_mi | positive@1-4 | -0.010765 |
| failure_mi | positive@5-9 | -0.009095 |
| source_mi | positive@0 | +0.003126 |
| source_mi | positive@1-4 | -0.011082 |
| source_mi | positive@10-19 | -0.016686 |

分析：

rank head 确实读取 source/failure-correlated atom interaction。mask 这些 atoms 能降低 strict-OOD 风险和 rank1 demotion，但会伤 train 和 delayed-positive rescue rows。这说明这些 atoms 不是单纯坏特征，而是同时携带 source/failure policy 和 useful semantic/rescue signal。

因此不应 hard-delete high-MI atoms，也不应继续盲目扩大 atom dropout。正确方向是 source-invariance / hard constrained target，让这些 atoms 不能决定 preserve rows 的 demotion，同时保留它们的语义信号。

## 4. 根因结论

### 结论 1：BM25 scalar shortcut 成立

证据最强。BM25-only 是负向；full scalar 显著增加 OOD risk；zero-BM25 在 overall、VPack、strict-OOD、domain-transfer 上都更稳。BM25 影响路径来自 scalar channel，不来自 base score fusion。

### 结论 2：rank prior 有用，但需要约束

zero-rank、zero-BM25+rank、rank permutation、rank dropout 都不支持删除 rank。rank 更像稳定 prior，尤其在 preservation/no-op 和 mild rescue 场景中有用。后续应做 monotonic / hard no-harm 约束，而不是随机 dropout 或 hard removal。

### 结论 3：OOD 失败主要是“不该动却动了”

V3 no-op monitor、positive@0 rows、gate reject rows 和 rank1 demotion 指标一致说明：很多 OOD 行 base 已经正确，rank head 却制造了不必要重排。现有训练目标没有把 preservation semantics 做成硬约束。

### 结论 4：标签语义是当前主要瓶颈

训练数据把 pseudo top1 imitation、human qrel、weak qrel、unknown labels 混在一起，且 non-positive candidate 不一定是真 judged negative。简单 pairwise/qrel/teacher reweight 都失败，说明需要重新构造 strict judged-negative 和 multi-positive aware target。

### 结论 5：atom-level source/failure shortcut 存在，但不能硬删

atom audit 证明 rank head 使用了 source/failure-correlated atom interaction。mask 可改善 strict-OOD 风险，但会伤 delayed-positive rescue。这要求 source-invariance 和 group-constrained objective，而不是 hard mask 或 dropout scan。

## 5. 已排除的路线

```text
不继续把 hidden gate 当主解调 threshold。
不继续 full scalar。
不复读简单 BM25-free retraining。
不删除 rank scalar。
不 hard-delete BM25+rank。
不 hard-delete all scalar。
不 hard-delete high-MI atoms。
不放大 S71/S72/S75 dropout / consistency。
不继续只调 action loss、qrel pairwise 或 guarded-qrel 权重。
不把当前 S65/S66/S68 直接放大到 full training。
```

## 6. 建议下一步

下一步不应继续做小参数扫描，而应进入目标函数重构：

```text
1. strict judged-negative target
   只把明确 judged negative 的 candidate 当 negative，
   不把 unknown / incomplete qrel candidate 当强 negative。

2. multi-positive aware listwise / graded qrel target
   对 human/weak qrel row 使用多正例排序目标，
   不把 teacher pseudo top1 当唯一真值。

3. weak / ambiguous label 降权
   weak_qrel 和 unknown rows 主要作为 no-harm constraint，
   不作为强 CE denominator。

4. hard constrained update
   V3 preserve、p12 worst-group、q1_ood worst-bank、gate_accept rows
   不允许从 base / M6E 退化。

5. source-invariance penalty
   source/failure-MI atoms 不应决定 preserve rows 的 top1 demotion，
   但保留它们对 rescue / semantic matching 的有用信号。

6. rank monotonic guard
   rank prior 可以帮助 mild rescue，
   但不能压过 judged relevance，也不能 demote base-correct qrel positives。
```

最终 promotion 标准应是 ungated 或弱约束 rank head 在 V3/V5/V6、p12、q1_ood、human_qrel-only 和 worst-group 上稳定为正，并显著降低 rank1 demotion。hidden gate 只能作为诊断标签和最终 wrapper，而不是主解。
