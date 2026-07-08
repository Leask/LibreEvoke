# RankStage-L2 S60-S62 Root-Cause OOD Audit

本轮目标是执行 `rankstage-l2-rootcause-ood-closure-plan.md` 的前半段：

1. 把 hidden gate 降级为诊断标签，而不是主效果路线。
2. 建立统一 `ood_root_cause_registry`。
3. 做不训练大模型的 single-feature probe。
4. 用同口径 ablation 验证 BM25/rank scalar 是否是 OOD shortcut。

所有正式实验都在 `homeai` 上运行；训练和预计算均使用 tmux detached session；未删除 checkpoint，未修改远端分支。

## 新增工具

新增脚本：

```text
scripts/analyze_rankstage_l2_rootcause_ood.py
scripts/run_rankstage_l2_s60_rootcause_audit_gpu0.sh
```

`analyze_rankstage_l2_rootcause_ood.py` 输出：

```text
ood_root_cause_registry.jsonl
ood_root_cause_summary.json
ood_root_cause_summary.md
```

registry 每行是一个 query/slate，包含：

```text
source_family / dataset / split / row_category / label_source
positive_count / positive@0/top5/top10
base / bm25 / teacher / head first positive rank
BM25 top1/margin
atom top1/margin
head/base/teacher/bm25/original/probe metrics and deltas
rank1_demotion
large_loss
teacher_helped_student_hurt
student_only_loss
gate_would_accept / gate_would_reject, when joined from S49b apply rows
```

当前限制：

```text
label_source 由 row_category/root/split 启发式推断，不能识别时标 unknown。
source-specific atom MI、高 DF atom mask 还未实现，需要 atom-id activation dump。
doc/query length 目前用 active atom count 和 scalar norm 近似，不是 raw text token length。
```

## 输入

head：

```text
/home/huoju/leask/runs/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/rankstage_l2_atom_transformer_best.pt
```

retriever init：

```text
/home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
```

gate diagnostic rows：

```text
/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s49b-apply-export-broad_20260708T115609Z/rankstage_l2_atom_hidden_gate_apply_rows.jsonl
```

roots：

```text
S31 mixed7_train_balanced
S31 mixed7_holdout_balanced
Q1 heldout h160 clean
Q1 specialist holdout
S20 validation_local20
S20 test_local20
S26 p12_validation_all_local20
S26 p12_test_all_local20
S26 q1_ood_validation_all_local20
S26 q1_ood_test_all_local20
```

每个 root 最多取 2500 rows，candidate_k=20。

## Runs

### S60 zero-BM25 scalar audit

```text
RUN_NAME=ii42-rankstage-l2-s60-rootcause-audit_20260708T1620Z
SCALAR_ABLATION=bm25
bash scripts/run_rankstage_l2_s60_rootcause_audit_gpu0.sh
```

output：

```text
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s60-rootcause-audit_20260708T1620Z
```

log：

```text
/home/huoju/leask/logs/rankstage_l2_s60_rootcause_audit_ii42-rankstage-l2-s60-rootcause-audit_20260708T1620Z.log
```

结果：

```text
rows: 14136
elapsed_seconds: 100.22
joined gate rows: 10043 / 14136
```

### S61a full scalar audit

```text
RUN_NAME=ii42-rankstage-l2-s61a-rootcause-full-scalar_20260708T1625Z
SCALAR_ABLATION=none
bash scripts/run_rankstage_l2_s60_rootcause_audit_gpu0.sh
```

output：

```text
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s61a-rootcause-full-scalar_20260708T1625Z
```

结果：

```text
rows: 14136
elapsed_seconds: 99.94
```

### S62d zero-rank scalar audit

```text
RUN_NAME=ii42-rankstage-l2-s62d-rootcause-zero-rank_20260708T1630Z
SCALAR_ABLATION=rank
bash scripts/run_rankstage_l2_s60_rootcause_audit_gpu0.sh
```

output：

```text
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s62d-rootcause-zero-rank_20260708T1630Z
```

结果：

```text
rows: 14136
elapsed_seconds: 98.65
```

## Overall Results

| setting | mean ΔNDCG@20 | negative rows | large loss rows | rank1 demotion rows |
| --- | ---: | ---: | ---: | ---: |
| S60 zero BM25 scalar | +0.032256 | 921 | 622 | 296 |
| S61a full scalar | +0.017057 | 1721 | 1297 | 722 |
| S62d zero rank scalar | +0.017107 | 1785 | 1214 | 563 |

判断：

```text
zero BM25 scalar 明显最稳。
full scalar 保留 BM25 后，mean 减半，negative/large-loss/rank1-demotion 都大幅增加。
zero rank 也变差，但形态不同：rank 不是 BM25 那种单独删除就安全的 shortcut。
```

## Surface Results

| surface | S60 zero BM25 | S61a full scalar | S62d zero rank |
| --- | ---: | ---: | ---: |
| train | +0.129999 | +0.135712 | +0.135080 |
| id_eval | -0.002846 | -0.027377 | -0.020590 |
| domain_transfer | +0.009301 | -0.003265 | +0.000248 |
| strict_ood | +0.002978 | -0.017201 | -0.016480 |
| heldout | +0.035005 | +0.008403 | +0.001050 |

关键点：

```text
full scalar 在 train 上略高，但在 id_eval/domain_transfer/strict_ood/heldout 全部更差。
这正是 shortcut 的形态：ID train gain 不能转化到 OOD stability。
```

## Key Bank Results

| bank | S60 zero BM25 | S61a full scalar | S62d zero rank |
| --- | ---: | ---: | ---: |
| p12_validation_all_local20 | -0.006263 | -0.029759 | -0.022515 |
| p12_test_all_local20 | -0.007136 | -0.039413 | -0.033973 |
| q1_ood_validation_all_local20 | +0.012522 | +0.001624 | -0.002159 |
| q1_ood_test_all_local20 | +0.009238 | -0.000304 | -0.004350 |
| Q1 heldout h160 | +0.035005 | +0.008403 | +0.001050 |
| mixed7_train_balanced | +0.129999 | +0.135712 | +0.135080 |
| mixed7_holdout_balanced | +0.023702 | +0.021961 | +0.022730 |

P12 是当前最危险 surface：即使 zero BM25 后仍为负，full scalar 和 zero-rank 都进一步恶化。

## Probe Results From S60

| probe | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: |
| head_model | +0.032256 | 921 | 296 | 622 |
| original/rank prior | +0.031955 | 585 | 233 | 415 |
| BM25 only | -0.007447 | 1506 | 483 | 1211 |
| teacher dense | +0.106400 | 336 | 139 | 248 |
| atom dot/base score | 0.000000 | 0 | 0 | 0 |

判断：

```text
BM25-only probe 是负向且风险最高。
teacher dense 仍有很大 headroom。
head_model 吃到一部分 headroom，但比 original/rank prior 有更多 negative/large-loss/rank1-demotion。
```

这说明当前问题不是 teacher 没有信号，而是 student/head 的 no-harm 和 feature stability 不足。

## Hidden Gate As Diagnostic

S60 gate bucket：

| gate bucket | rows | mean ΔNDCG@20 | failure rate | large loss rate | rank1 demotion rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| gate_would_accept=True | 8973 | +0.014757 | 3.04% | 2.03% | 0.87% |
| gate_would_accept=False | 1070 | -0.036627 | 38.04% | 25.14% | 12.62% |
| gate unknown/not joined | 4093 | +0.088628 | 5.89% | 4.18% | 2.03% |

S61a full scalar makes both gate buckets worse:

```text
gate_accept mean: +0.014757 -> -0.007209
gate_reject mean: -0.036627 -> -0.063987
gate_accept large loss: 2.03% -> 7.87%
gate_reject large loss: 25.14% -> 32.34%
```

判断：

```text
hidden gate 确实切出了 failure distribution。
但 full scalar 会污染本来 gate_accept 的 rows，说明 BM25 scalar 不只是 admission 问题，也在 rank head scoring 内部制造 OOD instability。
```

## Distribution Alignment

S60 关键分布：

```text
mixed7_train_balanced positive@0: 0.6332
mixed7_holdout_balanced positive@0: 0.6039
p12_validation/test positive@0: 0.7293 / 0.7298
q1_ood_validation/test positive@0: 0.6040 / 0.6155
Q1 heldout h160 positive@0: 1.0000
```

这说明本轮 roots 内部也不是单一 OOD 分布：

```text
Q1 heldout h160 更像 preservation/no-op heavy surface。
P12 和 S20 positive@0 更高但模型更容易造成 demotion。
S31 train/eval 是 single pseudo-positive distribution。
```

因此后续训练不能只按 source family balance，还必须按 positive-position 和 teacher/base action balance。

## Current Root-Cause Judgment

### 1. BM25 scalar shortcut 成立

证据：

```text
BM25-only probe: mean -0.007447, large loss 1211, rank1 demotion 483。
full scalar vs zero BM25:
  overall mean +0.032256 -> +0.017057
  strict_ood +0.002978 -> -0.017201
  rank1 demotion 296 -> 722
  large loss 622 -> 1297
```

这不是随机波动，而是同 roots、同 checkpoint、同 registry 口径下的稳定退化。

### 2. rank scalar 不是主 shortcut，但不能无约束

zero-rank 也退化：

```text
overall mean +0.032256 -> +0.017107
strict_ood +0.002978 -> -0.016480
rank1 demotion 296 -> 563
```

这支持前一轮 S36 判断：rank prior 不是应该一刀切删除的坏特征。后续应做 rank dropout/monotonic regularization，而不是 hard removal。

### 3. gate reject 是高风险失败分布

S60 gate_reject：

```text
failure rate 38.04%
large loss 25.14%
rank1 demotion 12.62%
mean ΔNDCG@20 -0.036627
```

gate_accept：

```text
failure rate 3.04%
large loss 2.03%
rank1 demotion 0.87%
mean ΔNDCG@20 +0.014757
```

因此 hidden gate 应继续作为诊断标签使用，帮助解释哪些 features/rows 让 rank head 不稳定。

### 4. P12/domain-transfer 是当前第一修复 surface

P12 在 zero BM25 下仍为负：

```text
p12_validation_all_local20: -0.006263
p12_test_all_local20: -0.007136
```

full scalar 和 zero-rank 会进一步恶化，说明 P12 不是只靠删除 BM25 能修好的，需要 preservation-aware loss 和 group-balanced/worst-group training。

## S62e Counterfactual Feature Stress

本轮继续执行 Phase 3，不训练模型，只对同一个 S31 checkpoint 做 label-invariant feature perturbation。

新增脚本：

```text
scripts/analyze_rankstage_l2_cf_stress.py
scripts/run_rankstage_l2_s62e_cf_stress_gpu0.sh
```

smoke：

```text
RUN_NAME=codex_cf_smoke_20260708T162700Z
MAX_ROWS=8
SCALAR_ABLATION=none
bash scripts/run_rankstage_l2_s62e_cf_stress_gpu0.sh
```

smoke output：

```text
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/codex_cf_smoke_20260708T162700Z
rows: 320 counterfactual row-pairs
elapsed_seconds: 58.35
```

正式 run：

```text
RUN_NAME=ii42-rankstage-l2-s62e-cf-stress-full-scalar_20260708T1640Z
SCALAR_ABLATION=none
bash scripts/run_rankstage_l2_s62e_cf_stress_gpu0.sh
```

output：

```text
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s62e-cf-stress-full-scalar_20260708T1640Z
```

log：

```text
/home/huoju/leask/logs/rankstage_l2_s62e_cf_stress_ii42-rankstage-l2-s62e-cf-stress-full-scalar_20260708T1640Z.log
```

输出文件：

```text
cf_stress_rows.jsonl
cf_stress_summary.json
cf_stress_summary.md
```

结果：

```text
row_pairs: 56544
elapsed_seconds: 105.54
bm25_clip_margin: 0.553022
```

### Overall CF Results

| perturbation | rows | CF ΔNDCG@20 vs baseline | perturbed Δ vs M6E | rank1 demotion change | large-loss change | top1 changed | mean abs score delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25_clip_margin | 14136 | -0.002415 | +0.014641 | +0.003042 | +0.007711 | 0.008630 | 0.055419 |
| bm25_permute_slate | 14136 | +0.000799 | +0.017856 | -0.005518 | -0.001132 | 0.071732 | 0.140112 |
| bm25_permute_source | 14136 | +0.001511 | +0.018567 | +0.002688 | +0.002264 | 0.061474 | 0.134290 |
| rank_permute_slate | 14136 | -0.004716 | +0.012341 | -0.005306 | +0.005518 | 0.086729 | 0.133565 |

解释：

```text
BM25 permutation 没有让 full-scalar baseline 崩溃，整体还小幅改善。
但 permutation 造成 6-7% top1 changed 和约 0.14 mean abs score delta，说明 head 对 BM25 形态明显敏感。
BM25 clipping 反而变差，尤其 large-loss 与 rank1 demotion 上升，说明简单压低 BM25 margin 不是可靠修复。
rank permutation 整体最差，尤其 large-loss 上升；rank feature 仍是稳定 prior 的一部分，不能简单打乱或删除。
```

### Surface CF Results

| perturbation | surface | CF ΔNDCG@20 | perturbed Δ vs M6E | rank1 demotion change | large-loss change | top1 changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bm25_permute_slate | train | -0.006241 | +0.129472 | -0.000400 | -0.000400 | 0.046400 |
| bm25_permute_slate | id_eval | +0.002120 | -0.025257 | -0.010000 | -0.007500 | 0.071250 |
| bm25_permute_slate | domain_transfer | +0.002032 | -0.001234 | -0.011786 | -0.006044 | 0.087942 |
| bm25_permute_slate | strict_ood | +0.001838 | -0.015363 | -0.004177 | -0.001194 | 0.074398 |
| bm25_permute_slate | heldout | +0.003697 | +0.012099 | -0.003600 | +0.006800 | 0.070400 |
| rank_permute_slate | train | -0.011445 | +0.124267 | -0.007600 | -0.007200 | 0.061600 |
| rank_permute_slate | id_eval | +0.004354 | -0.023023 | -0.010000 | -0.011250 | 0.097500 |
| rank_permute_slate | domain_transfer | +0.001078 | -0.002188 | -0.011786 | -0.013297 | 0.099124 |
| rank_permute_slate | strict_ood | -0.002896 | -0.020097 | -0.001392 | +0.006763 | 0.085140 |
| rank_permute_slate | heldout | -0.012216 | -0.003814 | -0.000800 | +0.046000 | 0.095200 |

关键点：

```text
BM25 slate permutation 在 train 上掉分，但在 eval/OOD 上小幅变好。
这支持 BM25 作为 train-useful / OOD-unstable signal 的判断，但不是“BM25 一扰动就全面崩”的单因子故事。

rank permutation 对 train 和 heldout 明显有害，heldout large-loss change +0.046000。
这支持 S60-S62 的结论：rank prior 不能 hard remove；更合理路线是 dropout/monotonic regularization/preservation-aware constraint。
```

### Key Bank CF Results

| perturbation | bank | CF ΔNDCG@20 | perturbed Δ vs M6E | rank1 demotion change | large-loss change | top1 changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bm25_permute_slate | p12_validation_all_local20 | +0.005686 | -0.024072 | -0.017197 | -0.010191 | 0.085350 |
| bm25_permute_slate | p12_test_all_local20 | +0.004521 | -0.034892 | -0.011068 | -0.008464 | 0.078125 |
| bm25_permute_slate | q1_ood_validation_all_local20 | -0.000776 | +0.000848 | +0.004986 | +0.009259 | 0.069088 |
| bm25_permute_slate | q1_ood_test_all_local20 | +0.001078 | +0.000774 | -0.006706 | -0.002981 | 0.077496 |
| rank_permute_slate | p12_validation_all_local20 | +0.002463 | -0.027296 | -0.004459 | -0.002548 | 0.108280 |
| rank_permute_slate | p12_test_all_local20 | +0.001200 | -0.038213 | -0.006510 | -0.010417 | 0.100260 |
| rank_permute_slate | q1_ood_validation_all_local20 | -0.005435 | -0.003810 | +0.004274 | +0.016382 | 0.070513 |
| rank_permute_slate | q1_ood_test_all_local20 | -0.005120 | -0.005425 | -0.003726 | +0.020119 | 0.083458 |

P12 结论：

```text
BM25 slate permutation 能缓解 P12，但 perturbed Δ vs M6E 仍然为负：
  p12_validation: -0.024072
  p12_test: -0.034892

因此 P12 失败不是单靠 BM25 perturb/删除能解决，仍需要 S63/S64 的数据分布和 loss 语义修复。
```

Q1 OOD 结论：

```text
rank permutation 明显伤害 q1_ood validation/test，并增加 large-loss。
Q1 更像 preservation/no-op 依赖 rank prior 的 surface，不能把 rank 当作纯 shortcut。
```

### Positive-Position CF Results

| perturbation | bucket | rows | CF ΔNDCG@20 | Δ first positive rank | top-positive score Δ | demotion change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bm25_permute_slate | positive@0 | 10257 | +0.003589 | -0.031491 | -0.010463 | -0.007215 |
| bm25_permute_slate | positive@1-4 | 1634 | -0.002639 | +0.048960 | -0.025599 | 0.000000 |
| bm25_permute_source | positive@0 | 10257 | +0.001134 | -0.030418 | -0.011594 | +0.003997 |
| bm25_permute_source | positive@1-4 | 1634 | +0.006993 | -0.019584 | +0.001078 | +0.000612 |
| rank_permute_slate | positive@0 | 10257 | -0.001053 | +0.134640 | -0.032080 | -0.008190 |
| rank_permute_slate | positive@1-4 | 1634 | -0.017858 | +0.087515 | +0.034524 | +0.006120 |

判断：

```text
positive-position bucket 是必须进入后续训练/validation 的 axis。
rank permutation 在 positive@1-4 上损失最大，说明 rank signal 对“轻度 rescue / mild reorder”有用。
BM25 permutation 对 positive@0 更像 risk reduction，但对 positive@1-4 会造成正例 rank 变差。
```

## S62f Zero-BM25-Scalar CF Control

为了区分 BM25 依赖来自 transformer scalar，还是来自 base score 融合，补跑同样 CF stress，但 scoring 时设置：

```text
SCALAR_ABLATION=bm25
```

run：

```text
RUN_NAME=ii42-rankstage-l2-s62f-cf-stress-zero-bm25-scalar_20260708T1645Z
SCALAR_ABLATION=bm25
bash scripts/run_rankstage_l2_s62e_cf_stress_gpu0.sh
```

output：

```text
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s62f-cf-stress-zero-bm25-scalar_20260708T1645Z
```

log：

```text
/home/huoju/leask/logs/rankstage_l2_s62e_cf_stress_ii42-rankstage-l2-s62f-cf-stress-zero-bm25-scalar_20260708T1645Z.log
```

结果：

```text
row_pairs: 56544
elapsed_seconds: 104.97
bm25_clip_margin: 0.553022
```

checkpoint metadata：

```text
architecture.base_bm25_weight: 0.0
config.base_bm25_weight: 0.0
```

因此 S31 checkpoint 的 BM25 影响不来自 base score 融合，而是来自 transformer scalar 输入。

### Full vs Zero-BM25-Scalar CF

| setting | perturbation | CF ΔNDCG@20 | perturbed Δ vs M6E | rank1 demotion change | large-loss change | top1 changed | mean abs score delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full scalar | bm25_permute_slate | +0.000799 | +0.017856 | -0.005518 | -0.001132 | 0.071732 | 0.140112 |
| zero BM25 scalar | bm25_permute_slate | +0.000000 | +0.032256 | +0.000000 | +0.000000 | 0.000000 | 0.000000 |
| full scalar | bm25_permute_source | +0.001511 | +0.018567 | +0.002688 | +0.002264 | 0.061474 | 0.134290 |
| zero BM25 scalar | bm25_permute_source | +0.000000 | +0.032256 | +0.000000 | +0.000000 | 0.000000 | 0.000000 |
| full scalar | bm25_clip_margin | -0.002415 | +0.014641 | +0.003042 | +0.007711 | 0.008630 | 0.055419 |
| zero BM25 scalar | bm25_clip_margin | +0.000000 | +0.032256 | +0.000000 | +0.000000 | 0.000000 | 0.000000 |
| full scalar | rank_permute_slate | -0.004716 | +0.012341 | -0.005306 | +0.005518 | 0.086729 | 0.133565 |
| zero BM25 scalar | rank_permute_slate | -0.020737 | +0.011520 | +0.016058 | +0.035724 | 0.106324 | 0.138766 |

判断：

```text
BM25 scalar ablation 后，BM25 permutation/clipping 的输出变化完全消失。
这说明 S31/S60 中 BM25 shortcut 的作用路径就是 scalar channel。
后续训练不需要处理 base BM25 fusion；它已经是 0。

但 rank permutation 在 zero-BM25-scalar 下更伤：
  CF ΔNDCG@20: -0.004716 -> -0.020737
  large-loss change: +0.005518 -> +0.035724
  rank1 demotion change: -0.005306 -> +0.016058

这说明去掉 BM25 后，模型更依赖 rank prior 维持稳定排序。
因此 rank 不能删除；后续应保留 rank prior，但加 preservation-aware / monotonic / dropout 约束，防止它压过 atom relevance。
```

### S62f Key Bank Results

| perturbation | bank | CF ΔNDCG@20 | perturbed Δ vs M6E | rank1 demotion change | large-loss change | top1 changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| rank_permute_slate | heldout_q1_heldout_pplx_candidate_root_h160_clean | -0.052232 | -0.017227 | +0.052400 | +0.103600 | 0.156400 |
| rank_permute_slate | q1_ood_validation_all_local20 | -0.024775 | -0.012252 | +0.029202 | +0.054131 | 0.127493 |
| rank_permute_slate | q1_ood_test_all_local20 | -0.022890 | -0.013652 | +0.027571 | +0.047690 | 0.124441 |
| rank_permute_slate | p12_validation_all_local20 | -0.003358 | -0.009621 | +0.004459 | +0.019745 | 0.082166 |
| rank_permute_slate | p12_test_all_local20 | -0.004565 | -0.011701 | +0.001302 | +0.009766 | 0.083333 |

这进一步定位：

```text
Q1 heldout / q1_ood 是 rank-prior preservation 风险最大的 surface。
P12 的主问题不是 rank perturbation；即便 zero BM25 后 P12 仍为负，但 rank perturbation 只小幅恶化。
P12 更可能需要 positive-position matched sampling、human/weak qrel listwise 和 group-balanced loss。
```

## Phase 4 V0-V6 Validation Pack

本轮继续把 Phase 4 从“统计表”推进为可运行 candidate roots。新增脚本：

```text
scripts/build_rankstage_l2_validation_pack.py
scripts/run_rankstage_l2_vpack_v0_v6.sh
```

构建命令：

```text
RUN_NAME=ii42-rankstage-l2-vpack-v0-v6_20260708T1650Z
bash scripts/run_rankstage_l2_vpack_v0_v6.sh
```

输入 registry：

```text
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s60-rootcause-audit_20260708T1620Z/ood_root_cause_registry.jsonl
```

output：

```text
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-vpack-v0-v6_20260708T1650Z
```

log：

```text
/home/huoju/leask/logs/rankstage_l2_vpack_ii42-rankstage-l2-vpack-v0-v6_20260708T1650Z.log
```

summary：

```text
validation_pack_summary.json
validation_pack_summary.md
validation_pack_selection.jsonl
candidate_roots/V0_id_imitation_holdout
candidate_roots/V1_source_balanced_synthetic_holdout
candidate_roots/V2_positive_position_stratified
candidate_roots/V3_base_teacher_agree_noop
candidate_roots/V4_teacher_base_conflict
candidate_roots/V5_domain_transfer_qrel
candidate_roots/V6_strict_ood_qrel
```

结果：

```text
elapsed_seconds: 69.69
total_size: 399M
candidate_k: 20
pack_row_cap: 400
```

| pack | rows | queries | docs | source roots | missing candidate/query/doc |
| --- | ---: | ---: | ---: | ---: | --- |
| V0_id_imitation_holdout | 400 | 400 | 7887 | 1 | 0/0/0 |
| V1_source_balanced_synthetic_holdout | 400 | 400 | 7860 | 3 | 0/0/0 |
| V2_positive_position_stratified | 365 | 360 | 7112 | 9 | 0/0/0 |
| V3_base_teacher_agree_noop | 400 | 391 | 7087 | 6 | 0/0/0 |
| V4_teacher_base_conflict | 400 | 369 | 6099 | 6 | 0/0/0 |
| V5_domain_transfer_qrel | 226 | 226 | 4203 | 2 | 0/0/0 |
| V6_strict_ood_qrel | 240 | 233 | 4295 | 3 | 0/0/0 |

构建策略：

```text
V0:
  mixed7_holdout_balanced + qwen_pseudo。

V1:
  qwen_pseudo non-train rows，按 source_family cap。

V2:
  non-train rows，按 positive_position_bucket 分桶。

V3:
  non-pseudo rows，base_first_positive_rank=1 且 teacher_first_positive_rank=1。

V4:
  non-pseudo rows，teacher top 与 qrel 不一致，或 base/teacher first positive rank 不一致。

V5:
  domain_transfer + non-pseudo qrel rows。

V6:
  strict_ood + non-pseudo qrel rows。
```

为了避免不同 source root 中 query/doc id 碰撞，生成时给 query/doc id 加了 source-root prefix，并在每个 candidate row 保留：

```text
source_candidate_root
source_row_id
source_query_id
registry_surface
registry_label_source
registry_positive_position_bucket
registry_base_first_positive_rank
registry_teacher_first_positive_rank
```

Load smoke：

```text
load_ood_eval_bank(candidate_root, candidate_k=20, max_rows=0)
```

7 个 pack 全部通过，`short_candidates / missing_query_embedding / missing_doc_embedding / score_length_mismatch / label_length_mismatch` 全为 0。

意义：

```text
后续 checkpoint selection 不需要再临时拼表。
可以直接把 V0-V6 的 candidate roots 接到现有 eval 脚本中。
V3/V4/V5/V6 应作为 promotion gate 的核心 surface，而不是只看旧 ID holdout。
```

## VPack Baseline Eval

为了验证 V0-V6 不只是能 load，还能作为 checkpoint selection surface，补跑 S31 checkpoint 在 VPack 上的标准 evaluator。

新增 wrapper：

```text
scripts/run_rankstage_l2_vpack_eval_gpu0.sh
```

zero-BM25-scalar run：

```text
RUN_NAME=ii42-rankstage-l2-vpack-eval-zero-bm25_20260708T1655Z
SCALAR_ABLATION=bm25
bash scripts/run_rankstage_l2_vpack_eval_gpu0.sh
```

full-scalar run：

```text
RUN_NAME=ii42-rankstage-l2-vpack-eval-full-scalar_20260708T1656Z
SCALAR_ABLATION=none
bash scripts/run_rankstage_l2_vpack_eval_gpu0.sh
```

outputs：

```text
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-vpack-eval-zero-bm25_20260708T1655Z
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-vpack-eval-full-scalar_20260708T1656Z
```

### VPack ΔNDCG@20 vs M6E

| pack | rows | zero BM25 scalar | full scalar | judgment |
| --- | ---: | ---: | ---: | --- |
| V0_id_imitation_holdout | 400 | +0.015718 | +0.010818 | zero BM25 better |
| V1_source_balanced_synthetic_holdout | 400 | +0.008311 | +0.000035 | zero BM25 much better |
| V2_positive_position_stratified | 365 | +0.027246 | +0.031173 | full scalar slightly better |
| V3_base_teacher_agree_noop | 400 | -0.005893 | -0.022533 | both fail no-op; full much worse |
| V4_teacher_base_conflict | 400 | +0.092112 | +0.051445 | zero BM25 much better |
| V5_domain_transfer_qrel | 226 | +0.012621 | +0.000168 | zero BM25 better |
| V6_strict_ood_qrel | 240 | +0.009417 | -0.007414 | zero BM25 positive, full negative |

对应 MRR@20 delta：

| pack | zero BM25 scalar | full scalar |
| --- | ---: | ---: |
| V0 | +0.019534 | +0.012921 |
| V1 | +0.012653 | +0.001982 |
| V2 | +0.033203 | +0.038286 |
| V3 | -0.012292 | -0.035601 |
| V4 | +0.127578 | +0.082642 |
| V5 | +0.013315 | +0.001301 |
| V6 | +0.012093 | -0.009249 |

判断：

```text
VPack 能复现并放大 S60-S62 的结论：
  zero BM25 scalar 是更稳的 baseline。
  full scalar 只在 V2 positive-position-stratified 上略高，
  但在 V3 no-op、V5 domain-transfer、V6 strict-OOD 上明显失败。

V3 no-op monitor 是当前最重要的新 gate：
  zero BM25: -0.005893
  full scalar: -0.022533

这直接量化了 preservation/no-op semantics 缺失。
后续 checkpoint selection 应要求：
  V3 no-op 不低于 S31 zero-BM25 baseline；
  V5/V6 qrel surfaces 不为负；
  V4 conflict/rescue 不能牺牲 V3。
```

## S63/S64 Training Infra Smoke

在进入正式训练矩阵前，先补 S63/S64 需要的训练入口，而不是继续只做 scoring 对照。

改动：

```text
scripts/research_sae_m109_diffsae_aligned_train.py
  CandidateBank 新增：
    label_sources
    positive_position_buckets
    action_semantics
    base_first_positive_rank / teacher_first_positive_rank
    preserve_flags / rescue_flags / teacher_conflict_flags
  loader 会从 candidate row / VPack registry_* 字段读取；
  缺失时从 labels、dense_scores、original position 派生。
  group_indices / summarize_bank 现在输出 label_source、positive_position、action 分组。

scripts/train_rankstage_l2_atom_transformer_reranker.py
  新增 --sampling-policy:
    uniform
    positive_position_balanced
    action_balanced
  新增 --noop-mask-source:
    current
    explicit
    base_teacher
    explicit_or_current
    explicit_or_base_teacher
  新增 --preserve-anchor:
    atom
    base
```

默认值保持旧行为：

```text
sampling_policy=uniform
noop_mask_source=current
preserve_anchor=atom
```

因此历史脚本不传新参数时不改变语义。

新增 smoke wrapper：

```text
scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh
```

smoke command：

```text
RUN_NAME=ii42-rankstage-l2-s63-s64-infra-smoke_20260708T1710Z
FORCE=1
bash scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh
```

记录：

```text
tmux session:
  rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s63-s64-infra-smoke_20260708T1710Z

log:
  /home/huoju/leask/logs/rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s63-s64-infra-smoke_20260708T1710Z.log

host script:
  /home/huoju/leask/logs/rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s63-s64-infra-smoke_20260708T1710Z.host.sh

output:
  /home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s63-s64-infra-smoke_20260708T1710Z
```

smoke 设置：

```text
train_root=V2_positive_position_stratified
eval_root=V3_base_teacher_agree_noop
steps=1
max_train_rows=64
max_eval_rows=64
scalar_ablation=bm25
base_bm25_weight=0.0
sampling_policy=positive_position_balanced
noop_mask_source=explicit_or_base_teacher
preserve_anchor=base
loss_noop_top1_preserve=0.25
loss_noop_delta_l1=0.05
teacher_loss_noop_weight=0.0
```

结果：

```text
elapsed_seconds: 5.77
best_metric ndcg@20 on smoke eval: 0.989655
summary: rankstage_l2_atom_transformer_summary.json
tmux/docker after run: no active session/container
GPU after run: GPU0 9 MiB / 0%, GPU1 1 MiB / 0%
```

关键 summary 字段：

```json
{
  "sampling": {
    "policy": "positive_position_balanced",
    "group_rows": {
      "positive@0": 34,
      "positive@1-4": 9,
      "positive@5-9": 13,
      "positive@10-19": 8
    },
    "weights": {
      "positive@0": 0.3,
      "positive@1-4": 0.25,
      "positive@5-9": 0.2,
      "positive@10-19": 0.15
    }
  },
  "train_summary": {
    "action_semantics_counts": {
      "preserve": 30,
      "rescue": 15,
      "teacher_conflict": 19
    },
    "label_source_counts": {
      "human_qrel": 20,
      "qwen_pseudo": 44
    },
    "preserve_rate": 0.46875,
    "rescue_rate": 0.234375,
    "teacher_conflict_rate": 0.296875
  },
  "eval_summary": {
    "action_semantics_counts": {
      "preserve": 64
    },
    "label_source_counts": {
      "human_qrel": 64
    },
    "positive_position_bucket_counts": {
      "positive@0": 64
    },
    "preserve_rate": 1.0
  },
  "last_losses": {
    "loss": 1.466510,
    "noop_fraction": 0.25,
    "noop_current_fraction": 0.25,
    "noop_base_teacher_fraction": 0.25,
    "noop_explicit_fraction": 0.25,
    "noop_top1_preserve": 0.416402
  }
}
```

判断：

```text
S63/S64 的训练入口已可运行：
  VPack registry metadata 能进入 CandidateBank；
  positive-position balanced sampler 生效；
  explicit/base_teacher noop mask 能参与 loss；
  base anchor preservation loss 能正常反传。

这只是 infra smoke，不是正式 S63/S64 训练结论。
下一步可以启动正式小矩阵，但 promotion 必须用 VPack V3/V5/V6 和旧 OOD surfaces 一起判断。
```

## S63/S64 Pilot After HomeAI Recovery

### HomeAI reboot / invalid parallel attempt

第一次尝试同时启动两条 full-load pilot：

```text
S63a:
  ii42-rankstage-l2-s63a-posmatch-pilot_20260708T1720Z
  GPU0

S64a:
  ii42-rankstage-l2-s64a-preserve-base-pilot_20260708T1720Z
  GPU1
```

homeai 随后死机并重启。恢复后：

```text
tmux sessions: none
docker containers: none
GPU: idle
outputs: no summary/checkpoint files
logs: only startup header / null bytes
```

因此这两条 run **不作为实验结果**，只作为失败/恢复记录。后续改为单 GPU、单 run、`MAX_TRAIN_ROWS=4000` 的 pilot。

### Pilot wrapper

新增：

```text
scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
```

默认设置：

```text
train_root:
  /home/huoju/leask/runs/rankstage-l2-s34-bm25free-balanced-full-v1/data/ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z/candidate_roots/mixed7_train_balanced_full_bm25free

eval_root:
  /home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-vpack-v0-v6_20260708T1650Z/candidate_roots/V3_base_teacher_agree_noop

steps=2000
batch=128
scalar_ablation=bm25
base_bm25_weight=0.0
selection_aggregate=all
```

variants：

```text
s63a:
  sampling_policy=positive_position_balanced
  noop_mask_source=current
  preserve_anchor=atom
  loss_noop_top1_preserve=0
  loss_noop_delta_l1=0
  teacher_loss_noop_weight=1.0

s64a:
  sampling_policy=positive_position_balanced
  noop_mask_source=explicit_or_base_teacher
  preserve_anchor=base
  loss_noop_top1_preserve=0.25
  loss_noop_delta_l1=0.05
  teacher_loss_noop_weight=0.0
```

注意：V3 只作为 eval/no-op monitor，不作为训练数据，避免污染 VPack gate。

### S63a mtr4000 pilot

command：

```text
VARIANT=s63a
RUN_NAME=ii42-rankstage-l2-s63a-posmatch-pilot-mtr4000_20260708T1730Z
GPU_DEVICE=0
MAX_TRAIN_ROWS=4000
FORCE=1
bash scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
```

记录：

```text
session:
  rankstage_l2_s63a_pilot_ii42-rankstage-l2-s63a-posmatch-pilot-mtr4000_20260708T1730Z

log:
  /home/huoju/leask/logs/rankstage_l2_s63a_pilot_ii42-rankstage-l2-s63a-posmatch-pilot-mtr4000_20260708T1730Z.log

host script:
  /home/huoju/leask/logs/rankstage_l2_s63a_pilot_ii42-rankstage-l2-s63a-posmatch-pilot-mtr4000_20260708T1730Z.host.sh

output:
  /home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s63a-posmatch-pilot-mtr4000_20260708T1730Z
```

summary：

```text
elapsed_seconds: 297.47
best_metric: 0.990050
best_step: 0
final step 2000 V3 head_model ndcg@20: 0.945309
final delta vs m6e_atom on V3: -0.044740
```

train/eval distribution：

```text
train kept_rows: 4000
train label_source: qwen_teacher_pseudo 4000
train positive_position: positive@0 2377, @1-4 1102, @5-9 288, @10-19 233
train action: preserve 2377, rescue 1623

eval V3 kept_rows: 400
eval label_source: human_qrel 208, weak_qrel 10, unknown 182
eval positive_position: positive@0 390, @1-4 4, @5-9 4, @10-19 2
eval action: preserve 400
```

V3 eval curve：

| step | head ndcg@20 | delta vs M6E |
| ---: | ---: | ---: |
| 0 | 0.990050 | +0.000000 |
| 250 | 0.886720 | -0.103330 |
| 500 | 0.956591 | -0.033458 |
| 750 | 0.925668 | -0.064382 |
| 1000 | 0.911238 | -0.078811 |
| 1250 | 0.944179 | -0.045870 |
| 1500 | 0.963758 | -0.026291 |
| 1750 | 0.953338 | -0.036711 |
| 2000 | 0.945309 | -0.044740 |

判断：

```text
positive-position matched sampling alone 不能修复 no-op。
训练从 step250 起就破坏 V3 preserve surface，best checkpoint 停在 step0。
```

### S64a mtr4000 pilot

command：

```text
VARIANT=s64a
RUN_NAME=ii42-rankstage-l2-s64a-preserve-base-pilot-mtr4000_20260708T1740Z
GPU_DEVICE=0
MAX_TRAIN_ROWS=4000
FORCE=1
bash scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
```

记录：

```text
session:
  rankstage_l2_s64a_pilot_ii42-rankstage-l2-s64a-preserve-base-pilot-mtr4000_20260708T1740Z

log:
  /home/huoju/leask/logs/rankstage_l2_s64a_pilot_ii42-rankstage-l2-s64a-preserve-base-pilot-mtr4000_20260708T1740Z.log

host script:
  /home/huoju/leask/logs/rankstage_l2_s64a_pilot_ii42-rankstage-l2-s64a-preserve-base-pilot-mtr4000_20260708T1740Z.host.sh

output:
  /home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s64a-preserve-base-pilot-mtr4000_20260708T1740Z
```

summary：

```text
elapsed_seconds: 298.61
best_metric: 0.990050
best_step: 0
final step 2000 V3 head_model ndcg@20: 0.929785
final delta vs m6e_atom on V3: -0.060265
```

V3 eval curve：

| step | head ndcg@20 | delta vs M6E |
| ---: | ---: | ---: |
| 0 | 0.990050 | +0.000000 |
| 250 | 0.895598 | -0.094452 |
| 500 | 0.907615 | -0.082435 |
| 750 | 0.902110 | -0.087940 |
| 1000 | 0.909494 | -0.080556 |
| 1250 | 0.927525 | -0.062525 |
| 1500 | 0.923073 | -0.066977 |
| 1750 | 0.896789 | -0.093261 |
| 2000 | 0.929785 | -0.060265 |

V3 final group：

| group | S63a delta vs M6E | S64a delta vs M6E |
| --- | ---: | ---: |
| all / action:preserve | -0.044740 | -0.060265 |
| label_source:human_qrel | -0.033760 | -0.057571 |
| label_source:unknown | -0.059747 | -0.060570 |
| positive@0 | -0.044942 | -0.059917 |
| positive@1-4 | +0.000000 | -0.184535 |

判断：

```text
s64a 当前 preserve loss 配置没有压住 no-op degradation，反而比 s63a 更差。
base-anchor preserve loss 的系数/语义不够，且 teacher/listwise 目标仍会在 preserve rows 上制造不必要移动。
```

### Step2000 root-cause audit

由于训练脚本的 `summary.test` 会加载 `best_path` 后再测试，而这两条 best 都是 step0，所以额外对 step2000 checkpoint 跑 S60 root-cause audit，避免被 best=step0 掩盖。

同时发现并修复一个记录 bug：

```text
问题：
  --test-root 使用 path.name 作为 key。
  Q1 validation/test 都叫 q1_pplx_gate_dev，会互相覆盖。

修复：
  scripts/train_rankstage_l2_atom_transformer_reranker.py
  test bank name 改为 test{index:02d}_{path.name}
```

同口径 baseline/audit：

```text
S31 baseline:
  RUN_NAME=ii42-rankstage-l2-s31-rootcause-audit-mr1000_20260708T1800Z
  MAX_ROWS=1000
  SCALAR_ABLATION=bm25

S63a step2000:
  RUN_NAME=ii42-rankstage-l2-s63a-step2000-rootcause-audit-mr1000_20260708T1750Z
  head=.../ii42-rankstage-l2-s63a-posmatch-pilot-mtr4000_20260708T1730Z/rankstage_l2_atom_transformer_step2000.pt
  MAX_ROWS=1000
  SCALAR_ABLATION=bm25

S64a step2000:
  RUN_NAME=ii42-rankstage-l2-s64a-step2000-rootcause-audit-mr1000_20260708T1755Z
  head=.../ii42-rankstage-l2-s64a-preserve-base-pilot-mtr4000_20260708T1740Z/rankstage_l2_atom_transformer_step2000.pt
  MAX_ROWS=1000
  SCALAR_ABLATION=bm25
```

outputs：

```text
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s31-rootcause-audit-mr1000_20260708T1800Z
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s63a-step2000-rootcause-audit-mr1000_20260708T1750Z
/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s64a-step2000-rootcause-audit-mr1000_20260708T1755Z
```

overall：

| checkpoint | mean ΔNDCG@20 | negative rows | large loss rows | rank1 demotion rows | rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| S31 zero-BM25 baseline | +0.025708 | 612 | 396 | 177 | 8691 |
| S63a step2000 | -0.022898 | 1703 | 1392 | 810 | 8691 |
| S64a step2000 | -0.028374 | 1923 | 1623 | 901 | 8691 |

key banks：

| bank | S31 zero-BM25 | S63a step2000 | S64a step2000 |
| --- | ---: | ---: | ---: |
| mixed7_train_balanced | +0.133801 | +0.001152 | -0.003025 |
| mixed7_holdout_balanced | +0.027272 | +0.019101 | +0.009201 |
| p12_validation_all_local20 | +0.000147 | -0.045149 | -0.056120 |
| p12_test_all_local20 | -0.003642 | -0.049526 | -0.051272 |
| q1_ood_validation_all_local20 | +0.015667 | -0.012122 | -0.025497 |
| q1_ood_test_all_local20 | +0.010700 | -0.030599 | -0.029433 |
| q1 heldout h160 | +0.042960 | -0.007395 | -0.002666 |
| S20 validation_local20 | -0.002846 | -0.045930 | -0.053593 |
| S20 test_local20 | -0.005434 | -0.046917 | -0.058037 |

gate diagnostic buckets：

| checkpoint | gate_accept=True mean | gate_accept=True large loss | gate_accept=False mean | gate_accept=False large loss |
| --- | ---: | ---: | ---: | ---: |
| S31 zero-BM25 | +0.014151 | 1.97% | -0.025808 | 23.24% |
| S63a step2000 | -0.026791 | 12.92% | -0.076239 | 34.98% |
| S64a step2000 | -0.033514 | 16.15% | -0.068788 | 35.11% |

结论：

```text
S63a/S64a 不只是 V3 no-op 失败，也会污染旧 root-cause audit surfaces。
S63a 把 S31 zero-BM25 的 +0.025708 拉到 -0.022898。
S64a 更差，-0.028374。

gate_accept=True 原本是低风险分布，但两条 pilot 都把它变成负向：
  S31: +0.014151
  S63a: -0.026791
  S64a: -0.033514

这说明当前训练目标本身会把本来稳定的 rows 学坏；
hidden gate 不是主解，单纯 positive-position balanced / 弱 preserve loss 也不是主解。
```

### Updated judgment after S63/S64 pilot

当前根因判断进一步收敛：

```text
1. 问题不是“训练数据里 rescue row 不够”这么简单。
   S63a 增加 positive-position balancing 后，V3/no-op 和旧 OOD surface 都更差。

2. 问题也不是“加一点 base-anchor preserve loss”就能修。
   S64a 的 noop_delta_l1 明显下降，但 rank1/no-op 指标仍更差。

3. 更核心的问题是 action semantics 没有进入 teacher/objective 权重：
   preserve rows 上仍然在学 pseudo/teacher 排序变化；
   train 全是 qwen_teacher_pseudo，而 V3 是 human/weak/unknown preserve；
   teacher KL / rank pairwise / CE 没有按 preserve/rescue/conflict 分治。

4. 下一步不应继续跑同配置的 s64b action_balanced。
   在 loss 语义没修前，换 sampler 很可能只是把错误目标采得更均衡。
```

## S64c Action-Aware Objective Pilot

S63a/S64a 失败后，补了一版 action-aware objective，把 `action_semantics` 真正接入 CE / teacher loss 权重，而不是只接入 sampler 或 no-op mask。

代码改动：

```text
scripts/train_rankstage_l2_atom_transformer_reranker.py
  --action-aware-loss
  --action-preserve-ce-weight / --action-preserve-teacher-weight
  --action-rescue-ce-weight / --action-rescue-teacher-weight
  --action-reorder-ce-weight / --action-reorder-teacher-weight
  --action-conflict-ce-weight / --action-conflict-teacher-weight
  --action-unknown-ce-weight / --action-unknown-teacher-weight

  batch_action_masks(...)
  weighted_masked_loss(...)

scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
  VARIANT=s64c

scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh
  action-aware 参数透传
```

S64c 目标配置：

```text
sampling_policy=positive_position_balanced
noop_mask_source=explicit_or_base_teacher
preserve_anchor=base

loss_multi_ce=0.25
loss_teacher_kl=0.30
loss_teacher_rank_pairwise=0.10
loss_m6e_noharm=0.15
loss_original_noharm=0.08
loss_delta_l1=0.005
loss_noop_top1_preserve=0.50
loss_noop_delta_l1=0.10
teacher_loss_noop_weight=0.0

action weights:
  preserve: CE 0.0, teacher 0.0
  rescue:   CE 1.0, teacher 1.0
  reorder:  CE 0.75, teacher 0.75
  conflict: CE 0.25, teacher 0.0
  unknown:  CE 0.25, teacher 0.25
```

### Infra smoke

```text
RUN_NAME=ii42-rankstage-l2-s64c-action-aware-infra-smoke_20260708T1810Z
session=rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s64c-action-aware-infra-smoke_20260708T1810Z
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s64c-action-aware-infra-smoke_20260708T1810Z
log=/home/huoju/leask/logs/rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s64c-action-aware-infra-smoke_20260708T1810Z.log
```

smoke 通过：

```text
elapsed=5.65s
best_metric=0.989655
best_step=0
loss diagnostics include:
  action_preserve_fraction / action_rescue_fraction / action_conflict_fraction
  action_*_ce_weight / action_*_teacher_weight
```

### Misconfigured S64c run

第一次 mtr4000 pilot 暴露 wrapper 默认值问题：`LOSS_*` fallback 在 `case` 前已经生效，导致 s64c 仍使用旧全局 loss 权重。

```text
RUN_NAME=ii42-rankstage-l2-s64c-action-aware-pilot-mtr4000_20260708T1815Z
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s64c-action-aware-pilot-mtr4000_20260708T1815Z

实际 loss:
  multi_ce=0.35
  teacher_kl=0.35
  teacher_rank_pairwise=0.10
  m6e_noharm=0.10
  original_noharm=0.03
  delta_l1=0.002

action-aware weights 是生效的，但 global loss config 错。
```

这条 run 只能作为 misconfig 记录，不作为正式 S64c 结论：

| step | V3 head NDCG@20 | delta vs M6E |
| ---: | ---: | ---: |
| 0 | 0.990050 | +0.000000 |
| 250 | 0.867438 | -0.122612 |
| 500 | 0.903744 | -0.086305 |
| 1000 | 0.873712 | -0.116338 |
| 1500 | 0.874861 | -0.115189 |
| 2000 | 0.870818 | -0.119232 |

修复：

```text
scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh

LOSS_* 初始设为空；
s64c case 内设置目标默认值；
case 后再应用 common fallback。
```

### Corrected S64c mtr4000 pilot

```text
RUN_NAME=ii42-rankstage-l2-s64c-action-aware-fixloss-pilot-mtr4000_20260708T1825Z
session=rankstage_l2_s64c_pilot_ii42-rankstage-l2-s64c-action-aware-fixloss-pilot-mtr4000_20260708T1825Z
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s64c-action-aware-fixloss-pilot-mtr4000_20260708T1825Z
log=/home/huoju/leask/logs/rankstage_l2_s64c_pilot_ii42-rankstage-l2-s64c-action-aware-fixloss-pilot-mtr4000_20260708T1825Z.log
elapsed=300.53s
```

配置已确认是修正后的目标权重：

```text
multi_ce=0.25
teacher_kl=0.30
teacher_rank_pairwise=0.10
m6e_noharm=0.15
original_noharm=0.08
delta_l1=0.005
noop_top1_preserve=0.50
noop_delta_l1=0.10
teacher_loss_noop_weight=0.0
```

V3 curve：

| step | V3 head NDCG@20 | delta vs M6E | loss | preserve frac | rescue frac |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.990050 | +0.000000 | n/a | n/a | n/a |
| 250 | 0.905745 | -0.084304 | 0.514015 | 0.328125 | 0.671875 |
| 500 | 0.922020 | -0.068030 | 0.327840 | 0.414062 | 0.585938 |
| 750 | 0.885569 | -0.104480 | 0.317244 | 0.359375 | 0.640625 |
| 1000 | 0.877570 | -0.112480 | 0.286705 | 0.273438 | 0.726562 |
| 1250 | 0.892023 | -0.098027 | 0.274955 | 0.359375 | 0.640625 |
| 1500 | 0.896013 | -0.094036 | 0.278679 | 0.296875 | 0.703125 |
| 1750 | 0.853771 | -0.136278 | 0.265320 | 0.343750 | 0.656250 |
| 2000 | 0.894080 | -0.095970 | 0.254821 | 0.273438 | 0.726562 |

summary caveat：

```text
summary.best_metric=0.9900496602058411
summary.best_event.step=0
summary.best_path=.../rankstage_l2_atom_transformer_best.pt

summary.test 会加载 best_path，因此 final test 包里 head_model == m6e_atom。
不能用 summary.test 代表训练后的 S64c；训练退化必须看 events.jsonl 的 step 曲线。
```

结论：

```text
corrected S64c 仍然失败。

即使 preserve rows 关闭 CE/teacher，rescue-heavy batches 仍把模型整体拉离 M6E/base：
  final V3 delta = -0.095970
  best checkpoint = step0

这说明问题不只是“action 权重没有接上”。
更可能的剩余根因：
  1. 训练集仍几乎是 qwen_teacher_pseudo，缺少 human/weak/qrel preserve rows；
  2. rescue 目标仍会通过 shared head 参数污染 preserve/OOD rows；
  3. checkpoint selection 仍不能接受任何会让 V3 preserve 退化的 step；
  4. 需要 worst-group / no-harm-constrained optimization，而不是继续单一 loss weighted sum。

因此不跑 S64c step2000 root-cause audit：
  V3 final 已明显劣于 S63a/S64a；
  audit 只会确认污染面，不能改变 promotion 结论。
```

## S65 Group-Balanced / Worst-Group Selection

S64c 证明 loss-only action weighting 仍会退化后，补 S65 的最小基础设施：不再让 best checkpoint 只看 `eval all`，而是能按 metadata group 的 worst no-harm delta 做 selection；同时补静态 group-balanced sampler。

代码改动：

```text
scripts/train_rankstage_l2_atom_transformer_reranker.py
  --sampling-policy group_balanced
  --sampling-group-balanced-fields
    default: source_family,label_source,positive_position,action

  --selection-aggregate group_min
  --selection-aggregate worst_group_delta
  --selection-group-prefixes
  --selection-baseline-label

  event diagnostics:
    selection_group_values
    selection_worst_group
    selection_baseline_label

scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
  VARIANT=s65a

scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh
  selection/group-balanced 参数透传
```

S65a 默认配置：

```text
sampling_policy=group_balanced
sampling_group_fields=source_family,label_source,positive_position,action

selection_aggregate=worst_group_delta
selection_group_prefixes=action:,positive_position:,family:,label_source:
selection_baseline_label=m6e_atom
selection_min_group_rows=20

loss/action-aware config 沿用 corrected S64c。
```

### S65 infra smoke

```text
RUN_NAME=ii42-rankstage-l2-s65a-worstgroup-infra-smoke_20260708T1915Z
session=rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s65a-worstgroup-infra-smoke_20260708T1915Z
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s65a-worstgroup-infra-smoke_20260708T1915Z
log=/home/huoju/leask/logs/rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s65a-worstgroup-infra-smoke_20260708T1915Z.log
```

smoke 通过：

```text
selection_aggregate=worst_group_delta
selection_group_count=5
selection_metric=0.0
selection_group_values:
  action:preserve = 0.0
  positive_position:positive@0 = 0.0
  family:* = 0.0

sampling.policy=group_balanced
sampling.fields=[source_family, label_source, positive_position, action]
```

### S65a 500-step pilot

```text
RUN_NAME=ii42-rankstage-l2-s65a-worstgroup-pilot-mtr4000-step500_20260708T1825Z
session=rankstage_l2_s65a_pilot_ii42-rankstage-l2-s65a-worstgroup-pilot-mtr4000-step500_20260708T1825Z
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s65a-worstgroup-pilot-mtr4000-step500_20260708T1825Z
log=/home/huoju/leask/logs/rankstage_l2_s65a_pilot_ii42-rankstage-l2-s65a-worstgroup-pilot-mtr4000-step500_20260708T1825Z.log
elapsed=227.87s
```

V3 / worst-group curve：

| step | selection metric | worst group | V3 head NDCG@20 | V3 delta vs M6E | loss |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | +0.000000 | family:rankstage_l2_s25b_p12_test_all | 0.990050 | +0.000000 | n/a |
| 100 | -0.243251 | family:q1_text_candidate:beir_qa_fact:hotpotqa | 0.837740 | -0.152310 | 0.707373 |
| 200 | -0.170049 | family:q1_text_candidate:beir_qa_fact:hotpotqa | 0.869896 | -0.120154 | 0.453950 |
| 300 | -0.127807 | family:rankstage_l2_s25b_q1_ood_test_all | 0.895757 | -0.094292 | 0.426454 |
| 400 | -0.134093 | family:rankstage_l2_s25b_p12_validation_all | 0.881619 | -0.108431 | 0.348073 |
| 500 | -0.130524 | family:rankstage_l2_s25b_q1_ood_test_all | 0.891543 | -0.098506 | 0.377181 |

Step500 worst groups：

```text
family:rankstage_l2_s25b_q1_ood_test_all       -0.130524
label_source:human_qrel                        -0.121774
family:rankstage_l2_s25b_q1_ood_validation_all -0.118931
family:q1_text_candidate:beir_qa_fact:hotpotqa -0.117572
family:rankstage_l2_s25b_p12_validation_all    -0.102768
action:preserve                                -0.098506
positive_position:positive@0                   -0.099572
```

summary：

```text
best_metric=0.0
best_event.step=0
best_path=.../rankstage_l2_atom_transformer_best.pt
saved step checkpoints: 100, 500
sampling_groups=26

summary.test 仍加载 best_path，因此各 test root 的 head_model == m6e_atom。
```

结论：

```text
S65 selection gate 成功：
  所有训练后的 checkpoint worst_group_delta 都是负数；
  best 没有越过 step0；
  坏 checkpoint 没有被 promote。

S65 训练目标仍失败：
  group_balanced + S64c objective 在 100 step 就把 V3 拉到 -0.152310；
  500 step 仍是 -0.098506；
  最差 group 明确落在 q1_ood / p12 / human_qrel / preserve。

这说明 S65 当前只解决“不要选坏 checkpoint”，还没有解决“如何学出好 checkpoint”。
不建议把当前 S65a 放大到 2000/full；下一步必须先修训练数据语义和目标约束。
```

## Phase 5 Semantic Train Mix Builder

S63/S64/S64c/S65 都显示：只改 sampler / loss / checkpoint selection，不能解决训练后 checkpoint 立刻污染 V3/p12/q1/human_qrel/preserve 的问题。
因此本轮先补训练数据语义修复的最小基础设施：构造非 VPack train root，把 human/weak/qrel preserve rows 加回训练混合，避免训练集继续几乎全是 `qwen_teacher_pseudo`。

新增脚本：

```text
scripts/build_rankstage_l2_semantic_train_mix.py
scripts/run_rankstage_l2_s66_semantic_mix_build.sh
```

输入 roots：

```text
q1_train:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_train_pplx_candidate_root_h160_clean

p15_train:
  /home/huoju/leask/runs/rankstage-l2-s26-full-data-v1/ii42-rankstage-l2-s26a-clean-id-full-data-conservative_20260707T044042Z/candidate_roots/p15_train_all_local20

pseudo_train:
  /home/huoju/leask/runs/rankstage-l2-s34-bm25free-balanced-full-v1/data/ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z/candidate_roots/mixed7_train_balanced_full_bm25free
```

builder 会输出标准 candidate root：

```text
candidate_rows.jsonl
queries.jsonl
documents.jsonl
semantic_train_mix_summary.json
```

并写入/规范化训练语义字段：

```text
label_source
positive_position_bucket
action_semantics
row_weight
semantic_train_slice
source_candidate_root / source_row_id / source_query_id
```

### Semantic mix smoke

小 cap smoke：

```text
RUN_NAME=ii42-rankstage-l2-s66-semantic-mix-smoke_20260708T1935Z
session=rankstage_l2_s66_semantic_mix_ii42-rankstage-l2-s66-semantic-mix-smoke_20260708T1935Z
output_root=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-smoke_20260708T1935Z/candidate_roots/semantic_train_mix
log=/home/huoju/leask/logs/rankstage_l2_s66_semantic_mix_ii42-rankstage-l2-s66-semantic-mix-smoke_20260708T1935Z.log
```

结果：

```text
candidate_rows=280
queries=279
documents=5377
missing.queries=0
missing.documents=0
missing.short_candidates=0

selected slices:
  q1_human_preserve=40
  q1_weak_preserve=40
  q1_human_rescue=0
  p15_qrel_preserve=40
  p15_qrel_rescue=40
  p15_qrel_reorder=40
  pseudo_preserve=40
  pseudo_rescue=40
```

分布：

```text
action_semantics:
  preserve=160
  rescue=80
  reorder_within_topk=40

label_source:
  human_qrel=40
  weak_qrel=40
  qrel_train=120
  qwen_teacher_pseudo=80

positive_position_bucket:
  positive@0=164
  positive@1-4=82
  positive@5-9=19
  positive@10-19=15
```

注意：

```text
q1_human_rescue available=0。
Q1 embedded train root 当前主要提供 human/weak preserve；
rescue/reorder 主要来自 P15/qrel_train 与 pseudo_train。
```

### Semantic mix load/train smoke

用上面 smoke root 做 1 step docker load/train smoke：

```text
RUN_NAME=ii42-rankstage-l2-s66-semantic-mix-load-smoke_20260708T1945Z
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-smoke_20260708T1935Z/candidate_roots/semantic_train_mix
session=rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s66-semantic-mix-load-smoke_20260708T1945Z
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-load-smoke_20260708T1945Z
log=/home/huoju/leask/logs/rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s66-semantic-mix-load-smoke_20260708T1945Z.log
```

结果：

```text
elapsed=5.86s
best_metric=0.0
best_step=0

train_summary.max_train_rows=128
train_summary.kept_rows=128

label_source_counts:
  human_qrel=20
  qrel_train=52
  qwen_teacher_pseudo=36
  weak_qrel=20

action_semantics_counts:
  preserve=76
  rescue=36
  reorder_within_topk=16

positive_position_bucket_counts:
  positive@0=76
  positive@1-4=35
  positive@5-9=9
  positive@10-19=8

row_weight:
  min=0.75
  mean=1.109375
  max=1.25
```

结论：

```text
语义 train mix builder 通过结构 smoke 和 load/train smoke。
它已经解决“训练入口只能看到全 pseudo”的基础问题，但还没有证明训练会变好。
下一步必须先构建 full semantic train mix，再用 S65 worst_group_delta selection 跑短步 pilot。
```

### Full semantic mix build

full cap build：

```text
RUN_NAME=ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z
session=rankstage_l2_s66_semantic_mix_ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z
output_root=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
log=/home/huoju/leask/logs/rankstage_l2_s66_semantic_mix_ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z.log
elapsed=98s
```

结果：

```text
candidate_rows=9600
queries=9268
documents=132322
missing.queries=0
missing.documents=0
missing.short_candidates=0

selected slices:
  q1_human_preserve=1800 / cap 1800
  q1_weak_preserve=600 / cap 600
  q1_human_rescue=0 / cap 800
  p15_qrel_preserve=2000 / cap 2000
  p15_qrel_rescue=1000 / cap 1000
  p15_qrel_reorder=500 / cap 500
  pseudo_preserve=1200 / cap 1200
  pseudo_rescue=2500 / cap 2500
```

full mix 分布：

```text
action_semantics:
  preserve=5600
  rescue=3500
  reorder_within_topk=500

label_source:
  human_qrel=1800
  weak_qrel=600
  qrel_train=3500
  qwen_teacher_pseudo=3700

positive_position_bucket:
  positive@0=5651
  positive@1-4=2721
  positive@5-9=656
  positive@10-19=572
```

### Full semantic mix load smoke

```text
RUN_NAME=ii42-rankstage-l2-s66-semantic-mix-full-load-smoke_20260708T184823Z
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
session=rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s66-semantic-mix-full-load-smoke_20260708T184823Z
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full-load-smoke_20260708T184823Z
log=/home/huoju/leask/logs/rankstage_l2_s63_s64_infra_smoke_ii42-rankstage-l2-s66-semantic-mix-full-load-smoke_20260708T184823Z.log
elapsed=32.07s
```

结果：

```text
kept_rows=128
dropped_rows=0 for missing embeddings / no positive / truncation / score mismatch
best_metric=0.0
best_step=0

label_source_counts:
  human_qrel=20
  qrel_train=44
  qwen_teacher_pseudo=52
  weak_qrel=12

action_semantics_counts:
  preserve=79
  rescue=44
  reorder_within_topk=5

positive_position_bucket_counts:
  positive@0=79
  positive@1-4=33
  positive@5-9=9
  positive@10-19=7
```

### S66b semantic-mix + S65 selection pilot

用 full semantic mix 作为 train root，沿用 S65a worst-group selection 和 corrected S64c action-aware objective，做 mtr4000 step500 pilot：

```text
RUN_NAME=ii42-rankstage-l2-s66b-semantic-mix-s65select-pilot-mtr4000-step500_20260708T185023Z
VARIANT=s65a
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
session=rankstage_l2_s65a_pilot_ii42-rankstage-l2-s66b-semantic-mix-s65select-pilot-mtr4000-step500_20260708T185023Z
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66b-semantic-mix-s65select-pilot-mtr4000-step500_20260708T185023Z
log=/home/huoju/leask/logs/rankstage_l2_s65a_pilot_ii42-rankstage-l2-s66b-semantic-mix-s65select-pilot-mtr4000-step500_20260708T185023Z.log
elapsed=206.33s
```

train summary：

```text
kept_rows=4000
dropped_rows=0

label_source_counts:
  human_qrel=735
  weak_qrel=243
  qrel_train=1445
  qwen_teacher_pseudo=1577

action_semantics_counts:
  preserve=2312
  rescue=1475
  reorder_within_topk=213

positive_position_bucket_counts:
  positive@0=2332
  positive@1-4=1136
  positive@5-9=277
  positive@10-19=255
```

V3 / worst-group curve：

| step | selection metric | worst group | V3 head NDCG@20 | V3 delta vs M6E | loss |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | +0.000000 | family:rankstage_l2_s25b_p12_test_all | 0.990050 | +0.000000 | n/a |
| 100 | -0.081435 | family:rankstage_l2_s25b_p12_validation_all | 0.959233 | -0.030817 | 0.991706 |
| 200 | -0.065396 | family:rankstage_l2_s25b_p12_validation_all | 0.960563 | -0.029486 | 0.561221 |
| 300 | -0.047324 | family:rankstage_l2_s25b_p12_test_all | 0.968105 | -0.021945 | 0.451477 |
| 400 | -0.073557 | family:rankstage_l2_s25b_p12_validation_all | 0.952808 | -0.037242 | 0.389610 |
| 500 | -0.056954 | family:rankstage_l2_s25b_p12_test_all | 0.956473 | -0.033577 | 0.374299 |

Step300 worst groups：

```text
family:rankstage_l2_s25b_p12_test_all        -0.047324
label_source:unknown                         -0.038902
family:rankstage_l2_s25b_p12_validation_all  -0.035024
positive_position:positive@0                 -0.022507
action:preserve                              -0.021945
family:q1_text_candidate:beir_qa_fact:fever  -0.014763
label_source:human_qrel                      -0.008162
family:rankstage_l2_s25b_q1_ood_test_all     -0.008023
```

结论：

```text
semantic train mix 明显缓解了训练污染：
  S65a old step500 V3 delta = -0.098506
  S66b semantic mix step500 V3 delta = -0.033577
  S66b best trained step300 V3 delta = -0.021945

但它仍未闭环：
  best_metric 仍是 0.0；
  best checkpoint 仍是 step0；
  worst group 仍集中在 p12_validation/test、label_source unknown、positive@0/preserve。

因此 full semantic mix accepted as useful data repair direction，
但 S66b 训练结果 rejected for promotion。
下一步不应直接放大 step2000/full，而应继续补 qrel/listwise no-harm 与 hard constrained selection/objective。
```

### S66c/S66d qrel pairwise objective pilots

S66b 后补了一个默认关闭的新 objective 项，用已有 Stage-B `hard_negative_pairwise_loss` 把 binary qrel positives 推到 hard negatives 之上：

```text
scripts/train_rankstage_l2_atom_transformer_reranker.py
  --loss-qrel-pairwise
  --qrel-pairwise-top-negatives

scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh
  LOSS_QREL_PAIRWISE
  QREL_PAIRWISE_TOP_NEGATIVES
```

默认 `LOSS_QREL_PAIRWISE=0.0`，历史配置行为不变。

infra smoke：

```text
RUN_NAME=ii42-rankstage-l2-s66c-qrel-pairwise-infra-smoke_20260708T185946Z
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
LOSS_QREL_PAIRWISE=0.20
elapsed=32.22s
loss_qrel_pairwise=0.455060
best_metric=0.0
best_step=0
```

S66c high-weight pilot：

```text
RUN_NAME=ii42-rankstage-l2-s66c-qrel-pairwise-pilot-mtr4000-step500_20260708T190109Z
LOSS_QREL_PAIRWISE=0.20
elapsed=209.06s
```

| step | selection metric | worst group | V3 delta vs M6E | qrel pairwise loss |
| ---: | ---: | --- | ---: | ---: |
| 0 | +0.000000 | family:rankstage_l2_s25b_p12_test_all | +0.000000 | n/a |
| 100 | -0.084727 | family:rankstage_l2_s25b_p12_validation_all | -0.034570 | 0.364887 |
| 200 | -0.072471 | family:rankstage_l2_s25b_p12_validation_all | -0.029546 | 0.209950 |
| 300 | -0.061688 | family:rankstage_l2_s25b_p12_test_all | -0.030468 | 0.156618 |
| 400 | -0.077742 | family:rankstage_l2_s25b_p12_validation_all | -0.040639 | 0.148391 |
| 500 | -0.088880 | family:rankstage_l2_s25b_p12_validation_all | -0.049507 | 0.126033 |

S66d low-weight pilot：

```text
RUN_NAME=ii42-rankstage-l2-s66d-qrel-pairwise005-pilot-mtr4000-step300_20260708T190552Z
LOSS_QREL_PAIRWISE=0.05
elapsed=195.81s
```

| step | selection metric | worst group | V3 delta vs M6E | qrel pairwise loss |
| ---: | ---: | --- | ---: | ---: |
| 0 | +0.000000 | family:rankstage_l2_s25b_p12_test_all | +0.000000 | n/a |
| 100 | -0.081336 | family:rankstage_l2_s25b_p12_validation_all | -0.032896 | 0.373640 |
| 200 | -0.083569 | family:rankstage_l2_s25b_p12_validation_all | -0.034739 | 0.205652 |
| 300 | -0.049695 | family:rankstage_l2_s25b_p12_test_all | -0.024333 | 0.165912 |

结论：

```text
通用 binary qrel hard-negative pairwise 没有闭环，且 high weight 明显更差：
  S66b step300 V3 delta = -0.021945
  S66c qrel_pairwise=0.20 step300 = -0.030468, step500 = -0.049507
  S66d qrel_pairwise=0.05 step300 = -0.024333

这说明缺口不是“再加一个全局 qrel positives > negatives pairwise”。
更可能的问题是 teacher/rescue 目标仍通过 shared head 污染 p12/unknown/preserve surface；
generic qrel pairwise 反而会和当前 CE/teacher/noharm 目标竞争。

因此 qrel-pairwise objective rejected for promotion。
下一步应避免继续调它的权重，改做更局部的约束：
  p12/unknown/preserve no-regression guard；
  teacher KL 只在 qrel-compatible rescue rows 生效；
  或把 preserve/no-op 约束提升为 projected / constrained update，而不是额外 weighted loss。
```

### S66e/S66f qrel-compatible teacher objectives

S66c/S66d 说明 generic qrel pairwise 不够，于是继续把问题收窄到 teacher loss 本身：`action=rescue` 只表示 teacher 的某个 qrel positive rank 优于 base，不保证 teacher top1 是 qrel positive。full KL/rank 仍可能把 non-qrel teacher top 推上去。

新增默认关闭参数：

```text
scripts/train_rankstage_l2_atom_transformer_reranker.py
  --loss-teacher-positive-ce
  --teacher-positive-ce-k
  --teacher-positive-ce-temperature
  --teacher-loss-qrel-compatible-only

scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh
  LOSS_TEACHER_POSITIVE_CE
  TEACHER_POSITIVE_CE_K
  TEACHER_POSITIVE_CE_TEMPERATURE
  TEACHER_LOSS_QREL_COMPATIBLE_ONLY
```

`teacher_positive_ce` 复用 Stage-B 的 `teacher_positive_ce_loss`，只把 teacher 选出的 qrel positives 作为正例，不把 non-qrel teacher top-k 当正例。默认权重为 0，历史行为不变。

infra smoke：

```text
RUN_NAME=ii42-rankstage-l2-s66e-teacher-positive-ce-infra-smoke_20260708T192747Z
LOSS_TEACHER_KL=0.0
LOSS_TEACHER_POSITIVE_CE=0.30
LOSS_TEACHER_RANK_PAIRWISE=0.0
TEACHER_LOSS_QREL_COMPATIBLE_ONLY=1
elapsed=32.00s
loss_teacher_positive_ce=3.133549
teacher_loss_active_fraction=0.9375
```

因为 `teacher_positive_ce` raw loss 明显大于旧 KL/rank，正式 pilot 用 0.10 权重而不是 0.30。

S66e teacher-positive CE pilot：

```text
RUN_NAME=ii42-rankstage-l2-s66e-teacher-positive-ce010-pilot-mtr4000-step300_20260708T192912Z
LOSS_TEACHER_KL=0.0
LOSS_TEACHER_POSITIVE_CE=0.10
LOSS_TEACHER_RANK_PAIRWISE=0.0
TEACHER_LOSS_QREL_COMPATIBLE_ONLY=1
elapsed=194.62s
```

| step | selection metric | worst group | V3 delta vs M6E | teacher positive CE | teacher active |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | +0.000000 | family:rankstage_l2_s25b_p12_test_all | +0.000000 | n/a | n/a |
| 100 | -0.046111 | family:rankstage_l2_s25b_p12_validation_all | -0.013214 | 1.797899 | 0.945312 |
| 200 | -0.095334 | family:rankstage_l2_s25b_p12_validation_all | -0.041038 | 0.573607 | 0.929688 |
| 300 | -0.073775 | family:rankstage_l2_s25b_p12_validation_all | -0.026092 | 0.270554 | 0.914062 |

S66f qrel-compatible mask only：

```text
RUN_NAME=ii42-rankstage-l2-s66f-teacher-qrelmask-pilot-mtr4000-step300_20260708T193356Z
LOSS_TEACHER_KL=0.30
LOSS_TEACHER_POSITIVE_CE=0.0
LOSS_TEACHER_RANK_PAIRWISE=0.10
TEACHER_LOSS_QREL_COMPATIBLE_ONLY=1
elapsed=196.18s
```

| step | selection metric | worst group | V3 delta vs M6E | teacher active |
| ---: | ---: | --- | ---: | ---: |
| 0 | +0.000000 | family:rankstage_l2_s25b_p12_test_all | +0.000000 | n/a |
| 100 | -0.084526 | family:rankstage_l2_s25b_p12_validation_all | -0.034665 | 0.945312 |
| 200 | -0.072818 | family:rankstage_l2_s25b_p12_validation_all | -0.035499 | 0.929688 |
| 300 | -0.067101 | family:rankstage_l2_s25b_p12_validation_all | -0.032276 | 0.914062 |

结论：

```text
teacher-positive CE 和 qrel-compatible teacher mask 均未超过 S66b：
  S66b step300 V3 delta = -0.021945
  S66e teacher-positive CE step300 = -0.026092
  S66f qrel-mask KL/rank step300 = -0.032276

S66e step100 曾到 -0.013214，但后续快速污染 p12_validation，且 best 仍是 step0。
teacher active fraction 仍约 91-95%，说明 full semantic mix 中绝大部分训练 rows 的 teacher top1 已是 qrel positive；
仅屏蔽 teacher top1 非 qrel 行不足以改变失效路径。

因此 teacher-positive CE / qrel-compatible mask rejected for promotion。
剩余问题更像 shared-head update 对 p12/unknown/preserve 的无约束污染，
而不是 teacher target 中少量 non-qrel top1 的局部错误。
```

### S67 multi-eval clean promotion gate

S66e/S66f 后不再继续加 weighted loss，而是先把 promotion gate 从单一 V3 eval_root 扩成多 eval-root hard guard。训练脚本新增默认关闭的 repeat arg：

```text
--selection-eval-root PATH
```

语义：

```text
无 selection-eval-root：
  保持旧行为，selection_metric 只来自 eval_root。

有 selection-eval-root：
  对 eval_root + all selection-eval-root 分别计算 selection_metric_details；
  最终 selection_metric = min(all bank metrics)；
  event 记录 selection_eval.bank_metrics / bank_worst_groups / bank_group_counts；
  selection_group_values 用 bank:group 前缀展开，便于定位哪个 root/group 触发退化。
```

本地与远端验证：

```text
local:
  env PYTHONPYCACHEPREFIX=/tmp/ii42_pycache python3 -m py_compile \
    scripts/train_rankstage_l2_atom_transformer_reranker.py \
    scripts/build_rankstage_l2_semantic_train_mix.py
  bash -n scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
  bash -n scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh
  git diff --check -- scripts/train_rankstage_l2_atom_transformer_reranker.py \
    scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh \
    scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh

remote:
  py_compile train script passed
  bash -n pilot wrapper passed
  bash -n infra smoke wrapper passed
```

S67 infra smoke：

```text
RUN_NAME=ii42-rankstage-l2-s67-multieval-infra-smoke_20260708T000000Z
SESSION=rankstage_l2_s67_multieval_infra_smoke_20260708T000000Z
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
MAX_TRAIN_ROWS=128
MAX_EVAL_ROWS=128
TRAIN_STEPS=1
SELECTION_AGGREGATE=worst_group_delta
SELECTION_MIN_GROUP_ROWS=1
SELECTION_EVAL_ROOTS=V5,V6,Q1_validation,Q1_test
log=/home/huoju/leask/logs/rankstage_l2_s67_multieval_infra_smoke_20260708T000000Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s67-multieval-infra-smoke_20260708T000000Z
```

Smoke 结果：

```text
events.jsonl lines = 2
summary written
selection_eval present
step1 selection_metric = 0.000000
selection_group_count = 60
selection banks:
  eval
  selection00_V5_domain_transfer_qrel
  selection01_V6_strict_ood_qrel
  selection02_q1_pplx_gate_dev
  selection03_q1_pplx_gate_dev
```

S67 pilot：

```text
RUN_NAME=ii42-rankstage-l2-s67-multieval-s65select-pilot-mtr4000-step300_20260708T195108Z
SESSION=rankstage_l2_s67_multieval_s65select_pilot_mtr4000_step300_20260708T195108Z
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
VARIANT=s65a
MAX_TRAIN_ROWS=4000
MAX_EVAL_ROWS=0
TRAIN_STEPS=300
EVAL_EVERY=100
SAVE_STEPS=100,200,300
SELECTION_EVAL_ROOTS=V5,V6,Q1_validation,Q1_test
log=/home/huoju/leask/logs/rankstage_l2_s67_multieval_s65select_pilot_mtr4000_step300_20260708T195108Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s67-multieval-s65select-pilot-mtr4000-step300_20260708T195108Z
```

S67 pilot selection curve：

| step | min bank metric | worst group | V3/eval | V5 | V6 | Q1 val | Q1 test |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | +0.000000 | eval:family:rankstage_l2_s25b_p12_test_all | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| 100 | -0.081435 | eval:family:rankstage_l2_s25b_p12_validation_all | -0.081435 | -0.063756 | -0.050686 | -0.019031 | -0.008635 |
| 200 | -0.065396 | eval:family:rankstage_l2_s25b_p12_validation_all | -0.065396 | -0.054627 | -0.024885 | -0.003839 | -0.036419 |
| 300 | -0.047324 | eval:family:rankstage_l2_s25b_p12_test_all | -0.047324 | -0.030583 | -0.012694 | -0.016063 | -0.036679 |

S67 pilot per-bank worst groups：

| step | eval | V5 | V6 | Q1 val | Q1 test |
| ---: | --- | --- | --- | --- | --- |
| 0 | p12_test_all | p12_validation_all | q1_ood_validation_all | beir_qa_fact:fever | beir_qa_fact:fever |
| 100 | p12_validation_all | p12_validation_all | p12_test_all | c6_continuity:quora | c6_continuity:quora |
| 200 | p12_validation_all | p12_validation_all | label_source:unknown | c6_continuity:quora | c6_continuity:quora |
| 300 | p12_test_all | p12_validation_all | action:preserve | c6_continuity:quora | c6_continuity:quora |

结论：

```text
S67 promotion gate accepted:
  多 root selection infra 正常；
  event/summary 能清楚记录每个 root 的 bank metric 和 worst group；
  best checkpoint 仍为 step0，避免 promote 训练污染 checkpoint。

S67 training result rejected:
  S67 没有改变训练 objective，所以曲线与 S66b 的 V3 selection 部分一致；
  V3/p12 仍是全局最差 root；
  V5/V6/Q1 也出现负 delta，只是没有超过 V3/p12；
  这确认 root cause 不是缺少一个 promotion gate，而是训练更新仍会污染 p12/unknown/preserve rows。

下一步不再补 selection infra；
下一步应把 no-harm 从 weighted loss 提升为 hard constrained objective / rollback-style update guard。
```

### S68 rollback-on-selection-regression guard

S67 证明多 root promotion gate 能挡住坏 checkpoint，但训练过程本身仍会持续污染 p12/unknown/preserve rows。S68 先实现一个最小 rollback guard：每次 eval 后，如果多 root selection metric 低于上一 accepted state，就恢复 head 和 optimizer 到上一 accepted state，并记录 rollback event。

训练脚本新增默认关闭参数：

```text
--rollback-on-selection-regression
--rollback-min-delta FLOAT
```

语义：

```text
initial eval:
  accepted_metric = step0 selection_metric
  accepted_state = step0 head + optimizer

each eval step:
  if selection_metric < accepted_metric + rollback_min_delta:
    restore accepted_state
    emit event=rollback
  else:
    accept current head + optimizer

summary:
  rollback.enabled / min_delta / count / accepted_step / accepted_metric
```

注意：

```text
save-checkpoint-steps 仍保存 eval 当时的诊断 checkpoint。
如果该 step 随后触发 rollback，则对应 step checkpoint 是 rejected state；
promotion 只能使用 best_path 和 rollback summary。
```

本地与远端验证：

```text
local:
  env PYTHONPYCACHEPREFIX=/tmp/ii42_pycache python3 -m py_compile \
    scripts/train_rankstage_l2_atom_transformer_reranker.py \
    scripts/build_rankstage_l2_semantic_train_mix.py
  bash -n scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
  bash -n scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh
  git diff --check -- scripts/train_rankstage_l2_atom_transformer_reranker.py \
    scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh \
    scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh

remote:
  py_compile train script passed
  bash -n pilot wrapper passed
  bash -n infra smoke wrapper passed
```

S68 rollback infra smoke：

```text
RUN_NAME=ii42-rankstage-l2-s68-rollback-infra-smoke_20260708T000000Z
SESSION=rankstage_l2_s68_rollback_infra_smoke_20260708T000000Z
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
MAX_TRAIN_ROWS=128
MAX_EVAL_ROWS=128
TRAIN_STEPS=1
EVAL_EVERY=1
SAVE_STEPS=1
ROLLBACK_ON_SELECTION_REGRESSION=1
ROLLBACK_MIN_DELTA=0.0
SELECTION_EVAL_ROOTS=V5,V6,Q1_validation,Q1_test
log=/home/huoju/leask/logs/rankstage_l2_s68_rollback_infra_smoke_20260708T000000Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s68-rollback-infra-smoke_20260708T000000Z
```

Smoke 结果：

```text
step0 selection_metric = 0.000000
step1 selection_metric = 0.000000
rollback.count = 0
rollback.accepted_step = 1
rollback.accepted_metric = 0.000000
best_metric = 0.000000
best_step = 0
```

S68a rollback pilot：

```text
RUN_NAME=ii42-rankstage-l2-s68a-rollback-s65select-pilot-mtr4000-step100_20260708T200553Z
SESSION=rankstage_l2_s68a_rollback_s65select_pilot_mtr4000_step100_20260708T200553Z
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
VARIANT=s65a
MAX_TRAIN_ROWS=4000
MAX_EVAL_ROWS=0
TRAIN_STEPS=100
EVAL_EVERY=20
SAVE_STEPS=20,40,60,80,100
ROLLBACK_ON_SELECTION_REGRESSION=1
ROLLBACK_MIN_DELTA=0.0
SELECTION_EVAL_ROOTS=V5,V6,Q1_validation,Q1_test
log=/home/huoju/leask/logs/rankstage_l2_s68a_rollback_s65select_pilot_mtr4000_step100_20260708T200553Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s68a-rollback-s65select-pilot-mtr4000-step100_20260708T200553Z
```

S68a selection curve：

| step | min bank metric | worst group | V3/eval | V5 | V6 | Q1 val | Q1 test | decision |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | +0.000000 | eval:family:rankstage_l2_s25b_p12_test_all | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | accepted baseline |
| 20 | -0.004936 | V6:family:rankstage_l2_s25b_q1_ood_test_all | -0.000010 | -0.001487 | -0.004936 | -0.003636 | -0.002549 | rollback |
| 40 | -0.002028 | V6:action:teacher_conflict | -0.000097 | -0.000649 | -0.002028 | -0.000521 | -0.000848 | rollback |
| 60 | -0.002816 | V6:action:rescue | +0.000000 | -0.000649 | -0.002816 | -0.001393 | -0.000490 | rollback |
| 80 | -0.004869 | V6:family:rankstage_l2_s25b_q1_ood_test_all | -0.000010 | -0.001487 | -0.004869 | -0.003636 | -0.002514 | rollback |
| 100 | -0.004869 | V6:family:rankstage_l2_s25b_q1_ood_test_all | +0.000000 | -0.000649 | -0.004869 | -0.003675 | -0.002498 | rollback |

S68a summary：

```text
best_metric = 0.000000
best_step = 0
rollback.enabled = true
rollback.count = 5
rollback.accepted_step = 0
rollback.accepted_metric = 0.000000
saved_step_checkpoints = 20,40,60,80,100
```

结论：

```text
S68 rollback guard accepted as infrastructure:
  多 root selection regression 能触发 rollback；
  head/optimizer 会恢复到上一 accepted state；
  summary/events 足以审计每个 rejected step。

S68a training result rejected:
  当前 S65/S66 objective 在每个 20-step eval window 都产生负的 multi-root worst metric；
  没有一个训练后状态能超过 step0 accepted baseline；
  V6 strict-OOD / q1_ood 成为 rollback 触发最频繁的 bank，
  但 V5/Q1/V3 也均为负。

这把问题进一步收窄：
  不是 selection 不干净；
  不是缺 rollback/early stop；
  而是当前更新方向本身仍不满足 OOD no-harm constraint。

下一步不能继续堆 rollback；
必须改变训练信号本身：hard constrained objective / group-local qrel guard / weak_qrel ambiguous downweight。
```

### S69 guarded-qrel pairwise loss

S68 说明 rollback guard 能挡住坏更新，但不能产生好更新。S69 因此实现一个更局部的 qrel guard：只在有 qrel/weak-qrel/qrel-train 正例的 row 上，对正例与 slate 内 `labels <= 0` candidate 做 pairwise margin 约束，并允许按 action、label_source、positive_position、source_family 过滤与降权。

训练脚本新增默认关闭参数：

```text
--loss-guarded-qrel-pairwise FLOAT
--guarded-qrel-top-negatives INT
--guarded-qrel-margin FLOAT
--guarded-qrel-actions CSV
--guarded-qrel-label-sources CSV
--guarded-qrel-positive-positions CSV
--guarded-qrel-source-families CSV
--guarded-qrel-label-source-weights SPEC
```

新增诊断字段：

```text
loss_guarded_qrel_pairwise
loss_guarded_qrel_active_fraction
loss_guarded_qrel_weight_mean
```

边界说明：

```text
当前 guarded negatives 是 slate 内 labels <= 0 的 candidate。
它们是“非当前标注正例”，不等价于严格 judged negative。
因此这个 loss 可以检验 qrel-positive guard 是否有帮助，
但不能证明它已经解决多正例/未标注正例/ambiguous weak_qrel 的语义问题。
```

同时修复了 pilot wrapper 的三个运行问题：

```text
1. TEACHER_LOSS_QREL_COMPATIBLE_ONLY / ROLLBACK_ON_SELECTION_REGRESSION
   的默认值改为 case 之后 fallback，避免 s69a 被默认 0 覆盖。
2. 增加 SKIP_TEST_ROOTS=1，用于 bounded debug 时跳过昂贵 post-test roots。
3. 修复空 TEST_ROOTS / SELECTION_EVAL_ROOTS bash array 生成，
   避免传入 --test-root '' 导致启动阶段卡住或误读。
```

本地与远端最小验证：

```text
local:
  env PYTHONPYCACHEPREFIX=/tmp/ii42_pycache python3 -m py_compile \
    scripts/train_rankstage_l2_atom_transformer_reranker.py \
    scripts/build_rankstage_l2_semantic_train_mix.py
  bash -n scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
  bash -n scripts/run_rankstage_l2_s63_s64_infra_smoke_gpu0.sh

remote:
  py_compile train script passed
  bash -n pilot wrapper passed
  bash -n infra smoke wrapper passed
```

S69 infra smoke：

```text
RUN_NAME=ii42-rankstage-l2-s69-guarded-qrel-infra-smoke_20260708T203012Z
SESSION=rankstage_l2_s69_guarded_qrel_infra_smoke_20260708T203012Z
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
MAX_TRAIN_ROWS=128
MAX_EVAL_ROWS=128
TRAIN_STEPS=1
EVAL_EVERY=1
SAVE_STEPS=1
LOSS_GUARDED_QREL_PAIRWISE=0.60
ROLLBACK_ON_SELECTION_REGRESSION=1
SELECTION_EVAL_ROOTS=V5,V6,Q1_validation,Q1_test
log=/home/huoju/leask/logs/rankstage_l2_s69_guarded_qrel_infra_smoke_20260708T203012Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s69-guarded-qrel-infra-smoke_20260708T203012Z
```

Smoke 结果：

```text
step0 selection_metric = 0.000000
step1 selection_metric = 0.000000
loss_guarded_qrel_pairwise = 0.521374
loss_guarded_qrel_active_fraction = 0.375000
loss_guarded_qrel_weight_mean = 0.410156
loss_total = 1.279761
rollback.count = 0
rollback.accepted_step = 1
```

S69a guarded-qrel bounded debug：

```text
RUN_NAME=ii42-rankstage-l2-s69a-guarded-qrel-debug-mtr4000-mer128-step100_20260708T204312Z
SESSION=rankstage_l2_s69a_guarded_qrel_debug_mtr4000_mer128_step100_20260708T204312Z
VARIANT=s69a
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
MAX_TRAIN_ROWS=4000
MAX_EVAL_ROWS=128
TRAIN_STEPS=100
EVAL_EVERY=20
SAVE_STEPS=20,40,60,80,100
SKIP_TEST_ROOTS=1
GUARDED_QREL_ACTIONS=preserve,rescue,reorder_within_topk
LOSS_GUARDED_QREL_PAIRWISE=0.60
ROLLBACK_ON_SELECTION_REGRESSION=1
SELECTION_EVAL_ROOTS=V5,V6,Q1_validation,Q1_test
log=/home/huoju/leask/logs/rankstage_l2_s69a_guarded_qrel_debug_mtr4000_mer128_step100_20260708T204312Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s69a-guarded-qrel-debug-mtr4000-mer128-step100_20260708T204312Z
```

S69a selection curve：

| step | min bank metric | worst group | V3/eval | V5 | V6 | Q1 val | Q1 test | guarded loss | active frac | decision |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | +0.000000 | eval:family:q1_text_candidate:beir_qa_fact:hotpotqa | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | n/a | n/a | accepted baseline |
| 20 | -0.009952 | Q1 val:action:rescue | +0.000000 | -0.003794 | -0.007700 | -0.009952 | -0.000291 | 0.444651 | 0.351563 | rollback |
| 40 | -0.013123 | V6:positive_position:positive@1-4 | +0.000000 | +0.000000 | -0.013123 | -0.009952 | +0.000000 | 0.445784 | 0.406250 | rollback |
| 60 | -0.009952 | Q1 val:action:rescue | +0.000000 | -0.003794 | -0.007700 | -0.009952 | -0.000291 | 0.412699 | 0.320313 | rollback |
| 80 | -0.009952 | Q1 val:action:rescue | +0.000000 | -0.003794 | -0.007700 | -0.009952 | -0.002905 | 0.414918 | 0.328125 | rollback |
| 100 | -0.008554 | Q1 val:action:rescue | +0.000000 | -0.007140 | -0.007700 | -0.008554 | -0.000457 | 0.444750 | 0.312500 | rollback |

S69a summary：

```text
best_metric = 0.000000
best_step = 0
rollback.enabled = true
rollback.count = 5
rollback.accepted_step = 0
test_summary = {}
```

S69b preserve-only guarded debug：

```text
RUN_NAME=ii42-rankstage-l2-s69b-preserveonly-guard-debug-mtr4000-mer128-step100_20260708T204537Z
SESSION=rankstage_l2_s69b_preserveonly_guard_debug_mtr4000_mer128_step100_20260708T204537Z
VARIANT=s69a
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
MAX_TRAIN_ROWS=4000
MAX_EVAL_ROWS=128
TRAIN_STEPS=100
EVAL_EVERY=20
SAVE_STEPS=20,40,60,80,100
SKIP_TEST_ROOTS=1
GUARDED_QREL_ACTIONS=preserve
LOSS_MULTI_CE=0
LOSS_TEACHER_KL=0
LOSS_TEACHER_POSITIVE_CE=0
LOSS_TEACHER_RANK_PAIRWISE=0
LOSS_QREL_PAIRWISE=0
LOSS_GUARDED_QREL_PAIRWISE=0.60
LOSS_M6E_NOHARM=0.20
LOSS_ORIGINAL_NOHARM=0.08
LOSS_NOOP_TOP1_PRESERVE=0.60
LOSS_NOOP_DELTA_L1=0.12
ROLLBACK_ON_SELECTION_REGRESSION=1
SELECTION_EVAL_ROOTS=V5,V6,Q1_validation,Q1_test
log=/home/huoju/leask/logs/rankstage_l2_s69b_preserveonly_guard_debug_mtr4000_mer128_step100_20260708T204537Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s69b-preserveonly-guard-debug-mtr4000-mer128-step100_20260708T204537Z
```

S69b selection curve：

| step | min bank metric | worst group | V3/eval | V5 | V6 | Q1 val | Q1 test | guarded loss | active frac | decision |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | +0.000000 | eval:family:q1_text_candidate:beir_qa_fact:hotpotqa | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | n/a | n/a | accepted baseline |
| 20 | -0.015361 | V5:positive_position:positive@1-4 | +0.000000 | -0.015361 | -0.003609 | -0.008554 | +0.000000 | 0.215849 | 0.273438 | rollback |
| 40 | -0.015361 | V5:positive_position:positive@1-4 | +0.000000 | -0.015361 | -0.003609 | -0.008554 | -0.005349 | 0.210882 | 0.273438 | rollback |
| 60 | -0.015224 | Q1 test:action:teacher_conflict | +0.000000 | -0.003346 | -0.015119 | -0.008554 | -0.015224 | 0.196575 | 0.226563 | rollback |
| 80 | -0.015361 | V5:positive_position:positive@1-4 | +0.000000 | -0.015361 | -0.003609 | -0.008554 | +0.000000 | 0.227879 | 0.218750 | rollback |
| 100 | -0.016726 | Q1 test:action:teacher_conflict | +0.000000 | -0.003346 | -0.003609 | -0.009689 | -0.016726 | 0.256397 | 0.226563 | rollback |

S69b summary：

```text
best_metric = 0.000000
best_step = 0
rollback.enabled = true
rollback.count = 5
rollback.accepted_step = 0
test_summary = {}
```

无效/中止 run 记录：

```text
ii42-rankstage-l2-s69a-guarded-qrel-pilot-mtr4000-step100_20260708T203159Z:
  因 wrapper boolean 默认值错误，rollback=0 / teacher_qrel_only=0，未产生 events，中止。

ii42-rankstage-l2-s69a-guarded-qrel-pilot-mtr4000-step100_20260708T203319Z:
  配置正确，但 full post-test roots 启动开销过大，数分钟无 events，中止。

ii42-rankstage-l2-s69a-guarded-qrel-debug-mtr4000-step100_20260708T203845Z:
  SKIP_TEST_ROOTS=1 但空数组仍传入 --test-root ''，未产生 events，中止。
```

结论：

```text
S69 guarded-qrel infra accepted:
  loss 生效，active fraction/weight mean 可审计；
  wrapper 支持 bounded debug 与空 test-root；
  rollback 能稳定挡住负向 step。

S69a/S69b training result rejected:
  S69a 在 preserve/rescue/reorder 上加 guarded qrel 后，
  仍每个 eval window 都触发 rollback，最差主要落在 Q1 rescue / V6 positive@1-4。
  S69b 去掉所有 teacher/CE/qrel_pairwise，只保留 preserve-only guarded qrel + no-harm，
  仍每个 eval window 都触发 rollback，最差转向 V5 positive@1-4 / Q1 test teacher_conflict。

这进一步排除了“只缺一个局部 qrel pairwise guard”的解释。
当前训练更新的污染路径更像：
  1. non-qrel candidates 并非严格 judged negatives；
  2. preserve-only 局部约束仍会通过共享 head 改变 rescue/conflict/positive@1-4 surfaces；
  3. weighted no-harm/guard 仍无法表达 promotion gate 上的 hard group constraints。

下一步不要继续调 S69 权重。
需要转向：
  strict judged-negative / multi-positive aware target construction；
  heldout-bank constrained update 或 per-step validation-gradient guard；
  atom/source shortcut audit，用证据解释为什么 preserve-only 更新仍迁移到 V5/Q1 failure groups。
```

### S70 atom-level source/failure shortcut audit

S69 证明局部 qrel guard 仍不能修复训练方向。S70 回到 Phase 6 里未完成的 atom-level shortcut audit：在 retriever forward 时 dump `query_z/doc_z` 的 top atom id，并做 source/failure enrichment 与 atom-mask stress。

新增脚本：

```text
scripts/analyze_rankstage_l2_atom_shortcuts.py
scripts/run_rankstage_l2_s70_atom_shortcut_audit_gpu0.sh
```

S70 dump 的 channel：

```text
query
doc_original_top1
doc_first_positive
doc_slate_max
overlap_original_top1
overlap_first_positive
overlap_slate_max
product_original_top1
product_first_positive
product_slate_max
```

MI/enrichment 目标：

```text
bank / surface / source_family / row_category / label_source
positive_position_bucket / failure / large_loss / rank1_demotion
teacher_helped_student_hurt
```

Mask stress 语义：

```text
从完整 enrichment 候选中选 source_mi / failure_mi / large_loss_mi /
rank1_demotion_mi / union_mi atom sets。

mask stress 只在 transformer head 输入上把 query_z/doc_z 中这些 atom id 置零；
原始 m6e atom_scores/base scalar 保持不变。

因此它测试的是 rank head 对 atom interaction/pool channel 的依赖，
不是删除 retriever base atom score。
```

S70 smoke：

```text
RUN_NAME=ii42-rankstage-l2-s70-atom-shortcut-smoke-mr32_20260708T000000Z
SESSION=rankstage_l2_s70_atom_shortcut_smoke_mr32_20260708T000000Z
MAX_ROWS=32
TOP_ATOMS_PER_CHANNEL=8
MASK_TOP_ATOMS=16
log=/home/huoju/leask/logs/rankstage_l2_s70_atom_shortcut_smoke_mr32_20260708T000000Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s70-atom-shortcut-smoke-mr32_20260708T000000Z
```

Smoke 结果：

```text
activation_rows = 320
atom_enrichment_rows = 1000
atom_mask_stress_rows = 1600
mask_sets = source_mi:16, failure_mi:1, large_loss_mi:0, rank1_demotion_mi:0, union_mi:16
```

Smoke 通过：三类输出和 summary 均生成，mask stress 有非零 score/ranking movement。

S70a bounded run 暴露了一个 selection 截断问题：

```text
RUN_NAME=ii42-rankstage-l2-s70a-atom-shortcut-audit-mr512_20260708T211000Z
MAX_ROWS=512
TOP_ATOMS_PER_CHANNEL=16
MASK_TOP_ATOMS=64
```

S70a 生成了 4754 activation rows / 23770 mask stress rows，但 mask set 选择只基于写出的 top 5000 enrichment rows。因为 source-family MI 占满 top rows，failure/large_loss/rank1_demotion sets 被截断掉，不能据此判断 failure atom 不存在。已修复为：

```text
mask selection 和 top-per-target summary 使用完整 enrichment 候选；
atom_enrichment_rows.jsonl 仍按 TOP_ENRICHMENT_ROWS 截断写出。
```

S70b bounded formal run：

```text
RUN_NAME=ii42-rankstage-l2-s70b-atom-shortcut-audit-mr512-fullselect_20260708T211500Z
SESSION=rankstage_l2_s70b_atom_shortcut_audit_mr512_fullselect_20260708T211500Z
MAX_ROWS=512
TOP_ATOMS_PER_CHANNEL=16
TOP_ENRICHMENT_ROWS=5000
MIN_ATOM_COUNT=20
MIN_GROUP_COUNT=20
MIN_JOINT_COUNT=5
MASK_TOP_ATOMS=64
log=/home/huoju/leask/logs/rankstage_l2_s70b_atom_shortcut_audit_mr512_fullselect_20260708T211500Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s70b-atom-shortcut-audit-mr512-fullselect_20260708T211500Z
```

S70b coverage：

```text
activation_rows = 4754
atom_enrichment_rows = 5000
atom_mask_stress_rows = 23770
candidate_enrichment_rows = 182742

target_counts:
  failure:true = 341
  large_loss:true = 215
  rank1_demotion:true = 90
  strict_ood = 2048
  domain_transfer = 1170
  train = 512
  heldout = 512
  id_eval = 512

mask_sets:
  source_mi = 64
  failure_mi = 64
  large_loss_mi = 64
  rank1_demotion_mi = 23
  union_mi = 64
```

S70b overall mask stress：

| mask set | mean mask ΔNDCG@20 vs baseline | masked Δ vs M6E | large-loss change | rank1-demotion change | top1 changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| failure_mi | +0.001424 | +0.027260 | -0.007362 | -0.004417 | 0.040177 |
| large_loss_mi | +0.000692 | +0.026528 | -0.005679 | -0.003366 | 0.039335 |
| rank1_demotion_mi | +0.000050 | +0.025886 | -0.005679 | -0.002314 | 0.040808 |
| source_mi | +0.000638 | +0.026474 | -0.006521 | -0.003155 | 0.050905 |
| union_mi | +0.000638 | +0.026474 | -0.006521 | -0.003155 | 0.050905 |

Baseline before mask：

```text
baseline_mean_delta_vs_m6e_atom = +0.025836
baseline_large_loss_rate = 0.045225
baseline_rank1_demotion_rate = 0.018931
```

S70b by surface：

| mask set | surface | rows | mean mask ΔNDCG@20 | masked Δ vs M6E | demotion change | large-loss change | top1 changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| failure_mi | strict_ood | 2048 | +0.003852 | +0.007549 | -0.004395 | -0.009277 | 0.041016 |
| failure_mi | id_eval | 512 | +0.002222 | +0.003162 | -0.007813 | -0.009766 | 0.029297 |
| failure_mi | heldout | 512 | +0.002634 | +0.050819 | +0.000000 | +0.000000 | 0.041016 |
| failure_mi | domain_transfer | 1170 | -0.001205 | +0.015715 | -0.004274 | -0.005128 | 0.039316 |
| failure_mi | train | 512 | -0.004286 | +0.133027 | -0.005859 | -0.009766 | 0.048828 |
| source_mi | strict_ood | 2048 | +0.004146 | +0.007843 | -0.005371 | -0.010254 | 0.054199 |
| source_mi | id_eval | 512 | +0.000910 | +0.001850 | -0.001953 | -0.001953 | 0.041016 |
| source_mi | heldout | 512 | -0.002870 | +0.045314 | +0.000000 | +0.000000 | 0.083984 |
| source_mi | domain_transfer | 1170 | -0.000596 | +0.016324 | -0.000855 | -0.005983 | 0.041026 |
| source_mi | train | 512 | -0.007333 | +0.129980 | -0.003906 | -0.003906 | 0.037109 |

S70b positive-position effect：

```text
source_mi:
  positive@0       +0.002962
  positive@1-4     -0.009448
  positive@5-9     -0.000816
  positive@10-19   -0.015847

failure_mi:
  positive@0       +0.004093
  positive@1-4     -0.013501
  positive@5-9     +0.004983
  positive@10-19   -0.010653
```

Top source-family enriched atoms are strongly concentrated in `q1_text_candidate:argument_failure:nfcorpus`:

```text
atom 5633 any              joint=259 atom_count=333 lift=8.48  MI=0.163155
atom 4969 any              joint=171 atom_count=202 lift=9.23  MI=0.109169
atom 5633 doc_slate_max    joint=170 atom_count=200 lift=9.27  MI=0.108911
atom 5633 overlap_slate_max joint=133 atom_count=155 lift=9.36 MI=0.083998
atom 2184 any              joint=128 atom_count=149 lift=9.37  MI=0.080687
```

Top failure-enriched atoms:

```text
atom 14655 any                 joint=16 atom_count=31 lift=7.20 MI=0.006709
atom 3794  any                 joint=22 atom_count=61 lift=5.03 MI=0.006523
atom 14105 overlap_slate_max   joint=17 atom_count=44 lift=5.39 MI=0.005390
atom 9350  any                 joint=23 atom_count=80 lift=4.01 MI=0.005262
atom 14105 product_first_positive joint=14 atom_count=32 lift=6.10 MI=0.005013
```

Top large-loss-enriched atoms:

```text
atom 9350 doc_first_positive   joint=10 atom_count=27 lift=8.19 MI=0.004292
atom 3794 any                  joint=14 atom_count=61 lift=5.07 MI=0.003938
atom 9350 any                  joint=16 atom_count=80 lift=4.42 MI=0.003901
atom 222  any                  joint=9  atom_count=25 lift=7.96 MI=0.003770
atom 2058 any                  joint=9  atom_count=25 lift=7.96 MI=0.003770
```

结论：

```text
S70 atom audit accepted as diagnostic infrastructure:
  能生成 bounded atom-id activation dump；
  能输出 source/failure/large-loss/rank1-demotion enrichment；
  能执行 label-invariant atom mask stress。

S70b provides direct evidence for atom/source shortcut:
  source_mi atoms 对 q1_text_candidate:argument_failure:nfcorpus 高度富集；
  mask source_mi/failure_mi atoms 后 strict_ood 明显改善，
  同时 large_loss_rate 和 rank1_demotion_rate 下降。

但 atom mask 不是直接 promotion route:
  mask source/failure atoms 会伤 train；
  对 positive@1-4 / positive@10-19 的 rescue/reorder rows 有负效应；
  说明这些 atoms 同时携带有用语义和不稳定 source/failure policy。

因此根因进一步收窄为：
  rank head 确实在读取 source/failure-correlated atom interaction；
  OOD 退化不是只由 BM25/rank scalar 造成；
  shared head 会把这些 atom-level source/failure policies 迁移到 V5/Q1 failure groups。

下一步不应 hard-delete 这些 atoms。
应做 atom dropout/invariance 或 source-adversarial/group-constrained objective：
  对 source/failure-MI atoms 加 dropout/penalty；
  保留 qrel/semantic useful signal；
  用 S67/S68 多 root selection + rollback 判断是否降低 strict_ood regression。
```

### S70c full atom shortcut audit

为了把 S70b 的 bounded 结论放大到 full row cap，补跑 S70c：

```text
RUN_NAME=ii42-rankstage-l2-s70c-atom-shortcut-audit-mr2500-fullselect_20260708T223500Z
SESSION=rankstage_l2_s70c_atom_shortcut_audit_mr2500_fullselect_20260708T223500Z
MAX_ROWS=2500
TOP_ATOMS_PER_CHANNEL=16
TOP_ENRICHMENT_ROWS=10000
MIN_ATOM_COUNT=20
MIN_GROUP_COUNT=20
MIN_JOINT_COUNT=5
MASK_TOP_ATOMS=64
log=/home/huoju/leask/logs/rankstage_l2_s70c_atom_shortcut_audit_mr2500_fullselect_20260708T223500Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s70c-atom-shortcut-audit-mr2500-fullselect_20260708T223500Z
```

S70c coverage：

```text
activation_rows = 14136
candidate_enrichment_rows = 945594
returned_enrichment_rows = 10000
mask_stress_rows = 70680
elapsed_seconds = 239.62
scalar_ablation = bm25

target_counts:
  failure:true = 921
  large_loss:true = 622
  rank1_demotion:true = 296
  strict_ood = 5027
  domain_transfer = 3309
  train = 2500
  heldout = 2500
  id_eval = 800

mask_sets:
  source_mi = 64
  failure_mi = 64
  large_loss_mi = 64
  rank1_demotion_mi = 64
  union_mi = 64
```

Baseline before mask：

```text
baseline_mean_delta_vs_m6e_atom = +0.032256
baseline_large_loss_rate = 0.044001
baseline_rank1_demotion_rate = 0.020939
```

S70c overall mask stress：

| mask set | mean mask ΔNDCG@20 vs baseline | masked Δ vs M6E | large-loss change | rank1-demotion change | top1 changed | mean score Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| failure_mi | +0.000540 | +0.032797 | -0.004740 | -0.002264 | 0.042799 | 0.079660 |
| large_loss_mi | +0.000604 | +0.032861 | -0.003820 | -0.002405 | 0.046619 | 0.079431 |
| rank1_demotion_mi | +0.000321 | +0.032578 | -0.005376 | -0.002051 | 0.045557 | 0.080866 |
| source_mi | -0.000073 | +0.032183 | -0.004244 | -0.001627 | 0.046619 | 0.085741 |
| union_mi | -0.000073 | +0.032183 | -0.004244 | -0.001627 | 0.046619 | 0.085741 |

S70c by surface：

| mask set | surface | rows | mean mask ΔNDCG@20 | masked Δ vs M6E | demotion change | large-loss change | top1 changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| failure_mi | strict_ood | 5027 | +0.002945 | +0.005922 | -0.003382 | -0.007758 | 0.048538 |
| failure_mi | domain_transfer | 3309 | +0.000191 | +0.009492 | -0.001511 | -0.003022 | 0.038682 |
| failure_mi | heldout | 2500 | +0.003251 | +0.038256 | -0.001200 | -0.001600 | 0.044000 |
| failure_mi | train | 2500 | -0.006277 | +0.123722 | -0.002400 | -0.002000 | 0.037600 |
| source_mi | strict_ood | 5027 | +0.002791 | +0.005769 | -0.003979 | -0.008355 | 0.050726 |
| source_mi | domain_transfer | 3309 | +0.000020 | +0.009321 | -0.000302 | -0.003324 | 0.045029 |
| source_mi | heldout | 2500 | +0.003796 | +0.038801 | +0.001600 | +0.001200 | 0.048800 |
| source_mi | train | 2500 | -0.010488 | +0.119511 | -0.001200 | -0.000400 | 0.042000 |

S70c positive-position effect：

| mask set | positive position | rows | mean mask ΔNDCG@20 | masked Δ vs M6E | demotion change | large-loss change | top1 changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| failure_mi | positive@0 | 10257 | +0.003238 | +0.008308 | -0.003705 | -0.007020 | 0.026128 |
| failure_mi | positive@1-4 | 1634 | -0.010765 | +0.127675 | +0.002448 | +0.000612 | 0.080783 |
| failure_mi | positive@5-9 | 515 | -0.009095 | +0.184860 | +0.003883 | +0.003883 | 0.104854 |
| failure_mi | positive@10-19 | 495 | -0.006669 | +0.150659 | +0.000000 | +0.004040 | 0.096970 |
| source_mi | positive@0 | 10257 | +0.003126 | +0.008196 | -0.002632 | -0.005850 | 0.028078 |
| source_mi | positive@1-4 | 1634 | -0.011082 | +0.127359 | +0.001224 | +0.000000 | 0.083843 |
| source_mi | positive@5-9 | 515 | -0.013072 | +0.180884 | +0.003883 | -0.001942 | 0.126214 |
| source_mi | positive@10-19 | 495 | -0.016686 | +0.140642 | +0.000000 | +0.002020 | 0.125253 |

Top source-family enriched atoms：

```text
atom 5633  any             target=q1_text_candidate:argument_failure:nfcorpus joint=259 atom_count=489 lift=17.17 MI=0.067660
atom 11150 any             target=q1_text_candidate:beir_qa_fact:climate-fever joint=233 atom_count=459 lift=18.98 MI=0.063302
atom 1266  any             target=q1_text_candidate:beir_qa_fact:climate-fever joint=189 atom_count=314 lift=22.51 MI=0.054279
atom 5633  doc_slate_max   target=q1_text_candidate:argument_failure:nfcorpus joint=170 atom_count=256 lift=21.53 MI=0.047680
```

Top failure / demotion enriched atoms：

```text
failure:
  atom 14655 overlap_first_positive joint=16 atom_count=29 lift=8.47 MI=0.002525
  atom 12203 doc_original_top1      joint=14 atom_count=31 lift=6.93 MI=0.001849
  atom 14105 product_first_positive joint=20 atom_count=65 lift=4.72 MI=0.001804

rank1_demotion:
  atom 889   query                  joint=8 atom_count=25 lift=15.28 MI=0.001604
  atom 11708 query                  joint=8 atom_count=28 lift=13.64 MI=0.001500
  atom 1078  product_first_positive joint=9 atom_count=42 lift=10.23 MI=0.001407
```

S70c 结论：

```text
S70c full audit confirms S70b:
  source/failure/large-loss/demotion enriched atom sets are real at full 14136-row coverage;
  masking failure/large-loss/rank1_demotion atoms gives small positive mean movement and lowers large-loss/demotion risk;
  masking source/union atoms improves strict_ood and positive@0 preservation, but hurts train and delayed-positive rows.

因此 atom shortcut 不是可以直接删除的单一坏特征。
这些 atoms 同时承载 source/failure policy 和 useful semantic/rescue signal。
后续不再需要补 S70 full audit；修复应进入 source-invariance / hard constrained target，而不是继续 atom mask/dropout scan。
```

### S71 targeted atom dropout pilot

S70b 证明 hard mask 高 MI atoms 能改善 strict_ood/large-loss/demotion，但会伤 train 和 delayed-positive rows。因此 S71 不是 hard-delete，而是在训练时对 S70 `mask_sets` 中的 atom id 做 targeted dropout，目标是让 rank head 降低对 source/failure-correlated atom interaction 的依赖，同时部署/eval 仍使用完整特征。

新增/修改：

```text
scripts/train_rankstage_l2_atom_transformer_reranker.py
scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
scripts/run_rankstage_l2_s71_atom_dropout_smoke_gpu0.sh
scripts/run_rankstage_l2_s71_atom_dropout_pilot_gpu0.sh
```

S71 dropout 设计：

```text
atom ids 来源：
  S70b atom_shortcut_summary.json mask_sets[union_mi]
  resolved_id_count = 64

训练时：
  只对 selected rows 随机置零 query_z/doc_z 中这些 atom ids；
  只作用于 transformer/pooling atom channel；
  scalar_features 继续用原始 query_z/doc_z 计算；
  原始 m6e atom_scores/base scalar 保持不变。

默认 row filter：
  action_semantics in preserve,unknown
  positive_position_bucket in positive@0
  skip positive@1-4,positive@10-19
```

这样 S71 与 S70 mask stress 的区别是：

```text
S70 = eval-time hard mask，用于因果诊断；
S71 = train-time stochastic dropout，用于降低 shortcut reliance；
eval/selection/test 均不启用 dropout，仍看完整 head 输入。
```

S71 infra smoke：

```text
RUN_NAME=ii42-rankstage-l2-s71-atom-dropout-infra-smoke_20260708T213111Z
SESSION=rankstage_l2_s71_atom_dropout_infra_smoke_ii42-rankstage-l2-s71-atom-dropout-infra-smoke_20260708T213111Z
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
MAX_TRAIN_ROWS=128
MAX_EVAL_ROWS=128
TRAIN_STEPS=1
EVAL_EVERY=1
ATOM_DROPOUT_MASK_SET=union_mi
ATOM_DROPOUT_PROB=1.0
ATOM_DROPOUT_ACTIONS=preserve,unknown
ATOM_DROPOUT_POSITIVE_POSITIONS=positive@0
log=/home/huoju/leask/logs/rankstage_l2_s71_atom_dropout_infra_smoke_ii42-rankstage-l2-s71-atom-dropout-infra-smoke_20260708T213111Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s71-atom-dropout-infra-smoke_20260708T213111Z
```

Smoke 结果：

```text
resolved_id_count = 64
step1 loss_atom_dropout_eligible_fraction = 0.5625
step1 loss_atom_dropout_active_fraction = 0.5625
step1 loss_atom_dropout_mask_fraction = 0.002197
selection_metric step0 = 0.0
selection_metric step1 = -0.002166
rollback_count = 1
best_step = 0
```

Smoke accepted as infrastructure:

```text
dropout ids 能从 S70b summary 解析；
训练 batch 中 dropout active；
eval/selection 仍使用完整特征；
rollback guard 正常触发。
```

S71a bounded pilot：

```text
RUN_NAME=ii42-rankstage-l2-s71a-atom-dropout-union-s65select-rollback-mtr4000-step100_20260708T213228Z
SESSION=rankstage_l2_s71a_atom_dropout_union_s65select_rollback_mtr4000_step100_ii42-rankstage-l2-s71a-atom-dropout-union-s65select-rollback-mtr4000-step100_20260708T213228Z
TRAIN_ROOT=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix
MAX_TRAIN_ROWS=4000
MAX_EVAL_ROWS=128
TRAIN_STEPS=100
EVAL_EVERY=20
ATOM_DROPOUT_MASK_SET=union_mi
ATOM_DROPOUT_PROB=0.10
SELECTION_EVAL_ROOTS=V5_domain_transfer_qrel,V6_strict_ood_qrel,Q1_validation,Q1_test
ROLLBACK_ON_SELECTION_REGRESSION=1
log=/home/huoju/leask/logs/rankstage_l2_s71a_atom_dropout_union_s65select_rollback_mtr4000_step100_ii42-rankstage-l2-s71a-atom-dropout-union-s65select-rollback-mtr4000-step100_20260708T213228Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s71a-atom-dropout-union-s65select-rollback-mtr4000-step100_20260708T213228Z
```

S71a train coverage：

```text
kept_rows = 4000
label_source:
  human_qrel = 735
  weak_qrel = 243
  qrel_train = 1445
  qwen_teacher_pseudo = 1577
action:
  preserve = 2312
  rescue = 1475
  reorder_within_topk = 213
positive_position:
  positive@0 = 2332
  positive@1-4 = 1136
  positive@5-9 = 277
  positive@10-19 = 255
```

S71a selection curve：

| step | selection metric | worst group | V3 head NDCG@20 | V3 delta vs M6E | dropout active | loss |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | +0.000000 | eval:family:q1_text_candidate:beir_qa_fact:hotpotqa | 0.988989 | +0.000000 | n/a | n/a |
| 20 | -0.002562 | Q1 test family:hotpotqa | 0.988989 | +0.000000 | 0.429688 | 1.320308 |
| 40 | -0.002674 | Q1 test family:hotpotqa | 0.988989 | +0.000000 | 0.406250 | 1.339673 |
| 60 | -0.002766 | Q1 test family:hotpotqa | 0.988989 | +0.000000 | 0.382812 | 1.269429 |
| 80 | -0.002902 | Q1 test family:hotpotqa | 0.988989 | +0.000000 | 0.343750 | 1.296953 |
| 100 | -0.002674 | Q1 test family:hotpotqa | 0.988989 | +0.000000 | 0.382812 | 1.300095 |

S71a bank metrics at step100：

```text
eval/V3 = +0.000000
V5_domain_transfer_qrel = -0.000769
V6_strict_ood_qrel = -0.000587
Q1_validation = -0.001904
Q1_test = -0.002674
```

Rollback summary：

```text
rollback.count = 5
accepted_step = 0
best_step = 0
best_metric = 0.0
```

S71b/S71c mask-set/probability scan：

```text
S71b:
  RUN_NAME=ii42-rankstage-l2-s71b-atom-dropout-failuremi-p005-mtr4000-step100_20260708T213900Z
  mask_set=failure_mi
  ATOM_DROPOUT_PROB=0.05
  rollback.count=5
  best_step=0
  step100 selection_metric=-0.002674
  step100 dropout_active=0.375000

S71c:
  RUN_NAME=ii42-rankstage-l2-s71c-atom-dropout-sourcemi-p005-mtr4000-step100_20260708T214300Z
  mask_set=source_mi
  ATOM_DROPOUT_PROB=0.05
  rollback.count=5
  best_step=0
  step100 selection_metric=-0.002674
  step100 dropout_active=0.375000
```

S71b/S71c 与 S71a 曲线基本重合：

```text
S71a union_mi p=0.10:
  worst selection_metric range = -0.002562 ... -0.002902
  step100 = -0.002674

S71b failure_mi p=0.05:
  step20/40/60/80/100 selection metrics 与 S71a 相同到 1e-6 级别
  step100 = -0.002674

S71c source_mi p=0.05:
  step20/40/60/80/100 selection metrics 与 S71a 相同到 1e-6 级别
  step100 = -0.002674
```

结论：

```text
S71 targeted atom dropout infra accepted:
  dropout 只在训练启用；
  S70 union_mi atoms 能被解析并记录进 config；
  scalar/base scoring 不受 dropout 直接改变；
  多 eval-root selection/rollback 正常工作。

S71a/S71b/S71c training still rejected for promotion:
  所有 eval window 都 rollback；
  best checkpoint 仍是 step0。

但 S71 是有用信号：
  相比 S68/S69 每 20-step 产生更大 worst-root regression，
  S71a 把 worst selection regression 收窄到约 -0.003；
  V3 preserve bank 未退化，主要剩余退化落在 Q1 test hotpotqa / Q1 validation fever。

下一步不能直接放大 S71a。
需要把 atom dropout 从“弱正则”提升为明确约束：
  mask/unmask consistency loss；
  Q1/V5/V6 constrained update；
  更直接地给 preserve/unknown positive@0 rows 提供 no-harm consistency gradient。
```

## S72 Mask/Unmask Consistency Loss

S71 证明 targeted atom dropout 能收窄 regression，但弱 dropout 本身没有制造 accepted update。因此补做 S72：同一 batch 同时计算 clean head scores 与 masked head scores，**主任务 loss 只作用在 clean payload 上**，masked payload 只提供 mask/unmask consistency loss。这样避免继续把训练目标和 clean eval/selection 目标错开。

新增/修改：

```text
scripts/train_rankstage_l2_atom_transformer_reranker.py
  --loss-atom-consistency-kl
  --loss-atom-consistency-delta-l1
  --loss-atom-consistency-top1
  --atom-consistency-temperature
  --atom-consistency-active-only

scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
  新增 s72a variant 和 consistency 参数透传

scripts/run_rankstage_l2_s72_atom_consistency_smoke_gpu0.sh
scripts/run_rankstage_l2_s72_atom_consistency_pilot_gpu0.sh
```

本地和远端检查：

```text
python3 -m py_compile scripts/train_rankstage_l2_atom_transformer_reranker.py
bash -n scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
bash -n scripts/run_rankstage_l2_s72_atom_consistency_smoke_gpu0.sh
bash -n scripts/run_rankstage_l2_s72_atom_consistency_pilot_gpu0.sh
git diff --check -- S72相关脚本
```

均通过。

S72 smoke：

```text
RUN_NAME=ii42-rankstage-l2-s72-atom-consistency-infra-smoke_20260708T215508Z
ATOM_DROPOUT_MASK_SET=union_mi
ATOM_DROPOUT_PROB=0.50
LOSS_ATOM_CONSISTENCY_KL=0.05
ATOM_CONSISTENCY_TEMPERATURE=2.0
ATOM_CONSISTENCY_ACTIVE_ONLY=1
DROPOUT=0.0
log=/home/huoju/leask/logs/rankstage_l2_s72_atom_consistency_infra_smoke_ii42-rankstage-l2-s72-atom-consistency-infra-smoke_20260708T215508Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s72-atom-consistency-infra-smoke_20260708T215508Z
```

Smoke 结果：

```text
resolved_id_count = 64
step3 loss_atom_consistency_fraction = 0.25
step3 loss_atom_dropout_active_fraction = 0.25
step3 loss_atom_dropout_mask_fraction = 0.000507
step3 loss_atom_consistency_kl = 8.94e-08
rollback.count = 3
best_step = 0
```

Smoke accepted as infrastructure：clean/drop 两分支、active-only mask、consistency telemetry、rollback 均正常。

S72 bounded pilots：

| run | granularity / p | KL weight | step100 selection | rollback | active frac step100 | mask frac step100 | KL step100 | best |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S72a `ii42-rankstage-l2-s72a-atom-consistency-kl002-union-s65select-rollback-mtr4000-step100_20260708T215641Z` | atom / 0.10 | 0.02 | -0.002902 | 5 | 0.390625 | n/a | 8.17e-08 | step0 |
| S72b `ii42-rankstage-l2-s72b-atom-consistency-kl005-rowp020-union-s65select-rollback-mtr4000-step100_20260708T215902Z` | row / 0.20 | 0.05 | -0.002902 | 5 | 0.070313 | 0.000275 | 5.30e-08 | step0 |
| S72c `ii42-rankstage-l2-s72c-atom-consistency-kl010-rowp100-union-s65select-rollback-mtr4000-step100_20260708T220107Z` | row / 1.00 | 0.10 | -0.002902 | 5 | 0.390625 | 0.001526 | 7.51e-08 | step0 |

S72a/S72b/S72c 的 selection curve 基本重合：

```text
step20 = -0.020485
step40 = -0.003014
step60 = -0.003014
step80 = -0.014763
step100 = -0.002902
worst groups mainly Q1 test hotpotqa / V6 label_source:human_qrel / V3 fever。
```

判断：

```text
S72 infra accepted，但 training repair rejected。
即使把 mask 强度从 atom p=0.10 提升到 row p=1.00，
clean/drop score KL 仍只有 1e-6 量级，说明这条 consistency gradient 太弱。

S70 的 atom mask stress 仍说明 source/failure-correlated atom 存在；
但 S72 说明“对 selected atoms 做 mask/unmask consistency”不是当前可用修复路径。
不要继续放大 S72，也不要把 high-MI atoms hard-delete 作为 promotion route。
下一步应回到 label target / hard constrained update / validation-gradient guard。
```

## S73 Atom-Only / No-Scalar Scoring Audit

为补 Phase 2 中 `probe_atom_only` 的缺口，复用 S60 root-cause audit，对同一个 S31 checkpoint 设置：

```text
SCALAR_ABLATION=all
RUN_NAME=ii42-rankstage-l2-s73-atom-only-no-scalar-audit_20260708T220417Z
bash scripts/run_rankstage_l2_s60_rootcause_audit_gpu0.sh
log=/home/huoju/leask/logs/rankstage_l2_s60_rootcause_audit_ii42-rankstage-l2-s73-atom-only-no-scalar-audit_20260708T220417Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s73-atom-only-no-scalar-audit_20260708T220417Z
```

结果：

```text
rows = 14136
elapsed_seconds = 99.74
scalar_ablation = all
```

Overall 对照：

| setting | mean ΔNDCG@20 | negative rows | large loss rows | rank1 demotion rows |
| --- | ---: | ---: | ---: | ---: |
| S60 zero BM25 scalar | +0.032256 | 921 | 622 | 296 |
| S61a full scalar | +0.017057 | 1721 | 1297 | 722 |
| S62d zero rank scalar | +0.017107 | 1785 | 1214 | 563 |
| S73 atom-only/no scalar | +0.012245 | 1031 | 567 | 230 |

Key bank 对照：

| bank | S60 zero BM25 | S61a full | S62d zero rank | S73 atom-only |
| --- | ---: | ---: | ---: | ---: |
| mixed7_train_balanced | +0.129999 | +0.135712 | +0.135080 | +0.083245 |
| mixed7_holdout_balanced | +0.023702 | +0.021961 | +0.022730 | +0.004161 |
| Q1 heldout h160 | +0.035005 | +0.008403 | +0.001050 | -0.000331 |
| p12_validation_all_local20 | -0.006263 | -0.029759 | -0.022515 | -0.011955 |
| p12_test_all_local20 | -0.007136 | -0.039413 | -0.033973 | -0.012083 |
| q1_ood_validation_all_local20 | +0.012522 | +0.001624 | -0.002159 | -0.000562 |
| q1_ood_test_all_local20 | +0.009238 | -0.000304 | -0.004350 | +0.000895 |

判断：

```text
atom-only/no-scalar 不是 promotion 路径：
  overall mean 低于 zero-BM25；
  Q1 heldout / q1_ood_validation 不再稳定为正；
  train/holdout imitation 能力明显下降。

但 S73 也提供了一个重要信号：
  atom-only 的 large-loss 与 rank1-demotion 比 full/zero-rank 更低，
  说明 atom channel 本身更保守、更少制造 demotion；
  真正需要的是把稳定 atom signal 与必要 rank prior 结合起来，
  而不是 hard 删除所有 scalar。

因此 S73 支持前面判断：
  BM25 scalar 是明确 shortcut；
  rank/scalar prior 不能整体删除；
  下一步应做 constrained target 和 rank regularization，而不是 atom-only retrain。
```

## S74 BM25+Rank Scalar Ablation Audit

S73 证明不能 hard 删除所有 scalar。S74 进一步验证一个更具体的问题：**zero BM25 的收益是否来自同时弱化 rank/scalar prior，还是应该只去掉 BM25、保留 rank prior**。

同样复用 S60 root-cause audit，对 S31 checkpoint 设置：

```text
SCALAR_ABLATION=bm25,rank
RUN_NAME=ii42-rankstage-l2-s74-zero-bm25-rank-scalar-audit_20260708T221700Z
bash scripts/run_rankstage_l2_s60_rootcause_audit_gpu0.sh
log=/home/huoju/leask/logs/rankstage_l2_s60_rootcause_audit_ii42-rankstage-l2-s74-zero-bm25-rank-scalar-audit_20260708T221700Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s74-zero-bm25-rank-scalar-audit_20260708T221700Z
```

结果：

```text
rows = 14136
elapsed_seconds = 99.60
scalar_ablation = bm25,rank
```

Overall 对照：

| setting | mean ΔNDCG@20 | negative rows | large loss rows | rank1 demotion rows |
| --- | ---: | ---: | ---: | ---: |
| S60 zero BM25 scalar | +0.032256 | 921 | 622 | 296 |
| S61a full scalar | +0.017057 | 1721 | 1297 | 722 |
| S62d zero rank scalar | +0.017107 | 1785 | 1214 | 563 |
| S73 atom-only/no scalar | +0.012245 | 1031 | 567 | 230 |
| S74 zero BM25+rank scalar | +0.020932 | 1226 | 742 | 300 |

Probe summary：

| probe | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: |
| head_model | +0.020932 | 1226 | 300 | 742 |
| original/rank prior | +0.031955 | 585 | 233 | 415 |
| BM25 only | -0.007447 | 1506 | 483 | 1211 |
| teacher dense | +0.106400 | 336 | 139 | 248 |
| atom dot/base score | +0.000000 | 0 | 0 | 0 |

判断：

```text
zero BM25+rank 比 full scalar 更安全：
  mean +0.017057 -> +0.020932
  large loss 1297 -> 742
  rank1 demotion 722 -> 300

但它明显差于 zero-BM25-only：
  mean +0.032256 -> +0.020932
  negative rows 921 -> 1226
  large loss 622 -> 742

因此 S74 关闭了“BM25 与 rank 一起删是否更好”的分支。
BM25 是明确 shortcut；rank prior 仍应保留。
后续不应 hard-delete BM25+rank 组合，而应保留 rank 并做 constrained target / monotonic guard。
```

## S75 Rank Scalar Dropout

S75 用 train-time row dropout 关闭 S62e：不在 eval/deploy 删除 rank，而是在训练时随机置零 rank scalar group，检查它能否降低 rank shortcut reliance 并产生可接受更新。

实现：

```text
scripts/train_rankstage_l2_atom_transformer_reranker.py
  新增 --scalar-dropout
  新增 --scalar-dropout-prob
  forward 中按 row dropout scalar group，rank group 一次置零 3 个 rank scalar
  eval/selection 仍使用 clean scalar，不启用 dropout
  event 中记录 scalar_dropout_active_fraction / scalar_dropout_feature_count

scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
  新增 SCALAR_DROPOUT / SCALAR_DROPOUT_PROB
  新增 s75a variant

新增 wrapper：
  scripts/run_rankstage_l2_s75_rank_scalar_dropout_smoke_gpu0.sh
  scripts/run_rankstage_l2_s75_rank_scalar_dropout_pilot_gpu0.sh
```

本地和远端检查均通过：

```text
python3 -m py_compile scripts/train_rankstage_l2_atom_transformer_reranker.py
bash -n scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
bash -n scripts/run_rankstage_l2_s75_rank_scalar_dropout_smoke_gpu0.sh
bash -n scripts/run_rankstage_l2_s75_rank_scalar_dropout_pilot_gpu0.sh
git diff --check -- S75相关脚本
```

S75 infra smoke：

```text
RUN_NAME=ii42-rankstage-l2-s75-rank-scalar-dropout-infra-smoke_20260708T222400Z
bash scripts/run_rankstage_l2_s75_rank_scalar_dropout_smoke_gpu0.sh
log=/home/huoju/leask/logs/rankstage_l2_s75_rank_scalar_dropout_infra_smoke_ii42-rankstage-l2-s75-rank-scalar-dropout-infra-smoke_20260708T222400Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s75-rank-scalar-dropout-infra-smoke_20260708T222400Z
```

smoke 验收：

| step | selection_metric | scalar dropout active fraction | feature count |
| ---: | ---: | ---: | ---: |
| 0 | +0.000000 | n/a | n/a |
| 1 | -0.001252 | 0.937500 | 3 |
| 2 | +0.000000 | 0.687500 | 3 |
| 3 | -0.000016 | 0.875000 | 3 |

判断：

```text
S75 infra accepted。
config scalar_dropout.enabled=true；
dropout feature count=3，对应 original_rank_norm / original_recip_rank / original_log_rank；
active fraction 与 smoke p=0.80 一致。
```

S75a bounded pilot：

```text
RUN_NAME=ii42-rankstage-l2-s75a-rank-scalar-dropout-p050-s65select-rollback-mtr4000-step100_20260708T222600Z
bash scripts/run_rankstage_l2_s75_rank_scalar_dropout_pilot_gpu0.sh
log=/home/huoju/leask/logs/rankstage_l2_s75a_rank_scalar_dropout_p050_s65select_rollback_mtr4000_step100_ii42-rankstage-l2-s75a-rank-scalar-dropout-p050-s65select-rollback-mtr4000-step100_20260708T222600Z.log
output=/home/huoju/leask/runs/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s75a-rank-scalar-dropout-p050-s65select-rollback-mtr4000-step100_20260708T222600Z
```

pilot 结果：

```text
best_metric = 0.0
best_step = 0
rollback.enabled = true
rollback.count = 5
rollback.accepted_step = 0
elapsed_seconds = 70.27
last_losses.scalar_dropout_active_fraction = 0.554688
```

Selection curve：

| step | selection_metric | scalar dropout active fraction | rollback count | worst bank/group |
| ---: | ---: | ---: | ---: | --- |
| 0 | +0.000000 | n/a | 0 | n/a |
| 20 | -0.003107 | 0.539063 | 1 | Q1 test hotpotqa |
| 40 | -0.002766 | 0.445313 | 2 | Q1 test hotpotqa |
| 60 | -0.002766 | 0.453125 | 3 | Q1 test hotpotqa |
| 80 | -0.002674 | 0.460938 | 4 | Q1 test hotpotqa |
| 100 | -0.002674 | 0.554688 | 5 | Q1 test hotpotqa |

step100 bank metrics：

| bank | ΔNDCG@20 |
| --- | ---: |
| eval | +0.000000 |
| V5_domain_transfer_qrel | -0.000769 |
| V6_strict_ood_qrel | -0.000587 |
| Q1 validation | -0.000316 |
| Q1 test | -0.002674 |

判断：

```text
S75 rank scalar dropout training repair rejected。
每个 eval window 都触发 rollback，accepted_step 仍是 0。
曲线与 S71/S72 类似：regression 被限制在小幅负值，但没有产生可接受更新。

因此 S62e 已关闭：
  不继续 rank scalar dropout p-scan；
  不继续 hard zero-rank；
  rank 应作为稳定 prior 被保留，并在 hard constrained / monotonic guard 里保护，而不是随机删除。
```

## Plan Coverage Status

| plan item | status | evidence / remaining gap |
| --- | --- | --- |
| Phase 0 hidden gate as diagnostic | done | S49b apply rows 已 join 到 S60 registry；gate_accept/gate_reject 分桶证明 gate 能切出 failure distribution。 |
| Phase 1 `ood_root_cause_registry` | mostly done | 已输出 registry/summary/md，覆盖 source/split/label、positive position、base/teacher/head ranks、BM25/atom stats、failure flags、gate tags。S70b/S70c 另补 atom source/failure MI 与 mask stress，其中 S70c 覆盖 full 14136 rows。仍未补 raw doc/query length 与独立 high-DF atom audit。 |
| Phase 2 single-feature probe | partial | 已做 original/rank prior、BM25 only、atom dot/base score、teacher dense、head model。S73 已补 atom-only/no-scalar scoring audit；S74 已补 zero-BM25+rank 组合 ablation，证明 rank prior 不应随 BM25 一起删除。未做 learned `probe_source_prior`、`probe_scalar_all`、`probe_hidden_only`。 |
| Phase 3 counterfactual stress test | partial | 已完成 BM25 slate permutation、BM25 source-family permutation、BM25 clipping、rank scalar permutation，并按 surface/bank/positive-position 分桶。S70 已完成 bounded atom source/failure mask stress；S71 已完成 train-time targeted atom dropout；S72 已完成 mask/unmask consistency smoke 和 bounded pilots；S75 已完成 rank scalar dropout smoke/pilot。未做 source metadata masking，因为 checkpoint 无显式 source/dataset feature；未做 source-adversarial/invariance objective。 |
| Phase 4 validation reconstruction V0-V6 | mostly done | 已生成可被 `load_ood_eval_bank` 直接读取的 V0-V6 candidate roots，通过 load smoke，并完成 S31 full/zero-BM25 VPack baseline eval。V3/V5/V6 已纳入 S67 多 eval-root promotion gate；V0-V2/V4 仍主要作为 post-eval test roots。 |
| Phase 5 label semantic repair | useful direction / not closed | CandidateBank 已读取/派生 label_source、positive_position_bucket、action_semantics、preserve/rescue/conflict flags；训练 loss 已支持 explicit/base_teacher noop mask 与 action-aware CE/teacher 权重。S64c 证明 loss-only action weighting 会退化。semantic train mix builder 已通过 smoke/full build/full load smoke，并完成 S66b mtr4000 step500 pilot：训练污染从旧 S65a step500 V3 -0.098506 缓解到 -0.033577，best trained step300 -0.021945；但 best 仍是 step0，worst group 仍是 p12/unknown/preserve。通用 binary qrel pairwise 已实现并完成 S66c/S66d pilots，结果劣于 S66b，rejected。teacher-positive CE / qrel-compatible teacher mask 已完成 S66e/S66f pilots，也劣于 S66b，rejected。S68 rollback guard 证明坏更新能被挡住，但不能产生好更新。S69 guarded-qrel pairwise 已实现并完成 infra smoke/S69a/S69b bounded pilots；guard active 但训练仍 rejected。尚未完成 strict judged-negative / multi-positive aware target、ambiguous 弱标签降权和 hard constrained objective。 |
| Phase 6 S60 audit | done as audit | 已用 S31 checkpoint 生成 full audit；没有重新训练 S31 reproduction。 |
| Phase 6 S61 BM25 causal matrix | partial | 已完成同 checkpoint 下 full scalar vs zero-BM25 scoring 对照；S73 已完成 atom-only/no-scalar scoring audit；S74 已完成 zero-BM25+rank scoring audit，证明 zero-BM25-only 最优。未做 train-zero-BM25、BM25 dropout、BM25 randomized、atom-only training。 |
| Phase 6 S62 rank/source matrix | partial | 已完成 zero-rank scoring 对照；S74 证明 BM25+rank 一起删除差于只删 BM25；S75 已实现 rank scalar dropout 并完成 smoke/S75a bounded pilot，training repair rejected。未做 source mask/source adversarial；rank monotonic regularization 仍未做，但应只放进 hard constrained objective，而不是继续随机 dropout。 |
| Phase 6 S63 positive-position matched training | pilot done / rejected | 已实现 `positive_position_balanced` sampler，并完成 mtr4000 pilot。S63a final V3 -0.044740，root-cause audit mean -0.022898，说明单独重采样会学坏 preserve/OOD rows。 |
| Phase 6 S64 preservation-aware loss | pilots done / rejected | 已实现 explicit/base_teacher noop mask、`preserve_anchor=base` 与 action-aware objective。S64a final V3 -0.060265，root-cause audit mean -0.028374；corrected S64c final V3 -0.095970，best step0。loss-only preservation/action weighting 不能解决 OOD 退化。 |
| Phase 6 S65 group-balanced / worst-group training | infra + pilot done / selection accepted, training rejected | 已实现 `group_balanced` sampler 与 `worst_group_delta` selection，并完成 smoke + mtr4000 step500 pilot。Selection gate 成功保持 best=step0；训练后 checkpoint 仍显著退化，step500 V3 -0.098506，worst group q1_ood_test -0.130524。 |
| Phase 6 S66 atom-level shortcut audit | full audit done / training repair rejected | S70 新增 atom activation dump、MI/enrichment 与 atom mask stress。S70b mr512 生成 4754 activation rows / 23770 mask rows；S70c full mr2500 生成 14136 activation rows / 70680 mask rows。source/failure/large-loss/rank1-demotion masks 改善 strict_ood 和 positive@0 preservation，并降低 large_loss/rank1_demotion，但会伤 train 与 delayed-positive rows。S71 已实现 targeted atom dropout，并完成 infra smoke/S71a/S71b/S71c bounded pilots；S71 将 worst-root regression 收窄到约 -0.003，但所有 eval window 仍 rollback。S72 已实现 clean/drop mask-unmask consistency，S72a/S72b/S72c 仍全部 rollback，且 consistency KL 只有 1e-6 量级。尚未做 source-invariance/source-adversarial objective。 |
| Phase 6 S67 clean validation selection | done as promotion gate / training still rejected | 已实现多 `--selection-eval-root` 联合 selection，最终 selection metric 取 eval/V5/V6/Q1 validation/Q1 test 的最差 bank metric；S67 infra smoke 通过，S67 mtr4000 step300 pilot best=step0，step300 min bank metric -0.047324，最差仍是 V3/p12。Promotion gate accepted；训练 objective 仍 rejected。 |
| Phase 6 S68 rollback training guard | done as guard / training still rejected | 已实现 `--rollback-on-selection-regression` 和 `--rollback-min-delta`，回滚 head/optimizer 到上一 accepted state；S68 smoke 通过。S68a mtr4000 step100 每个 eval window 都触发 rollback，rollback.count=5，accepted_step=0，best_step=0。Guard accepted；当前训练信号仍 rejected。 |
| Phase 6 S69 guarded-qrel local target | infra done / training rejected | 已实现 guarded qrel pairwise、action/label_source/position/family filters 和 label_source weights；S69 smoke 证明 loss active。S69a preserve/rescue/reorder guarded pilot 与 S69b preserve-only guarded pilot 都是 bounded debug，且每个 eval window 都 rollback，best_step=0。说明局部 pairwise guard 不是缺失的关键约束。 |
| Phase 6 S71/S72/S75 dropout + consistency | infra done / bounded pilots rejected | S71 已实现从 S70 summary 读取 `mask_sets` 并在训练 batch 中做 stochastic dropout；S71a/S71b/S71c 每个 20-step eval window 都 rollback，step100 selection_metric 约 -0.002674。S72 改为 clean 主 loss + masked consistency，测试 atom p=0.10、row p=0.20、row p=1.00，仍全部 rollback，step100 selection_metric -0.002902。S75 已实现 rank scalar row dropout，S75a p=0.50 仍每个 eval window rollback，best_step=0。弱 dropout/consistency 都不是可 promote update。 |

本轮已经完成的是“诊断闭环”、第一组 causal scoring 对照、VPack baseline eval、S63/S64/S64c/S65 训练入口与 pilots、Phase 5 semantic train mix 的 smoke/full build/load smoke/S66b pilot，以及 S67/S68/S69/S70/S71/S72/S73/S74/S75 的多 root promotion、rollback guard、guarded-qrel local target、atom-level shortcut audit、targeted atom dropout、mask/unmask consistency、atom-only/no-scalar audit、zero-BM25+rank audit 和 rank scalar dropout。S63/S64/S64c 训练目标 rejected；S65 selection 机制 accepted，但 S65a 训练目标 rejected。semantic train mix 是 useful direction：显著降低退化幅度，但还没有产生可 promote checkpoint。S66c/S66d 证明通用 binary qrel pairwise 不是缺失的关键约束；S66e/S66f 说明 teacher-positive CE / qrel-compatible teacher mask 也不是单独解。S67 证明 gate 能更稳地阻止坏 checkpoint promote；S68 证明 rollback 能阻止坏更新继续污染训练状态；S69 证明局部 guarded qrel pairwise 仍不足以修复训练方向；S70b/S70c 证明 rank head 确实读取 source/failure-correlated atom interaction，并且这些 atoms 的 mask 能改善 strict_ood 风险但会伤 train/delayed-positive rows；S71 证明 targeted atom dropout 能把 regression 明显收窄，但 union/source/failure MI 低概率弱正则仍不能制造 accepted update；S72 证明 mask/unmask consistency 的梯度太弱，不能作为修复主线；S73 证明 atom-only 更保守但效果不足，不能 hard 删除所有 scalar；S74 证明 BM25+rank 一起删除差于只删 BM25；S75 证明 rank scalar dropout 也不能单独产生 accepted update。

## Next Experiments

新的优先顺序：

```text
Stop loss-only S64 variants:
  S64a preserve loss 失败。
  corrected S64c action-aware objective 失败。
  不继续 s64b/action_balanced 或只改权重的 s64d。

S65 follow-up:
  保留 worst_group_delta selection，不放大当前 S65a objective。
  多 eval-root promotion gate 已完成并验收。
  rollback guard 已完成并验收。
  下一步只在训练数据/目标修复后再跑 S65/S67/S68 guarded selection。

Training data repair:
  full semantic train mix 已完成，S66b step500 pilot 显著缓解但仍 rejected。
  不放大同配置到 step2000/full。
  通用 binary qrel pairwise 已 rejected，不继续调权重。
  teacher-positive CE / qrel-compatible teacher mask 已 rejected，不继续单独调权重。
  guarded qrel pairwise 已 rejected，不继续调 S69 权重。
  下一步补更严格的 label target：
    strict judged-negative mask，而不是 labels<=0 直接当 negative。
    multi-positive aware listwise / graded qrel target。
    weak_qrel/ambiguous rows 降权或只作为 no-harm constraint。
    rescue rows 只奖励 judged-qrel-positive improvement。
  同时补 hard constrained objective / training guard：
    V3 preserve delta >= 0
    p12 validation/test worst-group >= 0
    label_source:unknown >= 0

Optimization repair:
  把 no-harm 从 weighted loss 变成 hard constrained objective：
    V3 preserve must not drop from M6E/base.
    gate_accept=True must not turn negative.
    p12/q1_ood worst-bank must not regress.
  S68 rollback 只能挡坏更新，不能制造好更新；
  S69 说明局部 pairwise guard 也不能制造好更新；
  下一步要做 heldout-bank constrained update / validation-gradient guard，
  再用 S68 rollback 做 small-step scan。

S66/S72 follow-up:
  atom-level shortcut audit 已完成 bounded S70b 和 full S70c。
  targeted atom dropout 已完成 S71 smoke/S71a/S71b/S71c bounded pilots。
  mask/unmask consistency 已完成 S72 smoke/S72a/S72b/S72c bounded pilots。
  S71/S72 说明弱 dropout/consistency 能把 regression 收窄到小幅负值附近，但仍无法产生 accepted update；
  S72 的 clean/drop KL 只有 1e-6 量级，不能作为主修复梯度。
  下一步不是 hard-delete high-MI atoms，也不是直接放大 S71/S72，而是训练目标修复：
    heldout-bank constrained update：V5/V6/Q1 worst-bank 不回退时才接受 update。
    source-invariance penalty：source/failure-MI atoms 不应决定 preserve rows 的 top1 demotion。
    delayed-positive rows 单独保护，避免 positive@1-4 / positive@10-19 被 atom dropout 或 consistency loss 伤害。

S62 follow-up:
  rank dropout 已完成 S75，并被 bounded pilot rejected。
  rank monotonic regularization 仍未实现，但不应作为单独小 trick 继续扫描；
  只应并入 hard constrained target / validation-gradient guard：
    保护 base/qrel 正例不被 demote；
    允许 rank prior 帮助 mild rescue；
    不允许 rank scalar 压过 judged relevance。
  不继续 hard zero-rank 作为主路线。
```

暂不建议：

```text
不继续跑当前 s64b action_balanced。
不继续只调 action loss 权重的 S64 变体。
不把当前 S65a 放大到 2000/full。
不继续只堆 rollback / early-stop infra。
不继续只调 S69 guarded-qrel 权重。
不 hard-delete S70 high-MI atoms 作为 promotion route。
不把 S71a union_mi dropout 直接放大到 full/step2000。
不继续放大 S72 mask/unmask consistency。
不把 atom-only/no-scalar retrain 当 promotion route。
不 hard-delete BM25+rank 组合。
不继续 rank scalar dropout p-scan。
不把 hidden gate 当主解继续调 threshold。
不继续 full scalar。
不做简单 BM25-free retraining 复读。
不删除 rank scalar。
不 hard-delete 所有 scalar。
不把 VPack V3/V5/V6 纳入训练集。
```
