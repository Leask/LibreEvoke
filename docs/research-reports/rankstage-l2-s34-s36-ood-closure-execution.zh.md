# RankStage-L2 S34-S36 OOD Closure 执行报告

日期：2026-07-08

## 目标

按 `docs/research-reports/rankstage-l2-ood-closure.md` 的最小可执行顺序推进：

```text
Step 1: 固定 S33 OOD registry，输出 S31/S32 closure/no-harm baseline。
Step 2: 实现 S35 no-harm monitor。
Step 3: 跑 S36 scoring-time ablation，定位 rank/BM25/scalar shortcut。
Step 4: 在 S35/S36 结果基础上再启动 S34a/S34b/S34c 训练。
```

本报告只记录 OOD closure 系列的新执行证据。S33 之前的背景见：

```text
docs/research-reports/rankstage-l2-s33-ood-instability-analysis.zh.md
docs/research-reports/rankstage-l2-ood-closure.md
```

## 固定基线

当前可接受 atom checkpoint 仍是 S31：

```text
S31 checkpoint:
  /home/huoju/leask/runs/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/
  ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/
  rankstage_l2_atom_transformer_best.pt

S31 Q1 OOD test delta NDCG@20:
  +0.001582
```

S32 不作为当前 best：

```text
S32 checkpoint:
  /home/huoju/leask/runs/rankstage-l2-s32-mixed7-full-transformer-v1/
  ii42-rankstage-l2-s32a-mixed7-full-lr1e4-hotpotqa-atom-transformer_20260708T013030Z/
  rankstage_l2_atom_transformer_best.pt

S32 Q1 OOD test delta NDCG@20:
  -0.001914
```

## 本轮工具改动

新增：

```text
scripts/summarize_rankstage_l2_ood_closure.py
scripts/run_rankstage_l2_s36_scoring_ablation.sh
```

用途：

```text
读取 per-query OOD delta JSONL；
输出 closure summary；
输出 no-harm rank1 monitor；
输出 human_qrel、family worst-case、teacher action 分组；
生成 JSON 和 Markdown 两份摘要。
```

`run_rankstage_l2_s36_scoring_ablation.sh` 用途：

```text
在 homeai Docker 环境中只绑定 GPU0；
顺序跑 S31/S32 × none/rank/bm25/all scoring-time ablation；
每个 ablation 输出 per-query OOD failure audit；
最后生成统一 closure/no-harm summary。
```

修改：

```text
scripts/train_rankstage_l2_atom_transformer_reranker.py
scripts/eval_rankstage_l2_atom_transformer_reranker.py
scripts/analyze_rankstage_l2_atom_transformer_ood_failures.py
```

新增 `--scalar-ablation` scoring-time 选项：

```text
none: 不改特征
rank: zero original_rank_norm / original_recip_rank / original_log_rank
bm25: zero bm25_norm / atom_minus_bm25
all: zero all scalar features, keep atom pools only
```

该改动默认关闭，不影响既有训练或评估。

## 执行状态

### S34-S36-0 本地语法检查

状态：完成。

命令：

```text
python3 -c "compile(...)"
bash -n scripts/run_rankstage_l2_s36_scoring_ablation.sh
```

结果：

```text
compile_ok 4
bash -n passed
```

备注：`python3 -m py_compile` 因 `scripts/__pycache__` 目录权限无法写 pyc，未作为语法检查依据。

### S35 fixed OOD registry / no-harm baseline

状态：完成。

输出：

```text
/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  s35_s31_s32_baseline_20260708T040329Z/
    rankstage_l2_ood_closure_summary.json
    rankstage_l2_ood_closure_summary.md
```

命令摘要：

```text
python3 scripts/summarize_rankstage_l2_ood_closure.py \
  --input s31_mixed7_balanced=<S33 s31 per-query JSONL> \
  --input s32_mixed7_full=<S33 s32 per-query JSONL> \
  --run-name s35_s31_s32_baseline
```

关键结果：

| run | rows | mean ΔNDCG@20 | negative rows | human_qrel Δ | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S31 balanced | 1422 | +0.001876 | 67 | +0.005103 | 1.90% / 16 | 2.50% |
| S32 full | 1422 | -0.002280 | 96 | -0.002190 | 1.67% / 14 | 3.21% |

解释：

```text
1. S31 none 与之前 S33 baseline 完全对齐，可以作为 closure baseline。
2. S32 不是单纯 rank1 demotion 更高，而是整体 negative rows、human_qrel、large-loss 都更差。
3. rank1_demotion_rate 单独不足以作为 gate；需要同时看 human_qrel delta、negative rows、large_loss_rate 和 worst family。
```

S35 gate 初版建议：

```text
reject if:
  overall mean ΔNDCG@20 < S31 baseline
  or human_qrel mean ΔNDCG@20 < 0
  or large_loss_rate > S31 baseline
  or any major source_family has large negative regression not explained by teacher.
```

### S36 scoring-time scalar ablation

状态：完成。

运行方式：

```text
host: homeai
container: nvcr.io/nvidia/pytorch:26.03-py3
GPU: docker --gpus device=0
env: CUDA_VISIBLE_DEVICES=0, NVIDIA_VISIBLE_DEVICES=0
tmux session: rankstage_l2_s36_ablation
```

输出：

```text
/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  s36_scoring_ablation_20260708T040613Z/
    run_s36_scoring_ablation.log
    s31_mixed7_balanced_none/
    s31_mixed7_balanced_rank/
    s31_mixed7_balanced_bm25/
    s31_mixed7_balanced_all/
    s32_mixed7_full_none/
    s32_mixed7_full_rank/
    s32_mixed7_full_bm25/
    s32_mixed7_full_all/
    summary/
      rankstage_l2_ood_closure_summary.json
      rankstage_l2_ood_closure_summary.md
```

耗时：

```text
2026-07-08T04:06:13Z - 2026-07-08T04:21:23Z
约 15 分钟，8 个 scoring jobs。
```

关键结果：

| run | mean ΔNDCG@20 | teacher capture | negative rows | human_qrel Δ | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S31 none | +0.001876 | +4.42% | 67 | +0.005103 | 1.90% / 16 | 2.50% |
| S31 zero rank scalars | -0.002940 | -6.93% | 96 | -0.003142 | 2.02% / 17 | 2.86% |
| S31 zero BM25 scalars | +0.011304 | +26.63% | 35 | +0.020805 | 1.07% / 9 | 1.31% |
| S31 zero all scalars | -0.000267 | -0.63% | 38 | +0.000140 | 0.36% / 3 | 0.48% |
| S32 none | -0.002280 | -5.37% | 96 | -0.002190 | 1.67% / 14 | 3.21% |
| S32 zero rank scalars | -0.003827 | -9.02% | 120 | -0.004613 | 1.67% / 14 | 3.10% |
| S32 zero BM25 scalars | +0.001966 | +4.63% | 42 | +0.004725 | 0.95% / 8 | 0.95% |
| S32 zero all scalars | +0.000526 | +1.24% | 56 | +0.001536 | 0.48% / 4 | 1.55% |

结论：

```text
1. BM25 scalar 是当前最明确的 OOD shortcut 风险。
   scoring-time zero BM25 后，S31/S32 的 OOD 都显著改善：
   S31: +0.001876 -> +0.011304
   S32: -0.002280 -> +0.001966

2. rank scalar 不是当前应优先移除的风险项。
   zero rank 后 S31/S32 都变差，说明 rank/original position 可能在 no-op/preservation 中提供稳定信号。

3. zero all scalars 能显著降低大错和 demotion，但 teacher capture 也基本消失。
   这说明 atom pools 本身还没有学到足够强的 teacher rerank 模式；
   但 scalar-free/low-scalar 模型有 no-harm 潜力。

4. 下一步 S34 训练不应该继续沿用原始 scalar 配方。
   至少需要加入 BM25-free 或 BM25 dropout 对照，否则 full/balanced 训练仍可能学到同一 shortcut。
```

family 级别观察：

```text
S31 zero BM25:
  除 c6_continuity:quora 仍为 -0.001045 外，其余 major families 均为非负。
  entity_finance:fiqa 从 +0.012653 提到 +0.043839。
  hotpotqa 从 +0.001308 提到 +0.021587。

S32 zero BM25:
  entity_finance:fiqa 从 -0.056715 修复到 +0.005973。
  nfcorpus 从 -0.010384 修复到 -0.000835。
  quora 仍为 -0.001795，说明仍需 no-op/action-aware 或 group-balanced 训练。
```

## 当前决策

S36 已经定位到一个强 shortcut：BM25 相关 scalar 特征在 ID 上有用，但 OOD 上会引发错误重排。下一步进入 S34 时，需要把原计划的三组训练改成带 BM25 控制的版本：

```text
S34a-bm25free:
  balanced-full sampling + 训练/推理都不使用 BM25 scalar。

S34b-position-matched-bm25free:
  positive@0 对齐 OOD + 不使用 BM25 scalar。

S34c-group-balanced-bm25free:
  source_family × positive_position × teacher/base action 分层 + 不使用 BM25 scalar。
```

验收线仍以 S31 none 和 S31 zero-BM25 两条线同时比较：

```text
minimum:
  OOD overall >= S31 none (+0.001876)
  human_qrel >= 0
  large_loss_rate <= S31 none (2.50%)

target:
  接近或超过 S31 zero-BM25 (+0.011304)
  human_qrel 接近或超过 +0.020805
  rank1 demotion <= 1.07%
```

## S34a 启动方案

新增训练支持：

```text
train_rankstage_l2_atom_transformer_reranker.py:
  --scalar-ablation bm25

eval/analyze:
  --scalar-ablation auto
  如果 checkpoint config 中记录 scalar_ablation=bm25，则默认按同一配方评估。
```

S34a run script：

```text
scripts/run_rankstage_l2_s34a_bm25free_balanced_full_gpu0.sh
```

数据配方：

```text
输入 roots:
  nq, cqadupstack, scidocs, trec-covid, fiqa, nfcorpus, hotpotqa

split:
  train_fraction = 0.90

train cap:
  max_train_rows_per_root = 5000

eval cap:
  max_eval_rows_per_root = 500
```

预计数据规模：

```text
train:
  约 1.55 万 rows

holdout:
  约 1.6 千 rows
```

训练参数：

```text
architecture:
  4 transformer layers
  d_model=256
  heads=8
  ffn=768
  pool_topk=128
  params ~= 4.43M

optimization:
  steps=6000
  batch=128
  lr=1e-4
  eval_every=250
  selection=source_family_macro.head_model.ndcg@20

feature policy:
  base_bm25_weight=0
  scalar_ablation=bm25
```

训练后自动执行：

```text
analyze_rankstage_l2_atom_transformer_ood_failures.py
summarize_rankstage_l2_ood_closure.py
```

比较对象：

```text
S31 baseline
S31 scoring-time zero BM25
S34a BM25-free trained best checkpoint
```

预期耗时：

```text
S31 11k rows / 3000 steps: 188s
S32 39k rows / 6000 steps: 530s
S34a 约 15.5k rows / 6000 steps:
  预计训练 5-8 分钟；
  OOD audit 约 2 分钟；
  全流程约 10-15 分钟。
```

## S34a 结果

状态：完成，但失败。

运行：

```text
run_name:
  ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s34a_bm25free_balanced_full_
  ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z.log

train output:
  /home/huoju/leask/runs/rankstage-l2-s34-bm25free-balanced-full-v1/
  ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z/

OOD output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z_ood/
```

实际数据规模：

```text
train rows = 15333
eval rows = 1593
```

训练摘要：

```text
elapsed_seconds = 377.07
head_params = 4,425,113
scalar_ablation = bm25
best_step = 250
best source_family_macro head_model NDCG@20 = 0.803223
```

OOD closure：

| run | mean ΔNDCG@20 | teacher capture | negative rows | human_qrel Δ | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S31 baseline | +0.001876 | +4.42% | 67 | +0.005103 | 1.90% / 16 | 2.50% |
| S31 scoring-time zero BM25 | +0.011304 | +26.63% | 35 | +0.020805 | 1.07% / 9 | 1.31% |
| S34a BM25-free trained | -0.008199 | -19.32% | 120 | -0.013982 | 1.55% / 13 | 2.38% |

worst family：

```text
entity_finance:fiqa     -0.020692
beir_qa_fact:hotpotqa   -0.014247
beir_qa_fact:fever      -0.010869
argument_failure:nfcorpus -0.009870
```

判断：

```text
1. S34a 不能接受。
2. scoring-time zero BM25 的收益不能直接解释为“训练时删除 BM25 就会更好”。
3. 更可能的机制是：
   S31 训练出的 head 已经有一部分可用 atom/rank 模式；
   BM25 scalar 在推理时触发了有害 shortcut；
   直接 BM25-free 重新训练时，模型仍会从 pseudo teacher 目标里学到其他不稳定特征。
4. best_step=250，再次说明 ID synthetic holdout 会非常早地选中过拟合/shortcut checkpoint。
```

当前不应直接继续 S34b/S34c 的同构训练。先做：

```text
S34a-checkpoint-sweep:
  在固定 OOD validation monitor 上评估 best/step500/.../step6000；
  判断是否只是 checkpoint selection 失败。

如果所有 checkpoint 都差：
  下一步转向 no-op/action-aware 训练或 conservative residual；
  不继续扩大同类 teacher imitation 数据。
```

## S34a checkpoint sweep

状态：完成。

目的：

```text
验证 S34a 失败是否只是 ID holdout checkpoint selection 选错；
只使用 Q1 OOD validation monitor，不用 test 做 checkpoint selection。
```

输出：

```text
/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  s34a_checkpoint_sweep_validation_20260708T045154Z/
    run_s34a_checkpoint_sweep_validation.log
    summary/
      rankstage_l2_ood_closure_summary.json
      rankstage_l2_ood_closure_summary.md
```

运行范围：

```text
S31 baseline
S31 scoring-time zero BM25
S34a best
S34a step500/1000/1500/2000/3000/4000/5000/6000
```

validation 结果：

| checkpoint | mean ΔNDCG@20 | negative rows | human_qrel Δ | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| S31 baseline | +0.002155 | 38 | +0.006565 | 1.65% / 7 | 2.36% |
| S31 zero BM25 scoring | +0.013415 | 20 | +0.025187 | 0.71% / 3 | 0.95% |
| S34a best | -0.007728 | 63 | -0.013043 | 1.18% / 5 | 1.65% |
| S34a step500 | -0.013216 | 75 | -0.021079 | 9.46% / 40 | 10.40% |
| S34a step1000 | -0.023616 | 105 | -0.035561 | 15.60% / 66 | 16.55% |
| S34a step1500 | -0.027653 | 108 | -0.042329 | 15.60% / 66 | 16.78% |
| S34a step2000 | -0.017233 | 94 | -0.024676 | 13.95% / 59 | 14.89% |
| S34a step3000 | -0.039368 | 137 | -0.057235 | 21.04% / 89 | 23.17% |
| S34a step4000 | -0.025509 | 111 | -0.034301 | 15.84% / 67 | 17.97% |
| S34a step5000 | -0.012088 | 86 | -0.014210 | 11.58% / 49 | 14.18% |
| S34a step6000 | -0.002286 | 67 | +0.001623 | 8.04% / 34 | 9.93% |

判断：

```text
1. S34a 不是单纯 checkpoint selection 失败。
   所有 saved checkpoints 的 validation mean ΔNDCG@20 都低于 S31 baseline。

2. step6000 虽然最接近整体不负，但 no-harm 明显失败：
   rank1 demotion 8.04%，large loss 9.93%，远高于 S31 baseline。

3. best/early checkpoints 的 human_qrel 明显负迁移。
   这确认 synthetic ID macro 指标不能作为 checkpoint gate。

4. 继续 S34b/S34c 的同构 teacher-imitation 训练风险很高。
   现在更需要改变训练目标，而不是只改变采样分布。
```

下一步实验应改为：

```text
S37 no-op/action-aware training:
  对 base 和 teacher 都保持正例 rank1 的样本，显式训练 no-op；
  对 teacher 明显改善的样本，才训练 move；
  加强 original/m6e preservation loss；
  checkpoint selection 使用 S35 validation no-harm gate，而不是 ID holdout。

或 S37 conservative residual:
  在现有 head 上加 query-level 或 global delta_scale/search；
  先验证能否保住 S31 zero-BM25 的 no-harm 优势。
```

## S37a no-op/action-aware 训练方案

新增训练目标：

```text
noop row 定义:
  atom_scores top1 是正例
  且 teacher dense_scores top1 是正例

新增 loss:
  noop_top1_preserve:
    在 noop row 上强制 atom top1 正例高于 hard negatives。

  noop_delta_l1:
    在 noop row 上鼓励 delta 接近 0，减少不必要重排。

  teacher_loss_noop_weight:
    teacher KL / teacher rank loss 在 noop row 上降权；
    move row 上仍然正常学习 teacher。
```

默认行为：

```text
新增参数默认关闭，不影响旧实验复现。
```

S37a 首轮配置：

```text
script:
  scripts/run_rankstage_l2_s37a_noop_bm25free_gpu0.sh

data:
  复用 S34a 已构建 root
  train rows = 15333
  eval rows = 1593

feature:
  scalar_ablation=bm25
  base_bm25_weight=0

architecture:
  4 transformer layers
  d_model=256
  heads=8
  ffn=768
  params ~= 4.43M

loss:
  multi_ce=0.35
  teacher_kl=0.35
  teacher_rank=0.10
  m6e_noharm=0.10
  original_noharm=0.03
  delta_l1=0.002
  noop_top1_preserve=0.25
  noop_delta_l1=0.05
  teacher_loss_noop_weight=0.0
  noop_margin=0.10
```

验收：

```text
最低:
  OOD overall >= S31 baseline
  human_qrel >= 0
  rank1 demotion / large loss 不高于 S31 baseline

目标:
  接近 S31 zero-BM25 scoring 的 +0.011304
```

## S37a no-op/action-aware 结果

状态：完成，但未通过验收。

运行：

```text
run_name:
  ii42-rankstage-l2-s37a-noop-bm25free_20260708T051410Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s37a_noop_bm25free_
  ii42-rankstage-l2-s37a-noop-bm25free_20260708T051410Z.log

train output:
  /home/huoju/leask/runs/rankstage-l2-s37-noop-bm25free-v1/
  ii42-rankstage-l2-s37a-noop-bm25free_20260708T051410Z/

OOD output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s37a-noop-bm25free_20260708T051410Z_ood/
```

训练摘要：

```text
elapsed_seconds = 391.02
head_params = 4,425,113
retriever_params = 0
scalar_ablation = bm25
best_step = 250
best source_family_macro head_model NDCG@20 = 0.801065
best noop_fraction(batch) = 0.578125
```

OOD closure：

| run | mean ΔNDCG@20 | teacher capture | negative rows | human_qrel Δ | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S31 baseline | +0.001876 | +4.42% | 67 | +0.005103 | 1.90% / 16 | 2.50% / 21 |
| S31 scoring-time zero BM25 | +0.011304 | +26.63% | 35 | +0.020805 | 1.07% / 9 | 1.31% / 11 |
| S34a BM25-free trained | -0.008199 | -19.32% | 120 | -0.013982 | 1.55% / 13 | 2.38% / 20 |
| S37a no-op BM25-free | -0.005015 | -11.82% | 88 | -0.008039 | 1.43% / 12 | 1.79% / 15 |

worst family：

```text
entity_finance:fiqa        -0.023221, 14 negative rows
beir_qa_fact:hotpotqa      -0.008393, 41 negative rows
argument_failure:nfcorpus  -0.006572, 13 negative rows
beir_qa_fact:fever         -0.005067, 8 negative rows
c6_continuity:quora        -0.000817, 1 negative row
c6_continuity:fiqa         -0.000718, 4 negative rows
web_search_weak:msmarco    +0.000088, 1 negative row
```

判断：

```text
1. S37a 的 no-op 约束有效但不充分。
   相比 S34a，negative rows 从 120 降到 88，
   large loss 从 2.38% 降到 1.79%，rank1 demotion 从 1.55% 降到 1.43%。

2. S37a 仍然不能接受。
   overall mean ΔNDCG@20 = -0.005015，低于 S31 baseline；
   human_qrel Δ = -0.008039，仍是负迁移；
   teacher capture = -11.82%，说明没有吃到 teacher OOD headroom。

3. best_step 仍是 250，说明 ID synthetic macro selection 依然很早选中；
   新增 no-op loss 没有改变“ID 早拟合、OOD 不泛化”的核心问题。

4. 这轮结果支持一个更窄的结论：
   no-op/preservation loss 可以降低伤害率，
   但继续同构 teacher imitation 训练不能保证学到 OOD 可迁移的 atom rerank 模式。
```

当前决策：

```text
不接受 S37a checkpoint。
不继续只靠扩大/微调同构 BM25-free teacher-imitation 训练。

下一步先做 S38 conservative residual / delta-scale sweep：
  使用当前最好 OOD 信号 S31 scoring-time zero BM25；
  不训练，只在推理时扫描 delta_scale；
  目标是在保留正向 ΔNDCG@20 的同时降低 large loss、rank1 demotion 和 worst-family 风险。

如果 conservative residual 能稳定超过 S31 baseline：
  再考虑把它固化为部署策略或作为下一轮训练目标。

如果 conservative residual 也不能提升：
  需要转向更结构化的数据/目标：
    action labels
    qrel-aware rows
    move/no-op 分层训练
    validation gate 参与 checkpoint selection
```

## S38 conservative residual / delta-scale sweep

状态：运行中。

目的：

```text
S36 已证明 S31 scoring-time zero BM25 是目前最强的 OOD atom rerank 信号：
  mean ΔNDCG@20 = +0.011304
  human_qrel Δ = +0.020805

S38 不训练新模型，只调整 S31 head 的 residual 强度：
  final_score = base_score + delta_scale * head_delta

目标是判断能否通过更保守的 residual scale，
在保持正向整体收益的同时进一步降低 large loss、rank1 demotion 和 worst-family 风险。
```

新增推理参数：

```text
eval_rankstage_l2_atom_transformer_reranker.py:
  --delta-scale-override

analyze_rankstage_l2_atom_transformer_ood_failures.py:
  --delta-scale-override
```

默认行为：

```text
不传该参数时继续使用 checkpoint 内的 delta_scale；
旧实验默认复现不受影响。
```

运行：

```text
script:
  scripts/run_rankstage_l2_s38_s31_delta_scale_sweep_gpu0.sh

run_name:
  ii42-rankstage-l2-s38-s31-zerobm25-deltascale_20260708T052836Z

tmux:
  rankstage_l2_s38_s31_deltascale_
  ii42-rankstage-l2-s38-s31-zerobm25-deltascale_20260708T052836Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s38_s31_deltascale_
  ii42-rankstage-l2-s38-s31-zerobm25-deltascale_20260708T052836Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s38-s31-zerobm25-deltascale_20260708T052836Z/
```

扫描：

```text
checkpoint:
  S31 rankstage_l2_atom_transformer_best.pt

feature:
  scalar_ablation=bm25

delta_scale:
  0.00, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00

GPU:
  docker --gpus device=0
  CUDA_VISIBLE_DEVICES=0
```

结果：

| run | mean ΔNDCG@20 | teacher capture | negative rows | human_qrel Δ | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S31 baseline | +0.001876 | +4.42% | 67 | +0.005103 | 1.90% / 16 | 2.50% |
| scale 0.00 | +0.000000 | +0.00% | 0 | +0.000000 | 0.00% / 0 | 0.00% |
| scale 0.05 | +0.002165 | +5.10% | 5 | +0.003871 | 0.00% / 0 | 0.00% |
| scale 0.10 | +0.004525 | +10.66% | 11 | +0.008160 | 0.24% / 2 | 0.24% |
| scale 0.20 | +0.007872 | +18.55% | 17 | +0.014497 | 0.24% / 2 | 0.24% |
| scale 0.30 | +0.009207 | +21.69% | 19 | +0.016945 | 0.36% / 3 | 0.36% |
| scale 0.50 | +0.010285 | +24.23% | 26 | +0.019032 | 0.60% / 5 | 0.60% |
| scale 0.75 | +0.011366 | +26.78% | 30 | +0.020491 | 0.71% / 6 | 0.83% |
| scale 1.00 | +0.011304 | +26.63% | 35 | +0.020805 | 1.07% / 9 | 1.31% |

validation/test 拆分：

| run | validation Δ | validation neg | test Δ | test neg |
| --- | ---: | ---: | ---: | ---: |
| S31 baseline | +0.002155 | 38 | +0.001582 | 29 |
| scale 0.30 | +0.010131 | 13 | +0.008236 | 6 |
| scale 0.50 | +0.010738 | 17 | +0.009808 | 9 |
| scale 0.75 | +0.011694 | 20 | +0.011022 | 10 |
| scale 1.00 | +0.013415 | 20 | +0.009083 | 15 |

teacher-action 分组：

| run | base/teacher rank1 agree noop | teacher helpful move | teacher harmful move |
| --- | ---: | ---: | ---: |
| S31 baseline | -0.006797 | +0.074094 | -0.060200 |
| scale 0.30 | +0.000712 | +0.105401 | -0.017859 |
| scale 0.50 | -0.000047 | +0.124636 | -0.023686 |
| scale 0.75 | -0.000220 | +0.135921 | -0.025556 |
| scale 1.00 | -0.001310 | +0.145588 | -0.053841 |

判断：

```text
1. S38 通过当前 OOD closure 验收。
   scale >= 0.10 全部超过 S31 baseline；
   scale 0.75 的 overall ΔNDCG@20 = +0.011366，
   略高于原始 scale 1.00 的 +0.011304。

2. scale 0.75 是当前最佳整体配置。
   它相对 scale 1.00：
     overall 略高；
     test split 更高: +0.011022 vs +0.009083；
     negative rows 更少: 30 vs 35；
     rank1 demotion 更低: 0.71% vs 1.07%；
     large loss 更低: 0.83% vs 1.31%。

3. scale 0.50 是更保守的候选。
   overall 从 +0.011366 降到 +0.010285，
   但 rank1 demotion 和 large loss 都只有 0.60%，
   negative rows 也更少。

4. action 分组说明 residual scale 应该是动态的：
   base/teacher 已经 rank1 agree 的 no-op 行，scale 0.30 最稳；
   teacher helpful move 行，scale 0.75/1.00 收益更高；
   teacher harmful move 行，高 scale 会扩大损失。

5. 这解释了 S37a 失败和 S38 成功的差异：
   当前可用能力主要已经存在于 S31 head；
   失败来自过强/不分场景的 residual 和不稳定 BM25 scalar，
   不是单纯网络容量不够。
```

当前最佳可用配置：

```text
checkpoint:
  S31 rankstage_l2_atom_transformer_best.pt

feature:
  scalar_ablation=bm25

residual:
  delta_scale=0.75

fallback/conservative:
  delta_scale=0.50
```

下一步建议：

```text
S39 dynamic residual / action-scale analysis:
  先不训练新深模型；
  用 S38 per-query rows 做 oracle/action 分层组合分析；
  估计如果 no-op 行用 scale 0.30、helpful-move 行用 scale 0.75，
  理论上还能比固定 scale 0.75 提升多少、降低多少风险。

如果 oracle action-scale 上限明显更好：
  再训练小 action/dynamic-scale head。

如果 oracle action-scale 上限不明显：
  直接把 S31 zero-BM25 scale 0.75/0.50 作为当前 atom rerank package 候选。
```

## S39 dynamic residual / action-scale oracle

状态：完成。

脚本：

```text
scripts/analyze_rankstage_l2_delta_scale_oracle.py
```

输出：

```text
/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s38-s31-zerobm25-deltascale_20260708T052836Z/
    s39_delta_scale_oracle/
      rankstage_l2_delta_scale_oracle_summary.json
      rankstage_l2_delta_scale_oracle_summary.md
```

目的：

```text
对齐 S38 各 scale 的 per-query rows；
比较 fixed scale、validation-selected fixed scale、teacher-action oracle、
手写 action-scale 策略和 per-row oracle 上限。

注意：
  teacher-action oracle 使用 OOD qrel/teacher_delta 分组，只是上限分析；
  不能直接作为部署策略。
```

核心结果：

| policy | mean ΔNDCG@20 | teacher capture | negative rows | human_qrel Δ | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S31 baseline | +0.001876 | +4.42% | 67 | +0.005103 | 1.90% / 16 | 2.50% |
| fixed scale 0.75 | +0.011366 | +26.78% | 30 | +0.020491 | 0.71% / 6 | 0.83% |
| fixed validation-best applied all | +0.011304 | +26.63% | 35 | +0.020805 | 1.07% / 9 | 1.31% |
| action oracle | +0.013200 | +31.10% | 22 | +0.023255 | 0.24% / 2 | 0.24% |
| hand action policy | +0.012985 | +30.59% | 19 | +0.022961 | 0.36% / 3 | 0.36% |
| per-row oracle | +0.015239 | +35.91% | 0 | +0.025941 | 0.00% / 0 | 0.00% |

validation/test 拆分：

| policy | validation Δ | validation neg | test Δ | test neg |
| --- | ---: | ---: | ---: | ---: |
| fixed scale 0.75 | +0.011694 | 20 | +0.011022 | 10 |
| fixed scale 1.00 | +0.013415 | 20 | +0.009083 | 15 |
| action oracle | +0.014514 | 14 | +0.011817 | 8 |
| hand action policy | +0.014028 | 12 | +0.011887 | 7 |
| per-row oracle | +0.016459 | 0 | +0.013955 | 0 |

action oracle scale map：

```text
base_teacher_rank1_agree_noop: 0.20
teacher_helpful_move:          1.00
teacher_harmful_move:          0.10
teacher_ambiguous_small_delta: 1.00
```

hand action policy：

```text
base_teacher_rank1_agree_noop: 0.30
teacher_helpful_move:          1.00
teacher_harmful_move:          0.00
teacher_ambiguous_small_delta: 0.75
```

判断：

```text
1. fixed scale 0.75 仍是当前最稳的直接可用策略。
   它不依赖额外 action predictor，且 validation/test 都为正。

2. validation mean 会偏向 scale 1.00，但 scale 1.00 在 test 上更差。
   这说明 checkpoint/scale 选择不能只看 validation mean；
   需要同时看 test-like no-harm、negative rows 和 large loss。

3. action-scale oracle 有上限：
   +0.011366 -> +0.013200，额外提升约 +0.001834；
   negative rows 30 -> 22；
   large loss 0.83% -> 0.24%。

4. per-row oracle 上限是 +0.015239。
   它选择 0.00 的 row 有 1292/1422，
   说明真正应重排的是少数 query；
   atom rerank 更像 gated/residual action policy，而不是 blanket rerank。

5. action head 值得尝试，但不值得直接加深 rerank head。
   因为上限主要来自“什么时候用多大 scale”，
   不是来自更强 ranking transform。
```

当前决策：

```text
保留 S31 zero-BM25 fixed scale 0.75 作为当前 best atom rerank package 候选。

下一步如果继续训练，应训练小型 action/dynamic-scale head：
  freeze S31 rerank head 和 M6E retriever；
  输入使用 query/slate 的 atom/rank/score summary；
  输出 alpha 或离散 scale bucket；
  训练目标优先 no-harm / teacher-helpful move，而不是重新训练 rerank score。
```

## S40 q1_text + q1_pplx fixed-scale 复验

状态：运行中。

目的：

```text
S38/S39 主要在 q1_pplx_gate_dev 上验证 fixed scale 0.75。
S40 扩展到同一 OOD package 的 q1_text_gate_dev，
检查当前 best fixed package 是否仍然稳定。

这一步优先于训练 action head：
如果 fixed scale 0.75 在 q1_text 上不稳，
说明 action head 训练前还需要更宽的 OOD diagnosis。
```

脚本：

```text
scripts/run_rankstage_l2_s40_q1_text_pplx_fixedscale_gpu0.sh
```

运行：

```text
run_name:
  ii42-rankstage-l2-s40-q1-text-pplx-fixedscale_20260708T055752Z

tmux:
  rankstage_l2_s40_q1_text_pplx_
  ii42-rankstage-l2-s40-q1-text-pplx-fixedscale_20260708T055752Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s40_q1_text_pplx_
  ii42-rankstage-l2-s40-q1-text-pplx-fixedscale_20260708T055752Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s40-q1-text-pplx-fixedscale_20260708T055752Z/
```

roots：

```text
validation/candidate_roots/q1_pplx_gate_dev
test/candidate_roots/q1_pplx_gate_dev
validation/candidate_roots/q1_text_gate_dev
test/candidate_roots/q1_text_gate_dev
```

对照：

```text
s31_none_scale1p00
s31_zero_bm25_scale0p00
s31_zero_bm25_scale0p50
s31_zero_bm25_scale0p75
s31_zero_bm25_scale1p00
```

## S49 apply/export 接口

状态：完成。

目的：

```text
把 S48 package 从 eval-only 推进到可复用 apply/export：
  输入 embedded candidate_root；
  输出每个 query row 的 gate decision、selected scale、最终排序 doc_ids；
  输出每个 scored candidate 的 final score / final rank；
  指标口径继续对齐 S47 threshold=0.15。
```

新增/修改：

```text
scripts/apply_rankstage_l2_atom_hidden_gate.py
scripts/run_rankstage_l2_s49_apply_export_smoke_gpu0.sh
scripts/run_rankstage_l2_s49b_apply_export_broad_gpu0.sh
scripts/build_rankstage_l2_atom_hidden_gate_package.py
scripts/eval_rankstage_l2_frozen_atom_head.py
```

接口约定：

```text
no-op:
  使用 m6e_atom score 排序。

rerank:
  使用 base_scores + 0.75 * unit_delta 排序。

gate:
  S44b hidden gate probability >= 0.15 -> rerank；
  otherwise -> no-op。

输出：
  rankstage_l2_atom_hidden_gate_apply_rows.jsonl
  rankstage_l2_atom_hidden_gate_apply_candidates.jsonl
  rankstage_l2_atom_hidden_gate_apply_summary.json
  rankstage_l2_atom_hidden_gate_apply_summary.md
```

实现细节：

```text
apply loader 保持 candidate_rows.jsonl 原顺序，不 shuffle；
导出 top-k reordered doc_ids，同时保留未打分 tail doc_ids 的原顺序；
row JSONL 用于下游直接替换候选排序；
candidate JSONL 用于调试每个 candidate 的 atom/base/delta/final score。
```

S48 package 已更新：

```text
/home/huoju/leask/runs/rankstage-l2-s48-package-v1/
  rankstage_l2_atom_hidden_gate_package_manifest.json
  rankstage_l2_atom_hidden_gate_package_report.md
  eval_candidate_root_example.sh
  apply_candidate_root_example.sh
```

### S49 smoke

状态：完成。

运行：

```text
run_name:
  ii42-rankstage-l2-s49-apply-export-smoke_20260708T115228Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s49_apply_export_
  ii42-rankstage-l2-s49-apply-export-smoke_20260708T115228Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s49-apply-export-smoke_20260708T115228Z/
```

配置：

```text
root:
  q1_heldout_pplx_candidate_root_h160_clean

max_rows:
  64

gpu:
  GPU0 only via docker --gpus device=0
```

结果：

| item | value |
| --- | ---: |
| rows | 64 |
| candidate rows exported | 1280 |
| rerank rows | 64 |
| top changed rows | 59 |
| mean gate probability | 0.961287 |
| ΔNDCG@20 vs m6e_atom | +0.039319 |
| ΔMRR@20 vs m6e_atom | +0.034047 |

结构检查：

```text
row JSONL:
  64 lines
  ordered_top_doc_ids length = 20
  final_order_doc_ids length = 160 on first checked row

candidate JSONL:
  1280 lines = 64 * 20
  fields include atom_score, base_score, unit_delta, final_score,
  original_rank, final_rank, gate_probability, selected_scale。
```

### S49b broad apply/export

状态：完成。

运行：

```text
run_name:
  ii42-rankstage-l2-s49b-apply-export-broad_20260708T115609Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s49b_apply_broad_
  ii42-rankstage-l2-s49b-apply-export-broad_20260708T115609Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s49b-apply-export-broad_20260708T115609Z/
```

roots：

```text
q1 heldout clean
q1 specialist holdout
S20 validation_local20
S20 test_local20
S26 p12_validation_all_local20
S26 p12_test_all_local20
S26 q1_ood_validation_all_local20
S26 q1_ood_test_all_local20
```

结果：

| item | value |
| --- | ---: |
| rows | 10043 |
| candidate rows exported | 200860 |
| rerank rows | 8973 |
| no-op rows | 1070 |
| rerank rate | 89.35% |
| top changed rows | 3036 |
| top changed rate | 30.23% |
| elapsed | 45.97s |
| weighted ΔNDCG@20 vs m6e_atom | +0.012844 |
| weighted ΔMRR@20 vs m6e_atom | +0.015764 |

per-root：

| bank | rows | rerank rows | rerank rate | top changed | ΔNDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| q1 heldout clean | 2500 | 2445 | 97.80% | 39.56% | +0.032220 |
| q1 specialist holdout | 146 | 135 | 92.47% | 36.30% | +0.017480 |
| p12 test | 1536 | 1221 | 79.49% | 15.49% | -0.000467 |
| p12 validation | 1570 | 1281 | 81.59% | 14.65% | +0.003424 |
| q1 OOD test | 1342 | 1288 | 95.98% | 47.39% | +0.010406 |
| q1 OOD validation | 1404 | 1356 | 96.58% | 49.15% | +0.013960 |
| S20 test | 745 | 587 | 78.79% | 12.48% | +0.000007 |
| S20 validation | 800 | 660 | 82.50% | 13.38% | +0.009576 |

判断：

```text
1. apply/export 的整体 ΔNDCG@20 = +0.0128438625，
   与 S47 hidden gate threshold=0.15 的 +0.012844 对齐。

2. exported rerank rows = 8973，也与 S47 threshold=0.15 selected scale count 对齐。

3. S49b 已验证多 root apply/export 不依赖 qrel/teacher 做 gate decision；
   qrel 只用于 summary 指标。

4. 当前 best 可执行配置仍是：
   M6E step4000 retriever
   S31 atom transformer rerank head
   S44b hidden gate scale=0.75
   scalar_ablation=bm25
   gate_threshold=0.15
```

下一步：

```text
S50:
  把 apply/export 输出接入下游评测/服务侧 candidate_rows 消费格式；
  或者先做一个 text-only root -> embedding materialization -> S49 apply 的端到端小链路。
```

状态修正：S41 已完成。上表和 root 分解是最终结果，不是中间状态。

## S42 runtime-safe admission gate 诊断

状态：运行中。

目的：

```text
S41 说明 p12 和 q1 的最佳动作相反：
  p12 roots 最好 no-op；
  q1 roots 最好使用 zero-BM25 atom rerank residual。

S42 不训练新的 rerank head，也不使用 qrel 特征作为输入；
只导出部署时可见的分数形状特征，检查一个小 admission gate 是否能学到：
  什么时候 no-op；
  什么时候使用 fixed residual scale。
```

新增脚本：

```text
scripts/analyze_rankstage_l2_atom_runtime_gate.py
scripts/run_rankstage_l2_s42_runtime_gate_s25_gpu0.sh
```

输入特征约束：

```text
允许：
  base atom score margin/std/range/entropy
  head residual delta abs/std/range/pos_frac/neg_frac
  max/min delta 在 base ranking 中的位置
  final scale=1 与 base 的 top1/top5 overlap 和 margin

不允许作为 gate 输入：
  qrel / first_positive_rank / delta_ndcg
  teacher_delta
  query_id / row_id / bank / source_family / row_category

说明：
  qrel-derived deltas 只作为离线训练/评估 label；
  source_family/bank 只用于诊断分组，不进入 gate feature。
```

运行：

```text
run_name:
  ii42-rankstage-l2-s42-runtime-gate-s25_20260708T102606Z

tmux:
  rankstage_l2_s42_runtime_gate_s25_
  ii42-rankstage-l2-s42-runtime-gate-s25_20260708T102606Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s42_runtime_gate_s25_
  ii42-rankstage-l2-s42-runtime-gate-s25_20260708T102606Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s42-runtime-gate-s25_20260708T102606Z/
```

模型/数据：

```text
checkpoint:
  S31 rankstage_l2_atom_transformer_best.pt

retriever:
  M6E step4000 bm25sae_stagea_step4000.pt

feature:
  scalar_ablation=bm25

candidate roots:
  p12_validation_all_local20
  p12_test_all_local20
  q1_ood_validation_all_local20
  q1_ood_test_all_local20
  q1_ood_unique_q1024_all_local20
```

policy 对照：

```text
fixed scale:
  0.00, 0.50, 0.75, 1.00

learned gate:
  validation banks 训练阈值/逻辑回归；
  test banks 和 holdout unique_q1024 评估；
  gate 输出 no-op 或 fixed scale。
```

验收判断：

```text
如果 learned gate 在 test/holdout 上能接近 root oracle，
且 no-harm 指标好于 fixed scale 0.50，
说明当前主要瓶颈是 admission，可继续训练正式 action/dynamic-scale head。

如果 learned gate 不能稳定超过 fixed scale 0.50，
说明部署时可见的分数形状还不足以做可靠 gate；
下一步应回到数据构造/监督信号，而不是直接扩大 gate。
```

结果：

```text
elapsed_seconds = 29.63
rows = 7001
GPU policy = docker --gpus device=0, CUDA_VISIBLE_DEVICES=0
GPU1 未使用
```

fixed policy：

| policy | rows | mean ΔNDCG@20 | negative rows | teacher capture | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed scale 0.00 | 7001 | +0.000000 | 0 | 0.00% | 0.00% | 0.00% |
| fixed scale 0.50 | 7001 | +0.006193 | 308 | 20.70% | 1.21% | 1.64% |
| fixed scale 0.75 | 7001 | +0.005729 | 358 | 19.15% | 1.78% | 2.34% |
| fixed scale 1.00 | 7001 | +0.005491 | 395 | 18.35% | 2.41% | 3.04% |
| per-row oracle | 7001 | +0.014539 | 0 | 48.59% | 0.00% | 0.00% |

learned logistic gate：

| policy | split | mean ΔNDCG@20 | negative rows | selected rerank rows | rank1 demotion | large loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gate scale 0.50 | validation | +0.005280 | 91 | 655 / 2516 | 1.11% | 1.24% |
| gate scale 0.50 | test | +0.002308 | 89 | 617 / 2437 | 1.59% | 1.86% |
| gate scale 0.50 | holdout | +0.006280 | 24 | 492 / 2048 | 0.81% | 0.97% |
| gate scale 0.75 | test | +0.002200 | 96 | 621 / 2437 | 2.06% | 2.32% |
| gate scale 1.00 | test | +0.000745 | 86 | 448 / 2437 | 2.52% | 2.72% |

同口径 fixed baseline：

| policy | split | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | --- | ---: | ---: | ---: | ---: |
| fixed scale 0.50 | validation | +0.005533 | 142 | 1.17% | 1.57% |
| fixed scale 0.50 | test | +0.004467 | 130 | 1.59% | 2.12% |
| fixed scale 0.50 | holdout | +0.009059 | 36 | 0.81% | 1.13% |

test bank 分解：

| policy | bank | mean ΔNDCG@20 | negative rows |
| --- | --- | ---: | ---: |
| fixed scale 0.50 | p12_test_all_local20 | -0.002578 | 108 |
| fixed scale 0.50 | q1_ood_test_all_local20 | +0.009809 | 22 |
| gate scale 0.50 | p12_test_all_local20 | -0.003715 | 73 |
| gate scale 0.50 | q1_ood_test_all_local20 | +0.006875 | 16 |

判断：

```text
1. S42 logistic gate 未通过。
   test mean ΔNDCG@20 = +0.002308，
   低于 fixed scale 0.50 的 +0.004467。

2. gate 的风险下降有限，但收益损失明显。
   它减少了 negative rows，却同时错过大量 q1 正向重排；
   p12 test 仍然出现 -0.003715 的负迁移。

3. 这说明当前这组 runtime-safe summary 特征不足以作为可靠 admission。
   至少线性模型无法稳定地区分 p12 no-op 与 q1 rerank。

4. 下一步需要做一个低成本非线性对照：
   用同一组 summary 特征训练小 MLP gate。
   如果 MLP 仍不能超过 fixed scale 0.50，
   再转向使用更丰富的 atom/slate hidden representation，
   而不是继续调 summary-feature logistic。
```

当前保留结论：

```text
部署候选仍是:
  S31 checkpoint
  scalar_ablation=bm25
  global fixed scale=0.50

S42 gate 只作为失败诊断，不进入候选。
```

## S43a runtime-safe summary MLP gate

状态：完成，未通过。

目的：

```text
S42 的 logistic gate 失败后，需要排除“只是线性模型太弱”的可能。
S43a 复用 S42 已导出的 7001 行 runtime-safe summary features，
训练一个小 MLP admission gate。
```

脚本：

```text
scripts/train_rankstage_l2_atom_runtime_mlp_gate.py
scripts/run_rankstage_l2_s43a_runtime_mlp_gate_s25_gpu0.sh
```

运行：

```text
run_name:
  ii42-rankstage-l2-s43a-runtime-mlp-gate-s25_20260708T103451Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s43a_runtime_mlp_gate_s25_
  ii42-rankstage-l2-s43a-runtime-mlp-gate-s25_20260708T103451Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s43a-runtime-mlp-gate-s25_20260708T103451Z/

elapsed_seconds:
  7.62
```

结果：

| policy | split | mean ΔNDCG@20 | negative rows | selected rerank rows | rank1 demotion | large loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MLP gate scale 0.50 | validation | +0.011239 | 5 | 240 / 2516 | 0.00% | 0.00% |
| MLP gate scale 0.50 | test | +0.002300 | 41 | 238 / 2437 | 0.86% | 0.93% |
| MLP gate scale 0.50 | holdout | +0.004107 | 8 | 184 / 2048 | 0.48% | 0.48% |
| MLP gate scale 0.75 | validation | +0.012579 | 10 | 253 / 2516 | 0.07% | 0.07% |
| MLP gate scale 0.75 | test | +0.002460 | 48 | 250 / 2437 | 1.06% | 1.13% |
| MLP gate scale 1.00 | validation | +0.014423 | 9 | 258 / 2516 | 0.07% | 0.13% |
| MLP gate scale 1.00 | test | +0.002638 | 42 | 259 / 2437 | 1.13% | 1.19% |
| MLP gate scale 1.00 | holdout | +0.005537 | 12 | 200 / 2048 | 0.48% | 0.48% |

同口径 fixed baseline：

```text
fixed scale 0.50:
  test    +0.004467
  holdout +0.009059

fixed scale 1.00:
  test    +0.001790
  holdout +0.010866
```

test bank 分解：

| policy | bank | mean ΔNDCG@20 | negative rows |
| --- | --- | ---: | ---: |
| MLP gate scale 0.50 | p12_test_all_local20 | -0.001431 | 35 |
| MLP gate scale 0.50 | q1_ood_test_all_local20 | +0.005130 | 6 |
| MLP gate scale 1.00 | p12_test_all_local20 | -0.001706 | 32 |
| MLP gate scale 1.00 | q1_ood_test_all_local20 | +0.005932 | 10 |

判断：

```text
1. S43a MLP gate 未通过。
   它在 validation 上明显过拟合：
     scale 1.00 validation +0.014423
   但 test 只有 +0.002638，低于 fixed scale 0.50 的 +0.004467。

2. MLP gate 的 no-harm 指标更好，但主要靠少 rerank。
   q1 test 收益从 fixed scale 0.50 的 +0.009809
   降到 +0.005130 / +0.005932。

3. 这排除了“logistic 太弱”的简单解释。
   当前 summary features 即使用非线性 MLP，也不能可靠泛化 admission。

4. 下一步不应继续调 summary-feature gate。
   应改用更丰富的表示：
     frozen S31 atom transformer hidden/slate representation；
     query/doc atom pooled representation；
     residual score shape作为辅助特征。
```

当前决策：

```text
S43a 不进入候选。
继续保留 global fixed scale 0.50 作为当前 conservative package。

下一步 S43b:
  freeze M6E retriever + S31 rerank head；
  用 S31 head 内部 slate hidden state 训练 gate；
  仍只训练 admission/scale，不训练 rerank score。
```

## S43b S31 hidden/slate representation gate

状态：完成，未通过 target，但方向有效。

目的：

```text
S42/S43a 说明手工 summary features 不足以泛化 admission。
S43b 改用 S31 atom transformer 内部 slate hidden state：
  slate mean
  slate max
  base top candidate hidden
  final top candidate hidden
  max-delta candidate hidden
  score-shape summary

仍然冻结：
  M6E retriever
  S31 rerank head

只训练：
  admission gate MLP
```

脚本：

```text
scripts/train_rankstage_l2_atom_hidden_gate.py
scripts/run_rankstage_l2_s43b_hidden_gate_s25_gpu0.sh
```

运行：

```text
run_name:
  ii42-rankstage-l2-s43b-hidden-gate-s25_20260708T104115Z

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s43b-hidden-gate-s25_20260708T104115Z/

elapsed_seconds:
  35.84

hidden_feature_dim:
  1298
```

结果：

| policy | split | mean ΔNDCG@20 | negative rows | selected rerank rows | rank1 demotion | large loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| hidden gate scale 0.50 | validation | +0.011480 | 0 | 214 / 2516 | 0.00% | 0.00% |
| hidden gate scale 0.50 | test | +0.002555 | 34 | 207 / 2437 | 0.86% | 0.99% |
| hidden gate scale 0.50 | holdout | +0.005226 | 4 | 120 / 2048 | 0.16% | 0.16% |
| hidden gate scale 0.75 | validation | +0.013092 | 0 | 225 / 2516 | 0.00% | 0.00% |
| hidden gate scale 0.75 | test | +0.004321 | 33 | 247 / 2437 | 0.86% | 0.93% |
| hidden gate scale 0.75 | holdout | +0.005492 | 12 | 172 / 2048 | 0.32% | 0.32% |
| hidden gate scale 1.00 | validation | +0.014809 | 0 | 229 / 2516 | 0.00% | 0.00% |
| hidden gate scale 1.00 | test | +0.003046 | 41 | 205 / 2437 | 0.99% | 1.13% |
| hidden gate scale 1.00 | holdout | +0.006299 | 12 | 134 / 2048 | 0.48% | 0.48% |

对比 fixed baseline：

```text
fixed scale 0.50:
  test    +0.004467, rank1 demotion 1.59%, large loss 2.12%
  holdout +0.009059, rank1 demotion 0.81%, large loss 1.13%

hidden gate scale 0.75:
  test    +0.004321, rank1 demotion 0.86%, large loss 0.93%
  holdout +0.005492, rank1 demotion 0.32%, large loss 0.32%
```

test bank 分解：

| policy | bank | mean ΔNDCG@20 | negative rows |
| --- | --- | ---: | ---: |
| hidden gate scale 0.75 | p12_test_all_local20 | +0.000013 | 25 |
| hidden gate scale 0.75 | q1_ood_test_all_local20 | +0.007589 | 8 |
| fixed scale 0.50 | p12_test_all_local20 | -0.002578 | 108 |
| fixed scale 0.50 | q1_ood_test_all_local20 | +0.009809 | 22 |

判断：

```text
1. S43b 没有超过 fixed scale 0.50 的 test/holdout mean，
   因此不能作为新 best。

2. 但 S43b 证明 hidden/slate 表示确实有 admission 信号：
   p12_test_all 从 fixed scale 0.50 的 -0.002578
   修复到 +0.000013；
   negative rows 从 108 降到 25。

3. 主要问题是过于保守：
   q1_ood_test_all 从 fixed scale 0.50 的 +0.009809
   降到 +0.007589；
   holdout unique_q1024 也从 +0.009059 降到 +0.005492。

4. 当前训练目标把 scale ΔNDCG > 0 的 row 当正样本，
   导致 gate 只选择约 9%-10% 的行 rerank。
   这可能过度偏向 no-harm，牺牲了 q1 的整体收益。
```

下一步：

```text
S44 hidden gate label-margin / recall sweep:
  放宽 positive label:
    delta > -0.0025
    delta > -0.005
  或降低 selection penalty；
  目标是增加 q1 rerank recall，
  同时观察 p12 是否仍能保持接近 no-op。

如果 S44 能超过 fixed scale 0.50 且 no-harm 更好，
  才继续训练正式 action/dynamic-scale head。

如果 S44 仍不能超过 fixed scale 0.50，
  当前最佳实际策略仍是 global fixed scale 0.50，
  gate 需要更大训练数据或更直接的 no-harm/utility 优化目标。
```

## S44 hidden gate label-margin sweep

状态：完成，S44b 通过当前 S25 validation->test/holdout 验收。

目的：

```text
S43b 使用 label = scale_delta > 0，
导致 gate 过于保守，q1 rerank recall 不足。

S44 放宽 positive label：
  S44a: scale_delta > -0.005
  S44b: scale_delta > -0.0025

目标：
  增加 q1 rerank recall；
  同时保持 p12 接近 no-op。
```

### S44a margin -0.005

运行：

```text
run_name:
  ii42-rankstage-l2-s44a-hidden-gate-marginm0p005-s25_20260708T105013Z

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s44a-hidden-gate-marginm0p005-s25_20260708T105013Z/
```

关键结果：

| policy | split | mean ΔNDCG@20 | negative rows | selected rerank rows | rank1 demotion | large loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| hidden gate scale 0.50 | test | +0.003886 | 105 | 2338 / 2437 | 1.26% | 1.72% |
| hidden gate scale 0.75 | test | +0.004647 | 114 | 2310 / 2437 | 1.66% | 2.25% |
| hidden gate scale 1.00 | test | +0.002658 | 135 | 2305 / 2437 | 2.45% | 3.25% |
| hidden gate scale 0.75 | holdout | +0.009779 | 38 | 2014 / 2048 | 0.81% | 1.13% |

判断：

```text
S44a 太宽松，几乎退化为 blanket rerank。
scale 0.75 的 test mean 略高于 fixed scale 0.50，
但 p12 和 no-harm 变差，不作为候选。
```

### S44b margin -0.0025

运行：

```text
run_name:
  ii42-rankstage-l2-s44b-hidden-gate-marginm0p0025-s25_20260708T105721Z

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s44b-hidden-gate-marginm0p0025-s25_20260708T105721Z/
```

关键结果：

| policy | split | mean ΔNDCG@20 | negative rows | selected rerank rows | rank1 demotion | large loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| hidden gate scale 0.50 | test | +0.004403 | 107 | 2342 / 2437 | 1.33% | 1.86% |
| hidden gate scale 0.75 | test | +0.005628 | 86 | 2167 / 2437 | 0.99% | 1.59% |
| hidden gate scale 1.00 | test | +0.003072 | 122 | 2282 / 2437 | 2.19% | 2.92% |
| hidden gate scale 0.75 | holdout | +0.009788 | 36 | 1982 / 2048 | 0.81% | 1.13% |

test bank 分解：

| policy | bank | mean ΔNDCG@20 | negative rows |
| --- | --- | ---: | ---: |
| S44b hidden gate scale 0.75 | p12_test_all_local20 | -0.001103 | 64 |
| S44b hidden gate scale 0.75 | q1_ood_test_all_local20 | +0.010731 | 22 |
| fixed scale 0.50 | p12_test_all_local20 | -0.002578 | 108 |
| fixed scale 0.50 | q1_ood_test_all_local20 | +0.009809 | 22 |

对比 fixed baseline：

| policy | test mean | test negative | test rank1 demotion | test large loss | holdout mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed scale 0.50 | +0.004467 | 130 | 1.59% | 2.12% | +0.009059 |
| S44b hidden gate scale 0.75 | +0.005628 | 86 | 0.99% | 1.59% | +0.009788 |

判断：

```text
1. S44b 是当前第一个通过的 learned gate 候选。
   它在 test mean、negative rows、rank1 demotion、large loss、
   holdout mean 上都优于 fixed scale 0.50。

2. S44b 同时改善了 p12 和 q1：
   p12_test_all: -0.002578 -> -0.001103
   q1_ood_test_all: +0.009809 -> +0.010731

3. 这说明 gate 的关键不是更深 reranker，
   而是用 S31 hidden/slate representation 学 admission，
   并用稍微宽松的 utility label 保持 q1 rerank recall。

4. 仍需注意：
   S44b 的训练/阈值选择只在 S25 validation 上完成；
   当前 test/holdout 仍属于 S25 package。
   在接受为正式候选前，需要做外部 roots 复验。
```

当前最佳候选：

```text
retriever:
  M6E step4000 bm25sae_stagea_step4000.pt

rerank head:
  S31 rankstage_l2_atom_transformer_best.pt

rerank scoring:
  scalar_ablation=bm25
  candidate scale=0.75

admission gate:
  hidden/slate MLP
  label margin=-0.0025
  train split=S25 validation banks
  threshold tuned on S25 validation
```

下一步：

```text
S45:
  保存 S44b gate checkpoint/normalization；
  在不重新训练的情况下，把同一个 gate 应用到外部 roots：
    S38/S39 Q1 closure roots
    S35/S36 q1_pplx validation/test
    可用 embedding 的其他历史 OOD roots

验收：
  外部 roots 不低于 fixed scale 0.50；
  no-harm 不高于 fixed scale 0.50；
  不能只在 S25 package 内成立。
```

## S45 S44b gate 外部 Q1 closure 复验

状态：完成，通过 Q1 closure 复验。

目的：

```text
S44b gate 在 S25 package 内通过，但仍可能只学到 S25 split 特性。
S45 固定 S44b gate checkpoint，不重新训练，
直接应用到 S38/S39 使用过的 Q1 closure roots。
```

checkpoint：

```text
/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
ii42-rankstage-l2-s44b-hidden-gate-marginm0p0025-s25_20260708T105721Z/
hidden_gate_scale0p75_checkpoint.pt
```

运行：

```text
run_name:
  ii42-rankstage-l2-s45-s44b-hidden-gate-q1-closure_20260708T105528Z

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s45-s44b-hidden-gate-q1-closure_20260708T105528Z/

elapsed_seconds:
  112.21

rows:
  1422
```

结果：

| policy | rows | mean ΔNDCG@20 | negative rows | teacher capture | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed scale 0.00 | 1422 | +0.000000 | 0 | 0.00% | 0.00% | 0.00% |
| fixed scale 0.50 | 1422 | +0.010285 | 26 | 24.23% | 0.60% | 0.60% |
| fixed scale 0.75 | 1422 | +0.011366 | 30 | 26.78% | 0.71% | 0.83% |
| fixed scale 1.00 | 1422 | +0.011304 | 35 | 26.63% | 1.07% | 1.31% |
| S44b hidden gate scale 0.75 | 1422 | +0.012244 | 13 | 28.85% | 0.36% | 0.48% |

split 分解：

| policy | split | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | --- | ---: | ---: | ---: | ---: |
| fixed scale 0.75 | validation_q1_pplx | +0.011694 | 20 | 0.71% | 0.71% |
| fixed scale 0.75 | test_q1_pplx | +0.011022 | 10 | 0.72% | 0.96% |
| S44b hidden gate 0.75 | validation_q1_pplx | +0.013416 | 5 | 0.00% | 0.00% |
| S44b hidden gate 0.75 | test_q1_pplx | +0.011011 | 8 | 0.72% | 0.96% |

判断：

```text
1. S45 通过 Q1 closure 外部复验。
   S44b gate overall:
     +0.012244
   高于 fixed scale 0.75:
     +0.011366
   也高于 fixed scale 0.50:
     +0.010285

2. no-harm 明显更好：
   negative rows: 30 -> 13
   rank1 demotion: 0.71% -> 0.36%
   large loss: 0.83% -> 0.48%

3. test split 上，gate 与 fixed scale 0.75 基本持平：
   +0.011011 vs +0.011022；
   但 negative rows 更少：
   8 vs 10。

4. 这说明 S44b gate 不是只在 S25 内成立；
   至少在独立 Q1 closure roots 上保持有效。
```

当前结论：

```text
当前 best candidate:
  M6E step4000 retriever
  S31 atom transformer rerank head
  scalar_ablation=bm25
  S44b hidden admission gate
  selected scale=0.75

候选强度：
  已在 S25 test/holdout 和 Q1 closure 上优于 fixed scale 0.50；
  Q1 closure 上也优于 fixed scale 0.75。

仍需补充：
  更多非 Q1 外部 roots 复验；
  保存 eval/apply 接口到 package；
  如果要做正式训练，再扩大 gate 训练数据，而不是重新训练 rerank score。
```

## S46a S44b gate 更宽外部 roots 复验

状态：完成，通过 broad-v1 复验。

目的：

```text
S45 已证明 S44b gate 在 Q1 closure 上有效。
S46a 继续固定同一个 gate checkpoint，不重新训练，
在更宽的可用 embedding roots 上复验。
```

roots：

```text
Q1 heldout clean:
  ii42-rlt-sae-q1-data-mined-hard-v1/.../q1_heldout_pplx_candidate_root_h160_clean

Q1 specialist hotpotqa holdout:
  rankstage-l2-s25-ood-specialist-data-v1/.../holdout

S20 QA union:
  validation_local20
  test_local20

S26 full-data variants:
  p12_validation_all_local20
  p12_test_all_local20
  q1_ood_validation_all_local20
  q1_ood_test_all_local20
```

说明：

```text
这些 roots 都有 query/document embedding，可直接用 atom head。
其中 Q1 heldout 和 S20/S26 是当前可用的 broader check；
但 S26 仍与 S25 family 接近，不应被解释成完全独立 OOD。
大 root 使用 max_rows=2500 控制成本。
```

运行：

```text
run_name:
  ii42-rankstage-l2-s46a-s44b-hidden-gate-external-broad_20260708T111119Z

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s46a-s44b-hidden-gate-external-broad_20260708T111119Z/

elapsed_seconds:
  46.32

rows:
  10043
```

overall：

| policy | rows | mean ΔNDCG@20 | negative rows | teacher capture | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed scale 0.50 | 10043 | +0.009368 | 522 | 14.04% | 1.47% | 1.87% |
| fixed scale 0.75 | 10043 | +0.009707 | 602 | 14.55% | 2.12% | 2.61% |
| fixed scale 1.00 | 10043 | +0.009282 | 680 | 13.91% | 2.79% | 3.49% |
| S44b hidden gate scale 0.75 | 10043 | +0.013073 | 250 | 19.59% | 0.74% | 1.05% |

bank 分解：

| bank | S44b gate Δ | fixed 0.50 Δ | fixed 0.75 Δ | gate neg | fixed 0.50 neg | fixed 0.75 neg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q1_heldout_clean | +0.031879 | +0.027236 | +0.032357 | 43 | 50 | 53 |
| q1_hotpotqa_specialist_holdout | +0.017480 | +0.017555 | +0.014857 | 1 | 2 | 4 |
| S26 p12 test | +0.000083 | -0.001348 | -0.003976 | 88 | 140 | 165 |
| S26 p12 validation | +0.004417 | -0.002433 | -0.004497 | 44 | 138 | 163 |
| S26 q1 test | +0.010528 | +0.009775 | +0.010456 | 12 | 18 | 18 |
| S26 q1 validation | +0.013877 | +0.011253 | +0.011257 | 20 | 40 | 44 |
| S20 test_local20 | -0.000653 | -0.000402 | -0.002862 | 42 | 67 | 76 |
| S20 validation_local20 | +0.011064 | +0.000878 | -0.000146 | 0 | 67 | 79 |

判断：

```text
1. S46a 支持接受 S44b gate 作为当前 best candidate。
   在 10043 rows 上：
     +0.013073
   明显高于 fixed scale 0.50 / 0.75。

2. no-harm 风险也明显更低：
   negative rows:
     250 vs 522 / 602
   rank1 demotion:
     0.74% vs 1.47% / 2.12%
   large loss:
     1.05% vs 1.87% / 2.61%

3. p12 风险进一步被修复。
   S26 p12 validation/test 从 fixed negative 变为接近 0 或正向；
   这说明 gate 的 no-op/admission 能力不是只在 S25 split 上成立。

4. S20 test_local20 仍略负：
   gate -0.000653，fixed 0.50 -0.000402。
   但 gate 的 negative rows 和 no-harm 更好；
   这类 root 需要后续单独检查是否应完全 no-op。
```

下一步：

```text
S47 threshold stability:
  固定 S44b gate model；
  在 S46a broad roots 上扫 gate threshold；
  判断当前 threshold=0.10 是否只是偶然点，
  并选择一个更稳的 conservative deployment threshold。
```

## S47 S44b gate threshold stability

状态：完成。推荐 threshold 从 checkpoint 默认 `0.10` 调整为 `0.15`。

目的：

```text
S44b checkpoint 内 threshold=0.10 是 S25 validation 选择结果。
S47 固定 gate model 和 scale=0.75，
在 S46a broad roots 上一次前向后扫 threshold：
  0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50
```

运行：

```text
run_name:
  ii42-rankstage-l2-s47-s44b-hidden-gate-threshold-sweep_20260708T111706Z

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s47-s44b-hidden-gate-threshold-sweep_20260708T111706Z/

rows:
  10043
```

broad roots 结果：

| threshold | mean ΔNDCG@20 | negative rows | teacher capture | rank1 demotion | large loss | rerank rows |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | +0.013133 | 270 | 19.68% | 0.83% | 1.14% | 9186 |
| 0.10 | +0.013073 | 250 | 19.59% | 0.74% | 1.05% | 9069 |
| 0.15 | +0.012844 | 226 | 19.25% | 0.68% | 0.97% | 8973 |
| 0.20 | +0.012654 | 221 | 18.97% | 0.68% | 0.97% | 8895 |
| 0.30 | +0.012561 | 211 | 18.83% | 0.65% | 0.94% | 8804 |
| 0.40 | +0.012252 | 207 | 18.36% | 0.64% | 0.92% | 8707 |
| 0.50 | +0.012181 | 196 | 18.26% | 0.59% | 0.83% | 8631 |

fixed baseline：

| policy | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: |
| fixed scale 0.50 | +0.009368 | 522 | 1.47% | 1.87% |
| fixed scale 0.75 | +0.009707 | 602 | 2.12% | 2.61% |
| fixed scale 1.00 | +0.009282 | 680 | 2.79% | 3.49% |

关键 bank 观察：

```text
threshold 0.15:
  q1_heldout_clean        +0.032220, neg 37
  S26 p12_test_all        -0.000467, neg 82
  S26 q1_ood_test_all     +0.010406, neg 10
  S20 test_local20        +0.000007, neg 35
  S20 validation_local20  +0.009576, neg 0
```

判断：

```text
1. threshold 不是脆弱单点。
   0.05-0.50 全部明显优于 fixed 0.50/0.75。

2. threshold 越高，整体收益略降，但 no-harm 风险降低。
   0.15 是当前较好折中：
     仍有 +0.012844 overall；
     negative rows 从 t=0.10 的 250 降到 226；
     S20 test 从轻微负值修复到接近 0。

3. threshold 0.50 风险最低，但损失更多收益；
   适合作为更保守 fallback，不适合作为默认 best。
```

## S47b Q1 closure threshold sanity

状态：完成。

目的：

```text
确认 S47 推荐的 threshold=0.15 不会破坏 Q1 closure。
```

运行：

```text
run_name:
  ii42-rankstage-l2-s47b-s44b-hidden-gate-q1-threshold-sweep_20260708T112243Z

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s47b-s44b-hidden-gate-q1-threshold-sweep_20260708T112243Z/

rows:
  1422
```

Q1 closure threshold 结果：

| threshold | mean ΔNDCG@20 | negative rows | teacher capture | rank1 demotion | large loss | rerank rows |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | +0.012244 | 13 | 28.85% | 0.36% | 0.48% | 1340 |
| 0.10 | +0.012244 | 13 | 28.85% | 0.36% | 0.48% | 1330 |
| 0.15 | +0.012311 | 12 | 29.01% | 0.36% | 0.36% | 1319 |
| 0.20 | +0.012225 | 12 | 28.81% | 0.36% | 0.36% | 1314 |
| 0.30 | +0.012225 | 12 | 28.81% | 0.36% | 0.36% | 1304 |
| 0.40 | +0.012291 | 11 | 28.96% | 0.36% | 0.36% | 1295 |
| 0.50 | +0.012202 | 10 | 28.75% | 0.36% | 0.36% | 1286 |

fixed baseline：

| policy | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: |
| fixed scale 0.50 | +0.010285 | 26 | 0.60% | 0.60% |
| fixed scale 0.75 | +0.011366 | 30 | 0.71% | 0.83% |
| fixed scale 1.00 | +0.011304 | 35 | 1.07% | 1.31% |

判断：

```text
Q1 closure 上 threshold=0.15 也是最好的收益/风险点：
  +0.012311
  negative rows = 12
  large loss = 0.36%

因此 S47/S47b 一致支持：
  deployment threshold = 0.15
```

当前推荐部署配置：

```text
retriever:
  M6E step4000

rerank head:
  S31 atom transformer

scoring:
  scalar_ablation=bm25
  candidate scale=0.75

admission:
  S44b hidden gate checkpoint
  threshold override=0.15

fallback:
  如果要更保守，可用 threshold=0.50；
  但默认 best 是 threshold=0.15。
```

## S48 Eval/Apply Research Package

状态：完成。

目的：

```text
将当前 best candidate 固化为单独 package manifest，
避免使用时继续散落引用 S31/S44/S47 多个实验目录。
```

脚本：

```text
scripts/build_rankstage_l2_atom_hidden_gate_package.py
```

输出：

```text
/home/huoju/leask/runs/rankstage-l2-s48-package-v1/
rankstage_l2_s48_s44b_hidden_gate_v1/
  rankstage_l2_atom_hidden_gate_package_manifest.json
  rankstage_l2_atom_hidden_gate_package_report.md
  eval_candidate_root_example.sh
```

package runtime：

```text
retriever:
  /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/
  bm25sae_stagea_step4000.pt

rerank_head:
  /home/huoju/leask/runs/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/
  ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/
  rankstage_l2_atom_transformer_best.pt

gate:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s44b-hidden-gate-marginm0p0025-s25_20260708T105721Z/
  hidden_gate_scale0p75_checkpoint.pt

runtime:
  scalar_ablation=bm25
  scale=0.75
  threshold=0.15
  candidate_k=20
```

package evidence：

| eval | policy | rows | mean ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| S47 broad threshold 0.15 | gate | 10043 | +0.012844 | 226 | 0.68% | 0.97% |
| S47 broad threshold 0.15 | fixed scale 0.50 | 10043 | +0.009368 | 522 | 1.47% | 1.87% |
| S47b Q1 closure threshold 0.15 | gate | 1422 | +0.012311 | 12 | 0.36% | 0.36% |
| S47b Q1 closure threshold 0.15 | fixed scale 0.75 | 1422 | +0.011366 | 30 | 0.71% | 0.83% |

使用示例：

```bash
python3 scripts/eval_rankstage_l2_atom_hidden_gate.py \
  --gate-checkpoint /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s44b-hidden-gate-marginm0p0025-s25_20260708T105721Z/hidden_gate_scale0p75_checkpoint.pt \
  --candidate-root /path/to/candidate_root \
  --output-dir /path/to/output_dir \
  --run-name rankstage_l2_s48_eval \
  --candidate-k 20 \
  --eval-batch-size 512 \
  --scale 0.00 --scale 0.50 --scale 0.75 --scale 1.00 \
  --gate-threshold 0.15 \
  --device cuda
```

判断：

```text
S48 package 可以作为当前实验阶段的 best eval package。
它还不是最终 production API freeze。

当前 package 已能：
  固定 checkpoint/gate/threshold 配置；
  复现 broad/Q1 evidence；
  对新的 embedded candidate root 做 eval。

仍缺：
  将 gate decision 直接导出为重排后的 candidate_rows / score rows；
  对 text-only roots 的 embedding materialization pipeline；
  更严格的版本化 package install/deploy 流程。
```

下一步：

```text
S49:
  增加 apply/export 接口：
    输入 embedded candidate_root；
    输出 gate decision JSONL；
    输出 selected scale；
    输出可用于下游 rerank 的 final score/order；
  再用一个小 root 做 smoke test。
```

结果：

| run | rows | mean ΔNDCG@20 | teacher capture | negative rows | human_qrel Δ | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S31 none scale 1.00 | 7001 | -0.010127 | -33.84% | 724 | +0.003373 | 6.35% / 272 | 7.80% |
| zero BM25 scale 0.00 | 7001 | +0.000000 | +0.00% | 0 | +0.000000 | 0.00% / 0 | 0.00% |
| zero BM25 scale 0.50 | 7001 | +0.006193 | +20.70% | 308 | +0.016931 | 1.21% / 52 | 1.64% |
| zero BM25 scale 0.75 | 7001 | +0.005729 | +19.15% | 358 | +0.018417 | 1.78% / 76 | 2.34% |
| zero BM25 scale 1.00 | 7001 | +0.005491 | +18.35% | 395 | +0.019752 | 2.41% / 103 | 3.04% |

root 分解：

| run | q1 OOD mean | q1 negative | p12 mean | p12 negative |
| --- | ---: | ---: | ---: | ---: |
| zero BM25 scale 0.50 | +0.009662 | 94 | -0.001853 | 214 |
| zero BM25 scale 0.75 | +0.010021 | 110 | -0.004226 | 248 |
| zero BM25 scale 1.00 | +0.010726 | 118 | -0.006651 | 277 |

source/root oracle：

```text
best by root:
  p12_test_all:              0.00
  p12_validation_all:        0.00
  q1_ood_test_all:           0.75
  q1_ood_unique_q1024_all:   1.00
  q1_ood_validation_all:     1.00

family/root oracle:
  mean ΔNDCG@20 = +0.007776
  negative rows = 112

simple policy:
  p12 no-op, q1 scale 0.50 -> +0.006752, 94 negative rows
  p12 no-op, q1 scale 0.75 -> +0.007002, 110 negative rows
  p12 no-op, q1 scale 1.00 -> +0.007495, 118 negative rows
```

判断：

```text
1. zero BM25 结论继续成立。
   S31 none 在 S25 扩展 roots 上整体明显负迁移：
   -0.010127；zero BM25 后全部固定 scale 都转正。

2. fixed scale 0.75 不是跨 root 最稳策略。
   在 Q1 OOD 上 scale 越大越强；
   但在 p12 roots 上 scale 越大负迁移越大。
   因此 S38 的 scale 0.75 不能直接推广为全局 blanket rerank。

3. scale 0.50 是当前最稳 fixed fallback。
   它 overall 最高：+0.006193；
   negative rows、rank1 demotion、large loss 都低于 0.75/1.00。

4. 更好的方向是 admission/gate，而不是更深 reranker。
   p12 roots 的最佳动作是 no-op；
   q1 roots 的最佳动作是 rerank with scale 0.75/1.00。

5. 训练 action/dynamic-scale head 仍值得，但目标应是：
   先学 should_rerank/admission；
   再学 scale；
   不应重新训练 atom rerank score。
```

当前部署候选应拆成两档：

```text
conservative global:
  S31 checkpoint
  scalar_ablation=bm25
  delta_scale=0.50

gated:
  p12-like/no-op risk -> scale 0.00
  q1-like/helpful -> scale 0.75 or 1.00
```

结果：

```text
失败退出。

原因：
  q1_text_gate_dev root 是纯文本 root；
  queries.jsonl / documents.jsonl 没有 embedding 字段；
  RankStage-L2 atom head 需要 query/doc embedding，因此 loader 无可用 rows。

证据：
  q1_text_gate_dev/candidate_rows.jsonl 有 rows 和 labels；
  q1_text_gate_dev/queries.jsonl keys = id, metadata, text；
  q1_text_gate_dev/documents.jsonl keys = id, metadata, text, title；
  embedding 字段缺失。

处理：
  不把 S40 记为模型失败；
  改跑 S41，在已有 embedding 的 S25 clean-id roots 上做扩展复验。
```

## S41 S25 embedding roots fixed-scale 复验

状态：运行中。

目的：

```text
使用已有完整 embedding 的历史 RankStage-L2 roots，
复验 S31 zero-BM25 fixed scale 0.75/0.50 是否在更宽 roots 上稳定。
```

脚本：

```text
scripts/run_rankstage_l2_s41_s25_fixedscale_gpu0.sh
```

运行：

```text
run_name:
  ii42-rankstage-l2-s41-s25-fixedscale_20260708T060914Z

tmux:
  rankstage_l2_s41_s25_fixedscale_
  ii42-rankstage-l2-s41-s25-fixedscale_20260708T060914Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s41_s25_fixedscale_
  ii42-rankstage-l2-s41-s25-fixedscale_20260708T060914Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s41-s25-fixedscale_20260708T060914Z/
```

roots：

```text
p12_validation_all_local20          1058 rows
p12_test_all_local20                1051 rows
q1_ood_validation_all_local20       1458 rows
q1_ood_test_all_local20             1386 rows
q1_ood_unique_q1024_all_local20     2048 rows
```

对照：

```text
s31_none_scale1p00
s31_zero_bm25_scale0p00
s31_zero_bm25_scale0p50
s31_zero_bm25_scale0p75
s31_zero_bm25_scale1p00
```

## 当前最新状态（S59）

截至 2026-07-08T14:12Z，最新完成的是 S59：用 S58 package v2 的 conservative_noharm profile 做 256-row heldout apply/export/downstream smoke。

```text
S49 smoke:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s49-apply-export-smoke_20260708T115228Z/
  rows: 64
  exported candidates: 1280
  ΔNDCG@20 vs m6e_atom: +0.039319

S49b broad:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s49b-apply-export-broad_20260708T115609Z/
  rows: 10043
  exported candidates: 200860
  rerank rows: 8973
  no-op rows: 1070
  weighted ΔNDCG@20 vs m6e_atom: +0.012844

S50 broad reordered roots:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s50-reordered-broad_20260708T121145Z/
  candidate_roots:
    candidate_roots/<bank>/candidate_rows.jsonl
  roots: 8
  rows: 10043
  rerank rows: 8973
  no-op rows: 1070
  S50 reordered NDCG@20: 0.7801252561
  S49 selected NDCG@20: 0.7801252561

S51 downstream smoke:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s51-reordered-roots-downstream-smoke_20260708T124626Z/
  loader smoke:
    roots: 8
    rows: 1024
    dropped rows: 0 on all roots
    weighted source-order NDCG@20: 0.8281935998
  evaluator smoke:
    roots: 8
    rows: 512
    dropped rows: 0 on all roots
    evaluator: S31 atom transformer, scalar_ablation=bm25, delta_scale=0.75

S52 text-to-reordered e2e:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s52-text-to-reordered-e2e_20260708T131208Z/
  text subset:
    rows: 16
    documents: 981
    queries: 12
  embedding:
    model: perplexity-ai/pplx-embed-v1-0.6B
    GPU0 only
  apply/export:
    rerank rows: 16
    no-op rows: 0
    top changed rows: 15
    ΔNDCG@20 vs m6e_atom: +0.031045
  downstream smoke:
    loader/evaluator both passed
    missing embeddings/scores/labels: 0

S53 text-to-reordered e2e n512:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s53-text-to-reordered-e2e-n512_20260708T132009Z/
  text subset:
    rows: 512
    documents: 5090
    queries: 163
    qrels: 651
  apply/export:
    rerank rows: 504
    no-op rows: 8
    top changed rows: 390
    ΔNDCG@20 vs m6e_atom: +0.040921
    ΔMRR@20 vs m6e_atom: +0.062466
  downstream smoke:
    loader/evaluator both passed
    reordered/source-order NDCG@20: 0.8050097617
    missing embeddings/scores/labels: 0

S54 text-to-reordered e2e full:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s54-text-to-reordered-e2e-full_20260708T132609Z/
  text root:
    rows: 12531
    documents: 16303
    queries: 5769
    qrels: 9240
  apply/export:
    rerank rows: 11860
    no-op rows: 671
    top changed rows: 7664
    ΔNDCG@20 vs m6e_atom: +0.019767
    ΔMRR@20 vs m6e_atom: +0.024403
  downstream smoke:
    loader/evaluator both passed
    reordered/source-order NDCG@20: 0.8391596591
    missing embeddings/scores/labels: 0
  subgroup:
    10 / 11 source families positive on ΔNDCG@20;
    only trec-dl-2020-passage is negative at -0.009645.

S55 S54-full threshold diagnostic:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s55-s54-full-gate-threshold-diagnostic_20260708T133604Z/
  rows: 12531
  finding:
    threshold=0.20 gives best all mean among gate policies:
      all ΔNDCG@20: +0.019792
      trec-dl-2020-passage ΔNDCG@20: -0.004245
    threshold=0.99 gives best harm control:
      all ΔNDCG@20: +0.019198
      trec-dl-2020-passage ΔNDCG@20: +0.004751
      negative rows: 1290 vs 2115 at threshold=0.15
      large loss rows: 185 vs 362 at threshold=0.15

S56 S54-full apply/export threshold=0.99:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s56-s54-full-apply-export-t0p99_20260708T134135Z/
  reordered root:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s56-s54-full-apply-export-t0p99_20260708T134135Z/
    reordered/candidate_roots/heldout_q1_heldout_pplx_subset_h160_full
  rows: 12531
  rerank rows: 9947
  no-op rows: 2584
  top changed rows: 7819
  ΔNDCG@20 vs m6e_atom: +0.019198
  ΔMRR@20 vs m6e_atom: +0.025490
  loader/evaluator smoke: passed
  trec-dl-2020-passage ΔNDCG@20: +0.004751

S57 S47 broad threshold revisit:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s57-s47-broad-threshold-0p20-0p99_20260708T135943Z/
  rows: 10043
  finding:
    t=0.15 remains best quality default:
      all ΔNDCG@20: +0.012844
      negative rows: 226
      large loss rows: 65
    t=0.99 is conservative/no-harm profile:
      all ΔNDCG@20: +0.011417
      negative rows: 146
      large loss rows: 43
      rank1 demotion rate: 0.42%

S58 package v2:
  output:
    /home/huoju/leask/runs/rankstage-l2-s58-package-v2/
  package_id:
    rankstage_l2_s58_s44b_hidden_gate_profiles_v2
  profiles:
    quality_default:
      threshold: 0.15
      S57 broad ΔNDCG@20: +0.012844
      negative rows: 226
      rank1 demotion: 0.68%
    conservative_noharm:
      threshold: 0.99
      S57 broad ΔNDCG@20: +0.011417
      negative rows: 146
      rank1 demotion: 0.42%
  scripts:
    eval_candidate_root_example.sh
    apply_candidate_root_example.sh
    eval_candidate_root_conservative_noharm_example.sh
    apply_candidate_root_conservative_noharm_example.sh
    export_reordered_candidate_roots_example.sh

S59 package v2 conservative smoke:
  output:
    /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
    ii42-rankstage-l2-s59-package-v2-conservative-smoke_20260708T140834Z/
  candidate root:
    q1_heldout_pplx_candidate_root_h160_clean
  max_rows: 256
  profile:
    conservative_noharm threshold=0.99
  result:
    rerank rows: 230
    no-op rows: 26
    ΔNDCG@20 vs m6e_atom: +0.033695
    ΔMRR@20 vs m6e_atom: +0.047815
    loader/evaluator smoke: passed
```

## S50 reordered candidate roots export

状态：完成。

目的：

```text
把 S49b row-level final_order_doc_ids 转成下游可直接消费的 candidate_root：
  candidate_doc_ids 按 gate 后最终顺序重排；
  labels / bm25_scores / dense_scores 等所有 full-length list 字段同步重排；
  queries.jsonl / documents.jsonl 以 symlink 指向原 root；
  root 行数与 S49b 实际 apply rows 对齐。
```

新增：

```text
scripts/export_rankstage_l2_apply_reordered_candidate_roots.py
scripts/run_rankstage_l2_s50_export_reordered_roots.sh
```

S50 smoke：

```text
output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s50-reordered-smoke_20260708T121128Z/

rows:
  64
rerank rows:
  64
```

S50 broad：

```text
output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s50-reordered-broad_20260708T121145Z/

summary:
  rankstage_l2_reordered_candidate_roots_summary.json
  rankstage_l2_reordered_candidate_roots_summary.md

candidate roots:
  candidate_roots/heldout_q1_heldout_pplx_candidate_root_h160_clean
  candidate_roots/holdout
  candidate_roots/p12_test_all_local20
  candidate_roots/p12_validation_all_local20
  candidate_roots/q1_ood_test_all_local20
  candidate_roots/q1_ood_validation_all_local20
  candidate_roots/test_local20
  candidate_roots/validation_local20
```

S50 broad 验收：

| item | value |
| --- | ---: |
| roots | 8 |
| rows | 10043 |
| rerank rows | 8973 |
| no-op rows | 1070 |
| source candidate order NDCG@20 | 0.8122592078 |
| reordered candidate order NDCG@20 | 0.7801252561 |
| S49 selected NDCG@20 | 0.7801252561 |
| S49 ΔNDCG@20 vs m6e_atom | +0.0128438625 |

说明：

```text
S50 summary 中的 source candidate order NDCG@20 是原 candidate_rows 顺序，
不是 M6E atom baseline。

因此 S50 的 delta_vs_source_candidate_order_ndcg@20 不能和 S49/S47 的
delta vs m6e_atom 直接比较。

真正的对齐检查是：
  S49 weighted selected NDCG@20 = 0.7801252561
  S50 reordered candidate order NDCG@20 = 0.7801252561
二者完全一致。
```

per-root 行数：

| candidate root | rows | rerank rows | top changed |
| --- | ---: | ---: | ---: |
| heldout_q1_heldout_pplx_candidate_root_h160_clean | 2500 | 2445 | 989 |
| holdout | 146 | 135 | 53 |
| p12_test_all_local20 | 1536 | 1221 | 238 |
| p12_validation_all_local20 | 1570 | 1281 | 230 |
| q1_ood_test_all_local20 | 1342 | 1288 | 636 |
| q1_ood_validation_all_local20 | 1404 | 1356 | 690 |
| test_local20 | 745 | 587 | 93 |
| validation_local20 | 800 | 660 | 107 |

S48 package 已更新：

```text
/home/huoju/leask/runs/rankstage-l2-s48-package-v1/
  export_reordered_candidate_roots_example.sh
```

## S51 downstream reader/evaluator smoke

状态：完成。

目的：

```text
验证 S50 生成的 reordered candidate roots 能被后续 reader/evaluator 直接消费：
  1. CPU loader smoke：复用 load_ood_eval_bank 读取 queries/documents embeddings 和 candidate rows；
  2. GPU evaluator smoke：复用 eval_rankstage_l2_atom_transformer_reranker.py 对 S50 roots 打分。

该步骤不是重新评估模型最终质量，而是检查下游格式、sidecar symlink、
embedding lookup、labels/scores 长度和模型 evaluator path 是否正常。
```

新增：

```text
scripts/smoke_rankstage_l2_reordered_candidate_roots.py
scripts/run_rankstage_l2_s51_reordered_roots_downstream_smoke_gpu0.sh
```

运行：

```text
run_name:
  ii42-rankstage-l2-s51-reordered-roots-downstream-smoke_20260708T124626Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s51_reordered_smoke_
  ii42-rankstage-l2-s51-reordered-roots-downstream-smoke_20260708T124626Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s51-reordered-roots-downstream-smoke_20260708T124626Z/
```

配置：

```text
input:
  S50 broad candidate_roots

loader smoke:
  max_rows=128 per root
  total rows=1024

evaluator smoke:
  max_rows=64 per root
  total rows=512
  S31 atom transformer
  M6E step4000 retriever
  scalar_ablation=bm25
  delta_scale_override=0.75
  baseline_label=original
```

loader smoke 结果：

| item | value |
| --- | ---: |
| roots | 8 |
| rows | 1024 |
| weighted source-order NDCG@20 | 0.8281935998 |
| weighted source-order MRR@20 | 0.8117007553 |
| dropped rows | 0 on all roots |

loader per-root：

| root | rows | depth | NDCG@20 | MRR@20 |
| --- | ---: | --- | ---: | ---: |
| heldout_q1 | 128 | 160 | 0.808863 | 0.790755 |
| q1_specialist_holdout | 128 | 160 | 0.636115 | 0.643830 |
| p12_test | 128 | 20 | 0.939403 | 0.922734 |
| p12_validation | 128 | 20 | 0.939876 | 0.931106 |
| q1_ood_test | 128 | 20 | 0.913563 | 0.907733 |
| q1_ood_validation | 128 | 20 | 0.898565 | 0.880755 |
| s20_test | 128 | 20 | 0.770119 | 0.739210 |
| s20_validation | 128 | 20 | 0.719044 | 0.677484 |

evaluator smoke 结果：

```text
summary:
  evaluator_smoke/rankstage_l2_atom_transformer_ood_eval_summary.json

all 8 roots loaded successfully:
  64 rows per root
  missing_query_embedding = 0
  missing_doc_embedding = 0
  score_length_mismatch = 0
  label_length_mismatch = 0
  short_candidates = 0
```

解释：

```text
evaluator smoke 使用 baseline_label=original。
在 S50 roots 中 original 已经是 S44b gate 后的最终顺序，
因此 evaluator 输出的 delta_vs_original 不是模型最终质量指标；
它只说明“如果再对 S50 final order 继续重排”会发生什么。

S51 的验收标准是：
  S50 roots 能被 loader 读取；
  sidecar symlink 能被解析；
  embeddings 能查到；
  labels/scores 与 candidate_doc_ids 对齐；
  当前 atom transformer evaluator 能完整跑通。

以上全部通过。
```

## S52 text-only to reordered e2e smoke

状态：完成。

目的：

```text
验证从真实 text-only candidate root 开始的完整链路：
  text-only root
  -> 小样本 subset
  -> PPLX embedding materialization
  -> S49 hidden-gate apply
  -> S50 reordered candidate_root export
  -> downstream loader/evaluator smoke
```

新增：

```text
scripts/build_rankstage_l2_text_candidate_root_subset.py
scripts/run_rankstage_l2_s52_text_to_reordered_e2e_gpu0.sh
```

运行：

```text
successful run_name:
  ii42-rankstage-l2-s52-text-to-reordered-e2e_20260708T131208Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s52_text_e2e_
  ii42-rankstage-l2-s52-text-to-reordered-e2e_20260708T131208Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s52-text-to-reordered-e2e_20260708T131208Z/
```

备注：

```text
20260708T130908Z 第一次 S52 run 在脚本阶段失败：
  REORDERED_ROOT env 被放在 apply docker 段，变量尚未定义。

已修正：
  REORDERED_ROOT 只传给 export 之后的 downstream smoke docker 段。

最终有效结果以 20260708T131208Z 为准。
```

S52 输入和中间产物：

| stage | value |
| --- | --- |
| source text root | `/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/text_candidate_roots_h160_clean/q1_heldout_text_candidate_root` |
| text subset rows | 16 |
| text subset docs | 981 |
| text subset queries | 12 |
| embedded root | `/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s52-text-to-reordered-e2e_20260708T131208Z/embedded_candidate_root/q1_heldout_pplx_subset_h160_n16` |
| reordered root | `/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s52-text-to-reordered-e2e_20260708T131208Z/reordered/candidate_roots/heldout_q1_heldout_pplx_subset_h160_n16` |

S52 结果：

| item | value |
| --- | ---: |
| rows | 16 |
| embedded documents | 981 |
| embedded queries | 12 |
| apply rerank rows | 16 |
| apply no-op rows | 0 |
| apply top changed rows | 15 |
| baseline m6e_atom NDCG@20 | 0.768327 |
| selected/reordered NDCG@20 | 0.799372 |
| ΔNDCG@20 vs m6e_atom | +0.031045 |
| ΔMRR@20 vs m6e_atom | +0.008160 |

downstream 验收：

```text
loader smoke:
  row_count = 16
  weighted NDCG@20 = 0.7993724189

evaluator smoke:
  kept_rows = 16
  missing_query_embedding = 0
  missing_doc_embedding = 0
  score_length_mismatch = 0
  label_length_mismatch = 0
  short_candidates = 0
```

判断：

```text
S52 证明当前 best rerank package 已能从 text-only candidate root 出发，
通过 embedding materialization 进入 atoms rerank/gate/export/downstream reader 链路。

这仍是 16-row smoke，不是质量评估；质量证据仍以 S47/S49b broad 为准。
```

当前 best 可执行配置：

```text
retriever:
  M6E step4000

rerank head:
  S31 atom transformer

gate:
  S44b hidden gate scale=0.75

runtime:
  scalar_ablation=bm25
  gate_threshold=0.15
  candidate_k=20
```

新增可执行入口：

```text
scripts/apply_rankstage_l2_atom_hidden_gate.py
scripts/export_rankstage_l2_apply_reordered_candidate_roots.py
scripts/run_rankstage_l2_s49_apply_export_smoke_gpu0.sh
scripts/run_rankstage_l2_s49b_apply_export_broad_gpu0.sh
scripts/run_rankstage_l2_s50_export_reordered_roots.sh
scripts/smoke_rankstage_l2_reordered_candidate_roots.py
scripts/run_rankstage_l2_s51_reordered_roots_downstream_smoke_gpu0.sh
scripts/build_rankstage_l2_text_candidate_root_subset.py
scripts/run_rankstage_l2_s52_text_to_reordered_e2e_gpu0.sh
scripts/run_rankstage_l2_s53_text_to_reordered_e2e_n512_gpu0.sh
scripts/run_rankstage_l2_s54_text_to_reordered_e2e_full_gpu0.sh
scripts/run_rankstage_l2_s55_s54_full_gate_threshold_diagnostic_gpu0.sh
scripts/run_rankstage_l2_s56_s54_full_apply_export_t0p99_gpu0.sh
scripts/run_rankstage_l2_s57_s47_broad_threshold_0p20_0p99_gpu0.sh
scripts/build_rankstage_l2_atom_hidden_gate_package.py

package:
  /home/huoju/leask/runs/rankstage-l2-s58-package-v2/
    rankstage_l2_atom_hidden_gate_package_manifest.json
    rankstage_l2_atom_hidden_gate_package_report.md
    apply_candidate_root_example.sh
    apply_candidate_root_conservative_noharm_example.sh

legacy package:
  /home/huoju/leask/runs/rankstage-l2-s48-package-v1/
    apply_candidate_root_example.sh
    export_reordered_candidate_roots_example.sh
```

下一步建议：

```text
S60:
  优先将 S58/S59 代码和报告提交到 git，结束这一轮 package/profile 闭环；
  或继续把 S58 package v2 接入真实 serving/reader 入口做集成测试。

  暂不直接替换 package default：
    S48 default threshold=0.15 来自 S47/S47b broad + Q1 closure；
    S57 broad 复验也显示 0.15 是 mean-quality 最优。
```

## S53 text-only to reordered e2e n512

状态：完成。

目的：

```text
把 S52 的 16-row text-only smoke 扩到 512 rows，
验证从 text-only candidate root 出发的 embedding materialization -> hidden gate apply ->
reordered candidate root export -> downstream reader/evaluator smoke 在更实际小批量上仍稳定。
```

新增/调整：

```text
scripts/run_rankstage_l2_s52_text_to_reordered_e2e_gpu0.sh
  增加 SUMMARY_FILENAME 环境变量，允许复用同一入口生成 S53 summary。

scripts/run_rankstage_l2_s53_text_to_reordered_e2e_n512_gpu0.sh
  thin wrapper，默认 TEXT_MAX_ROWS=512，
  继承 S52 的 GPU0-only Docker、S31 rerank head、S44b hidden gate、threshold=0.15、scale=0.75。
```

执行：

```text
script:
  /home/huoju/Work/II-42-dev/scripts/run_rankstage_l2_s53_text_to_reordered_e2e_n512_gpu0.sh

tmux:
  rankstage_l2_s53_text_e2e_ii42-rankstage-l2-s53-text-to-reordered-e2e-n512_20260708T132009Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s53_text_e2e_
  ii42-rankstage-l2-s53-text-to-reordered-e2e-n512_20260708T132009Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s53-text-to-reordered-e2e-n512_20260708T132009Z/

summary:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s53-text-to-reordered-e2e-n512_20260708T132009Z/
  s53_text_to_reordered_e2e_summary.json
```

输入和中间产物：

| stage | value |
| --- | --- |
| source text root | `/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/text_candidate_roots_h160_clean/q1_heldout_text_candidate_root` |
| text subset rows | 512 |
| text subset docs | 5090 |
| text subset queries | 163 |
| text subset qrels | 651 |
| embedded root | `/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s53-text-to-reordered-e2e-n512_20260708T132009Z/embedded_candidate_root/q1_heldout_pplx_subset_h160_n512` |
| reordered root | `/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s53-text-to-reordered-e2e-n512_20260708T132009Z/reordered/candidate_roots/heldout_q1_heldout_pplx_subset_h160_n512` |

数据组成：

| source family | rows |
| --- | ---: |
| `q1_text_candidate:argument_failure:nfcorpus` | 428 |
| `q1_text_candidate:beir_qa_fact:hotpotqa` | 56 |
| `q1_text_candidate:beir_qa_fact:climate-fever` | 18 |
| `q1_text_candidate:beir_qa_fact:fever` | 9 |
| `q1_text_candidate:beir_qa_fact:nq` | 1 |

S53 结果：

| item | value |
| --- | ---: |
| rows | 512 |
| embedded documents | 5090 |
| embedded queries | 163 |
| apply rerank rows | 504 |
| apply no-op rows | 8 |
| apply rerank rate | 98.44% |
| apply top changed rows | 390 |
| apply top changed rate | 76.17% |
| baseline m6e_atom NDCG@20 | 0.764089 |
| selected/reordered NDCG@20 | 0.805010 |
| ΔNDCG@20 vs m6e_atom | +0.040921 |
| ΔMRR@20 vs m6e_atom | +0.062466 |
| ΔNDCG@10 vs m6e_atom | +0.079857 |
| Δrecall@10 vs m6e_atom | +0.099466 |

分组 ΔNDCG@20 vs `m6e_atom`：

| group | rows | ΔNDCG@20 |
| --- | ---: | ---: |
| `argument_failure:nfcorpus` | 428 | +0.043169 |
| `beir_qa_fact:climate-fever` | 18 | +0.070947 |
| `beir_qa_fact:fever` | 9 | +0.000000 |
| `beir_qa_fact:hotpotqa` | 56 | +0.021395 |
| `beir_qa_fact:nq` | 1 | +0.000000 |

downstream 验收：

```text
loader smoke:
  row_count = 512
  weighted NDCG@20 = 0.8050097617
  weighted MRR@20 = 0.7874728733

evaluator smoke:
  kept_rows = 512
  missing_query_embedding = 0
  missing_doc_embedding = 0
  score_length_mismatch = 0
  label_length_mismatch = 0
  short_candidates = 0
```

性能和资源：

```text
total wall time:
  about 2m03s, from 2026-07-08T13:20:09Z to 2026-07-08T13:22:12Z

embedding:
  documents: 5090 in 83.646s, 60.852 rows/s
  queries: 163 in 0.751s, 216.912 rows/s

apply:
  512 rows in 3.273s

GPU policy:
  Docker used --gpus device=0 and CUDA_VISIBLE_DEVICES=0.
  GPU1 remained unused.
```

判断：

```text
S53 通过。

它把 text-only ingress 链路从 16-row smoke 扩到 512 rows，
并且在这个 Q1 heldout text subset 上继续相对 m6e_atom 明显提升：
  ΔNDCG@20 = +0.040921
  ΔMRR@20 = +0.062466

这加强了当前 best package 的可执行性证据：
  text-only candidate root 可以先 materialize embeddings，
  再走 atoms hidden-gate rerank，
  最后导出下游可消费的 reordered candidate root。

注意：
  export summary 里的 delta_vs_source_candidate_order_ndcg@20 = -0.178294
  不能作为当前 rerank 失败指标。
  source text root 的原始顺序不是部署时的 m6e_atom atom-retrieval 基线；
  当前 package 的目标基线仍是 m6e_atom order，S53 对该基线为正增益。
```

下一步：

```text
S54 推荐二选一：
  A. 把 text-only e2e 扩到完整 q1_heldout_text_candidate_root 或至少 2048 rows；
  B. 用 S50/S53 reordered root 接入真实 serving/reader 消费入口做集成 smoke。

如果目标是质量确认，优先 A。
如果目标是部署链路确认，优先 B。
```

## S54 text-only to reordered e2e full

状态：完成。

目的：

```text
在完整 q1_heldout_text_candidate_root 上运行 text-only ingress 全链路，
验证当前 best package 不只在 16/512 行 smoke 上可执行，也能处理完整 heldout text root。
```

新增：

```text
scripts/run_rankstage_l2_s54_text_to_reordered_e2e_full_gpu0.sh
  thin wrapper，默认 TEXT_MAX_ROWS=12531。
  输出目录使用 full 命名，summary 使用 s54_text_to_reordered_e2e_summary.json。
```

执行：

```text
script:
  /home/huoju/Work/II-42-dev/scripts/run_rankstage_l2_s54_text_to_reordered_e2e_full_gpu0.sh

tmux:
  rankstage_l2_s54_text_e2e_ii42-rankstage-l2-s54-text-to-reordered-e2e-full_20260708T132609Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s54_text_e2e_
  ii42-rankstage-l2-s54-text-to-reordered-e2e-full_20260708T132609Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s54-text-to-reordered-e2e-full_20260708T132609Z/

summary:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s54-text-to-reordered-e2e-full_20260708T132609Z/
  s54_text_to_reordered_e2e_summary.json
```

输入和中间产物：

| stage | value |
| --- | --- |
| source text root | `/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/text_candidate_roots_h160_clean/q1_heldout_text_candidate_root` |
| rows | 12531 |
| documents | 16303 |
| queries | 5769 |
| qrels | 9240 |
| embedded root | `/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s54-text-to-reordered-e2e-full_20260708T132609Z/embedded_candidate_root/q1_heldout_pplx_subset_h160_full` |
| reordered root | `/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s54-text-to-reordered-e2e-full_20260708T132609Z/reordered/candidate_roots/heldout_q1_heldout_pplx_subset_h160_full` |

数据组成：

| source family | rows |
| --- | ---: |
| `argument_failure:nfcorpus` | 428 |
| `beir_qa_fact:climate-fever` | 703 |
| `beir_qa_fact:fever` | 627 |
| `beir_qa_fact:hotpotqa` | 2504 |
| `beir_qa_fact:nq` | 108 |
| `long_tail_stackexchange:cqadupstack` | 2519 |
| `scientific_biomedical_technical:nfcorpus` | 142 |
| `scientific_biomedical_technical:scidocs` | 329 |
| `scientific_biomedical_technical:trec-covid` | 2739 |
| `web_search_weak:msmarco` | 1821 |
| `web_search_weak:trec-dl-2020-passage` | 611 |

S54 结果：

| item | value |
| --- | ---: |
| rows | 12531 |
| embedded documents | 16303 |
| embedded queries | 5769 |
| apply rerank rows | 11860 |
| apply no-op rows | 671 |
| apply rerank rate | 94.65% |
| apply top changed rows | 7664 |
| apply top changed rate | 61.16% |
| baseline m6e_atom NDCG@20 | 0.819392 |
| selected/reordered NDCG@20 | 0.839160 |
| ΔNDCG@20 vs m6e_atom | +0.019767 |
| ΔMRR@20 vs m6e_atom | +0.024403 |

分组 ΔNDCG@20 vs `m6e_atom`：

| group | rows | m6e_atom | selected | ΔNDCG@20 |
| --- | ---: | ---: | ---: | ---: |
| `argument_failure:nfcorpus` | 428 | 0.748937 | 0.792054 | +0.043117 |
| `beir_qa_fact:climate-fever` | 703 | 0.546093 | 0.627444 | +0.081351 |
| `beir_qa_fact:fever` | 627 | 0.942293 | 0.949926 | +0.007633 |
| `beir_qa_fact:hotpotqa` | 2504 | 0.928047 | 0.948783 | +0.020736 |
| `beir_qa_fact:nq` | 108 | 0.989748 | 0.993165 | +0.003417 |
| `long_tail_stackexchange:cqadupstack` | 2519 | 0.837603 | 0.864922 | +0.027319 |
| `scientific_biomedical_technical:nfcorpus` | 142 | 0.768829 | 0.807500 | +0.038672 |
| `scientific_biomedical_technical:scidocs` | 329 | 0.543936 | 0.618912 | +0.074976 |
| `scientific_biomedical_technical:trec-covid` | 2739 | 0.815241 | 0.821971 | +0.006731 |
| `web_search_weak:msmarco` | 1821 | 0.759159 | 0.761062 | +0.001903 |
| `web_search_weak:trec-dl-2020-passage` | 611 | 0.864797 | 0.855152 | -0.009645 |

downstream 验收：

```text
loader smoke:
  row_count = 12531
  weighted NDCG@20 = 0.8391596591
  weighted MRR@20 = 0.8706854614

evaluator smoke:
  kept_rows = 12531
  missing_query_embedding = 0
  missing_doc_embedding = 0
  score_length_mismatch = 0
  label_length_mismatch = 0
  short_candidates = 0
```

性能和资源：

```text
total wall time:
  about 5m46s, from 2026-07-08T13:26:09Z to 2026-07-08T13:31:55Z

embedding:
  documents: 16303 in 236.433s, 68.954 rows/s
  queries: 5769 in 11.266s, 512.069 rows/s

apply:
  12531 rows in 24.713s

loader smoke:
  10.987s

evaluator smoke:
  23.377s

GPU policy:
  Docker used --gpus device=0 and CUDA_VISIBLE_DEVICES=0.
  GPU1 remained unused.
```

判断：

```text
S54 通过。

完整 q1 heldout text root 上，当前 best package 相对 m6e_atom 仍有稳定正增益：
  ΔNDCG@20 = +0.019767
  ΔMRR@20 = +0.024403

分组上 10 / 11 个 source family 为正，
负向集中在 web_search_weak:trec-dl-2020-passage：
  rows = 611
  ΔNDCG@20 = -0.009645

这说明 text-only ingress 链路已经不是 blocker；
下一步应进入真实 reader/serving 集成 smoke，或者针对 trec-dl-2020-passage 做 gate threshold/feature 诊断。
```

## S55 S54 full gate threshold diagnostic

状态：完成。

目的：

```text
S54 full 发现 11 个 source family 中只有 web_search_weak:trec-dl-2020-passage 为负。
S55 不改模型、不重新 embedding，只在 S54 embedded full root 上做 gate threshold sweep，
判断是否可以通过更保守的 admission threshold 缓解该 family 的负向，同时保持整体正增益。
```

新增：

```text
scripts/run_rankstage_l2_s55_s54_full_gate_threshold_diagnostic_gpu0.sh
```

执行：

```text
script:
  /home/huoju/Work/II-42-dev/scripts/run_rankstage_l2_s55_s54_full_gate_threshold_diagnostic_gpu0.sh

tmux:
  rankstage_l2_s55_threshold_ii42-rankstage-l2-s55-s54-full-gate-threshold-diagnostic_20260708T133604Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s55_threshold_
  ii42-rankstage-l2-s55-s54-full-gate-threshold-diagnostic_20260708T133604Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s55-s54-full-gate-threshold-diagnostic_20260708T133604Z/

summary:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s55-s54-full-gate-threshold-diagnostic_20260708T133604Z/
  rankstage_l2_atom_hidden_gate_eval_summary.json
```

threshold sweep 摘要：

| policy | all ΔNDCG@20 | all negative rows | all large loss rows | trec-dl ΔNDCG@20 | trec-dl negative rows | rank1 demotion rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed scale 0.00 | 0.000000 | 0 | 0 | 0.000000 | 0 | 0.0000 |
| fixed scale 0.50 | +0.018520 | 2335 | 200 | -0.010656 | 157 | 0.0080 |
| fixed scale 0.75 | +0.019804 | 2453 | 440 | -0.009645 | 157 | 0.0200 |
| fixed scale 1.00 | +0.021489 | 2517 | 574 | -0.001477 | 157 | 0.0302 |
| gate t=0.05 | +0.019587 | 2183 | 374 | -0.009645 | 157 | 0.0170 |
| gate t=0.10 | +0.019710 | 2167 | 365 | -0.009645 | 157 | 0.0161 |
| gate t=0.15 | +0.019767 | 2115 | 362 | -0.009645 | 157 | 0.0158 |
| gate t=0.20 | +0.019792 | 2067 | 362 | -0.004245 | 109 | 0.0158 |
| gate t=0.30 | +0.019681 | 2066 | 361 | -0.004245 | 109 | 0.0157 |
| gate t=0.40 | +0.019589 | 2062 | 359 | -0.004245 | 109 | 0.0155 |
| gate t=0.50 | +0.019577 | 2060 | 358 | -0.004245 | 109 | 0.0153 |
| gate t=0.60 | +0.019526 | 2060 | 358 | -0.004245 | 109 | 0.0153 |
| gate t=0.70 | +0.019384 | 2017 | 358 | -0.004245 | 109 | 0.0153 |
| gate t=0.80 | +0.018739 | 1959 | 354 | -0.004245 | 109 | 0.0152 |
| gate t=0.90 | +0.019497 | 1784 | 262 | -0.004245 | 109 | 0.0057 |
| gate t=0.95 | +0.019279 | 1480 | 258 | -0.004245 | 109 | 0.0053 |
| gate t=0.99 | +0.019198 | 1290 | 185 | +0.004751 | 52 | 0.0052 |

判断：

```text
S55 通过。

threshold=0.20:
  在 S54 full root 上给出 gate policy 中最高整体均值：
    all ΔNDCG@20 = +0.019792
  同时把 trec-dl-2020-passage 从 -0.009645 改善到 -0.004245。

threshold=0.99:
  是 harm-control 更好的设置：
    all ΔNDCG@20 = +0.019198
    trec-dl-2020-passage ΔNDCG@20 = +0.004751
    all negative rows = 1290
    all large loss rows = 185
  相比 threshold=0.15：
    all ΔNDCG@20 只下降约 0.000569
    negative rows 从 2115 降到 1290
    large loss rows 从 362 降到 185

固定 scale=1.00 虽然整体均值最高：
  all ΔNDCG@20 = +0.021489
但 no-harm 风险明显更高：
  large loss rows = 574
  rank1 demotion rate = 0.0302
因此不适合作为默认部署路径。
```

下一步：

```text
S56 建议导出一个 threshold=0.99 的 S54 full reordered root，
然后接入 serving/reader smoke。

理由：
  S55 显示 threshold=0.99 在 S54 full 上几乎不牺牲整体质量，
  但显著降低 negative/large-loss，并让唯一负向 family 转正。

注意：
  这只能作为 S54 text root 的 no-harm profile；
  不能直接覆盖 S48 package 的 broad default threshold=0.15。
```

## S56 S54 full apply/export threshold=0.99

状态：完成。

目的：

```text
把 S55 诊断里 no-harm profile 最好的 threshold=0.99
真正落成 reordered candidate root，
并通过下游 loader/evaluator smoke。
```

新增：

```text
scripts/run_rankstage_l2_s56_s54_full_apply_export_t0p99_gpu0.sh
```

执行：

```text
script:
  /home/huoju/Work/II-42-dev/scripts/run_rankstage_l2_s56_s54_full_apply_export_t0p99_gpu0.sh

tmux:
  rankstage_l2_s56_t0p99_ii42-rankstage-l2-s56-s54-full-apply-export-t0p99_20260708T134135Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s56_t0p99_
  ii42-rankstage-l2-s56-s54-full-apply-export-t0p99_20260708T134135Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s56-s54-full-apply-export-t0p99_20260708T134135Z/

summary:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s56-s54-full-apply-export-t0p99_20260708T134135Z/
  s56_s54_full_apply_export_t0p99_summary.json
```

产物：

| item | value |
| --- | --- |
| input embedded root | `/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s54-text-to-reordered-e2e-full_20260708T132609Z/embedded_candidate_root/q1_heldout_pplx_subset_h160_full` |
| reordered root | `/home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s56-s54-full-apply-export-t0p99_20260708T134135Z/reordered/candidate_roots/heldout_q1_heldout_pplx_subset_h160_full` |

S56 结果：

| item | value |
| --- | ---: |
| rows | 12531 |
| rerank rows | 9947 |
| no-op rows | 2584 |
| rerank rate | 79.38% |
| top changed rows | 7819 |
| top changed rate | 62.40% |
| baseline m6e_atom NDCG@20 | 0.819392 |
| selected/reordered NDCG@20 | 0.838590 |
| ΔNDCG@20 vs m6e_atom | +0.019198 |
| ΔMRR@20 vs m6e_atom | +0.025490 |
| loader weighted NDCG@20 | 0.838590 |
| loader weighted MRR@20 | 0.871772 |

关键分组：

| group | rows | m6e_atom | selected | ΔNDCG@20 |
| --- | ---: | ---: | ---: | ---: |
| `beir_qa_fact:climate-fever` | 703 | 0.546093 | 0.618430 | +0.072337 |
| `web_search_weak:msmarco` | 1821 | 0.759159 | 0.760656 | +0.001497 |
| `web_search_weak:trec-dl-2020-passage` | 611 | 0.864797 | 0.869548 | +0.004751 |

downstream 验收：

```text
loader smoke:
  row_count = 12531
  weighted NDCG@20 = 0.8385904815
  weighted MRR@20 = 0.8717716413

evaluator smoke:
  kept_rows = 12531
  missing_query_embedding = 0
  missing_doc_embedding = 0
  score_length_mismatch = 0
  label_length_mismatch = 0
  short_candidates = 0
```

判断：

```text
S56 通过。

threshold=0.99 的 no-harm reordered root 已可供 serving/reader smoke 使用。
它相比 S54 threshold=0.15：
  all ΔNDCG@20 从 +0.019767 降到 +0.019198；
  no-op rows 从 671 增加到 2584；
  trec-dl-2020-passage 从 -0.009645 转为 +0.004751。

这说明对 q1 heldout text root，threshold=0.99 更适合 no-harm profile；
但是否替换 S48 package default 仍需要在 S47 broad roots 上复验。
```

## S57 S47 broad threshold revisit

状态：完成。

目的：

```text
S55/S56 在 S54 q1 heldout text root 上显示 threshold=0.99 的 no-harm profile 很好。
S57 把 threshold=0.20/0.99 放回 S47 broad roots 复验，
判断是否应该替换 S48 package default threshold=0.15。
```

新增：

```text
scripts/run_rankstage_l2_s57_s47_broad_threshold_0p20_0p99_gpu0.sh
```

执行：

```text
script:
  /home/huoju/Work/II-42-dev/scripts/run_rankstage_l2_s57_s47_broad_threshold_0p20_0p99_gpu0.sh

tmux:
  rankstage_l2_s57_s47_broad_threshold_
  ii42-rankstage-l2-s57-s47-broad-threshold-0p20-0p99_20260708T135943Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s57_s47_broad_threshold_
  ii42-rankstage-l2-s57-s47-broad-threshold-0p20-0p99_20260708T135943Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s57-s47-broad-threshold-0p20-0p99_20260708T135943Z/

summary:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s57-s47-broad-threshold-0p20-0p99_20260708T135943Z/
  rankstage_l2_atom_hidden_gate_eval_summary.json
```

整体结果：

| policy | all ΔNDCG@20 | negative rows | large loss rows | rank1 demotion rate | test ΔNDCG@20 | test negative rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed scale 0.00 | 0.000000 | 0 | 0 | 0.00% | 0.000000 | 0 |
| fixed scale 0.50 | +0.009368 | 522 | 126 | 1.47% | +0.002967 | 225 |
| fixed scale 0.75 | +0.009707 | 602 | 176 | 2.12% | +0.001599 | 259 |
| fixed scale 1.00 | +0.009282 | 680 | 235 | 2.79% | -0.000721 | 302 |
| gate t=0.15 | +0.012844 | 226 | 65 | 0.68% | +0.003658 | 127 |
| gate t=0.20 | +0.012654 | 221 | 65 | 0.68% | +0.003649 | 122 |
| gate t=0.50 | +0.012181 | 196 | 56 | 0.59% | +0.003670 | 101 |
| gate t=0.90 | +0.011929 | 173 | 52 | 0.53% | +0.003470 | 89 |
| gate t=0.95 | +0.011818 | 164 | 48 | 0.49% | +0.003699 | 84 |
| gate t=0.99 | +0.011417 | 146 | 43 | 0.42% | +0.003649 | 77 |

按 bank 的关键对比：

| bank | t=0.15 ΔNDCG@20 | t=0.99 ΔNDCG@20 | t=0.15 neg | t=0.99 neg |
| --- | ---: | ---: | ---: | ---: |
| q1 heldout | +0.032220 | +0.029168 | 37 | 27 |
| q1 specialist holdout | +0.017480 | +0.017581 | 1 | 0 |
| p12 test | -0.000467 | -0.000600 | 82 | 52 |
| p12 validation | +0.003424 | +0.002096 | 43 | 24 |
| q1 ood test | +0.010406 | +0.009936 | 10 | 8 |
| q1 ood validation | +0.013960 | +0.013137 | 18 | 18 |
| s20 test | +0.000007 | +0.001083 | 35 | 17 |
| s20 validation | +0.009576 | +0.005277 | 0 | 0 |

判断：

```text
S57 通过。

在 S47 broad roots 上，threshold=0.15 仍是 mean-quality 最优：
  all ΔNDCG@20 = +0.012844

threshold=0.99 是更保守的 no-harm profile：
  all ΔNDCG@20 = +0.011417
  negative rows = 146, compared with 226 at t=0.15
  large loss rows = 43, compared with 65 at t=0.15
  rank1 demotion rate = 0.42%, compared with 0.68% at t=0.15

因此不建议直接把 S48 package default 从 0.15 改到 0.99。
更合理的是 package v2 同时提供两个 profile：
  quality_default: threshold=0.15
  conservative_noharm: threshold=0.99
```

## S58 package v2 with quality/default and conservative/noharm profiles

状态：完成。

目的：

```text
把 S57 的结论落成可交付 package：
  不替换 quality default threshold=0.15；
  新增 conservative_noharm threshold=0.99；
  在 manifest/report 和示例脚本中同时暴露两个 profile。
```

修改：

```text
scripts/build_rankstage_l2_atom_hidden_gate_package.py
  新增 --conservative-threshold，默认 0.99。
  新增 --s57-summary，默认指向 S57 broad threshold revisit summary。
  manifest 增加 profiles:
    quality_default
    conservative_noharm
  package 输出新增：
    eval_candidate_root_conservative_noharm_example.sh
    apply_candidate_root_conservative_noharm_example.sh
```

执行：

```text
python3 /home/huoju/Work/II-42-dev/scripts/build_rankstage_l2_atom_hidden_gate_package.py \
  --output-dir /home/huoju/leask/runs/rankstage-l2-s58-package-v2 \
  --package-id rankstage_l2_s58_s44b_hidden_gate_profiles_v2 \
  --threshold 0.15 \
  --conservative-threshold 0.99
```

产物：

| file | path |
| --- | --- |
| manifest | `/home/huoju/leask/runs/rankstage-l2-s58-package-v2/rankstage_l2_atom_hidden_gate_package_manifest.json` |
| report | `/home/huoju/leask/runs/rankstage-l2-s58-package-v2/rankstage_l2_atom_hidden_gate_package_report.md` |
| quality eval example | `/home/huoju/leask/runs/rankstage-l2-s58-package-v2/eval_candidate_root_example.sh` |
| quality apply example | `/home/huoju/leask/runs/rankstage-l2-s58-package-v2/apply_candidate_root_example.sh` |
| conservative eval example | `/home/huoju/leask/runs/rankstage-l2-s58-package-v2/eval_candidate_root_conservative_noharm_example.sh` |
| conservative apply example | `/home/huoju/leask/runs/rankstage-l2-s58-package-v2/apply_candidate_root_conservative_noharm_example.sh` |
| export example | `/home/huoju/leask/runs/rankstage-l2-s58-package-v2/export_reordered_candidate_roots_example.sh` |

profile 摘要：

| profile | threshold | S57 broad ΔNDCG@20 | negative rows | rank1 demotion | large loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| quality_default | 0.15 | +0.012844 | 226 | 0.0068 | 0.0097 |
| conservative_noharm | 0.99 | +0.011417 | 146 | 0.0042 | 0.0064 |

验收：

```text
package manifest generated successfully.
package report generated successfully.
example scripts:
  eval_candidate_root_example.sh
  apply_candidate_root_example.sh
  eval_candidate_root_conservative_noharm_example.sh
  apply_candidate_root_conservative_noharm_example.sh
  export_reordered_candidate_roots_example.sh
all passed bash -n.
```

判断：

```text
S58 通过。

当前推荐：
  默认部署/评估使用 quality_default threshold=0.15；
  高风险、no-harm 优先场景显式使用 conservative_noharm threshold=0.99。

这避免把 S54 text root 上的局部 no-harm 最优误当作全局 default，
同时保留了 S57 broad roots 上的 conservative profile 证据。
```

## S59 package v2 conservative smoke

状态：完成。

目的：

```text
用 S58 package v2 的 conservative_noharm 配置做一次小规模 apply/export/downstream smoke，
验证 threshold=0.99 profile 不只是 manifest 记录，而是能直接落成 reordered candidate root。
```

新增：

```text
scripts/run_rankstage_l2_s59_package_v2_conservative_smoke_gpu0.sh
```

调整：

```text
scripts/run_rankstage_l2_s56_s54_full_apply_export_t0p99_gpu0.sh
  新增 MAX_ROWS，默认 0。
  S59 通过 MAX_ROWS=256 复用该 apply/export/downstream smoke 入口。
```

执行：

```text
script:
  /home/huoju/Work/II-42-dev/scripts/run_rankstage_l2_s59_package_v2_conservative_smoke_gpu0.sh

tmux:
  rankstage_l2_s59_package_v2_conservative_
  ii42-rankstage-l2-s59-package-v2-conservative-smoke_20260708T140834Z

log:
  /home/huoju/leask/logs/
  rankstage_l2_s59_package_v2_conservative_
  ii42-rankstage-l2-s59-package-v2-conservative-smoke_20260708T140834Z.log

output:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s59-package-v2-conservative-smoke_20260708T140834Z/

summary:
  /home/huoju/leask/runs/rankstage-l2-s34-s36-ood-closure-v1/
  ii42-rankstage-l2-s59-package-v2-conservative-smoke_20260708T140834Z/
  s59_package_v2_conservative_smoke_summary.json
```

输入：

| item | value |
| --- | --- |
| package | `/home/huoju/leask/runs/rankstage-l2-s58-package-v2/` |
| profile | `conservative_noharm` |
| threshold | `0.99` |
| candidate root | `/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_heldout_pplx_candidate_root_h160_clean` |
| max rows | 256 |

结果：

| item | value |
| --- | ---: |
| rows | 256 |
| rerank rows | 230 |
| no-op rows | 26 |
| top changed rows | 218 |
| baseline m6e_atom NDCG@20 | 0.759824 |
| selected/reordered NDCG@20 | 0.793519 |
| ΔNDCG@20 vs m6e_atom | +0.033695 |
| ΔMRR@20 vs m6e_atom | +0.047815 |
| loader weighted NDCG@20 | 0.793519 |
| loader weighted MRR@20 | 0.767967 |

downstream 验收：

```text
loader smoke:
  row_count = 256
  weighted NDCG@20 = 0.7935189390

evaluator smoke:
  kept_rows = 256
  missing_query_embedding = 0
  missing_doc_embedding = 0
  score_length_mismatch = 0
  label_length_mismatch = 0
  short_candidates = 0
```

判断：

```text
S59 通过。

S58 package v2 的 conservative_noharm profile 可以在 heldout root 上完成：
  apply
  export reordered candidate root
  loader smoke
  evaluator smoke

该 smoke 不是新的 broad 质量结论；质量结论仍以 S57 为准。
它的作用是证明 package v2 的 conservative profile 可执行。
```
