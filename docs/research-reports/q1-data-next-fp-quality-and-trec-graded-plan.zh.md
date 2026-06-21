# Q1-DATA 下一步：FP 质量过滤与 TREC graded 校准实验计划

更新日期：2026-06-20

## 背景结论

上一轮 Q1-DATA 实验已经排除了三类简单路线：

1. 继续扩大 Q1-DATA v1 训练步数不足以证明 promotion，因为 candidate-surface 收益没有稳定迁移到 M311 full-corpus。
2. mined-hard-v1 的 `missed_positive`、append-only、row_weight strength sweep 都没有通过 M311。
3. TREC DL 显式负例简单 overlay / TREC-only CE 会推动 2019 train，但对 2020 heldout MRR 基本无帮助，还会轻微伤害 Q1 gate。

因此本轮只继续两个仍有技术依据的方向：

1. `high_score_false_positive` 的质量过滤与 scifact-aware/domain-aware 采样。
2. TREC DL 的 query-local / grade-aware pairwise 校准。

本轮仍是短门槛实验，不进入 2k/5k/9k 长训，除非短门槛和 smoke 同时过线。

## 固定资源约束

```text
remote=100.86.174.112
GPU=GPU0 only
forbidden=GPU1
execution=tmux detached session
docker GPU flags=--gpus device=0, CUDA_VISIBLE_DEVICES=0, NVIDIA_VISIBLE_DEVICES=0
```

所有脚本都依赖远端 `/home/huoju/leask/q1_train_scripts` 下的同步代码。

## 方向 A：FP 质量过滤

### 目标

验证 `high_score_false_positive` 是否在过滤掉低质量 hard negatives 后，能同时满足：

```text
candidate-surface selection >= H160 clean
candidate-surface BM25+SAE MRR@20 >= H160 clean
M311 macro MRR/NDCG/MAP 不低于 H160 clean
scifact MRR@20 不再出现约 0.008 的退化
```

H160 clean gate baseline：

| Metric | Value |
|---|---:|
| Selection | 1.773577 |
| BM25+SAE MRR@20 | 0.820363 |
| BM25+SAE Hit@20 | 0.953215 |

### 新增 builder 能力

`scripts/build_q1_mined_hard_v1.py` 新增以下过滤参数：

```text
--hard-doc-before-positive-only
--hard-doc-max-d1-fusion-rank
--hard-doc-min-d1-method-count
--require-old-reference
--max-d1-vs-old-mrr20-delta
--dataset-row-weight DATASET=WEIGHT
--max-overlay-rows-per-dataset DATASET=COUNT
```

### 实验矩阵

固定条件：

```text
base=H160 clean train/gate
category=high_score_false_positive only
candidate_k=160
init=old_init
loss=multi-positive CE
weighted_row_sampling=1
train_steps=500
eval_root=H160 clean gate
```

共同质量过滤：

```text
--hard-doc-before-positive-only
--hard-doc-max-d1-fusion-rank 20
--hard-doc-min-d1-method-count 2
--require-old-reference
--max-d1-vs-old-mrr20-delta 0.0
--max-row-weight 0.8
```

| Variant | Extra args | 目的 |
|---|---|---|
| `fp_quality_oldreg` | none | 只保留 D1 相对 old 未改善/退化 query 的高置信 FP |
| `fp_quality_scifact_light` | `--dataset-row-weight scifact=0.15` | 保留 scifact gate 信号，但显著降低 scifact 训练贡献 |
| `fp_quality_domain_cap` | `fiqa=384,nfcorpus=192,scifact=32` per-dataset cap | 控制 fiqa/nfcorpus/scifact 的 overlay 规模 |

只有同时超过 H160 clean selection 和 MRR 的 variant 才跑 M311 smoke。

## 方向 B：TREC query-local graded pairwise

### 目标

把 TREC qrels 从“普通 CE rows”改成 query-local calibration：

```text
rel=3 strong positive
rel=2 weak positive
rel=1 same-topic non-answer hard negative
rel=0 strong negative
unjudged=-1 ignored by graded pairwise
```

训练只在同一个 TREC query 的 judged candidates 内做 margin，不把 TREC qrels 当作全局普通增补数据。

### 新增训练能力

`scripts/research_sae_m130_bm25sae_stage_b_train.py` 新增默认关闭的 loss：

```text
--loss-final-graded-pairwise
--loss-sae-graded-pairwise
--graded-pairwise-positive-min-grade
--graded-pairwise-negative-max-grade
--graded-pairwise-margin
--graded-pairwise-top-negatives
--graded-pairwise-mode positive_vs_nonpositive|all_gaps
```

TREC root builder 额外写 `graded_labels`，旧的 `labels` 和 `quality_qrels` 保持原正例口径，确保旧评估语义不变。

### 实验矩阵

固定条件：

```text
root=TREC DL 2019 g01 graded standalone train
heldout=TREC DL 2020 g01 graded standalone eval
init=H160 clean checkpoint
candidate_k=160
train_steps=500
weighted_row_sampling=0
graded_pairwise_mode=positive_vs_nonpositive
positive_min_grade=2
negative_max_grade=1
margin=0.05
```

| Variant | Loss |
|---|---|
| `trec_g01_gradepair_final` | `multi_ce=0.0`, `final_graded_pairwise=1.0` |
| `trec_g01_gradepair_sae` | `multi_ce=0.0`, `sae_graded_pairwise=1.0` |
| `trec_g01_gradepair_final_ce01` | `multi_ce=0.1`, `final_graded_pairwise=0.5` |

每个 variant 都评估：

```text
TREC 2019 train movement
TREC 2020 heldout movement
Q1 H160 clean gate impact
```

## 执行脚本

```text
FP quality:
local=scripts/run_q1_data_next_fp_quality_gpu0_remote.sh
remote=/home/huoju/leask/q1_train_scripts/run_q1_data_next_fp_quality_gpu0.sh
log=/home/huoju/leask/logs/q1_data_next_fp_quality_gpu0.log

TREC graded:
local=scripts/run_q1_data_next_trec_graded_gpu0_remote.sh
remote=/home/huoju/leask/q1_train_scripts/run_q1_data_next_trec_graded_gpu0.sh
log=/home/huoju/leask/logs/q1_data_next_trec_graded_gpu0.log

Sequential launcher:
local=scripts/run_q1_data_next_two_gpu0_remote.sh
remote=/home/huoju/leask/q1_train_scripts/run_q1_data_next_two_gpu0.sh
log=/home/huoju/leask/logs/q1_data_next_two_gpu0.log
```

## 停止条件

不进入长训，除非至少一个方向满足：

```text
candidate-surface gate 过 H160 clean
M311 或 TREC 2020 heldout 有实质收益
Q1 gate 没有明显退化
scifact 不再复现 mined-hard-v1 的大幅回退
```

若两个方向都失败，则 Q1-DATA 当前阶段的结论应收敛为：

```text
Q1-DATA/H160 clean 可作为数据与评测基础设施；
当前 mined-hard/TREC qrels 增补不能作为训练 recipe；
下一步应转向 scorer/eval protocol 或更强人工/显式 qrels 数据，而不是继续采样权重消融。
```

## 执行记录

### 运行信息

```text
date=2026-06-20
remote=100.86.174.112
gpu=GPU0 only
fp_session=q1_data_next_two_gpu0
fp_log=/home/huoju/leask/logs/q1_data_next_two_gpu0.log
trec_rerun_session=q1_data_next_trec_graded_gpu0
trec_log=/home/huoju/leask/logs/q1_data_next_trec_graded_gpu0.log
```

TREC graded 首次随 sequential launcher 执行时在 root build 阶段失败：TREC DL test query id 不在默认 MSMARCO query embedding 文件中。修复方式是显式使用已有 TREC DL query embedding root：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-dl-explicit-neg-v1/trec_dl_query_embeddings_pplx
```

随后单独重跑 TREC graded，成功完成。两次运行均只使用 GPU0；GPU1 保持空闲。

### 方向 A 结果：FP 质量过滤

H160 clean gate baseline：

| Metric | Baseline |
|---|---:|
| Selection | 1.773577 |
| BM25+SAE MRR@20 | 0.820363 |

| Variant | Best step | Hit@20 | MRR@20 | Selection | Pass gate |
|---|---:|---:|---:|---:|---|
| `fp_quality_oldreg` | 250 | 0.952756 | 0.819562 | 1.772318 | no |
| `fp_quality_scifact_light` | 500 | 0.952832 | 0.818394 | 1.771226 | no |
| `fp_quality_domain_cap` | 250 | 0.952756 | 0.819562 | 1.772318 | no |

构建统计显示共同质量过滤过强：train overlay 只剩 57 rows，gate overlay 只剩 2 rows；`domain_cap` 在这个规模下等价于 `oldreg`，`scifact_light` 只改变极少数样本权重。

结论：当前严格 FP-quality recipe 不通过短门槛，不进入 M311 smoke，也不建议长训。这个结果不能否定 FP 类信号本身，但说明“只保留 before-positive、rank<=20、method_count>=2、D1 不优于 old 的高置信 FP”会把有效训练信号压得过小。

### 方向 B 结果：TREC query-local graded pairwise

Baseline from H160 clean checkpoint：

| Eval | Hit@20 | MRR@20 | Selection |
|---|---:|---:|---:|
| TREC 2019 train | 0.976744 | 0.702825 | 1.679569 |
| TREC 2020 heldout | 0.962963 | 0.672575 | 1.635538 |

Variant results：

| Variant | Eval | Hit@20 | MRR@20 | Selection |
|---|---|---:|---:|---:|
| `trec_g01_gradepair_final` | TREC 2019 train | 0.996124 | 0.801991 | 1.798115 |
| `trec_g01_gradepair_final` | TREC 2020 heldout | 0.962963 | 0.672369 | 1.635332 |
| `trec_g01_gradepair_final` | Q1 gate | 0.953215 | 0.818778 | 1.771992 |
| `trec_g01_gradepair_sae` | TREC 2019 train | 1.000000 | 0.755070 | 1.755070 |
| `trec_g01_gradepair_sae` | TREC 2020 heldout | 0.962963 | 0.672575 | 1.635538 |
| `trec_g01_gradepair_sae` | Q1 gate | 0.953291 | 0.817916 | 1.771207 |
| `trec_g01_gradepair_final_ce01` | TREC 2019 train | 1.000000 | 0.825902 | 1.825902 |
| `trec_g01_gradepair_final_ce01` | TREC 2020 heldout | 0.962963 | 0.672369 | 1.635332 |
| `trec_g01_gradepair_final_ce01` | Q1 gate | 0.953291 | 0.818355 | 1.771646 |

Q1 clean gate baseline remains:

| Metric | Baseline |
|---|---:|
| Selection | 1.773577 |
| BM25+SAE MRR@20 | 0.820363 |

结论：graded pairwise loss 能明显拟合 TREC 2019 train，尤其 `final_ce01` 把 train MRR@20 从 0.702825 提到 0.825902；但 TREC 2020 heldout 没有改善，Q1 gate 全部低于 H160 clean baseline。因此该方向也不通过短门槛，不建议纳入下一轮训练 recipe。

## 本轮结论

两个方向都没有通过进入长训的门槛：

1. FP quality 过滤后的信号过少，三组都低于 H160 clean gate。
2. TREC graded pairwise 是有效的 train-set calibration，但没有跨年泛化，并且轻微伤害 Q1 gate。

当前可确认：

```text
H160 clean 仍是当前最稳的数据 recipe baseline。
FP-quality strict gating 和 TREC query-local graded pairwise 均不应直接进入下一步长训。
下一步若继续 Q1-DATA，应转向更高覆盖的显式人工判断数据、评估协议/score calibration，或 scorer 结构本身，而不是继续围绕这些低覆盖 overlay 做权重消融。
```
