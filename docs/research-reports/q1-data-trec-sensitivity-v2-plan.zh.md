# Q1-DATA TREC-only 可动性验证 v2 实验计划

日期：2026-06-20

## 背景

上一轮 `Q1-DATA TREC DL 显式非相关校准实验` 的结论是：

```text
1. 把 TREC DL 2019 judged negatives 作为少量 overlay 加入 H160 clean train root，不会破坏 Q1 gate；
2. 但 TREC DL 2020 heldout 指标完全没有改善；
3. rel=0、rel<=1、rel<=1 + pairwise 都没有产生可测 rank movement。
```

因此下一步不应该继续弱强度 overlay，而应先回答更基础的问题：

```text
当前 scorer / loss surface 是否能被 TREC DL judged negatives 推动？
```

如果 TREC-only 都不能让 2019 train 或 2020 heldout 有任何变化，就说明这条信号不适合进入主训练，至少需要换 objective 或 scorer 结构。

## 目标

做一个小矩阵的 overfit / sensitivity probe：

```text
1. 只用 TREC DL 2019 standalone train root 训练；
2. 用 TREC DL 2019 train root 作为训练期 eval，让 best checkpoint 按 train movement 选择；
3. 再单独评估 TREC DL 2020 heldout；
4. 最后单独评估 Q1 H160 clean gate，观察是否破坏原主任务。
```

本轮不是主配方候选，而是“能不能动”的诊断实验。

## 数据

复用上一轮已构建 root：

```text
source root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-dl-explicit-neg-v1/roots

trec_g0_ce:
  train = roots/trec_g0_ce/standalone/train
  heldout = roots/trec_g0_ce/standalone/eval

trec_g01_ce:
  train = roots/trec_g01_ce/standalone/train
  heldout = roots/trec_g01_ce/standalone/eval
```

为了避免上一轮 standalone root 的 `row_weight=0.5` 导致信号减半，本轮会生成一个轻量副本，把 TREC-only candidate rows 的 `row_weight` 改成 1.0：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g0_ce_w1/train
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g0_ce_w1/eval
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g01_ce_w1/train
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g01_ce_w1/eval
```

只复制 50MB 级别的 TREC 子集，不重算 doc embedding。

## 实验矩阵

固定条件：

```text
init_checkpoint = H160 clean best
candidate_k = 160
steps = 500
eval_every = 250
batch_size = 16
train_eval_root = TREC DL 2019 standalone train
heldout_eval_root = TREC DL 2020 standalone eval
q1_gate_eval_root = H160 clean q1_gate_dev
GPU = remote 100.86.174.112 GPU0 only
```

| Exp | Variant | Train root | Loss | Purpose |
|---|---|---|---|---|
| E1 | `trec_only_g0_ce` | `trec_g0_ce_w1/train` | CE | 测 `rel=0` negatives 是否能推动 train rank |
| E2 | `trec_only_g01_ce` | `trec_g01_ce_w1/train` | CE | 测 `rel<=1` negatives 是否能推动 train/heldout |
| E3 | `trec_only_g01_pairwise03` | `trec_g01_ce_w1/train` | CE + `final_hard_pairwise=0.30` | 测更强 pairwise 是否产生 rank movement |

## 验收判断

优先看 TREC 2019 train movement：

```text
若 TREC 2019 train BM25+SAE MRR@20 / Hit@1 无明显变化：
  判定当前 objective 对 TREC judged negatives 不敏感。
```

再看 TREC 2020 heldout：

```text
若 train 明显上升但 heldout 不动：
  说明可以过拟合 TREC 2019，但泛化信号弱，不适合直接入主配方。

若 train 和 heldout 都上升：
  才进入 overlay 强度 sweep。
```

最后看 Q1 gate：

```text
本轮 Q1 gate 不是硬门槛，但如果明显下降，说明 TREC-only 校准方向与 Q1 主任务冲突。
```

## 执行记录

状态：已执行完成。

执行时间：2026-06-20 08:55:04 UTC - 2026-06-20 09:07:27 UTC。

远端：

```text
host = 100.86.174.112
tmux session = q1_trec_sensitivity_v2_gpu0
main log = /home/huoju/leask/logs/q1_trec_sensitivity_v2_gpu0.log
run root = /home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2
incremental root storage = 235M
```

GPU 约束：

```text
所有 stage-b 调用仍通过 /home/huoju/leask/q1_train_scripts/q1_stageb_d1_gpu0.sh；
docker 参数包含 --gpus device=0、CUDA_VISIBLE_DEVICES=0、NVIDIA_VISIBLE_DEVICES=0；
容器 guard 输出 container_device_count 1；
训练中 GPU0 使用约 9.6GB，GPU1 始终 1MiB/0%；
结束后 GPU0/GPU1 均回到 1MiB。
```

本地脚本：

```text
scripts/run_q1_trec_sensitivity_v2_gpu0_remote.sh
```

### 数据 materialize

本轮没有重算 doc embedding，也没有重新扫描 62GB MSMARCO 全量 embedding。只从上一轮 TREC standalone root 复制小子集，并把 TREC-only row weight 改为 1.0：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g0_ce_w1/train
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g0_ce_w1/eval
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g01_ce_w1/train
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g01_ce_w1/eval
```

### Baseline

H160 clean checkpoint 在 Q1 gate 上的基线：

| Metric | Value |
|---|---:|
| Selection | 1.773577 |
| BM25+SAE Hit@1 | 0.756976 |
| BM25+SAE Hit@20 | 0.953215 |
| BM25+SAE MRR@20 | 0.820363 |
| SAE Hit@20 | 0.959330 |
| SAE MRR@20 | 0.816038 |

TREC 2019 train root baseline：

| Root | BM25+SAE Hit@1 | BM25+SAE Hit@20 | BM25+SAE MRR@20 | SAE MRR@20 |
|---|---:|---:|---:|---:|
| `trec_g0_ce_w1/train` | 0.626938 | 0.976744 | 0.737700 | 0.861778 |
| `trec_g01_ce_w1/train` | 0.577519 | 0.976744 | 0.702825 | 0.796930 |

TREC 2020 heldout baseline：

| Root | BM25+SAE Hit@1 | BM25+SAE Hit@20 | BM25+SAE MRR@20 | SAE MRR@20 |
|---|---:|---:|---:|---:|
| `trec_g0_ce` eval | 0.648148 | 0.962963 | 0.762551 | 0.839506 |
| `trec_g01_ce` eval | 0.537037 | 0.962963 | 0.672575 | 0.739197 |

### TREC 2019 train movement

三组 TREC-only 训练都能明显推动 TREC 2019 train root，说明这条信号不是完全不可学习。

| Variant | Best step | Train eval Hit@1 | Δ Hit@1 | Train eval Hit@20 | Δ Hit@20 | Train eval MRR@20 | Δ MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `trec_only_g0_ce` | 500 | 0.768411 | +0.141473 | 0.976744 | +0.000000 | 0.841512 | +0.103812 |
| `trec_only_g01_ce` | 500 | 0.716085 | +0.138566 | 0.998062 | +0.021318 | 0.812510 | +0.109685 |
| `trec_only_g01_pairwise03` | 500 | 0.722868 | +0.145349 | 0.998062 | +0.021318 | 0.809377 | +0.106552 |

### TREC 2020 heldout

TREC 2020 heldout 没有得到实质性 MRR 改善。Hit@20 增加约 1 个 query，但 top-rank 质量没有同步改善。

| Variant | Heldout root | Hit@1 | Hit@20 | Δ Hit@20 | MRR@20 | Δ MRR@20 | SAE MRR@20 |
|---|---|---:|---:|---:|---:|---:|---:|
| H160 baseline | `trec_g0_ce` eval | 0.648148 | 0.962963 | - | 0.762551 | - | 0.839506 |
| `trec_only_g0_ce` | `trec_g0_ce` eval | 0.648148 | 0.981481 | +0.018518 | 0.762037 | -0.000514 | 0.851852 |
| H160 baseline | `trec_g01_ce` eval | 0.537037 | 0.962963 | - | 0.672575 | - | 0.739197 |
| `trec_only_g01_ce` | `trec_g01_ce` eval | 0.537037 | 0.981481 | +0.018518 | 0.671752 | -0.000823 | 0.741498 |
| `trec_only_g01_pairwise03` | `trec_g01_ce` eval | 0.537037 | 0.981481 | +0.018518 | 0.673295 | +0.000720 | 0.750758 |

### Q1 gate impact

三组 TREC-only checkpoint 都轻微伤害 Q1 gate。幅度不大，但已经超过上一轮 overlay 的 1e-4 级噪声。

| Variant | Q1 Selection | Δ Selection | Q1 Hit@20 | Δ Hit@20 | Q1 MRR@20 | Δ MRR@20 | Q1 SAE MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| H160 clean baseline | 1.773577 | - | 0.953215 | - | 0.820363 | - | 0.816038 |
| `trec_only_g0_ce` | 1.771527 | -0.002050 | 0.953291 | +0.000076 | 0.818236 | -0.002127 | 0.817171 |
| `trec_only_g01_ce` | 1.771803 | -0.001774 | 0.953138 | -0.000077 | 0.818665 | -0.001698 | 0.817110 |
| `trec_only_g01_pairwise03` | 1.771516 | -0.002061 | 0.953215 | +0.000000 | 0.818302 | -0.002061 | 0.817077 |

### 输出目录

训练输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trec-sens-v2-trec_only_g0_ce-b500-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trec-sens-v2-trec_only_g01_ce-b500-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trec-sens-v2-trec_only_g01_pairwise03-b500-v1
```

TREC 2020 heldout eval：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trec-sens-v2-trec_only_g0_ce-heldout-trec_g0_ce-b1-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trec-sens-v2-trec_only_g01_ce-heldout-trec_g01_ce-b1-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trec-sens-v2-trec_only_g01_pairwise03-heldout-trec_g01_ce-b1-v1
```

Q1 gate eval：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trec-sens-v2-trec_only_g0_ce-q1gate-b1-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trec-sens-v2-trec_only_g01_ce-q1gate-b1-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trec-sens-v2-trec_only_g01_pairwise03-q1gate-b1-v1
```

## 结论

本轮回答了上一轮没有回答清楚的问题：TREC judged-negative 信号确实能推动当前模型，但主要表现为 TREC 2019 train overfit。

结论：

```text
1. 可动性成立：TREC 2019 train MRR@20 提升约 +0.10。
2. 泛化不足：TREC 2020 heldout MRR@20 基本不升，只有 Hit@20 多覆盖约 1 个 query。
3. 主任务冲突：Q1 gate MRR@20 下降约 0.0017-0.0021。
4. pairwise=0.30 比 CE 略好一点点，但幅度太小，不足以进入主配方。
```

因此，不建议继续做简单 overlay 强度 sweep。因为即使 TREC-only 强训练能动，也没有带来可靠 heldout MRR 改善，还会轻微损伤 Q1 gate。

更值得尝试的下一步不是“加大 TREC 权重”，而是改变目标函数：

```text
1. grade-aware objective：
   rel=3 强正，rel=2 弱正，rel=1 same-topic non-answer hard negative，rel=0 强负；

2. query-local calibration：
   只对同一个 TREC query 内的 judged positives/negatives 做 margin，不把它混成普通 CE row；

3. use-as-gate：
   继续保留 TREC DL 2020 g0/g01 作为 heldout diagnostics，而不是作为主训练增补。
```
