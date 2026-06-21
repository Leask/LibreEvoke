# Q1-DATA TREC DL 显式非相关校准实验计划

更新日期：2026-06-20

## 背景

`Q1-DATA-MINED-HARD-v1` 的 hard-negative overlay 已经证明：

```text
1. high_score_false_positive 可以改善 H160 candidate-surface；
2. 但 full-corpus M311 macro 仍低于 H160 clean；
3. scifact 退化说明 unjudged hard negatives 里可能混入未标注相关项；
4. 继续调 row_weight / WRS 强度不是主要突破口。
```

TREC DL 2019/2020 passage qrels 有 0/1/2/3 深度判断。按 NIST passage 语义，`rel=1` 是 same-topic but does not answer；本实验先把 `rel>=2` 作为正例，`rel=0` 或 `rel<=1` 作为显式负例候选，用它做一个隔离的 calibration branch。

## 目标

验证“显式非相关 qrels”是否能提供比 BEIR unjudged false positive 更干净的负例信号。

不是直接把 TREC DL 升级为新主配方，而是回答三个问题：

```text
1. 加入少量 TREC DL judged nonrelevant rows 后，Q1 H160 clean gate 是否保持不退化；
2. TREC DL 2020 heldout calibration 指标是否改善；
3. grade-1 same-topic negatives 是否比 grade-0 negatives 更有用或更危险。
```

## 数据与泄漏边界

本轮只使用 passage qrels：

```text
train calibration: TREC DL 2019 passage qrels
heldout calibration: TREC DL 2020 passage qrels
positive label: rel >= 2
explicit negative variants:
  grade0: rel == 0
  grade01: rel <= 1
```

ID 映射：

```text
query_id = beir15:msmarco:q:{raw_qid}
doc_id   = beir15:msmarco:d:{raw_pid}
```

embedding 复用：

```text
remote msmarco embedding root:
  /home/huoju/leask/runs/m150-beir-full-pplx-homeai/msmarco

Q1 H160 clean base:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean
```

不做新的 embedding，不使用 GPU 做数据预计算。root 构建只扫描已有 MS MARCO embedding JSONL，抽取 TREC DL query/doc 子集。

## 实验矩阵

所有训练都从 H160 clean best checkpoint 继续，而不是从 old Stage-A 重新训练。这是一个 post-clean calibration 实验，用来隔离 TREC DL 显式负例的影响。

固定条件：

```text
init_checkpoint = H160 clean best
base_train_root = H160 clean train
q1_eval_root = H160 clean gate_dev
candidate_k = 160
train_steps = 500
eval_every = 250
batch_size = 16
weighted_row_sampling = 1
GPU = remote 100.86.174.112 GPU0 only
```

TREC DL 2019 rows 会 append 到 Q1 H160 train root，并 repeat 24 次，使 43 个 TREC query 的采样质量接近之前 1k 级 mined overlay。TREC DL 2020 不进入训练，只用于 heldout calibration eval。

| Variant | Negatives | TREC row weight | Extra loss | Purpose |
|---|---|---:|---|---|
| `trec_g0_ce` | `rel == 0` | 0.5 | none | 最保守显式负例校准 |
| `trec_g01_ce` | `rel <= 1` | 0.5 | none | 把 same-topic non-answer 也当负例 |
| `trec_g01_pairwise` | `rel <= 1` | 0.5 | `final_hard_pairwise=0.10` | 不只靠 CE，显式拉开正例与 judged negatives |

## 验收与停止条件

先看 Q1 H160 gate：

```text
BM25+SAE MRR@20 >= H160 clean baseline - 0.0005
Selection >= H160 clean baseline - 0.0005
无明显 Hit@20 / SAE MRR collapse
```

再看 TREC DL 2020 heldout calibration：

```text
相对 H160 clean checkpoint 的 TREC DL heldout MRR@20 / Hit@20 有改善；
grade01 不得显著低于 grade0；
pairwise 不得以牺牲 Q1 gate 为代价换 TREC 改善。
```

若三组都不能同时维持 Q1 gate 并改善 TREC heldout，则结论是：TREC DL explicit negatives 可作为诊断/heldout gate，但不应直接进入下一版 Q1 主训练。

若某组通过：

```text
1. 只进入下一轮 500-step + M311 smoke；
2. 不直接启动 2k/5k/9k；
3. 必须追加 scifact-aware gate 后再考虑长训。
```

## 执行记录

状态：已执行完成。

执行时间：2026-06-20 04:28:21 UTC - 2026-06-20 05:25:54 UTC。

远端：

```text
host = 100.86.174.112
tmux session = q1_trec_dl_explicit_neg_gpu0
GPU policy = --gpus device=0, CUDA_VISIBLE_DEVICES=0, NVIDIA_VISIBLE_DEVICES=0
main log = /home/huoju/leask/logs/q1_trec_dl_explicit_negative_calibration_gpu0.log
run root = /home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-dl-explicit-neg-v1
```

本地脚本：

```text
scripts/build_q1_trec_dl_explicit_negative_roots.py
scripts/run_q1_trec_dl_explicit_negative_calibration_gpu0_remote.sh
```

执行偏差：

```text
原计划复用已有 query/doc embedding；
实际发现 /home/huoju/leask/runs/m150-beir-full-pplx-homeai/msmarco/queries.jsonl
不包含 TREC DL 2019/2020 test query id。

因此只补算了 97 条 TREC DL test query 的 pplx embedding：
  output = /home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-dl-explicit-neg-v1/trec_dl_query_embeddings_pplx/queries.jsonl
  rows = 97
  dim = 1024
  elapsed = 0.394s
  throughput = 246 rows/s

doc embedding 没有重算；仍从 62GB MSMARCO documents.jsonl 中按 id 抽取子集。
补算 query embedding 时也只暴露 GPU0；GPU1 未使用。
```

GPU 验证：

```text
所有 docker run 均使用 --gpus device=0。
每个训练容器启动后打印：
  container_device_count 1
  container_device_name NVIDIA GeForce RTX 3090

训练中采样：
  GPU0 memory ~= 9602-9604 MiB, utilization ~= 87%-94%
  GPU1 memory = 1 MiB, utilization = 0%

结束后：
  GPU0 memory = 1 MiB
  GPU1 memory = 1 MiB
```

### 数据根构建结果

存储占用：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-dl-explicit-neg-v1      4.1G
  roots/trec_g0_ce                                                       2.1G
  roots/trec_g01_ce                                                      2.1G
```

`trec_g0_ce`：

| Split | Rows | Queries | Docs | Explicit negatives | Positives | Fillers | Row weight |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 train standalone | 1,032 | 43 | 6,763 | 4,698 | 589 | 1,593 unjudged | 0.5 |
| 2020 eval standalone | 54 | 54 | 8,467 | 7,034 | 656 | 917 unjudged + 33 judged backfill | 1.0 |
| Q1 overlay train | 88,251 | 46,409 | 104,366 | +1,032 TREC rows | - | - | mean 0.879989 |

`trec_g01_ce` / `trec_g01_pairwise` 共用 `trec_g01_ce` root：

| Split | Rows | Queries | Docs | Explicit negatives | Positives | Fillers | Row weight |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 train standalone | 1,032 | 43 | 6,780 | 5,714 | 589 | 577 unjudged | 0.5 |
| 2020 eval standalone | 54 | 54 | 8,497 | 7,893 | 656 | 91 unjudged | 1.0 |
| Q1 overlay train | 88,251 | 46,409 | 104,380 | +1,032 TREC rows | - | - | mean 0.879989 |

### Baseline

H160 clean checkpoint 在 Q1 gate 上的 best event：

| Model | Step | Selection | BM25+SAE Hit@20 | BM25+SAE MRR@20 | SAE Hit@20 | SAE MRR@20 |
|---|---:|---:|---:|---:|---:|---:|
| H160 clean checkpoint | 2,000 | 1.773577 | 0.953215 | 0.820363 | 0.959330 | 0.816038 |

H160 clean checkpoint 在 TREC DL 2020 heldout 上的 baseline：

| Heldout root | BM25+SAE Hit@1 | BM25+SAE Hit@20 | BM25+SAE MRR@20 | SAE Hit@20 | SAE MRR@20 |
|---|---:|---:|---:|---:|---:|
| `trec_g0_ce` eval | 0.648148 | 0.962963 | 0.762551 | 0.962963 | 0.839506 |
| `trec_g01_ce` eval | 0.537037 | 0.962963 | 0.672575 | 0.962963 | 0.739197 |

### 训练结果

三组训练均从同一个 H160 clean best checkpoint 初始化，500 step，best step 都是 250。

| Variant | Loss | Best step | Train elapsed | Q1 Selection | Δ Selection | Q1 BM25+SAE Hit@20 | Δ Hit@20 | Q1 BM25+SAE MRR@20 | Δ MRR@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `trec_g0_ce` | CE | 250 | 939.7s | 1.773469 | -0.000108 | 0.953062 | -0.000153 | 0.820407 | +0.000044 |
| `trec_g01_ce` | CE | 250 | 941.0s | 1.773445 | -0.000132 | 0.953062 | -0.000153 | 0.820383 | +0.000020 |
| `trec_g01_pairwise` | CE + final_hard_pairwise 0.10 | 250 | 927.5s | 1.773504 | -0.000073 | 0.953062 | -0.000153 | 0.820443 | +0.000080 |

Q1 gate 结论：

```text
三组都通过“不明显退化”条件。
Selection / Hit@20 / MRR@20 的变化都在 1e-4 量级，实际可视为与 H160 clean 持平。
```

TREC DL 2020 heldout 结果：

| Variant | Heldout root | BM25+SAE Hit@1 | BM25+SAE Hit@20 | BM25+SAE MRR@20 | Δ MRR@20 vs baseline | SAE MRR@20 |
|---|---|---:|---:|---:|---:|---:|
| H160 clean baseline | `trec_g0_ce` eval | 0.648148 | 0.962963 | 0.762551 | - | 0.839506 |
| `trec_g0_ce` | `trec_g0_ce` eval | 0.648148 | 0.962963 | 0.762551 | +0.000000 | 0.839506 |
| H160 clean baseline | `trec_g01_ce` eval | 0.537037 | 0.962963 | 0.672575 | - | 0.739197 |
| `trec_g01_ce` | `trec_g01_ce` eval | 0.537037 | 0.962963 | 0.672575 | +0.000000 | 0.739197 |
| `trec_g01_pairwise` | `trec_g01_ce` eval | 0.537037 | 0.962963 | 0.672575 | +0.000000 | 0.739197 |

TREC heldout 结论：

```text
三组均没有带来 TREC DL 2020 heldout 改善。
g0、g01、g01+pairwise 的 BM25+SAE 和 SAE 指标都与 H160 clean baseline 完全相同到当前记录精度。
```

### 输出目录

训练输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160clean-trecdl-trec_g0_ce-b500-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160clean-trecdl-trec_g01_ce-b500-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160clean-trecdl-trec_g01_pairwise-b500-v1
```

TREC heldout eval 输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trecdl-h160_clean_baseline-eval-trec_g0_ce-b1-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trecdl-h160_clean_baseline-eval-trec_g01_ce-b1-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trecdl-trec_g0_ce-eval-trec_g0_ce-b1-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trecdl-trec_g01_ce-eval-trec_g01_ce-b1-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-trecdl-trec_g01_pairwise-eval-trec_g01_ce-b1-v1
```

### 最终结论

本轮显式非相关 qrels / TREC DL 单独校准实验没有证明新校准信号优于 H160 clean checkpoint：

```text
1. 好消息：少量 TREC DL judged negatives append 到 H160 clean root 后，没有破坏 Q1 gate。
2. 坏消息：TREC DL 2020 heldout 没有任何可测改善。
3. grade-1 same-topic negatives 没有比 grade-0 更有用。
4. 加 final_hard_pairwise=0.10 也没有改变 heldout 排名。
```

因此，当前配方不应进入下一版 Q1 主训练。更合理的用法是把 TREC DL judged negatives 保留为诊断 gate / calibration heldout，而不是直接作为训练增补。

若后续还要沿这个方向试，应该改变假设而不是重复同强度训练：

```text
1. 做 TREC-only 或高权重短训，确认模型是否能在 heldout 上产生任何 rank movement；
2. 若仍完全不动，说明当前 scoring surface 对这些 judged negatives 不敏感；
3. 若能动，再加入 scifact-aware gate 与 M311 smoke，防止把 qrels 语义过拟合成 web-search-only calibration。
```
