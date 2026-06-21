# Q1-DATA 下一步：训练目标 noharm v1 实验计划

更新日期：2026-06-21T06:37:48Z

## 背景

`Q1-DATA H160 clean 9k`、continuation、checkpoint interpolation/soup、fusion weight、TREC qrels gate、bootstrap audit 已经给出一致结论：

```text
1. soup-b625 @ bm25w0.46 的 M311 MRR@20 提升是真实但很小；
2. NDCG@10 边缘正向；
3. R@100 / MAP@100 没有统计稳定优势；
4. TREC qrels gate 不支持 soup-b625 相对 step7000 有额外 noharm 收益；
5. 继续做数据 recipe、TREC overlay、checkpoint soup 或 fusion sweep 的边际收益很低。
```

因此下一步不再继续扩 Q1-DATA 数据增补，而是换训练目标：直接约束“头部 MRR 改善不得牺牲 BM25/qrel 已经能覆盖的 positives”。

## 目标

验证现有 trainer 里的 `bm25_noharm_pairwise_loss` 是否能把当前收益形态从：

```text
少数 query MRR 改善 + R@100/MAP 不稳定
```

推进到：

```text
MRR@20 维持或提升，同时 R@100/MAP 不低于 step7000 和当前 soup-b625@0.46
```

本轮是短门槛实验，不进入长训。

## 固定条件

```text
remote=100.86.174.112
GPU=GPU0 only
forbidden=GPU1
execution=tmux detached session
train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_train_pplx_candidate_root_h160_clean
eval_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
init=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt
steps=500
eval_every=250
batch_size=24
lr=2e-6
fusion_scales=frozen
initial_sae_scale=1.0
initial_bm25_scale=0.45
sae_score_mode=latent_bm25
```

## 实验矩阵

| Variant | Loss config | 目的 |
|---|---|---|
| `noharm02` | `multi_ce=0.8`, `final_bm25_noharm=0.2` | 轻量 noharm regularization，尽量不破坏已有 MRR |
| `noharm05` | `multi_ce=0.6`, `final_bm25_noharm=0.5` | 更强保护 BM25-high positives，观察是否改善 R@100/MAP |

共同 noharm 参数：

```text
bm25_noharm_min_positive=0.75
bm25_noharm_margin=0.05
bm25_noharm_top_negatives=16
```

每个 variant 训练后用 M311 full-corpus 评估：

```text
datasets=scifact,nfcorpus,fiqa
score_fusion_latent_weight=1.0
score_fusion_bm25_weight=0.45,0.46
```

## 验收标准

硬门槛：

```text
M311 macro MRR@20 >= soup-b625@0.46 - 0.0001
M311 macro R@100 >= soup-b625@0.46
M311 macro MAP@100 >= soup-b625@0.46
```

参考基线：

| Baseline | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| step7000 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| soup-b625 @0.45 | 0.572236 | 0.484793 | 0.661673 | 0.395545 |
| soup-b625 @0.46 | 0.572472 | 0.484957 | 0.661572 | 0.395548 |

停止条件：

```text
1. 如果 noharm02/noharm05 都不能同时维持 MRR 与改善 R/MAP，则当前 objective 也不解决平台期；
2. 不继续调 noharm 强度到更多点，避免退化成新一轮小参数 sweep；
3. 下一步才考虑更大改动：query-local listwise / rank-risk objective / learned calibration head。
```

## 执行记录

状态：已执行完成。

脚本：

```text
local=scripts/run_q1_h160_objective_noharm_v1_gpu0.sh
remote=/home/huoju/leask/q1_train_scripts/run_q1_h160_objective_noharm_v1_gpu0.sh
log=/home/huoju/leask/logs/q1_h160_objective_noharm_v1_gpu0.log
run_root=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-objective-noharm-v1
summary=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-objective-noharm-v1/objective_noharm_v1_summary.tsv
```

运行约束：

```text
tmux_session=q1_h160_objective_noharm_v1_gpu0
GPU policy=GPU0 only
container_guard=container_device_count 1, NVIDIA GeForce RTX 3090
GPU1=unused
```

结束后无残留 tmux session，GPU0/GPU1 均为空闲。

## 训练 gate 结果

两组 best step 都停在 250。H160 gate 已低于 clean baseline：

| Variant | Best step | Selection | Gate MRR@20 | Gate Hit@20 |
|---|---:|---:|---:|---:|
| H160 clean baseline | 2000 | 1.773577 | 0.820363 | 0.953215 |
| `noharm02` | 250 | 1.772765 | 0.820314 | 0.952450 |
| `noharm05` | 250 | 1.772712 | 0.820262 | 0.952450 |

## M311 full-corpus 结果

Macro `bm25_latent_bm25_score_fusion`：

| Variant | BM25 weight | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|---:|
| step7000 baseline | 0.45 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| soup-b625 reference | 0.46 | 0.572472 | 0.484957 | 0.661572 | 0.395548 |
| `noharm02` | 0.45 | 0.571396 | 0.484550 | 0.661159 | 0.395288 |
| `noharm02` | 0.46 | 0.571694 | 0.484795 | 0.660946 | 0.395352 |
| `noharm05` | 0.45 | 0.571415 | 0.484572 | 0.661244 | 0.395313 |
| `noharm05` | 0.46 | 0.571703 | 0.484837 | 0.660928 | 0.395389 |

Best noharm variant is `noharm05 @ bm25w0.46`, but it still fails the hard gate:

| Delta vs soup-b625@0.46 | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| `noharm05 @0.46` | -0.000769 | -0.000120 | -0.000644 | -0.000159 |

| Delta vs step7000 | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| `noharm05 @0.46` | -0.000027 | +0.000276 | -0.000512 | -0.000133 |

Per-dataset shape for `noharm05 @0.46`:

| Dataset | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| scifact | 0.679176 | 0.701458 | 0.955000 | 0.671023 |
| nfcorpus | 0.532817 | 0.334247 | 0.305879 | 0.156278 |
| fiqa | 0.503117 | 0.418805 | 0.721906 | 0.358866 |

## 结论

`bm25_noharm_pairwise_loss` 没有解决平台期问题：

```text
1. H160 gate 已经低于 clean baseline；
2. M311 MRR@20 没有超过 step7000，更明显低于 soup-b625@0.46；
3. R@100/MAP 没有被保护，反而低于 step7000 和 soup-b625；
4. 加强 noharm 权重从 0.2 到 0.5 没有改变结论。
```

因此本轮关闭为 negative result。不建议继续做更多 `bm25_noharm` 强度 sweep。

下一步如果继续“换训练目标”，应该跳出现有 noharm pairwise：

```text
1. query-local listwise / rank-risk objective：直接优化 per-query top-k metric surrogate；
2. row_pairwise_preference + NDCG-gap weighting：利用已有 explicit teacher pair 字段和 rank-weight 机制；
3. learned calibration head：冻结 SAE，只学一个轻量 scorer/calibrator，用 heldout gate 防止 R@100/MAP 退化。
```
