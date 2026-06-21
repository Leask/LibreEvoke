# Q1-DATA-MINED-HARD-v1 下一步实验计划

更新日期：2026-06-20

## 背景结论

上一轮 `Q1-DATA-MINED-HARD-v1` 已经证明：

```text
1. full WRS 可以略过 H160 clean candidate-surface gate，但 M311 full-corpus 低于 H160 clean。
2. fp_only 是最强的 candidate-surface 信号，selection=1.773886，高于 H160 clean 1.773577。
3. fp_only M311 仍低于 H160 clean，主要损失来自 scifact 和 recall。
4. missed_positive、already_good_retention 当前不值得继续长训。
5. fp_no_scifact 未过 candidate-surface，说明 scifact 退化不只是 scifact FP overlay 本身导致。
```

因此下一步不做 5k/9k 长训，只做 `high_score_false_positive` 的采样强度消融。

## 实验目标

判断 `fp_only` 的 full-corpus 退化是否来自 row_weight / WRS 强度过高。

目标不是追求 candidate-surface 单点最优，而是找到一个同时满足以下条件的配方：

```text
candidate-surface selection >= H160 clean baseline
candidate-surface BM25+SAE MRR@20 >= H160 clean baseline
M311 full-corpus macro 不低于 H160 clean，至少不能重复 scifact 大幅退化
```

## 固定条件

```text
base_root=H160 clean train/gate
overlay category=high_score_false_positive only
candidate_k=160
init=old_init
loss=multi-positive CE
weighted_row_sampling=1
train_steps=500
eval_every=250
eval_root=H160 clean gate
GPU=remote 100.86.174.112 GPU0 only
```

H160 clean baseline：

| Metric | Value |
|---|---:|
| Selection | 1.773577 |
| BM25+SAE MRR@20 | 0.820363 |
| BM25+SAE Hit@20 | 0.953215 |

fp_only previous result：

| Metric | Value |
|---|---:|
| Selection | 1.773886 |
| BM25+SAE MRR@20 | 0.821283 |
| BM25+SAE Hit@20 | 0.952603 |
| M311 macro MRR@20 | 0.566940 |
| M311 macro NDCG@10 | 0.477239 |
| M311 macro R@100 | 0.657506 |
| M311 macro MAP@100 | 0.388250 |

## 实验矩阵

| Variant | Builder args | Purpose |
|---|---|---|
| fp_scale_0p5 | `--include-categories high_score_false_positive --row-weight-scale 0.5` | 降低全部 FP row 的采样强度 |
| fp_cap_1p0 | `--include-categories high_score_false_positive --max-row-weight 1.0` | 保留 WRS，但限制过高权重 |
| fp_cap_0p8 | `--include-categories high_score_false_positive --max-row-weight 0.8` | 更强保守 cap，观察 recall/scifact 是否改善 |

## 执行顺序

1. 构建三个 H160 candidate roots。
2. 对每个 root 做独立 audit：
   - candidate length 必须为 160；
   - no-positive rows 必须为 0；
   - missing doc rows 必须为 0；
   - heldout overlap 必须为 0；
   - overlay rows 必须大于 0；
   - manifest 必须记录 `category_filters`。
3. 顺序运行三组 500-step GPU0-only WRS gate。
4. 选出 best candidate：
   - 首先要求 selection 和 BM25+SAE MRR@20 同时不低于 H160 clean；
   - 若多个通过，优先选择 Hit@20/SAE 指标更稳且 loss 不异常者；
   - 若没有通过，不跑 M311。
5. 若 best candidate 通过 gate，跑 M311 full-corpus smoke：
   - datasets: `scifact nfcorpus fiqa`
   - top_k=100
   - doc_active_k=64
   - query_active_k=32
   - max_df_ratio=0.12
   - skip_dense

## 停止条件

不进入 2k/5k/9k，除非出现以下结果：

```text
M311 macro MRR@20 >= H160 clean
M311 macro NDCG@10 >= H160 clean
M311 macro MAP@100 >= H160 clean
scifact MRR@20 退化显著小于 fp_only
```

如果所有强度消融仍低于 H160 clean，则暂停 mined-hard-v1 训练路线，改做 hard row 质量过滤或 scifact-aware gate。

## 记录要求

每个长时间任务必须记录：

```text
tmux session
完整命令
输出目录
日志路径
GPU guard 结果
summary path
最终 metric/delta
```

## 执行记录

执行脚本：

```text
local=scripts/run_q1_mined_hard_v1_h160_fp_strength_gpu0_remote.sh
remote=/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_h160_fp_strength_gpu0.sh
tmux_session=q1_mined_hard_v1_h160_fp_strength_gpu0
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_fp_strength_gpu0.log
```

三组 root 均通过 audit：candidate length 160、no-positive rows 0、missing doc rows 0、heldout overlap 0。训练均通过 GPU guard，容器内只暴露 GPU0。

Candidate-surface 结果：

| Variant | Best step | Selection | BM25+SAE MRR@20 | BM25+SAE Hit@20 | SAE MRR@20 | SAE Hit@20 | Loss | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| H160 clean baseline | 2000 | 1.773577 | 0.820363 | 0.953215 | 0.816038 | 0.959330 | 1.923408 | baseline |
| fp_only previous | 500 | 1.773886 | 0.821283 | 0.952603 | n/a | n/a | 1.735577 | previous pass |
| fp_scale_0p5 | 500 | 1.773278 | 0.820751 | 0.952527 | 0.816243 | 0.958642 | 1.425297 | fail selection |
| fp_cap_1p0 | 500 | 1.773141 | 0.820232 | 0.952909 | 0.816458 | 0.959407 | 1.528546 | fail selection/MRR |
| fp_cap_0p8 | 500 | 1.774348 | 0.821515 | 0.952832 | 0.816100 | 0.958413 | 1.443926 | pass |

只有 `fp_cap_0p8` 同时超过 H160 clean 的 selection 和 BM25+SAE MRR@20，因此按计划对它跑 M311 smoke。

M311 smoke：

```text
tmux_session=q1_mined_hard_v1_fp_cap_0p8_m311_smoke_gpu0
log=/home/huoju/leask/logs/q1_mined_hard_v1_fp_cap_0p8_m311_smoke_gpu0.log
checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-fp-strength-fp_cap_0p8-old_init-b500-wrs-500step-v1/bm25sae_stageb_best.pt
run_name=ii42-rlt-sae-q1data-h160-mined-fp-cap-0p8-b500-m311-smoke-v1
```

`fp_cap_0p8` M311 `score_fusion`：

| Dataset | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| fiqa | 0.492687 | 0.409037 | 0.718448 | 0.350577 |
| nfcorpus | 0.540182 | 0.331485 | 0.302772 | 0.156720 |
| scifact | 0.666266 | 0.690927 | 0.954333 | 0.656552 |
| macro | 0.566378 | 0.477150 | 0.658518 | 0.387950 |

Delta vs H160 clean:

| Dataset | MRR@20 Δ | NDCG@10 Δ | R@100 Δ | MAP@100 Δ |
|---|---:|---:|---:|---:|
| fiqa | -0.002588 | -0.000529 | -0.000630 | -0.000626 |
| nfcorpus | +0.003211 | -0.000529 | -0.002008 | +0.001431 |
| scifact | -0.008051 | -0.005579 | +0.000000 | -0.007974 |
| macro | -0.002476 | -0.002212 | -0.000879 | -0.002390 |

Delta vs full WRS:

| Dataset | MRR@20 Δ | NDCG@10 Δ | R@100 Δ | MAP@100 Δ |
|---|---:|---:|---:|---:|
| fiqa | -0.000829 | +0.000567 | +0.000120 | +0.000064 |
| nfcorpus | -0.000014 | +0.000638 | -0.002137 | +0.000176 |
| scifact | -0.001809 | -0.001239 | +0.000000 | -0.001601 |
| macro | -0.000884 | -0.000011 | -0.000672 | -0.000453 |

Delta vs fp_only:

| Dataset | MRR@20 Δ | NDCG@10 Δ | R@100 Δ | MAP@100 Δ |
|---|---:|---:|---:|---:|
| fiqa | -0.003291 | -0.000809 | +0.003639 | +0.000122 |
| nfcorpus | +0.000803 | +0.001131 | -0.000603 | +0.000293 |
| scifact | +0.000803 | -0.000590 | +0.000000 | -0.001314 |
| macro | -0.000562 | -0.000090 | +0.001012 | -0.000300 |

历史基线 macro delta：

| Baseline | MRR@20 Δ | NDCG@10 Δ | R@100 Δ | MAP@100 Δ |
|---|---:|---:|---:|---:|
| old_m329 | -0.003613 | -0.004952 | +0.000430 | -0.004245 |
| D1 b9000 | +0.000074 | -0.000295 | +0.000876 | -0.000623 |

## 执行结论

`fp_cap_0p8` 证明降低 FP row weight cap 可以进一步提高 candidate-surface gate，但没有解决 full-corpus macro 退化。它相对 H160 clean 仍然损失 MRR/NDCG/MAP，且 scifact MRR@20 仍退化约 0.008。

因此本计划停止在 M311 smoke，不进入 2k/5k/9k。当前 mined-hard-v1 的瓶颈已经不是单纯 WRS 强度，而更可能是：

```text
1. candidate-surface gate 缺少 scifact 覆盖；
2. FP rows 中有未标注相关项或跨域不稳定 hard negatives；
3. 共享参数训练导致 scifact full-corpus 几何退化；
4. candidate-surface selection 对 full-corpus recall/MAP 的约束不足。
```

下一步建议改为数据质量和验证协议，而不是继续调 row_weight：

```text
1. 增加 scifact mini/full-corpus gate，不能再只看 H160 clean gate。
2. 对 FP rows 做更严格过滤：排除 old reference 也高排的 doc，优先保留 D1 高排但 old 低排的 false positive。
3. 对 scifact 使用 explicit non-relevant qrels 或禁用 mined-hard 训练贡献。
4. 若继续训练，只允许先做 500-step gate + scifact M311 smoke，不能直接长训。
```
