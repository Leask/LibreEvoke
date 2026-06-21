# Q1-DATA 负样本/采样 2k 实验结果

日期：2026-06-19

## 结论

本轮 E1/E2/E5 2k short-gate 已完成。三组实验都没有超过 clean D1 b2000 reference，因此按计划不扩到 5k / full-corpus。

建议下一步转向真正的 full-corpus mined hard negatives：从 M311 三域 full-corpus 检索结果中抽取 `scifact`、`nfcorpus`、`fiqa` 的高分 false positives / missed positives，构建专门的 noharm + mined-hard root，而不是继续只调现有 row_weight。

## 执行情况

远端主机：

```text
100.86.174.112
```

GPU 约束：

```text
docker --gpus device=0
CUDA_VISIBLE_DEVICES=0
NVIDIA_VISIBLE_DEVICES=0
```

串行 tmux session：

```text
q1data_e1e2e5_b2000_gpu0
```

状态：

```text
E1 finished 2026-06-19T16:58:46+00:00
E2 finished 2026-06-19T17:15:53+00:00
E5 finished before 2026-06-19T17:38:23+00:00
final GPU state: gpu0 1 MiB / 0%, gpu1 1 MiB / 0%
```

## Final Metrics

Delta 均相对 clean D1 b2000 final。

| run | complete | step | selection | d_sel | BM25+SAE MRR@20 | d_BM25+SAE | BM25+SAE hit@20 | SAE MRR@20 | d_SAE | SAE hit@20 | short gate | clean beat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| clean D1 b2000 | yes | 2000 | 1.813165 | 0.000000 | 0.850706 | 0.000000 | 0.962458 | 0.854530 | 0.000000 | 0.969037 | baseline | baseline |
| E1 weighted v1 | yes | 2000 | 1.811766 | -0.001399 | 0.850171 | -0.000536 | 0.961595 | 0.852316 | -0.002214 | 0.968837 | pass | fail |
| E2 weighted + noharm | yes | 2000 | 1.808157 | -0.005008 | 0.845832 | -0.004875 | 0.962326 | 0.851043 | -0.003487 | 0.969236 | fail | fail |
| E5 row_weight v2 | yes | 2000 | 1.810207 | -0.002958 | 0.848347 | -0.002360 | 0.961860 | 0.854126 | -0.000404 | 0.970233 | pass | fail |

## Best Events

| run | best step | selection | d_sel | BM25+SAE MRR@20 | d_BM25+SAE | BM25+SAE hit@20 | SAE MRR@20 | d_SAE | SAE hit@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 weighted v1 | 1500 | 1.812467 | -0.000698 | 0.850540 | -0.000167 | 0.961927 | 0.854607 | +0.000077 | 0.968704 |
| E2 weighted + noharm | 1000 | 1.812677 | -0.000488 | 0.850219 | -0.000488 | 0.962458 | 0.852131 | -0.002399 | 0.968904 |
| E5 row_weight v2 | 1500 | 1.813019 | -0.000146 | 0.850959 | +0.000252 | 0.962060 | 0.853672 | -0.000858 | 0.968771 |

## 判断

E1 说明现有 `row_weight` 加权采样不会崩，但 final 不赢 clean D1。

E2 的 BM25 noharm loss 没有带来净收益，final selection 刚好跌破 short gate。当前权重不建议扩展。

E5 是最接近 clean 的变体，best step 1500 的 BM25+SAE MRR@20 略高于 clean，但 selection 仍低 `0.000146`，final 又回落。因此它可作为“不过度退化”的证据，但不是 promotion candidate。

总体看，现有 Q1-DATA candidate-root 内部调采样/row_weight 的收益不足以证明能修复 full-corpus 转化问题。下一步应把 hard negatives 从 full-corpus 失败样本中直接挖出来。

## Artifacts

远端汇总：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e1e2e5-b2000-compare-v1/summary.md
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e1e2e5-b2000-compare-v1/q1data_sampling_report.json
```

训练输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e1-old_init-b2000-weighted-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e2-old_init-b2000-weighted-noharm-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-e5-old_init-b2000-weighted-v2-v1
```

日志：

```text
/home/huoju/leask/logs/q1data_e1_old_init_b2000_weighted_gpu0.log
/home/huoju/leask/logs/q1data_e2_old_init_b2000_weighted_noharm_gpu0.log
/home/huoju/leask/logs/q1data_e5_old_init_b2000_weighted_v2_gpu0.log
```
