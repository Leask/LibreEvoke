# RankStage-L P9 Q1 OOD Test

更新时间：2026-07-05

## 结论

分布外测试定义：

```text
OOD source = Q1 mined-hard H160 candidate roots
baseline = each Q1 root original candidate order
rerank = qwen4_base_nofinetune + negative_log_rank alpha=0.5 + local20
policy = rerank only original top20; ranks >20 keep baseline order
```

主结果用 `q1_gate_dev` 的 q1024/surface sample。这个集合比 `q1_heldout` 更有 headroom，
因此更适合回答“rerank 对 OOD 能提高多少”：

| sample | queries | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | Δhit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| Q1 gate_dev q1024/surface | 2048 | +0.008433 | [+0.003584, +0.013918] | +0.011712 | +0.018553 | 0 / 0 / 0 |

结论：OOD 正向信号在 q1024/surface 上转为 statistically positive，但 effect size modest。
`ΔNDCG@20` 约 +0.84 个点，弱于 in-distribution RankStage-L 的约 +3.6 个点；收益仍主要
来自 Quora headroom，FEVER/HotpotQA 等 already-good 数据集被轻微打乱。因此当前结果支持
“OOD 有收益信号”，但不支持 blanket OOD deployment；需要 cohort/gate。
后续 P10 已补跑 full validation/test holdout，并确认 `dense_mean_top20 >= 0.202536`
是当前首选 OOD gate candidate。

## Runs

q1024 primary run：

```text
host = homeai
tmux_session = rankstage_l_ood_q1_gate_dev_unique_q1024_gpu0_20260705T114542Z
pane_pid = 646504
command = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_dev_unique_q1024_gpu0_20260705T114542Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_dev_unique_q1024_gpu0_20260705T114542Z.log
run_root = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_unique_q1024_20260705T114542Z
summary = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_unique_q1024_20260705T114542Z/q1_ood_summary.json
```

Earlier q256 probe, kept for comparison:

```text
host = homeai
tmux_session = rankstage_l_ood_q1_gate_dev_unique_q256_gpu0_20260705T060639Z
pane_pid = 610956
command = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_dev_unique_q256_gpu0_20260705T060639Z.command.sh
log = /home/huoju/leask/logs/rankstage_l_ood_q1_gate_dev_unique_q256_gpu0_20260705T060639Z.log
run_root = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_unique_q256_20260705T060639Z
summary = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_unique_q256_20260705T060639Z/q1_ood_summary.json
```

Data contract：

```text
source roots = q1_text_gate_dev, q1_pplx_gate_dev
raw input rows per root = 13081
unique-query rows per root = 7303
dedup rule = keep first row per query_id; do not inspect labels
sample = 1024 unique queries per surface
scored rows = 2048
scored pairs = 40960
missing query text = 0
missing doc-text queries = 0
policy violations = 0
```

Runtime：

| metric | value |
|---|---:|
| model load seconds | 21.830 |
| scoring loop seconds | 1947.492 |
| throughput | 21.032 pair/s |
| queries/s | 1.052 |

## Surface Result

Both Q1 text and Q1 PPLX roots produced the same q1024 metric deltas under this sample:

| surface | queries | baseline NDCG@20 | candidate NDCG@20 | ΔNDCG@20 | ΔNDCG@10 | ΔMRR@20 | Δhit@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| q1_pplx_gate_dev | 1024 | 0.650754 | 0.659187 | +0.008433 | +0.011712 | +0.018553 | 0.000000 |
| q1_text_gate_dev | 1024 | 0.650754 | 0.659187 | +0.008433 | +0.011712 | +0.018553 | 0.000000 |

Win/loss/tie by NDCG@20:

```text
win = 118
loss = 82
tie = 1848
```

No-harm:

```text
lost hit@20 = 0
lost hit@50 = 0
lost hit@100 = 0
```

## Dataset Breakdown

| dataset | queries | ΔNDCG@20 | note |
|---|---:|---:|---|
| quora | 642 | +0.054879 | main positive driver |
| msmarco | 158 | 0.000000 | unchanged |
| nfcorpus | 60 | -0.011052 | small negative |
| fiqa | 116 | -0.011408 | small negative |
| hotpotqa | 720 | -0.011520 | already-good rows disrupted |
| fever | 328 | -0.021165 | already-good rows disrupted |
| unknown | 24 | -0.030756 | small sample, negative |

Interpretation：OOD lift is not uniform. The reranker helps the harder Quora subset enough to make
overall q1024 positive, while it slightly hurts several already-strong subsets where the original Q1
order was near-perfect.

## Preliminary q256 Gate-Dev Probe

The earlier q256/surface probe was directionally stronger but had an unstable CI:

| sample | queries | ΔNDCG@20 | 95% CI | ΔNDCG@10 | ΔMRR@20 | Δhit@20/50/100 |
|---|---:|---:|---|---:|---:|---:|
| Q1 gate_dev q256/surface | 512 | +0.013561 | [-0.000056, +0.027745] | +0.019176 | +0.022046 | 0 / 0 / 0 |

q1024/surface reduced the point estimate but moved the CI lower bound above 0.

## Heldout Ceiling Control

`q1_heldout` was also tested at q64/surface:

```text
run_root = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_ood_unique_q64_20260705T055302Z
summary = /home/huoju/leask/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_ood_unique_q64_20260705T055302Z/q1_ood_summary.json
```

Result:

| sample | queries | baseline NDCG@20 | ΔNDCG@20 | 95% CI | ΔMRR@20 | Δhit@20/50/100 |
|---|---:|---:|---:|---|---:|---:|
| Q1 heldout q64/surface | 128 | 1.000000 | -0.008896 | [-0.022239, 0.000000] | -0.011719 | 0 / 0 / 0 |

This is mostly a ceiling-control result, not a useful lift estimate: the sampled heldout rows already
have perfect baseline NDCG@20, so the reranker has no upside and can only tie or disrupt order.

## Takeaways

1. On OOD data with real headroom, qwen4 local20 rerank shows a modest positive signal:
   `ΔNDCG@20 = +0.008433` on q1024/surface, CI `[+0.003584, +0.013918]`.
2. The result is weaker than in-distribution RankStage-L validation/test, where ΔNDCG@20 was about
   `+0.036`.
3. Hit metrics do not improve in this setup because local20 cannot rescue positives that begin below
   rank 20; it only reorders the original top20.
4. The OOD gain is dataset-dependent. A deployable OOD route should use a gate or cohort policy,
   especially to avoid disrupting already-good FEVER/HotpotQA/NFCorpus rows.
5. Next statistically cleaner step: run full `q1_gate_dev` or build an inference-time gate/cohort
   policy and report dataset-level CIs before claiming robust OOD generalization.
