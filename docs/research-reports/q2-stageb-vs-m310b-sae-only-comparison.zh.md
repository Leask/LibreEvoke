# Q2 Stage-B vs Old M310B SAE-only Benchmark Comparison

日期：2026-06-23

## 结论

只比较 SAE，不比较 BM25，也不比较 fusion：old M310B 明显强于当前 Q2 系列。

在可直接对齐的 `scifact/nfcorpus/fiqa` 三域 benchmark 上，old M310B SAE-only
macro 为：

```text
R@100=0.668318
MRR@20=0.593842
NDCG@10=0.504637
MAP@100=0.413769
```

Q2 系列最好的 SAE-only 仍在极低分区间：

```text
best Q2 SAE-only:
  R@100  = 0.041183  # B5 step2500
  MRR@20 = 0.013499  # B2 step6000
  NDCG@10= 0.007206  # B5 step2500
  MAP@100= 0.003035  # B5 step2500
```

因此当前 Q2 checkpoint 不是 old M310B SAE checkpoint 的替代品。Q2 的优势只在
Q2/M311 或 sparse-BM25/fusion 相关 gate 中成立；若只看 SAE-only retrieval，
old M310B 仍是绝对领先。

## 对齐口径

比较对象：

- old M310B SAE-only：`/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/m310_official_full_matrix_report.json`
- Q2 SAE-only：`docs/research-reports/q2-stageb-m310b-cached-gate-v1/q2_stageb_m310b_cached_gate_summary.json`

共同数据集：

```text
scifact
nfcorpus
fiqa
```

不纳入本表：

- BM25
- latent BM25
- BM25 + latent fusion
- source-fusion policy
- best fixed policy

## Macro 对比

| checkpoint | R@100 | MRR@20 | NDCG@10 | MAP@100 |
|---|---:|---:|---:|---:|
| old M310B SAE | 0.668318 | 0.593842 | 0.504637 | 0.413769 |
| Q2 B5 step1500 SAE | 0.039785 | 0.012955 | 0.007129 | 0.002899 |
| Q2 B2 step6000 SAE | 0.034928 | 0.013499 | 0.006573 | 0.002904 |
| Q2 B5 step2500 SAE | 0.041183 | 0.012932 | 0.007206 | 0.003035 |

## Relative Scale vs Old M310B SAE

| checkpoint | R@100 ratio | MRR@20 ratio | NDCG@10 ratio | MAP@100 ratio |
|---|---:|---:|---:|---:|
| Q2 B5 step1500 SAE | 5.95% | 2.18% | 1.41% | 0.70% |
| Q2 B2 step6000 SAE | 5.23% | 2.27% | 1.30% | 0.70% |
| Q2 B5 step2500 SAE | 6.16% | 2.18% | 1.43% | 0.73% |

## Per-domain SAE-only

| dataset | old M310B SAE R@100 | old M310B SAE MRR@20 | old M310B SAE NDCG@10 | old M310B SAE MAP@100 |
|---|---:|---:|---:|---:|
| scifact | 0.957667 | 0.741248 | 0.767013 | 0.726629 |
| nfcorpus | 0.304480 | 0.525305 | 0.316721 | 0.140363 |
| fiqa | 0.742807 | 0.514972 | 0.430176 | 0.374315 |

| dataset | Q2 B5 step1500 SAE R@100 | Q2 B5 step1500 SAE MRR@20 | Q2 B5 step1500 SAE NDCG@10 | Q2 B5 step1500 SAE MAP@100 |
|---|---:|---:|---:|---:|
| scifact | 0.083333 | 0.005259 | 0.007231 | 0.005614 |
| nfcorpus | 0.036021 | 0.033607 | 0.014155 | 0.003085 |
| fiqa | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

Q2 B5 step2500 在 SAE-only 上略好于 B5 step1500，但仍是同一量级：

| dataset | Q2 B5 step2500 SAE R@100 | Q2 B5 step2500 SAE MRR@20 | Q2 B5 step2500 SAE NDCG@10 | Q2 B5 step2500 SAE MAP@100 |
|---|---:|---:|---:|---:|
| scifact | 0.086667 | 0.005485 | 0.007436 | 0.005905 |
| nfcorpus | 0.036884 | 0.033311 | 0.014181 | 0.003201 |
| fiqa | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

## 判断

如果验收目标是 SAE-only benchmark：

```text
winner = old M310B SAE
Q2 best = B5 step2500 by R@100/NDCG/MAP, B2 step6000 by MRR
gap = very large
```

当前 Q2 B5 step1500 的主推地位不来自 SAE-only，而来自 Q2 的 M311 / noharm /
official sparse / runtime-cost 综合判断。用 SAE-only benchmark 评价时，Q2 系列
没有接近 old M310B。
