# M535 Cached Active-Margin Diagnostic

M535 inspects document-only M531 caches. It uses no queries, qrels,
BM25 features, route positives, or ranking loss.

## Raw Active Recall by Wider Prefix

| Prefix Metric | Macro Recall |
| --- | ---: |
| `raw_top128_recall_teacher_top128` | 0.937071 |
| `raw_top160_recall_teacher_top128` | 0.973296 |
| `raw_top192_recall_teacher_top128` | 0.984505 |
| `raw_top224_recall_teacher_top128` | 0.990176 |
| `raw_top256_recall_teacher_top128` | 0.993518 |
| `raw_top384_recall_teacher_top128` | 0.998177 |
| `raw_top512_recall_teacher_top128` | 0.999307 |

## Teacher Boundary Gap Quantiles

| Quantile | Gap |
| --- | ---: |
| `max` | 0.00284795 |
| `min` | 0.00000000 |
| `p01` | 0.00000000 |
| `p05` | 0.00000000 |
| `p10` | 0.00000000 |
| `p25` | 0.00000000 |
| `p50` | 0.00000000 |
| `p75` | 0.00000000 |
| `p90` | 0.00000000 |
| `p95` | 0.00159997 |
| `p99` | 0.00221150 |

## Per Task

| Task | Raw Active | Raw Cosine | Top256 Recall | Top512 Recall | Gap p50 | Gap p10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.94680 | 0.99065 | 0.99073 | 0.99847 | 0.00000000 | 0.00000000 |
| `ArguAna` | 0.94744 | 0.99368 | 0.99538 | 0.99953 | 0.00000000 | 0.00000000 |
| `SCIDOCS` | 0.94228 | 0.99283 | 0.99508 | 0.99951 | 0.00000000 | 0.00000000 |
| `TRECCOVID` | 0.91177 | 0.98779 | 0.99289 | 0.99972 | 0.00000000 | 0.00000000 |

## Config

`{'active_dims': 128, 'cache_manifest': 'outputs/m531/corpus_denseout_cache/broad4_8k/m531_broad4_8k_cache_seed5310.json', 'local_cache_dir': 'outputs/m531/corpus_denseout_cache/broad4_8k', 'prefixes': [128, 160, 192, 224, 256, 384, 512]}`
