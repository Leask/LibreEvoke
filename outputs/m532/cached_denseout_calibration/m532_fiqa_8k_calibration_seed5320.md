# M532 Cached Denseout Calibration

M532 tests closed-form document-only calibration on M531 caches. It
does not use queries, qrels, BM25, route positives, or ranking losses.

## Macro

| Calibrator | Active Recall | Cosine | Active Jaccard | MSE |
| --- | ---: | ---: | ---: | ---: |
| `identity` | 0.94680 | 0.99065 | 0.91045 | 0.00001825 |
| `diagonal` | 0.94572 | 0.99068 | 0.90836 | 0.00001821 |
| `procrustes` | 0.93821 | 0.99046 | 0.89404 | 0.00001864 |
| `ridge` | 0.92502 | 0.98972 | 0.86955 | 0.00002009 |

## Per Task

| Task | Calibrator | Active Recall | Cosine | Active Jaccard |
| --- | --- | ---: | ---: | ---: |
| `FiQA2018` | `diagonal` | 0.94572 | 0.99068 | 0.90836 |
| `FiQA2018` | `identity` | 0.94680 | 0.99065 | 0.91045 |
| `FiQA2018` | `procrustes` | 0.93821 | 0.99046 | 0.89404 |
| `FiQA2018` | `ridge` | 0.92502 | 0.98972 | 0.86955 |

## Config

`{'active_dims': 128, 'cache_manifest': '/home/huoju/leask/runs/ii42-m531-corpus-denseout-cache-v1/fiqa_8k/m531_fiqa_8k_cache_seed5310.json', 'calibrators': ['identity', 'diagonal', 'procrustes', 'ridge'], 'ridge_alpha': 0.01}`
