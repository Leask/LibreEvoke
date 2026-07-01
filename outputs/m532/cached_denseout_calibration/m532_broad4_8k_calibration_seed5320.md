# M532 Cached Denseout Calibration

M532 tests closed-form document-only calibration on M531 caches. It
does not use queries, qrels, BM25, route positives, or ranking losses.

## Macro

| Calibrator | Active Recall | Cosine | Active Jaccard | MSE |
| --- | ---: | ---: | ---: | ---: |
| `identity` | 0.93707 | 0.99124 | 0.89147 | 0.00001712 |
| `diagonal` | 0.93619 | 0.99127 | 0.88969 | 0.00001705 |
| `procrustes` | 0.92964 | 0.99118 | 0.87705 | 0.00001722 |
| `ridge` | 0.91966 | 0.99062 | 0.85851 | 0.00001832 |

## Per Task

| Task | Calibrator | Active Recall | Cosine | Active Jaccard |
| --- | --- | ---: | ---: | ---: |
| `FiQA2018` | `diagonal` | 0.94572 | 0.99068 | 0.90836 |
| `FiQA2018` | `identity` | 0.94680 | 0.99065 | 0.91045 |
| `FiQA2018` | `procrustes` | 0.93821 | 0.99046 | 0.89404 |
| `FiQA2018` | `ridge` | 0.92502 | 0.98972 | 0.86955 |
| `ArguAna` | `diagonal` | 0.94687 | 0.99370 | 0.90656 |
| `ArguAna` | `identity` | 0.94744 | 0.99368 | 0.90771 |
| `ArguAna` | `procrustes` | 0.94089 | 0.99359 | 0.89504 |
| `ArguAna` | `ridge` | 0.93264 | 0.99321 | 0.87944 |
| `SCIDOCS` | `diagonal` | 0.94181 | 0.99286 | 0.89813 |
| `SCIDOCS` | `identity` | 0.94228 | 0.99283 | 0.89907 |
| `SCIDOCS` | `procrustes` | 0.93571 | 0.99268 | 0.88645 |
| `SCIDOCS` | `ridge` | 0.92641 | 0.99218 | 0.86923 |
| `TRECCOVID` | `diagonal` | 0.91037 | 0.98785 | 0.84571 |
| `TRECCOVID` | `identity` | 0.91177 | 0.98779 | 0.84864 |
| `TRECCOVID` | `procrustes` | 0.90373 | 0.98800 | 0.83267 |
| `TRECCOVID` | `ridge` | 0.89455 | 0.98738 | 0.81581 |

## Config

`{'active_dims': 128, 'cache_manifest': '/home/huoju/leask/runs/ii42-m531-corpus-denseout-cache-v1/broad4_8k/m531_broad4_8k_cache_seed5310.json', 'calibrators': ['identity', 'diagonal', 'procrustes', 'ridge'], 'ridge_alpha': 0.01}`
