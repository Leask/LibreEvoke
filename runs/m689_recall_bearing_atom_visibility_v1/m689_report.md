# M689 Recall-Bearing Atom Visibility Audit

M689 audits whether the current M686/M687 proposal surface contains enough rows that actually move Recall@100.

## Full Summary

| Item | Value |
| --- | ---: |
| Rows | 1342 |
| Safe rows | 567 |
| Recall-bearing rows | 14 |
| Safe recall-bearing rows | 5 |
| Unsafe recall-bearing rows | 9 |
| Recall-bearing share | 0.010432 |
| Safe recall-bearing share | 0.003726 |

## Split Summary

| Split | Rows | Safe | Recall-bearing | Safe+Recall | Unsafe+Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `holdout` | 244 | 96 | 2 | 1 | 1 |
| `train` | 1098 | 471 | 12 | 4 | 8 |

## Dataset Recall-Bearing Rows

| Dataset | Rows | Recall-bearing | Safe+Recall |
| --- | ---: | ---: | ---: |
| `cqadupstack` | 100 | 1 | 0 |
| `dbpedia-entity` | 100 | 1 | 1 |
| `nfcorpus` | 100 | 7 | 2 |
| `scidocs` | 100 | 1 | 1 |
| `trec-covid` | 50 | 4 | 1 |

## Recall-Bearing Events

| Split | Dataset | Query | Safe | dRecall | dMAP | dCUB | Top95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `holdout` | `nfcorpus` | `PLAIN-12` | 0 | 0.033333 | 0.002435 | 0.000000 | 0.989474 |
| `holdout` | `scidocs` | `370fda29c5aaff285311a87824c5f28db33da021` | 1 | 0.200000 | 0.010000 | 0.000000 | 1.000000 |
| `train` | `cqadupstack` | `android_21151` | 0 | 0.111111 | 0.006734 | 0.000000 | 0.978947 |
| `train` | `dbpedia-entity` | `INEX_XER-63` | 1 | 0.012346 | 0.008881 | 0.000000 | 1.000000 |
| `train` | `nfcorpus` | `PLAIN-1050` | 0 | 0.010638 | 0.000739 | 0.000000 | 0.989474 |
| `train` | `nfcorpus` | `PLAIN-207` | 0 | 0.018182 | -0.001393 | 0.000000 | 1.000000 |
| `train` | `nfcorpus` | `PLAIN-270` | 1 | 0.019231 | 0.002500 | 0.000000 | 1.000000 |
| `train` | `nfcorpus` | `PLAIN-623` | 0 | 0.024390 | 0.003749 | 0.000000 | 0.989474 |
| `train` | `nfcorpus` | `PLAIN-660` | 0 | 0.002105 | 0.001019 | 0.002105 | 0.978947 |
| `train` | `nfcorpus` | `PLAIN-711` | 1 | 0.035088 | 0.003425 | 0.000000 | 1.000000 |
| `train` | `trec-covid` | `11` | 0 | 0.002410 | 0.001261 | 0.000000 | 0.989474 |
| `train` | `trec-covid` | `3` | 0 | 0.001592 | 0.001909 | 0.001592 | 0.989474 |
| `train` | `trec-covid` | `33` | 0 | 0.003559 | 0.001742 | -0.003559 | 0.978947 |
| `train` | `trec-covid` | `7` | 1 | 0.002079 | 0.001857 | 0.002079 | 1.000000 |

## Decision

M689 rejects further admission-gate tuning on the current M686 proposal surface: only 14 full rows are recall-bearing, and only 5 are also metric-safe. The next step must expand recall-bearing atom proposals or use a stronger retrieval teacher.
