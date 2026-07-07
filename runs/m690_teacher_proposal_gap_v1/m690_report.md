# M690 Teacher Proposal Gap Audit

M690 compares the M683 retrieval-oracle teacher with the M687 atom-proposal surface to decide whether the next step should expand proposal coverage.

## Floor Summary

| Top95 floor | Source | Recall-bearing | Safe+Recall | Safe | Top95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.97 | `m683_rank_safe_oracle` | 91 | 91 | 1342 | 0.997937 |
| 0.97 | `m683_support_safe_oracle` | 99 | 89 | 1328 | 0.997796 |
| 0.97 | `m683_m674` | 94 | 94 | 1342 | 1.000000 |
| 0.97 | `m687_atom_delta_all` | 14 | 12 | 1289 | 0.993678 |
| 0.988 | `m683_rank_safe_oracle` | 91 | 35 | 1246 | 0.997937 |
| 0.988 | `m683_support_safe_oracle` | 99 | 33 | 1232 | 0.997796 |
| 0.988 | `m683_m674` | 94 | 94 | 1342 | 1.000000 |
| 0.988 | `m687_atom_delta_all` | 14 | 10 | 1194 | 0.993678 |
| 0.997 | `m683_rank_safe_oracle` | 91 | 8 | 1175 | 0.997937 |
| 0.997 | `m683_support_safe_oracle` | 99 | 6 | 1163 | 0.997796 |
| 0.997 | `m683_m674` | 94 | 94 | 1342 | 1.000000 |
| 0.997 | `m687_atom_delta_all` | 14 | 5 | 635 | 0.993678 |
| 1 | `m683_rank_safe_oracle` | 91 | 8 | 1175 | 0.997937 |
| 1 | `m683_support_safe_oracle` | 99 | 6 | 1163 | 0.997796 |
| 1 | `m683_m674` | 94 | 94 | 1342 | 1.000000 |
| 1 | `m687_atom_delta_all` | 14 | 5 | 635 | 0.993678 |

## Primary Overlap

- `atom_recall_only`: `6`
- `rank_recall_only`: `83`
- `recall_overlap`: `8`
- `safe_atom_recall_only`: `4`
- `safe_rank_recall_only`: `83`
- `safe_recall_overlap`: `8`

## Primary Dataset Recall Coverage

| Dataset | Rows | M683 rank Recall | M687 atom Recall | M683 safe+Recall | M687 safe+Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `climate-fever` | 2 | 2 | 0 | 2 | 0 |
| `cqadupstack` | 11 | 10 | 1 | 10 | 1 |
| `dbpedia-entity` | 20 | 20 | 1 | 20 | 1 |
| `fiqa` | 2 | 2 | 0 | 2 | 0 |
| `msmarco` | 8 | 8 | 0 | 8 | 0 |
| `nfcorpus` | 20 | 17 | 7 | 17 | 6 |
| `scidocs` | 10 | 10 | 1 | 10 | 1 |
| `scifact` | 1 | 1 | 0 | 1 | 0 |
| `trec-covid` | 18 | 16 | 4 | 16 | 3 |
| `webis-touche2020` | 5 | 5 | 0 | 5 | 0 |

## Decision

M690 confirms a teacher/proposal gap: M683 retrieval-oracle has 91 recall-bearing rows at top95 floor 0.97, while M687 atom proposals have only 14. The next step should build a stronger recall-bearing proposal source, not another gate.
