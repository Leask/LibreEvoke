# M695 Corpus-Positive Source Audit

M695 tests qrels-free pseudo-positive atom sources after M694 showed that source-aware quotas only work with a teacher-positive channel.

## Aggregate Coverage

| Mode | Rows | Atom visibility | Any-hit rows | Full-hit rows | Visible atoms | Target atoms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `quota_current_support_48` | 29 | 0.263393 | 29 | 0 | 118 | 448 |
| `quota_current_composite_48` | 29 | 0.261161 | 29 | 0 | 117 | 448 |
| `quota_multi_corpus_24` | 29 | 0.187500 | 25 | 0 | 84 | 448 |
| `quota_inference_heads_24` | 29 | 0.214286 | 26 | 0 | 96 | 448 |
| `quota_oracle_teacher_48` | 29 | 0.937500 | 29 | 22 | 420 | 448 |

## Interpretation

M695 confirms that the remaining gap is source construction, not quota mechanics: qrels-free corpus sources do not expose enough M691 target atoms.

## Decision

Do not start a deeper compiler training run yet. The next work is better qrels-free pseudo-positive source construction.
