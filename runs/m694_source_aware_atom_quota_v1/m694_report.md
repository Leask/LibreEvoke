# M694 Source-Aware Atom Quota Audit

M694 tests whether per-source atom quotas can prevent the M693-observed mixed-pool truncation of recall-bearing target atoms.

## Aggregate Coverage

| Mode | Rows | Atom visibility | Any-hit rows | Full-hit rows | Visible atoms | Target atoms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mixed_current_teacher_top96` | 29 | 0.406250 | 29 | 2 | 182 | 448 |
| `quota_current_teacher_48` | 29 | 0.937500 | 29 | 22 | 420 | 448 |
| `quota_current_teacher_32` | 29 | 0.790179 | 29 | 15 | 354 | 448 |
| `quota_inference_heads_24` | 29 | 0.214286 | 26 | 0 | 96 | 448 |
| `quota_bm25_teacher_48` | 29 | 0.243304 | 29 | 0 | 109 | 448 |

## Decision

M694 confirms that source-aware quotas fix the truncation mechanism only when a teacher/corpus-positive channel exists. Inference-compatible heads alone are still insufficient.
