# M693 Retrieval Teacher Atom Source Coverage

M693 audits whether M691 recall-bearing target atoms are visible to inference-compatible atom sources before launching more generated-posting training.

## Aggregate Source Coverage

| Source | Rows | Atom visibility | Any-hit rows | Full-hit rows | Visible atoms | Target atoms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `current_tail` | 29 | 0.401786 | 29 | 2 | 180 | 448 |
| `current_plus_bm25_head` | 29 | 0.359375 | 29 | 2 | 161 | 448 |
| `current_plus_p1_head` | 29 | 0.359375 | 29 | 1 | 161 | 448 |
| `current_plus_fused_head` | 29 | 0.381696 | 29 | 1 | 171 | 448 |
| `current_plus_bm25_teacher` | 29 | 0.401786 | 29 | 2 | 180 | 448 |
| `current_plus_teacher_positive` | 29 | 0.406250 | 29 | 2 | 182 | 448 |
| `teacher_positive_only` | 29 | 1.000000 | 29 | 29 | 448 | 448 |

## Split Coverage

### holdout

| Source | Rows | Atom visibility | Any-hit rows | Full-hit rows |
| --- | ---: | ---: | ---: | ---: |
| `current_tail` | 5 | 0.477612 | 5 | 1 |
| `current_plus_bm25_head` | 5 | 0.343284 | 5 | 0 |
| `current_plus_p1_head` | 5 | 0.343284 | 5 | 0 |
| `current_plus_fused_head` | 5 | 0.417910 | 5 | 0 |
| `current_plus_bm25_teacher` | 5 | 0.477612 | 5 | 1 |
| `current_plus_teacher_positive` | 5 | 0.477612 | 5 | 1 |
| `teacher_positive_only` | 5 | 1.000000 | 5 | 5 |

### train

| Source | Rows | Atom visibility | Any-hit rows | Full-hit rows |
| --- | ---: | ---: | ---: | ---: |
| `current_tail` | 24 | 0.388451 | 24 | 1 |
| `current_plus_bm25_head` | 24 | 0.362205 | 24 | 2 |
| `current_plus_p1_head` | 24 | 0.362205 | 24 | 1 |
| `current_plus_fused_head` | 24 | 0.375328 | 24 | 1 |
| `current_plus_bm25_teacher` | 24 | 0.388451 | 24 | 1 |
| `current_plus_teacher_positive` | 24 | 0.393701 | 24 | 1 |
| `teacher_positive_only` | 24 | 1.000000 | 24 | 24 |

## Decision

M693 shows that teacher-positive docs contain the missing target atoms, but the mixed atom-candidate ranking truncates them away. The next step should be source-aware atom admission/per-source quotas, not merely adding more teacher documents or retuning the gate.
