# M520 Support Target Ablation

M520 keeps the same PPLX-LoRA encoder, M514 baseline route phase,
and M511 route evaluator, but swaps the support target shape.  This
tests whether recent failures are caused by route tuning or by the
first-stage text-to-support target itself.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Modes: `dense_signed`
- Route prefixes: `['128', '160', '192']`
- Route doc limit: `4096`
- Teacher surface: `row_int8`

## Best Learned Route Per Target

| Target Mode | Best Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_signed` | `m511_lora_support_candidates_p192` | 0.47640 | 0.66053 | 0.52394 | 0.24817 | 0.94054 | 0.73666 |

## Full Learned Route Matrix

| Target Mode | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_signed` | `m511_lora_support_candidates_p128` | 0.47213 | 0.65634 | 0.51985 | 0.24663 | 0.90510 | 0.66063 |
| `dense_signed` | `m511_lora_support_candidates_p160` | 0.47492 | 0.65925 | 0.52399 | 0.24753 | 0.92555 | 0.70371 |
| `dense_signed` | `m511_lora_support_candidates_p192` | 0.47640 | 0.66053 | 0.52394 | 0.24817 | 0.94054 | 0.73666 |

## Dense And Structural References

| Target Mode | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_signed` | `m506_structural_candidates_p128` | 0.47668 | 0.66254 | 0.52335 | 0.24932 | 0.97676 | 0.89803 |
| `dense_signed` | `m506_structural_candidates_p160` | 0.47650 | 0.66391 | 0.52316 | 0.24951 | 0.98847 | 0.93017 |
| `dense_signed` | `m506_structural_candidates_p192` | 0.47674 | 0.66194 | 0.52316 | 0.24950 | 0.99308 | 0.94991 |
| `dense_signed` | `route_subset_materialized_dense` | 0.48043 | 0.66173 | 0.53335 | 0.25565 | 1.00000 | 1.00000 |
| `dense_signed` | `route_subset_teacher_row_int8_dense` | 0.48032 | 0.66040 | 0.53348 | 0.25556 | 1.00000 | 1.00000 |

## Training Trace

| Target Mode | Base Loss | Route Loss | Route Groups | Seconds |
| --- | --- | --- | ---: | ---: |
| `dense_signed` | `[1.80538964, 0.90839368, 0.62340701, 0.46330738]` | `[1.35864964]` | 121 | 1205.2 |
