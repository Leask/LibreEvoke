# M520 Support Target Ablation

M520 keeps the same PPLX-LoRA encoder, M514 baseline route phase,
and M511 route evaluator, but swaps the support target shape.  This
tests whether recent failures are caused by route tuning or by the
first-stage text-to-support target itself.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Modes: `dense_signed`
- Route prefixes: `['160', '192']`
- Route doc limit: `4096`
- Route load preset: `load_preserve`
- Route epochs override: `3`
- Route positive-k override: `16`
- Route negative-k override: `32`
- Teacher surface: `row_int8`

## Best Learned Route Per Target

| Target Mode | Best Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_signed` | `m511_lora_support_candidates_p192` | 0.47352 | 0.65287 | 0.52558 | 0.24532 | 0.91127 | 0.72964 |

## Full Learned Route Matrix

| Target Mode | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_signed` | `m511_lora_support_candidates_p160` | 0.46999 | 0.64830 | 0.52768 | 0.24404 | 0.89423 | 0.69788 |
| `dense_signed` | `m511_lora_support_candidates_p192` | 0.47352 | 0.65287 | 0.52558 | 0.24532 | 0.91127 | 0.72964 |

## Dense And Structural References

| Target Mode | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_signed` | `m506_structural_candidates_p160` | 0.47650 | 0.66391 | 0.52316 | 0.24951 | 0.98847 | 0.93017 |
| `dense_signed` | `m506_structural_candidates_p192` | 0.47674 | 0.66194 | 0.52316 | 0.24950 | 0.99308 | 0.94991 |
| `dense_signed` | `route_subset_materialized_dense` | 0.48043 | 0.66173 | 0.53335 | 0.25565 | 1.00000 | 1.00000 |
| `dense_signed` | `route_subset_teacher_row_int8_dense` | 0.48032 | 0.66040 | 0.53348 | 0.25556 | 1.00000 | 1.00000 |

## Training Trace

| Target Mode | Base Loss | Route Loss | Route Groups | Seconds |
| --- | --- | --- | ---: | ---: |
| `dense_signed` | `[1.80538964, 0.90839368, 0.62340701, 0.46330738]` | `[2.23423978, 1.59551367, 1.42847078]` | 121 | 1589.7 |
