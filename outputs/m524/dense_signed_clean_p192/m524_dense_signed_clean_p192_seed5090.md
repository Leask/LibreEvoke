# M520 Support Target Ablation

M520 keeps the same PPLX-LoRA encoder, M514 baseline route phase,
and M511 route evaluator, but swaps the support target shape.  This
tests whether recent failures are caused by route tuning or by the
first-stage text-to-support target itself.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Modes: `dense_signed`
- Model revision: `2c4d510dd4a732063c31a0f70193e35067b51fd8`
- Fix Mistral regex: `True`
- Route prefixes: `['192']`
- Route doc limit: `4096`
- Route load preset: `baseline`
- Route epochs override: `None`
- Route positive-k override: `None`
- Route negative-k override: `None`
- Teacher surface: `row_int8`

## Best Learned Route Per Target

| Target Mode | Best Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_signed` | `m511_lora_support_candidates_p192` | 0.47312 | 0.65882 | 0.52297 | 0.24830 | 0.95450 | 0.77957 |

## Full Learned Route Matrix

| Target Mode | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_signed` | `m511_lora_support_candidates_p192` | 0.47312 | 0.65882 | 0.52297 | 0.24830 | 0.95450 | 0.77957 |

## Dense And Structural References

| Target Mode | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_signed` | `m506_structural_candidates_p192` | 0.47674 | 0.66194 | 0.52316 | 0.24950 | 0.99308 | 0.94991 |
| `dense_signed` | `route_subset_materialized_dense` | 0.48043 | 0.66173 | 0.53335 | 0.25565 | 1.00000 | 1.00000 |
| `dense_signed` | `route_subset_teacher_row_int8_dense` | 0.48032 | 0.66040 | 0.53348 | 0.25556 | 1.00000 | 1.00000 |

## Training Trace

| Target Mode | Base Loss | Route Loss | Route Groups | Seconds |
| --- | --- | --- | ---: | ---: |
| `dense_signed` | `[1.80536687, 0.90794241, 0.62435657, 0.46561658]` | `[1.35341401]` | 121 | 1198.6 |
