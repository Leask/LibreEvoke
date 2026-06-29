# M520 Support Target Ablation

M520 keeps the same PPLX-LoRA encoder, M514 baseline route phase,
and M511 route evaluator, but swaps the support target shape.  This
tests whether recent failures are caused by route tuning or by the
first-stage text-to-support target itself.

## Config

- Tasks: `FiQA2018`
- Modes: `m508_support, dense_signed, structural_coord`
- Route prefixes: `['64', '96', '128']`
- Route doc limit: `4096`
- Teacher surface: `row_int8`

## Best Learned Route Per Target

| Target Mode | Best Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m508_support` | `m511_lora_support_candidates_p96` | 0.46755 | 0.88188 | 0.57180 | 0.41953 | 0.88656 | 0.60019 |
| `dense_signed` | `m511_lora_support_candidates_p64` | 0.47050 | 0.88787 | 0.57467 | 0.41988 | 0.86047 | 0.52328 |
| `structural_coord` | `m511_lora_support_candidates_p96` | 0.45396 | 0.85923 | 0.55910 | 0.40472 | 0.83672 | 0.60094 |

## Full Learned Route Matrix

| Target Mode | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m508_support` | `m511_lora_support_candidates_p128` | 0.46747 | 0.88709 | 0.57169 | 0.41882 | 0.92234 | 0.66457 |
| `m508_support` | `m511_lora_support_candidates_p64` | 0.45989 | 0.86053 | 0.56677 | 0.41113 | 0.81594 | 0.51097 |
| `m508_support` | `m511_lora_support_candidates_p96` | 0.46755 | 0.88188 | 0.57180 | 0.41953 | 0.88656 | 0.60019 |
| `dense_signed` | `m511_lora_support_candidates_p128` | 0.46760 | 0.88776 | 0.57327 | 0.41743 | 0.93422 | 0.66254 |
| `dense_signed` | `m511_lora_support_candidates_p64` | 0.47050 | 0.88787 | 0.57467 | 0.41988 | 0.86047 | 0.52328 |
| `dense_signed` | `m511_lora_support_candidates_p96` | 0.47004 | 0.88776 | 0.57372 | 0.41859 | 0.90625 | 0.60503 |
| `structural_coord` | `m511_lora_support_candidates_p128` | 0.45344 | 0.85193 | 0.55795 | 0.40290 | 0.88938 | 0.67522 |
| `structural_coord` | `m511_lora_support_candidates_p64` | 0.43864 | 0.82277 | 0.54108 | 0.38719 | 0.74813 | 0.49860 |
| `structural_coord` | `m511_lora_support_candidates_p96` | 0.45396 | 0.85923 | 0.55910 | 0.40472 | 0.83672 | 0.60094 |

## Dense And Structural References

| Target Mode | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m508_support` | `m506_structural_candidates_p128` | 0.46704 | 0.87266 | 0.57235 | 0.41674 | 0.99359 | 0.95531 |
| `m508_support` | `m506_structural_candidates_p64` | 0.46041 | 0.85443 | 0.55695 | 0.41216 | 0.92750 | 0.79585 |
| `m508_support` | `m506_structural_candidates_p96` | 0.46704 | 0.86484 | 0.57240 | 0.41687 | 0.97703 | 0.90427 |
| `m508_support` | `route_subset_materialized_dense` | 0.47054 | 0.86224 | 0.56380 | 0.41764 | 1.00000 | 1.00000 |
| `m508_support` | `route_subset_teacher_row_int8_dense` | 0.47062 | 0.85703 | 0.56380 | 0.41763 | 1.00000 | 1.00000 |
| `dense_signed` | `m506_structural_candidates_p128` | 0.46704 | 0.87266 | 0.57235 | 0.41674 | 0.99359 | 0.95531 |
| `dense_signed` | `m506_structural_candidates_p64` | 0.46041 | 0.85443 | 0.55695 | 0.41216 | 0.92750 | 0.79585 |
| `dense_signed` | `m506_structural_candidates_p96` | 0.46704 | 0.86484 | 0.57240 | 0.41687 | 0.97703 | 0.90427 |
| `dense_signed` | `route_subset_materialized_dense` | 0.47054 | 0.86224 | 0.56380 | 0.41764 | 1.00000 | 1.00000 |
| `dense_signed` | `route_subset_teacher_row_int8_dense` | 0.47062 | 0.85703 | 0.56380 | 0.41763 | 1.00000 | 1.00000 |
| `structural_coord` | `m506_structural_candidates_p128` | 0.46704 | 0.87266 | 0.57235 | 0.41674 | 0.99359 | 0.95531 |
| `structural_coord` | `m506_structural_candidates_p64` | 0.46041 | 0.85443 | 0.55695 | 0.41216 | 0.92750 | 0.79585 |
| `structural_coord` | `m506_structural_candidates_p96` | 0.46704 | 0.86484 | 0.57240 | 0.41687 | 0.97703 | 0.90427 |
| `structural_coord` | `route_subset_materialized_dense` | 0.47054 | 0.86224 | 0.56380 | 0.41764 | 1.00000 | 1.00000 |
| `structural_coord` | `route_subset_teacher_row_int8_dense` | 0.47062 | 0.85703 | 0.56380 | 0.41763 | 1.00000 | 1.00000 |

## Training Trace

| Target Mode | Base Loss | Route Loss | Route Groups | Seconds |
| --- | --- | --- | ---: | ---: |
| `m508_support` | `[2.56396079, 1.25822973, 1.05529201, 0.93821079]` | `[1.89240084]` | 32 | 336.6 |
| `dense_signed` | `[2.59904122, 1.30508947, 1.10621798, 0.98990077]` | `[1.94652492]` | 32 | 244.1 |
| `structural_coord` | `[2.54183865, 1.22845995, 1.02765119, 0.90906525]` | `[1.64908412]` | 32 | 234.0 |
