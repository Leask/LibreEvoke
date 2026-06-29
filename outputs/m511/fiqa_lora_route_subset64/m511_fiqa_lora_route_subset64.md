# M511 PPLX-LoRA Route Gate

M511 evaluates the M510 LoRA support output inside the real posting
route/qrels evaluator.  The default mode is a route subset containing
qrels positives and teacher dense nearest neighbours; it is a routing
gate, not a full-corpus BEIR score.

## Config

- Tasks: `FiQA2018`
- Route mode: `route_subset`
- Route doc limit: `4096`
- Prefixes: `['256', '512', '768']`
- Teacher surface: `row_int8`
- Model: `perplexity-ai/pplx-embed-v1-0.6B`

## Macro Route Metrics

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `route_subset_teacher_row_int8_dense` | 0.47062 | 0.85703 | 0.56380 | 0.41763 | 1.00000 | 1.00000 | 1.00000 |
| `route_subset_materialized_dense` | 0.47054 | 0.86224 | 0.56380 | 0.41764 | 0.99797 | 1.00000 | 1.00000 |
| `m506_structural_candidates_p256` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 0.95187 | 1.00000 | 0.99797 |
| `m506_structural_candidates_p512` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 0.95187 | 1.00000 | 0.99976 |
| `m506_structural_candidates_p768` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 0.95187 | 1.00000 | 0.99976 |
| `m511_lora_support_candidates_p256` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 0.95141 | 0.99922 | 0.98870 |
| `m511_lora_support_candidates_p512` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 0.95187 | 1.00000 | 0.99956 |
| `m511_lora_support_candidates_p768` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 0.95187 | 1.00000 | 0.99997 |

## Per-Task Route Metrics

| Task | Route Docs | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 4096/57638 | `m506_structural_candidates_p256` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 1.00000 | 0.99797 |
| `FiQA2018` | 4096/57638 | `m506_structural_candidates_p512` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 1.00000 | 0.99976 |
| `FiQA2018` | 4096/57638 | `m506_structural_candidates_p768` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 1.00000 | 0.99976 |
| `FiQA2018` | 4096/57638 | `m511_lora_support_candidates_p256` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 0.99922 | 0.98870 |
| `FiQA2018` | 4096/57638 | `m511_lora_support_candidates_p512` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 1.00000 | 0.99956 |
| `FiQA2018` | 4096/57638 | `m511_lora_support_candidates_p768` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 1.00000 | 0.99997 |
| `FiQA2018` | 4096/57638 | `route_subset_materialized_dense` | 0.47054 | 0.86224 | 0.56380 | 0.41764 | 1.00000 | 1.00000 |
| `FiQA2018` | 4096/57638 | `route_subset_teacher_row_int8_dense` | 0.47062 | 0.85703 | 0.56380 | 0.41763 | 1.00000 | 1.00000 |

## Representation Diagnostics

| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | Query Support Cos | Doc Active Jaccard | Query Active Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.97443 | 0.95977 | 0.57772 | 0.47034 | 0.22817 | 0.18343 |

## Training Trace

`{'device': 'cuda', 'epochs': 4, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 768, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [6.8501687, 3.10286427, 2.58518577, 2.3105576], 'active_magnitude_trace': [0.01831366, 0.00524677, 0.00355472, 0.002926], 'dense_cosine_trace': [0.01940913, 0.00894587, 0.00657753, 0.0052577], 'dense_mse_trace': [3.791e-05, 1.747e-05, 1.285e-05, 1.027e-05], 'inactive_trace': [0.09005908, 0.01511971, 0.00994823, 0.00776584], 'loss_trace': [10.03656006, 4.96579885, 4.17724085, 3.72749162], 'support_cosine_trace': [0.77002126, 0.5914312, 0.51761776, 0.46163723], 'support_loss_trace': [5.00855637, 2.47841787, 2.08532548, 1.86111164], 'support_mse_trace': [0.10741824, 0.01956776, 0.0127428, 0.00998087]}`
