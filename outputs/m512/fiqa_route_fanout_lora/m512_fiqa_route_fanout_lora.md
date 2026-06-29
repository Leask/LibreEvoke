# M512 Route-Fanout LoRA

M512 adds a no-BM25/no-qrels route-fanout fine-tune on top of the
M510/M511 PPLX-LoRA support model.  Dense teacher top docs are treated
as positives and sampled corpus docs as negatives.

## Config

- Tasks: `FiQA2018`
- Route train groups: `32`
- Positive/negative k: `8` / `24`
- Route prefixes: `['64', '96', '128']`

## Macro Route Metrics

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `route_subset_teacher_row_int8_dense` | 0.47062 | 0.85703 | 0.56380 | 0.41763 | 1.00000 | 1.00000 |
| `route_subset_materialized_dense` | 0.47054 | 0.86224 | 0.56380 | 0.41764 | 1.00000 | 1.00000 |
| `m511_lora_support_candidates_p128` | 0.46711 | 0.87266 | 0.57163 | 0.41646 | 0.95359 | 0.74261 |
| `m511_lora_support_candidates_p96` | 0.46711 | 0.87005 | 0.57247 | 0.41677 | 0.92484 | 0.68090 |
| `m506_structural_candidates_p128` | 0.46704 | 0.87266 | 0.57235 | 0.41674 | 0.99359 | 0.95531 |
| `m506_structural_candidates_p96` | 0.46704 | 0.86484 | 0.57240 | 0.41687 | 0.97703 | 0.90427 |
| `m511_lora_support_candidates_p64` | 0.46262 | 0.85294 | 0.57329 | 0.41208 | 0.85656 | 0.58523 |
| `m506_structural_candidates_p64` | 0.46041 | 0.85443 | 0.55695 | 0.41216 | 0.92750 | 0.79585 |

## Route Training Trace

`{'groups': 32, 'negative_k': 24, 'positive_k': 8, 'route_train_epochs': 1, 'temperature': 0.08, 'anchor_trace': [5.15430237], 'bce_trace': [2.25646169], 'listwise_trace': [0.31266001], 'loss_trace': [2.87503474], 'negative_trace': [0.72784149]}`

## Base LoRA Training Trace

`{'device': 'cuda', 'epochs': 4, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 768, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [6.8501687, 3.10286427, 2.58518577, 2.3105576], 'active_magnitude_trace': [0.01831366, 0.00524677, 0.00355472, 0.002926], 'dense_cosine_trace': [0.01940913, 0.00894587, 0.00657753, 0.0052577], 'dense_mse_trace': [3.791e-05, 1.747e-05, 1.285e-05, 1.027e-05], 'inactive_trace': [0.09005908, 0.01511971, 0.00994823, 0.00776584], 'loss_trace': [10.03656006, 4.96579885, 4.17724085, 3.72749162], 'support_cosine_trace': [0.77002126, 0.5914312, 0.51761776, 0.46163723], 'support_loss_trace': [5.00855637, 2.47841787, 2.08532548, 1.86111164], 'support_mse_trace': [0.10741824, 0.01956776, 0.0127428, 0.00998087]}`
