# M515 Query-Adaptive Route LoRA

M515 keeps the M512 route objective fixed and tests a qrels-free
query-time fanout controller.  The controller starts at p64 and raises
individual queries to p96/p128 when p64 touched-doc ratio is low.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Fixed prefixes: `['64', '96', '128']`
- Adaptive presets: `['t045_055', 't050_060', 't055_065']`
- Adaptive prefixes: `[64, 96, 128]`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch | Prefix Hist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `m515_lora_fixed_p128` | 0.47076 | 0.65391 | 0.51779 | 0.24431 | 0.88653 | 0.67408 | `{}` |
| `m515_lora_adaptive_t045_055` | 0.46691 | 0.64326 | 0.51516 | 0.24002 | 0.84657 | 0.56928 | `{'128': 25}` |
| `m515_lora_adaptive_t055_065` | 0.46664 | 0.64541 | 0.51387 | 0.24027 | 0.86470 | 0.60311 | `{'128': 25}` |
| `m515_lora_adaptive_t050_060` | 0.46663 | 0.64385 | 0.51452 | 0.23994 | 0.85540 | 0.58438 | `{'128': 25}` |
| `m515_lora_fixed_p96` | 0.46325 | 0.64856 | 0.51601 | 0.23956 | 0.85612 | 0.61422 | `{}` |
| `m515_lora_fixed_p64` | 0.45897 | 0.63757 | 0.51738 | 0.23635 | 0.80189 | 0.52480 | `{}` |

## Route Training

`{'groups': 121, 'load_balance_weight': 0.0, 'negative_k': 24, 'negative_overlap_weight': 0.0, 'positive_k': 8, 'positive_overlap_weight': 0.0, 'route_train_epochs': 1, 'soft_temperature': 0.05, 'temperature': 0.08, 'anchor_trace': [0.87239496], 'bce_trace': [1.76937809], 'listwise_trace': [0.27404033], 'load_balance_trace': [231.35620775], 'loss_trace': [1.49647148], 'negative_trace': [0.59821688], 'negative_overlap_trace': [0.15097586], 'positive_overlap_trace': [3.01886969]}`

## Base Training

`{'device': 'cuda', 'epochs': 4, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 2888, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [4.37213516, 1.89126277, 1.3160466, 1.01263344], 'active_magnitude_trace': [0.00781498, 0.00165897, 0.00069084, 0.00033327], 'dense_cosine_trace': [0.0204811, 0.01563484, 0.01435492, 0.01395175], 'dense_mse_trace': [4e-05, 3.054e-05, 2.804e-05, 2.725e-05], 'inactive_trace': [0.04269325, 0.00468482, 0.00169641, 0.00061126], 'loss_trace': [1.78606987, 0.89200944, 0.62690556, 0.46650568], 'support_cosine_trace': [0.79240656, 0.60315871, 0.42993933, 0.29509535], 'support_loss_trace': [1.76554871, 0.87634403, 0.6125226, 0.45252669], 'support_mse_trace': [0.05009983, 0.0059903, 0.00217042, 0.00092515]}`
