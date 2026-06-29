# M515 Query-Adaptive Route LoRA

M515 keeps the M512 route objective fixed and tests a qrels-free
query-time fanout controller.  The controller starts at p64 and raises
individual queries to p96/p128 when p64 touched-doc ratio is low.

## Config

- Tasks: `FiQA2018`
- Fixed prefixes: `['64', '96', '128']`
- Adaptive presets: `['t045_055', 't050_060', 't055_065']`
- Adaptive prefixes: `[64, 96, 128]`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch | Prefix Hist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `m515_lora_adaptive_t055_065` | 0.46747 | 0.88620 | 0.57180 | 0.41882 | 0.91578 | 0.64872 | `{'64': 2, '96': 16, '128': 46}` |
| `m515_lora_fixed_p128` | 0.46747 | 0.88620 | 0.57180 | 0.41864 | 0.92828 | 0.66954 | `{}` |
| `m515_lora_adaptive_t045_055` | 0.46642 | 0.87839 | 0.57272 | 0.41725 | 0.87187 | 0.58944 | `{'64': 18, '96': 35, '128': 11}` |
| `m515_lora_adaptive_t050_060` | 0.46642 | 0.87526 | 0.57272 | 0.41670 | 0.90000 | 0.62891 | `{'64': 7, '96': 22, '128': 35}` |
| `m515_lora_fixed_p96` | 0.46636 | 0.87786 | 0.57180 | 0.41645 | 0.89047 | 0.60552 | `{}` |
| `m515_lora_fixed_p64` | 0.46533 | 0.84621 | 0.57371 | 0.41271 | 0.82234 | 0.51523 | `{}` |

## Route Training

`{'groups': 32, 'load_balance_weight': 0.0, 'negative_k': 24, 'negative_overlap_weight': 0.0, 'positive_k': 8, 'positive_overlap_weight': 0.0, 'route_train_epochs': 1, 'soft_temperature': 0.05, 'temperature': 0.08, 'anchor_trace': [1.41511936], 'bce_trace': [2.30639815], 'listwise_trace': [0.24486446], 'load_balance_trace': [313.32152128], 'loss_trace': [1.89434977], 'negative_trace': [0.7125319], 'negative_overlap_trace': [0.24289822], 'positive_overlap_trace': [1.64007464]}`

## Base Training

`{'device': 'cuda', 'epochs': 4, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 768, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [6.7788105, 3.09679985, 2.58313489, 2.30879951], 'active_magnitude_trace': [0.01615529, 0.00467427, 0.0032409, 0.00269092], 'dense_cosine_trace': [0.01943006, 0.00896948, 0.0065806, 0.00527003], 'dense_mse_trace': [3.795e-05, 1.752e-05, 1.285e-05, 1.029e-05], 'inactive_trace': [0.0882807, 0.01503376, 0.00992578, 0.00773174], 'loss_trace': [2.56029963, 1.25783396, 1.05672896, 0.94194841], 'support_cosine_trace': [0.77592731, 0.59375256, 0.5200429, 0.46408644], 'support_loss_trace': [2.54083133, 1.24884689, 1.05013549, 0.9366681], 'support_mse_trace': [0.10350182, 0.01890705, 0.01240867, 0.00971482]}`
