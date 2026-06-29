# M513 Route Objective Grid

M513 trains one base PPLX-LoRA model, then sweeps route objective
weights to recover candidate recall while keeping M512 fanout gains.
No BM25 or qrels are used in training.

## Config

- Tasks: `FiQA2018`
- Presets: `baseline, preserve16, preserve16_neg48_e2`
- Route prefixes: `['64', '96', '128']`
- Route doc limit: `4096`

## Preset Macro

| Preset | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | `m511_lora_support_candidates_p128` | 0.46711 | 0.87266 | 0.57163 | 0.41646 | 0.95359 | 0.74261 |
| `baseline` | `m511_lora_support_candidates_p64` | 0.46262 | 0.85294 | 0.57329 | 0.41208 | 0.85656 | 0.58523 |
| `baseline` | `m511_lora_support_candidates_p96` | 0.46711 | 0.87005 | 0.57247 | 0.41677 | 0.92484 | 0.68090 |
| `preserve16` | `m511_lora_support_candidates_p128` | 0.46248 | 0.87318 | 0.57153 | 0.41172 | 0.92953 | 0.69367 |
| `preserve16` | `m511_lora_support_candidates_p64` | 0.43738 | 0.81403 | 0.55780 | 0.38227 | 0.79844 | 0.52319 |
| `preserve16` | `m511_lora_support_candidates_p96` | 0.45224 | 0.85313 | 0.57314 | 0.39904 | 0.88328 | 0.62432 |
| `preserve16_neg48_e2` | `m511_lora_support_candidates_p128` | 0.46269 | 0.84922 | 0.57205 | 0.41092 | 0.84172 | 0.66830 |
| `preserve16_neg48_e2` | `m511_lora_support_candidates_p64` | 0.42322 | 0.75179 | 0.53490 | 0.37143 | 0.67594 | 0.49212 |
| `preserve16_neg48_e2` | `m511_lora_support_candidates_p96` | 0.45758 | 0.82824 | 0.57295 | 0.40520 | 0.78156 | 0.59632 |

## Route Training

| Preset | Pos K | Neg K | Epochs | Neg Weight | Anchor | Loss Trace |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline` | 8 | 24 | 1 | 0.200 | 0.250 | `[2.87503474]` |
| `preserve16` | 16 | 24 | 1 | 0.100 | 0.500 | `[3.62840354]` |
| `preserve16_neg48_e2` | 16 | 48 | 2 | 0.100 | 0.500 | `[4.00544745, 2.4473601]` |

## Base Training

`{'device': 'cuda', 'epochs': 4, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 768, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [6.8501687, 3.10286427, 2.58518577, 2.3105576], 'active_magnitude_trace': [0.01831366, 0.00524677, 0.00355472, 0.002926], 'dense_cosine_trace': [0.01940913, 0.00894587, 0.00657753, 0.0052577], 'dense_mse_trace': [3.791e-05, 1.747e-05, 1.285e-05, 1.027e-05], 'inactive_trace': [0.09005908, 0.01511971, 0.00994823, 0.00776584], 'loss_trace': [10.03656006, 4.96579885, 4.17724085, 3.72749162], 'support_cosine_trace': [0.77002126, 0.5914312, 0.51761776, 0.46163723], 'support_loss_trace': [5.00855637, 2.47841787, 2.08532548, 1.86111164], 'support_mse_trace': [0.10741824, 0.01956776, 0.0127428, 0.00998087]}`
