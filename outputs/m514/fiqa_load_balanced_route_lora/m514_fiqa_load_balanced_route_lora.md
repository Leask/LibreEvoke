# M514 Load-Balanced Route LoRA

M514 adds soft coordinate-overlap and document coordinate-load losses
to the M512 route phase.  Training still uses only text, dense teacher
neighbours, and sampled corpus negatives; no BM25 or qrels are used in
training.

## Config

- Tasks: `FiQA2018`
- Presets: `baseline, load_light, load_medium, load_preserve`
- Route prefixes: `['64', '96', '128']`
- Route doc limit: `4096`

## Preset Macro

| Preset | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | `m511_lora_support_candidates_p128` | 0.46747 | 0.88620 | 0.57175 | 0.41862 | 0.92859 | 0.67009 |
| `baseline` | `m511_lora_support_candidates_p64` | 0.46533 | 0.84751 | 0.57371 | 0.41287 | 0.82344 | 0.51522 |
| `baseline` | `m511_lora_support_candidates_p96` | 0.46636 | 0.87786 | 0.57180 | 0.41645 | 0.89047 | 0.60588 |
| `load_light` | `m511_lora_support_candidates_p128` | 0.46931 | 0.88359 | 0.57267 | 0.41779 | 0.93750 | 0.81672 |
| `load_light` | `m511_lora_support_candidates_p64` | 0.44176 | 0.79349 | 0.52814 | 0.39137 | 0.74734 | 0.58229 |
| `load_light` | `m511_lora_support_candidates_p96` | 0.47147 | 0.86146 | 0.57346 | 0.41830 | 0.86906 | 0.72038 |
| `load_medium` | `m511_lora_support_candidates_p128` | 0.44427 | 0.82708 | 0.53117 | 0.39751 | 0.81328 | 0.83771 |
| `load_medium` | `m511_lora_support_candidates_p64` | 0.36924 | 0.61235 | 0.49640 | 0.31475 | 0.56047 | 0.59588 |
| `load_medium` | `m511_lora_support_candidates_p96` | 0.43203 | 0.78136 | 0.53852 | 0.38181 | 0.71219 | 0.74205 |
| `load_preserve` | `m511_lora_support_candidates_p128` | 0.46374 | 0.81042 | 0.58210 | 0.41043 | 0.84484 | 0.85907 |
| `load_preserve` | `m511_lora_support_candidates_p64` | 0.36763 | 0.61856 | 0.48276 | 0.31550 | 0.58969 | 0.62218 |
| `load_preserve` | `m511_lora_support_candidates_p96` | 0.43258 | 0.76391 | 0.55145 | 0.37535 | 0.74906 | 0.77239 |

## Route Training

| Preset | Pos K | Neg K | Load W | Pos W | NegOv W | Loss | Load |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `baseline` | 8 | 24 | 0.000 | 0.000 | 0.000 | `[1.89434977]` | `[313.32152128]` |
| `load_light` | 8 | 24 | 0.030 | 0.030 | 0.030 | `[12.73967639]` | `[237.43988681]` |
| `load_medium` | 8 | 24 | 0.080 | 0.060 | 0.060 | `[18.05592471]` | `[121.00995341]` |
| `load_preserve` | 16 | 24 | 0.040 | 0.100 | 0.040 | `[13.66059734]` | `[174.04683423]` |

## Base Training

`{'device': 'cuda', 'epochs': 4, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 768, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [6.7788105, 3.09679985, 2.58313489, 2.30879951], 'active_magnitude_trace': [0.01615529, 0.00467427, 0.0032409, 0.00269092], 'dense_cosine_trace': [0.01943006, 0.00896948, 0.0065806, 0.00527003], 'dense_mse_trace': [3.795e-05, 1.752e-05, 1.285e-05, 1.029e-05], 'inactive_trace': [0.0882807, 0.01503376, 0.00992578, 0.00773174], 'loss_trace': [2.56029963, 1.25783396, 1.05672896, 0.94194841], 'support_cosine_trace': [0.77592731, 0.59375256, 0.5200429, 0.46408644], 'support_loss_trace': [2.54083133, 1.24884689, 1.05013549, 0.9366681], 'support_mse_trace': [0.10350182, 0.01890705, 0.01240867, 0.00971482]}`
