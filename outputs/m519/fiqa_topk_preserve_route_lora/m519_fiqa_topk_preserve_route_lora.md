# M519 TopK-Preserve Route LoRA

M519 returns to the encoder/support route objective after M516-M518
rejected simple adaptive prefix controllers.  It expands dense-teacher
positive coverage in the route phase and compares same-run presets.

## Config

- Tasks: `FiQA2018`
- Presets: `baseline_pos8, preserve_pos32, preserve_pos64, preserve_pos32_e2`
- Route prefixes: `['64', '96', '128']`
- Route doc limit: `4096`

## Preset Matrix

| Preset | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_pos8` | `m511_lora_support_candidates_p128` | 0.46747 | 0.88620 | 0.57175 | 0.41862 | 0.92859 | 0.67009 |
| `baseline_pos8` | `m511_lora_support_candidates_p64` | 0.46533 | 0.84751 | 0.57371 | 0.41287 | 0.82344 | 0.51522 |
| `baseline_pos8` | `m511_lora_support_candidates_p96` | 0.46636 | 0.87786 | 0.57180 | 0.41645 | 0.89047 | 0.60588 |
| `preserve_pos32` | `m511_lora_support_candidates_p128` | 0.44621 | 0.85714 | 0.55229 | 0.39647 | 0.89734 | 0.64155 |
| `preserve_pos32` | `m511_lora_support_candidates_p64` | 0.44066 | 0.82054 | 0.55498 | 0.39131 | 0.78500 | 0.48908 |
| `preserve_pos32` | `m511_lora_support_candidates_p96` | 0.44779 | 0.83371 | 0.55490 | 0.39776 | 0.86219 | 0.58066 |
| `preserve_pos64` | `m511_lora_support_candidates_p128` | 0.45456 | 0.87016 | 0.55644 | 0.40172 | 0.92812 | 0.68493 |
| `preserve_pos64` | `m511_lora_support_candidates_p64` | 0.44699 | 0.82496 | 0.55682 | 0.39382 | 0.83484 | 0.52586 |
| `preserve_pos64` | `m511_lora_support_candidates_p96` | 0.45303 | 0.86090 | 0.55682 | 0.39947 | 0.89625 | 0.62003 |
| `preserve_pos32_e2` | `m511_lora_support_candidates_p128` | 0.44999 | 0.84699 | 0.55865 | 0.40023 | 0.82688 | 0.62573 |
| `preserve_pos32_e2` | `m511_lora_support_candidates_p64` | 0.42007 | 0.74888 | 0.53014 | 0.36773 | 0.67359 | 0.46734 |
| `preserve_pos32_e2` | `m511_lora_support_candidates_p96` | 0.44404 | 0.82746 | 0.56299 | 0.39032 | 0.76813 | 0.55883 |

## Route Training

| Preset | Pos K | Neg K | Epochs | Anchor | BCE | PosOv | NegOv | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline_pos8` | 8 | 24 | 1 | 0.25 | 0.50 | 0.00 | 0.00 | `[1.89434977]` |
| `preserve_pos32` | 32 | 64 | 1 | 0.35 | 0.70 | 0.05 | 0.02 | `[2.32827011]` |
| `preserve_pos64` | 64 | 64 | 1 | 0.40 | 0.75 | 0.06 | 0.02 | `[1.97872201]` |
| `preserve_pos32_e2` | 32 | 64 | 2 | 0.40 | 0.70 | 0.06 | 0.02 | `[2.35377952, 1.01675301]` |

## Base Training

`{'device': 'cuda', 'epochs': 4, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 768, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [6.7788105, 3.09679985, 2.58313489, 2.30879951], 'active_magnitude_trace': [0.01615529, 0.00467427, 0.0032409, 0.00269092], 'dense_cosine_trace': [0.01943006, 0.00896948, 0.0065806, 0.00527003], 'dense_mse_trace': [3.795e-05, 1.752e-05, 1.285e-05, 1.029e-05], 'inactive_trace': [0.0882807, 0.01503376, 0.00992578, 0.00773174], 'loss_trace': [2.56029963, 1.25783396, 1.05672896, 0.94194841], 'support_cosine_trace': [0.77592731, 0.59375256, 0.5200429, 0.46408644], 'support_loss_trace': [2.54083133, 1.24884689, 1.05013549, 0.9366681], 'support_mse_trace': [0.10350182, 0.01890705, 0.01240867, 0.00971482]}`
