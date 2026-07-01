# M526 Corpus Posting Teacher Fit

M526 is query-independent corpus distillation.  It trains only from
document text to deterministic dense-derived posting targets; qrels,
BM25, route positives, and ranking losses are not used.

## Config

- Tasks: `FiQA2018`
- Target mode: `dense_signed`
- Adapter: `lora`
- Teacher surface: `row_int8`
- Model revision: `2c4d510dd4a732063c31a0f70193e35067b51fd8`
- Train rows: `512`
- Trainable parameters: `2457600`

## Macro Teacher-Fit Diagnostics

| Metric | Value |
| --- | ---: |
| `active_jaccard` | 0.70452 |
| `active_magnitude_cosine` | 0.99145 |
| `active_recall` | 0.82474 |
| `dense_cosine` | 0.98727 |
| `dense_mse` | 0.00002 |
| `sign_accuracy_on_target_active` | 0.99994 |
| `signed_active_recall` | 0.82474 |
| `support_cosine` | 0.97106 |
| `support_mse` | 0.00006 |

## Task Diagnostics

| Task | Dense Cos | Support Cos | Active Jaccard | Active Recall | Signed Active Recall | Sign Acc | Active Mag Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.98727 | 0.97106 | 0.70452 | 0.82474 | 0.82474 | 0.99994 | 0.99145 |

## Training Trace

`{'adapter': 'lora', 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'train_last_layers': 2, 'posting_head': 'dense_output_linear', 'posting_init': 'identity', 'device': 'cuda', 'epochs': 1, 'rows': 512, 'total_parameters': 598507520, 'trainable_parameters': 2457600, 'active_bce_trace': [0.96521387], 'active_magnitude_trace': [8.19e-06], 'dense_cosine_trace': [0.01450088], 'dense_mse_trace': [2.832e-05], 'inactive_trace': [0.00047107], 'loss_trace': [0.5084713], 'sign_trace': [0.27093241], 'support_cosine_trace': [0.02798739], 'support_mse_trace': [5.416e-05]}`
