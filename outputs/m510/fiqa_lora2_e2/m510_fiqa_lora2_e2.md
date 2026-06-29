# M510 PPLX LoRA Direct Posting

M510 trains internal lightweight LoRA adapters on the PPLX root while
keeping the M508 direct posting target and no-BM25 first-stage loss.

## Config

- Tasks: `FiQA2018`
- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- LoRA layers: `2`
- LoRA rank: `8`
- Trainable parameters: `5611520`

## Macro Diagnostics

| Metric | Value |
| --- | ---: |
| `doc_dense_cosine` | 0.93961 |
| `doc_dense_mse` | 0.00012 |
| `doc_support_active_jaccard` | 0.13784 |
| `doc_support_cosine` | 0.32804 |
| `doc_support_mse` | 0.01237 |
| `query_dense_cosine` | 0.94391 |
| `query_dense_mse` | 0.00011 |
| `query_support_active_jaccard` | 0.13654 |
| `query_support_cosine` | 0.27327 |
| `query_support_mse` | 0.01191 |
| `subset_candidate_recall_at_100` | 0.56266 |

## Task Diagnostics

| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | Query Support Cos | Doc Active Jaccard | Query Active Jaccard | Subset Cand R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.93961 | 0.94391 | 0.32804 | 0.27327 | 0.13784 | 0.13654 | 0.56266 |

## LoRA Modules

`['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj']`

## Training Trace

`{'device': 'cuda', 'epochs': 2, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 384, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [7.52182817, 2.6994009], 'active_magnitude_trace': [0.02673872, 0.01102878], 'dense_cosine_trace': [0.04958326, 0.03460899], 'dense_mse_trace': [9.684e-05, 6.76e-05], 'inactive_trace': [0.10937285, 0.01102165], 'loss_trace': [2.87777615, 1.2328968], 'support_cosine_trace': [0.82248735, 0.71605128], 'support_loss_trace': [2.82809639, 1.19822025], 'support_mse_trace': [0.13611828, 0.02210308]}`
