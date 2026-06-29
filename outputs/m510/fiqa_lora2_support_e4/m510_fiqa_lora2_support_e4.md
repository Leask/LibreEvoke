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
| `doc_dense_cosine` | 0.93503 |
| `doc_dense_mse` | 0.00013 |
| `doc_support_active_jaccard` | 0.15510 |
| `doc_support_cosine` | 0.45249 |
| `doc_support_mse` | 0.00682 |
| `query_dense_cosine` | 0.93915 |
| `query_dense_mse` | 0.00012 |
| `query_support_active_jaccard` | 0.17172 |
| `query_support_cosine` | 0.41990 |
| `query_support_mse` | 0.00652 |
| `subset_candidate_recall_at_100` | 0.62000 |

## Task Diagnostics

| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | Query Support Cos | Doc Active Jaccard | Query Active Jaccard | Subset Cand R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.93503 | 0.93915 | 0.45249 | 0.41990 | 0.15510 | 0.17172 | 0.62000 |

## LoRA Modules

`['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj']`

## Training Trace

`{'device': 'cuda', 'epochs': 4, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 384, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [7.60735321, 2.7019527, 2.203686, 1.91178322], 'active_magnitude_trace': [0.03393304, 0.01379688, 0.00758454, 0.00448013], 'dense_cosine_trace': [0.04949025, 0.03570435, 0.02776059, 0.02161567], 'dense_mse_trace': [9.666e-05, 6.974e-05, 5.422e-05, 4.222e-05], 'inactive_trace': [0.11164254, 0.01115799, 0.00702903, 0.0050193], 'loss_trace': [9.61258698, 4.20347357, 3.54206944, 3.04308105], 'support_cosine_trace': [0.79611379, 0.69387746, 0.63295549, 0.54079837], 'support_loss_trace': [4.78149986, 2.08384991, 1.75712717, 1.51071167], 'support_mse_trace': [0.14554352, 0.02497604, 0.01460361, 0.00944104]}`
