# M510 PPLX LoRA Direct Posting

M510 trains internal lightweight LoRA adapters on the PPLX root while
keeping the M508 direct posting target and no-BM25 first-stage loss.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- LoRA layers: `2`
- LoRA rank: `8`
- Trainable parameters: `5611520`

## Macro Diagnostics

| Metric | Value |
| --- | ---: |
| `doc_dense_cosine` | 0.92694 |
| `doc_dense_mse` | 0.00014 |
| `doc_support_active_jaccard` | 0.17351 |
| `doc_support_cosine` | 0.35586 |
| `doc_support_mse` | 0.00226 |
| `query_dense_cosine` | 0.92844 |
| `query_dense_mse` | 0.00014 |
| `query_support_active_jaccard` | 0.19364 |
| `query_support_cosine` | 0.35892 |
| `query_support_mse` | 0.00214 |
| `subset_candidate_recall_at_100` | 0.64258 |

## Task Diagnostics

| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | Query Support Cos | Doc Active Jaccard | Query Active Jaccard | Subset Cand R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | 0.91859 | 0.90360 | 0.30367 | 0.29227 | 0.18976 | 0.18904 | 0.58531 |
| `FiQA2018` | 0.94077 | 0.92562 | 0.40935 | 0.32749 | 0.17249 | 0.16644 | 0.63219 |
| `SCIDOCS` | 0.92007 | 0.91048 | 0.28101 | 0.22556 | 0.16770 | 0.16928 | 0.54312 |
| `TRECCOVID` | 0.92835 | 0.97407 | 0.42941 | 0.59037 | 0.16409 | 0.24980 | 0.80969 |

## LoRA Modules

`['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj']`

## Training Trace

`{'device': 'cuda', 'epochs': 4, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 768, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [5.80405474, 2.09624314, 1.50365341, 1.16443658], 'active_magnitude_trace': [0.01522372, 0.00462285, 0.00395176, 0.00197865], 'dense_cosine_trace': [0.05885426, 0.04461603, 0.03489462, 0.02835747], 'dense_mse_trace': [0.00011495, 8.714e-05, 6.815e-05, 5.539e-05], 'inactive_trace': [0.07635847, 0.00647692, 0.00278733, 0.00117682], 'loss_trace': [7.93864298, 3.75767779, 2.87989807, 2.26004052], 'support_cosine_trace': [0.92933041, 0.79237491, 0.6597814, 0.52836013], 'support_loss_trace': [3.9398365, 1.85648715, 1.42246759, 1.11581361], 'support_mse_trace': [0.09172785, 0.01123826, 0.00685195, 0.00323307]}`
