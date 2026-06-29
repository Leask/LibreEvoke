# M509 PPLX Direct Posting Encoder

M509a freezes the PPLX root and trains dense/support heads against
row-int8 dense plus M508 direct posting targets.  This is a smoke gate
before LoRA or last-layer transfer.

## Config

- Tasks: `FiQA2018`
- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- Train last layers: `0`
- Trainable parameters: `5251072`

## Macro Diagnostics

| Metric | Value |
| --- | ---: |
| `doc_dense_cosine` | 0.94804 |
| `doc_dense_mse` | 0.00010 |
| `doc_support_active_jaccard` | 0.10525 |
| `doc_support_cosine` | 0.33928 |
| `doc_support_mse` | 0.02758 |
| `query_dense_cosine` | 0.95330 |
| `query_dense_mse` | 0.00009 |
| `query_support_active_jaccard` | 0.11334 |
| `query_support_cosine` | 0.28714 |
| `query_support_mse` | 0.02032 |
| `subset_candidate_recall_at_100` | 0.57719 |

## Task Diagnostics

| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | Query Support Cos | Doc Active Jaccard | Query Active Jaccard | Subset Cand R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.94804 | 0.95330 | 0.33928 | 0.28714 | 0.10525 | 0.11334 | 0.57719 |

## Training Trace

`{'device': 'cuda', 'epochs': 2, 'rows': 384, 'total_parameters': 601300992, 'train_last_layers': 0, 'trainable_parameters': 5251072, 'variant': 'pplx_direct_posting_head', 'active_bce_trace': [8.57984879, 3.78287095], 'active_magnitude_trace': [0.02999068, 0.01374194], 'dense_cosine_trace': [0.04811885, 0.02666374], 'dense_mse_trace': [9.398e-05, 5.208e-05], 'inactive_trace': [0.13211927, 0.02391835], 'loss_trace': [3.22586996, 1.5435727], 'support_cosine_trace': [0.82804972, 0.66718247], 'support_loss_trace': [3.17765713, 1.51685688], 'support_mse_trace': [0.1620781, 0.03758905]}`
