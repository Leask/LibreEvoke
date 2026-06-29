# M509 PPLX Direct Posting Encoder

M509a freezes the PPLX root and trains dense/support heads against
row-int8 dense plus M508 direct posting targets.  This is a smoke gate
before LoRA or last-layer transfer.

## Config

- Tasks: `FiQA2018`
- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- Train last layers: `1`
- Trainable parameters: `20982016`

## Macro Diagnostics

| Metric | Value |
| --- | ---: |
| `doc_dense_cosine` | 0.94648 |
| `doc_dense_mse` | 0.00010 |
| `doc_support_active_jaccard` | 0.13415 |
| `doc_support_cosine` | 0.32498 |
| `doc_support_mse` | 0.01894 |
| `query_dense_cosine` | 0.95150 |
| `query_dense_mse` | 0.00009 |
| `query_support_active_jaccard` | 0.13954 |
| `query_support_cosine` | 0.27728 |
| `query_support_mse` | 0.01606 |
| `subset_candidate_recall_at_100` | 0.56156 |

## Task Diagnostics

| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | Query Support Cos | Doc Active Jaccard | Query Active Jaccard | Subset Cand R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.94648 | 0.95150 | 0.32498 | 0.27728 | 0.13415 | 0.13954 | 0.56156 |

## Training Trace

`{'device': 'cuda', 'epochs': 2, 'rows': 384, 'total_parameters': 601300992, 'train_last_layers': 1, 'trainable_parameters': 20982016, 'variant': 'pplx_direct_posting_head', 'active_bce_trace': [7.9774245, 3.18711266], 'active_magnitude_trace': [0.02768374, 0.01174002], 'dense_cosine_trace': [0.04803714, 0.02945153], 'dense_mse_trace': [9.382e-05, 5.752e-05], 'inactive_trace': [0.11774537, 0.01595511], 'loss_trace': [3.02404362, 1.36597581], 'support_cosine_trace': [0.82394893, 0.68729061], 'support_loss_trace': [2.97591266, 1.33646676], 'support_mse_trace': [0.14544486, 0.02767185]}`
