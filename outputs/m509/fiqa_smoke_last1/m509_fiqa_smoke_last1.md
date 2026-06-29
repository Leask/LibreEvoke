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
| `doc_dense_cosine` | 0.96432 |
| `doc_dense_mse` | 0.00007 |
| `doc_support_active_jaccard` | 0.09593 |
| `doc_support_cosine` | 0.22463 |
| `doc_support_mse` | 0.09661 |
| `query_dense_cosine` | 0.95188 |
| `query_dense_mse` | 0.00009 |
| `query_support_active_jaccard` | 0.09466 |
| `query_support_cosine` | 0.17300 |
| `query_support_mse` | 0.09631 |
| `subset_candidate_recall_at_100` | 0.64250 |

## Task Diagnostics

| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | Query Support Cos | Doc Active Jaccard | Query Active Jaccard | Subset Cand R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.96432 | 0.95188 | 0.22463 | 0.17300 | 0.09593 | 0.09466 | 0.64250 |

## Training Trace

`{'device': 'cuda', 'epochs': 1, 'rows': 192, 'total_parameters': 601300992, 'train_last_layers': 1, 'trainable_parameters': 20982016, 'variant': 'pplx_direct_posting_head', 'active_bce_trace': [10.25490609], 'active_magnitude_trace': [0.03502905], 'dense_cosine_trace': [0.04028453], 'dense_mse_trace': [7.868e-05], 'inactive_trace': [0.17711174], 'loss_trace': [3.79646067], 'support_cosine_trace': [0.86807983], 'support_loss_trace': [3.75609746], 'support_mse_trace': [0.21220968]}`
