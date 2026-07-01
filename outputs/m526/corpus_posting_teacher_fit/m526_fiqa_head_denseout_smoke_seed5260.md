# M526 Corpus Posting Teacher Fit

M526 is query-independent corpus distillation.  It trains only from
document text to deterministic dense-derived posting targets; qrels,
BM25, route positives, and ranking losses are not used.

## Config

- Tasks: `FiQA2018`
- Target mode: `dense_signed`
- Adapter: `head`
- Teacher surface: `row_int8`
- Model revision: `2c4d510dd4a732063c31a0f70193e35067b51fd8`
- Train rows: `512`
- Trainable parameters: `2097152`

## Macro Teacher-Fit Diagnostics

| Metric | Value |
| --- | ---: |
| `active_jaccard` | 0.70481 |
| `active_magnitude_cosine` | 0.99145 |
| `active_recall` | 0.82495 |
| `dense_cosine` | 0.98727 |
| `dense_mse` | 0.00002 |
| `sign_accuracy_on_target_active` | 0.99994 |
| `signed_active_recall` | 0.82495 |
| `support_cosine` | 0.97107 |
| `support_mse` | 0.00006 |

## Task Diagnostics

| Task | Dense Cos | Support Cos | Active Jaccard | Active Recall | Signed Active Recall | Sign Acc | Active Mag Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.98727 | 0.97107 | 0.70481 | 0.82495 | 0.82495 | 0.99994 | 0.99145 |

## Training Trace

`{'adapter': 'head', 'lora_modules': [], 'train_last_layers': 0, 'posting_head': 'dense_output_linear', 'posting_init': 'identity', 'device': 'cuda', 'epochs': 1, 'rows': 512, 'total_parameters': 598147072, 'trainable_parameters': 2097152, 'active_bce_trace': [0.96520898], 'active_magnitude_trace': [8.19e-06], 'dense_cosine_trace': [0.01449936], 'dense_mse_trace': [2.832e-05], 'inactive_trace': [0.00047106], 'loss_trace': [0.50846718], 'sign_trace': [0.27093515], 'support_cosine_trace': [0.02798417], 'support_mse_trace': [5.415e-05]}`
