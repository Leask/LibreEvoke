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
- Trainable parameters: `5251072`

## Macro Teacher-Fit Diagnostics

| Metric | Value |
| --- | ---: |
| `active_jaccard` | 0.11044 |
| `active_magnitude_cosine` | 0.55339 |
| `active_recall` | 0.19806 |
| `dense_cosine` | 0.98823 |
| `dense_mse` | 0.00002 |
| `sign_accuracy_on_target_active` | 0.73807 |
| `signed_active_recall` | 0.18494 |
| `support_cosine` | 0.30487 |
| `support_mse` | 0.05185 |

## Task Diagnostics

| Task | Dense Cos | Support Cos | Active Jaccard | Active Recall | Signed Active Recall | Sign Acc | Active Mag Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.98823 | 0.30487 | 0.11044 | 0.19806 | 0.18494 | 0.73807 | 0.55339 |

## Training Trace

`{'adapter': 'head', 'train_last_layers': 0, 'device': 'cuda', 'epochs': 1, 'rows': 512, 'total_parameters': 601300992, 'trainable_parameters': 5251072, 'active_bce_trace': [8.75964278], 'active_magnitude_trace': [0.0220544], 'dense_cosine_trace': [0.01352318], 'dense_mse_trace': [2.641e-05], 'inactive_trace': [0.1352731], 'loss_trace': [4.92326144], 'sign_trace': [1.77821134], 'support_cosine_trace': [0.76552845], 'support_mse_trace': [0.15545801]}`
