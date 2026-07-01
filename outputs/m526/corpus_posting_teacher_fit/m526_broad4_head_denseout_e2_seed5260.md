# M526 Corpus Posting Teacher Fit

M526 is query-independent corpus distillation.  It trains only from
document text to deterministic dense-derived posting targets; qrels,
BM25, route positives, and ranking losses are not used.

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Target mode: `dense_signed`
- Adapter: `head`
- Teacher surface: `row_int8`
- Model revision: `2c4d510dd4a732063c31a0f70193e35067b51fd8`
- Train rows: `8192`
- Trainable parameters: `2097152`

## Macro Teacher-Fit Diagnostics

| Metric | Value |
| --- | ---: |
| `active_jaccard` | 0.70594 |
| `active_magnitude_cosine` | 0.99140 |
| `active_recall` | 0.82547 |
| `dense_cosine` | 0.98708 |
| `dense_mse` | 0.00003 |
| `sign_accuracy_on_target_active` | 0.99993 |
| `signed_active_recall` | 0.82547 |
| `support_cosine` | 0.97216 |
| `support_mse` | 0.00006 |

## Task Diagnostics

| Task | Dense Cos | Support Cos | Active Jaccard | Active Recall | Signed Active Recall | Sign Acc | Active Mag Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | 0.98901 | 0.97403 | 0.71420 | 0.83138 | 0.83138 | 0.99995 | 0.99207 |
| `FiQA2018` | 0.98621 | 0.97137 | 0.70935 | 0.82695 | 0.82695 | 0.99984 | 0.99115 |
| `SCIDOCS` | 0.98865 | 0.97378 | 0.70941 | 0.82825 | 0.82825 | 0.99995 | 0.99185 |
| `TRECCOVID` | 0.98444 | 0.96946 | 0.69078 | 0.81530 | 0.81530 | 0.99999 | 0.99053 |

## Training Trace

`{'adapter': 'head', 'lora_modules': [], 'train_last_layers': 0, 'posting_head': 'dense_output_linear', 'posting_init': 'identity', 'device': 'cuda', 'epochs': 2, 'rows': 8192, 'total_parameters': 598147072, 'trainable_parameters': 2097152, 'active_bce_trace': [0.94706746, 0.92646308], 'active_magnitude_trace': [9.03e-06, 1.139e-05], 'dense_cosine_trace': [0.01353094, 0.01286836], 'dense_mse_trace': [2.595e-05, 2.466e-05], 'inactive_trace': [0.0004256, 0.00037829], 'loss_trace': [0.50417087, 0.50047329], 'sign_trace': [0.28354728, 0.29412916], 'support_cosine_trace': [0.02659577, 0.02792892], 'support_mse_trace': [5.23e-05, 5.912e-05]}`
