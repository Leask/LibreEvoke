# M534 Tied Dense Product Distillation

M534 is the corrected first-stage text-to-product route. It trains
document text to the dense-derived teacher surface and derives
posting coordinates directly from that dense output. It uses no
queries, qrels, BM25 features, route positives, or ranking loss.

## Macro

| Source | Active Recall | Cosine | Active Jaccard | Signed Active |
| --- | ---: | ---: | ---: | ---: |
| `epoch0_raw` | 0.94603 | 0.99026 | 0.90995 | 0.94603 |
| `best` | 0.94603 | 0.99026 | 0.90995 | 0.94603 |

## Training

`{'adapter': 'head', 'lora_modules': [], 'train_last_layers': 0, 'product_shape': 'tied_dense_coordinates', 'best_active_recall': 0.94602966, 'best_cosine': 0.99026477, 'best_epoch': 0, 'device': 'cuda', 'epochs': 2, 'initial_active_recall': 0.94602966, 'initial_cosine': 0.99026477, 'rows': 2048, 'total_parameters': 597098496, 'trace': [{'epoch': 0, 'eval_active_jaccard': 0.90994822, 'eval_active_magnitude_cosine': 0.9970016, 'eval_active_recall': 0.94602966, 'eval_cosine': 0.99026477, 'eval_mse': 1.901e-05, 'eval_sign_accuracy_on_target_active': 0.99981689, 'eval_signed_active_recall': 0.94602966}, {'active_bce': 0.27463301, 'active_magnitude': 2.59e-06, 'cosine': 0.00859889, 'inactive': 0.00047678, 'loss': 0.4947036, 'mse': 1.584e-05, 'relational': 0.00016943, 'sign': 0.26202002, 'epoch': 1, 'eval_active_jaccard': 0.8956456, 'eval_active_magnitude_cosine': 0.99678208, 'eval_active_recall': 0.93862915, 'eval_cosine': 0.98997355, 'eval_mse': 1.958e-05, 'eval_sign_accuracy_on_target_active': 0.99980164, 'eval_signed_active_recall': 0.93862915}, {'active_bce': 0.27306314, 'active_magnitude': 2.73e-06, 'cosine': 0.00871422, 'inactive': 0.00047249, 'loss': 0.49231748, 'mse': 1.607e-05, 'relational': 0.00016767, 'sign': 0.2609727, 'epoch': 2, 'eval_active_jaccard': 0.88829677, 'eval_active_magnitude_cosine': 0.99665638, 'eval_active_recall': 0.93476868, 'eval_cosine': 0.98978037, 'eval_mse': 1.996e-05, 'eval_sign_accuracy_on_target_active': 0.99980164, 'eval_signed_active_recall': 0.93476868}], 'trainable_parameters': 1048576}`

## Task Diagnostics

| Task | Train Docs | Eval Docs | Active | Cosine | Signed Active |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 2048 | 512 | 0.94603 | 0.99026 | 0.94603 |

## Config

`{'active_dims': 128, 'adapter': 'head', 'eval_doc_rows': 512, 'max_doc_rows_per_task': 2048, 'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': '2c4d510dd4a732063c31a0f70193e35067b51fd8', 'shared_root': '/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks', 'tasks': ['FiQA2018'], 'teacher_surface': 'row_int8'}`
