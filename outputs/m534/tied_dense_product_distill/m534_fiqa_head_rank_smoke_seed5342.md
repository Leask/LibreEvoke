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

`{'adapter': 'head', 'lora_modules': [], 'train_last_layers': 0, 'product_shape': 'tied_dense_coordinates', 'best_active_recall': 0.94602966, 'best_cosine': 0.99026477, 'best_epoch': 0, 'device': 'cuda', 'epochs': 2, 'initial_active_recall': 0.94602966, 'initial_cosine': 0.99026477, 'rows': 2048, 'total_parameters': 597098496, 'trace': [{'epoch': 0, 'eval_active_jaccard': 0.90994822, 'eval_active_magnitude_cosine': 0.9970016, 'eval_active_recall': 0.94602966, 'eval_cosine': 0.99026477, 'eval_mse': 1.901e-05, 'eval_sign_accuracy_on_target_active': 0.99981689, 'eval_signed_active_recall': 0.94602966}, {'active_bce': 0.27495269, 'active_magnitude': 2.51e-06, 'active_rank': 0.00267862, 'cosine': 0.00851871, 'inactive': 0.00047788, 'loss': 0.43711328, 'mse': 1.568e-05, 'relational': 0.00016866, 'sign': 0.26216907, 'epoch': 1, 'eval_active_jaccard': 0.9042944, 'eval_active_magnitude_cosine': 0.99691406, 'eval_active_recall': 0.94306946, 'eval_cosine': 0.99009669, 'eval_mse': 1.934e-05, 'eval_sign_accuracy_on_target_active': 0.99981689, 'eval_signed_active_recall': 0.94306946}, {'active_bce': 0.27425914, 'active_magnitude': 2.58e-06, 'active_rank': 0.00248958, 'cosine': 0.00862429, 'inactive': 0.00047596, 'loss': 0.43435594, 'mse': 1.589e-05, 'relational': 0.0001607, 'sign': 0.26171656, 'epoch': 2, 'eval_active_jaccard': 0.90036308, 'eval_active_magnitude_cosine': 0.99685324, 'eval_active_recall': 0.94107056, 'eval_cosine': 0.98999238, 'eval_mse': 1.955e-05, 'eval_sign_accuracy_on_target_active': 0.99981689, 'eval_signed_active_recall': 0.94107056}], 'trainable_parameters': 1048576}`

## Task Diagnostics

| Task | Train Docs | Eval Docs | Active | Cosine | Signed Active |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 2048 | 512 | 0.94603 | 0.99026 | 0.94603 |

## Config

`{'active_dims': 128, 'adapter': 'head', 'eval_doc_rows': 512, 'max_doc_rows_per_task': 2048, 'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': '2c4d510dd4a732063c31a0f70193e35067b51fd8', 'shared_root': '/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks', 'tasks': ['FiQA2018'], 'teacher_surface': 'row_int8'}`
