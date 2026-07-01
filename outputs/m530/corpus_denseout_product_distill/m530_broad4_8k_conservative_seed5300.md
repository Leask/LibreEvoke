# M530 Corpus Denseout Product Distillation

M530 is document-only first-stage distillation. It infers the dense
posting product from materialized corpus embeddings, then learns a
small residual adapter over raw PPLX denseout. Queries, qrels, BM25,
and ranking losses are not training inputs.

## Macro

| Source | Cosine | Active Recall | Active Jaccard | Signed Active | Sign Acc | MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_denseout` | 0.99160 | 0.93867 | 0.89350 | 0.93867 | 0.99997 | 0.00001593 |
| `adapted_denseout` | 0.99160 | 0.93867 | 0.89350 | 0.93867 | 0.99997 | 0.00001593 |

## Task Diagnostics

| Task | Train Docs | Eval Docs | Raw Active | Adapted Active | Raw Cos | Adapted Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 8192 | 1024 | 0.95245 | 0.95245 | 0.99164 | 0.99164 |
| `ArguAna` | 8192 | 482 | 0.94792 | 0.94792 | 0.99419 | 0.99419 |
| `SCIDOCS` | 8192 | 1024 | 0.94028 | 0.94028 | 0.99273 | 0.99273 |
| `TRECCOVID` | 8192 | 1024 | 0.91402 | 0.91402 | 0.98785 | 0.98785 |

## Config

`{'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': '2c4d510dd4a732063c31a0f70193e35067b51fd8', 'tasks': ['FiQA2018', 'ArguAna', 'SCIDOCS', 'TRECCOVID'], 'teacher_surface': 'row_int8', 'train_rows': 32768, 'active_dims': 128, 'eval_doc_rows': 1024, 'max_doc_rows_per_task': 8192, 'max_train_total': 0, 'shared_root': '/workspace/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks'}`

## Training

`{'best_active_recall': 0.93866928, 'best_epoch': 0, 'epochs': 8, 'initial_active_recall': 0.93866928, 'initial_cosine': 0.99159989, 'trace': [{'active_bce': 0.27628228, 'active_magnitude': 2.44e-06, 'cosine': 0.00835746, 'inactive': 0.00048068, 'loss': 0.08765788, 'mse': 1.626e-05, 'raw_anchor': 0.00015237, 'sign': 0.26268458, 'eval_active_recall': 0.93785729, 'eval_cosine': 0.99179241, 'epoch': 1}, {'active_bce': 0.27625157, 'active_magnitude': 2.37e-06, 'cosine': 0.00816587, 'inactive': 0.00048073, 'loss': 0.08695182, 'mse': 1.592e-05, 'raw_anchor': 0.00018861, 'sign': 0.26259715, 'eval_active_recall': 0.93745103, 'eval_cosine': 0.9918187, 'epoch': 2}, {'active_bce': 0.27621106, 'active_magnitude': 2.35e-06, 'cosine': 0.00807345, 'inactive': 0.0004807, 'loss': 0.08665634, 'mse': 1.574e-05, 'raw_anchor': 0.00023022, 'sign': 0.26254962, 'eval_active_recall': 0.93698377, 'eval_cosine': 0.99182071, 'epoch': 3}, {'active_bce': 0.2761693, 'active_magnitude': 2.33e-06, 'cosine': 0.00799445, 'inactive': 0.00048066, 'loss': 0.08639985, 'mse': 1.558e-05, 'raw_anchor': 0.00026417, 'sign': 0.26250869, 'eval_active_recall': 0.93666263, 'eval_cosine': 0.99181657, 'epoch': 4}, {'active_bce': 0.27613194, 'active_magnitude': 2.31e-06, 'cosine': 0.00791552, 'inactive': 0.00048062, 'loss': 0.0861428, 'mse': 1.543e-05, 'raw_anchor': 0.00029743, 'sign': 0.26246916, 'eval_active_recall': 0.93621372, 'eval_cosine': 0.99181029, 'epoch': 5}, {'active_bce': 0.27609268, 'active_magnitude': 2.28e-06, 'cosine': 0.00783681, 'inactive': 0.00048056, 'loss': 0.08589163, 'mse': 1.528e-05, 'raw_anchor': 0.00033334, 'sign': 0.26242856, 'eval_active_recall': 0.93583678, 'eval_cosine': 0.9918042, 'epoch': 6}, {'active_bce': 0.27605616, 'active_magnitude': 2.25e-06, 'cosine': 0.00775565, 'inactive': 0.00048051, 'loss': 0.08564414, 'mse': 1.512e-05, 'raw_anchor': 0.00037584, 'sign': 0.26238825, 'eval_active_recall': 0.93531231, 'eval_cosine': 0.99178435, 'epoch': 7}, {'active_bce': 0.27602011, 'active_magnitude': 2.23e-06, 'cosine': 0.00767792, 'inactive': 0.00048045, 'loss': 0.08539252, 'mse': 1.497e-05, 'raw_anchor': 0.00040936, 'sign': 0.26234871, 'eval_active_recall': 0.93489939, 'eval_cosine': 0.99176644, 'epoch': 8}], 'trainable_parameters': 4198401, 'train_rows': 32768}`
