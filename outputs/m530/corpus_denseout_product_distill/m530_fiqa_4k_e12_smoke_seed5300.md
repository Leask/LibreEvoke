# M530 Corpus Denseout Product Distillation

M530 is document-only first-stage distillation. It infers the dense
posting product from materialized corpus embeddings, then learns a
small residual adapter over raw PPLX denseout. Queries, qrels, BM25,
and ranking losses are not training inputs.

## Macro

| Source | Cosine | Active Recall | Active Jaccard | Signed Active | Sign Acc | MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_denseout` | 0.98915 | 0.94241 | 0.90397 | 0.94241 | 0.99986 | 0.00002120 |
| `adapted_denseout` | 0.98888 | 0.93295 | 0.88576 | 0.93295 | 0.99986 | 0.00002172 |

## Task Diagnostics

| Task | Train Docs | Eval Docs | Raw Active | Adapted Active | Raw Cos | Adapted Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 4096 | 1024 | 0.94241 | 0.93295 | 0.98915 | 0.98888 |

## Config

`{'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': '2c4d510dd4a732063c31a0f70193e35067b51fd8', 'tasks': ['FiQA2018'], 'teacher_surface': 'row_int8', 'train_rows': 4096, 'active_dims': 128, 'eval_doc_rows': 1024, 'max_doc_rows_per_task': 4096, 'max_train_total': 0, 'shared_root': '/workspace/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks'}`

## Training

`{'best_active_recall': 0.93294525, 'epochs': 12, 'trace': [{'active_bce': 0.27542201, 'active_magnitude': 3e-06, 'cosine': 0.00997507, 'inactive': 0.00047919, 'loss': 0.1690449, 'mse': 1.924e-05, 'raw_anchor': 0.00149993, 'sign': 0.26250803, 'eval_active_recall': 0.93169403, 'eval_cosine': 0.98874086, 'epoch': 1}, {'active_bce': 0.27395998, 'active_magnitude': 2.72e-06, 'cosine': 0.00886782, 'inactive': 0.00047604, 'loss': 0.16600344, 'mse': 1.708e-05, 'raw_anchor': 0.00083983, 'sign': 0.26127447, 'eval_active_recall': 0.93294525, 'eval_cosine': 0.98887932, 'epoch': 2}, {'active_bce': 0.27302985, 'active_magnitude': 2.6e-06, 'cosine': 0.00842495, 'inactive': 0.00047394, 'loss': 0.16464254, 'mse': 1.622e-05, 'raw_anchor': 0.00086764, 'sign': 0.26051784, 'eval_active_recall': 0.92964935, 'eval_cosine': 0.98874545, 'epoch': 3}, {'active_bce': 0.27202681, 'active_magnitude': 2.5e-06, 'cosine': 0.00811069, 'inactive': 0.0004717, 'loss': 0.16352495, 'mse': 1.56e-05, 'raw_anchor': 0.00113625, 'sign': 0.25969744, 'eval_active_recall': 0.92632294, 'eval_cosine': 0.98849297, 'epoch': 4}, {'active_bce': 0.270955, 'active_magnitude': 2.39e-06, 'cosine': 0.00775419, 'inactive': 0.00046931, 'loss': 0.16229425, 'mse': 1.491e-05, 'raw_anchor': 0.00148205, 'sign': 0.25881631, 'eval_active_recall': 0.92350006, 'eval_cosine': 0.98827267, 'epoch': 5}, {'active_bce': 0.27000193, 'active_magnitude': 2.28e-06, 'cosine': 0.00741044, 'inactive': 0.00046725, 'loss': 0.16114856, 'mse': 1.424e-05, 'raw_anchor': 0.00184824, 'sign': 0.25801433, 'eval_active_recall': 0.91996002, 'eval_cosine': 0.98799545, 'epoch': 6}, {'active_bce': 0.26902566, 'active_magnitude': 2.16e-06, 'cosine': 0.00700274, 'inactive': 0.00046511, 'loss': 0.15987061, 'mse': 1.344e-05, 'raw_anchor': 0.00227974, 'sign': 0.25719931, 'eval_active_recall': 0.91708374, 'eval_cosine': 0.98766392, 'epoch': 7}, {'active_bce': 0.2680866, 'active_magnitude': 2.04e-06, 'cosine': 0.00655229, 'inactive': 0.00046309, 'loss': 0.15852496, 'mse': 1.256e-05, 'raw_anchor': 0.00271577, 'sign': 0.25640626, 'eval_active_recall': 0.91365814, 'eval_cosine': 0.9873544, 'epoch': 8}, {'active_bce': 0.26708484, 'active_magnitude': 1.94e-06, 'cosine': 0.00610839, 'inactive': 0.00046088, 'loss': 0.15717571, 'mse': 1.169e-05, 'raw_anchor': 0.00326975, 'sign': 0.25558034, 'eval_active_recall': 0.91098022, 'eval_cosine': 0.9869675, 'epoch': 9}, {'active_bce': 0.26614613, 'active_magnitude': 1.85e-06, 'cosine': 0.00565671, 'inactive': 0.00045884, 'loss': 0.15584311, 'mse': 1.081e-05, 'raw_anchor': 0.00384824, 'sign': 0.25479292, 'eval_active_recall': 0.90820312, 'eval_cosine': 0.98658371, 'epoch': 10}, {'active_bce': 0.26519976, 'active_magnitude': 1.77e-06, 'cosine': 0.00521906, 'inactive': 0.00045675, 'loss': 0.15454364, 'mse': 9.96e-06, 'raw_anchor': 0.00449149, 'sign': 0.25401163, 'eval_active_recall': 0.90504456, 'eval_cosine': 0.98618722, 'epoch': 11}, {'active_bce': 0.26431879, 'active_magnitude': 1.72e-06, 'cosine': 0.00484703, 'inactive': 0.00045479, 'loss': 0.15340886, 'mse': 9.23e-06, 'raw_anchor': 0.00512822, 'sign': 0.25328567, 'eval_active_recall': 0.90286255, 'eval_cosine': 0.98580754, 'epoch': 12}], 'trainable_parameters': 4198401, 'train_rows': 4096}`
