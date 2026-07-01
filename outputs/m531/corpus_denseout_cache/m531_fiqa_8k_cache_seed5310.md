# M531 Corpus Denseout Cache

M531 materializes document-only raw PPLX denseout and teacher dense
surfaces for first-stage product distillation. Queries, qrels, BM25,
and ranking losses are not used.

## Macro Raw Baseline

| Metric | Value |
| --- | ---: |
| `active_jaccard` | 0.910448 |
| `active_magnitude_cosine` | 0.997174 |
| `active_recall` | 0.946796 |
| `cosine` | 0.990654 |
| `mse` | 0.000018 |
| `sign_accuracy_on_target_active` | 0.999920 |
| `signed_active_recall` | 0.946796 |

## Task Caches

| Task | Train Docs | Eval Docs | Active Recall | Cosine | Cache |
| --- | ---: | ---: | ---: | ---: | --- |
| `FiQA2018` | 8192 | 2048 | 0.94680 | 0.99065 | `/home/huoju/leask/runs/ii42-m531-corpus-denseout-cache-v1/fiqa_8k/FiQA2018_denseout_cache.npz` |

## Config

`{'active_dims': 128, 'eval_doc_rows': 2048, 'max_doc_rows_per_task': 8192, 'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': '2c4d510dd4a732063c31a0f70193e35067b51fd8', 'shared_root': '/workspace/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks', 'tasks': ['FiQA2018'], 'teacher_surface': 'row_int8'}`
