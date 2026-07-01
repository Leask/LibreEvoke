# M531 Corpus Denseout Cache

M531 materializes document-only raw PPLX denseout and teacher dense
surfaces for first-stage product distillation. Queries, qrels, BM25,
and ranking losses are not used.

## Macro Raw Baseline

| Metric | Value |
| --- | ---: |
| `active_jaccard` | 0.891467 |
| `active_magnitude_cosine` | 0.997446 |
| `active_recall` | 0.937071 |
| `cosine` | 0.991237 |
| `mse` | 0.000017 |
| `sign_accuracy_on_target_active` | 0.999967 |
| `signed_active_recall` | 0.937071 |

## Task Caches

| Task | Train Docs | Eval Docs | Active Recall | Cosine | Cache |
| --- | ---: | ---: | ---: | ---: | --- |
| `FiQA2018` | 8192 | 2048 | 0.94680 | 0.99065 | `/home/huoju/leask/runs/ii42-m531-corpus-denseout-cache-v1/broad4_8k/FiQA2018_denseout_cache.npz` |
| `ArguAna` | 8192 | 482 | 0.94744 | 0.99368 | `/home/huoju/leask/runs/ii42-m531-corpus-denseout-cache-v1/broad4_8k/ArguAna_denseout_cache.npz` |
| `SCIDOCS` | 8192 | 2048 | 0.94228 | 0.99283 | `/home/huoju/leask/runs/ii42-m531-corpus-denseout-cache-v1/broad4_8k/SCIDOCS_denseout_cache.npz` |
| `TRECCOVID` | 8192 | 2048 | 0.91177 | 0.98779 | `/home/huoju/leask/runs/ii42-m531-corpus-denseout-cache-v1/broad4_8k/TRECCOVID_denseout_cache.npz` |

## Config

`{'active_dims': 128, 'eval_doc_rows': 2048, 'max_doc_rows_per_task': 8192, 'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': '2c4d510dd4a732063c31a0f70193e35067b51fd8', 'shared_root': '/workspace/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks', 'tasks': ['FiQA2018', 'ArguAna', 'SCIDOCS', 'TRECCOVID'], 'teacher_surface': 'row_int8'}`
