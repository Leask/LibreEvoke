# M529 Raw Candidate Dense-Rerank

M529 keeps the M528 raw-denseout candidate generator and reranks those
candidates with teacher dense scores as an upper-bound diagnostic.

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m529_raw_denseout_teacher_rerank_p128` | 0.47062 | 0.85703 | 0.56380 | 0.41763 | 1.00000 | 1.00000 | 0.95663 |
| `m529_raw_denseout_teacher_rerank_p224` | 0.47062 | 0.85703 | 0.56380 | 0.41763 | 1.00000 | 1.00000 | 0.99292 |
| `route_subset_teacher_row_int8_dense` | 0.47062 | 0.85703 | 0.56380 | 0.41763 | 1.00000 | 1.00000 | 1.00000 |
| `route_subset_materialized_dense` | 0.47054 | 0.85703 | 0.56380 | 0.41749 | 0.99844 | 1.00000 | 1.00000 |
| `m529_raw_denseout_route_p128` | 0.46704 | 0.88568 | 0.57153 | 0.41696 | 0.95172 | 1.00000 | 0.95663 |
| `m529_raw_denseout_route_p224` | 0.46704 | 0.88568 | 0.57153 | 0.41696 | 0.95172 | 1.00000 | 0.99292 |
| `m529_raw_denseout_self_rerank_p128` | 0.46612 | 0.82370 | 0.57468 | 0.41427 | 0.89219 | 1.00000 | 0.95663 |
| `m529_raw_denseout_self_rerank_p224` | 0.46612 | 0.82370 | 0.57468 | 0.41427 | 0.89203 | 1.00000 | 0.99292 |

## Config

`{'active_dims': 128, 'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': '2c4d510dd4a732063c31a0f70193e35067b51fd8', 'route_doc_limit': 4096, 'route_prefixes': ['128', '224'], 'route_teacher_docs_per_query': 64, 'shared_root': '/workspace/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks', 'tasks': ['FiQA2018'], 'teacher_surface': 'row_int8'}`
