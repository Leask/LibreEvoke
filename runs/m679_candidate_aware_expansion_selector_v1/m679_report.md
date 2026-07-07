# M679 Candidate-Aware Expansion Selector

M679 trains a small centroid selector over BM25 tail candidates. Evaluation is query-level held-out and uses the native DB scorer.

## Held-Out Summary

| Source | Queries | Target hit@100 | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | Top95 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 27 | 0.000000 | 0.320970 | 0.284515 | 0.686215 | 0.854701 | 1.000000 |
| `m674` | 27 | 1.000000 | 0.385546 | 0.288034 | 0.686215 | 0.854701 | 1.000000 |
| `m678_bm25_reference` | 27 | 0.092593 | 0.321856 | 0.284967 | 0.686984 | 0.855556 | 0.969201 |
| `m679_selector` | 27 | 0.116049 | 0.324164 | 0.285272 | 0.688237 | 0.855556 | 0.966472 |

## Train Signal

- Candidate rows: `2180`
- Positive rows: `263`
- Positive share: `0.120642`

Top learned weights:

- `bm25_rank_recip`: `1.191620`
- `bm25_score_log`: `0.717412`
- `p1_score_log`: `0.550015`
- `shared_atom_count`: `0.514852`
- `shared_doc_abs_impact`: `0.508556`
- `shared_query_abs_impact`: `0.501972`
- `top_head_missing`: `-0.456229`
- `top_head_shared`: `0.456229`

## Decision

The selector beats the BM25 top-k reference on held-out target movement.  Promote to a fuller native shared15 validation.
