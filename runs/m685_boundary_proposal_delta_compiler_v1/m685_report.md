# M685 Boundary Proposal Delta Compiler

M685 changes the M684 proposal interface. It trains a boundary-aware candidate proposal model over a wider native fused/P1/BM25 tail pool, then generates weighted aggregate atom deltas from selected proposals.

## Proposal Stats

- Candidate rows: `26286`
- Positive rows: `529`
- Positive share: `0.020125`
- Train AUC: `0.800041`
- Visible target ids: `529` / `752`

Top proposal weights:

- `fused_rank_recip`: `2.142458`
- `shared_doc_abs_impact`: `-1.682111`
- `p1_score_gap_to_boundary`: `1.232203`
- `shared_atom_count`: `1.122081`
- `p1_rank_recip`: `-0.992434`
- `boundary_shared_atom_count`: `0.918650`
- `fused_rank_gap_from_100`: `0.719312`
- `shared_atom_gap_to_boundary`: `0.414091`
- `is_p1_visible`: `-0.353088`
- `shared_query_abs_impact`: `-0.261295`

## Gate Stats

- Train rows: `1098`
- Train AUC: `0.813018`
- Holdout rows: `244`
- Holdout AUC: `0.781569`
- Holdout precision: `0.421053`
- Holdout recall: `0.195122`

## Full Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 1342 | 0.864763 | 0.667856 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 0.000000 |
| `m674` | 1342 | 0.870086 | 0.668196 | 0.737286 | 0.820878 | 0.947106 | 1.000000 | 1.000000 |
| `bm25_pool_expansion_all` | 1342 | 0.864836 | 0.666934 | 0.736987 | 0.819723 | 0.947268 | 0.978681 | 1.000000 |
| `proposal_expansion_all` | 1342 | 0.864598 | 0.667825 | 0.737262 | 0.819918 | 0.947765 | 0.967754 | 1.000000 |
| `proposal_expansion_gate` | 1342 | 0.864928 | 0.667898 | 0.737157 | 0.820470 | 0.946988 | 0.997804 | 0.077496 |

## Full Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_pool_expansion_all` | 0.000073 | -0.000921 | -0.000300 | -0.001156 | 0.000163 | 0.978681 | 1.000000 |
| `proposal_expansion_all` | -0.000165 | -0.000031 | -0.000024 | -0.000960 | 0.000659 | 0.967754 | 1.000000 |
| `proposal_expansion_gate` | 0.000165 | 0.000042 | -0.000130 | -0.000408 | -0.000118 | 0.997804 | 0.077496 |

## Holdout Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `bm25_pool_expansion_all` | 244 | 0.847801 | 0.657330 | 0.726489 | 0.803989 | 0.936174 | 0.978085 | 1.000000 |
| `proposal_expansion_all` | 244 | 0.847545 | 0.658724 | 0.727227 | 0.802794 | 0.938612 | 0.967299 | 1.000000 |
| `proposal_expansion_gate` | 244 | 0.847490 | 0.659862 | 0.728315 | 0.806614 | 0.936390 | 0.997368 | 0.077869 |

## Holdout Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_pool_expansion_all` | 0.000192 | -0.002704 | -0.002055 | -0.004674 | -0.000218 | 0.978085 | 1.000000 |
| `proposal_expansion_all` | -0.000064 | -0.001310 | -0.001317 | -0.005869 | 0.002219 | 0.967299 | 1.000000 |
| `proposal_expansion_gate` | -0.000119 | -0.000172 | -0.000229 | -0.002049 | -0.000003 | 0.997368 | 0.077869 |

## Decision

Reject M685: holdout candidate upper bound drops.
