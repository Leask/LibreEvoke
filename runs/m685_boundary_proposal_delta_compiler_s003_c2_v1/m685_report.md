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
| `bm25_pool_expansion_all` | 1342 | 0.865076 | 0.667837 | 0.737208 | 0.820848 | 0.946877 | 0.993921 | 1.000000 |
| `proposal_expansion_all` | 1342 | 0.864935 | 0.667858 | 0.737054 | 0.820840 | 0.947134 | 0.989819 | 1.000000 |
| `proposal_expansion_gate` | 1342 | 0.864777 | 0.667878 | 0.737293 | 0.820878 | 0.947093 | 0.999302 | 0.077496 |

## Full Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.005323 | 0.000341 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_pool_expansion_all` | 0.000313 | -0.000019 | -0.000079 | -0.000031 | -0.000228 | 0.993921 | 1.000000 |
| `proposal_expansion_all` | 0.000172 | 0.000002 | -0.000232 | -0.000039 | 0.000028 | 0.989819 | 1.000000 |
| `proposal_expansion_gate` | 0.000014 | 0.000022 | 0.000006 | 0.000000 | -0.000013 | 0.999302 | 0.077496 |

## Holdout Native Surface

| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 244 | 0.847609 | 0.660034 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 0.000000 |
| `m674` | 244 | 0.851356 | 0.660224 | 0.728544 | 0.808663 | 0.936393 | 1.000000 | 1.000000 |
| `bm25_pool_expansion_all` | 244 | 0.848406 | 0.659933 | 0.728273 | 0.808583 | 0.935963 | 0.993960 | 1.000000 |
| `proposal_expansion_all` | 244 | 0.847448 | 0.659751 | 0.728317 | 0.808652 | 0.936445 | 0.989474 | 1.000000 |
| `proposal_expansion_gate` | 244 | 0.847448 | 0.659994 | 0.728508 | 0.808663 | 0.936401 | 0.999051 | 0.077869 |

## Holdout Delta vs Baseline

| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Apply rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m674` | 0.003747 | 0.000190 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| `bm25_pool_expansion_all` | 0.000797 | -0.000101 | -0.000271 | -0.000080 | -0.000430 | 0.993960 | 1.000000 |
| `proposal_expansion_all` | -0.000161 | -0.000283 | -0.000227 | -0.000011 | 0.000052 | 0.989474 | 1.000000 |
| `proposal_expansion_gate` | -0.000161 | -0.000040 | -0.000036 | 0.000000 | 0.000008 | 0.999051 | 0.077869 |

## Decision

Do not promote M685. Boundary-aware proposal still fails to produce positive holdout Recall/MAP together.
