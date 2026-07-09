# ii42 M1142 Native Protected-Tail Bridge Report

## Purpose

M1140/M1141 found a structurally clean protected-tail replay:

1. keep the base run top ranks fixed;
2. append the tail run without duplicates;
3. append the remaining base ranking.

M1142 checks the engineering bridge needed to move that policy from ranking
exports into the existing native II-42 DB/plugin path.

## Implementation

Added `scripts/evaluate_m1142_native_protected_tail_pg.py`.

The script reuses existing native pieces:

- `query_native_hybrid_feature_rows` from M673 for native SQL candidate
  retrieval;
- table-backed atom scoring for unpublished checkpoint streams;
- optional M1132-style max-abs score shape:
  `lex + alpha * signed_power(atom, gamma)`;
- `ii42_model_query_atoms` backed indexes already present in PostgreSQL;
- native BM25 candidate generation and `ii42_hybrid_fuse_candidates`;
- existing qrels and metric functions from `evaluate_p1_native_atoms_pg.py`.

It does not create a new index lifecycle and does not scan the corpus in
Python.  It only composes two same-query native candidate streams.  For
unpublished checkpoint streams, the table backend keeps candidate generation
inside PostgreSQL and uses Python only for the protected-tail rank composition.

## Smoke Runs

Dataset: `nfcorpus`

Query limit: `10`

Base stream:

- index: `ii42_shared15.docs_nfcorpus_p1_a0125_idx`
- atom table: `ii42_p1_shared15.nfcorpus_p1_a0125_atoms`
- query atoms:
  `runs/m603_p1_product_atoms_shared15_v1/nfcorpus/queries.p1_atoms.jsonl`
- weights: semantic `0.875`, BM25 `0.125`

### Smoke A: near-identical tail source

Tail stream:

- index: `ii42_shared15.docs_nfcorpus_p1_a010_idx`
- atom table: `ii42_p1_shared15.nfcorpus_p1_a010_atoms`
- weights: semantic `0.875`, BM25 `0.125`

Output:

- `runs/m1142_native_protected_tail_smoke_v1/nfcorpus_m1142_native_protected_tail.json`
- `runs/m1142_native_protected_tail_smoke_v1/nfcorpus_m1142_native_protected_tail.md`

| Row | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0.626658 | 0.269585 | 0.122159 | 0.388868 | 0.703571 |
| tail | 0.626658 | 0.269585 | 0.122159 | 0.388868 | 0.703571 |
| protected-tail | 0.626658 | 0.269585 | 0.122159 | 0.388868 | 0.703571 |

Result: rejected only because the guard requires positive recall movement.
This is expected: this tail stream is effectively identical for the smoke
queries.  The bridge still wrote eval-style JSON under:

`runs/m1142_native_protected_tail_smoke_v1/evals/m1142_native_smoke/...`

### Smoke B: deliberately different tail source

Tail stream:

- index: `ii42_shared15.docs_nfcorpus_p1_a000_idx`
- atom table: `ii42_p1_shared15.nfcorpus_p1_a000_atoms`
- weights: semantic `1.0`, BM25 `0.0`

Output:

- `runs/m1142_native_protected_tail_smoke_v1/nfcorpus_m1142_native_tail_a000sem.json`
- `runs/m1142_native_protected_tail_smoke_v1/nfcorpus_m1142_native_tail_a000sem.md`

Delta vs base:

| Metric | Delta |
| --- | ---: |
| CUB | -0.004879 |
| Recall@100 | -0.013382 |
| MAP@100 | -0.003215 |
| NDCG@10 | +0.000000 |
| MRR@20 | +0.000000 |

Result: rejected.  This confirms the composer is not an empty no-op: when the
tail stream differs, the native protected-tail path changes the ranking and can
hurt metrics if the tail source is wrong.

## Current Blocker

The native bridge is ready, and a checkpoint-to-atom exporter now exists, but
the actual M1140 route cannot be fully claimed as native until the full
M1129/M1137 atom streams are published into PostgreSQL.

## Checkpoint Atom Export Smoke

Added `scripts/export_m1142_sae_checkpoint_atoms.py`.

This script materializes a trained `TopKTokenSAE` checkpoint into the existing
product atom JSONL contract consumed by `load_p1_atom_jsonl_to_pg.py`.

Smoke checkpoints:

`/Volumes/Betty/Tmp/ii42-m1000/m1129-shared15-listwise050-control-export-v1/m1129_shared15_listwise050_control_s1050.pt`

`/Volumes/Betty/Tmp/ii42-m1000/m1137-dual-gamma-shared15-v1/m1137_dual_gamma_shared15_s1050.pt`

Smoke inputs:

- `/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared/nfcorpus/documents.jsonl`
- `/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared/nfcorpus/queries.jsonl`

Smoke outputs:

- `runs/m1142_sae_atom_export_smoke_v1/m1129/nfcorpus/documents.p1_atoms.jsonl`
- `runs/m1142_sae_atom_export_smoke_v1/m1129/nfcorpus/queries.p1_atoms.jsonl`
- `runs/m1142_sae_atom_export_smoke_v1/m1137/nfcorpus/documents.p1_atoms.jsonl`
- `runs/m1142_sae_atom_export_smoke_v1/m1137/nfcorpus/queries.p1_atoms.jsonl`

Result:

| Checkpoint | Split | Rows | Config post_active_k | Observed atom counts |
| --- | --- | ---: | ---: | --- |
| M1129 | documents | 2 | 96 | 21, 14 |
| M1129 | queries | 2 | 80 | 1, 1 |
| M1137 | documents | 2 | 96 | 15, 15 |
| M1137 | queries | 2 | 80 | 1, 2 |

The low observed counts are expected for this exporter: token activations are
pooled by atom, clipped by `post_active_k`, and then only positive impacts are
kept.  The native loader contract does not require a fixed K; it requires
non-empty atom ids, no duplicate atom ids, finite impacts, and aligned
`atom_ids` / `atom_impacts` / `atom_sources` lengths.  The smoke rows satisfy
that contract.

MPS runtime also worked locally for both checkpoints and this model:

`perplexity-ai/pplx-embed-v1-0.6B`

## Full Nfcorpus Table-Backed Replay

Full M1129/M1137 nfcorpus atom roots were exported locally:

- `runs/m1142_sae_atom_export_nfcorpus_v1/m1129/nfcorpus/documents.p1_atoms.jsonl`
- `runs/m1142_sae_atom_export_nfcorpus_v1/m1129/nfcorpus/queries.p1_atoms.jsonl`
- `runs/m1142_sae_atom_export_nfcorpus_v1/m1137/nfcorpus/documents.p1_atoms.jsonl`
- `runs/m1142_sae_atom_export_nfcorpus_v1/m1137/nfcorpus/queries.p1_atoms.jsonl`

Readiness checks passed for row counts and sampled schema:

| Stream | Documents | Queries | Notes |
| --- | ---: | ---: | --- |
| M1129 | 2063 | 100 | no empty document atoms |
| M1137 | 2063 | 100 | 1 empty document atom row, skipped during table load |

The M1137 document table load used `--skip-empty-atoms` and loaded 2062 rows.
Some query rows also have empty atom lists; M1142 now allows empty query atoms
so those queries can still contribute BM25/lexical candidates instead of being
dropped.

Loaded tables:

- `ii42_m1142.nfcorpus_m1129_atoms`
- `ii42_m1142.nfcorpus_m1137_atoms`

Faithful shape replay used:

- base: M1129 table, `alpha=0.60`, `gamma=1.00`
- tail: M1137 table, `alpha=0.50`, `gamma=0.50`
- order mode: `m1132`

### Nfcorpus Result

| Policy | k | Guard | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| protect20_then_tail | 1000 | rejected | -0.006291 | +0.031334 | +0.007942 | +0.000000 | +0.000000 |
| protect5_then_tail | 1000 | rejected | -0.006912 | +0.030815 | +0.016192 | +0.025579 | +0.002041 |
| protect20_then_tail | 2000 | accepted | +0.000523 | +0.040135 | +0.008904 | +0.000000 | +0.000000 |
| protect5_then_tail | 2000 | accepted | +0.000523 | +0.039722 | +0.017483 | +0.025556 | +0.001596 |

Best current local replay:

`protect5_then_tail`, `k=2000`

Output:

- `runs/m1142_native_protected_tail_nfcorpus_v1/nfcorpus_m1142_table_protect5_k2000.json`
- `runs/m1142_native_protected_tail_nfcorpus_v1/nfcorpus_m1142_table_protect5_k2000.md`

This is the first M1142 product-path-adjacent positive replay: the base/tail
checkpoint streams were materialized from actual checkpoints, loaded into
PostgreSQL atom tables, queried through native SQL candidate generation, and
then composed with protected-tail replay.

## Remaining Publishing Blocker

Reason: the local M1129/M1137 artifacts currently available under
`/Volumes/Betty/Tmp/ii42-m1000/` are ranking exports, checkpoints, and partial
JSON summaries.  They do not include product atom roots equivalent to:

- `documents.p1_atoms.jsonl`
- `queries.p1_atoms.jsonl`

and PostgreSQL did not initially expose M1129/M1137-specific atom tables or
model indexes.  Nfcorpus atom tables now exist under `ii42_m1142`, but full
shared15 tables and model-backed plugin indexes still do not exist.

Therefore:

- M1142 proves the native composition interface exists and works.
- M1142 now also proves that M1129/M1137 checkpoints can be exported into the
  atom JSONL shape needed by the native publisher.
- M1142 proves a positive table-backed native replay on nfcorpus.
- M1142 still does not yet prove the route on full shared15 or model-backed
  plugin indexes.

## Shared15 Partial Table-Backed Replay

Full shared15 atom export is running under:

`runs/m1142_sae_atom_export_shared15_v1/`

Before waiting for all 15 datasets, the first completed datasets were loaded
and replayed through the same table-backed native SQL path.

Primary cap-free output:

- `runs/m1142_shared15_table_replay_partial_k5000_v1/summary.json`
- `runs/m1142_shared15_table_replay_partial_k5000_v1/summary.md`

Earlier k=2000 output:

- `runs/m1142_shared15_table_replay_partial_v1/summary.json`
- `runs/m1142_shared15_table_replay_partial_v1/summary.md`

The k=5000 replay is the primary partial surface because it removes the
candidate-cap artifact seen on larger rows such as `msmarco`.

Partial macro at k=5000:

| protect_k | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | +0.000000 | +0.015163 | +0.007958 | +0.003466 | +0.000673 |
| 20 | +0.000000 | +0.015005 | +0.004286 | +0.000000 | +0.000000 |

Per dataset:

| Dataset | protect_k | Guard | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| arguana | 5 | accepted | +0.000000 | +0.010000 | +0.001994 | +0.002302 | +0.000660 |
| arguana | 20 | accepted | +0.000000 | +0.010000 | +0.000387 | +0.000000 | +0.000000 |
| climate-fever | 5 | accepted | +0.000000 | +0.023833 | +0.008793 | +0.014927 | +0.000731 |
| climate-fever | 20 | accepted | +0.000000 | +0.023833 | +0.001177 | +0.000000 | +0.000000 |
| cqadupstack | 5 | accepted | +0.000000 | +0.024049 | +0.007892 | +0.004122 | +0.001930 |
| cqadupstack | 20 | accepted | +0.000000 | +0.023216 | +0.003799 | +0.000000 | +0.000000 |
| dbpedia-entity | 5 | accepted | +0.000000 | +0.007230 | +0.015248 | +0.002338 | +0.000714 |
| dbpedia-entity | 20 | accepted | +0.000000 | +0.005842 | +0.010379 | +0.000000 | +0.000000 |
| fever | 5 | rejected | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| fever | 20 | rejected | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| fiqa | 5 | rejected | +0.000000 | +0.025190 | +0.004551 | -0.004421 | +0.000427 |
| fiqa | 20 | accepted | +0.000000 | +0.025190 | +0.002770 | +0.000000 | +0.000000 |
| hotpotqa | 5 | rejected | +0.000000 | +0.000000 | -0.000481 | -0.001846 | +0.000000 |
| hotpotqa | 20 | rejected | +0.000000 | +0.000000 | -0.000072 | +0.000000 | +0.000000 |
| msmarco | 5 | rejected | +0.000000 | +0.006523 | +0.016167 | -0.011786 | +0.000000 |
| msmarco | 20 | accepted | +0.000000 | +0.006911 | +0.011255 | +0.000000 | +0.000000 |
| nfcorpus | 5 | accepted | +0.000000 | +0.039637 | +0.017456 | +0.025556 | +0.001596 |
| nfcorpus | 20 | accepted | +0.000000 | +0.040051 | +0.008877 | +0.000000 | +0.000000 |

Interpretation:

- the signal now spans `nfcorpus`, `arguana`, `climate-fever`, and
  `cqadupstack`, `dbpedia-entity`, `fever`, `fiqa`, `hotpotqa`, and
  `msmarco`;
- `protect5_then_tail` has the better macro top metrics, but `fiqa` shows it
  can buy Recall/MAP by spending NDCG@10;
- `protect20_then_tail` is lower upside but safer on `fiqa`;
- `hotpotqa` shows a true harm-risk row: the tail adds no Recall and can still
  perturb MAP/NDCG;
- `msmarco` confirms the candidate-cap issue: k=2000 made CUB negative, while
  k=5000 restores CUB to zero and lets `protect20_then_tail` pass;
- the partial shared15 table replay has accepted positive movement on 7/9
  ready datasets under at least one protection policy;
- `fever` is a neutral no-op row where all deltas are exactly zero;
- `hotpotqa` is a harm-risk row where appending tail creates no Recall gain
  and slightly hurts MAP/NDCG;
- the next route should not be a fixed `protect_k`; it should be a
  dataset-agnostic tail-helpfulness/harm-risk gate over native candidate
  features.
- `protect5_then_tail` is the stronger shape for top metrics;
- `protect20_then_tail` preserves Recall movement but is too conservative for
  MAP/NDCG/MRR improvement;
- full shared15 remains the decisive gate.

## Next Step

The next useful engineering step is not another alpha/gamma experiment.

Export or publish the actual trained M1129/M1137 base/tail streams into the
existing native atom/index path:

1. export full M1129 and M1137 `documents.p1_atoms.jsonl` /
   `queries.p1_atoms.jsonl` roots for shared15;
2. load those atoms through the existing M603 table-backed path;
3. run `evaluate_m1142_native_protected_tail_pg.py` on shared15 with
   `m1132` order mode;
4. only after table-backed shared15 stays positive, build model-backed native
   indexes for those two streams;
5. compile a matrix comparing BM25, dense, base M1129-native, tail
   M1137-native, and `protect20_then_tail`;
6. only if native replay preserves the M1140/M1141 gain, promote the route to
   distillation/training target.

## Verdict

Keep M1142 as the engineering bridge.  The route is no longer blocked at
checkpoint export: nfcorpus table-backed replay is positive.  The remaining
gate is breadth and productization: shared15 table-backed replay first, then
model-backed plugin index replay.
