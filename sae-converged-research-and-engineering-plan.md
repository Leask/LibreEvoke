# SAE Converged Research And Engineering Plan

Date: 2026-05-13

## Current Position

The exploration has converged enough to narrow the next phase, but not enough
to productize the SQL/API or mutable index yet.

The winning abstraction remains:

```text
BM25 token atoms
+ SAE latent atoms
  -> one evidence-atom namespace
  -> impact-head candidate generation
  -> exact doc-row rerank
```

The current quality baseline is:

```text
h16_qb0_weight
Recall@100 = 0.7964
MRR@20     = 0.6790
candidates = 852.8940
rerank terms = 146,385.0740
```

The most promising systems candidate is:

```text
h16_qball_doc128
Recall@100 = 0.7937
MRR@20     = 0.6840
rerank terms = 106,998.4100
```

This means the next stage should optimize around the `h16_qb0_weight` quality
line while promoting `doc128` as the first compact-rerank engineering path.

## Decisions

### Keep

- Keep source-blind evidence atoms as the core physical abstraction.
- Keep `h16_qb0_weight` as the quality guardrail.
- Keep `h8_qb0_weight` as the low-cost reference, not as the default.
- Keep mixed atoms candidate-only until calibration proves they are safe for
  final scoring.
- Keep the PostgreSQL generation path read-only for now.

### Promote

- Promote top-128 compact doc-row rerank to the next engineering candidate.
- Promote trace metrics to first-class gates:

```text
candidate_docs
candidate_postings
rerank_doc_terms
PG cached by-id latency
```

### Stop For Now

- Stop tuning simple global query budgets as the main selectivity path.
- Stop using DF/IDF-cost query selectors as the primary improvement route.
- Stop treating `head32` as a likely default; it is too expensive for the
  quality gain observed so far.
- Stop any product API or mutable index design until real workload validation
  exists.

### Reopen Only With New Evidence

- Reopen SPLADE/BGE-M3 sparse integration only if a stronger checkpoint or real
  workload evidence beats the current SAE route.
- Reopen mixed atoms as final-score atoms only if a calibration experiment
  preserves MRR and first-page quality.
- Reopen dense-vector fallback only if real workload recall shows evidence
  atoms cannot cover semantic recall.

## M14: Selectivity Frontier 2

Goal:

```text
Preserve h16_qb0 quality
while moving cost toward h8_qb0.
```

Target:

```text
Recall@100 >= 0.7930
MRR@20     >= 0.6750
candidate_docs <= 650
rerank_doc_terms <= 110,000
```

Work:

- Estimate atom reliability from qrel lift and dense-teacher lift.
- Use token-latent graph expansion only for candidate widening.
- Use mixed atoms only as candidate boosters.
- Compare every run against:

```text
h16_qb0_weight
h8_qb0_weight
h16_qb64_weight
h16_qball_doc128
```

Exit condition:

- If a cheaper row stays within the target quality band, promote it to the
  next candidate-generation design.
- If no row improves the frontier, keep `h16_qb0_weight` and move engineering
  effort to compact rerank.

## M15: Compact Doc-Row Rerank

Goal:

```text
Make doc128 a concrete payload and PostgreSQL read-only path.
```

Work:

- Add a compact doc-vector payload variant for top-128 doc atoms.
- Keep full doc rows available as the exact reference.
- Add C reader parity checks:

```text
full doc-row rerank
doc128 compact rerank
```

- Add PostgreSQL by-id generation functions for the compact payload.
- Repeat the five-dataset matrix to confirm the MRR/NDCG gain is stable.

Exit condition:

- `doc128` keeps Recall@100 within 0.005 of full doc rows.
- `doc128` does not regress MRR@20 across repeated runs.
- `doc128` reduces rerank terms by at least 20%.
- C and PostgreSQL paths keep deterministic parity with the Python reference.

## M16: Real Workload Matrix

Goal:

```text
Make arxiv/pubmed/commons validation first-class.
```

Required artifacts:

- arxiv query set plus qrels or dense-teacher proxy qrels;
- pubmed query set plus qrels or citation/MeSH/proxy qrels;
- commons policy query set only if its workflow is representative enough;
- fixed corpus snapshot and reproducible generation scripts.

Metrics:

```text
Recall@20
Recall@100
MRR@20
NDCG@10
MAP@100
candidate_docs
rerank_doc_terms
PG cached by-id latency
```

Exit condition:

- Real workload matrix confirms the same direction as the five-dataset matrix.
- If real workload contradicts the benchmark matrix, real workload wins.

## M17: SQL Model Draft

Only start M17 after M14-M16 gates pass.

Work:

- Draft the read-only SQL model around evidence-atom generations.
- Define payload versioning:

```text
EATMH001 full doc-row reference
EATMH002 compact doc-row candidate, if M15 passes
```

- Define diagnostics required by upper layers:

```text
candidate_docs
rerank_doc_terms
selected_atoms
payload_kind
payload_revision
cache_hit state
```

- Keep mutable maintenance out of scope until read-only semantics and metrics
  are stable.

Exit condition:

- SQL draft has one stable read-only shape and does not encode temporary
  research-only knobs as public API.

## Productization Gate

Do not productize until all are true:

- `h16` or a better selectivity frontier remains above Recall@100 0.7930.
- Compact rerank has stable repeated-run quality.
- Real workload qrels/proxy-qrels exist and confirm the route.
- PostgreSQL cached by-id latency remains within the target envelope.
- Diagnostics are sufficient for API-level monitoring.

Until then, the correct state is:

```text
research-grade read-only generation path
+ converged evidence-atom abstraction
+ no frozen product API
+ no mutable native index
```
