# Competitive Analysis

This page summarizes what `psql_bm25s` learned from nearby projects and
what it explicitly chose not to copy.

## pg_bm25s

Useful ideas:

- PostgreSQL-facing SQL surface design
- ordered-scan integration lessons
- practical operator ergonomics

What not to copy:

- SQL/SPI-heavy retrieval architecture
- table-backed core search path

Outcome:

- `psql_bm25s` absorbed the worthwhile PostgreSQL integration ideas
  while keeping the retrieval core on the native C path

Detailed notes are archived in
[`reports/Competitive_Analysis_pg_bm25s.md`](reports/Competitive_Analysis_pg_bm25s.md).

## VectorChord-BM25

Useful ideas:

- cleaner prepared or index-bound query values
- stronger filtered top-k execution concepts
- mutable-corpus engineering discipline
- stronger differential testing expectations

What not to copy:

- replacing the `bm25s`-aligned core with Block-WeakAnd
- making an external tokenizer mandatory
- changing the project into a different retrieval engine

Outcome:

- it influenced future API and maintenance directions, not the current
  BM25 core contract

Detailed notes are archived in
[`reports/Competitive_Analysis_VectorChord_BM25.md`](reports/Competitive_Analysis_VectorChord_BM25.md).

## ParadeDB

Useful ideas:

- clearer API layering
- stronger filtered ranked scan story
- better documentation around top-k execution shapes
- better query-builder ergonomics

What not to copy:

- whole-engine takeover around Tantivy and custom scans
- planner-dependent semantics that drift away from the current BM25
  contract

Outcome:

- it influenced both design direction and concrete branch work:
  - stronger top-k specialization
  - narrower candidate planning
  - phrase-path pruning and verification improvements
- the full local `main` vs branch closeout stayed positive on the full
  15-dataset BEIR list:
  - `psql_bm25s_ids`: median `+18.60%`
  - `psql_bm25s_text`: median `+24.52%`
- the follow-up cloud PG18 rerun used to refresh the published matrix
  also stayed positive overall:
  - `psql_bm25s_ids`: median `+37.93%` vs the documented baseline
  - `psql_bm25s_text`: median `+16.12%` vs the documented baseline
- it did not justify replacing the PostgreSQL-native, `bm25s`-aligned
  core architecture

Detailed notes are archived in
[`reports/Competitive_Analysis_ParadeDB.md`](reports/Competitive_Analysis_ParadeDB.md).

Detailed notes on ParadeDB's Tantivy fork are archived in
[`reports/Competitive_Analysis_ParadeDB_Tantivy.md`](reports/Competitive_Analysis_ParadeDB_Tantivy.md).

The final raw comparison data for the branch closeout is archived in:

- [`../performance/data/raw/tantivy-followup-local-main-vs-branch-2026-04-02`](../performance/data/raw/tantivy-followup-local-main-vs-branch-2026-04-02)
- [`../performance/data/raw/pg18-beir-psql-only-tantivy-2026-04-02`](../performance/data/raw/pg18-beir-psql-only-tantivy-2026-04-02)
