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

- it mainly influenced API and documentation priorities, not the core
  storage or scoring model

Detailed notes are archived in
[`reports/Competitive_Analysis_ParadeDB.md`](reports/Competitive_Analysis_ParadeDB.md).

Detailed notes on ParadeDB's Tantivy fork are archived in
[`reports/Competitive_Analysis_ParadeDB_Tantivy.md`](reports/Competitive_Analysis_ParadeDB_Tantivy.md).
