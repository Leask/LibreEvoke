# psql_bm25s TODO

The staged feature-completion roadmap tracked in this file is complete.

As of 2026-03-23, there are no active TODO items in the original
roadmap. The previously planned work has been implemented, tested, and
merged into `main`.

## Future Plans

These are not active backlog items from the completed roadmap. They are
possible next steps worth revisiting as new scoped tasks.

1. Richer language-aware normalization beyond the current English +
   Latin-diacritic slice.
   - multilingual stemming
   - language-specific stemming selection
   - broader language-aware stopword handling
   - optional interoperability with external tokenizer ecosystems,
     but only as an add-on, never as a required dependency

2. Richer raw-query language, but only if it stays on the current C
   retrieval core.
   - keep `_result(...)` as the canonical exact BM25 path
   - do not fall back to SQL/SPI-heavy execution
   - consider a stricter raw-query `<=>` surface only if semantics stay
     explicit
   - consider prepared or index-bound query values so repeated searches
     do less parsing and marshalling
   - keep corpus-dependent query semantics explicit rather than letting
     fallback operators silently define "BM25"

3. Faster phrase-heavy workloads through a future index-format revision.
   - current phrase support is exact but uses bounded heap verification
   - positional storage can be added later if phrase throughput becomes
     important enough to justify the format cost
   - if a future v2 storage engine is explored, evaluate block-max
     pruning and mutable sealed/growing segments as opt-in research, not
     as a silent replacement for the current `bm25s`-aligned core

4. Richer presentation helpers beyond the current token-stream output.
   - current highlight/snippet support is token-based
   - raw-text fragment extraction can be explored later if it can be
     added without polluting the retrieval hot path

5. Better native APIs for pretokenized corpora.
   - consider an optional sparse term-frequency SQL type instead of only
     repeated-token arrays
   - keep current `int4[]` and `text[]` APIs as the simple default
   - use any new sparse type to reduce ingestion overhead, not to change
     canonical retrieval semantics

6. Broader filtered ranked scans inside the access method.
   - go beyond the current `@@`-centered combined scan path
   - preserve `ORDER BY ... LIMIT k` correctness when extra quals are
     present
   - keep filtering in the native AM/executor path rather than falling
     back to SQL/SPI

7. Stronger differential fuzzing and randomized correctness tests.
   - compare indexed ranked scans against brute-force or index-disabled
     reference paths
   - cover inserts, deletes, vacuum/refresh, filtered scans, and phrase
     verification
