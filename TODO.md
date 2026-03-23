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

2. Richer raw-query language, but only if it stays on the current C
   retrieval core.
   - keep `_result(...)` as the canonical exact BM25 path
   - do not fall back to SQL/SPI-heavy execution
   - consider a stricter raw-query `<=>` surface only if semantics stay
     explicit

3. Faster phrase-heavy workloads through a future index-format revision.
   - current phrase support is exact but uses bounded heap verification
   - positional storage can be added later if phrase throughput becomes
     important enough to justify the format cost

4. Richer presentation helpers beyond the current token-stream output.
   - current highlight/snippet support is token-based
   - raw-text fragment extraction can be explored later if it can be
     added without polluting the retrieval hot path
