# BM25v Commons Corpus Evaluation Report

## Summary

This checkpoint creates a local Commons-shaped evaluation database from the
production-like `enlightenment` PostgreSQL instance and builds BM25v
Source-Union V0 indexes over arXiv and PubMed slices.

The goal is not a PR-ready public API. The goal is to validate that the current
generation-owned BM25v index path can be built and queried against real
`title + abstract + vector` corpus tables that mirror the existing Commons
BM25/vector index shape.

## Source Data

- Remote host: `enlightenment`
- Remote database: `ii_dev`
- Remote source tables:
  - `commons.data_arxiv`
  - `commons.data_pubmed`
- Existing remote index shape:
  - field-aware BM25 over `(title, abstract)` with `consistency=eventual`
  - VectorChord `vchordrq` over `vector rabitq8_l2_ops`
- Remote vector type: `rabitq8(256)`
- Local conversion:
  - `dequantize_to_vector(vector)`
  - `vector_to_float4(..., 256, true)`

## Local Database

- Local database: `bm25v_commons_eval`
- Local schema: `bm25v_eval`
- Imported tables:
  - `bm25v_eval.arxiv_documents`
  - `bm25v_eval.pubmed_documents`
- Imported rows:
  - arXiv: `100000`
  - PubMed: `100000`
- Imported vector dimensions:
  - arXiv: `256`
  - PubMed: `256`

Only the fields required for the first integrated BM25v gate were imported:

- stable source id
- `title`
- `abstract`
- `publish_date`
- `citation_count`
- dequantized `real[]` embedding

## Built BM25v Indexes

The first successful build uses `20000` rows per corpus. A `100000` row build was
started first and intentionally stopped after more than twelve minutes because
the current Python builder is not yet an efficient product build path at that
scale.

### arXiv 20k

- Index: `bm25v_eval.arxiv_bm25v_idx`
- Storage table: `bm25v_eval.arxiv_bm25v_storage`
- Text fields: `title`, `abstract`
- Vector field: `embedding`
- Documents: `20000`
- Build time reported by builder: `42853.38 ms`
- End-to-end command time: `89.45 s`
- Segment bytes: `151578242` (`144.56 MiB`)
- PostgreSQL storage size: `146 MB`
- Payload pages: `18649`
- Full vector section: `19.53 MiB`
- BM25VP1 vector PQ section: `376.61 KiB`
- BM25VR2 lexical row section: `11.34 MiB`

### PubMed 20k

- Index: `bm25v_eval.pubmed_bm25v_idx`
- Storage table: `bm25v_eval.pubmed_bm25v_storage`
- Text fields: `title`, `abstract`
- Vector field: `embedding`
- Documents: `20000`
- Build time reported by builder: `61832.18 ms`
- End-to-end command time: `142.48 s`
- Segment bytes: `209979310` (`200.25 MiB`)
- PostgreSQL storage size: `202 MB`
- Payload pages: `25835`
- Full vector section: `19.53 MiB`
- BM25VP1 vector PQ section: `376.61 KiB`
- BM25VR2 lexical row section: `17.18 MiB`

PubMed produces a larger segment than arXiv at the same row count because the
abstract/postings surface is denser.

## Query Smoke

The query path uses the current internal BM25v Source-Union wrapper:

- `psql_bm25s_bm25v_query(...)`
- `psql_bm25s_bm25v_explain(...)`

Queries use:

- query vector from an existing document row
- query terms from the corresponding title/search scenario
- fields: `title`, `body`
- weights: `2.0`, `1.0`
- BM25 weight: `1.0`
- vector weight: `1.0`

The ctid join back to the source heap table works for both indexes.

## Query Performance

Artifact:

`docs/performance/data/diagnostics/bm25v-commons-20k-query-current.json`

Each row below is the mean of 10 repeated warm queries.

| Case | top_k | mean ms | median ms | union candidates | exact rerank | stop reason |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| arxiv_graph_decompositions | 10 | 17.38 | 17.19 | 39 | 39 | adaptive_source_axis_stable |
| arxiv_graph_decompositions | 100 | 18.60 | 18.58 | 343 | 343 | adaptive_source_axis_stable |
| arxiv_diphoton_cross_sections | 10 | 16.97 | 17.02 | 39 | 39 | adaptive_source_axis_stable |
| arxiv_diphoton_cross_sections | 100 | 18.29 | 18.28 | 363 | 363 | adaptive_source_axis_stable |
| arxiv_dark_matter_moon | 10 | 16.92 | 16.97 | 59 | 59 | adaptive_source_axis_stable |
| arxiv_dark_matter_moon | 100 | 18.49 | 18.44 | 354 | 354 | adaptive_source_axis_stable |
| pubmed_breast_mammography | 10 | 18.92 | 18.98 | 33 | 33 | adaptive_source_axis_stable |
| pubmed_breast_mammography | 100 | 20.26 | 20.16 | 331 | 331 | adaptive_source_axis_stable |
| pubmed_brca_protein | 10 | 19.32 | 19.38 | 34 | 34 | adaptive_source_axis_stable |
| pubmed_brca_protein | 100 | 20.28 | 20.29 | 344 | 344 | adaptive_source_axis_stable |
| pubmed_growth_factors_cancer | 10 | 18.89 | 18.89 | 38 | 38 | adaptive_source_axis_stable |
| pubmed_growth_factors_cancer | 100 | 19.46 | 19.38 | 356 | 356 | adaptive_source_axis_stable |

## Interpretation

The current Source-Union V0 query path is usable on real Commons-shaped slices:

- top-k result generation works;
- ctid join back to the heap works;
- exact rerank candidate counts remain small on these scenarios;
- top-k 100 is only slightly slower than top-k 10 because the adaptive source
  union stops after a few hundred candidates.

The current bottleneck is build/productization, not query execution:

- the Python builder is acceptable for `20k` rows;
- the same path is too slow for `100k` rows as a development loop;
- moving more of the build path into PostgreSQL/C or adding streamed/chunked
  generation construction is needed before full arXiv/PubMed scale tests.

## Next Steps

1. Keep `bm25v_commons_eval` as the local real-corpus gate database.
2. Add a scripted Commons import/build harness so the slice size can be
   reproduced without manual SSH/COPY steps.
3. Use the new builder phase timing telemetry on the next larger run to locate
   the exact `100k` bottleneck.
4. Optimize the builder path before rerunning `100k`:
   - avoid building unnecessary diagnostic sections by default;
   - stream or chunk the largest lexical metadata phases;
   - optionally support a lighter V0 product segment profile.
5. After the builder is efficient enough, rerun:
   - `50k` arXiv/PubMed;
   - `100k` arXiv/PubMed;
   - then a larger corpus-specific pressure test.
6. Only after the build path is stable, continue toward user-facing API design.
