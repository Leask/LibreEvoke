# Functions

It is ordered by what application users normally need first:

- top-k retrieval APIs
- SQL composition and operator helpers
- field-aware single-index multicolumn search
- multi-index, multi-field, and hybrid fusion
- index maintenance and operational diagnostics
- local scalar/token helpers
- result types and PostgreSQL catalog support functions

Exposure levels used below:

- `public`: supported user-facing SQL API.
- `ops`: supported administrative or diagnostic API.
- `support`: PostgreSQL operator, type, or access-method support surface. It
  may still be SQL-visible because PostgreSQL resolves it through catalogs, but
  users should not call it directly.

For behavior-level guidance, start with [API Reference](api-reference.md) and
[Query Semantics](query-semantics.md). This page is the full function inventory.

## Exact BM25 Retrieval

These are the main rowset-returning query APIs. They are the primary surface
applications should use for top-k retrieval.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_search` | `(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF ii42_result_hit` | Product-facing raw text search using index text options, or explicit query-time options when supplied. | Text-backed table indexes. |
| `ii42_query` | `(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF ii42_result_hit` | Raw text query using index text options, or explicit query-time options when supplied. | Text-backed table indexes. |
| `ii42_query_tokens` | `(index_name regclass, query_tokens text[], k int4 = 10, weight_mask real[] = NULL)` | `SETOF ii42_result_hit` | Exact BM25 top-k over token text. | `text[]` / `varchar[]` table indexes and simple fusion indexes. |
| `ii42_query_ids` | `(index_name regclass, query_ids int4[], k int4 = 10, weight_mask real[] = NULL)` | `SETOF ii42_result_hit` | Exact BM25 top-k over token ids. | `int4[]` table indexes. |
| `ii42_query_prepared` | `(prepared_query ii42_result_prepared_query, k int4 = 10, weight_mask real[] = NULL)` | `SETOF ii42_result_hit` | Execute a prepared query value. | Prepared-query retrieval. |

## Operators And Prepared Query Builders

Use these when SQL needs index-bound query values, `@@@` predicates, or
`<=>` ordering composition.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_prepared_query` | `(index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `ii42_result_prepared_query` | Build an index-bound prepared query value. | Query construction. |
| `ii42_ranked_query` | `(prepared_query ii42_result_prepared_query, k int4 = 10, weight_mask real[] = NULL)`<br>`(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `ii42_result_ranked_query` | Package prepared query, order tokens, top-k, and mask.<br>Build ranked query from raw text. | Filtered/ranked SQL. |
| `ii42_filter_query` | `(ranked_query ii42_result_ranked_query)` | `ii42_result_prepared_query` | Extract the predicate side of a ranked query. | `@@@` predicate helpers. |
| `ii42_order_tokens` | `(prepared_query ii42_result_prepared_query)`<br>`(ranked_query ii42_result_ranked_query)`<br>`(index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `text[]` | Produce order tokens from a prepared query.<br>Extract stored order tokens.<br>Produce order tokens from raw text and index options. | `<=>` ordering. |

Operator-facing SQL usually looks like:

- `tokens @@ 'query text'`
- `tokens @@@ ii42_prepared_query(...)`
- `tokens @@@ ii42_filter_query(ii42_ranked_query(...))`
- `ORDER BY tokens <=> ii42_order_tokens(...) ASC LIMIT k`

## Field-Aware Query

These functions target `field_aware = true` multicolumn indexes. They
search one BM25 payload with field-scoped terms and query-time field weights.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_field_aware_query_tokens` | `(index_name regclass, query_tokens text[], field_names text[], weights real[] = NULL, k int4 = 10)` | `SETOF ii42_result_hit` | Search a field-aware index with field subset and weights. | `field_aware = true` multicolumn indexes. |
| `ii42_field_aware_query` | `(index_name regclass, query_text text, field_names text[], weights real[] = NULL, k int4 = 10)` | `SETOF ii42_result_hit` | Raw-text wrapper over field-aware search. | `field_aware = true` multicolumn indexes. |

## Multi-Index / Multi-Field Fusion

These functions combine result sets from multiple BM25 indexes or fields.
Fusion happens after each source has produced query-scoped hits.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_fusion` | `(left_hits ii42_result_hit[], left_weight real, right_hits ii42_result_hit[], right_weight real, k int4 = NULL)`<br>`(hits ii42_result_hit[], k int4 = NULL)` | `SETOF ii42_result_hit` | Weighted score fusion of two materialized hit sets.<br>Sort and truncate one hit set. | Late fusion. |
| `ii42_fusion_weighted_query` | `(prepared_query ii42_result_prepared_query, weight real = 1.0)`<br>`(index_name regclass, query_text text, weight real = 1.0, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `ii42_result_fusion_weighted_query` | Attach a weight to a prepared query.<br>Build weighted query from raw text. | Multi-query fusion. |
| `ii42_fusion_weighted_queries` | `(index_names regclass[], query_text text, weights real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `ii42_result_fusion_weighted_query[]` | Build weighted queries for multiple indexes. | Multi-query fusion. |
| `ii42_fusion_field_query` | `(field_name text, weighted_query ii42_result_fusion_weighted_query)`<br>`(field_name text, prepared_query ii42_result_prepared_query, weight real = 1.0)`<br>`(field_name text, index_name regclass, query_text text, weight real = 1.0, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `ii42_result_fusion_field_query` | Attach a field name to a weighted query.<br>Build field query from prepared query.<br>Build field query from raw text. | Field-labeled fusion. |
| `ii42_fusion_field_queries` | `(field_names text[], index_names regclass[], query_text text, weights real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `ii42_result_fusion_field_query[]` | Build field queries for multiple indexes. | Field-labeled fusion. |
| `ii42_fusion_query_weighted` | `(weighted_queries ii42_result_fusion_weighted_query[], k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL)`<br>`(weighted_queries ii42_result_fusion_weighted_query[], query_text text, k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL)` | `SETOF ii42_result_hit` | Execute weighted queries and fuse hits.<br>Execute weighted queries with replaced query text. | Multi-index search. |
| `ii42_fusion_query_fields` | `(field_queries ii42_result_fusion_field_query[], k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL)` | `SETOF ii42_result_hit` | Execute field-labeled queries and fuse hits. | Multi-field search. |
| `ii42_fusion_query` | `(index_names regclass[], query_text text, weights real[] = NULL, k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(field_names text[], index_names regclass[], query_text text, weights real[] = NULL, k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF ii42_result_hit` | Convenience multi-index search for shared query text.<br>Convenience multi-index search with field labels. | Multi-index search. |

## Hybrid Vector / BM25 Fusion

Hybrid fusion accepts generic candidate rows and therefore does not require
`pgvector`, VectorChord, or any vector type at extension install time.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_hybrid_candidate` | `(source_name text, ctid tid, raw_value real, source_rank int4, weight real = 1.0, normalizer text = 'identity', direction text = 'higher_is_better')` | `ii42_result_hybrid_candidate` | Build a generic hybrid candidate. | Hybrid fusion. |
| `ii42_hybrid_bm25_candidate` | `(source_name text, ctid tid, score real, source_rank int4, weight real = 1.0, normalizer text = 'identity')` | `ii42_result_hybrid_candidate` | Build a BM25 score candidate. | Hybrid fusion. |
| `ii42_hybrid_vector_candidate` | `(source_name text, ctid tid, distance real, source_rank int4, weight real = 1.0, normalizer text = 'negative_distance')` | `ii42_result_hybrid_candidate` | Build a vector distance candidate. | Hybrid fusion. |
| `ii42_hybrid_bm25_candidates` | `(source_name text, index_name regclass, query_text text, weight real = 1.0, candidate_k int4 = 100, normalizer text = 'identity', lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF ii42_result_hybrid_candidate` | Generate hybrid candidates from BM25 retrieval. | Hybrid fusion. |
| `ii42_hybrid_fuse_candidates` | `(candidates ii42_result_hybrid_candidate[], k int4 = 10, fusion text = 'rrf', rrf_k real = 60.0, epsilon real = 0.000001)` | `SETOF ii42_result_hybrid_hit` | Fuse BM25/vector/rank candidates. | Hybrid fusion. |

## Model-Backed Unified Postings

These functions support the model-backed product path:

```text
string query -> shared runtime service -> semantic/lexical atoms
             -> one unified posting scorer and index
```

Dense ANN and the generic BM25/vector fusion API are not part of this product
query path. Runtime-enabled text query requires
`shared_preload_libraries = 'ii42'`; otherwise precomputed atom generations and
direct atom queries can still be used for support and diagnostics.

### Product Query

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_model_search` | `(index_name regclass, query_text text, k int4 = 20, doc_tids tid[] = NULL)` | `SETOF record` | The single product-facing string-first unified-posting query. Uses the immutable route or the complete mutable base+delta+tombstone lifecycle. | public |
| `ii42_model_query_text` | `(index_name regclass, query_text text, k int4 = 100, doc_tids tid[] = NULL)` | `SETOF record` | Lower-level text query wrapper used by product search, tests, and diagnostics. | support |
| `ii42_model_query_atoms` | `(index_name regclass, query_atoms int4[], query_weights real[], k int4 = 100, doc_tids tid[] = NULL)` | `SETOF record` | Direct atom-query helper for debug, parity, and offline atom checks. | support |
| `ii42_model_mutable_query_text` | `(index_name regclass, query_text text, k int4 = 100, doc_tids tid[] = NULL)` | `SETOF record` | Text query over base generation plus semantic delta, overlay, and tombstones without caller-backend semantic rebuilds. | ops |
| `ii42_model_mutable_query_atoms` | `(index_name regclass, query_atoms int4[], query_weights real[], k int4 = 100, doc_tids tid[] = NULL)` | `SETOF record` | Atom query over the mutable model-backed path without caller-backend semantic rebuilds. | ops |

### Model Registry And Runtime

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_model_create_table` | `(schema_name text, table_name text)` | `void` | Create the model registry table. | ops |
| `ii42_model_import` | `(model_table regclass, model_path text, metadata jsonb = '{}', runtime_overrides jsonb = '{}')` | `jsonb` | Validate and register a server-local model checkout. | ops |
| `ii42_model_import_plan` | `(model_path text, runtime_overrides jsonb = '{}')` | `jsonb` | Preflight a checkout without writing registry rows. | ops |
| `ii42_model_register` | `(model_table regclass, model_id text, model_path text, metadata jsonb = '{}')` | `void` | Register or replace a server-local model checkout by manifest metadata. | ops |
| `ii42_model_list` | `(model_table regclass)` | `SETOF record` | List registered model checkouts. | ops |
| `ii42_model_manifest` | `(model_path text)` | `jsonb` | Read and validate a server-local model checkout manifest. | ops |
| `ii42_model_artifact_json` | `(model_path text, artifact_key text)` | `jsonb` | Read and validate a JSON artifact declared by the manifest. | ops |
| `ii42_runtime_contract` | `()` | `jsonb` | Describe supported runtime ABI and output shape. | ops |
| `ii42_scoring_profile_contract` | `(scoring_profile text = 'bm25sae_v1')` | `jsonb` | Describe the supported BM25+SAE scoring profile contract. | ops |
| `ii42_runtime_loader_status` | `()` | `jsonb` | Inspect ONNX loader and shared runtime service state. | ops |
| `ii42_runtime_service_status` | `()` | `jsonb` | Inspect the shared model-session holder and bounded FIFO request queue. | ops |
| `ii42_runtime_service_query_atoms` | `(model_path text, query_text text)` | `jsonb` | Superuser-only direct request to the shared runtime service. | support |
| `ii42_model_runtime_decode_contract` | `(index_name regclass)` | `jsonb` | Inspect tokenizer, normalization, output decoder, and batch controls. | ops |
| `ii42_model_runtime_options` | `(index_name regclass)` | `jsonb` | Read validated runtime options from an index. | ops |
| `ii42_model_runtime_status` | `(index_name regclass)` | `jsonb` | Non-throwing runtime readiness for an index. | ops |
| `ii42_model_encode_text` | `(index_name regclass, input_text text)` | `jsonb` | Encode text through the configured runtime boundary. | support |
| `ii42_model_try_encode_text` | `(index_name regclass, input_text text)` | `jsonb` | Non-throwing encode wrapper with failure accounting. | support |
| `ii42_model_encode_text_c` | `(index_name regclass, input_text text)` | `jsonb` | C/SPI encode wrapper for shared-runtime integration checks. | support |
| `ii42_model_try_encode_text_c` | `(index_name regclass, input_text text)` | `jsonb` | Non-throwing C/SPI encode wrapper. | support |
| `ii42_model_query_encoder_status` | `(index_name regclass)` | `jsonb` | Inspect query-time encoder integration and shared-runtime ownership. | ops |
| `ii42_index_model_options` | `(index_name regclass)` | `jsonb` | Read model-backed index reloptions including model, generation, atom space, scoring, and mutable table bindings. | ops |
| `ii42_onnxruntime_build_info` | `()` | `text` | Inspect compile-time ONNX Runtime support. | support |
| `ii42_onnxruntime_probe` | `()` | `text` | Probe ONNX Runtime C API availability. | support |
| `ii42_onnxruntime_query_atoms` | `(model_path text, query_text text)` | `jsonb` | Superuser direct-debug ONNX execution helper; product query uses the shared runtime service instead. | support |
| `ii42_onnxruntime_cache_state` | `()` | `jsonb` | Inspect the direct-debug ONNX session cache. | support |
| `ii42_onnxruntime_cache_clear` | `()` | `boolean` | Clear the direct-debug ONNX session cache. | support |
| `ii42_sae_shared_resident_available` | `()` | `boolean` | Return whether the shared resident holder is available in this PostgreSQL process. | support |

### Generation Build And Publish

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_sae_generation_create_table` | `(schema_name text, table_name text)` | `void` | Create a model-backed generation table. | ops |
| `ii42_sae_generation_upsert` | `(generation_table regclass, generation_id text, generation bytea, metadata jsonb = '{}')` | `void` | Low-level generation upsert with caller-supplied metadata. | support |
| `ii42_sae_generation_delete` | `(generation_table regclass, generation_id text)` | `boolean` | Delete a generation row. | ops |
| `ii42_sae_generation_list` | `(generation_table regclass)` | `SETOF record` | List generation rows. | ops |
| `ii42_sae_generation_publish_shared` | `(generation_table regclass, generation_id text, payload_kind text = 'evidence_atom')` | `bool` | Publish generation bytes into the shared resident holder. | ops |
| `ii42_sae_generation_shared_resident` | `(generation_table regclass, generation_id text, payload_kind text = 'evidence_atom')` | `bool` | Check shared-resident availability for one generation. | ops |
| `ii42_sae_generation_cache_state` | `()` | `SETOF record` | Inspect parsed/resident model-backed generation cache state. | ops |
| `ii42_sae_generation_cache_clear` | `()` | `void` | Clear parsed model-backed generation cache state. | ops |
| `ii42_model_generation_upsert` | `(index_name regclass, generation bytea, metadata jsonb = '{}')` | `void` | Publish a payload using compatibility metadata from the index. | ops |
| `ii42_model_generation_upsert_file` | `(index_name regclass, generation_path text, metadata jsonb = '{}')` | `void` | Publish a server-local generation artifact. | ops |
| `ii42_model_generation_upsert_from_table` | `(index_name regclass, source_table regclass, doc_id_column name, atom_ids_column name, atom_impacts_column name, impact_head_size int4 = 128, atom_sources_column name = NULL, metadata jsonb = '{}')` | `void` | Build and publish from a precomputed atom table. | ops |
| `ii42_model_generation_build_from_text_table` | `(index_name regclass, source_table regclass, doc_id_column name, text_column name, impact_head_size int4 = 128, metadata jsonb = '{}')` | `jsonb` | Runtime-backed row-by-row generation build from text. | ops |
| `ii42_model_generation_build_plan` | `(index_name regclass, source_table regclass, doc_id_column name, atom_ids_column name, atom_impacts_column name, impact_head_size int4 = 128, atom_sources_column name = NULL)` | `jsonb` | Validate publish readiness before building. | ops |
| `ii42_model_generation_delete` | `(index_name regclass)` | `boolean` | Delete the generation attached to an index and clear related materialization. | ops |
| `ii42_model_generation_options` | `(index_name regclass)` | `jsonb` | Read generation-related index reloptions. | ops |
| `ii42_model_index_status` | `(index_name regclass)` | `jsonb` | Inspect model-backed index/generation compatibility state. | ops |
| `ii42_model_deployment_status` | `(index_name regclass)` | `jsonb` | Top-level deployment readiness for the public atom/text query route, including the central mutable contract. | ops |
| `ii42_model_scoring_config` | `(index_name regclass)` | `jsonb` | Read the scoring profile configuration for a model-backed index. | ops |
| `ii42_model_scoring_status` | `(index_name regclass)` | `jsonb` | Inspect scoring profile readiness for an index. | ops |
| `ii42_model_generation_build_job_create_table` | `(schema_name text, table_name text)` | `void` | Create an operator-visible generation build job table. | ops |
| `ii42_model_generation_build_job_start` | `(job_table regclass, index_name regclass, source_table regclass, doc_id_column name, atom_ids_column name, atom_impacts_column name, impact_head_size int4 = 128, atom_sources_column name = NULL, metadata jsonb = '{}')` | `text` | Start a precomputed atom-table build job record and return the job id. | ops |
| `ii42_model_generation_build_job_start_text_table` | `(job_table regclass, index_name regclass, source_table regclass, doc_id_column name, text_column name, impact_head_size int4 = 128, metadata jsonb = '{}')` | `text` | Start a runtime text-table build job record and return the job id. | ops |
| `ii42_model_generation_build_job_update` | `(job_table regclass, job_id text, state text, progress jsonb = '{}', error text = NULL, metadata jsonb = '{}')` | `jsonb` | Update build job state. | ops |
| `ii42_model_generation_build_job_status` | `(job_table regclass, job_id text = NULL)` | `jsonb` | Inspect generation build jobs. | ops |
| `ii42_model_generation_build_job_cleanup` | `(job_table regclass, job_id text, drop_staging bool = true, force bool = false)` | `jsonb` | Clean staging resources for a job. | ops |
| `ii42_model_generation_build_job_run_text_table` | `(job_table regclass, index_name regclass, source_table regclass, doc_id_column name, text_column name, impact_head_size int4 = 128, metadata jsonb = '{}')` | `jsonb` | Run the text-table job path in one call. | ops |
| `ii42_model_generation_build_job_run_text_batch` | `(job_table regclass, job_id text, max_rows int4 = 1000, runtime_batch_size int4 = 32, publish_when_complete bool = true, metadata jsonb = '{}')` | `jsonb` | Process a bounded batch for a text-table build job. | ops |
| `ii42_model_generation_build_job_run_text_chunk` | `(job_table regclass, job_id text, max_rows int4 = 1000, publish_when_complete bool = true)` | `jsonb` | Process one chunk for a text-table build job. | ops |

### Evidence-Atom Payload Utilities

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_evidence_atom_build_generation` | `(impact_head_size int4, doc_ids text[], atom_names text[], atom_sources int2[], doc_starts int4[], doc_atom_ids int4[], doc_impacts real[], head_starts int4[], head_doc_ords int4[], head_impacts real[])` | `bytea` | Build an EATMH001 payload from flat document-vector and impact-head arrays. | support |
| `ii42_evidence_atom_build_compact_generation` | `(impact_head_size int4, doc_count int4, atom_count int4, doc_starts int4[], doc_atom_ids int4[], doc_impacts real[], head_starts int4[], head_doc_ords int4[], head_impacts real[])` | `bytea` | Build a compact EATMH002 payload from flat arrays. | support |
| `ii42_evidence_atom_build_generation_from_table` | `(source_table regclass, doc_id_column name, atom_ids_column name, atom_impacts_column name, impact_head_size int4 = 128, atom_sources_column name = NULL)` | `bytea` | Build EATMH001 from a table. | support |
| `ii42_evidence_atom_build_compact_generation_from_table` | `(source_table regclass, doc_id_column name, atom_ids_column name, atom_impacts_column name, impact_head_size int4 = 128, atom_sources_column name = NULL)` | `bytea` | Build EATMH002 from a table. | support |
| `ii42_evidence_atom_validate` | `(generation bytea)` | `text` | Validate an evidence-atom payload. | support |
| `ii42_evidence_atom_profile` | `(generation bytea)` | `TABLE(payload_format text, compact boolean, doc_count int4, atom_count int4, doc_vector_pairs int4, impact_head_pairs int4, impact_head_size int4, doc_ids_available boolean, missing_doc_id_rows int4, duplicate_doc_id_rows int4, present_doc_id_rows int4)` | Summarize payload dimensions, docs, postings, and memory. | support |
| `ii42_evidence_atom_table_status` | `(source_table regclass, doc_id_column name, atom_ids_column name, atom_impacts_column name, atom_sources_column name = NULL)` | `jsonb` | Validate an atom table before build. | ops |
| `ii42_evidence_atom_query` | `(generation bytea, query_atoms int4[], query_weights real[], k int4 = 100, doc_tids tid[] = NULL)` | `SETOF record` | Query a payload directly with atom arrays. | support |
| `ii42_evidence_atom_query_by_id` | `(generation_table regclass, generation_id text, query_atoms int4[], query_weights real[], k int4 = 100, doc_tids tid[] = NULL)` | `SETOF record` | Query a stored generation by id. | support |
| `ii42_evidence_atom_query_by_id_with_ids` | `(generation_table regclass, generation_id text, query_atoms int4[], query_weights real[], k int4 = 100, doc_tids tid[] = NULL)` | `SETOF record` | Query a stored generation by id and return document ids when the payload carries them. | support |
| `ii42_evidence_atom_dump_docs` | `(generation bytea)` | `SETOF record` | Dump document-level payload entries. | support |
| `ii42_evidence_atom_dump_docs_with_ids` | `(generation bytea)` | `SETOF record` | Dump document entries and ids from a payload when ids are present. | support |

### Research Payload Diagnostics

These functions remain SQL-visible for research and parity tests. They are not
the product query path; production-facing model-backed search should use the
`ii42_model_*` and `ii42_evidence_atom_*` surfaces above.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_sae_block_max_query` | `(payload bytea, query_filter text = NULL, doc_tids tid[] = NULL)` | `SETOF record` | Research block-max payload traversal with filter text diagnostics. | support |
| `ii42_sae_block_max_query_generation` | `(generation bytea, query_dims int4[], query_weights real[], k int4 = 100, doc_tids tid[] = NULL)` | `SETOF record` | Research compact SAE generation traversal with runtime query dimensions. | support |
| `ii42_sae_block_max_query_generation_by_id` | `(generation_table regclass, generation_id text, query_dims int4[], query_weights real[], k int4 = 100, doc_tids tid[] = NULL)` | `SETOF record` | Stored-generation wrapper for the research block-max traversal. | support |
| `ii42_sae_candidate_rerank_generation` | `(generation bytea, query_dims int4[], query_weights real[], k int4 = 100, active_dims int4 = 12, postings_per_dim int4 = 32, doc_tids tid[] = NULL)` | `SETOF record` | Research SAE candidate generation plus exact document-vector rerank. | support |
| `ii42_sae_candidate_rerank_generation_by_id` | `(generation_table regclass, generation_id text, query_dims int4[], query_weights real[], k int4 = 100, active_dims int4 = 12, postings_per_dim int4 = 32, doc_tids tid[] = NULL)` | `SETOF record` | Stored-generation wrapper for research SAE candidate rerank. | support |
| `ii42_unified_payload_query` | `(payload bytea, query_filter text = NULL, doc_tids tid[] = NULL)` | `SETOF record` | Research read-only unified BM25+SAE payload traversal. | support |
| `ii42_unified_payload_query_by_id` | `(generation_table regclass, generation_id text, query_filter text = NULL, doc_tids tid[] = NULL)` | `SETOF record` | Stored-generation wrapper for research unified payload traversal. | support |

### Mutable Lifecycle And Semantic Debt

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_model_mutable_overlay_create_table` | `(schema_name text, table_name text)` | `void` | Create relation-owned semantic overlay/tombstone table. | ops |
| `ii42_model_semantic_debt_create_table` | `(schema_name text, table_name text)` | `void` | Create relation-owned semantic debt table. | ops |
| `ii42_model_mutable_overlay_status` | `(overlay_table regclass, index_name regclass)` | `jsonb` | Inspect overlay and tombstone counters. | ops |
| `ii42_model_mutable_overlay_signature` | `(overlay_table regclass, index_name regclass)` | `jsonb` | Inspect overlay table shape. | ops |
| `ii42_model_mutable_delta_upsert` | `(overlay_table regclass, index_name regclass, doc_key text, atom_ids int4[], atom_weights real[], doc_ctid tid = NULL, atom_sources int2[] = NULL, metadata jsonb = '{}')` | `jsonb` | Upsert one semantic delta document. | ops |
| `ii42_model_mutable_tombstone` | `(overlay_table regclass, index_name regclass, doc_key text, base_doc_ord int4 = NULL, doc_ctid tid = NULL, metadata jsonb = '{}')` | `jsonb` | Tombstone a base or delta document. | ops |
| `ii42_model_semantic_debt_record` | `(debt_table regclass, index_name regclass, doc_key text, operation text = 'encode', doc_ctid tid = NULL, input_text text = NULL, base_doc_ord int4 = NULL, metadata jsonb = '{}')` | `jsonb` | Record semantic encode/delete debt directly. | ops |
| `ii42_model_semantic_debt_record_index` | `(index_name regclass, doc_key text, operation text = 'encode', doc_ctid tid = NULL, input_text text = NULL, base_doc_ord int4 = NULL, metadata jsonb = '{}')` | `jsonb` | Record semantic debt through index reloptions. | ops |
| `ii42_model_semantic_debt_record_index_batch` | `(index_name regclass, doc_keys text[], operation text = 'encode', doc_ctids tid[] = NULL, input_texts text[] = NULL, base_doc_ords int4[] = NULL, metadata jsonb = '{}')` | `jsonb` | Batch record semantic debt through index reloptions. | ops |
| `ii42_model_semantic_debt_status` | `(debt_table regclass, index_name regclass)` | `jsonb` | Inspect ready, delayed-retry, failed, and next-retry semantic debt state. | ops |
| `ii42_model_semantic_debt_resolve` | `(debt_table regclass, index_name regclass, doc_key text = NULL, new_state text = 'encoded', error_message text = NULL, metadata jsonb = '{}')` | `jsonb` | Resolve a semantic debt row after encode/delete processing. | ops |
| `ii42_model_semantic_debt_resolve_c` | `(debt_table regclass, index_name regclass, generation_id text, doc_key text, new_state text, error_message text, metadata jsonb)` | `jsonb` | C/SPI helper for resolving semantic debt. | support |
| `ii42_model_semantic_maintenance_plan` | `(index_name regclass)` | `jsonb` | Derive semantic debt, relation model-delta, fold, and fallback maintenance plan. | ops |
| `ii42_model_semantic_debt_maintain` | `(index_name regclass, max_rows int4 = NULL)` | `jsonb` | Process due semantic debt with bounded attempts and deferred retry backoff. | ops |
| `ii42_model_semantic_debt_maintain_internal` | `(index_name regclass, max_rows int4 = NULL)` | `jsonb` | Internal implementation used by worker-facing wrappers. | support |
| `ii42_model_mutable_semantic_delta_publish` | `(index_name regclass, impact_head_size int4 = NULL)` | `jsonb` | Materialize overlay rows into relation-owned EATMH pages plus a rebuild fallback copy. | ops |
| `ii42_model_mutable_semantic_delta_publish_shared` | `(index_name regclass)` | `jsonb` | Preload the compatibility semantic-delta copy when available. | ops |
| `ii42_model_mutable_semantic_delta_status` | `(index_name regclass)` | `jsonb` | Inspect relation authority, overlay signature, and fallback state. | ops |
| `ii42_model_mutable_semantic_delta_generation_id` | `(index_name regclass)` | `text` | Return the deterministic semantic delta generation id. | support |
| `ii42_index_model_delta_status` | `(index_name regclass)` | `jsonb` | Validate and describe relation-owned model-delta pages; requires table `SELECT`. | support |
| `ii42_index_model_delta_store` | `(index_name regclass, payload bytea, record_count int4, signature text)` | `jsonb` | WAL-publish a signed EATMH model delta under the index maintenance lifecycle. | support |
| `ii42_index_model_delta_load` | `(index_name regclass)` or `(index_name regclass, expected_signature text)` | `bytea` | Load a validated relation payload with table `SELECT`, optionally fenced by signature. | support |
| `ii42_index_model_delta_clear` | `(index_name regclass)` | `jsonb` | Clear relation-owned model-delta metadata and reclaim a retired tail when safe. | support |
| `ii42_model_mutable_compaction_plan` | `(index_name regclass)` | `jsonb` | Inspect whether overlay/debt/tombstones should be compacted or rebuilt. | ops |
| `ii42_model_mutable_compaction_finalize` | `(index_name regclass, retired_generation_id text = NULL, metadata jsonb = '{}')` | `jsonb` | Clear retired-generation overlay/debt rows after rebuild. | ops |
| `ii42_model_mutable_realtime_readiness` | `(index_name regclass)` | `jsonb` | Preflight realtime semantic freshness. Eventual mode is the recommended large-index path. | ops |
| `ii42_model_mutable_contract_status` | `(index_name regclass)` | `jsonb` | Validate the single catalog-level mutable lifecycle contract used by deployment status and product search. | ops |
| `ii42_model_mutable_maintenance_contract` | `()` | `jsonb` | Report the unified BM25+model-posting lifecycle contract. | ops |
| `ii42_model_mutable_maintenance_status` | `(index_name regclass)` | `jsonb` | Report lifecycle, debt, runtime, and maintenance readiness for one index. | ops |
| `ii42_model_drop_index` | `(index_name regclass)` | `jsonb` | Perform the blocking lifecycle-aware index drop and atomically clean rows owned by the old index OID while retaining the shared base generation. | ops |

## Index Maintenance / Operational Diagnostics

Use these to inspect index state, maintain mutable indexes, or prewarm shared
generation cache state for connection pools.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_index_details` | `(index_name regclass)` | `TABLE(index_name regclass, source_type text, docs int8, index_bytes int8, pages int8, stale bool, consistency text, rebuilds int8, pending_writes int8, pending_deletes int8, delta_records int8, delta_bytes int8, auto_rebuild_threshold int4, auto_rebuild_delta_bytes int4, auto_rebuild_churn_ratio float8, query_overlay_max_records int4, query_overlay_max_bytes int4)` | Inspect physical index state, consistency mode, pending maintenance debt, and active policy parameters. | Diagnostics/ops. |
| `ii42_index_policy_recommend` | `(index_name regclass, profile text = 'balanced')` | `TABLE(index_name regclass, profile text, confidence text, recommended_options text, recommended_consistency text, recommended_auto_rebuild_threshold int4, recommended_auto_rebuild_delta_bytes int4, recommended_auto_rebuild_churn_ratio float8, matches_current bool, refresh_now bool, docs int8, pending_total int8, reason text)` | Recommend policy settings for a named workload profile. | Ops helper. |
| `ii42_index_refresh` | `(index_name regclass)` | `text` | Force refresh/rebuild. | Manual maintenance. |
| `ii42_index_maintain` | `(index_name regclass)` | `text` | Run maintenance. | Manual/scheduled maintenance. |
| `ii42_index_try_maintain` | `(index_name regclass)` | `text` | Try-lock maintenance primitive. | Scheduler-safe maintenance. |
| `ii42_index_touch_maintenance` | `()` | `text` | Wake the generic maintenance path when shared-preload scheduling is unavailable or an external scheduler wants to nudge catch-up work. | Scheduler-safe maintenance. |
| `ii42_index_maintain_due` | `(max_indexes integer = 1)` | `TABLE(index_oid regclass, result text)` | Maintain due indexes. | Scheduler/pg_cron integration. |
| `ii42_index_try_maintenance_lock` | `(index_name regclass)` | `boolean` | Acquire the per-index maintenance lock used by SQL wrappers and workers. | support |
| `ii42_index_maintenance_unlock` | `(index_name regclass)` | `void` | Release a held per-index maintenance lock. | support |
| `ii42_index_maintenance_lock_held` | `(index_name regclass)` | `boolean` | Return whether the current backend owns the per-index maintenance lock. | support |
| `ii42_generation_cache_preload` | `(index_name regclass)` | `text` | Preload index payload into generation cache. | Connection-pool warmup. |
| `ii42_generation_cache_state` | `(index_name regclass)` | `text` | Inspect generation cache state. | Cache diagnostics. |
| `ii42_generation_cache_state_json` | `(index_name regclass)` | `jsonb` | Structured generation and shared-preload state for operator checks and schedulers. | Cache diagnostics. |
| `ii42_generation_cache_clear` | `()` | `int4` | Clear generation cache. | Cache ops/debugging. |
| `ii42_index_shared_preload_resident` | `(index_name regclass)` | `boolean` | Check whether an index has a shared-preload resident holder. | Cache diagnostics. |

## Local Match / Score Helpers

These helpers evaluate one supplied document value at a time. They are useful
for diagnostics, SQL composition, and scalar text handling outside an index
scan, but they do not run index top-k retrieval.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_match_query` | `(doc_tokens text[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_tokens varchar[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_text text, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_text varchar, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `boolean` | Match one document value with index-bound query options. | Local non-top-k helper. |
| `ii42_match_prepared_query` | `(doc_tokens text[], prepared_query ii42_result_prepared_query)`<br>`(doc_tokens varchar[], prepared_query ii42_result_prepared_query)`<br>`(doc_text text, prepared_query ii42_result_prepared_query)`<br>`(doc_text varchar, prepared_query ii42_result_prepared_query)` | `boolean` | Match one document value against a prepared query. | Local non-top-k helper. |
| `ii42_score_query` | `(doc_tokens text[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_tokens varchar[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_text text, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_text varchar, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `float8` | Score one document value with index-bound query options. | Local non-top-k helper. |
| `ii42_score_prepared_query` | `(doc_tokens text[], prepared_query ii42_result_prepared_query)`<br>`(doc_tokens varchar[], prepared_query ii42_result_prepared_query)`<br>`(doc_text text, prepared_query ii42_result_prepared_query)`<br>`(doc_text varchar, prepared_query ii42_result_prepared_query)` | `float8` | Score one document value against a prepared query. | Local non-top-k helper. |

## Tokenization / Normalization

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_tokenize_text` | `(input_text text, lowercase bool = true, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text[]` | Tokenize scalar text. | Tokenization helper. |
| `ii42_normalize_tokens` | `(tokens text[], lowercase bool = true, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(tokens varchar[], lowercase bool = true, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text[]` | Normalize token arrays.<br>Normalize varchar token arrays. | Tokenization helper. |

## Highlight / Snippet

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_highlight` | `(doc_tokens text[], query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_tokens varchar[], query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_text text, query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_text varchar, query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Highlight matches for token arrays or scalar text. | UI helper. |
| `ii42_snippet` | `(doc_tokens text[], query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_tokens varchar[], query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_text text, query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_text varchar, query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Build highlighted snippets for token arrays or scalar text. | UI helper. |

## Payload Integrity Helpers

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_bytea_sha256` | `(payload bytea)` | `text` | Return a lowercase SHA-256 hex digest for payload integrity checks. | support |

## Result Types

These composite types are visible because the SQL APIs return or accept them.

| Type | Structure | Used By | Notes |
|---|---|---|---|
| `ii42_result_hit` | `(ctid tid, doc_id int4, score real)` | table query and fusion | Main rowset query result type. |
| `ii42_result_prepared_query` | `(index_name regclass, query_text text, lowercase bool, stopwords text[], stem_english bool, fold_diacritics bool)` | prepared query helpers | Carries query text plus index-bound tokenizer options. |
| `ii42_result_ranked_query` | `(prepared_query, order_tokens text[], k int4, weight_mask real[])` | filtered/ranked helpers | Bundles filter and order state. |
| `ii42_result_fusion_weighted_query` | `(prepared_query, weight real)` | weighted fusion | Query plus weight. |
| `ii42_result_fusion_field_query` | `(field_name text, weighted_query)` | field-labeled fusion helpers | Field label plus weighted query. |
| `ii42_result_hybrid_candidate` | `(source_name text, ctid tid, raw_value real, source_rank int4, weight real, normalizer text, direction text)` | hybrid fusion | Generic BM25/vector/rank candidate. |
| `ii42_result_hybrid_hit` | `(ctid tid, score real, source_count int4, source_names text[], raw_values real[], normalized_scores real[], weighted_scores real[], ranks int4[])` | hybrid fusion | Fused result plus source details. |

## Advanced Planner / Fast-Path Diagnostics

These functions are user-visible because they inspect SQL plans and index
eligibility, but they are diagnostics. They should not be treated as part of
the ordinary retrieval API flow.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_fast_path_advice` | `(index_name regclass)` | `jsonb` | Summarize supported API/operator paths for one index. | Advanced diagnostics. |
| `ii42_fast_path_plan` | `(index_name regclass, explain_plan jsonb)` | `jsonb` | Analyze an existing EXPLAIN JSON plan. | Advanced diagnostics. |
| `ii42_fast_path_explain` | `(index_name regclass, sql_text text)` | `jsonb` | Run EXPLAIN and analyze fast-path usage. | Advanced diagnostics. |

## Operator Support Functions

These functions back PostgreSQL operators and opclasses. They remain
catalog-visible, but users should normally call the operators or public query
APIs instead.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_op_score_ids` | `(doc_ids int4[], query_ids int4[])` | `float8` | Score function behind ids `<=>`. | Operator support. |
| `ii42_op_score_tokens` | `(doc_tokens text[], query_tokens text[])`<br>`(doc_tokens text[], query_tokens varchar[])`<br>`(doc_tokens varchar[], query_tokens text[])`<br>`(doc_tokens varchar[], query_tokens varchar[])` | `float8` | Score function behind token `<=>`. | Operator support. |
| `ii42_op_score_scalar_text` | `(doc_text text, query_tokens text[])`<br>`(doc_text text, query_tokens varchar[])`<br>`(doc_text varchar, query_tokens text[])`<br>`(doc_text varchar, query_tokens varchar[])` | `float8` | Score function behind scalar text/varchar `<=>`. | Operator support. |
| `ii42_op_match_query_tokens` | `(doc_tokens text[], query_text text)`<br>`(doc_tokens varchar[], query_text text)` | `boolean` | Match function behind token-array `@@`. | Operator support. |
| `ii42_op_match_query_scalar` | `(doc_text text, query_text text)`<br>`(doc_text varchar, query_text text)` | `boolean` | Match function behind scalar text/varchar `@@`. | Operator support. |
| `ii42_op_match_prepared_query` | `(doc_tokens text[], prepared_query ii42_result_prepared_query)`<br>`(doc_tokens varchar[], prepared_query ii42_result_prepared_query)` | `boolean` | Match function behind token-array `@@@`. | Operator support. |
| `ii42_op_match_prepared_query_scalar` | `(doc_text text, prepared_query ii42_result_prepared_query)`<br>`(doc_text varchar, prepared_query ii42_result_prepared_query)` | `boolean` | Match function behind scalar text/varchar `@@@`. | Operator support. |

## Extension / Catalog Internals

Some objects cannot be hidden completely without a larger storage/type or
operator redesign. They remain catalog-visible because PostgreSQL resolves
access methods, custom types, operators, and opclasses through catalog entries,
but they are not user-facing APIs.

| Object | Current Status | Why It Remains | Future Plan |
|---|---|---|---|
| `ii42_handler` | `support` | PostgreSQL needs the access-method handler to create and use `USING ii42` indexes. | Keep catalog-visible; do not document as user API. |
| `ii42_in`, `ii42_out`, `ii42_recv`, `ii42_send` | `support` | PostgreSQL custom type I/O functions must be catalog-visible for `ii42_index`. | Keep until a larger storage/type cleanup removes or replaces the SQL type. |
| Operator support functions | `support` | `<=>`, `@@`, `@@@`, and opclasses resolve their backing functions through PostgreSQL catalogs. | Keep catalog-visible for now; consider internal naming/schema cleanup only if it does not complicate operator resolution. |
| `ii42_index` type | `support` | The serialized payload representation is still used by type I/O and historical upgrade paths. | Keep as an internal catalog type for now; revisit after raw payload SQL functions stay removed for a release cycle. |

Catalog-visible internal functions:

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `ii42_handler` | `(internal)` | `index_am_handler` | PostgreSQL index access method handler. | Extension internal. |
| `ii42_in` | `(cstring)` | `ii42_index` | Text input for custom type. | Type internal. |
| `ii42_out` | `(ii42_index)` | `cstring` | Text output for custom type. | Type internal. |
| `ii42_recv` | `(internal)` | `ii42_index` | Binary input for custom type. | Type internal. |
| `ii42_send` | `(ii42_index)` | `bytea` | Binary output for custom type. | Type internal. |
