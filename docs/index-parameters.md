# Index Parameters

II-42 reloptions are set on `CREATE INDEX ... WITH (...)` or `ALTER INDEX`.
Changing an option that affects physical postings requires `REINDEX` before
`ii42_search(...)` becomes query-ready again.

## Index Type

| Option | Default | Contract |
| --- | --- | --- |
| `sae` | `false` | `false` selects exact BM25. `true` selects unified lexical/semantic postings. |
| `consistency` | `realtime` for BM25; `eventual` for SAE | BM25 accepts `realtime`, `eventual`, or `manual`. SAE is eventual-only. |
| `auto_preload` | `0` | Best-effort warmup priority. `0` disables proactive warmup; it does not disable maintenance. |

Semantic options require explicit `sae = true`. BM25 scoring and tokenizer
options are rejected with `sae = true`; the model checkout owns those
semantics. `field_aware` is a shared index-layout option.

## BM25 Scoring

| Option | Default | Values |
| --- | --- | --- |
| `method` | `lucene` | `robertson`, `lucene`, `atire`, `bm25l`, `bm25+` |
| `idf_method` | `lucene` | Same family names; selects the IDF variant. |
| `k1` | `1.5` | Finite real value greater than or equal to zero. |
| `b` | `0.75` | Finite real value from zero through one. |
| `delta` | `0.5` | Finite non-negative value used by variants that define delta. |
| `create_empty_token` | `true` | Create the synthetic empty token for `int4[]`. |

These options apply only to `sae = false`.

## BM25 Text Processing

| Option | Default | Meaning |
| --- | --- | --- |
| `text_lowercase` | `true` | Lowercase raw `text`/`varchar`. |
| `text_stopwords` | unset | Comma-separated stopword list. |
| `text_stem_english` | `false` | Apply English Porter stemming. |
| `text_fold_diacritics` | `false` | Fold Latin diacritics. |
| `field_aware` | `false` | Preserve lexical column identity in a supported multicolumn text-like BM25 or SAE index. |

`text[]` and `varchar[]` are already tokenized inputs. `int4[]` is an
application-owned integer token stream. See [Supported Input Types](input-types.md).

`field_aware = true` requires more than one homogeneous text-like column. In
SAE mode it expands both lexical and semantic namespaces per field. The query
weight for a field scales both contributions in the one native scorer. Model
normalization and atom generation still come from the checkout.

## Semantic Checkout

| Option | Default | Meaning |
| --- | --- | --- |
| `model_path` | unset; server override, then bundled milestone | Server-local checkout path override. |
| `runtime_precision` | `fp16` | Runtime precision for both index-time document encoding and query-time text encoding. Values: `fp16`, `fp32`. |
| `model` | Manifest value | Optional model-id assertion. |
| `atom_space` | Manifest value | Optional atom-space assertion. |
| `scoring_profile` | Manifest value | Optional scoring-profile assertion. |

The checkout manifest and referenced artifacts are digest-validated. Overrides
must match the checkout; they do not create independent model registrations.
`runtime_precision` is part of the semantic runtime signature. Changing it
requires `REINDEX`, and the runtime rejects responses that do not report the
same precision as the index contract. It does not force a specific execution
provider: automatic provider selection prefers available GPU acceleration and
falls back to CPU when no usable accelerator is present.

The model checkout does not carry a provider setting. Runtime provider policy
is always `auto`: the runtime chooses the best available accelerator for the
selected precision and falls back to CPU.

Example:

```sql
CREATE INDEX docs_semantic_idx
ON docs USING ii42 (body)
WITH (
    sae = true,
    runtime_precision = fp16,
    model_path = '/opt/ii42/models/search-v1',
    auto_preload = 10
);
```

## Server Settings

### Backend query workspace

| GUC | Default | Context | Meaning |
| --- | ---: | --- | --- |
| `ii42.workspace_cache_bytes` | `32MB` | User | Retained per-backend query workspace limit. `0` releases after every query; `-1` removes the limit and is not recommended for production. |
| `ii42.workspace_idle_timeout` | `60s` | User | Lazy idle release interval. `-1` disables idle release. |

This workspace is query-bounded scratch, not an index image.

### Maintenance

| GUC | Default | Context | Meaning |
| --- | ---: | --- | --- |
| `ii42.maintenance_worker_limit` | `1` | SIGHUP | Extension maintenance worker cap. |
| `ii42.maintenance_timer_interval_ms` | `60000` | SIGHUP | Structural/completion reconciliation interval; effective minimum is one second. |
| `ii42.preload_timer_interval_ms` | `1000` | SIGHUP | Independent warmup interval; effective minimum is one second. |
| `ii42.maintenance_rebuild_memory_budget` | `32768MB` | SIGHUP | Admission budget for rebuild-like worker activity. `0` disables the guard. |
| `ii42.sae_transaction_mutation_max_bytes` | `64MB` | User | Transaction-wide pending SAE document-copy budget; minimum `16MB`. |

Ordinary maintenance performs bounded semantic completion, seal, compaction,
fold, or reclamation. The rebuild memory budget does not turn routine work into
a whole-corpus scan.

### Shared semantic runtime

These settings are meaningful only when `ii42` is loaded through
`shared_preload_libraries`.

| GUC | Default | Context | Meaning |
| --- | ---: | --- | --- |
| `ii42.shared_runtime_size` | `0` | Postmaster | Shared runtime/residency arena. A positive value is mandatory for SAE. |
| `ii42.control_database` | `postgres` | Postmaster | Optional override for the stable, connectable database used by cluster-level II-42 workers. |
| `ii42.sae_model_path` | empty | SIGHUP | Optional server-wide override for the bundled milestone checkout. |
| `ii42.runtime_worker_count` | `2` | Postmaster | Shared inference worker count. |
| `ii42.runtime_reserve_query_lane` | `on` | Postmaster | Reserve one runtime worker/response lane for foreground queries; turn off only for controlled offline rebuilds. |
| `ii42.runtime_accelerators` | `[]` | SIGHUP | JSON array of optional remote II-42 runtime services. Empty means local runtime only. |
| `ii42.onnxruntime_session_cache_size` | `1` | Postmaster | Per-worker bounded model-session LRU, from `0` through `16`. |
| `ii42.runtime_liveness_timeout` | `5min` | Postmaster | ONNX execution liveness guard; `0` disables it. |
| `ii42.onnxruntime_intra_op_threads` | `0` | Postmaster | Per-worker ONNX CPU thread cap; `0` uses the product auto policy. |
| `ii42.onnxruntime_document_cpu_mem_arena` | `off` | Postmaster | Retain CPU provider document-mode arenas for controlled offline rebuilds on memory-rich hosts. |

`ii42.shared_runtime_size` sizes runtime queues, exact-root markers, and
optional HOT_FOLD residency. Durable postings remain in relation pages and
PostgreSQL shared buffers.

Remote runtime services are configured as a JSON array:

```conf
ii42.runtime_accelerators = '[{"url":"http://127.0.0.1:8042"}]'
```

Start a local C++ runtime service with:

```sh
make runtime-server
build/ii42-runtime-server \
    --dsn 'dbname=postgres' \
    --model-path /path/to/checkout \
    --runtime-precision fp16 \
    --host 127.0.0.1 \
    --port 8042
```

Each service must reject requests whose `checkout_signature` does not match
the model it has loaded, or whose `runtime_precision` does not match the
service precision. The service list is an additive acceleration contract for
document build and maintenance batches: remote services must not replace
relation-owned postings or model-contract authority, and local workers remain
the fallback execution surface. Foreground query encoding continues to use the
local shared runtime. Remote services are allowed to be temporarily
unreachable: connection failures, restarts, and non-200 responses make the
current batch try another configured service or fall back to local workers.
Failed services are only backed off for a short per-backend interval; later
document batches probe them again, so a recovered service automatically rejoins
the acceleration pool without rebuilding the index or changing configuration.
When remote services are configured, the local document runtime remains an
ordinary member of the scheduling pool; document batches are spread across
local and remote lanes instead of treating the local runtime as fallback-only.

Minimal semantic deployment:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_runtime_size = '64MB'
ii42.runtime_worker_count = 2
```

The standard `postgres` database is used automatically. Override
`ii42.control_database` only when it is unavailable or another stable database
is preferred.

Release packages install their digest-locked milestone checkout under the
target PostgreSQL shared-data directory. Resolution order is per-index
`model_path`, `ii42.sae_model_path` (or `II42_SAE_MODEL_PATH` at process
startup), then the package checkout. Source builds must provide one of these
paths before creating an SAE index.

Capacity-test worker count and session cache against the selected model. Each
runtime worker can own its own model session; application backends cannot.

## Validation

```sql
SELECT ii42_index_options('docs_semantic_idx'::regclass);
SELECT ii42_index_status('docs_semantic_idx'::regclass);
SELECT ii42_index_drop('docs_semantic_idx'::regclass);
```

Use `ii42_index_status(...)` after reloption, checkout, binary, or runtime
changes. A contract mismatch fails page-native search closed until corrected
and, where required, rebuilt.
