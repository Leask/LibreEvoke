# BM25v Oracle Harness

Status: Phase 1 internal-fusion prototype started

Branch: `bm25v`

## Scope

This report records the first executable BM25v benchmark/oracle harness. The
harness is intentionally independent of PostgreSQL so the correctness gate can
run before any BM25v index engine exists.

Implemented entry points:

- `scripts/benchmark_bm25v_oracle.py`
- `scripts/test_bm25v_oracle.py`

The harness currently supports:

- deterministic synthetic fixture;
- local BEIR `corpus.jsonl` / `queries.jsonl` fixture mode;
- exact BM25 scoring over title/body fields;
- deterministic pseudo-vector generation for BEIR rows;
- exact vector scoring by cosine similarity;
- exact weighted fused-score oracle;
- exact internal-fusion prototype with streaming top-k;
- candidate-window simulation;
- filter checks for synthetic queries;
- JSON output with latency and quality sections.

## Why This Matters

BM25v is trying to remove fixed hybrid candidate windows as the correctness
boundary. The first harness proves that the failure mode is measurable:

```text
small candidate windows can miss exact fused top-k rows even when each
individual source looks reasonable.
```

That is the engineering reason to build adaptive frontier expansion later.

## Commands

Smoke tests:

```bash
python3 scripts/test_bm25v_oracle.py
python3 scripts/test_bm25v_segment_format.py
python3 scripts/test_bm25v_generation_store.py
```

Synthetic Tier 0/Tier 1 style run:

```bash
python3 scripts/benchmark_bm25v_oracle.py \
  --docs 5000 \
  --candidate-ks 3,10,50,100 \
  --repeats 10 \
  --output /tmp/bm25v_oracle_5000.json
```

BEIR-jsonl pseudo-vector run:

```bash
python3 scripts/benchmark_bm25v_oracle.py \
  --dataset-mode beir \
  --beir-dataset scifact \
  --docs 1000 \
  --query-limit 20 \
  --candidate-ks 10,50 \
  --repeats 2 \
  --output /tmp/bm25v_oracle_beir_scifact.json
```

Phase 1 internal-fusion prototype run:

```bash
python3 scripts/benchmark_bm25v_oracle.py \
  --dataset-mode fixture-jsonl \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-fiqa-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-fiqa-bge-m3/queries.jsonl \
  --docs 500 \
  --query-limit 25 \
  --vector-metric auto \
  --candidate-ks 20,50 \
  --repeats 3 \
  --include-internal-fusion \
  --output-detail summary \
  --output /tmp/bm25v_fiqa_internal_fusion.json
```

Native packed-code scan microbenchmark:

```bash
python3 scripts/benchmark_bm25v_packed_scan.py \
  --docs 20000 \
  --dim 960 \
  --warmup 3 \
  --repeats 10 \
  --output docs/performance/data/diagnostics/bm25v-packed-scan-current.json
```

Phase 4 generation packed-code gate run:

```bash
python3 scripts/benchmark_bm25v_oracle.py \
  --dataset-mode fixture-jsonl \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/queries.jsonl \
  --docs 20000 \
  --query-limit 5 \
  --candidate-ks 20 \
  --repeats 1 \
  --include-generation-packed-quantized-vector-gate-executor \
  --vector-metric l2 \
  --quantized-vector-levels 256 \
  --generation-delta-docs 128 \
  --output-detail summary \
  --output /tmp/bm25v_phase4_generation_gate_gist20k_q5.json
```

V1 binary segment scan run:

```bash
python3 scripts/benchmark_bm25v_segment_scan.py \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/queries.jsonl \
  --docs 20000 \
  --query-limit 5 \
  --all-queries \
  --generation-delta-docs 128 \
  --warmup 3 \
  --repeats 10 \
  --output docs/performance/data/diagnostics/bm25v-segment-scan-current.json
```

Optional segment inspection:

```bash
python3 scripts/benchmark_bm25v_segment_scan.py \
  --docs 2000 \
  --query-limit 2 \
  --all-queries \
  --segment-output /tmp/generation.bm25vseg \
  --output /tmp/bm25v_segment_scan_with_file.json

python3 scripts/inspect_bm25v_segment.py /tmp/generation.bm25vseg
```

Generation publish/recovery diagnostics:

```bash
python3 scripts/benchmark_bm25v_generation_store.py \
  --docs 128 \
  --dimensions 16 \
  --output docs/performance/data/diagnostics/bm25v-generation-store-current.json
```

PostgreSQL diagnostic SQL smoke:

```bash
make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config
make install PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config
python3 scripts/test_bm25v_postgres_diagnostic.py
python3 scripts/test_bm25v_postgres_generation_mvcc.py
python3 scripts/test_bm25v_postgres_generation_crash.py
python3 scripts/test_bm25v_postgres_index_relation.py
python3 scripts/test_bm25v_postgres_index_relation_crash.py
```

PostgreSQL diagnostic SQL/native/Python parity benchmark:

```bash
python3 scripts/benchmark_bm25v_postgres_segment.py \
  --docs 4096 \
  --dimensions 64 \
  --repeats 5 \
  --warmup 2 \
  --output docs/performance/data/diagnostics/bm25v-postgres-segment-current.json

python3 scripts/benchmark_bm25v_postgres_segment.py \
  --dataset-mode fixture-jsonl \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/gist1m/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/gist1m/queries.jsonl \
  --docs 5000 \
  --query-limit 5 \
  --query-index 0 \
  --repeats 5 \
  --warmup 2 \
  --output docs/performance/data/diagnostics/bm25v-postgres-segment-gist1m-current.json
```

Block-bound certificate matrix:

```bash
python3 scripts/benchmark_bm25v_block_bound_matrix.py \
  --docs 5000 \
  --query-limit 5 \
  --output docs/performance/data/diagnostics/bm25v-block-bound-matrix-gist1m-current.json

python3 scripts/benchmark_bm25v_block_bound_matrix.py \
  --docs 5000 \
  --query-limit 5 \
  --partition-modes l2-clustered \
  --block-sizes 128,256 \
  --bound-modes l2-centroid-radius,l2-cells,l2-aabb,l2-pivot-ranges,l2-subvector-balls \
  --output docs/performance/data/diagnostics/bm25v-block-bound-matrix-gist1m-clustered-current.json
```

`l2-clustered` partitioning remains available through
`--partition-modes l2-clustered`, but it is intentionally not part of the
default matrix because seed-distance ordering is expensive on 960-dimensional
GIST vectors.

IVF/codebook exact cell gate:

```bash
python3 scripts/benchmark_bm25v_ivf_gate.py \
  --docs 5000 \
  --query-limit 5 \
  --cell-counts 16,32,64,128,256,512 \
  --iterations 2 \
  --output docs/performance/data/diagnostics/bm25v-ivf-gate-gist1m-current.json
```

Hierarchical IVF/codebook exact subtree gate:

```bash
python3 scripts/benchmark_bm25v_hivf_gate.py \
  --docs 5000 \
  --query-limit 5 \
  --configs 8x3x16,16x3x16,32x2x8,32x3x8 \
  --iterations 1 \
  --output docs/performance/data/diagnostics/bm25v-hivf-gate-gist1m-current.json
```

Hierarchical IVF plus quantized document gate:

```bash
python3 scripts/benchmark_bm25v_hivf_quantized_gate.py \
  --docs 5000 \
  --query-limit 5 \
  --configs 8x3x16,16x3x16,32x2x8,32x3x8 \
  --iterations 1 \
  --output docs/performance/data/diagnostics/bm25v-hivf-quantized-gate-gist1m-current.json
```

Native scalar-quantized scan over hIVF-opened subsets:

```bash
python3 scripts/benchmark_bm25v_hivf_native_subset.py \
  --docs 5000 \
  --query-limit 5 \
  --configs 32x3x8 \
  --warmup 3 \
  --repeats 10 \
  --output docs/performance/data/diagnostics/bm25v-hivf-native-subset-gist1m-current.json
```

Native hIVF traversal from segment metadata:

```bash
python3 scripts/benchmark_bm25v_hivf_native_segment.py \
  --docs 5000 \
  --query-limit 5 \
  --configs 32x3x8 \
  --leaf-contiguous \
  --warmup 3 \
  --repeats 10 \
  --output docs/performance/data/diagnostics/bm25v-hivf-native-segment-gist1m-current.json
```

Native hIVF traversal scaling smoke with tiled GIST1M rows:

```bash
python3 scripts/benchmark_bm25v_hivf_native_segment.py \
  --docs 20000 \
  --tile-docs \
  --query-limit 5 \
  --configs 32x3x8 \
  --leaf-contiguous \
  --warmup 3 \
  --repeats 10 \
  --output docs/performance/data/diagnostics/bm25v-hivf-native-segment-gist1m-tiled-20k-current.json
```

Product-quantized exact document gate:

```bash
python3 scripts/benchmark_bm25v_pq_gate.py \
  --docs 5000 \
  --query-limit 5 \
  --subvector-counts 16,32,64 \
  --centroids 256 \
  --iterations 3 \
  --output docs/performance/data/diagnostics/bm25v-pq-gate-gist1m-current.json
```

Scalar-level storage tradeoff sweep:

```bash
python3 scripts/benchmark_bm25v_scalar_levels.py \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/queries.jsonl \
  --docs 20000 \
  --query-limit 5 \
  --levels 32,64,128,256 \
  --generation-delta-docs 128 \
  --output docs/performance/data/diagnostics/bm25v-scalar-level-sweep-current.json
```

Standard BEIR+BGE-M3 fixture preparation should be run as a paced streaming
job rather than a brute-force all-in-memory encode/write:

```bash
nice -n 10 python3 scripts/prepare_bm25v_standard_datasets.py \
  --profile beir-scifact-bge-m3 \
  --output-root /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k \
  --docs-limit 5000 \
  --query-limit 100 \
  --batch-size 16 \
  --torch-threads 2 \
  --batch-sleep-seconds 0.2 \
  --progress-every-batches 5 \
  --overwrite
```

Hybrid hIVF field/term layout probe:

```bash
python3 scripts/benchmark_bm25v_hivf_hybrid.py \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/queries.jsonl \
  --docs 5000 \
  --query-limit 25 \
  --configs 32x3x8 \
  --iterations 2 \
  --hivf-bound-mode centroid_radius \
  --layout-mode static_field_term_hivf \
  --term-shards 256 \
  --source-scheduler-mode fused_upper \
  --repeats 1 \
  --output docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-5k-static_field_term_hivf-current.json
```

Hybrid hIVF term-family residual probe:

```bash
python3 scripts/benchmark_bm25v_hivf_hybrid.py \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/queries.jsonl \
  --docs 5000 \
  --query-limit 25 \
  --configs 32x3x8 \
  --iterations 2 \
  --hivf-bound-mode centroid_radius \
  --layout-mode field_term_family_hivf \
  --term-shards 256 \
  --term-family-buckets 128 \
  --source-scheduler-mode fused_upper \
  --repeats 1 \
  --output docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-5k-field_term_family_b128-current.json
```

Hybrid hIVF adaptive term-family residual probe:

```bash
python3 scripts/benchmark_bm25v_hivf_hybrid.py \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/queries.jsonl \
  --docs 5000 \
  --query-limit 25 \
  --configs 32x3x8 \
  --iterations 2 \
  --hivf-bound-mode centroid_radius \
  --layout-mode adaptive_field_term_family_hivf \
  --term-shards 256 \
  --source-scheduler-mode fused_upper \
  --repeats 1 \
  --output docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-5k-adaptive_field_term_family-current.json
```

Hybrid hIVF bounded-overlap field/term-family probe:

```bash
python3 scripts/benchmark_bm25v_hivf_hybrid.py \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/queries.jsonl \
  --docs 5000 \
  --query-limit 25 \
  --configs 32x3x8 \
  --iterations 2 \
  --hivf-bound-mode centroid_radius \
  --layout-mode overlap_field_term_family_hivf \
  --field-term-overlap 2 \
  --term-shards 256 \
  --source-scheduler-mode fused_upper \
  --repeats 1 \
  --output docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-5k-overlap_field_term_family_o2-current.json
```

## Smoke Results

### Synthetic Fixture

Shape:

- documents: `5000`
- queries: `5`
- repeats: `10`
- candidate windows: `3`, `10`, `50`, `100`

Observed results:

| candidate_k | mean recall@k | mean NDCG@k | queries with misses | mean latency |
| ---: | ---: | ---: | ---: | ---: |
| `3` | `0.02` | `0.5067` | `5/5` | `7.2336 ms` |
| `10` | `0.26` | `0.9179` | `5/5` | `7.1542 ms` |
| `50` | `0.76` | `0.9975` | `3/5` | `7.2687 ms` |
| `100` | `1.00` | `1.0000` | `0/5` | `7.2243 ms` |

Exact oracle latency:

- mean: `10.3933 ms`
- p95: `19.9039 ms`

### BEIR `scifact` Pseudo-Vector Fixture

Shape:

- documents: `1000`
- queries: `20`
- repeats: `2`
- candidate windows: `10`, `50`

Observed results:

| candidate_k | mean recall@k | mean NDCG@k | queries with misses |
| ---: | ---: | ---: | ---: |
| `10` | `0.785` | `0.9882` | `18/20` |
| `50` | `1.000` | `1.0000` | `0/20` |

Exact oracle latency:

- mean: `19.6083 ms`

### Phase 1: FiQA Internal-Fusion Prototype

Shape:

- fixture: `beir-fiqa-bge-m3`
- documents: `500`
- queries: `25`
- repeats: `3`
- candidate windows: `20`, `50`
- vector metric: `cosine`

Observed results:

| executor | mean latency | p95 latency | mean recall@k | mean NDCG@k | queries with misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| exact oracle | `40.8470 ms` | `41.9537 ms` | `1.0000` | `1.0000` | `0/25` |
| candidate window `20` | `40.5118 ms` | `41.5372 ms` | `0.9920` | `0.9998` | `2/25` |
| candidate window `50` | `40.4215 ms` | `41.9776 ms` | `1.0000` | `1.0000` | `0/25` |
| internal fusion exact two-pass | `80.7813 ms` | `84.1856 ms` | `1.0000` | `1.0000` | `0/25` |
| internal fusion exact buffered | `40.5084 ms` | `41.7539 ms` | `1.0000` | `1.0000` | `0/25` |
| internal fusion fixed normalization | `40.8673 ms` | `42.1494 ms` | `0.8240` | `0.9885` | `21/25` |

Internal-fusion executor counters:

- mean scanned documents: `500`
- mean scored documents: `500`
- mean exact rerank count: `500`
- passes: `2`

Buffered exact executor counters:

- mean scanned documents: `500`
- mean scored documents: `500`
- mean exact rerank count: `500`
- mean buffered records: `500`
- mean raw buffer bytes: `32000`
- mean top-k heap bytes: `320`
- mean estimated workspace bytes: `32320`
- passes: `1`

Phase 1 workspace telemetry smoke run:

- command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode synthetic --docs 1000 --query-limit 20 --candidate-ks 20,50 --repeats 3 --include-internal-fusion --include-buffered-internal-fusion --output-detail summary --output /tmp/bm25v_phase1_workspace.json`
- engine version: `phase1`
- buffered exact mean latency: `2.0567 ms`
- buffered exact mean recall@k: `1.0000`
- buffered exact mean NDCG@k: `1.0000`
- buffered exact mean workspace bytes: `31833.6`
- buffered exact max workspace bytes: `64256`

Phase 1 bounded workspace smoke run:

- command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode synthetic --docs 1000 --query-limit 20 --candidate-ks 20,50 --repeats 3 --include-buffered-internal-fusion --buffered-workspace-budget-bytes 32768 --output-detail summary --output /tmp/bm25v_phase1_workspace_budget.json`
- workspace budget bytes: `32768`
- buffered exact mean latency: `2.1597 ms`
- buffered exact mean recall@k: `1.0000`
- buffered exact mean NDCG@k: `1.0000`
- workspace budget exceeded count: `2`

Phase 2 oracle-guided adaptive-window smoke run:

- command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode synthetic --docs 1000 --query-limit 20 --candidate-ks 20,50 --repeats 3 --include-adaptive-window --adaptive-initial-k 10 --adaptive-max-k 200 --adaptive-growth-factor 2.0 --output-detail summary --output /tmp/bm25v_phase2_adaptive_window.json`
- engine version: `phase2`
- adaptive mean latency: `5.5373 ms`
- adaptive mean recall@k: `1.0000`
- adaptive mean NDCG@k: `1.0000`
- adaptive mean final candidate_k: `56.0`
- adaptive max final candidate_k: `80`
- adaptive mean expansions: `2.4`

Phase 2 stable-top-k adaptive-window smoke run:

- command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode synthetic --docs 1000 --query-limit 20 --candidate-ks 20,50 --repeats 3 --include-adaptive-window --include-stable-adaptive-window --adaptive-initial-k 10 --adaptive-max-k 200 --adaptive-growth-factor 2.0 --adaptive-stable-rounds 1 --output-detail summary --output /tmp/bm25v_phase2_stable_adaptive_window.json`
- engine version: `phase2`
- stable adaptive mean latency: `6.9496 ms`
- stable adaptive mean recall@k: `1.0000`
- stable adaptive mean NDCG@k: `1.0000`
- stable adaptive mean final candidate_k: `112.0`
- stable adaptive max final candidate_k: `160`
- stable adaptive mean expansions: `3.4`
- stable-top-k stop count: `5`

Phase 2 source-frontier-bound adaptive-window smoke run:

- command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode synthetic --docs 1000 --query-limit 20 --candidate-ks 20,50 --repeats 3 --include-bound-adaptive-window --adaptive-initial-k 10 --adaptive-max-k 200 --adaptive-growth-factor 2.0 --output-detail summary --output /tmp/bm25v_phase2_bound_adaptive_state.json`
- engine version: `phase2`
- bound adaptive mean latency: `1.6585 ms`
- bound adaptive mean recall@k: `1.0000`
- bound adaptive mean NDCG@k: `1.0000`
- bound adaptive mean final candidate_k: `104.0`
- bound adaptive max final candidate_k: `160`
- bound adaptive mean expansions: `3.2`
- frontier-bound certified count: `5`
- certification failure count: `0`

Phase 2 completion check:

- command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode synthetic --docs 2000 --query-limit 20 --candidate-ks 20,50,100 --repeats 5 --include-buffered-internal-fusion --include-bound-adaptive-window --adaptive-initial-k 10 --adaptive-max-k 400 --adaptive-growth-factor 2.0 --output-detail summary --output /tmp/bm25v_phase2_completion_2k.json`
- buffered exact mean latency: `4.1807 ms`
- buffered exact mean rerank rows: `984.8`
- buffered exact max workspace bytes: `128192`
- bound adaptive mean latency: `3.3020 ms`
- bound adaptive mean candidate count: `207.4`
- bound adaptive mean final candidate_k: `112.0`
- bound adaptive max final candidate_k: `160`
- bound adaptive certified count: `5`
- bound adaptive certification failure count: `0`

Phase 3 block-bound executor smoke run:

- command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode synthetic --docs 2000 --query-limit 20 --candidate-ks 20,50,100 --repeats 5 --include-buffered-internal-fusion --include-bound-adaptive-window --include-block-bound-executor --block-size 128 --adaptive-initial-k 10 --adaptive-max-k 400 --adaptive-growth-factor 2.0 --output-detail summary --output /tmp/bm25v_phase3_block_bound_2k.json`
- engine version: `phase3`
- block-bound mean latency: `5.0243 ms`
- block-bound mean recall@k: `1.0000`
- block-bound mean NDCG@k: `1.0000`
- block-bound mean block count: `8.0`
- block-bound mean blocks scored: `4.2`
- block-bound mean blocks skipped: `3.8`
- block-bound mean scored documents: `524.0`
- block-bound certified count: `5`
- block-bound certification failure count: `0`

Phase 3 standard-fixture validation:

- SciFact+BGE-M3 command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode fixture-jsonl --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/queries.jsonl --docs 500 --query-limit 25 --candidate-ks 20,50,100 --repeats 5 --include-buffered-internal-fusion --include-bound-adaptive-window --include-block-bound-executor --block-size 64 --adaptive-initial-k 10 --adaptive-max-k 400 --adaptive-growth-factor 2.0 --output-detail summary --output /tmp/bm25v_phase3_block_bound_scifact_bge_m3.json`
- SciFact+BGE-M3 block-bound mean latency: `84.0512 ms`
- SciFact+BGE-M3 block-bound mean scored documents: `458.4 / 500.0`
- SciFact+BGE-M3 block-bound certified count: `25`
- SciFact+BGE-M3 block-bound certification failure count: `0`
- GIST1M 5k command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode fixture-jsonl --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/gist1m/queries.jsonl --docs 5000 --query-limit 20 --candidate-ks 20,50,100 --repeats 3 --include-buffered-internal-fusion --include-bound-adaptive-window --include-block-bound-executor --block-size 256 --adaptive-initial-k 10 --adaptive-max-k 400 --adaptive-growth-factor 2.0 --output-detail summary --output /tmp/bm25v_phase3_block_bound_gist1m_5k.json`
- GIST1M 5k block-bound mean latency: `279.3815 ms`
- GIST1M 5k block-bound mean scored documents: `1978.8 / 5000.0`
- GIST1M 5k block-bound certified count: `20`
- GIST1M 5k block-bound certification failure count: `0`
- Additional BEIR+BGE-M3 q10 smoke runs: FiQA scored `468.0 / 500.0`,
  SCIDOCS scored `450.0 / 500.0`, and Quora scored `438.4 / 500.0`;
  each run reported recall `1.0000` and certification failure count `0`.

Phase 3 fixed-normalization block metadata run:

- synthetic command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode synthetic --docs 2000 --query-limit 20 --candidate-ks 20,50,100 --repeats 5 --include-buffered-internal-fusion --include-block-bound-executor --include-fixed-block-bound-executor --include-fixed-internal-fusion --block-size 128 --output-detail summary --output /tmp/bm25v_phase3_fixed_block_bound_2k.json`
- synthetic fixed-contract recall: `1.0000`
- synthetic minmax-oracle recall: `0.9800`
- synthetic fixed block-bound mean latency: `3.4046 ms`
- synthetic fixed block-bound mean scored documents: `528.2 / 984.8`
- synthetic fixed block-bound certification failure count: `0`
- SciFact+BGE-M3 fixed-contract recall: `1.0000`
- SciFact+BGE-M3 minmax-oracle recall: `0.7920`
- SciFact+BGE-M3 mean scored documents: `497.44 / 500.0`
- GIST1M 5k exact-scan vector bound: recall `1.0000`, scored
  `1947.2 / 5000.0`, certification failure count `0`
- GIST1M 5k L2 centroid/radius vector bound: recall `1.0000`, scored
  `5000.0 / 5000.0`, certification failure count `0`
- GIST1M 5k L2 cell vector bound with 8 cells per block: recall `1.0000`,
  scored `5000.0 / 5000.0`, certification failure count `0`

Phase 3 hybrid hIVF field/term layout probes:

- common shape: `32x3x8`, centroid/radius bound, `fused_upper` scheduler,
  recall `1.0000`, certification failure count `0`.
- 500-document BEIR+BGE-M3 cross-dataset runs:

| dataset | layout | mean scored docs | reduction vs vector | mean latency |
| --- | --- | ---: | ---: | ---: |
| FiQA | vector hIVF | `250.0 / 500` | `0.0%` | `15.10 ms` |
| FiQA | term-shard hIVF | `175.3 / 500` | `29.9%` | `11.05 ms` |
| FiQA | static field/term hIVF | `183.5 / 500` | `26.6%` | `12.79 ms` |
| FiQA | query field/term oracle | `201.4 / 500` | `19.4%` | `12.58 ms` |
| Quora | vector hIVF | `330.0 / 500` | `0.0%` | `16.18 ms` |
| Quora | term-shard hIVF | `164.6 / 500` | `50.1%` | `9.34 ms` |
| Quora | static field/term hIVF | `201.0 / 500` | `39.1%` | `11.44 ms` |
| Quora | query field/term oracle | `238.9 / 500` | `27.6%` | `12.11 ms` |
| SciDocs | vector hIVF | `373.6 / 500` | `0.0%` | `22.58 ms` |
| SciDocs | term-shard hIVF | `175.2 / 500` | `53.1%` | `12.35 ms` |
| SciDocs | static field/term hIVF | `217.6 / 500` | `41.7%` | `15.48 ms` |
| SciDocs | query field/term oracle | `150.8 / 500` | `59.6%` | `9.72 ms` |
| SciFact | vector hIVF | `316.8 / 500` | `0.0%` | `20.67 ms` |
| SciFact | term-shard hIVF | `264.6 / 500` | `16.5%` | `18.12 ms` |
| SciFact | static field/term hIVF | `225.6 / 500` | `28.8%` | `16.34 ms` |
| SciFact | query field/term oracle | `171.4 / 500` | `45.9%` | `11.54 ms` |

- SciFact+BGE-M3 5k run:

| layout | mean scored docs | reduction vs vector | mean latency |
| --- | ---: | ---: | ---: |
| vector hIVF | `3366.0 / 5000` | `0.0%` | `215.97 ms` |
| term-shard hIVF | `2611.8 / 5000` | `22.4%` | `175.62 ms` |
| static field/term hIVF | `2992.4 / 5000` | `11.1%` | `194.16 ms` |
| query field/term oracle | `1738.9 / 5000` | `48.3%` | `116.26 ms` |

The static field/term prototype is therefore a useful storage-shaped
prototype, but not a sufficient final layout. The query oracle shows the
remaining headroom; the next credible design should test term-family residuals
or bounded overlapping field/term shards while keeping certification exact.

Term-family residual sweep on SciFact+BGE-M3 5k:

| layout | family buckets | mean scored docs | reduction vs vector | mean latency |
| --- | ---: | ---: | ---: | ---: |
| field/term family hIVF | `16` | `3815.6 / 5000` | `-13.4%` | `240.01 ms` |
| field/term family hIVF | `32` | `3013.2 / 5000` | `10.5%` | `197.13 ms` |
| field/term family hIVF | `64` | `1479.5 / 5000` | `56.0%` | `111.14 ms` |
| field/term family hIVF | `128` | `1206.5 / 5000` | `64.2%` | `102.96 ms` |
| field/term family hIVF | `192` | `4254.6 / 5000` | `-26.4%` | `264.52 ms` |
| field/term family hIVF | `224` | `4796.0 / 5000` | `-42.5%` | `297.30 ms` |

The `128`-bucket run is the first storage-shaped result to beat the
query-field-term oracle on this 5k slice, while still preserving recall
`1.0000` and certification failure count `0`. The non-monotonic sweep matters:
too few buckets leave a loose residual, but too many buckets reduce the
explicit-label budget and merge important labels into weak family buckets.
The next allocator should choose this split from generation statistics instead
of relying on one global constant.

Adaptive term-family residual results:

| dataset | selected family buckets | mean scored docs | mean latency |
| --- | ---: | ---: | ---: |
| SciFact 5k | `128` | `1206.5 / 5000` | `101.38 ms` |
| FiQA 500 | `32` | `271.6 / 500` | `16.28 ms` |
| Quora 500 | `16` | `234.5 / 500` | `12.71 ms` |
| SciDocs 500 | `32` | `270.8 / 500` | `19.99 ms` |
| SciFact 500 | `16` | `263.4 / 500` | `17.96 ms` |

The adaptive heuristic is intentionally simple: reserve at least half the
shard cap for explicit labels, then choose the smallest residual family bucket
count that keeps the largest residual family near `sqrt(document_count)`.
It matches the best fixed 5k family-bucket result and avoids applying that
large fixed bucket count to small slices. It is still only a V1 allocator
probe. The later allocator-v2 section below adds label-value,
query-distribution, and selectivity/tightness terms without freezing page
metadata yet.

Bounded-overlap field/term-family results:

| dataset | layout | mean scored docs | filtered docs before dedup | duplicate docs | mean latency |
| --- | --- | ---: | ---: | ---: | ---: |
| SciFact 5k | adaptive disjoint | `1206.5 / 5000` | `1206.5` | `0.0` | `101.21 ms` |
| SciFact 5k | overlap `2` | `2453.2 / 5000` | `3330.3` | `877.1` | `193.43 ms` |
| SciFact 5k | overlap `3` | `3978.7 / 5000` | `7973.8` | `3995.1` | `290.11 ms` |

Cross-BEIR bounded-overlap check on 500-document slices:

| dataset | adaptive scored docs | overlap `2` scored docs | overlap `2` duplicate docs | adaptive latency | overlap `2` latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| FiQA | `271.6 / 500` | `464.1 / 500` | `302.6` | `16.28 ms` | `26.58 ms` |
| Quora | `234.5 / 500` | `423.6 / 500` | `254.6` | `12.71 ms` | `20.82 ms` |
| SciDocs | `270.8 / 500` | `461.7 / 500` | `325.0` | `19.99 ms` | `29.44 ms` |
| SciFact | `263.4 / 500` | `463.5 / 500` | `337.3` | `17.96 ms` | `30.03 ms` |

All overlap runs preserve recall `1.0000` and certification failure count `0`,
so the mechanism is correctness-safe. The useful negative result is that naive
bounded overlap is not a better product layout yet: it nearly doubles
membership count at overlap `2`, inflates duplicate filtering, and pushes the
scored set close to full-scan behavior on small slices. The next physical
layout work should keep adaptive disjoint field/term-family ownership as the
default and only revisit overlap if membership becomes query-aware or
selective enough to avoid frontier inflation.

Query-aware scheduler and workload-aware allocator probes:

```bash
python3 scripts/benchmark_bm25v_hivf_hybrid.py \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/queries.jsonl \
  --docs 5000 \
  --query-limit 25 \
  --configs 32x3x8 \
  --iterations 2 \
  --hivf-bound-mode centroid_radius \
  --layout-mode workload_adaptive_field_term_family_hivf \
  --query-label-boost 8 \
  --term-shards 256 \
  --source-scheduler-mode fused_upper \
  --repeats 1 \
  --output docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-5k-workload_boost8-current.json
```

SciFact+BGE-M3 5k query-aware results:

| variant | scheduler | mean scored docs | leaves opened | nodes popped | mean latency |
| --- | --- | ---: | ---: | ---: | ---: |
| adaptive allocator | `fused_upper` | `1206.5 / 5000` | `138.3` | `234.3` | `105.53 ms` |
| adaptive allocator | `query_match_first` | `1206.5 / 5000` | `138.3` | `234.3` | `128.09 ms` |
| workload allocator, boost `4` | `fused_upper` | `1204.4 / 5000` | `137.0` | `233.0` | `104.94 ms` |
| workload allocator, boost `8` | `fused_upper` | `1173.5 / 5000` | `135.3` | `232.3` | `101.18 ms` |
| workload allocator, boost `16` | `fused_upper` | `1173.5 / 5000` | `135.3` | `232.3` | `103.41 ms` |

Cross-BEIR 500-document query-aware results:

| dataset | adaptive fused scored docs | workload boost `8` scored docs | adaptive query-match scored docs | adaptive fused latency | workload boost `8` latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| FiQA | `271.6 / 500` | `269.9 / 500` | `272.2 / 500` | `16.40 ms` | `16.77 ms` |
| Quora | `234.5 / 500` | `235.0 / 500` | `240.2 / 500` | `12.53 ms` | `12.33 ms` |
| SciDocs | `270.8 / 500` | `271.2 / 500` | `270.9 / 500` | `17.78 ms` | `17.31 ms` |
| SciFact | `263.4 / 500` | `263.3 / 500` | `263.4 / 500` | `17.58 ms` | `18.42 ms` |

All runs preserve recall `1.0000` and certification failure count `0`.
`query_match_first` is a negative result: it does not tighten the certified
bound and often only adds priority/certification overhead. The workload-aware
allocator is more promising but still small; boost `8` is the best current 5k
point, while cross-BEIR improvements are mixed. Keep it as an optional
generation-build heuristic, not the default product layout.

Allocator-v2 value/query/tightness probe:

```bash
python3 scripts/benchmark_bm25v_hivf_hybrid.py \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/queries.jsonl \
  --docs 5000 \
  --query-limit 25 \
  --configs 32x3x8 \
  --iterations 2 \
  --hivf-bound-mode centroid_radius \
  --layout-mode value_adaptive_field_term_family_hivf \
  --label-value-weight 1 \
  --label-query-weight 4 \
  --label-tightness-weight 2 \
  --term-shards 256 \
  --source-scheduler-mode fused_upper \
  --repeats 1 \
  --output docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-5k-value_v2_q4_t2-current.json
```

SciFact+BGE-M3 5k allocator-v2 sweep:

| variant | mean scored docs | leaves opened | nodes popped | mean latency | recall | certification failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive allocator | `1206.5 / 5000` | `138.3` | `234.3` | `105.93 ms` | `1.0000` | `0` |
| workload allocator, boost `8` | `1173.5 / 5000` | `135.3` | `232.3` | `100.65 ms` | `1.0000` | `0` |
| value allocator, weights `2/8/2` | `1196.8 / 5000` | `137.6` | `233.6` | `105.29 ms` | `1.0000` | `0` |
| value allocator, weights `1/8/1` | `1203.0 / 5000` | `137.6` | `233.6` | `106.67 ms` | `1.0000` | `0` |
| value allocator, weights `1/4/2` | `1163.6 / 5000` | `136.4` | `233.4` | `104.32 ms` | `1.0000` | `0` |
| value allocator, weights `1/8/4` | `1196.9 / 5000` | `137.7` | `233.7` | `102.19 ms` | `1.0000` | `0` |

Larger 50-query SciFact+BGE-M3 check:

| variant | mean scored docs | leaves opened | nodes popped | mean latency | recall | certification failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive allocator | `1208.1 / 5000` | `139.4` | `235.3` | `103.40 ms` | `1.0000` | `0` |
| workload allocator, boost `8` | `1151.9 / 5000` | `135.8` | `233.7` | `100.95 ms` | `1.0000` | `0` |
| value allocator, weights `1/4/2` | `1165.0 / 5000` | `137.9` | `234.8` | `100.31 ms` | `1.0000` | `0` |

Cross-BEIR 500-document value allocator check:

| dataset | mean scored docs | leaves opened | nodes popped | mean latency | recall | certification failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FiQA | `272.5 / 500` | `40.0` | `40.0` | `16.10 ms` | `1.0000` | `0` |
| Quora | `235.2 / 500` | `25.5` | `25.5` | `12.23 ms` | `1.0000` | `0` |
| SciDocs | `273.8 / 500` | `35.9` | `35.9` | `17.78 ms` | `1.0000` | `0` |
| SciFact | `262.2 / 500` | `20.9` | `20.9` | `17.83 ms` | `1.0000` | `0` |

The value allocator adds a stronger metadata model: generation-local label
value, query-distribution label value, and label selectivity/tightness are all
recorded in the layout metadata. It also adds per-query `tree_explain`,
`frontier_upper_bound`, and `topk_threshold` output so regressions can be
debugged at the shard-frontier level. The current result is promising but not
dominant: weights `1/4/2` beat the generation-only adaptive allocator on
SciFact, but workload-aware boost `8` remains slightly better on the 50-query
scored-doc metric. Keep allocator-v2 as the next candidate objective, not as
the default product layout.

Shard-forest segment serialization probe:

```bash
python3 scripts/benchmark_bm25v_shard_forest_segment.py \
  --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/docs.jsonl \
  --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_5k/beir-scifact-bge-m3/queries.jsonl \
  --docs 5000 \
  --query-limit 25 \
  --configs 32x3x8 \
  --iterations 2 \
  --layout-mode adaptive_field_term_family_hivf \
  --repeats 1 \
  --native-repeats 1 \
  --output docs/performance/data/diagnostics/bm25v-shard-forest-segment-scifact-bge-m3-5k-adaptive-current.json
```

The probe writes a `.bm25vseg` generation with a `BM25VF1` shard-forest
metadata trailer. It then validates the segment, reruns the certified Python
hybrid executor, writes benchmark-only query artifacts, and calls the native C
segment reader in `shard_forest_native` mode. `BM25VQP1` carries query-specific
per-node BM25 upper bounds and vector weight. `BM25VQS1` is an exact
score-oracle table that the C traversal accesses only after a leaf is opened.
The immutable segment still carries only query-independent shard labels, row
ranges, nested hIVF metadata, and generation-level layout metadata. Native C
therefore owns the field/term-family frontier traversal and fused-upper stop
certificate, while Python remains the oracle for exact row scoring in this
prototype.

The standalone harness still writes a complete score-oracle table because it
does not have PostgreSQL's scan-time exact scoring callback. The meaningful
step in this phase is narrower and explicit: the query-bound plan no longer
contains all row scores, and C reports score lookups only for opened leaves.

SciFact+BGE-M3 5k shard-forest results:

| variant | Python scored docs | Python latency | native top-k parity | native latency | native score lookups |
| --- | ---: | ---: | ---: | ---: | ---: |
| adaptive allocator | `1206.5 / 5000` | `106.79 ms` | `25 / 25` | `3.21 ms` | `1206.5` |
| workload allocator, boost `8` | `1173.5 / 5000` | `103.06 ms` | `25 / 25` | `3.26 ms` | `1173.5` |

Both variants preserve recall `1.0000`, NDCG `1.0000`, and zero certification
failures in the Python oracle. The native path opens the same average frontier
shape as the Python executor: adaptive opens `234.3` nodes / `138.3` leaves,
and workload boost `8` opens `232.3` nodes / `135.3` leaves. The C lookup
counter now confirms that exact score reads happen at scan-time candidate
boundaries: adaptive performs `1206.5` score lookups per query, and workload
boost `8` performs `1173.5`, matching the scored-document count rather than
the full `5000`-row base.

The `BM25VF1` trailer now also persists generation-level layout metadata.
Adaptive carries a `509B` metadata payload and workload boost `8` carries
`886B`; both are validated by the Python segment reader and by the native C
parser before scan. This records allocator shape without turning allocator
diagnostics into query-time artifacts. The segment inspector can now emit a
stable layout summary with `--layout-only --no-raw-layout`, keeping routine
diagnostics independent from the full allocator JSON shape.
The PostgreSQL diagnostic smoke now also validates `BM25VF1` segments through
`psql_bm25s_bm25v_segment_layout_inspect()` and its `bytea` variant, so DB
tests can inspect shard directories and layout metadata without leaving SQL.
The same inspection rows now validate optional `BM25VL1` lexical-upper
trailers and expose trailer offset, byte size, field-term count, and posting
count. This keeps the PostgreSQL storage/parser path aligned with the Python
segment oracle before the fused executor starts reading lexical upper bounds
from the generation itself.
The index-relation smoke now publishes the same shard-forest layout through
`USING bm25v` and validates it with
`psql_bm25s_bm25v_index_layout_inspect()`. The PostgreSQL segment benchmark
also accepts `--shard-forest-metadata` to record file, `bytea`, and
index-relation `layout_inspect` rows in the JSON artifact without changing the
default benchmark path.
The index-relation L2 scan now consumes the shard records as row-range
scheduling input. On the current 500-row GIST1M fixture smoke, the
PostgreSQL path keeps parity with the file and `bytea` scans, reports
`page-range-shard-layout-block-metadata-scan`, and exposes
`shards_total=2`, `shards_scanned=2`, and
`shard_layout_metadata_bytes=104`. This is still vector-only L2 execution; the
full hybrid shard-forest query-plan and score-table traversal remains in the
native benchmark oracle.

The PostgreSQL path now also has a vector-side shard selector. It parses shard
hIVF root centroid/radius bounds from the immutable `BM25VF1` payload, scans
the most promising shard first, and skips shards whose lower bound cannot beat
the top-k gate. On the 512-row clustered synthetic selector smoke, file and
`bytea` remain full scans over `16384` compressed bytes, while the
index-relation path keeps result parity and reports `shards_scanned=1`,
`shards_skipped=1`, `blocks_scanned=1`, `blocks_skipped=1`, and `8192`
compressed bytes scanned. The smoke is now covered by
`scripts/test_bm25v_postgres_segment_vector_hivf.py`.

The PostgreSQL segment benchmark can also build query-independent vector hIVF
shard forests from real fixtures with `--shard-forest-source vector-hivf`.
This validates the production-shaped path where the immutable generation
stores records in shard/leaf order and the index relation consumes shard
metadata without reading the full segment into backend memory. The current
GIST1M 5k selector run with `32x1x1` top-level shards and `4x2x32` per-shard
hIVF keeps file/`bytea`/index parity, skips `14 / 32` shards, and reads
`9542400` compressed bytes before leaf traversal. After the index-relation
executor reads per-shard leaf ranges, the same shape reads `9480000` compressed
bytes. This is a small but real gain; the larger finding is that vector-only
shard bounds are too loose on real RAG-shaped fixtures. SciFact+BGE-M3 5k keeps
parity but only saves about `1.1%` compressed bytes. The next physical-layout
work should therefore use the existing hybrid source-scheduler and field/term
oracle evidence rather than only tightening vector hIVF bounds.

The PostgreSQL path now has a first field/term-aware shard-forest source as
well: `--shard-forest-source field-term-family-hivf`. It reuses the adaptive
field/term-family layout from the hybrid oracle, serializes one immutable
`BM25VF1` shard directory, and gives each shard its own leaf-contiguous hIVF
tree. File and `bytea` scans intentionally remain full-segment oracles; only
the index-relation path consumes shard and leaf ranges. The first smoke exposed
an important exactness boundary: shard/leaf lower bounds must be adjusted by
the packed-vector reconstruction error before skipping, because the candidate
test is based on `approx - error <= gate`. With that conservative margin in
place, the 500-row SciFact+BGE-M3 smoke reports exact file/`bytea`/index
parity, `64` total shards, `38` scanned shards, `26` skipped shards, and about
`5.9%` compressed-byte savings. The 5k SciFact+BGE-M3 run also preserves
parity, but scans all `256` shards and saves about `1.05%` compressed bytes.
That is useful evidence: the PostgreSQL storage path is now correct and
field/term-aware, but the current static layout is still not strong enough to
declare a production pruning win.

The next PostgreSQL segment diagnostic adds query-label-aware routing and
index-relation shard scheduling to the same field/term-family source. The
workload layout now forces available query labels into explicit shards, caps
per-label routed documents to avoid hot shards, and the index-relation path can
scan matching shard labels before the rest of the vector frontier. On the
current SciFact+BGE-M3 5k sample, this preserves file/`bytea`/index parity,
keeps `10` query labels explicit, routes `317` documents through capped query
label shards, and skips `1 / 256` shards (`1.06%` compressed-byte savings). The
negative part of the result matters: because this prototype still uses pure L2
certificates, lexical labels can improve order but cannot by themselves create
a strong fused stop condition. The next credible storage step is therefore a
fused BM25+vector bound/source scheduler, not more shard-order tuning.

The qbox leaf-scheduler diagnostic reaches the same conclusion from the vector
side. With `--shard-hivf-qbox`, the index-relation upper pass can use
per-leaf quantized-box candidate lower bounds while building the top-k gate.
On the same 5k SciFact+BGE-M3 sample, exact parity still holds, but
`shards_skipped` stays at `1 / 256`, compressed-byte savings stay near `1.06%`,
and index-relation latency increases to about `20ms` because the segment grows
from about `9.58MB` to about `11.70MB`. The qbox path remains useful as a
diagnostic selector-bound implementation, but it should not become the default
layout without a workload where the tighter leaf bound actually skips work.

Cross-BEIR 500-document shard-forest native checks:

| dataset | Python scored docs | Python latency | native top-k parity | native latency | native scored docs |
| --- | ---: | ---: | ---: | ---: | ---: |
| FiQA | `269.9 / 500` | `17.54 ms` | `10 / 10` | `0.24 ms` | `269.9` |
| Quora | `202.6 / 500` | `11.98 ms` | `10 / 10` | `0.29 ms` | `202.6` |
| SciDocs | `270.3 / 500` | `18.22 ms` | `10 / 10` | `0.24 ms` | `270.3` |
| SciFact | `143.1 / 500` | `12.17 ms` | `10 / 10` | `0.37 ms` | `143.1` |

These runs keep the current adaptive disjoint layout as the baseline/default.
The useful change is not a new pruning result; it is that the field/term-family
forest now has a concrete, validated segment representation and a native
frontier executor whose top-k output is checked against the oracle.

Term-family residual cross-checks on 500-document BEIR+BGE-M3 slices:

| dataset | family buckets | mean scored docs | mean latency |
| --- | ---: | ---: | ---: |
| FiQA | `64` | `271.4 / 500` | `16.64 ms` |
| FiQA | `128` | `269.4 / 500` | `16.22 ms` |
| Quora | `64` | `261.2 / 500` | `13.27 ms` |
| Quora | `128` | `269.1 / 500` | `13.72 ms` |
| SciDocs | `64` | `266.8 / 500` | `17.08 ms` |
| SciDocs | `128` | `249.6 / 500` | `15.87 ms` |
| SciFact | `64` | `280.2 / 500` | `18.67 ms` |
| SciFact | `128` | `277.6 / 500` | `19.24 ms` |

These small-slice results are not uniformly better than term-only or static
field/term shards. That is expected: the family allocator is scale-sensitive.
The useful signal is that the same exact-safe mechanism becomes strong at 5k,
where the single residual shard becomes the bottleneck.

Phase 3 block-bound certificate matrix run:

- command: `python3 scripts/benchmark_bm25v_block_bound_matrix.py --docs 5000 --query-limit 5 --output docs/performance/data/diagnostics/bm25v-block-bound-matrix-gist1m-current.json`
- dataset: GIST1M 5k, `960` dimensions, `l2`, `5` queries
- tested block sizes: `64`, `128`, `256`
- tested bound modes: `exact-scan`, `l2-centroid-radius`, `l2-cells`,
  `l2-aabb`, `l2-pivot-ranges`, `l2-subvector-balls`
- all tested modes: recall `1.0000`, worst recall `1.0000`, certification
  failure count `0`
- oracle-only exact-scan bound:
  - block size `64`: skipped `88.9%` of blocks, scored `11.3%` of documents
  - block size `128`: skipped `79.0%` of blocks, scored `21.5%` of documents
  - block size `256`: skipped `62.0%` of blocks, scored `38.4%` of documents
- compact metadata bounds: skipped `0%` of blocks for centroid/radius, cells,
  AABB, pivot ranges, and subvector balls on this high-dimensional GIST slice
- l2-clustered compact metadata bounds: still skipped `0%` of blocks for block
  sizes `128` and `256`, with recall `1.0000` and zero certification failures

Phase 3 IVF/codebook exact cell gate run:

- command: `python3 scripts/benchmark_bm25v_ivf_gate.py --docs 5000 --query-limit 5 --cell-counts 16,32,64,128,256,512 --iterations 2 --output docs/performance/data/diagnostics/bm25v-ivf-gate-gist1m-current.json`
- dataset: GIST1M 5k, `960` dimensions, `l2`, `5` queries
- all tested modes: recall `1.0000`, worst recall `1.0000`, certification
  failure count `0`
- nearest assignment:
  - 128 cells: skipped `56.4%` of cells, scored `97.7%` of documents
  - 256 cells: skipped `54.1%` of cells, scored `95.9%` of documents
  - 512 cells: skipped `61.9%` of cells, scored `90.9%` of documents
- balanced assignment:
  - max cell size stays close to the target capacity
  - pruning mostly disappears because forced balancing makes cell radii loose

Phase 3 hierarchical IVF/codebook exact subtree gate run:

- command: `python3 scripts/benchmark_bm25v_hivf_gate.py --docs 5000 --query-limit 5 --configs 8x3x16,16x3x16,32x2x8,32x3x8 --iterations 1 --output docs/performance/data/diagnostics/bm25v-hivf-gate-gist1m-current.json`
- dataset: GIST1M 5k, `960` dimensions, `l2`, `5` queries
- all tested modes: recall `1.0000`, worst recall `1.0000`, certification
  failure count `0`
- 8x3x16: `145` nodes, `127` leaves, scored `97.5%` of documents
- 16x3x16: `481` nodes, `451` leaves, scored `92.3%` of documents
- 32x2x8: `449` nodes, `435` leaves, scored `91.4%` of documents
- 32x3x8: `1409` nodes, `1365` leaves, scored `77.5%` of documents

Phase 3 hierarchical IVF plus quantized document gate run:

- command: `python3 scripts/benchmark_bm25v_hivf_quantized_gate.py --docs 5000 --query-limit 5 --configs 8x3x16,16x3x16,32x2x8,32x3x8 --iterations 1 --output docs/performance/data/diagnostics/bm25v-hivf-quantized-gate-gist1m-current.json`
- dataset: GIST1M 5k, `960` dimensions, `l2`, `5` queries
- all tested modes: recall `1.0000`, worst recall `1.0000`, certification
  failure count `0`
- 8x3x16: bounded `4874.0 / 5000` documents with quantized codes, exact-reranked `13.0 / 5000`
- 16x3x16: bounded `4613.2 / 5000` documents with quantized codes, exact-reranked `13.0 / 5000`
- 32x2x8: bounded `4568.2 / 5000` documents with quantized codes, exact-reranked `13.0 / 5000`
- 32x3x8: bounded `3873.8 / 5000` documents with quantized codes, exact-reranked `13.0 / 5000`

Phase 3 native scalar-quantized scan over hIVF-opened subsets:

- command: `python3 scripts/benchmark_bm25v_hivf_native_subset.py --docs 5000 --query-limit 5 --configs 32x3x8 --warmup 3 --repeats 10 --output docs/performance/data/diagnostics/bm25v-hivf-native-subset-gist1m-current.json`
- dataset: GIST1M 5k, `960` dimensions, `l2`, `5` queries
- hIVF-opened subset rows per query: `3858`, `4010`, `3288`, `4072`, `4141`
- Python hIVF+quantized exact rerank rows per query: `11`, `15`, `11`, `15`, `13`
- native subset upper-gate candidate rows per query: `13`, `17`, `17`, `20`, `28`
- C scalar path: `6.64ms`, `7.44MB/query`, `19` mean candidates
- C NEON path: `1.45ms`, `7.44MB/query`, `19` mean candidates
- candidate count delta against the Python subset-gate reference: `0`

Phase 3 native hIVF traversal from segment metadata:

- command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --docs 5000 --query-limit 5 --configs 32x3x8 --leaf-contiguous --warmup 3 --repeats 10 --output docs/performance/data/diagnostics/bm25v-hivf-native-segment-gist1m-current.json`
- dataset: GIST1M 5k, `960` dimensions, `l2`, `5` queries
- hIVF-opened rows per query: `3873`, `4029`, `3346`, `4076`, `4147`
- native segment candidate rows per query: `13`, `17`, `17`, `20`, `28`
- C scalar path including traversal: `4.68ms`, `3.74MB/query`, `19` mean candidates
- C NEON path including traversal: `1.97ms`, `3.74MB/query`, `19` mean candidates
- C NEON time split: hIVF traversal/range lower materialization `1.97ms`, candidate compare `0.004ms`, duplicate upper pass `0.00ms`
- candidate count delta against the Python hIVF upper-gate reference: `0`
- opened-row count delta against the Python hIVF upper-gate reference: `0`
- candidate doc-id sum/xor delta against the Python reference: `0`
- baseline comparison against `d7b5ad1`: C NEON mean improved from `2.52ms`
  to `1.97ms` by removing the second compressed-code scan.

Phase 3 native hIVF traversal with a real GIST1M 20k fixture:

- command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/queries.jsonl --docs 20000 --query-limit 5 --configs 32x3x8 --leaf-contiguous --warmup 3 --repeats 10 --output docs/performance/data/diagnostics/bm25v-hivf-native-segment-gist1m-20k-current.json`
- dataset: GIST1M 20k, `960` dimensions, `l2`, `5` queries
- hIVF-opened rows mean: `18431.6 / 20000`
- C scalar path including traversal: `17.05ms`, `17.69MB/query`, `27.8` mean candidates
- C NEON path including traversal: `4.44ms`, `17.69MB/query`, `27.8` mean candidates
- C NEON time split: hIVF traversal/range lower materialization `4.43ms`, candidate compare `0.012ms`, duplicate upper pass `0.00ms`
- candidate count delta against the Python hIVF upper-gate reference: `0`
- opened-row count delta against the Python hIVF upper-gate reference: `0`
- candidate doc-id sum/xor delta against the Python reference: `0`

Phase 3 hIVF selectivity sweep:

- 5k centroid/radius command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --docs 5000 --query-limit 5 --configs 16x3x8,32x3x8,64x3x8,32x4x4,64x4x4 --iterations 2 --leaf-contiguous --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-selectivity-sweep-gist1m-5k-centroid-current.json`
- 5k quantized-box command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --docs 5000 --query-limit 5 --configs 16x3x8,32x3x8,64x3x8,32x4x4,64x4x4 --iterations 2 --leaf-contiguous --hivf-bound-mode quantized_box --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-selectivity-sweep-gist1m-5k-current.json`
- 5k pivot-range command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --docs 5000 --query-limit 5 --configs 16x3x8,32x3x8,64x3x8,32x4x4,64x4x4 --iterations 2 --leaf-contiguous --hivf-bound-mode pivot_range --hivf-pivot-count 16 --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-selectivity-sweep-gist1m-5k-pivot-current.json`
- 20k centroid/radius command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/queries.jsonl --docs 20000 --query-limit 5 --configs 32x3x8,64x3x8,128x3x4,256x3x4 --iterations 2 --leaf-contiguous --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-selectivity-sweep-gist1m-20k-current.json`
- 20k quantized-box command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/queries.jsonl --docs 20000 --query-limit 5 --configs 32x3x8,32x4x4 --iterations 2 --leaf-contiguous --hivf-bound-mode quantized_box --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-selectivity-sweep-gist1m-20k-qbox-current.json`
- 20k pivot-range command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/queries.jsonl --docs 20000 --query-limit 5 --configs 32x3x8,64x3x8,32x4x4 --iterations 2 --leaf-contiguous --hivf-bound-mode pivot_range --hivf-pivot-count 16 --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-selectivity-sweep-gist1m-20k-pivot-current.json`
- 20k pivot-count ablation command shape: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist20k/gist1m/queries.jsonl --docs 20000 --query-limit 5 --configs 32x3x8 --iterations 2 --leaf-contiguous --hivf-bound-mode pivot_range --hivf-pivot-count <4|8|16|32> --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-pivot-count-gist1m-20k-p<count>-current.json`
- 5k centroid/radius best latency among this sweep: `16x3x8`, `1.32ms`, `4534.0 / 5000` opened rows.
- 5k quantized-box best selectivity among this sweep: `32x4x4`, `4.07ms`, `3100.0 / 5000` opened rows.
- 5k pivot-range best latency among this sweep: `16x3x8`, `1.28ms`, `4452.8 / 5000` opened rows.
- 20k centroid/radius best latency among this sweep: `32x3x8`, `5.03ms`, `17866.6 / 20000` opened rows.
- 20k centroid/radius best selectivity among this sweep: `64x3x8`, `7.52ms`, `15258.6 / 20000` opened rows.
- 20k quantized-box best selectivity among this sweep: `32x4x4`, `13.36ms`, `13211.8 / 20000` opened rows.
- 20k pivot-range best latency among this sweep: `32x3x8`, `4.72ms`, `17117.6 / 20000` opened rows.
- 20k pivot-count ablation on `32x3x8`: 4 pivots `4.77ms` / `17180.4` rows, 8 pivots `4.71ms` / `17146.2` rows, 16 pivots `4.83ms` / `17117.6` rows, 32 pivots `4.83ms` / `17063.0` rows.
- all sweep rows preserved zero candidate-count, opened-row, and doc-id checksum deltas against the Python reference.
- conclusion: `quantized_box` is exact-safe and useful as a diagnostic bound, but not yet a production default because high-dimensional box evaluation costs more than the saved compressed-code rows on GIST1M.
- conclusion: `pivot_range` is exact-safe and currently the strongest
  selectivity candidate from this pass. It improves 20k `32x3x8` latency
  slightly versus centroid/radius and is much cheaper than quantized boxes, but
  the deeper tree shapes still show traversal overhead. The current best
  engineering default candidate is 8 pivots for `32x3x8`, pending larger
  fixture and hybrid-workload validation.

Phase 3 larger hIVF vector-only scaling:

- 50k scale centroid command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist50k/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist50k/gist1m/queries.jsonl --docs 50000 --query-limit 5 --configs 32x3x8 --iterations 2 --leaf-contiguous --hivf-bound-mode centroid_radius --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-scale-gist1m-50k-centroid-current.json`
- 50k scale pivot command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist50k/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist50k/gist1m/queries.jsonl --docs 50000 --query-limit 5 --configs 32x3x8 --iterations 2 --leaf-contiguous --hivf-bound-mode pivot_range --hivf-pivot-count 8 --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-scale-gist1m-50k-pivot8-current.json`
- 100k scale centroid command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist100k/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist100k/gist1m/queries.jsonl --docs 100000 --query-limit 5 --configs 32x3x8 --iterations 2 --leaf-contiguous --hivf-bound-mode centroid_radius --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-scale-gist1m-100k-centroid-current.json`
- 100k scale pivot command: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist100k/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist100k/gist1m/queries.jsonl --docs 100000 --query-limit 5 --configs 32x3x8 --iterations 2 --leaf-contiguous --hivf-bound-mode pivot_range --hivf-pivot-count 8 --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-scale-gist1m-100k-pivot8-current.json`
- 50k result: centroid `11.00ms` / `45717.0` opened rows; pivot8 `10.59ms` / `44091.8` opened rows.
- 100k result: centroid `19.13ms` / `94286.0` opened rows; pivot8 `18.12ms` / `90570.0` opened rows.
- all larger scale rows preserved zero candidate-count, opened-row, and doc-id checksum deltas against the Python reference.

Phase 3 50k hIVF shape sweep:

- command shape: `python3 scripts/benchmark_bm25v_hivf_native_segment.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist50k/gist1m/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard_gist50k/gist1m/queries.jsonl --docs 50000 --query-limit 5 --configs 32x3x8,64x3x8,128x3x8,64x4x4 --iterations 2 --leaf-contiguous --hivf-bound-mode <centroid_radius|pivot_range> --hivf-pivot-count 8 --warmup 2 --repeats 5 --output docs/performance/data/diagnostics/bm25v-hivf-shape-sweep-gist1m-50k-<mode>-current.json`
- centroid/radius: `32x3x8` is fastest at `11.06ms` / `45717.0` rows; `64x4x4` is most selective at `18.82ms` / `36967.0` rows.
- pivot-range: `32x3x8` is fastest at `10.49ms` / `44091.8` rows; `128x3x8` is most selective at `18.97ms` / `35256.8` rows.
- conclusion: stronger shapes reduce opened rows but lose on latency. The current native scheduler is traversal-overhead sensitive; `pivot_range` helps within the same shape, but deeper/wider hIVF is not the next default.

Phase 3 hybrid hIVF probe:

- block pivot command: `python3 scripts/benchmark_bm25v_oracle.py --dataset-mode fixture-jsonl --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/queries.jsonl --docs 500 --query-limit 25 --candidate-ks 20,50,100 --repeats 3 --include-fixed-block-bound-executor --block-size 64 --block-vector-bound-mode l2-pivot-ranges --block-vector-pivot-count 8 --vector-metric l2 --output-detail summary --output docs/performance/data/diagnostics/bm25v-hybrid-block-pivot-scifact-bge-m3-current.json`
- hIVF hybrid command shape: `python3 scripts/benchmark_bm25v_hivf_hybrid.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/queries.jsonl --docs 500 --query-limit 25 --configs 16x3x8,32x3x8 --iterations 2 --hivf-bound-mode <centroid_radius|pivot_range> --hivf-pivot-count 8 --repeats 3 --output docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-<mode>-current.json`
- block-level `l2-pivot-ranges` scored all `500 / 500` docs and did not prune, although it remained exact against the fixed oracle.
- hIVF hybrid centroid/radius `16x3x8`: `19.49ms`, scored `290.6 / 500` docs, recall `1.0`, zero certification failures.
- hIVF hybrid pivot-range `16x3x8`: `19.96ms`, scored the same `290.6 / 500` docs, recall `1.0`, zero certification failures.
- hIVF hybrid centroid/radius `32x3x8`: `20.43ms`, scored `316.8 / 500` docs, recall `1.0`, zero certification failures.
- hIVF hybrid pivot-range `32x3x8`: `20.83ms`, scored the same `316.8 / 500` docs, recall `1.0`, zero certification failures.
- conclusion: node-level hybrid bounds are useful, but this workload does not show a pivot-specific win. BM25 term-upper looseness dominates enough that the stronger vector bound does not change traversal decisions. Hybrid RAG needs better lexical/field-aware node layout or a fused source scheduler, not only stronger vector geometry.

Phase 3 hybrid term-sharded hIVF probe:

- command shape: `python3 scripts/benchmark_bm25v_hivf_hybrid.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-scifact-bge-m3/queries.jsonl --docs 500 --query-limit 25 --configs <16x3x8|32x3x8> --iterations 2 --layout-mode term_shard_hivf --term-shards <64|128|256|512> --hivf-bound-mode <centroid_radius|pivot_range> --hivf-pivot-count 8 --repeats 3 --output docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-term-shard<...>-current.json`
- implementation shape: each document gets one primary lexical term selected by maximum field IDF, the benchmark builds one hIVF tree per retained primary-term shard, and traversal pushes all shard roots into one fused upper-bound frontier. This is a scheduler/layout probe, not a final storage format.
- term-shard `64`, centroid/radius, `16x3x8`: `24.08ms`, scored `378.0 / 500` docs, recall `1.0`, zero certification failures.
- term-shard `128`, centroid/radius, `16x3x8`: `23.65ms`, scored `361.5 / 500` docs, recall `1.0`, zero certification failures.
- term-shard `256`, centroid/radius, `16x3x8`: `19.22ms`, scored `281.9 / 500` docs, recall `1.0`, zero certification failures.
- term-shard `256`, centroid/radius, `32x3x8`: `19.24ms`, scored `264.6 / 500` docs, recall `1.0`, zero certification failures.
- term-shard `256`, pivot-range, `32x3x8`: `20.40ms`, scored the same `264.6 / 500` docs, recall `1.0`, zero certification failures.
- term-shard `512`, centroid/radius, `16x3x8`: `19.16ms`, scored `281.9 / 500` docs, recall `1.0`, zero certification failures. This produced the same effective `223` trees as the `256` cap on the current 500-doc fixture.
- conclusion: the direction is right only when the residual shard is small enough. Coarse term sharding regresses because the residual shard still carries broad lexical upper bounds; fine term sharding makes lexical layout participate in the fused frontier and beats the prior vector-only `32x3x8` run (`316.8 / 500` docs at `20.43ms`). `pivot_range` still does not change traversal on this hybrid workload, so the next useful work is a better field/term-aware physical layout and source scheduler rather than more hIVF vector-bound tuning.

Phase 3 hybrid source-scheduler and field/query-term layout matrix:

- matrix command shape: `python3 scripts/benchmark_bm25v_hivf_hybrid.py --fixture-docs /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-<dataset>-bge-m3/docs.jsonl --fixture-queries /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_standard/beir-<dataset>-bge-m3/queries.jsonl --docs 500 --query-limit 25 --configs 32x3x8 --iterations 2 --layout-mode <vector_hivf|term_shard_hivf|query_field_term_hivf> --term-shards 256 --hivf-bound-mode centroid_radius --source-scheduler-mode fused_upper --repeats 3 --output docs/performance/data/diagnostics/bm25v-hivf-hybrid-cross-beir-<dataset>-<layout>-current.json`
- scheduler semantics: `fused_upper`, `lexical_first`, and `vector_first` only change expansion priority. Certification still compares the current top-k threshold to the maximum true fused upper bound across the whole frontier.
- SciFact scheduler result: on `query_field_term_hivf`, `fused_upper` is best at `12.05ms` / `171.4` scored docs for `32x3x8`; `lexical_first` regresses to `17.07ms` / `249.1` scored docs, and `vector_first` regresses to `25.84ms` / `388.8` scored docs. The source scheduler should therefore remain fused-bound ordered until a more explicit two-source expansion algorithm exists.
- cross-BEIR result, FiQA: vector baseline `15.10ms` / `250.0` docs; term-shard `11.05ms` / `175.3` docs; query-field-term `12.58ms` / `201.4` docs. Recall remained `1.0`, zero certification failures.
- cross-BEIR result, Quora: vector baseline `16.18ms` / `330.0` docs; term-shard `9.34ms` / `164.6` docs; query-field-term `12.11ms` / `238.9` docs. Recall remained `1.0`, zero certification failures.
- cross-BEIR result, SciDocs: vector baseline `22.58ms` / `373.6` docs; term-shard `12.35ms` / `175.2` docs; query-field-term `9.72ms` / `150.8` docs. Recall remained `1.0`, zero certification failures.
- cross-BEIR result, SciFact: vector baseline `20.67ms` / `316.8` docs; term-shard `18.12ms` / `264.6` docs; query-field-term `11.54ms` / `171.4` docs. Recall remained `1.0`, zero certification failures.
- caveat: all four current BEIR+BGE-M3 standard fixtures contain only `500` docs and `25` queries. Query-field-term layout also rebuilds a per-query forest in the harness; its layout build cost is measured separately at roughly `90-100ms` on these slices and is excluded from `query_ms`. Treat it as an oracle target for static field/term shard-directory design, not a product implementation.

Phase 3 hIVF large-fixture guard:

- command: `python3 scripts/test_bm25v_hivf_large_guard.py`
- datasets: real GIST1M 20k and 50k fixtures, `960` dimensions, `l2`, `3` queries per scale
- 20k guard: `32x3x8`, C NEON `4.25ms`, `18146.3 / 20000` opened rows, `24.3` mean candidates
- 50k guard: `32x3x8`, C NEON `9.58ms`, `46531.0 / 50000` opened rows, `38.0` mean candidates
- both guards preserved zero candidate-count, opened-row, and doc-id checksum deltas.

Phase 3 product-quantized exact document gate run:

- command: `python3 scripts/benchmark_bm25v_pq_gate.py --docs 5000 --query-limit 5 --subvector-counts 16,32,64 --centroids 256 --iterations 3 --output docs/performance/data/diagnostics/bm25v-pq-gate-gist1m-current.json`
- dataset: GIST1M 5k, `960` dimensions, `l2`, `5` queries
- all tested modes: recall `1.0000`, worst recall `1.0000`, certification
  failure count `0`
- 16 subvectors: `80` compressed bytes/record, scans `0.76MB/query`, exact-reranks `4849.0 / 5000`
- 32 subvectors: `160` compressed bytes/record, scans `1.53MB/query`, exact-reranks `4711.8 / 5000`
- 64 subvectors: `320` compressed bytes/record, scans `3.05MB/query`, exact-reranks `4467.2 / 5000`

Interpretation:

- The internal-fusion prototype proves the exact top-k contract without fixed
  candidate-window misses.
- The current prototype is intentionally two-pass because exact minmax score
  fusion needs global raw-score ranges before final score comparison.
- This is slower than the one-pass materializing exact oracle at this size.
  The result is useful because it exposes the next design constraint: Phase 1
  needs either a C implementation that makes the two passes cheap, or a
  normalization mode that does not require global minmax before streaming
  top-k can be profitable.
- The one-pass fixed-normalization variant confirms the other side of the
  tradeoff: it recovers one-pass latency, but it changes ranking semantics
  enough to miss the minmax exact top-k on most FiQA queries. It is not a
  default exact mode.
- The buffered exact variant is the best current Phase 1 shape: it keeps the
  minmax exact contract, avoids rescoring documents, and returns to roughly
  materializing-oracle latency. The cost is a per-query raw-score buffer over
  every filtered row. The oracle now reports that workspace explicitly so the
  C prototype can set a bounded per-query memory contract before it exposes a
  SQL or index API.
- The adaptive-window prototype is intentionally oracle-guided. It is not the
  production Phase 2 algorithm, but it quantifies how far a fixed window must
  expand before the exact fused top-k is recovered.
- The stable-top-k adaptive prototype does not inspect the oracle. On this
  synthetic fixture it also recovers exact top-k, but it uses a larger final
  candidate window. That overhead is useful: it is the first measurable price
  of removing oracle knowledge before certified bounds exist.
- The source-frontier-bound adaptive prototype is the first certified stopping
  shape in the harness. It also avoids oracle knowledge and stops only when the
  next unseen source scores cannot beat the current top-k threshold. The
  prototype now builds per-query frontier state once, so expansion reads
  reusable BM25/vector rankings and ranges instead of repeatedly sorting them.
- Certified stopping is now tracked separately from recall. A certified result
  with any oracle miss is reported as a certification failure and treated as a
  correctness bug.
- The 2k-doc completion check shows the intended Phase 2 shape: a certified
  frontier-bound executor can recover exact top-k while scoring materially
  fewer candidates than the buffered exact full-frontier path on this fixture.
- The Phase 3 block-bound executor is the first segment-shaped certificate in
  the harness. It preserves exact quality and zero certification failures while
  scoring about half of the filtered rows on the 2k synthetic fixture. The
  Python prototype is slower than buffered exact fusion because it builds block
  metadata at query time; this result should be treated as a correctness and
  executor-shape milestone, not a production speed claim. Full-detail output
  includes scored/skipped block ids and block upper bounds so the certificate
  decision can be inspected per query.
- The standard fixtures preserve the zero-false-prune result. The 500-document
  BEIR+BGE-M3 slices prune only lightly at this small size. GIST1M vector-only
  prunes more aggressively, reducing exact rerank rows to about 40% of the
  filtered set. These runs are still Python-bound and should not be used as
  final latency estimates for a physical index.
- The fixed-normalization block metadata executor proves a no-global-minmax
  certificate path. It is exact relative to the fixed-normalization oracle, but
  it is not equivalent to the minmax oracle on all hybrid workloads. This keeps
  fixed normalization in the experimental/alternate-contract lane rather than
  making it the default ranking contract.
- The coarse L2 vector metadata variants are safe but too loose on GIST:
  centroid/radius, AABB, pivot ranges, subvector balls, and naive per-block
  cells all certify only after scoring every row at useful block sizes. A
  production vector layer should not rely on coarse block geometry as the
  primary certificate source.
- The block-bound matrix makes that conclusion explicit across block sizes:
  compact block metadata preserves correctness but produces no GIST pruning.
  The oracle-only exact-scan result shows there is real locality to exploit if
  the certificate is tight enough; the next physical direction should be a
  stronger codebook/partition certificate instead of more coarse AABB-style
  summaries. Explicit `l2-clustered` grouping does not change that conclusion
  for the current compact metadata bounds.
- The IVF/codebook cell gate is a better design direction than page-shaped
  block summaries, but the first single-layer centroid/radius version is still
  too loose. Nearest assignment gives some cell pruning but leaves giant cells;
  balanced assignment fixes size skew at the cost of much larger radii. The
  next credible variant should keep nearest-cell geometric tightness while
  adding residual/PQ-style within-cell bounds, or use a multi-level codebook
  where large cells can be refined without forcing global capacity balance.
- The hierarchical IVF run confirms that multi-level codebooks help, but also
  quantifies their limit: a 32-way, 3-level tree still exact-reranks about
  `77.5%` of GIST1M 5k rows. This is meaningful progress over flat cells, but
  not enough for a million-scale production path by itself. The next design
  checkpoint should combine hierarchical scheduling with compressed residual
  bounds so skipped subtrees reduce code scanning and scanned subtrees still
  avoid full-vector rerank.
- The hierarchical IVF plus quantized document gate is the strongest current
  shape. The tree reduces compressed-code bound work from `5000` rows to about
  `3874` rows on the best 32x3x8 run, while the scalar-quantized lower bound
  keeps full-vector exact rerank at about `13` rows. The Python latency is not
  a production estimate because doc bounds are still interpreted in Python; the
  production implication is the separation of costs: subtree pruning reduces
  compressed scan bytes, and quantized doc gates reduce full-vector reads.
- The native subset benchmark validates the same split in a production-shaped
  microbenchmark. Python still performs hIVF traversal, but the expensive
  scalar-quantized gate over opened rows is executed by the existing C segment
  scanner with an optional subset file. This proves the hot compressed-code
  pass can run at native speed over only hIVF-opened rows while preserving the
  exact/certified reference.
- The native segment benchmark closes that immediate layout gap: hIVF metadata
  is serialized into the same binary segment, and the C scanner performs node
  traversal itself. The current V1 implementation now reuses executor
  workspace, avoids the duplicate upper pass after hIVF traversal, stores
  leaf-contiguous row ranges instead of materialized row ids, records
  hIVF/upper/lower timing telemetry, and verifies candidate doc-id checksums
  against the Python reference. It is still a pre-AM executor, but it proves
  that hIVF scheduling no longer depends on a Python-generated subset file or
  a second compressed-code scan.
- Product quantization is attractive for storage, but the first exact-gate
  result is not strong enough. Per-subvector centroid code plus one residual
  norm is safe, but the lower bound is too loose: it keeps recall exact only by
  reranking almost every full vector. For exact V1 retrieval, scalar
  per-dimension quantization remains the stronger bound. PQ can return later as
  an approximate ANN layer or with more detailed residual bounds.
- Scalar quantization plus per-vector reconstruction-error bounds is the first
  useful Phase 3 vector-bound candidate. On GIST1M 5k with 256 levels it
  preserved exact fixed-vector top-k with zero certification failures while
  reducing exact full-vector reranks to `13 / 5000` on average. On the GIST1M
  20k slice it kept zero certification failures and reduced exact reranks to
  `15.8 / 20000` on average. Python latency is still dominated by scanning
  compressed bounds; the production implication is lower memory bandwidth and
  a very small full-vector rerank set, not a direct Python speed claim.
- The lower-bound sorted quantized executor is the tight oracle prototype, not
  the preferred production shape. The upper-bound gate executor avoids sorting
  all lower bounds: it scans compressed codes once for the k-th safe upper
  bound, scans them again for lower-bound candidates, and exact-reranks only
  that bounded set. On GIST1M 5k it exact-reranked `19 / 5000` rows on average;
  on GIST1M 20k it exact-reranked `27.8 / 20000` rows on average. Both runs had
  zero certification failures.
- The packed-code upper-gate executor uses actual byte codes in the harness
  instead of reconstructed float tuples. It preserves the same candidate counts
  and zero-failure certificate as the reconstructed upper-gate path. On GIST1M
  5k it scanned about `9.6MB` of compressed codes per query and reranked about
  `73KB` of full-vector payload; on GIST1M 20k it scanned about `38.4MB` of
  compressed codes and reranked about `107KB`. The Python version is slower
  because it iterates bytes and dimensions in Python, but the telemetry is the
  right physical target for a C/SIMD scan.
- The native packed-code scan microbenchmark now validates the physical target
  separately from the Python oracle. On the local Apple Silicon development
  host, the 20k x 960 two-pass scan now runs across all five loaded GIST1M
  queries from one serialized segment. It reports about `32.89ms` scalar C and
  `6.01ms` NEON per query for `38.4MB` of compressed-code scan bytes. The
  fixture returns about `27.8` exact-rerank candidates, or about `106.8KB` of
  full-vector payload per query, and the native/Python candidate-count delta is
  `0` for every query. This validates scan throughput shape only; it is not
  PostgreSQL AM latency.
- The first Phase 4 generation executor models a selected immutable base
  generation plus an exact delta tail. The base path uses the packed
  quantized upper-gate certificate; delta records are exact-reranked and merged
  with the certified base top-k. On GIST1M 5k with 32 delta records it preserved
  exact vector top-k with zero certification failures while reranking `51`
  full vectors on average. On GIST1M 20k with 128 delta records it preserved
  exact vector top-k with zero certification failures while scanning about
  `38.15MB` of compressed base codes and reranking `155.8` full vectors on
  average. This is the first executable shape for eventual freshness without
  weakening ranking correctness inside the selected generation.
- Phase 4 V1 compaction folds the selected generation's searchable base rows
  and exact delta tail into a new immutable packed-code base. The 20k GIST1M
  run rebuilt a clean 20k-row generation in about `6.72s` in the Python oracle,
  advanced the generation id from `1` to `2`, and left the new generation with
  zero delta records. The separate generation-store harness now models the
  crash-atomic publish boundary: a segment file is written and validated first,
  then the manifest is atomically replaced. Crashes before manifest replacement
  recover to the old active generation and remove uncommitted files. The
  recorded diagnostic artifact covers normal replacement plus crashes after
  segment temp write, after segment publish, and after manifest temp write;
  all scenarios report `ok=true`.
- The V1 binary storage contract now has an executable file-backed check. The
  segment format uses a fixed 128-byte little-endian header, followed by
  `mins`, `steps`, `errors`, `doc_ids`, and packed byte `codes` arrays. On
  GIST1M 20k, the serialized compacted segment is about `19.45MB`; the C
  scanner matches the Python exact-rerank candidate count with max absolute
  delta `0` across five loaded queries, and the NEON path scans
  `38.4MB/query` in about `6.01ms`. This is the first
  storage-contract result that reads real serialized segment bytes rather than
  synthetic in-memory arrays. The Python side of the segment contract now
  lives in `scripts/bm25v_segment_format.py` instead of being embedded inside
  the benchmark runner. Its validator rejects non-canonical V1 offsets, so
  later PostgreSQL storage work can reuse the same strict header/layout
  validation path. The benchmark can also keep the generated segment with
  `--segment-output`, and `scripts/inspect_bm25v_segment.py` can inspect that
  file without rerunning the benchmark.
- The first PostgreSQL-facing diagnostic SQL prototype is implemented without
  touching the existing BM25 index AM hot path. The extension exposes
  superuser-only `psql_bm25s_bm25v_segment_inspect(...)`,
  `psql_bm25s_bm25v_segment_query_l2(...)`, and
  `psql_bm25s_bm25v_segment_query_l2_explain(...)` over an external
  `.bm25vseg` file. The same parser/scanner is now exposed through
  `psql_bm25s_bm25v_segment_inspect_bytes(...)`,
  `psql_bm25s_bm25v_segment_query_l2_bytes(...)`, and
  `psql_bm25s_bm25v_segment_query_l2_explain_bytes(...)` for
  PostgreSQL-owned `bytea` segment payloads.
  `scripts/test_bm25v_postgres_diagnostic.py` creates an isolated local
  PostgreSQL database, installs the extension, generates a temporary segment,
  verifies SQL output against a Python reader over the same segment, and checks
  that a rolled-back generation row stays invisible.
  `scripts/test_bm25v_postgres_generation_mvcc.py` validates the
  persistent-table publish shape: uncommitted replacement stays invisible,
  old repeatable-read readers keep the old generation, committed readers see
  the new generation, and rollback or connection-drop publish attempts preserve
  the previous active generation.
  `scripts/test_bm25v_postgres_generation_crash.py` runs the same table shape
  in a temporary PostgreSQL cluster and verifies immediate stop/restart
  behavior: committed generations survive, while an in-flight replacement is
  rolled back to the previous active generation.
- The first index-relation storage prototype is implemented as the
  experimental `bm25v` access method. `CREATE INDEX ... USING bm25v(segment)`
  creates a PostgreSQL-owned index relation with a BM25v metapage, and
  `psql_bm25s_bm25v_index_publish(...)` writes immutable payload pages plus a
  transaction-id-gated generation directory. Readers use
  `psql_bm25s_bm25v_index_query_l2(...)` to scan the latest committed
  generation, or fall back to the previous committed generation when the
  active directory belongs to an in-flight or aborted publish.
  `psql_bm25s_bm25v_index_compact(...)` rewrites the visible generation into a
  new relfilenode, dropping older/unreachable pages at commit while preserving
  rollback semantics. The `scripts/test_bm25v_postgres_index_relation.py` and
  `scripts/test_bm25v_postgres_index_relation_crash.py` smoke tests validate
  query parity, rollback, connection-drop rollback, committed publish,
  committed and rolled-back compaction, VACUUM safety, and immediate crash
  recovery.
- V1 segment block metadata is implemented in the canonical 128-byte header
  using previously reserved fields, with compact block summaries appended after
  packed codes. The index-relation scanner uses the metadata for conservative
  block skipping and exposes `blocks_total`, `blocks_scanned`,
  `blocks_skipped`, and `block_size` in explain output. External file and
  `bytea` scans remain full-segment diagnostic oracles. The index-relation
  smoke includes a deterministic two-block fixture that must match the `bytea`
  full scan while scanning one block and skipping one block.
- The repeatable SQL/native/Python parity benchmark is now recorded in
  `docs/performance/data/diagnostics/bm25v-postgres-segment-current.json`.
  The current 4096-row, 64-dim V1 run reports `success=true`: Python, native
  C, SQL file, SQL `bytea`, and SQL index-relation paths all return `25`
  candidates; SQL file averages about `0.70ms`, SQL `bytea` about `0.65ms`,
  SQL index-relation about `0.56ms`, native scalar about `0.26ms`, and native
  NEON about `0.13ms`. The synthetic distribution scans all 16 blocks, so this
  artifact is a no-regression parity check rather than a pruning-speed claim.
- A pruning-focused positive-control benchmark is recorded in
  `docs/performance/data/diagnostics/bm25v-postgres-block-pruning-current.json`.
  The current 4096-row, 64-dim clustered synthetic run reports `success=true`:
  file and `bytea` remain full-segment scans over `524288` compressed bytes,
  while the index-relation path scans one block, skips fifteen blocks, scans
  `32768` compressed bytes, and averages about `0.25ms`. This proves the
  block-pruning path and telemetry under a deliberately clustered layout; it
  should not be treated as a real-corpus skip-rate claim.
- The fixture-backed PostgreSQL parity benchmark is recorded in
  `docs/performance/data/diagnostics/bm25v-postgres-segment-gist1m-current.json`.
  The current GIST1M 5000-row, 960-dim run reports `success=true`: Python,
  native C, SQL file, SQL `bytea`, and SQL index-relation paths all return
  `13` candidates; SQL file averages about `11.73ms`, SQL `bytea` about
  `10.77ms`, SQL index-relation about `10.64ms`, native scalar about `8.40ms`,
  and native NEON about `1.47ms`. The index-relation path reports 20/20 blocks
  scanned and zero blocks skipped on this sequential GIST slice, so current
  block metadata is correct but not sufficient for real pruning without a
  better block ordering or partitioning strategy.
- Two first physical-ordering probes are recorded in
  `docs/performance/data/diagnostics/bm25v-postgres-segment-gist1m-clustered-current.json`
  and
  `docs/performance/data/diagnostics/bm25v-postgres-segment-gist1m-clustered-block64-current.json`.
  Both use the existing oracle `l2-clustered` partition prototype before
  segment serialization. Both preserve exact parity, but both still skip zero
  blocks. The 64-record block run scans 79/79 blocks and increases segment
  size to about `5.02MB`, so smaller AABB blocks add overhead without useful
  pruning on this high-dimensional GIST slice.
- The current scalar-level sweep shows the storage/precision tradeoff. On the
  GIST1M 20k slice, all tested levels preserved exact vector top-k with zero
  certification failures, but lower levels widened the exact-rerank frontier:
  32 levels use about `600B` per 960-dimensional row in a theoretical
  bit-packed segment and rerank about `2544.0` rows; 64 levels use about
  `720B` and rerank about `363.2`; 128 levels use about `840B` and rerank
  about `69.4`; 256 levels use about `960B` and rerank about `27.8`.
  Because the current V1 segment is byte-coded, all four levels still occupy
  about `19.45MB` for the same 20k x 960 segment. Lower levels therefore are
  future bit-packing/PQ capacity experiments, while 256-level scalar
  quantization remains the first PostgreSQL storage-prototype baseline.

## Current Limitations

- The BEIR mode uses deterministic pseudo-vectors generated from text hashes.
  It is useful for oracle mechanics, not for external semantic-quality claims.
- PostgreSQL comparison and branch-versus-`main` runners now exist separately.
- Certified pruning exists in the source-frontier and block-bound oracle
  prototypes. Candidate-window miss detection remains approximate-mode
  analysis for fixed-window baselines.
- The first internal-fusion prototype is exact but not yet faster than the
  materializing oracle because current minmax fusion requires two exact passes.
- The buffered exact prototype restores one scoring pass by storing raw scores
  before final minmax normalization and streaming heap selection. It now also
  records raw-buffer, top-k heap, and total estimated workspace bytes.
- The first fixed-normalization prototype is one-pass but approximate relative
  to the current minmax exact oracle.
- The adaptive-window prototype depends on the exact oracle for its stop
  condition; real Phase 2 still needs internal frontier state and safe bounds.
- The stable-top-k prototype is a heuristic, not a proof. It can be evaluated
  against the oracle, but it must not be described as certified pruning.
- The source-frontier-bound prototype uses global score ranges from the harness.
  A production executor needs segment/block-maintained ranges or another safe
  normalization contract before it can claim the same certificate cheaply.
- The block-bound executor also uses query-global normalization ranges from the
  harness. The first production-shaped index-relation path now has
  segment-local block summaries for vector L2 pruning, but hybrid BM25/vector
  block certificates still need generation, segment, or block-maintained safe
  score ranges before they can replace the oracle-only block-bound executor.
- The fixed-normalization metadata executor removes the global minmax range
  dependency, but its ranking contract can differ from minmax. Coarse block
  geometry remains too loose for production vector pruning; quantized
  reconstruction-error bounds are the first credible alternative.
- Current smoke coverage checks source-frontier-bound, block-bound, quantized
  vector-bound, and generation packed-gate certification. Larger standard
  datasets are still needed before treating Phase 2 through Phase 4 behavior as
  broadly characterized.

## Next Step

The oracle harness now has these useful tracks:

- minmax block-bound execution, which preserves the current exact ranking
  contract but still depends on query-global ranges;
- fixed-normalization block metadata execution, which removes the global range
  dependency but has a distinct ranking contract;
- quantized vector-bound execution, which uses compressed L2 vectors plus
  reconstruction-error bounds to certify exact vector top-k with very few
  full-vector reranks;
- quantized upper-gate execution, which is the current production-shaped
  vector-only executor candidate because it avoids sorting all lower bounds.
- packed quantized upper-gate execution, which is the current storage-layout
  candidate because it validates the same certificate using byte-coded vectors.
- generation packed quantized upper-gate execution, which is the current Phase
  4 freshness model: immutable base generation, exact delta tail, and certified
  generation-local top-k.

Phase 4 V1 is now complete at the oracle/harness level and has a first C-level
storage contract: immutable packed-code base generation, exact delta tail,
tombstones, compaction into a new clean generation, binary segment layout, and
file-backed native scan telemetry. The scalar-level sweep closes the immediate
pre-storage gate: 256-level scalar byte codes are good enough for the first
PostgreSQL storage prototype. Lower scalar levels, bit-packing, and product
quantization remain capacity optimizations, not blockers.

The narrow storage prototype stage is now complete at the harness level:

- one canonical 256-level scalar byte segment format;
- reusable Python header/layout writer and strict validator;
- file-backed native scanner;
- native hIVF metadata traversal with leaf-contiguous range execution;
- all-query native/Python candidate-count, opened-row, and doc-id checks;
- preserved `.bm25vseg` output for inspection;
- standalone segment inspector;
- crash-atomic manifest publish/recovery model;
- scalar-level storage tradeoff sweep;
- PostgreSQL external-file and `bytea` diagnostic SQL parity;
- PostgreSQL persistent-table MVCC publish smoke;
- PostgreSQL temporary-cluster crash/restart publish smoke;
- GIST1M fixture-backed PostgreSQL segment parity benchmark;
- index-relation storage design, physical AM prototype, crash-safe publish,
  explicit compaction, first block-metadata pruning smoke, and clustered
  synthetic pruning benchmark telemetry.

The next development step is to improve field/term-aware selectivity while
continuing to harden the index-relation path without changing the existing BM25
access method:

- keep file and `bytea` scans as full-scan oracle diagnostics;
- broaden block-metadata pruning validation beyond the deterministic two-block
  fixture and synthetic 4096-row parity run;
- improve field/term-aware shard directories beyond the current static
  field/term-family prototype, because the PostgreSQL path is now wired but the
  5k SciFact run still shows weak real-fixture pruning;
- keep adaptive disjoint field/term-family allocation as the current default
  storage-shaped layout; workload-aware and value-aware label selection can
  remain optional build-time heuristics, but naive bounded overlap and
  query-match-first scheduling are diagnostic-only until they show stronger
  pruning evidence;
- preserve the current static term-shard and query-field-term oracle
  benchmarks as acceptance tests for the next physical layout;
- treat simple L2-clustered ordering and smaller scalar-code AABB blocks as
  insufficient for GIST-style vector pruning; the next credible path needs
  stronger per-block certificates such as centroid/radius with tighter
  residual bounds, pivot bounds, product/subvector bounds, or a learned/codebook
  partition that produces certifiable compact regions;
- use [`BM25v_PostgreSQL_Storage.md`](../../research/bm25v/BM25v_PostgreSQL_Storage.md)
  and
  [`BM25v_Index_Relation_Storage.md`](../../../BM25v_Index_Relation_Storage.md)
  as the active storage design references;
- keep the exact two-pass minmax executor as the correctness reference and the
  native packed-code scan as the throughput guardrail;
- preserve certification-failure checks as a hard correctness gate;
- keep fixed normalization as an approximate/candidate experiment, not the
  default ranking contract;
- carry the harness `tree_explain`, frontier-upper, and top-k-threshold
  diagnostics into the PostgreSQL-facing prototype once the physical scan path
  exists;
- keep the new PostgreSQL fused-frontier diagnostic as an explicit bridge:
  it already executes the fused upper-bound stop rule against
  index-relation generations when the harness supplies `node_bm25_upper` and
  exact `row_scores`, but it should remain diagnostic until those lexical
  upper inputs are stored or derived from BM25v generation metadata;
- use
  `docs/performance/data/diagnostics/bm25v-postgres-segment-scifact-bge-m3-500-fused-diagnostic-current.json`
  as the current PostgreSQL fused-frontier bridge artifact. The run uses the
  SciFact+BGE-M3 500-doc fixture, field/term-family shard forest, exact
  fixed-normalized row scores, and query-local per-node BM25 upper bounds. It
  returns the exact fused top-10, pops `57` hIVF nodes, opens `47` leaves, and
  certifies after `408 / 500` row-score lookups;
- use
  `docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-500-lexical-upper-metadata-current.json`
  to track the exact lexical-upper metadata footprint. The current adaptive
  field/term-family run reports `65,189` node term-upper entries across `104`
  nodes, or about `522KB` with compact `(term_id u32, upper f32)` entries
  excluding the shared vocabulary. This is too large to freeze as the final
  large-index representation without a compression or residual-bound strategy;
- use
  `docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-500-lexical-upper-topn-current.json`
  for the first compression probe. It shows that top-N plus residual is compact
  but too loose: `top64` is about `90KB`, but still has about `12.7x` mean upper
  inflation on positive exact-bound cases and p95 additive slack around `88.5`;
- use
  `docs/performance/data/diagnostics/bm25v-hivf-hybrid-scifact-bge-m3-500-family-upper-current.json`
  for term-family upper probes. Plain family buckets remain too loose
  (`128` buckets: about `131KB`, `63.7x` mean positive-bound ratio). Seen
  workload exact terms plus family fallback are tight for seen queries, but the
  half-workload holdout still shows about `31.3x` inflation at 128 buckets;
- use
  `docs/performance/data/diagnostics/bm25v-postgres-segment-scifact-bge-m3-500-workload-upper-current.json`
  for the PostgreSQL fused diagnostic comparison of compressed lexical upper
  models. On the 500-doc SciFact fixture, all modes preserve exact fused top-10
  with zero bound violations. Full `term-exact` upper metadata uses about
  `522KB` and scores `444 / 500` rows. `workload-exact-family` keeps the same
  score count while reducing compact metadata to about `149KB`; plain
  `family`, `topn-residual`, and the half-workload holdout are safe but too
  loose and score nearly all rows;
- use
  `docs/performance/data/diagnostics/bm25v-strategy-matrix-scifact-bge-m3-500-current.json`
  for the broader strategy matrix. It compares lexical upper representation,
  source scheduler priority, and field/term layout on the same 500-doc /
  10-query SciFact+BGE-M3 fixture. `term-centric-exact` now uses actual
  field/term posting lists rather than only a summary estimate. It matches
  `node-exact` pruning (`431.8 / 500` mean scored docs) while average
  query-time access is only about `4.5KB` of fixed-width upper postings, or
  about `2.8KB` with delta-varint node ordinals. `topn-residual` and plain
  `family` regress to almost full scoring. `fused_upper` remains the safest
  scheduler priority, while `vector_first` regresses to `464.7` scored docs;
- use
  `docs/performance/data/diagnostics/bm25v-strategy-matrix-scifact-bge-m3-5k-current.json`
  for the same matrix on the 5k SciFact+BGE-M3 fixture. The result confirms the
  direction at a less toy scale: term-centric and node-exact both score
  `4463.65 / 5000` rows with exact recall and zero oracle misses; average
  query-time posting access is about `46.8KB` fixed-width or `29.2KB`
  delta-varint. `topn-residual` and plain `family` again approach full scoring.
  `fused_upper` and `query_match_first` tie on scored rows, while `vector_first`
  regresses to `4894.4`. The best layout signal is workload/value-aware
  field/term-family allocation, which reduces scored rows to `4346.5 / 5000`
  with exact recall;
- use
  `docs/performance/data/diagnostics/bm25v-postgres-segment-scifact-bge-m3-500-term-centric-fused-current.json`
  for the PostgreSQL fused-frontier bridge with term-centric-derived upper
  metadata. The run builds query-local node upper bounds from field/term
  postings, preserves repeated query-token multiplicity, returns exact top-10,
  reports zero bound violations, and certifies after `444 / 500` row-score
  lookups. This keeps the PostgreSQL C path aligned with the term-centric
  storage direction before the generation format stores the posting lists
  directly;
- use
  `docs/performance/data/diagnostics/bm25v-shard-forest-lexical-trailer-500-current.json`
  for the first generation-local lexical-upper metadata slice. The segment
  carries a `BM25VL1` trailer after the `BM25VF1` shard forest, with `13,483`
  field terms and `65,189` postings on the 500-doc SciFact+BGE-M3 fixture. The
  native shard-forest executor still reports top-k parity `1.0`. This proves
  the format can carry term-centric upper metadata without breaking the current
  C reader, but the fixed-width trailer is about `1.13MB`, so the next storage
  optimization should make C/PostgreSQL read the trailer and then test
  delta-varint or dictionary-compacted encodings;
- broaden standard fixture scale beyond small BEIR slices before treating the
  vector-only storage result as representative for hybrid RAG workloads;
- treat coarse block geometry as a scheduling and maintenance hint, not as the
  first physical certificate source.
