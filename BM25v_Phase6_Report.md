# BM25v Short-Term Phase 6 Report

Status: completed short-term phase review

Branch: `bm25v`

Commit under test: `3d44272893d2c725ac9f195c59ebb64e1ecf9b27`

## Goal

This phase tested whether the current BM25v direction can move beyond fixed
scheduler tuning and toward a durable reduction in fused score
materialization. The acceptance rule stayed strict:

- exact and full-oracle exact results must hold;
- structural fanout and materialization metrics matter more than noisy local
  milliseconds;
- fixed candidate-window tweaks are rejected unless they help across datasets;
- physical layout changes must reduce real query metadata or page fanout, not
  just move work into Python setup.

## Phase 1: Baseline

The current medium baseline is the active-gather-only split-overlay path on
Quora5k, FiQA5k, and SciDocs5k q0-q24 with repeat `10`.

Command:

```bash
python3 scripts/test_bm25v_source_aware_guard.py \
  --cases quora5k,fiqa5k,scidocs5k \
  --query-limit 25 \
  --query-repeats 10 \
  --batch \
  --active-gather-only \
  --split-publish-overlay \
  --no-require-stream-decode \
  --work-dir /tmp/bm25v-extend-probe-cross-q0-q24-r10 \
  --output /tmp/bm25v-extend-probe-cross-q0-q24-r10/summary.json
```

Artifact:

- `docs/performance/data/diagnostics/bm25v-phase6-activeonly-repeat10-20260512.json`

| Case | Queries x repeats | Exact | Full oracle | Mean ms | Mean overlay payload | Split publish saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quora5k | 25 x 10 | yes | yes | 2.455 | 44.6 KB | 99.88% |
| FiQA5k | 25 x 10 | yes | yes | 2.604 | 65.1 KB | 99.89% |
| SciDocs5k | 25 x 10 | yes | yes | 2.769 | 67.2 KB | 99.91% |

Decision: accepted as the short-term baseline.

## Phase 2: Source-Aware Convergence Proof

The useful convergence signal is not a smaller fixed seed. The useful signal is
whether the executor can prove that remaining source rows cannot enter the
top-k frontier.

A non-overlay C telemetry smoke on Quora500 q0-q4 repeat `3` confirms that the
current source-aware proof path is active and exact:

```bash
python3 scripts/test_bm25v_source_aware_guard.py \
  --cases quora500 \
  --query-indices 0-4 \
  --query-limit 5 \
  --query-repeats 3 \
  --batch \
  --no-require-stream-decode \
  --work-dir /tmp/bm25v-phase6-c-telemetry-smoke \
  --output /tmp/bm25v-phase6-c-telemetry-smoke/summary.json
```

Artifact:

- `docs/performance/data/diagnostics/bm25v-phase6-c-telemetry-smoke-20260512.json`

Key metrics:

- exact and full-oracle exact: yes;
- mean query latency: `1.948ms`;
- mean exact score evaluations: `13.6`;
- mean actual source prefix sum: `22.0`;
- mean oracle minimum cover prefix sum: `15.6`;
- mean source prefix overread: `6.4`;
- mean source-union bound checked rows: `19.2`;
- mean source-union bound skipped rows: `16.8`;
- mean BM25-bound exact threat rows: `0.0`;
- stop reasons: `source_aware_vector_bm25_bound_verified` for 4 queries and
  `source_aware_promoted_vector_bm25_bound_verified` for 1 query.

Decision: keep the existing source-aware proof path. The next improvement must
make that proof cheaper or broader; it should not weaken exactness.

## Phase 3: Candidate Reduction Attempt

We tested a smaller source-aware BM25 seed by changing
`PSQL_BM25S_BM25V_SOURCE_UNION_SOURCE_AWARE_BM25_MULTIPLIER` from `2.0` to
`1.0`, then reran the Phase 1 q0-q24 repeat-10 sweep.

Artifact:

- `docs/performance/data/diagnostics/bm25v-phase6-kseed-repeat10-rejected-20260512.json`

| Case | Baseline mean ms | k-seed mean ms | Delta | Exact | Full oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quora5k | 2.455 | 2.417 | -1.5% | yes | yes |
| FiQA5k | 2.604 | 2.648 | +1.7% | yes | yes |
| SciDocs5k | 2.769 | 3.027 | +9.3% | yes | yes |

Decision: rejected and reverted. Fixed seed reduction is not stable enough. It
keeps correctness, but it adds dataset-specific latency risk.

## Phase 4: Physical Layout Probe

The physical-layout question was whether the active-gather split-overlay path
is really necessary, or whether a fuller query overlay can carry the same
semantics with acceptable cost.

We ran the same three medium fixtures q0-q24 with repeat `3`, but without the
active-gather-only compact overlay:

```bash
python3 scripts/test_bm25v_source_aware_guard.py \
  --cases quora5k,fiqa5k,scidocs5k \
  --query-limit 25 \
  --query-repeats 3 \
  --batch \
  --split-publish-overlay \
  --no-require-stream-decode \
  --work-dir /tmp/bm25v-phase6-source-aware-full-q0-q24-r3 \
  --output /tmp/bm25v-phase6-source-aware-full-q0-q24-r3/summary.json
```

Artifact:

- `docs/performance/data/diagnostics/bm25v-phase6-full-overlay-repeat3-20260512.json`

| Case | Exact | Full oracle | Mean ms | Mean overlay payload | Mean SQL ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quora5k | yes | yes | 47.820 | 5.28 MB | 143.6 |
| FiQA5k | yes | yes | 47.723 | 5.31 MB | 143.3 |
| SciDocs5k | yes | yes | 49.776 | 5.31 MB | 149.4 |

Decision: rejected for the hot path. The full query overlay is correct, but it
is about two orders of magnitude larger than active-gather-only metadata and
about an order of magnitude slower in this local run. The physical direction
should stay with VU4 active gather / compact proof sections, not query-wide
full-vector-upper overlays.

## Phase 5: Benchmark And Regression Gate

The completed checks cover two benchmark classes:

- medium repeat validation: Quora5k, FiQA5k, SciDocs5k q0-q24 repeat `10`;
- detailed C telemetry: Quora500 q0-q4 repeat `3`.

The medium repeat validation is the regression gate for broad behavior. The
C telemetry smoke is the regression gate for proof-path internals. This split
is intentional because the active-only split-overlay path keeps the production
query fast but does not expose all C source-summary fields in the aggregate
wrapper.

Accepted:

- active-gather-only split-overlay baseline;
- current source-aware proof path;
- VU4 active-gather physical direction;
- exact/full-oracle exactness as the hard gate.

Rejected:

- k-seed fixed candidate reduction;
- full query overlay for the hot path;
- more fixed-threshold scheduler tuning as the next primary direction.

## Phase 6: Final Assessment

The short-term phase is complete. The branch should not keep chasing fixed
scheduler constants. The next credible path is to reduce materialization in one
of two ways:

1. **Proof-first convergence:** improve the existing source-aware bound so it
   verifies more rows without exact scoring, while keeping final top-k exact.
2. **Physical fanout reduction:** make the VU4 active-gather/compact-proof
   section cheaper and more complete, so the executor reads fewer source-order
   records and avoids query-wide metadata.

The active-gather-only split-overlay baseline already shows the right shape:
KB-scale query overlays and stable exactness. The rejected full-overlay run
shows the wrong shape: MB-scale query overlays and much slower SQL execution.

The next implementation phase should therefore target a compact, query-active
proof section that carries only threatened rows and enough upper-bound
information for the C executor to stop earlier. It should be validated against
the Phase 1 baseline and the Phase 2 C telemetry smoke before any broader
dataset sweep.
