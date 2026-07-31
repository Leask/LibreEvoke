# Convergent Query-State Matrix

Date: 2026-07-31

## Scope

This focused local diagnostic measures the same public
`ii42_query_ids(...)` top-100 query in three exact representations:

1. a one-segment static rebuild;
2. the same 40,000-document corpus represented by one base plus two sealed
   immutable segments;
3. the fragmented index after a query-heat-admitted, term-local COW workload
   fold.

It tests the product contract that committed updates may temporarily add
bounded query work, while an unchanged hot working set converges back to the
static peak without a whole-corpus fold. It is not the qualification-host
release matrix and does not replace the official BEIR benchmark.

## Reproduction

The checked-in harness creates an isolated PostgreSQL 18 cluster, prevents the
background worker from racing the measured index, and alternates the control
and treatment order inside five trials:

```bash
python3 scripts/benchmark_convergent_query_states.py \
  --extension-libdir <staged-pg-libdir> \
  --extension-control-dir <staged-pg-sharedir> \
  --base-docs 30000 \
  --delta-docs 5000 \
  --warmup 16 \
  --samples 96 \
  --trials 5 \
  --output <result.json>
```

The command was run in three independent clusters. Every run used:

- PostgreSQL `18.4`;
- an arm64 macOS host with 24 logical CPUs;
- commit `eef1bdcc841ce856d09bf0ef31b00400714912ec`;
- a clean product source tree;
- staged library SHA-256
  `3771fbe3b284499d91fde3a822201e6a60d5306c023f0fac481b4b5d1263127d`;
- 40,000 synthetic four-token documents;
- one hot term present in all documents;
- one native scorer and one native top-k, with no result-list fusion.

Raw results:

- [run 1](../data/diagnostics/convergent-query-states-2026-07-31/run-1.json)
- [run 2](../data/diagnostics/convergent-query-states-2026-07-31/run-2.json)
- [run 3](../data/diagnostics/convergent-query-states-2026-07-31/run-3.json)

## Exactness And Maintenance

All three runs passed every gate:

- static, fragmented, and folded result ids were identical;
- maximum absolute score difference was `0.0`;
- the fragmented state contained exactly three visible immutable segments;
- query telemetry observed all three hot-term extents;
- workload maintenance consumed three extents and reduced the query surface
  by two;
- the fold remained under the same per-index maintenance guard;
- no whole-segment compaction or corpus rebuild occurred.

Each fold compiled 40,000 postings with `coverage_sequence=40000`. The
reported `input_bytes=10440728` belongs to the selected hot posting key, not
to the complete corpus. Each publication reused 49 currently unreachable
blocks. The relation still retained three immutable segments: the fold
changed only that term's authoritative read shape.

## Latency Matrix

Ratios below are paired against the static control measured in the same
phase. The table reports the three-run median of each per-run ratio.

| State | Mean | p50 | p95 | p99 | QPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three extents / static | `1.029x` | `1.034x` | `1.042x` | `1.032x` | `0.972x` |
| Folded / concurrent static | `1.000x` | `1.003x` | `1.004x` | `1.013x` | `1.000x` |
| Folded / fragmented, normalized to static | `0.972x` | `0.980x` | `0.985x` | `0.971x` | `1.029x` |

Per-run p50 and p95 ratios:

| Run | Fragmented p50 | Fragmented p95 | Folded p50 | Folded p95 |
| --- | ---: | ---: | ---: | ---: |
| 1 | `1.034x` | `1.042x` | `1.003x` | `1.004x` |
| 2 | `1.022x` | `1.018x` | `1.002x` | `1.003x` |
| 3 | `1.055x` | `1.058x` | `1.034x` | `1.097x` |

The three-extent p95 remains inside the design's four-extent `1.10x`
temporary-degradation limit in every run. The folded p50 and QPS return to
the concurrent static repeatability interval. Tail percentiles remain noisy
on this shared local host, but the static-normalized fold improved p50 in
all three runs and recovered a median `2.9%` QPS over the fragmented state.

## Product Interpretation

This evidence supports the convergent design:

- foreground lexical writes can remain immediate and append-oriented;
- queries over newly sealed segments stay exact with bounded temporary cost;
- persistent term-local fold recovers hot-path locality after the workload
  proves that the rewrite is worthwhile;
- fold is a performance-only COW publication, never a second index or a
  correctness dependency;
- cold terms remain bounded fragmented instead of forcing a complete corpus
  fold;
- eventual SAE inference remains a separate mandatory worker stage ahead of
  optional workload optimization.

The benchmark does not close the release performance gate. Remaining
qualification work includes active-L0/fold-plus-tail timing, cold-to-hot
transition cost, mixed query distributions, concurrent writes, CPU and I/O
accounting, larger corpora, SAE-enabled query states, and the fixed
qualification-host static matrix.
