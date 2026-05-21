# BM25v Deep Fusion Gate Checkpoint

Generated at: `2026-05-20`

Base milestone: `bm25v-milestone-2-source-union-v0`

## Scope

This checkpoint starts the Deep Fusion Gate after Source-Union V0 was saved as
the stable baseline. The goal is to test whether the all-in-one hybrid graph
can replace source-union as the BM25v product engine before public API work
begins.

## Existing Foundation

The compact graph segment path already exists:

- `scripts/bm25v_hybrid_graph_segment.py`
- `scripts/test_bm25v_hybrid_graph_segment.py`
- `scripts/benchmark_bm25v_graph_segment.py`
- `scripts/benchmark_bm25v_graph_entry_selection.py`
- `scripts/benchmark_bm25v_mutable_tail_overlay.py`

Validation run in this checkpoint:

```bash
python3 scripts/test_bm25v_hybrid_graph_segment.py
python3 scripts/test_bm25v_segment_format.py
```

Both tests passed.

## 5k / q20 Compact Segment Smoke

Command shape:

```bash
python3 scripts/benchmark_bm25v_graph_segment.py \
  --fixture-root /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_snowflake_pg_phase4_15x20k_q300 \
  --datasets scifact,scidocs,fiqa,nfcorpus,quora \
  --docs-limit 5000 \
  --query-limit 20 \
  --top-k 100 \
  --visit-budget 500 \
  --output docs/performance/data/diagnostics/bm25v-deep-fusion-graph-segment-5k-q20-smoke.json
```

Result:

| Metric | Value |
| --- | ---: |
| Segment overlap vs Python graph | 1.0000 |
| Segment overlap vs exact fused | 0.9890 |
| Candidate count | 500.0 |
| Segment traversal ms | 1.7560 |
| Exact oracle ms | 149.0492 |
| Segment bytes/doc | 406.5 |
| Edges/doc | 31.9 |
| qrels recall@100 | 0.7226 |
| qrels nDCG@10 | 0.5845 |

Interpretation: the compact segment preserves the Python all-in-one graph
result at the 5k/q20 smoke scale. The graph itself is viable; the main blocker
is how to select entries without using exact-guided control.

## 5k / q20 Entry Selection Smoke

Three entry/probe configurations were tested on the same dataset subset.

| Config | Source-aware entries | Visit budget | Source-aware overlap | Source-aware recall@100 | Candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| entry64/probe512 | 64.0 | 500 | 0.7621 | 0.7266 | 500.0 |
| entry256/probe2048 | 256.0 | 500 | 0.9346 | 0.7187 | 500.0 |
| entry256/probe2048/v750 | 256.0 | 750 | 0.9496 | 0.7222 | 750.0 |
| entry512/probe4096 | 512.0 | 500 | 0.9340 | 0.7049 | 500.0 |

Controls:

| Config | Exact-guided overlap | Exact-guided candidates |
| --- | ---: | ---: |
| 5k/q20 compact segment | 0.9890 | 500.0 |
| entry-selection controls | 0.9889 to 0.9944 | 500.0 to 750.0 |

Interpretation:

- exact-guided traversal proves the graph can cover near-exact top-k with 500
  candidates;
- current `source_aware` entry selection is not enough at 5k;
- widening entry count from 64 to 256 helps a lot, but 512 does not improve
  the combined source-aware strategy;
- increasing visit budget to 750 improves overlap, but spends more candidates
  than Source-Union V0 and still does not reach exact-guided quality;
- the next blocker is entry scoring / entry ownership, not compact segment
  correctness.

## Decision

Proceed with Deep Fusion Gate. The entry-selection blocker is no longer the
main blocker after adding the `fused_probe` selector.

`fused_probe` uses a bounded lexical probe and a bounded vector probe only to
select graph entries. Final ranking still uses exact fused rerank over graph
candidates, so the probe is not scoring truth.

## Fused-Probe Entry Selection

The first fused-probe sweep used entry limit `256` and source probe limit
`2048`.

| Scope | Visit budget | Selector | Overlap vs exact | recall@100 | nDCG@10 | traversal ms | rerank ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 5 datasets / q20 | 500 | exact-guided control | 0.9889 | 0.7226 | 0.5845 | 1.763 | 0.000 |
| 5 datasets / q20 | 500 | fused-probe | 0.9864 | 0.7205 | 0.5845 | 0.611 | 0.225 |
| 5 datasets / q20 | 500 | source-aware | 0.9348 | 0.7189 | 0.5845 | 0.565 | 0.225 |
| 5 datasets / q100 | 500 | exact-guided control | 0.9901 | 0.7333 | 0.5765 | 1.805 | 0.000 |
| 5 datasets / q100 | 500 | fused-probe | 0.9889 | 0.7325 | 0.5765 | 0.623 | 0.225 |
| 5 datasets / q100 | 500 | source-aware | 0.9452 | 0.7250 | 0.5765 | 0.570 | 0.214 |
| 15 datasets / q100 | 500 | exact-guided control | 0.9920 | 0.7854 | 0.6433 | 1.787 | 0.000 |
| 15 datasets / q100 | 500 | fused-probe | 0.9866 | 0.7852 | 0.6433 | 0.754 | 0.233 |
| 15 datasets / q100 | 500 | source-aware | 0.9337 | 0.7799 | 0.6433 | 0.629 | 0.221 |
| 15 datasets / q100 | 336 | exact-guided control | 0.9837 | 0.7845 | 0.6431 | 1.320 | 0.000 |
| 15 datasets / q100 | 336 | fused-probe | 0.9849 | 0.7852 | 0.6433 | 0.410 | 0.142 |
| 15 datasets / q100 | 336 | source-aware | 0.9132 | 0.7770 | 0.6433 | 0.370 | 0.137 |

Interpretation:

- fused-probe keeps q100 recall stable while reducing candidate materialization
  from `500` to `336` on the full 15-dataset matrix;
- q100 `336` candidates are now competitive with the Source-Union V0 candidate
  budget, while the earlier source-aware graph selector was not;
- fused-probe is still expensive as a selector: on the 15-dataset q100 run it
  touches about `3275` lexical probe rows and `4909` vector probe rows per
  query before graph traversal;
- the next blocker is therefore probe-cost reduction and mutable-tail behavior,
  not compact segment correctness or basic entry selection.

## Next Decision Point

Deep Fusion should continue, but the next gate must answer two questions:

1. can fused-probe entry metadata be made generation-owned and cheaper than
   running broad lexical/vector probes at query time;
2. can the all-in-one graph preserve the fused-probe q100 result under
   mutable-tail ratios `0.10` and `0.20`.

If these hold, run q300 and 10k gates. If not, Source-Union V0 remains the
productization path and the all-in-one graph stays a research line.

## Mutable-Tail Repair Smoke

The existing mutable-tail overlay harness was updated to accept an explicit
entry selector. This lets the same fused-probe graph path run with tail repair
instead of falling back to the old `source_aware` selector.

Command shape:

```bash
python3 scripts/benchmark_bm25v_mutable_tail_overlay.py \
  --fixture-root /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_snowflake_pg_phase4_15x20k_q300 \
  --datasets scifact,scidocs,fiqa,nfcorpus,quora \
  --docs-limit 5000 \
  --query-limit 100 \
  --top-k 100 \
  --visit-budget 336 \
  --entry-limit 256 \
  --source-probe-limit 2048 \
  --tail-ratios 0,0.10,0.20 \
  --query-classes hybrid \
  --selector fused_probe
```

5-dataset q100 result:

| Tail ratio | Overlap vs exact | recall@100 | nDCG@10 | Candidates | traversal ms | rerank ms | Tail docs | Repair ms | Bytes/doc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.9881 | 0.7325 | 0.5765 | 336.0 | 0.356 | 0.133 | 0.0 | 0.0 | 406.4 |
| 0.10 | 0.9880 | 0.7325 | 0.5765 | 336.0 | 0.349 | 0.136 | 472.6 | 342.4 | 422.6 |
| 0.20 | 0.9880 | 0.7325 | 0.5765 | 336.0 | 0.354 | 0.135 | 945.4 | 633.7 | 434.4 |

Interpretation:

- mutable-tail repair preserves q100 fused-probe quality at `0.10` and `0.20`
  tail ratios on the 5-dataset smoke;
- segment size growth is bounded in this smoke: about `+6.9%` at `0.20` tail;
- repair cost is currently a batch construction cost, not query latency, and
  scales roughly with tail size;
- the remaining hard blocker is still query-time probe cost, not tail coverage.

## Stored Entry Metadata Probe-Cost Gate

The next experiment tried to replace broad query-time fused probes with
generation-owned entry metadata.

Implemented diagnostic selectors:

- `stored_entry_hubs`: term -> stored entry docs plus vector hub docs;
- `fused_lexhub_vector_probe`: stored lexical entry metadata plus the existing
  full vector probe;
- `fused_lexprobe_vector_hub`: existing full lexical probe plus stored vector
  hub metadata;
- `stored_graph_hubs`: hub metadata over 1-hop graph neighborhoods rather than
  hub docs alone.

5-dataset q20, `visit_budget=336`, `entry_limit=256`:

| Selector / config | Overlap vs exact | recall@100 | Lexical work | Vector work | Hub candidates | Interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| fused-probe | 0.9858 | 0.7205 | 3543 probe rows | 4727 probe rows | 0 | Quality target |
| source-aware | 0.9225 | 0.7126 | 3543 probe rows | 4727 probe rows | 0 | Old non-fused selector |
| lexhub96 + vector probe | 0.8866 | 0.7175 | 614 hub rows | 4727 probe rows | 2235 | Too much quality loss |
| lexhub256 + vector probe | 0.9164 | 0.7228 | 1366 hub rows | 4727 probe rows | 2480 | Near source-aware, still far from fused-probe |
| lexhub512 + vector probe | 0.9254 | 0.7229 | 2272 hub rows | 4727 probe rows | 2755 | Can replace part of lexical work, not enough |
| lexical probe + vector hub1024 | 0.4931 | 0.6690 | 3543 probe rows | 1024 hub rows | 2123 | Vector hub too sparse |
| lexical probe + vector hub2048 | 0.5961 | 0.6841 | 3543 probe rows | 2048 hub rows | 2398 | Still unusable |
| lexical probe + vector hub4096 | 0.9106 | 0.7154 | 3543 probe rows | 4003 hub rows | 2942 | Almost full scan, little savings |
| stored graph hubs h1024 | 0.3832 | 0.5346 | 3235 hub rows | 1024 hub rows | 960 | Neighborhood summaries are too loose |

Conclusion:

- query-independent lexical summaries can reduce lexical probe work, but only
  with large per-term lists and only to source-aware quality;
- vector entry selection is the real blocker. Sparse vector hubs miss too many
  exact fused entries, and quality only recovers when the hub set approaches a
  near-full vector scan;
- graph-neighborhood hub summaries do not solve the problem because the stored
  neighborhood centroid/term coverage is too lossy for entry selection;
- the next attempt should use an ANN-backed vector entry source, not simple
  stored vector hubs. Stored lexical summaries may still be useful as an
  auxiliary optimization.

## ANN-Backed Vector Entry Gate

The next experiment replaced the full vector probe with two bounded vector
entry sources:

- coarse IVF cells;
- graph-based vector search using stored hub seeds plus all-in-one graph
  expansion.

The first graph-based implementation looked promising until telemetry was
tightened to count every vector score computed for priority expansion. After
that correction, it is still better than coarse IVF, but it is not yet a
promotion-grade replacement for the full vector probe.

5-dataset q20, `visit_budget=336`, `entry_limit=256`:

| Vector source | Vector work | Overlap vs exact | recall@100 | Interpretation |
| --- | ---: | ---: | ---: | --- |
| full vector probe | 4727 docs | 0.9858 | 0.7205 | Quality target |
| IVF budget 1024 | 969 docs | 0.7691 | 0.7108 | Too much vector recall loss |
| IVF budget 2048 | 1944 docs | 0.8854 | 0.7078 | Still below source-aware |
| IVF budget 3072 | 2906 docs | 0.9507 | 0.7195 | Better, not enough |
| IVF budget 4096 | 3857 docs | 0.9765 | 0.7207 | Near full scan, weak savings |
| vector graph budget 2048 | 2048 docs + 1024 hub scores | 0.8980 | 0.7254 | Better than IVF at the same budget, still too low |
| vector graph budget 3072 | 3072 docs + 1024 hub scores | 0.9555 | 0.7209 | Good, but below fused-probe |
| vector graph budget 4096 | 4003 docs + 1024 hub scores | 0.9793 | 0.7205 | Near fused-probe, weak savings |

Conclusion:

- coarse IVF is not the right vector entry source for the deep-fusion graph;
- graph-based vector search is much better than coarse IVF, but only approaches
  fused-probe quality at a high score budget;
- the earlier optimistic q100 run is not a valid promotion result because it
  counted visited nodes rather than every vector score computed during graph
  priority expansion;
- the next vector entry source needs either better graph search accounting,
  a stronger HNSW/VectorChord-like candidate source, or a scoring layout that
  avoids repeatedly computing neighbor scores.

## Pure Vector kNN Entry Gate

The next diagnostic replaced all-in-one graph expansion with a deterministic
pure vector kNN graph. The goal was to test whether an HNSW-like vector entry
source can recover fused-probe quality with lower query-time vector scoring.

Configuration:

- kNN neighbors: `32`, with one `64` neighbor smoke;
- vector seeds: top `128` stored vector hubs;
- lexical side: full lexical probe for the primary comparison;
- visit budget: `336`;
- entry limit: `256`;
- scope: 5 datasets / q20 / 5k docs.

| Vector source | Vector work | Overlap vs exact | recall@100 | Interpretation |
| --- | ---: | ---: | ---: | --- |
| full vector probe | 4727 docs | 0.9858 | 0.7205 | Quality target |
| kNN32 budget 2048 | 2048 docs + 1024 hub scores | 0.9368 | 0.7211 | Better than the all-in-one graph at the same budget |
| kNN64 budget 2048 | 2048 docs + 1024 hub scores | 0.9416 | 0.7229 | More neighbors help only slightly |
| kNN32 budget 3072 | 3072 docs + 1024 hub scores | 0.9696 | 0.7205 | Good, but still below fused-probe |
| kNN32 budget 4096 | 4002 docs + 1024 hub scores | 0.9817 | 0.7205 | Near fused-probe, but savings are weak |

Conclusion:

- pure vector kNN search is the best ANN-style vector entry source tested so
  far, and it materially improves over coarse IVF and the all-in-one graph at
  the same score budget;
- the quality curve still requires about `4000` scored vector docs plus hub
  seed scoring to approach fused-probe, so it does not yet beat the full vector
  probe by enough to become the product path;
- increasing graph degree from `32` to `64` at budget `2048` is not a
  breakthrough, which suggests the blocker is not simple graph connectivity;
- the next deep-fusion attempt should stop tuning fixed ANN entry budgets and
  either reduce fused score materialization directly, add a learned/source
  scheduler that decides when the broad vector probe is actually needed, or
  return to Source-Union V0 productization.

## Source Scheduler Oracle Gate

The final low-cost question was whether a perfect source scheduler could make
the kNN entry source useful by choosing the cheaper path only for safe queries
and falling back to `fused_probe` for the rest.

This is intentionally an optimistic oracle: it uses per-query measured overlap
to decide when the cheaper KNN path is safe. A real scheduler can only do worse
unless it has a new predictive signal.

5-dataset q20 result:

| KNN source | No-loss safe queries | No-loss vector work saved | `0.01` slack safe queries | `0.01` slack vector work saved |
| --- | ---: | ---: | ---: | ---: |
| kNN32 budget 2048 | 13.0% | 4.1% | 27.0% | 9.0% |
| kNN64 budget 2048 | 19.0% | 6.3% | 38.0% | 13.2% |
| kNN32 budget 3072 | 38.0% | 4.1% | 63.0% | 7.1% |
| kNN32 budget 4096 | 75.0% | -5.5% | 88.0% | -6.0% |

Conclusion:

- perfect scheduling cannot rescue this fixed-budget ANN path;
- zero-loss savings are only about `4%` to `6%`;
- the best `0.01`-slack saving is about `13%`, which already accepts
  measurable ranking loss;
- high-quality KNN budgets cost more than the broad vector probe once hub seed
  scoring is counted;
- the remaining deep-fusion blocker is a physical evidence-source problem, not
  a threshold/scheduler policy problem.

## Evidence Artifacts

- `docs/performance/data/diagnostics/bm25v-deep-fusion-graph-segment-5k-q20-smoke.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-smoke.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-wide.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-wide-v750.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-entry512.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-fused-probe.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q100-fused-probe.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q100-fused-probe-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q100-fused-probe-v384.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-15x5k-q100-fused-probe.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-15x5k-q100-fused-probe-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-mutable-tail-5k-q20-fused-probe-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-mutable-tail-5k-q100-fused-probe-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-stored-entry-hubs-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-stored-entry-hubs-term256-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-stored-entry-hubs-term512-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-stored-entry-hubs-h2048-term512-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-stored-entry-hubs-h4096-term512-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-stored-graph-hubs-h1024-term512-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-ivf-b1024-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-ivf-b2048-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-ivf-b3072-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-ivf-b4096-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-graph-b2048-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-graph-b3072-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-graph-b4096-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-knn-k32-b2048-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-knn-k32-b3072-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-knn-k32-b4096-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-entry-selection-5k-q20-vector-knn-k64-b2048-v336.json`
- `docs/performance/data/diagnostics/bm25v-deep-fusion-scheduler-oracle-q20.json`
- `BM25v_Deep_Fusion_Scheduler_Oracle_Report.md`
