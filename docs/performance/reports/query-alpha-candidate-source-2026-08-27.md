# Query-alpha candidate-source scale gate

Date: 2026-08-27

Status: rejected; do not promote the implementation or defaults.

## Question

Can II42 retain the contiguous term-major exact path for scoring while using a
query-side semantic mass budget and bounded accelerator candidates to avoid
most corpus work?

The experiment preserved the complete canonical query for final scoring.
Lexical terms were always candidate sources. Semantic terms were sorted by the
conservative absolute score bound
`abs(query_weight) * max(abs(min_impact), abs(max_impact))`; the shortest prefix
covering the configured query mass produced candidates. Every retained
candidate was then rescored from its complete unified forward row.

## Gates

### Document-side alpha

Document-side alpha changed which documents occupied each fixed 64-entry term
heap, but did not reduce heap occupancy, directory bytes, cluster work, or
forward scoring. Alpha `1.0` and `0.5` both remained near 1.68 seconds and had
the same minimum overlap of `0.92`. This axis was rejected before scale-up.

### 20K root

The best small-root point was semantic mass `0.9`, candidate multiplier `256`.

| Route | p50 | p95 | Mean O@100 | Min O@100 |
| --- | ---: | ---: | ---: | ---: |
| Exact term-major | 44.74 ms | 46.96 ms | 1.000000 | 1.000000 |
| Mass 0.9, c256 | 45.08 ms | 49.41 ms | 0.989375 | 0.970000 |

The candidate route rescored 6,168 documents and read about 15.8 MiB of
forward data per query. It reached latency parity, not a gain.

### 250K root, k=100

The same binary, model, root, queries, and session were used for both routes.

| Route | p50 | p95 | Mean O@100 | Min O@100 |
| --- | ---: | ---: | ---: | ---: |
| Exact term-major | 90.72 ms | 105.47 ms | 1.000000 | 1.000000 |
| Mass 0.9, c256 | 109.66 ms | 133.30 ms | 0.951250 | 0.760000 |

The candidate route was 20.9% slower at p50. It rescored 17,948 documents,
examined 127,458 residual postings, and read about 108.1 MiB of forward data.
The exact route examined 1.79 million packed postings and 242,754 documents,
but its access was sufficiently contiguous to remain faster.

### 250K root, k=20

Reducing the product top-k did not rescue the route.

| Route | p50 | p95 | Mean O@20 | Min O@20 |
| --- | ---: | ---: | ---: | ---: |
| Exact term-major | 44.29 ms | 48.50 ms | 1.000000 | 1.000000 |
| Mass 0.9, c256 | 48.07 ms | 58.56 ms | 0.806250 | 0.400000 |

The route still decoded 127,458 residual postings and read about 45.2 MiB of
forward rows while candidate coverage collapsed.

### Existing term-major error budget

A separate paired 8 x 16 same-session gate rechecked the existing semantic
term budget without the accelerator. Omitting about 1% of conservative semantic
score bound pruned 152,515 postings and 7.1 terms on average.

| Route | p50 | p95 | Mean O@100 | Min O@100 |
| --- | ---: | ---: | ---: | ---: |
| Exact | 85.10 ms | 95.00 ms | 1.000000 | 1.000000 |
| Error budget 0.01 | 84.81 ms | 95.02 ms | 0.990625 | 0.980000 |

The measured p50 gain was only 0.33% and p95 did not improve. This is not a
product-worthy quality/latency trade.

### Existing signed BMP diagnostic

Forcing the existing exact signed BMP executor did not expose a hidden routing
win. Across two representative queries it read about 410,767 refs and 45,618
super-refs per query, decoded only 974 BMP postings, failed to prove a complete
top-k, and then fell back to the packed term-major scorer. Mean total postings
examined increased from 1.87 million to 2.87 million. The current density
admission is therefore correct for this root.

## Conclusion

Candidate-first plus complete forward-row rescoring does not combine the two
physical advantages. Candidate generation saves packed posting work, but
random or wide forward completion gives it back as bytes and latency. Smaller
top-k reduces candidate count but not residual source traversal enough, and it
loses coverage.

The exact packed term-major route remains the default. Do not continue alpha,
query-mass, candidate-capacity, or small semantic-budget sweeps.

The next structurally distinct research question is whether signed block upper
bounds can prune packed posting blocks before decode while preserving the same
score authority. It must operate on the existing packed stream, avoid complete
forward-row rescoring, and beat exact term-major in same-binary full-root A/B.
The existing semantic BMP density admission correctly rejected the tested root;
forcing BMP on one diagnostic query was slower, so a new route would require a
materially better publication-time bound layout rather than a routing override.

## Evidence

- `/Volumes/Betty/Tmp/ii42-query-alpha-m0.9-c256-20k.json`
- `/Volumes/Betty/Tmp/ii42-query-alpha-m09-c256-250k.json`
- `/Volumes/Betty/Tmp/ii42-query-alpha-m09-c256-k20-250k.json`
- `/Volumes/Betty/Tmp/ii42-term-budget-250k.json`
- `/Volumes/Betty/Tmp/ii42-term-budget-paired-250k.json`
- `/Volumes/Betty/Tmp/ii42-bmp-diagnostic-250k.json`
- 250K retained test root:
  `/Volumes/Betty/Tmp/ii42_product_pg_n6px2t_g`
