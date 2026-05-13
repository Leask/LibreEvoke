#!/usr/bin/env python3
"""Generate the BM25v deep-engine exploration report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = REPO_ROOT / 'docs' / 'performance' / 'data' / 'diagnostics'


STRATEGY_LABELS = {
    'exact_hybrid': 'Exact hybrid oracle',
    'dense_sparse_unified_graph': 'Dense-sparse unified graph',
    'all_in_one_hybrid_graph': 'All-in-one hybrid graph',
    'contextual_postings': 'Contextual postings',
    'late_interaction_layout': 'Late-interaction layout',
    'fresh_mutable_graph': 'Fresh mutable graph',
    'query_adaptive_calibration': 'Query-adaptive calibration',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate the BM25v deep-engine exploration report.',
    )
    parser.add_argument(
        '--m1-small',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-deep-engine-exploration-m1-1000d-25q.json'
        ),
    )
    parser.add_argument(
        '--m1-medium',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-deep-engine-exploration-m1-2000d-25q.json'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Deep_Engine_Exploration_Report.md',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return 'n/a'
    return f'{float(value):.{digits}f}'


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return '\n'.join(lines)


def summary_table(data: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    for key, label in STRATEGY_LABELS.items():
        row = data['summary'][key]
        rows.append([
            label,
            fmt(row['topk_overlap_vs_exact']),
            fmt(row['qrels_recall@100']),
            fmt(row['qrels_ndcg@10']),
            fmt(row['candidate_count'], 1),
            fmt(row['elapsed_ms']),
        ])
    return markdown_table(
        [
            'Line',
            'Top100 overlap',
            'qrels recall@100',
            'qrels nDCG@10',
            'Candidates',
            'Engine ms',
        ],
        rows,
    )


def render_report(small: dict[str, Any], medium: dict[str, Any]) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    return f"""# BM25v Deep Engine Exploration Report

Generated at: `{now}`

Milestone baseline tag: `bm25v-milestone-1`

## Purpose

This report intentionally re-opens the BM25v engine design before product
engineering starts. The goal is to check whether BM25v should stay on the
current exact internal-fusion executor path, or whether a deeper physical
index shape can remove the remaining large-scale fusion dependency.

The six explored lines are:

1. dense-sparse unified graph;
2. all-in-one hybrid graph;
3. contextualized inverted-list style postings;
4. late-interaction / ColBERT-style physical layout;
5. FreshDiskANN-style mutable graph maintenance;
6. query-adaptive score calibration.

## Literature Anchors

- [Allan-Poe: All-in-one Graph-based Indexing for Hybrid Search on GPUs](https://arxiv.org/abs/2511.00855)
  argues for one graph structure that can integrate dense vector, sparse
  vector, full-text, and graph evidence instead of running separate retrieval
  paths.
- [Vespa hybrid search documentation](https://docs.vespa.ai/en/querying/nearest-neighbor-search-guide.html)
  shows the practical production baseline: multiple efficient retrievers
  expose target hits to a ranking phase. BM25v should beat this by moving the
  scheduler inside the index instead of exposing candidate-window tuning.
- [COIL](https://arxiv.org/abs/2104.07186) keeps an inverted-list shape while
  storing contextualized token representations. This is interesting for
  PostgreSQL because it preserves postings-like maintenance.
- [PLAID](https://arxiv.org/abs/2205.09707) and ColBERTv2 show the quality
  promise of late interaction, but also explain why centroid pruning and heavy
  compression are required before it can be practical.
- [FreshDiskANN](https://learning2hash.github.io/publications/singh2021freshdiskann/)
  is the relevant mutable-graph reference: updates must be reflected without
  destroying search quality or forcing disruptive full rebuilds.

## Harness

The first-pass harness is not a product implementation. It is a deliberately
small but comparable filter:

- fixtures: balanced BEIR Snowflake-256 fixtures;
- datasets: `scifact`, `fiqa`, `scidocs`, `quora`;
- query metric: exact hybrid oracle top-100 overlap plus qrels recall/nDCG;
- rerank contract: candidate strategies rerank with exact fused scores after
  admission;
- scale points: 1000 docs / 25 queries and 2000 docs / 25 queries.

## 1000-Document Probe

{summary_table(small)}

## 2000-Document Probe

{summary_table(medium)}

## Findings

### 1. Dense-Sparse Unified Graph

This direction is credible but not yet sufficient. At 2000 docs it evaluates
about `300` candidates and keeps `0.974` top100 overlap. That is a strong
candidate-generation result, but not enough to become the default if an
all-in-one graph can reach near-exact overlap with a modestly larger budget.

Decision: keep as a lower-cost fallback or ablation, not the main product
path.

### 2. All-in-One Hybrid Graph

This is the strongest new engine direction. It evaluates about `500`
candidates, reaches `0.998` top100 overlap at 2000 docs, and preserves the
qrels recall/nDCG of the exact oracle in this matrix.

This is the first line that looks like it can replace large-scale late fusion
with one internally scheduled physical structure.

Decision: promote to the next engine candidate.

### 3. Contextual Postings

The contextual-postings proxy is fast and postings-shaped, but it loses too
much top100 overlap: `0.863` at 2000 docs. qrels recall also drops from
`0.883` to `0.861`.

The idea remains valuable as an auxiliary lexical-semantic source, especially
because it is PostgreSQL-friendly and update-friendly. It should not replace
the core candidate source.

Decision: keep as an optional side source, not the main engine.

### 4. Late-Interaction Physical Layout

The current lightweight proxy is not competitive. It is much slower and loses
substantial overlap. This does not disprove PLAID/ColBERT-style retrieval,
but it shows that a naive token-hash late-interaction layout is not the
breakthrough path for this extension.

Decision: do not block productization on late interaction. Revisit only if we
adopt real token embeddings and PLAID-style centroid pruning.

### 5. Fresh Mutable Graph

The mutable graph line is promising. With a simulated 90/10 base/tail split,
local tail repair preserves the same `0.998` top100 overlap as the all-in-one
graph while keeping the same qrels quality.

This is important because it suggests a deep integrated engine does not need
to regress to disruptive full-generation rebuilds for every write-heavy
period.

Decision: merge the mutable-tail idea into the all-in-one graph candidate.

### 6. Query-Adaptive Calibration

The simple IDF-based calibration does not move recall materially. It changes
ranking slightly, but it does not provide a breakthrough. Calibration should
remain an internal scoring policy, not an engine architecture.

Decision: keep the hook, do not make it a blocker.

## Productization Impact

Before this report, the likely path was:

```text
BM25v VU5 compact-proof overlay + VectorChord/rabitq8 candidates + exact rerank
```

After this report, the better pre-productization path is:

```text
BM25v all-in-one hybrid graph
+ local mutable-tail repair
+ exact fused rerank
+ VU5 compact-proof metadata for certification/diagnostics
```

This path is closer to the user's requirement: deep integration rather than
large-scale fusion.

## Next Engine Step

Run one more targeted phase before SQL product engineering:

1. Convert the all-in-one graph prototype from Python object graph into a
   compact segment format.
2. Add source-aware entry selection without scoring all docs.
3. Add mutable-tail append and local repair as a first-class segment overlay.
4. Validate at 5k and 10k, then on a local Commons slice.
5. Compare against the existing BM25v VU5 path and the main branch hybrid
   product baseline.

If the all-in-one graph keeps near-exact recall while avoiding full candidate
materialization at 10k, it should become the productization engine. If it
fails, BM25v should return to the VU5 + VectorChord/rabitq8 candidate-source
path from the pre-productization report.

## Evidence Artifacts

- `docs/performance/data/diagnostics/bm25v-deep-engine-exploration-m1-1000d-25q.json`
- `docs/performance/data/diagnostics/bm25v-deep-engine-exploration-m1-2000d-25q.json`
"""


def main() -> None:
    args = parse_args()
    report = render_report(
        small=load_json(args.m1_small),
        medium=load_json(args.m1_medium),
    )
    args.output.write_text(report, encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
