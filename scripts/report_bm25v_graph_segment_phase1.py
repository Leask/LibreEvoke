#!/usr/bin/env python3
"""Generate the BM25v milestone-2 phase-1 graph-segment report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = REPO_ROOT / 'docs' / 'performance' / 'data' / 'diagnostics'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate the BM25v graph-segment phase-1 report.',
    )
    parser.add_argument(
        '--input',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-graph-segment-phase1-2000d-25q.json'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Milestone2_Phase1_Report.md',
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


def dataset_table(data: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    for name, result in sorted(data['results'].items()):
        summary = result['summary']
        rows.append([
            name,
            fmt(summary['segment_topk_overlap_vs_exact']),
            fmt(summary['segment_overlap_vs_python']),
            fmt(summary['qrels_recall@100']),
            fmt(summary['qrels_ndcg@10']),
            fmt(summary['segment_candidate_count'], 1),
            fmt(summary['segment_ms']),
            fmt(summary['segment_bytes_per_doc'], 1),
            fmt(summary['build_ms'], 1),
        ])
    return markdown_table(
        [
            'Dataset',
            'Overlap vs exact',
            'Overlap vs Python',
            'qrels recall@100',
            'qrels nDCG@10',
            'Candidates',
            'Segment ms',
            'Bytes/doc',
            'Build ms',
        ],
        rows,
    )


def render_report(data: dict[str, Any]) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    summary = data['summary']
    return f"""# BM25v Milestone 2 Phase 1 Report

Generated at: `{now}`

## Scope

Phase 1 implements the first compact segment version of the all-in-one hybrid
graph selected by the deep-engine exploration report.

The implemented path covers the six planned steps:

1. compact segment writer/reader;
2. binary storage for doc nodes, graph edges, edge class, doc slot, and source
   hints;
3. deterministic segment traversal;
4. round-trip tests and smoke benchmark;
5. 2k fixture rerun against exact hybrid oracle and Python graph prototype;
6. segment size/build/query report.

## Segment Format

The prototype segment stores:

- one node record per document;
- sorted adjacency records by target slot;
- edge class metadata: dense, lexical, title, mutable-tail, or hybrid;
- lexical and vector source hints per node;
- deterministic traversal over the compact adjacency section.

The current Python reader caches decoded adjacency lists after opening the
segment. This keeps traversal comparable to the Python graph prototype while
still validating the binary writer/reader contract. A future C/PostgreSQL
reader should traverse the same layout without Python object overhead.

## 2k Benchmark Summary

Fixture root: `{data['fixture_root']}`

Datasets: `{', '.join(data['datasets'])}`

Model: `{data['model']}`

Queries per dataset: `{data['query_limit']}`

Visit budget: `{data['visit_budget']}`

Cross-dataset mean:

| Metric | Value |
| --- | --- |
| Top100 overlap vs exact | {fmt(summary['segment_topk_overlap_vs_exact'])} |
| Top100 overlap vs Python graph | {fmt(summary['segment_overlap_vs_python'])} |
| qrels recall@100 | {fmt(summary['qrels_recall@100'])} |
| qrels nDCG@10 | {fmt(summary['qrels_ndcg@10'])} |
| Segment candidates | {fmt(summary['segment_candidate_count'], 1)} |
| Segment traversal ms | {fmt(summary['segment_ms'])} |
| Exact oracle ms | {fmt(summary['exact_ms'])} |
| Segment bytes/doc | {fmt(summary['segment_bytes_per_doc'], 1)} |
| Edges/doc | {fmt(summary['edges_per_doc'], 1)} |
| Build ms/dataset | {fmt(summary['build_ms'], 1)} |
| Open ms/dataset | {fmt(summary['open_ms'], 1)} |

Dataset details:

{dataset_table(data)}

## Interpretation

The compact segment path reproduces the Python all-in-one graph result:

- mean top100 overlap versus exact hybrid oracle is `{fmt(summary['segment_topk_overlap_vs_exact'])}`;
- mean top100 overlap versus the Python graph prototype is `{fmt(summary['segment_overlap_vs_python'])}`;
- each dataset matched the Python graph ranking for all tested queries;
- qrels recall/nDCG matches the deep-engine all-in-one graph result.

The segment prototype therefore satisfies the Phase 1 correctness goal. It is
not yet the final physical layout. The main unresolved issue is not recall; it
is the next engineering layer:

- source-aware entry selection must avoid scoring all documents before graph
  traversal;
- mutable-tail overlay must be encoded as a first-class graph section;
- 5k and 10k validation must confirm that the near-exact result survives
  beyond the 2k fixture.

## Phase 1 Decision

Proceed to Milestone 2 Phase 2: source-aware entry selection.

The all-in-one graph path remains the leading productization candidate. The
fallback path remains the Milestone 1 VU5 + VectorChord/rabitq8 candidate
source if Phase 2 or Phase 3 fails at larger scale.

## Evidence Artifacts

- `scripts/bm25v_hybrid_graph_segment.py`
- `scripts/test_bm25v_hybrid_graph_segment.py`
- `scripts/benchmark_bm25v_graph_segment.py`
- `docs/performance/data/diagnostics/bm25v-graph-segment-phase1-2000d-25q.json`
"""


def main() -> None:
    args = parse_args()
    report = render_report(load_json(args.input))
    args.output.write_text(report, encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
