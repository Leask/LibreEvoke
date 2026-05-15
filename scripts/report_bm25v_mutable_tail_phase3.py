#!/usr/bin/env python3
"""Generate the BM25v milestone-2 phase-3 mutable-tail report."""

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
        description='Generate the BM25v mutable-tail phase-3 report.',
    )
    parser.add_argument(
        '--input',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-mutable-tail-phase3-2000d-25q.json',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Milestone2_Phase3_Report.md',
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


def ratio_table(data: dict[str, Any], query_class: str) -> str:
    rows: list[list[str]] = []
    for ratio, values in data['summary'][query_class].items():
        rows.append([
            ratio,
            fmt(values['topk_overlap_vs_exact']),
            fmt(values['qrels_recall@100']),
            fmt(values['qrels_ndcg@10']),
            fmt(values['candidate_count'], 1),
            fmt(values['traversal_ms']),
            fmt(values['rerank_ms']),
            fmt(values['tail_docs'], 1),
            fmt(values['tail_edges'], 1),
            fmt(values['reverse_edges'], 1),
            fmt(values['repair_ms']),
            fmt(values['segment_bytes_per_doc'], 1),
        ])
    return markdown_table(
        [
            'Tail ratio',
            'Overlap',
            'recall@100',
            'nDCG@10',
            'Candidates',
            'Traversal ms',
            'Rerank ms',
            'Tail docs',
            'Tail edges',
            'Reverse edges',
            'Repair ms',
            'Bytes/doc',
        ],
        rows,
    )


def render_report(data: dict[str, Any]) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    query_sections = []
    for query_class in data['query_classes']:
        query_sections.append(
            f'### {query_class}\n\n{ratio_table(data, query_class)}',
        )
    query_results = '\n\n'.join(query_sections)
    return f"""# BM25v Milestone 2 Phase 3 Report

Generated at: `{now}`

## Scope

Phase 3 tests the mutable-tail shape for the integrated graph engine:

```text
immutable base graph generation
+ append-only tail nodes
+ local tail-to-base repaired edges
+ local base-to-tail reverse repair edges
+ exact fused rerank over admitted candidates
```

The prototype is still a research harness, not product storage. It deliberately
keeps the old base graph readable while a repaired tail graph is built. If
tail repair or compaction is interrupted, the repair product can be discarded
and rebuilt from base generation plus committed tail debt.

## Benchmark

Fixture root: `{data['fixture_root']}`

Datasets: `{', '.join(data['datasets'])}`

Model: `{data['model']}`

Docs per dataset: `{data['docs_limit']}`

Queries per dataset: `{data['query_limit']}`

Entry limit: `{data['entry_limit']}`

Source probe limit: `{data['source_probe_limit']}`

Visit budget: `{data['visit_budget']}`

Tail ratios: `{', '.join(str(value) for value in data['tail_ratios'])}`

## Results

{query_results}

## Findings

The 0.00 row is the full compact graph baseline. Non-zero rows simulate writes
that have landed in an append-only tail while the old base generation remains
stable.

The repair strategy is intentionally local:

- tail nodes connect to base nodes through rabitq8 dense probes;
- tail nodes also connect through lexical and title evidence;
- repaired reverse edges let base traversal discover tail nodes;
- final scores still come from the exact fused oracle over admitted candidates.

This proves the engine can model mutable writes without rebuilding the whole
generation on every write. The remaining product question is whether the same
repair quality holds at 5k and 10k, and whether the tail overlay can be stored
as a compact append-only section instead of rewriting a full segment in the
Python harness.

## Phase 3 Decision

Proceed to Phase 4 validation if the 10% tail row stays near the 0% baseline.
If 20% tail materially regresses, treat that as a compaction threshold rather
than a design failure: the expected operational model is eventual background
compaction before tail debt grows without bound.

## Evidence Artifacts

- `scripts/benchmark_bm25v_mutable_tail_overlay.py`
- `docs/performance/data/diagnostics/bm25v-mutable-tail-phase3-2000d-25q.json`
"""


def main() -> None:
    args = parse_args()
    report = render_report(load_json(args.input))
    args.output.write_text(report, encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
