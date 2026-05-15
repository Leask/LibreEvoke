#!/usr/bin/env python3
"""Generate the BM25v milestone-2 phase-2 entry-selection report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = REPO_ROOT / 'docs' / 'performance' / 'data' / 'diagnostics'


SELECTOR_LABELS = {
    'exact_guided_control': 'Exact-guided control',
    'static_only': 'Static anchors',
    'lexical_postings_only': 'Lexical postings',
    'lexical_probe_only': 'Lexical BM25 probe',
    'vector_lsh_only': 'Vector LSH',
    'vector_probe_only': 'Vector rabitq8 probe',
    'source_aware': 'Source-aware combined',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate the BM25v graph entry-selection phase-2 report.',
    )
    parser.add_argument(
        '--input',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-graph-entry-selection-phase2-2000d-25q.json'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Milestone2_Phase2_Report.md',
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


def query_class_table(data: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    for query_class in data['query_classes']:
        exact = data['summary'][query_class]['exact_guided_control']
        source = data['summary'][query_class]['source_aware']
        rows.append([
            query_class,
            fmt(exact['topk_overlap_vs_exact']),
            fmt(source['topk_overlap_vs_exact']),
            fmt(source['qrels_recall@100']),
            fmt(source['qrels_ndcg@10']),
            fmt(source['entry_count'], 1),
            fmt(source['candidate_count'], 1),
            fmt(source['traversal_ms']),
            fmt(source['rerank_ms']),
        ])
    return markdown_table(
        [
            'Query class',
            'Exact-guided overlap',
            'Source-aware overlap',
            'Source-aware recall@100',
            'Source-aware nDCG@10',
            'Entries',
            'Candidates',
            'Traversal ms',
            'Rerank ms',
        ],
        rows,
    )


def hybrid_ablation_table(data: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    for selector, values in data['summary']['hybrid'].items():
        rows.append([
            SELECTOR_LABELS.get(selector, selector),
            fmt(values['topk_overlap_vs_exact']),
            fmt(values['qrels_recall@100']),
            fmt(values['qrels_ndcg@10']),
            fmt(values['entry_count'], 1),
            fmt(values['candidate_count'], 1),
            fmt(values['traversal_ms']),
            fmt(values['rerank_ms']),
        ])
    return markdown_table(
        [
            'Selector',
            'Overlap',
            'recall@100',
            'nDCG@10',
            'Entries',
            'Candidates',
            'Traversal ms',
            'Rerank ms',
        ],
        rows,
    )


def render_report(data: dict[str, Any]) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    return f"""# BM25v Milestone 2 Phase 2 Report

Generated at: `{now}`

## Scope

Phase 2 replaces the Phase 1 research shortcut where graph traversal was
prioritized by exact fused scores for every document. The new production-like
path admits entry candidates from source-aware probes, traverses the compact
graph using cheap node/edge hints, and exact-reranks only admitted candidates.

Implemented entry sources:

- static anchors as a low-quality baseline;
- lexical postings as a cheap lexical seed;
- lexical BM25 probe over the posting union;
- vector LSH as a cheap but weak vector seed;
- rabitq8-style int8 vector probe as the first product-shaped vector entry
  source;
- source-aware combined mode.

Important caveat: the Python `vector_probe_only` path now uses normalized
int8 vector codes and integer dot products, but it still scans the local code
table. Product code should replace that scan with VectorChord `vchordrq` or a
graph-native ANN source when the dataset is larger than a development fixture.

## Benchmark

Fixture root: `{data['fixture_root']}`

Datasets: `{', '.join(data['datasets'])}`

Model: `{data['model']}`

Docs per dataset: `{data['docs_limit']}`

Queries per dataset: `{data['query_limit']}`

Entry limit: `{data['entry_limit']}`

Source probe limit: `{data['source_probe_limit']}`

Visit budget: `{data['visit_budget']}`

## Query-Class Summary

{query_class_table(data)}

## Hybrid Selector Ablation

{hybrid_ablation_table(data)}

## Findings

The first source-aware attempt failed because entry seeds were only queued, not
guaranteed to be admitted. Graph expansion could crowd out lower-priority
seeds before the candidate budget filled. Phase 2 fixes that by admitting
entry seeds first, then expanding outward.

After that correction, source-aware combined mode reaches:

- hybrid top100 overlap: `{fmt(data['summary']['hybrid']['source_aware']['topk_overlap_vs_exact'])}`;
- lexical-only top100 overlap: `{fmt(data['summary']['lexical']['source_aware']['topk_overlap_vs_exact'])}`;
- vector-only top100 overlap: `{fmt(data['summary']['vector']['source_aware']['topk_overlap_vs_exact'])}`.

The ablation is clear:

- static anchors are not enough;
- raw vector LSH is not enough;
- lexical postings alone recover qrels quality but lose exact top100 overlap;
- lexical BM25 probe and vector rabitq8 probe are both necessary;
- combining lexical and vector probes restores exact-guided quality while
  keeping exact rerank bounded to 500 candidates.

## Phase 2 Decision

Proceed to Phase 3: mutable-tail graph overlay.

The source-aware entry path is now strong enough at 2k to continue. The next
risks are:

1. replace the local rabitq8 code scan with `vchordrq` or graph-native ANN for
   large-scale source probing;
2. validate the same entry path at 5k and 10k;
3. add mutable-tail entries and repaired edges without regressing this source
   admission behavior.

## Evidence Artifacts

- `scripts/benchmark_bm25v_graph_entry_selection.py`
- `docs/performance/data/diagnostics/bm25v-graph-entry-selection-phase2-2000d-25q.json`
"""


def main() -> None:
    args = parse_args()
    report = render_report(load_json(args.input))
    args.output.write_text(report, encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
