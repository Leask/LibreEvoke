#!/usr/bin/env python3
"""M1181 tail posting-score margin audit.

M1180 showed tail ordering cannot be recovered cleanly as a scorer over
base/direct features.  M1181 checks whether M1177 pair movements are explained
by the posting score margin itself: does the M1137 tail P1 margin move relevant
docs over less relevant docs where rank movement is positive, and move in the
opposite direction where tail is harmful?
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_M1177_ROOT = Path('runs/m1177_tail_rank_distill_supervision_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1181_tail_posting_margin_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit tail posting score margins for M1177 pairs.',
    )
    parser.add_argument('--m1177-root', type=Path, default=DEFAULT_M1177_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def doc_map(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {
        (str(row['dataset']), str(row['query_id']), str(row['doc_id'])): row
        for row in rows
    }


def margin(
    docs: dict[tuple[str, str, str], dict[str, Any]],
    pair: dict[str, Any],
    key: str,
) -> float | None:
    base = (str(pair['dataset']), str(pair['query_id']))
    pos = docs.get((base[0], base[1], str(pair['pos_doc_id'])))
    neg = docs.get((base[0], base[1], str(pair['neg_doc_id'])))
    if pos is None or neg is None:
        return None
    return float(pos[key]) - float(neg[key])


def enrich_pairs(
    docs: dict[tuple[str, str, str], dict[str, Any]],
    pairs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out = []
    for pair in pairs:
        base_p1_margin = margin(docs, pair, 'base_p1_score')
        tail_p1_margin = margin(docs, pair, 'tail_p1_score')
        base_bm25_margin = margin(docs, pair, 'base_bm25_score')
        tail_bm25_margin = margin(docs, pair, 'tail_bm25_score')
        if (
            base_p1_margin is None
            or tail_p1_margin is None
            or base_bm25_margin is None
            or tail_bm25_margin is None
        ):
            continue
        out.append({
            **pair,
            'base_bm25_margin': base_bm25_margin,
            'base_p1_margin': base_p1_margin,
            'delta_bm25_margin': tail_bm25_margin - base_bm25_margin,
            'delta_p1_margin': tail_p1_margin - base_p1_margin,
            'tail_bm25_margin': tail_bm25_margin,
            'tail_p1_margin': tail_p1_margin,
        })
    return out


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    aligned = []
    p1_help = []
    p1_hurt = []
    for row in rows:
        movement = float(row['movement'])
        delta_p1 = float(row['delta_p1_margin'])
        if str(row['source']) == 'rank_teacher_positive':
            aligned.append(delta_p1 > 0.0)
        elif str(row['source']) == 'harm_penalty':
            aligned.append(delta_p1 < 0.0)
        p1_help.append(delta_p1 > 0.0)
        p1_hurt.append(delta_p1 < 0.0)
    return {
        'aligned_rate': mean([float(value) for value in aligned]),
        'count': len(rows),
        'mean_base_bm25_margin': mean([
            float(row['base_bm25_margin']) for row in rows
        ]),
        'mean_base_p1_margin': mean([
            float(row['base_p1_margin']) for row in rows
        ]),
        'mean_delta_bm25_margin': mean([
            float(row['delta_bm25_margin']) for row in rows
        ]),
        'mean_delta_p1_margin': mean([
            float(row['delta_p1_margin']) for row in rows
        ]),
        'mean_movement': mean([float(row['movement']) for row in rows]),
        'mean_tail_bm25_margin': mean([
            float(row['tail_bm25_margin']) for row in rows
        ]),
        'mean_tail_p1_margin': mean([
            float(row['tail_p1_margin']) for row in rows
        ]),
        'p1_help_rate': mean([float(value) for value in p1_help]),
        'p1_hurt_rate': mean([float(value) for value in p1_hurt]),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    listwise_rows = read_jsonl(args.m1177_root / 'listwise_docs.jsonl')
    pair_rows = read_jsonl(args.m1177_root / 'pair_examples.jsonl')
    docs = doc_map(listwise_rows)
    enriched = enrich_pairs(docs, pair_rows)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset_source: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in enriched:
        source = str(row['source'])
        dataset = str(row['dataset'])
        by_source[source].append(row)
        by_dataset_source[(dataset, source)].append(row)
    return {
        'by_dataset_source': {
            f'{dataset}::{source}': summarize_group(rows)
            for (dataset, source), rows in sorted(by_dataset_source.items())
        },
        'by_source': {
            source: summarize_group(rows)
            for source, rows in sorted(by_source.items())
        },
        'pair_count': len(enriched),
        'pair_source_counts': dict(Counter(row['source'] for row in enriched)),
        'schema': 'm1181_tail_posting_margin_v1',
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1181 Tail Posting-Score Margin Audit',
        '',
        'M1181 checks whether M1177 pair movements are explained by M1137',
        'tail P1 score margin changes versus the M1129 base P1 margin.',
        '',
        f'- pair_count: `{payload["pair_count"]}`',
        f'- pair_source_counts: `{payload["pair_source_counts"]}`',
        '',
        '## By Source',
        '',
        '| Source | Count | Aligned | Base P1 margin | Tail P1 margin | '
        'Delta P1 margin | Delta BM25 margin | Movement |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in payload['by_source'].items():
        lines.append(
            f'| `{source}` | {row["count"]} | '
            f'{row["aligned_rate"]:.3f} | '
            f'{row["mean_base_p1_margin"]:+.6f} | '
            f'{row["mean_tail_p1_margin"]:+.6f} | '
            f'{row["mean_delta_p1_margin"]:+.6f} | '
            f'{row["mean_delta_bm25_margin"]:+.6f} | '
            f'{row["mean_movement"]:+.6f} |'
        )
    lines.extend([
        '',
        '## By Dataset And Source',
        '',
        '| Dataset::Source | Count | Aligned | Delta P1 margin | Movement |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for key, row in payload['by_dataset_source'].items():
        lines.append(
            f'| `{key}` | {row["count"]} | {row["aligned_rate"]:.3f} | '
            f'{row["mean_delta_p1_margin"]:+.6f} | '
            f'{row["mean_movement"]:+.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- High alignment means useful/harmful movement is visible in the posting',
        '  score margin itself, so the next objective should target posting',
        '  output shape rather than feature-space reranking.',
        '- Low alignment means the movement is not explained by P1 margin and a',
        '  deeper atom-level delta audit is needed before more training.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'tail_posting_margin.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'by_source': payload['by_source'],
        'pair_count': payload['pair_count'],
        'pair_source_counts': payload['pair_source_counts'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
