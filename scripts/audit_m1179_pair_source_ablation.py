#!/usr/bin/env python3
"""M1179 pair-source ablation for M1178.

M1178 showed that the shallow pairwise scorer improves MRR but hurts MAP/NDCG.
M1179 tests whether that comes from mixing rank-teacher positives with
harm-penalty pairs, or from the shallow base/direct feature shape itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1178_pairwise_rank_distill_baseline import DEFAULT_M1177_ROOT
from audit_m1178_pairwise_rank_distill_baseline import METRICS
from audit_m1178_pairwise_rank_distill_baseline import evaluate
from audit_m1178_pairwise_rank_distill_baseline import group_docs
from audit_m1178_pairwise_rank_distill_baseline import metric_row
from audit_m1178_pairwise_rank_distill_baseline import read_jsonl
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN


DEFAULT_OUTPUT_ROOT = Path('runs/m1179_pair_source_ablation_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M1178 pair-source ablations.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--m1177-root', type=Path, default=DEFAULT_M1177_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--max-train-pairs', type=int, default=60000)
    return parser.parse_args()


def top_by_weight(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: float(row.get('weight', 0.0)),
        reverse=True,
    )[:count]


def variants(pair_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_source: dict[str, list[dict[str, Any]]] = {
        'rank_teacher_positive': [],
        'harm_penalty': [],
    }
    for row in pair_rows:
        source = str(row['source'])
        if source in by_source:
            by_source[source].append(row)
    balanced_count = min(len(rows) for rows in by_source.values())
    return {
        'all_pairs': pair_rows,
        'balanced_sources': (
            top_by_weight(by_source['rank_teacher_positive'], balanced_count)
            + top_by_weight(by_source['harm_penalty'], balanced_count)
        ),
        'harm_only': by_source['harm_penalty'],
        'rank_only': by_source['rank_teacher_positive'],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    listwise_rows = read_jsonl(args.m1177_root / 'listwise_docs.jsonl')
    pair_rows = read_jsonl(args.m1177_root / 'pair_examples.jsonl')
    doc_rows = group_docs(listwise_rows)
    results = {}
    with psycopg.connect(args.dsn) as conn:
        for name, rows in variants(pair_rows).items():
            variant_args = argparse.Namespace(
                base_schema=args.base_schema,
                max_train_pairs=args.max_train_pairs,
            )
            result = evaluate(
                conn=conn,
                args=variant_args,
                doc_rows=doc_rows,
                pair_rows=rows,
            )
            result['pair_count'] = len(rows)
            result['pair_source_counts'] = dict(Counter(
                str(row['source']) for row in rows
            ))
            results[name] = result
    return {
        'results': results,
        'schema': 'm1179_pair_source_ablation_v1',
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1179 Pair-Source Ablation',
        '',
        'M1179 reruns the M1178 shallow LODO pairwise baseline with different',
        'pair sources to localize whether harm comes from pair mixing or from',
        'the shallow feature/scorer shape.',
        '',
        '| Variant | Pair count | Sources | Clean | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['results'].items():
        lines.append(
            f'| `{name}` | {row["pair_count"]} | '
            f'`{row["pair_source_counts"]}` | '
            f'`{row["row_floor_clean"]}` | '
            f'{metric_row(row["rerank_minus_direct_mean"])} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If `rank_only` is still non-clean, the issue is not harm-pair mixing;',
        '  the shallow scorer/features cannot preserve top-rank geometry.',
        '- If `balanced_sources` fixes MAP/NDCG, the next objective should use',
        '  source balancing before any larger compiler training.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'pair_source_ablation.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        name: {
            'pair_count': row['pair_count'],
            'pair_source_counts': row['pair_source_counts'],
            'rerank_minus_direct_mean': row['rerank_minus_direct_mean'],
            'row_floor_clean': row['row_floor_clean'],
        }
        for name, row in payload['results'].items()
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
