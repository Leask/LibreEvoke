#!/usr/bin/env python3
"""M802 generated-bundle feature table builder.

The M798-M800 scripts repeatedly recomputed the same interaction features.
M802 persists those rows so later selector experiments can focus on objective
design instead of I/O-heavy feature extraction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from audit_m794_context_bundle_proposal_generator import parse_surface  # noqa: E402
from audit_m798_generated_bundle_interaction_audit import (  # noqa: E402
    surface_rows,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m758_deterministic_context_policy import SCORE_NAMES  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--surface',
        action='append',
        required=True,
        help='name,scale_rows,query_rows',
    )
    parser.add_argument('--output-jsonl', required=True, type=Path)
    parser.add_argument('--output-manifest', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=8021)
    parser.add_argument('--local-single-count', type=int, default=5)
    parser.add_argument('--max-bundles-per-query', type=int, default=8)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument('--min-overlap-100', type=float, default=1.0)
    parser.add_argument('--min-overlap-128', type=float, default=0.99)
    parser.add_argument('--min-overlap-256', type=float, default=0.99)
    parser.add_argument('--min-margin-delta-100', type=float, default=-0.001)
    parser.add_argument('--score-name', action='append', choices=SCORE_NAMES)
    return parser.parse_args()


def row_payload(
    *,
    score_name: str,
    split: str,
    surface_name: str,
    row: dict[str, Any],
) -> dict[str, Any]:
    return {
        'features': row['features'],
        'label': bool(row['label']),
        'query_id': str(row['query_id']),
        'row': row['row'],
        'schema': 'm802_generated_bundle_feature_row_v1',
        'score_name': score_name,
        'split': split,
        'surface': surface_name,
        'task': str(row['task']),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    surface_specs = [parse_surface(raw) for raw in args.surface]
    score_names = args.score_name or [
        'score_mean_margin',
        'margin_bundle',
        'conservative_margin',
    ]
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    count_by_key: dict[str, int] = {}
    total = 0
    with args.output_jsonl.open('w', encoding='utf-8') as handle:
        for score_name in score_names:
            for surface in surface_specs:
                loaded = surface_rows(
                    args=args,
                    score_name=score_name,
                    surface=surface,
                )
                for split in (args.train_split, args.eval_split):
                    rows = loaded['rows'][split]
                    key = f'{score_name}/{surface["name"]}/{split}'
                    count_by_key[key] = len(rows)
                    total += len(rows)
                    for row in rows:
                        handle.write(json.dumps(
                            row_payload(
                                row=row,
                                score_name=score_name,
                                split=split,
                                surface_name=surface['name'],
                            ),
                            sort_keys=True,
                        ) + '\n')
    manifest = {
        'count_by_key': count_by_key,
        'feature_rows': total,
        'output_jsonl': str(args.output_jsonl),
        'schema': 'm802_generated_bundle_feature_table_v1',
        'score_names': score_names,
        'surfaces': [
            {'name': spec['name'], 'raw': raw}
            for spec, raw in zip(surface_specs, args.surface, strict=True)
        ],
    }
    args.output_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    print(json.dumps({
        'feature_rows': total,
        'schema': manifest['schema'],
    }, sort_keys=True))
    return manifest


if __name__ == '__main__':
    run(parse_args())
