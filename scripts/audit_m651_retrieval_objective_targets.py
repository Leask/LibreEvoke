#!/usr/bin/env python3
"""Audit target signals for the next retrieval-constrained posting objective.

M651 is a planning/audit stage, not a model.  It consolidates the latest
first-stage and second-stage evidence:

- M640-B: query compiler can improve all-query metrics and cross boundary
  Recall, but boundary MAP/NDCG fails.
- M646: safe high-Recall boundary scorer, concentrated in FiQA.
- M650: broader MAP/precision scorer, but below M646 macro Recall.

The goal is to make the next generated-posting objective explicit before
training another model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


DEFAULT_M640 = Path(
    'runs/ii42-m640-p1p14-top100-replacement-query-v1/'
    'm640_top100_replacement_b_seed6381/'
    'm640_top100_replacement_b_seed6381.json',
)
DEFAULT_M646 = Path(
    'runs/m646_p1p3_query_local_swap_ranker_slot96_promote_v1/'
    'm646_query_local_swap_replay.json',
)
DEFAULT_M650 = Path(
    'runs/m650_candidate_slot_swap_scorer_converged_v1/m650_replay.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m651_retrieval_objective_target_audit_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M651 retrieval objective target signals.',
    )
    parser.add_argument('--m640-json', type=Path, default=DEFAULT_M640)
    parser.add_argument('--m646-json', type=Path, default=DEFAULT_M646)
    parser.add_argument('--m650-json', type=Path, default=DEFAULT_M650)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding='utf-8'))


def best_m640_epoch(payload: dict[str, Any]) -> dict[str, Any]:
    trace = payload.get('trace') or []
    if not trace:
        raise ValueError('M640 payload has no trace')
    return max(
        trace,
        key=lambda row: (
            float(row['gate']['all_gate']['deltas']['recall_at_100']),
            float(row['gate']['all_gate']['deltas']['map_at_100']),
            float(row['gate']['boundary_gate']['deltas']['recall_at_100']),
        ),
    )


def nonzero_deltas(deltas: dict[str, float]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in sorted(deltas.items())
        if abs(float(value)) > 1.0e-12
    }


def positive_keys(deltas: dict[str, float]) -> set[str]:
    return {key for key, value in deltas.items() if float(value) > 0.0}


def negative_keys(deltas: dict[str, float]) -> set[str]:
    return {key for key, value in deltas.items() if float(value) < 0.0}


def macro_deltas(result: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in result['deltas'].items()
    }


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    m640 = load_json(args.m640_json)
    m646 = load_json(args.m646_json)
    m650 = load_json(args.m650_json)

    m640_epoch = best_m640_epoch(m640)
    m646_best = m646['best_result']
    m650_best = m650['best_result']
    m646_datasets = nonzero_deltas(m646_best['dataset_recall_deltas'])
    m650_datasets = nonzero_deltas(m650_best['dataset_recall_deltas'])
    m650_vs_m646 = nonzero_deltas(
        m650_best['dataset_recall_deltas_vs_m646'],
    )
    m646_positive = positive_keys(m646_datasets)
    m650_positive = positive_keys(m650_datasets)
    m650_negative_vs_m646 = negative_keys(m650_vs_m646)
    shared_positive = sorted(m646_positive & m650_positive)
    union_positive = sorted(m646_positive | m650_positive)
    m646_only = sorted(m646_positive - m650_positive)
    m650_only = sorted(m650_positive - m646_positive)

    target = {
        'hard_gates': [
            'trained checkpoint only; never accept epoch0 fallback',
            'dense overlap@100 must not regress beyond tolerance',
            'all-query MAP/NDCG/MRR must be non-negative',
            'macro Recall must beat M646 before promotion',
        ],
        'loss_terms': [
            'dense/rank preservation from M637',
            'top100 replacement crossing from M640-B',
            'M646-style high-recall boundary teacher',
            'M650-style high-precision replacement teacher as auxiliary only',
            'dataset-balanced recall penalty to avoid FiQA/MSMARCO tradeoff',
        ],
        'training_scope': [
            'freeze document posting/index geometry',
            'train query-side generated postings first',
            'use FiQA/ArguAna canary plus synthetic boundary cases',
            'scale only after boundary MAP/NDCG and all-query gates pass',
        ],
    }

    conclusion = (
        'M651 keeps the next breakthrough in first-stage generated postings, '
        'but the objective must be multi-teacher and dataset-balanced.  M640-B '
        'is the first-stage crossing teacher, M646 is the recall floor, and '
        'M650 is only an auxiliary precision teacher.'
    )
    if m650_negative_vs_m646:
        next_step = (
            'Implement M652 as a small query-side generated-posting canary: '
            'freeze doc postings, add M646 recall-floor and M650 precision '
            'auxiliary losses, and reject checkpoints that lose FiQA/MSMARCO '
            'or boundary MAP/NDCG.'
        )
    else:
        next_step = (
            'If no M650-vs-M646 negative datasets remain, broaden validation; '
            'otherwise keep M652 as a canary.'
        )

    return {
        'conclusion': conclusion,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'inputs': {
            'm640_json': str(args.m640_json),
            'm646_json': str(args.m646_json),
            'm650_json': str(args.m650_json),
        },
        'm640_best_epoch': {
            'all_deltas': m640_epoch['gate']['all_gate']['deltas'],
            'boundary_deltas': m640_epoch['gate']['boundary_gate']['deltas'],
            'epoch': m640_epoch['epoch'],
            'global_step': m640_epoch['global_step'],
            'status': m640_epoch['gate']['status'],
        },
        'm646': {
            'dataset_recall_deltas': m646_datasets,
            'macro_deltas': macro_deltas(m646_best),
            'promotion_counts': m646_best['candidate']['promotion_counts'],
        },
        'm650': {
            'dataset_recall_deltas': m650_datasets,
            'dataset_recall_deltas_vs_m646': m650_vs_m646,
            'macro_deltas': macro_deltas(m650_best),
            'macro_deltas_vs_m646': {
                key: float(value)
                for key, value in m650_best['deltas_vs_m646'].items()
            },
            'promotion_counts': m650_best['candidate']['promotion_counts'],
        },
        'next_step': next_step,
        'schema': 'm651_retrieval_objective_target_audit_v1',
        'signal_overlap': {
            'm646_only_positive_datasets': m646_only,
            'm650_negative_vs_m646_datasets': sorted(m650_negative_vs_m646),
            'm650_only_positive_datasets': m650_only,
            'shared_positive_datasets': shared_positive,
            'union_positive_datasets': union_positive,
        },
        'target_design': target,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    m640 = payload['m640_best_epoch']
    overlap = payload['signal_overlap']
    lines = [
        '# M651 / Retrieval Objective Target Audit',
        '',
        '## Status',
        '',
        payload['conclusion'],
        '',
        '## M640-B First-Stage Signal',
        '',
        '| Metric | All-query delta | Boundary delta |',
        '| --- | ---: | ---: |',
    ]
    for key in (
        'dense_overlap_at_100',
        'map_at_100',
        'ndcg_at_10',
        'recall_at_100',
        'mrr_at_20',
    ):
        lines.append(
            f"| `{key}` | "
            f"{float(m640['all_deltas'][key]):+.6f} | "
            f"{float(m640['boundary_deltas'][key]):+.6f} |"
        )
    lines.extend([
        '',
        '## Second-Stage Teachers',
        '',
        '| Source | dRecall@100 | dMAP@100 | promoted | displaced |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for name in ('m646', 'm650'):
        row = payload[name]
        counts = row['promotion_counts']
        lines.append(
            f"| `{name}` | "
            f"{row['macro_deltas']['recall_at_100']:+.6f} | "
            f"{row['macro_deltas']['map_at_100']:+.6f} | "
            f"{counts['under_ranked_positive_promoted']} | "
            f"{counts['top100_positive_displaced']} |"
        )
    lines.extend([
        '',
        '## Dataset Signal Overlap',
        '',
        f"- shared positive datasets: `{overlap['shared_positive_datasets']}`",
        f"- M646-only positives: `{overlap['m646_only_positive_datasets']}`",
        f"- M650-only positives: `{overlap['m650_only_positive_datasets']}`",
        (
            '- M650 negative vs M646: '
            f"`{overlap['m650_negative_vs_m646_datasets']}`"
        ),
        '',
        '## Target Design',
        '',
        'Hard gates:',
    ])
    for item in payload['target_design']['hard_gates']:
        lines.append(f'- {item}')
    lines.append('')
    lines.append('Loss terms:')
    for item in payload['target_design']['loss_terms']:
        lines.append(f'- {item}')
    lines.extend([
        '',
        '## Next Step',
        '',
        payload['next_step'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.output_root / 'm651_audit.json'
    output_md = args.output_md or args.output_root / 'm651_audit.md'
    payload = analyze(args)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'conclusion': payload['conclusion'],
        'next_step': payload['next_step'],
        'signal_overlap': payload['signal_overlap'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
