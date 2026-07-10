#!/usr/bin/env python3
"""Validate the M674 top99 safety endpoint on the M1548 additive union."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import psycopg

from evaluate_m1548_native_additive_tail_pg import (
    capacity_gate,
    evaluate_dataset,
    macro_rows,
)


SCHEMA = 'm1549_native_additive_top99_v1'
POLICY = 'additive_head99_bm25'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='ii42_beir15')
    parser.add_argument('--datasets', default='climate-fever,dbpedia-entity')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=250)
    return parser.parse_args()


def rename_policy(dataset: dict[str, Any]) -> dict[str, Any]:
    variants = dataset['variants']
    variants[POLICY] = variants.pop('additive_head95_bm25')
    return dataset


def retrieval_gate(
    datasets: Sequence[dict[str, Any]],
    macro: Mapping[str, Any],
) -> dict[str, Any]:
    dense = macro['dense']['quality']
    candidate = macro[POLICY]['quality']
    delta = {
        key: candidate[key] - dense[key]
        for key in (
            'candidate_upper_bound',
            'map_at_100',
            'mrr_at_20',
            'ndcg_at_10',
            'recall_at_100',
        )
    }
    dataset_harms = []
    for dataset in datasets:
        baseline = dataset['variants']['dense']['quality']
        row = dataset['variants'][POLICY]['quality']
        harmful = [
            key
            for key in (
                'map_at_100',
                'mrr_at_20',
                'ndcg_at_10',
                'recall_at_100',
            )
            if row[key] < baseline[key] - 1.0e-12
        ]
        if harmful:
            dataset_harms.append(
                {'dataset': dataset['dataset'], 'metrics': harmful}
            )
    passed = (
        delta['candidate_upper_bound'] >= 0.002
        and delta['recall_at_100'] > 0.0
        and delta['map_at_100'] >= 0.0
        and delta['ndcg_at_10'] >= -1.0e-12
        and delta['mrr_at_20'] >= -1.0e-12
        and not dataset_harms
    )
    return {
        'retrieval_authorized': passed,
        'selected_policy': POLICY if passed else None,
        'macro_delta': delta,
        'dataset_harms': dataset_harms,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    capacity = payload['capacity_gate']
    lines = [
        '# M1549 Native Additive Top99 Safety Endpoint',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        f"Capacity authorized: `{capacity['capacity_authorized']}`.",
        f"Macro CUB delta vs dense: `{capacity['macro_gain']:+.6f}`.",
        f"Retrieval authorized: `{payload['retrieval_gate']['retrieval_authorized']}`.",
        '',
        '| Dataset | Variant | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Mean ms |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in payload['datasets']:
        for name, row in dataset['variants'].items():
            quality = row['quality']
            lines.append(
                f"| {dataset['dataset']} | {name} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['latency_ms_mean']:.3f} |"
            )
    lines.extend(['', '## Interpretation', '', payload['interpretation']])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    names = [value.strip() for value in args.datasets.split(',') if value.strip()]
    with psycopg.connect(args.dsn) as conn:
        conn.prepare_threshold = None
        conn.execute('SELECT set_config(%s, %s, false)', ('statement_timeout', '0'))
        conn.execute(
            'SELECT set_config(%s, %s, false)',
            ('plan_cache_mode', 'force_custom_plan'),
        )
        datasets = [
            rename_policy(
                evaluate_dataset(
                    conn,
                    schema=args.schema,
                    dataset=dataset,
                    dense_k=256,
                    lexical_reserve=16,
                    preserve_top_k=99,
                    rrf_k=60.0,
                    limit_queries=args.limit_queries,
                    progress_every=args.progress_every,
                    selected_only=True,
                )
            )
            for dataset in names
        ]
    macro = macro_rows(datasets)
    capacity = capacity_gate(datasets, macro)
    retrieval = retrieval_gate(datasets, macro)
    if capacity['capacity_authorized'] and retrieval['retrieval_authorized']:
        decision = 'promote_additive_top99_to_official15'
        interpretation = (
            'The M674 top99 safety endpoint removes M1548 top95 row harm while '
            'retaining additive CUB, Recall, and MAP gains. Validate this '
            'unchanged endpoint on all official rows.'
        )
    elif capacity['capacity_authorized']:
        decision = 'retain_additive_capacity_reject_deterministic_tail'
        interpretation = (
            'Additive candidate capacity remains valid, but the conservative '
            'top99 deterministic rescue still causes row harm or no retrieval '
            'gain. Stop deterministic preserve-k tuning.'
        )
    else:
        decision = 'stop_additive_exact_hybrid'
        interpretation = 'The additive source fails the native capacity gate.'
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only_after_native_candidate_generation',
        'datasets': datasets,
        'macro': macro,
        'capacity_gate': capacity,
        'retrieval_gate': retrieval,
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    print(
        f"[m1549] decision={decision} "
        f"elapsed={payload['elapsed_seconds']:.1f}s",
        flush=True,
    )


if __name__ == '__main__':
    main()
