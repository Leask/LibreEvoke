#!/usr/bin/env python3
"""Compile disjoint M1548 native batches into one auditable matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluate_m1548_native_additive_tail_pg import (
    capacity_gate,
    macro_rows,
    retrieval_gate,
    write_report,
)


SCHEMA = 'm1548_native_additive_matrix_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, nargs='+', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def load_datasets(paths: list[Path]) -> list[dict[str, Any]]:
    datasets = []
    seen = set()
    for path in paths:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if not str(payload.get('schema', '')).startswith(
            'm1548_native_additive_tail_'
        ):
            raise ValueError(f'{path}: not an M1548 batch')
        for dataset in payload['datasets']:
            name = str(dataset['dataset'])
            if name in seen:
                raise ValueError(f'duplicate M1548 dataset: {name}')
            seen.add(name)
            clean = dict(dataset)
            clean.pop('query_rows', None)
            datasets.append(clean)
    return sorted(datasets, key=lambda row: str(row['dataset']))


def compile_matrix(paths: list[Path]) -> dict[str, Any]:
    datasets = load_datasets(paths)
    if not datasets:
        raise ValueError('no M1548 datasets found')
    common_variants = set(datasets[0]['variants'])
    for dataset in datasets[1:]:
        common_variants &= set(dataset['variants'])
    for dataset in datasets:
        dataset['variants'] = {
            name: row
            for name, row in dataset['variants'].items()
            if name in common_variants
        }
    macro = macro_rows(datasets)
    capacity = capacity_gate(datasets, macro)
    retrieval = retrieval_gate(datasets, macro)
    if capacity['capacity_authorized'] and retrieval['retrieval_authorized']:
        decision = 'promote_additive_head95_native_matrix'
        interpretation = (
            'The fixed additive candidate source and head-protected BM25 tail '
            'policy pass the combined native matrix without dataset-specific '
            'selection. Promote the policy for product integration.'
        )
    elif capacity['capacity_authorized']:
        decision = 'retain_additive_capacity_reject_tail_policy'
        interpretation = (
            'Candidate capacity survives the combined matrix, but no fixed '
            'head-protected policy is row-safe. Keep the source only as a '
            'future constrained-scorer substrate.'
        )
    else:
        decision = 'stop_additive_exact_hybrid'
        interpretation = (
            'The additive source fails the combined native capacity gate. '
            'Do not train or promote a scorer on it.'
        )
    return {
        'schema': SCHEMA,
        'decision': decision,
        'inputs': [str(path) for path in paths],
        'dataset_count': len(datasets),
        'query_count': sum(int(row['queries']) for row in datasets),
        'common_variants': sorted(common_variants),
        'datasets': datasets,
        'macro': macro,
        'capacity_gate': capacity,
        'retrieval_gate': retrieval,
        'interpretation': interpretation,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    payload = compile_matrix(args.inputs)
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    print(
        f"[m1548-compile] datasets={payload['dataset_count']} "
        f"decision={payload['decision']}",
        flush=True,
    )


if __name__ == '__main__':
    main()
