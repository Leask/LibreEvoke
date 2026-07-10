#!/usr/bin/env python3
"""Compile disjoint M1549 batches into the official BEIR15 matrix."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evaluate_m1548_native_additive_tail_pg import capacity_gate, macro_rows
from evaluate_m1549_native_additive_top99_pg import POLICY, retrieval_gate


SCHEMA = 'm1549_native_additive_official15_matrix_v1'
EXPECTED_DATASETS = frozenset(
    {
        'arguana',
        'climate-fever',
        'cqadupstack',
        'dbpedia-entity',
        'fever',
        'fiqa',
        'hotpotqa',
        'msmarco',
        'nfcorpus',
        'nq',
        'quora',
        'scidocs',
        'scifact',
        'trec-covid',
        'webis-touche2020',
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, nargs='+', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def load_datasets(paths: Sequence[Path]) -> list[dict[str, Any]]:
    datasets = []
    seen = set()
    for path in paths:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload.get('schema') != 'm1549_native_additive_top99_v1':
            raise ValueError(f'{path}: not an M1549 top99 batch')
        for dataset in payload['datasets']:
            name = str(dataset['dataset'])
            if name in seen:
                raise ValueError(f'duplicate M1549 dataset: {name}')
            seen.add(name)
            clean = dict(dataset)
            clean.pop('query_rows', None)
            datasets.append(clean)
    return sorted(datasets, key=lambda row: str(row['dataset']))


def require_official15(datasets: Sequence[Mapping[str, Any]]) -> None:
    actual = {str(row['dataset']) for row in datasets}
    missing = sorted(EXPECTED_DATASETS - actual)
    unexpected = sorted(actual - EXPECTED_DATASETS)
    if missing or unexpected:
        raise ValueError(
            f'official15 mismatch: missing={missing}, unexpected={unexpected}'
        )


def compile_matrix(paths: Sequence[Path]) -> dict[str, Any]:
    datasets = load_datasets(paths)
    require_official15(datasets)
    expected_variants = {'dense', 'bm25', 'additive_append', POLICY}
    for dataset in datasets:
        variants = set(dataset['variants'])
        if variants != expected_variants:
            raise ValueError(
                f"{dataset['dataset']}: variants={sorted(variants)}, "
                f'expected={sorted(expected_variants)}'
            )
    macro = macro_rows(datasets)
    capacity = capacity_gate(datasets, macro)
    retrieval = retrieval_gate(datasets, macro)
    if capacity['capacity_authorized'] and retrieval['retrieval_authorized']:
        decision = 'promote_m1549_native_recall_breakthrough'
        interpretation = (
            'The fixed additive source and top99 endpoint pass all official15 '
            'rows without NDCG, MRR, MAP, or Recall harm. Promote M1549 as '
            'the native recall-breakthrough milestone.'
        )
    elif capacity['capacity_authorized']:
        decision = 'retain_additive_capacity_reject_top99_policy'
        interpretation = (
            'The additive source adds relevant capacity, but top99 is not '
            'row-safe on the complete official15 surface.'
        )
    else:
        decision = 'stop_m1549_additive_source'
        interpretation = (
            'The additive source does not pass the complete official15 '
            'capacity gate.'
        )
    return {
        'schema': SCHEMA,
        'decision': decision,
        'inputs': [str(path) for path in paths],
        'dataset_count': len(datasets),
        'query_count': sum(int(row['queries']) for row in datasets),
        'datasets': datasets,
        'macro': macro,
        'capacity_gate': capacity,
        'retrieval_gate': retrieval,
        'interpretation': interpretation,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    variants = ('dense', 'bm25', 'additive_append', POLICY)
    lines = [
        '# M1549 Native Additive Official15 Matrix',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        f"Datasets: `{payload['dataset_count']}`.",
        f"Queries: `{payload['query_count']}`.",
        (
            'Policy: native VectorChord dense top256 plus up to 16 unique '
            'II42 BM25 candidates; preserve dense top99 and select one '
            'lexical tail candidate for rank 100.'
        ),
        '',
        '| Dataset | Variant | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in payload['datasets']:
        for name in variants:
            row = dataset['variants'][name]
            quality = row['quality']
            lines.append(
                f"| {dataset['dataset']} | {name} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} |"
            )
    lines.extend(
        [
            '',
            '## Macro',
            '',
            '| Variant | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for name in variants:
        row = payload['macro'][name]
        quality = row['quality']
        lines.append(
            f"| {name} | {quality['ndcg_at_10']:.6f} | "
            f"{quality['map_at_100']:.6f} | "
            f"{quality['recall_at_100']:.6f} | "
            f"{quality['mrr_at_20']:.6f} | "
            f"{quality['candidate_upper_bound']:.6f} | "
            f"{row['dense_overlap_at_100']:.6f} |"
        )
    delta = payload['retrieval_gate']['macro_delta']
    lines.extend(
        [
            '',
            '## Gate',
            '',
            f"Capacity authorized: `{payload['capacity_gate']['capacity_authorized']}`.",
            f"Retrieval authorized: `{payload['retrieval_gate']['retrieval_authorized']}`.",
            f"Dataset harms: `{payload['retrieval_gate']['dataset_harms']}`.",
            f"Recall@100 delta: `{delta['recall_at_100']:+.6f}`.",
            f"MAP@100 delta: `{delta['map_at_100']:+.6f}`.",
            f"NDCG@10 delta: `{delta['ndcg_at_10']:+.6f}`.",
            f"MRR@20 delta: `{delta['mrr_at_20']:+.6f}`.",
            f"CUB delta: `{delta['candidate_upper_bound']:+.6f}`.",
            '',
            '## Interpretation',
            '',
            str(payload['interpretation']),
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    payload = compile_matrix(args.inputs)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, args.output_dir / 'summary.md')
    print(
        f"[m1549-compile] datasets={payload['dataset_count']} "
        f"decision={payload['decision']}",
        flush=True,
    )


if __name__ == '__main__':
    main()
