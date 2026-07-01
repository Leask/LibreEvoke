#!/usr/bin/env python3
"""Summarize existing dense-faithfulness evidence without new training.

This is intentionally CPU-only and file-only. It reads previously materialized
JSON artifacts and reports what they can, and cannot, say about whether the
current SAE/atom surface preserves dense retrieval quality.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METRICS = ('recall_at_100', 'mrr_at_20', 'ndcg_at_10', 'map_at_100')


DEFAULT_SMALL3_COVERAGE = Path(
    '/Volumes/Betty/Tmp/ii42-m326-baselines/'
    'm326_teacher_coverage_seed1050_v2.json'
)
DEFAULT_SMALL3_DENSE = Path(
    '/Volumes/Betty/Tmp/ii42-m326-baselines/dense_exact_same_split.json'
)
DEFAULT_EXPANSION_M323 = Path(
    '/Volumes/Betty/Tmp/ii42-m326-expansion-results/'
    'm323_expansion5_seed1050.json'
)
DEFAULT_EXPANSION_M326B = Path(
    '/Volumes/Betty/Tmp/ii42-m326-expansion-results/'
    'm326b_expansion5_tw015_fpw030_seed1050.json'
)
DEFAULT_EXPANSION_DENSE = Path(
    '/Volumes/Betty/Tmp/ii42-m326-expansion-results/'
    'dense_teacher_expansion5_same_split_metrics.json'
)
DEFAULT_PRODUCT_DENSE = Path(
    '/Volumes/Betty/Tmp/ii42-m326-expansion-results/'
    'dense_vectorchord_product_seed1050_expansion5_top300_metrics.json'
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f'{path}: expected JSON object')
    return payload


def metrics(payload: dict[str, Any]) -> dict[str, float]:
    return {name: float(payload[name]) for name in METRICS}


def heldout(row: dict[str, Any]) -> dict[str, float]:
    return metrics(row['heldout'])


def aggregate_row(
    payload: dict[str, Any],
    group: str,
    row: str,
) -> dict[str, float]:
    return heldout(payload['aggregate_rows'][group][row])


def dense_row(payload: dict[str, Any], row_name: str) -> dict[str, float]:
    return heldout(payload['aggregate_rows'][row_name])


def ratio(row: dict[str, float], reference: dict[str, float]) -> dict[str, float]:
    return {
        name: (row[name] / reference[name] if reference[name] else 0.0)
        for name in METRICS
    }


def delta(row: dict[str, float], reference: dict[str, float]) -> dict[str, float]:
    return {name: row[name] - reference[name] for name in METRICS}


def surface_record(
    *,
    surface: str,
    row_name: str,
    row: dict[str, float],
    reference: dict[str, float],
) -> dict[str, Any]:
    return {
        'surface': surface,
        'row': row_name,
        'heldout': row,
        'delta_vs_dense': delta(row, reference),
        'ratio_vs_dense': ratio(row, reference),
    }


def markdown_table(records: list[dict[str, Any]]) -> str:
    lines = [
        '| Surface | Row | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'NDCG/dense | MAP/dense |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for record in records:
        row = record['heldout']
        rel = record['ratio_vs_dense']
        lines.append(
            f"| {record['surface']} | {record['row']} | "
            f"{row['recall_at_100']:.6f} | "
            f"{row['mrr_at_20']:.6f} | "
            f"{row['ndcg_at_10']:.6f} | "
            f"{row['map_at_100']:.6f} | "
            f"{rel['ndcg_at_10']:.3f} | "
            f"{rel['map_at_100']:.3f} |"
        )
    return '\n'.join(lines)


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    small3 = load_json(args.small3_coverage_json)
    small3_dense_payload = load_json(args.small3_dense_json)
    m323 = load_json(args.expansion_m323_json)
    m326b = load_json(args.expansion_m326b_json)
    expansion_dense_payload = load_json(args.expansion_dense_json)
    product_dense_payload = load_json(args.product_dense_json)

    small3_dense = metrics(small3_dense_payload['aggregate_m323_weighted'])
    expansion_dense = dense_row(expansion_dense_payload, 'dense_teacher')
    product_dense = dense_row(product_dense_payload, 'dense_vectorchord_product')

    records: list[dict[str, Any]] = []
    for group in ('df_le_0p25', 'df_le_0p5'):
        for row_name in (
            'atom_bm25',
            'lexical_bm25',
            'unified_scale_0.5',
            'unified_scale_1',
            f'{group}_m322_scorer',
            f'{group}_candidate_upper_bound',
        ):
            records.append(surface_record(
                surface=f'small3 {group}',
                row_name=row_name,
                row=aggregate_row(small3, group, row_name),
                reference=small3_dense,
            ))

    for source_name, payload in (
        ('expansion5 m323', m323),
        ('expansion5 m326b', m326b),
    ):
        group = 'df_le_0p25'
        for row_name in (
            'atom_bm25',
            'lexical_bm25',
            'unified_scale_0.5',
            f'{group}_m322_scorer',
            f'{group}_candidate_upper_bound',
        ):
            records.append(surface_record(
                surface=source_name,
                row_name=row_name,
                row=aggregate_row(payload, group, row_name),
                reference=expansion_dense,
            ))

    references = {
        'small3_exact_dense': small3_dense,
        'expansion5_exact_dense': expansion_dense,
        'expansion5_product_dense': product_dense,
    }

    audit = {
        'schema': 'ii42_m360_dense_faithfulness_audit_v1',
        'inputs': {
            'small3_coverage_json': str(args.small3_coverage_json),
            'small3_dense_json': str(args.small3_dense_json),
            'expansion_m323_json': str(args.expansion_m323_json),
            'expansion_m326b_json': str(args.expansion_m326b_json),
            'expansion_dense_json': str(args.expansion_dense_json),
            'product_dense_json': str(args.product_dense_json),
        },
        'references': references,
        'records': records,
        'known_limitations': [
            'Most scorer JSON files contain aggregate metrics, not per-query '
            'SAE/atom rankings.',
            'This audit cannot compute dense top-k overlap for atom-only rows '
            'without rerunning or exporting per-query atom rankings.',
            'The small3 surface is close to M320/M323, but it is not the full '
            'current broad8 M344/M350 surface.',
        ],
        'interpretation': (
            'Existing artifacts already show that atom-only ranking preserves '
            'far less dense/qrel top-rank quality than exact dense. A clean '
            'per-query dense-topk overlap rerun is still needed before '
            'deciding whether to retrain the representation.'
        ),
    }
    return audit


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    records = payload['records']
    atom_records = [
        record for record in records
        if record['row'] == 'atom_bm25'
    ]
    scorer_records = [
        record for record in records
        if 'm322_scorer' in record['row']
    ]

    lines = [
        '# ii42 M360 Dense Faithfulness Evidence Audit',
        '',
        '## Scope',
        '',
        'This is a CPU-only audit over existing local JSON artifacts. It does '
        'not start new training, does not use GPU, and does not touch '
        '`spark-1` or `spark-2` workloads.',
        '',
        'The question is whether existing evidence already answers: can the '
        'current SAE/atom representation preserve dense retrieval behavior '
        'without relying on BM25 or downstream scorer rescue?',
        '',
        '## Dense References',
        '',
        markdown_table([
            {
                'surface': 'small3',
                'row': 'exact_dense',
                'heldout': payload['references']['small3_exact_dense'],
                'ratio_vs_dense': {name: 1.0 for name in METRICS},
            },
            {
                'surface': 'expansion5',
                'row': 'exact_dense',
                'heldout': payload['references']['expansion5_exact_dense'],
                'ratio_vs_dense': {name: 1.0 for name in METRICS},
            },
            {
                'surface': 'expansion5',
                'row': 'product_vectorchord_dense',
                'heldout': payload['references']['expansion5_product_dense'],
                'ratio_vs_dense': ratio(
                    payload['references']['expansion5_product_dense'],
                    payload['references']['expansion5_exact_dense'],
                ),
            },
        ]),
        '',
        '## Atom-Only Rows',
        '',
        markdown_table(atom_records),
        '',
        '## Scorer Rescue Rows',
        '',
        markdown_table(scorer_records),
        '',
        '## All Compared Rows',
        '',
        markdown_table(records),
        '',
        '## Interpretation',
        '',
        '- Existing evidence is enough to say atom-only SAE ranking is not yet '
        'dense-faithful on the current M320/M323-style surfaces.',
        '- The downstream scorer recovers a large amount of qrel quality, but '
        'that is not the same as proving the SAE representation itself '
        'preserves dense neighborhoods.',
        '- Candidate upper bounds are high, so admission capacity exists; the '
        'missing piece is either representation faithfulness, ranking use of '
        'that representation, or both.',
        '',
        '## Missing Evidence',
        '',
        '- Per-query `exact dense top-k` versus `atom-only top-k` overlap on the '
        'current M320 checkpoint.',
        '- Per-query overlap split by dataset and query family.',
        '- The same audit on broad8 M344/M350 roots, not only small3/expansion5 '
        'aggregate artifacts.',
        '',
        '## Next Step',
        '',
        'Run a non-training export/eval that emits per-query atom-only rankings '
        'and compares them against exact dense teacher rankings. This can be '
        'done as a cache/export job after current training resources free up; '
        'it should not be mixed with BM25 or scorer rows.',
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--small3-coverage-json', type=Path,
                        default=DEFAULT_SMALL3_COVERAGE)
    parser.add_argument('--small3-dense-json', type=Path,
                        default=DEFAULT_SMALL3_DENSE)
    parser.add_argument('--expansion-m323-json', type=Path,
                        default=DEFAULT_EXPANSION_M323)
    parser.add_argument('--expansion-m326b-json', type=Path,
                        default=DEFAULT_EXPANSION_M326B)
    parser.add_argument('--expansion-dense-json', type=Path,
                        default=DEFAULT_EXPANSION_DENSE)
    parser.add_argument('--product-dense-json', type=Path,
                        default=DEFAULT_PRODUCT_DENSE)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path)
    args = parser.parse_args()

    payload = build_payload(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    if args.output_md is not None:
        write_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
