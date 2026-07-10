#!/usr/bin/env python3
"""Apply the locked M1520C capacity gate to exact canary surfaces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SCHEMA = 'm1520c_ursi_capacity_gate_v1'
EXPECTED_CONCEPTS = 32768
EXPECTED_DOCUMENT_K = 96
EXPECTED_QUERY_K = 24


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=['nfcorpus', 'scifact', 'fiqa'],
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-report', type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return payload


def evaluate_dataset(
    dataset: str,
    surface: dict[str, Any],
    document_manifest: dict[str, Any],
    query_manifest: dict[str, Any],
) -> dict[str, Any]:
    config = surface['config']
    index = surface['index']
    summary = surface['summary']
    residual = summary['residual']
    stronger_reference = max(
        residual['bm25_candidate_upper_bound_micro'],
        residual['dense_candidate_upper_bound_micro'],
    )
    checks = {
        'fixed_document_k': config['document_k'] == EXPECTED_DOCUMENT_K,
        'fixed_query_k': config['query_k'] == EXPECTED_QUERY_K,
        'fixed_vocabulary': config['vocabulary_size'] == EXPECTED_CONCEPTS,
        'non_negative_impacts': (
            config['semantic_impacts'] == 'non_negative_v1'
        ),
        'qrels_evaluation_only': surface['qrels_usage'] == 'evaluation_only',
        'mean_touch_at_most_30pct': summary['touch_ratio_mean'] <= 0.30,
        'unified_cub_floor': (
            residual['unified_candidate_upper_bound_micro']
            >= 0.97 * stronger_reference
        ),
        'residual_recovery_at_least_90pct': (
            residual['residual_recovery_micro'] >= 0.90
        ),
        'no_universal_indexed_key': index['max_df_ratio'] < 1.0,
        'background_not_indexed': (
            index['background_per_document_mean'] == 0.0
        ),
        'document_encoder_qrels_free': (
            document_manifest['qrels_used'] is False
        ),
        'query_encoder_qrels_free': query_manifest['qrels_used'] is False,
    }
    return {
        'dataset': dataset,
        'passed': all(checks.values()),
        'checks': checks,
        'metrics': {
            'touch_mean': summary['touch_ratio_mean'],
            'touch_p95': summary['touch_ratio_p95'],
            'max_df_ratio': index['max_df_ratio'],
            'head_1pct_posting_share': index['head_1pct_posting_share'],
            'background_document_token_ratio': document_manifest[
                'background_token_ratio'
            ],
            'background_query_token_ratio': query_manifest[
                'background_token_ratio'
            ],
            'bm25_candidate_upper_bound': residual[
                'bm25_candidate_upper_bound_micro'
            ],
            'dense_candidate_upper_bound': residual[
                'dense_candidate_upper_bound_micro'
            ],
            'unified_candidate_upper_bound': residual[
                'unified_candidate_upper_bound_micro'
            ],
            'residual_recovery': residual['residual_recovery_micro'],
        },
    }


def evaluate_run(run_root: Path, datasets: list[str]) -> dict[str, Any]:
    codebook = load_json(run_root / 'm1520c' / 'codebook-32k.json')
    rows = []
    for dataset in datasets:
        dataset_root = run_root / 'm1520c' / dataset
        rows.append(
            evaluate_dataset(
                dataset,
                load_json(dataset_root / 'surface.json'),
                load_json(dataset_root / 'documents.manifest.json'),
                load_json(dataset_root / 'queries.manifest.json'),
            )
        )
    passed_count = sum(row['passed'] for row in rows)
    codebook_checks = {
        'qrels_free': codebook['config']['qrels_used'] is False,
        'concepts': codebook['fit']['concepts'] == EXPECTED_CONCEPTS,
        'coarse_nonempty': (
            codebook['fit']['coarse_stats']['empty_clusters'] == 0
        ),
        'fine_nonempty': codebook['fit']['fine_empty_clusters'] == 0,
        'background_channel': (
            0.0 < codebook['fit']['semantic_token_ratio'] < 1.0
        ),
    }
    passed = all(codebook_checks.values()) and passed_count >= 2
    return {
        'schema': SCHEMA,
        'decision': 'pass_m1520c' if passed else 'stop_source',
        'passed': passed,
        'required_dataset_passes': 2,
        'dataset_passes': passed_count,
        'codebook_checks': codebook_checks,
        'codebook': codebook,
        'datasets': rows,
    }


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M1520C URSI Qrels-Free Codebook Capacity',
        '',
        f'Decision: **{payload["decision"]}**.',
        '',
        '| Dataset | Pass | Touch mean | Touch p95 | Max DF | '
        'BM25 CUB | Dense CUB | Unified CUB | Residual recovery |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['datasets']:
        metrics = row['metrics']
        lines.append(
            f'| {row["dataset"]} | {"yes" if row["passed"] else "no"} | '
            f'{metrics["touch_mean"]:.6f} | '
            f'{metrics["touch_p95"]:.6f} | '
            f'{metrics["max_df_ratio"]:.6f} | '
            f'{metrics["bm25_candidate_upper_bound"]:.6f} | '
            f'{metrics["dense_candidate_upper_bound"]:.6f} | '
            f'{metrics["unified_candidate_upper_bound"]:.6f} | '
            f'{metrics["residual_recovery"]:.6f} |'
        )
    lines.extend(
        [
            '',
            '## Gate Details',
            '',
            f'- Dataset passes: {payload["dataset_passes"]}/'
            f'{len(payload["datasets"])}; required: '
            f'{payload["required_dataset_passes"]}.',
            f'- Codebook concepts: '
            f'{payload["codebook"]["fit"]["concepts"]}.',
            f'- Semantic token ratio: '
            f'{payload["codebook"]["fit"]["semantic_token_ratio"]:.6f}.',
            f'- Fine empty clusters: '
            f'{payload["codebook"]["fit"]["fine_empty_clusters"]}.',
            '',
            'The vocabulary and postings were constructed without qrels. '
            'Canary qrels were opened only by the exact evaluator after the '
            '32K artifact was locked.',
            '',
        ]
    )
    for row in payload['datasets']:
        failed = [name for name, passed in row['checks'].items() if not passed]
        if failed:
            lines.append(f'- {row["dataset"]} failed: {", ".join(failed)}.')
    return '\n'.join(lines) + '\n'


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(value, encoding='utf-8')
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    payload = evaluate_run(args.run_root, args.datasets)
    write_text(
        args.output_json,
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
    )
    write_text(args.output_report, render_report(payload))
    print(json.dumps({'decision': payload['decision']}, sort_keys=True))


if __name__ == '__main__':
    main()
