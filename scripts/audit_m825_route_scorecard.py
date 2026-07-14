#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


METRICS = ('recall_at_100', 'mrr_at_20', 'ndcg_at_10', 'map_at_100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M825 route scorecard: consolidate recent generated-bundle, '
            'direct atom-posting, and B12/M150 frontier evidence into a '
            'machine-readable next-route decision.'
        ),
    )
    parser.add_argument(
        '--m1000-root',
        type=Path,
        default=Path('/Volumes/Betty/Tmp/ii42-m1000/official-unified-v1'),
    )
    parser.add_argument(
        '--output-json',
        type=Path,
        default=Path('ii42-m825-route-scorecard.json'),
    )
    parser.add_argument(
        '--output-md',
        type=Path,
        default=Path('docs/research-reports/m0800-m0899/ii42-m825-route-scorecard-report.md'),
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def fmt(value: float | None) -> str:
    if value is None:
        return 'n/a'
    return f'{value:.6f}'


def metric_delta(
    rows: Mapping[str, Any],
    candidate: str,
    baseline: str,
    *,
    split: str = 'heldout',
) -> dict[str, float]:
    cand = rows[candidate][split]
    base = rows[baseline][split]
    return {
        metric: float(cand[metric]) - float(base[metric])
        for metric in METRICS
    }


def metric_row(
    rows: Mapping[str, Any],
    name: str,
    *,
    split: str = 'heldout',
) -> dict[str, float]:
    row = rows[name][split]
    return {metric: float(row[metric]) for metric in METRICS}


def summarize_m821() -> dict[str, Any]:
    data = read_json(Path('ii42-m821-proposal-diversity-smoke.json'))
    if data is None:
        return {'status': 'missing'}

    mode = 'mixed_direction_old_plus_expanded'
    mode_cases = data.get('cases_by_mode', {}).get(mode, {})
    surfaces: dict[str, Any] = {}
    for index, case in enumerate(mode_cases):
        surface = str(case.get('heldout', f'surface_{index}'))
        baseline = case.get('baseline_result', {})
        oracle = case.get('oracle_result', {})
        surfaces[surface] = {
            'baseline_gate': bool(baseline.get('gate')),
            'oracle_gate': bool(oracle.get('gate')),
            'baseline_utility': float(baseline.get('utility', 0.0)),
            'oracle_utility': float(oracle.get('utility', 0.0)),
            'oracle_minus_baseline': (
                float(oracle.get('utility', 0.0))
                - float(baseline.get('utility', 0.0))
            ),
        }

    oracle_clean_count = sum(
        1 for row in surfaces.values() if row['oracle_gate']
    )
    return {
        'status': 'available',
        'mode': mode,
        'decision': data.get('decision', ''),
        'oracle_clean_surfaces': oracle_clean_count,
        'surface_count': len(surfaces),
        'surfaces': surfaces,
    }


def summarize_selector(path: Path) -> dict[str, Any]:
    data = read_json(path)
    if data is None:
        return {'status': 'missing'}

    failures: list[str] = []
    oracle_gaps: dict[str, float] = {}
    for case in data.get('cases', []):
        heldout = str(case.get('heldout'))
        policy = case.get('policy_result', {})
        oracle = case.get('oracle_result', {})
        if not policy.get('gate', False):
            failures.append(heldout)
        oracle_gaps[heldout] = (
            float(oracle.get('utility', 0.0))
            - float(policy.get('utility', 0.0))
        )

    return {
        'status': 'available',
        'decision': data.get('decision', ''),
        'failed_surfaces': failures,
        'clean_surface_count': len(data.get('cases', [])) - len(failures),
        'surface_count': len(data.get('cases', [])),
        'oracle_minus_policy_utility': oracle_gaps,
    }


def summarize_atom_route(root: Path, relative: str) -> dict[str, Any]:
    data = read_json(root / relative)
    if data is None:
        return {'status': 'missing', 'path': str(root / relative)}

    rows = data.get('aggregate_rows', {})
    summary = {
        'status': 'available',
        'path': str(root / relative),
        'datasets': data.get('datasets', []),
        'eval_datasets': data.get('eval_datasets', data.get('datasets', [])),
        'dataset_results': data.get('dataset_results', {}),
        'rows': {
            'lexical_bm25': metric_row(rows, 'lexical_bm25'),
            'atom_only': metric_row(rows, 'posting_utility_atom_bm25'),
            'unified_scale_0.5': metric_row(rows, 'unified_scale_0.5'),
        },
        'deltas': {
            'unified_0.5_minus_lexical': metric_delta(
                rows,
                'unified_scale_0.5',
                'lexical_bm25',
            ),
            'atom_only_minus_lexical': metric_delta(
                rows,
                'posting_utility_atom_bm25',
                'lexical_bm25',
            ),
        },
        'dataset_deltas': {},
    }

    for dataset, result in data.get('dataset_results', {}).items():
        result_rows = result.get('rows', {})
        summary['dataset_deltas'][dataset] = {
            'unified_0.5_minus_lexical': metric_delta(
                result_rows,
                'unified_scale_0.5',
                'lexical_bm25',
            ),
            'atom_only_minus_lexical': metric_delta(
                result_rows,
                'posting_utility_atom_bm25',
                'lexical_bm25',
            ),
            'atom_df': result.get('atom_df', {}),
        }

    return summary


def frontier_rows() -> dict[str, Any]:
    return {
        'dense_continuity': {
            'recall_at_100': 0.3132,
            'mrr_at_20': 0.2992,
            'ndcg_at_10': 0.2251,
            'map_at_100': 0.1504,
            'source': 'docs/research-reports/m1000-m1099/ii42-m1000-runtime-milestone-and-recall-mainline-status.md',
        },
        'b12_checkpoint_bm25_sae': {
            'recall_at_100': 0.3344,
            'mrr_at_20': 0.3017,
            'ndcg_at_10': 0.2225,
            'map_at_100': 0.1526,
            'source': 'docs/research-reports/m0100-m0199/ii42-m160-b12-named-scoring-profile-report.md',
        },
        'b12_residual': {
            'recall_at_100': 0.3322,
            'mrr_at_20': 0.2945,
            'ndcg_at_10': 0.2278,
            'map_at_100': 0.1586,
            'source': 'docs/research-reports/m0100-m0199/ii42-m160-b12-named-scoring-profile-report.md',
        },
        'm150_a1_c6_historical_frontier': {
            'recall_at_100': 0.3841,
            'mrr_at_20': 0.4271,
            'ndcg_at_10': 0.3010,
            'map_at_100': 0.2008,
            'source': 'docs/research-reports/m0100-m0199/ii42-m130-m170-recall-comparison-report.md',
        },
    }


def compare_common_datasets(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    row_name: str,
) -> dict[str, Any]:
    baseline_datasets = set(baseline.get('dataset_deltas', {}))
    candidate_datasets = set(candidate.get('dataset_deltas', {}))
    common = sorted(baseline_datasets & candidate_datasets)
    result: dict[str, Any] = {
        'row_name': row_name,
        'datasets': common,
        'deltas': {},
    }
    for dataset in common:
        base_rows = baseline['dataset_results'][dataset]['rows']
        cand_rows = candidate['dataset_results'][dataset]['rows']
        result['deltas'][dataset] = {
            metric: (
                float(cand_rows[row_name]['heldout'][metric])
                - float(base_rows[row_name]['heldout'][metric])
            )
            for metric in METRICS
        }
    return result


def choose_decision(scorecard: Mapping[str, Any]) -> dict[str, Any]:
    m821 = scorecard['generated_bundle']['m821_proposal_oracle']
    m824 = scorecard['generated_bundle']['m824_rich_pairwise_selector']
    m1050 = scorecard['atom_posting']['m1050_broad']
    m1060 = scorecard['atom_posting']['m1060_reuse_band']

    m1050_delta = m1050['deltas']['unified_0.5_minus_lexical']
    m1060_delta = m1060['deltas']['unified_0.5_minus_lexical']

    return {
        'stop_routes': [
            {
                'route': 'M821-M824 generated-bundle selector',
                'reason': (
                    'Proposal oracle exists, but pointwise/pairwise/rich '
                    'selectors fail leave-surface cleanliness.'
                ),
                'evidence': {
                    'm821_clean_oracle_surfaces': (
                        m821.get('oracle_clean_surfaces')
                    ),
                    'm824_failed_surfaces': (
                        m824.get('failed_surfaces')
                    ),
                },
            },
            {
                'route': 'blind df/reuse-band atom tuning',
                'reason': (
                    'M1060 reuse band is not robust; it broadens atoms without '
                    'teaching retrieval-useful semantic postings.'
                ),
                'evidence': {
                    'm1060_unified_0.5_delta_vs_lexical': m1060_delta,
                    'm1060_vs_m1050_common': (
                        scorecard['atom_posting']
                        ['m1060_minus_m1050_common_unified_0.5']
                    ),
                },
            },
        ],
        'keep_as_baselines': [
            {
                'route': 'B12 named BM25+SAE scoring profiles',
                'reason': (
                    'Clean continuity rows already beat dense on recall/MAP '
                    'tradeoffs and should remain control profiles.'
                ),
            },
            {
                'route': 'M1050 broad low-fanout atom posting',
                'reason': (
                    'Unified scale 0.5 improves heldout lexical BM25 on the '
                    'three-dataset aggregate, but atom-only is still weak.'
                ),
                'evidence': {
                    'm1050_unified_0.5_delta': m1050_delta,
                },
            },
        ],
        'next_route': {
            'id': 'M825/M1100 semantic-neighborhood posting utility',
            'objective': (
                'Start from M1050-style low-fanout posting atoms, add a '
                'dense/B12 semantic teacher neighborhood and final admission '
                'constraints, and require heldout unified gains without '
                'atom-only collapse or fanout regression.'
            ),
            'why': (
                'M1030-M1050 show direct posting supervision is necessary and '
                'can control fanout; M1060 shows reuse statistics alone are '
                'insufficient; B12/M150 show the missing signal is '
                'admission/scoring utility, not generic atom mimicry.'
            ),
            'first_gate': (
                'Three-dataset M1050 replay with semantic-neighborhood '
                'teacher positives and hard lexical negatives; pass only if '
                'heldout unified 0.5 beats lexical on recall and MAP without '
                'lowering NDCG/MRR macro.'
            ),
        },
    }


def metric_table(rows: Mapping[str, Mapping[str, float]]) -> str:
    lines = [
        '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows.items():
        lines.append(
            '| '
            + name
            + ' | '
            + ' | '.join(fmt(row.get(metric)) for metric in METRICS)
            + ' |'
        )
    return '\n'.join(lines)


def delta_table(deltas: Mapping[str, Mapping[str, float]]) -> str:
    lines = [
        '| Row | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, row in deltas.items():
        lines.append(
            '| '
            + name
            + ' | '
            + ' | '.join(fmt(row.get(metric)) for metric in METRICS)
            + ' |'
        )
    return '\n'.join(lines)


def dataset_delta_table(deltas: Mapping[str, Mapping[str, float]]) -> str:
    lines = [
        '| Dataset | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, row in deltas.items():
        lines.append(
            '| '
            + name
            + ' | '
            + ' | '.join(fmt(row.get(metric)) for metric in METRICS)
            + ' |'
        )
    return '\n'.join(lines)


def write_markdown(scorecard: Mapping[str, Any], path: Path) -> None:
    m1050 = scorecard['atom_posting']['m1050_broad']
    m1060 = scorecard['atom_posting']['m1060_reuse_band']
    m1060_common = scorecard[
        'atom_posting'
    ]['m1060_minus_m1050_common_unified_0.5']
    decision = scorecard['decision']

    sections = [
        '# ii42 M825 Route Scorecard',
        '',
        '## Verdict',
        '',
        (
            'Stop the M821-M824 generated-bundle selector branch and the blind '
            'df/reuse-band atom branch. Keep B12/M150 as admission/scoring '
            'controls, and keep M1050 as the low-fanout atom-posting baseline. '
            'The next useful route is semantic-neighborhood posting utility, '
            'not another threshold/model swap.'
        ),
        '',
        '## Generated-Bundle Branch',
        '',
        (
            f"- M821 clean oracle surfaces: "
            f"{scorecard['generated_bundle']['m821_proposal_oracle'].get('oracle_clean_surfaces')}"
            f"/{scorecard['generated_bundle']['m821_proposal_oracle'].get('surface_count')}"
        ),
        (
            f"- M824 failed policy surfaces: "
            f"{', '.join(scorecard['generated_bundle']['m824_rich_pairwise_selector'].get('failed_surfaces', [])) or 'none'}"
        ),
        '',
        'Interpretation: proposal coverage can be repaired, but the observable '
        'selector interface cannot recover the oracle under leave-surface-out. '
        'This branch should not continue as selector tuning.',
        '',
        '## Atom-Posting Branch',
        '',
        '### M1050 Heldout Aggregate',
        '',
        metric_table(m1050['rows']),
        '',
        'M1050 heldout deltas versus lexical BM25:',
        '',
        delta_table(m1050['deltas']),
        '',
        '### M1060 Heldout Aggregate',
        '',
        'Scope caveat: this aggregate covers only M1060 eval datasets, not the '
        'same three-dataset surface as M1050.',
        '',
        metric_table(m1060['rows']),
        '',
        'M1060 heldout deltas versus lexical BM25:',
        '',
        delta_table(m1060['deltas']),
        '',
        'M1060 minus M1050 on common datasets for `unified_scale_0.5`:',
        '',
        dataset_delta_table(m1060_common['deltas']),
        '',
        'Interpretation: M1050 is the safer baseline because it gives a '
        'three-dataset unified gain with low-fanout atoms. M1060 improves '
        'nfcorpus but regresses scifact on the common fair split, so reuse-band '
        'statistics alone are not the missing supervision.',
        '',
        '## Historical Controls',
        '',
        metric_table(scorecard['frontier_rows']),
        '',
        'B12 and M150 show that BM25+SAE admission/scoring can beat dense. '
        'They should remain controls for the next posting-utility route.',
        '',
        '## Next Route',
        '',
        f"- ID: `{decision['next_route']['id']}`",
        f"- Objective: {decision['next_route']['objective']}",
        f"- First gate: {decision['next_route']['first_gate']}",
        '',
        '## Stop Rules',
        '',
        '- Stop if semantic-neighborhood supervision improves train but not heldout.',
        '- Stop if atom-only remains weak and unified gains vanish versus lexical.',
        '- Stop if fanout regresses toward high-df/full-corpus behavior.',
        '- Stop if gains require dataset-specific thresholds or profile choice.',
        '',
    ]
    path.write_text('\n'.join(sections), encoding='utf-8')


def main() -> None:
    args = parse_args()
    scorecard: dict[str, Any] = {
        'schema': 'm825_route_scorecard_v1',
        'generated_bundle': {
            'm821_proposal_oracle': summarize_m821(),
            'm824_rich_pairwise_selector': summarize_selector(
                Path('ii42-m824-rich-union-pairwise-selector-smoke.json'),
            ),
            'm824_logistic_rich_pairwise_selector': summarize_selector(
                Path('ii42-m824-logistic-rich-union-pairwise-selector-smoke.json'),
            ),
        },
        'atom_posting': {
            'm1050_broad': summarize_atom_route(
                args.m1000_root,
                'm1050_broad_atom_posting_terms.json',
            ),
            'm1060_reuse_band': summarize_atom_route(
                args.m1000_root,
                'm1060-s1050-asa/m1060_reusable_atom_posting_s1050.json',
            ),
        },
        'frontier_rows': frontier_rows(),
    }
    scorecard['atom_posting']['m1060_minus_m1050_common_unified_0.5'] = (
        compare_common_datasets(
            scorecard['atom_posting']['m1050_broad'],
            scorecard['atom_posting']['m1060_reuse_band'],
            row_name='unified_scale_0.5',
        )
    )
    scorecard['decision'] = choose_decision(scorecard)

    args.output_json.write_text(
        json.dumps(scorecard, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    write_markdown(scorecard, args.output_md)


if __name__ == '__main__':
    main()
