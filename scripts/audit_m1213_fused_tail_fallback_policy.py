#!/usr/bin/env python3
"""M1213 fused-tail fallback ordered policy audit."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1187_context_candidate_delta_replay import ContextVariant
from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1210_ordered_risk_scale_policy import collect_dataset_examples
from audit_m1210_ordered_risk_scale_policy import cross_validated_ordered_policy
from audit_m1210_ordered_risk_scale_policy import feature_names
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1210_ordered_risk_scale_policy import source_row
from audit_m1210_ordered_risk_scale_policy import summarize_action
from audit_m1210_ordered_risk_scale_policy import summarize_oracle
from audit_m676_generated_posting_delta_feasibility import DeltaVariant
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1213_fused_tail_fallback_policy_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Ordered policy with fused-tail fallback action.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--harm-modes',
                        default='utility_or_cub,rank_metric,any_metric')
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def policy_variants(fallback_scale: float) -> dict[str, ContextVariant]:
    return {
        'high': ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=0.10,
                name='append8_s0.100_shared1',
                shared_boost=1.0,
            ),
            name='bm25_top_docs3_append8_s0.100',
            proposal_doc_count=3,
            proposal_source='bm25_top',
        ),
        'mid': ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=0.075,
                name='append8_s0.075_shared1',
                shared_boost=1.0,
            ),
            name='bm25_top_docs3_append8_s0.075',
            proposal_doc_count=3,
            proposal_source='bm25_top',
        ),
        'low': ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=fallback_scale,
                name=f'append8_s{fallback_scale:.3f}_shared1',
                shared_boost=1.0,
            ),
            name=f'fused_tail_docs3_append8_s{fallback_scale:.3f}',
            proposal_doc_count=3,
            proposal_source='fused_tail',
        ),
    }


def action_mix(summary: dict[str, Any]) -> str:
    rates = summary.get('action_rates', {})
    return ' / '.join(
        f'{name} {rates.get(name, 0.0):.3f}'
        for name in ('baseline', *ACTION_NAMES)
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1213 Fused-Tail Fallback Policy',
        '',
        'M1213 replaces the M1210 low action with fused-tail docs3.  This is',
        'a proposal-family test, not another classifier sweep.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        f'- Feature count: `{payload["feature_count"]}`',
        f'- Fallback scale: `{payload["config"]["fallback_scale"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Action Mix | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(
            f'| `{row["variant"]}` | '
            f'{action_mix(row["summary"])} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    sources = payload['surface']['sources']
    policies = [
        row for name, row in sources.items()
        if name.startswith('fused_fallback_')
    ]
    if not policies:
        return 'No learned fused-tail fallback policies were evaluated.'
    best = max(policies, key=lambda row: row['score'])
    high = sources['high_top3_s0.10']
    if best['negative_metric_count'] == 0 and best['score'] > high['score']:
        return (
            'Fused-tail fallback improves the high fixed frontier.  Compare it '
            'against M1191 and M1210 before promotion.'
        )
    if best['negative_metric_count'] == 0:
        return (
            'Fused-tail fallback is safe but does not exceed the high fixed '
            'or M1210 frontier.  Stop this fallback substitution.'
        )
    return (
        'Fused-tail fallback is not safe.  Reject this proposal-family '
        'substitution.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    action_variants = policy_variants(args.fallback_scale)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(collect_dataset_examples(
                conn,
                args=args,
                dataset=dataset,
                action_variants=action_variants,
            ))
    examples = [
        example
        for dataset_row in dataset_rows
        for example in dataset_row['examples']
    ]
    names = feature_names(examples)
    baseline = summarize_action(examples, 'baseline')
    fixed = {
        'baseline': baseline,
        'high_top3_s0.10': summarize_action(examples, 'high'),
        'mid_top3_s0.075': summarize_action(examples, 'mid'),
        'low_fused_tail': summarize_action(examples, 'low'),
        'oracle_best3_actions': summarize_oracle(examples, ACTION_NAMES),
        'oracle_best4_with_baseline': summarize_oracle(
            examples,
            ('baseline', *ACTION_NAMES),
        ),
    }
    sources = {
        name: source_row(baseline=baseline, name=name, summary=summary)
        for name, summary in fixed.items()
    }
    for mode in parse_csv(args.harm_modes):
        cv = cross_validated_ordered_policy(
            examples,
            mode=mode,
            names=names,
        )
        name = f'fused_fallback_{mode}_logistic'
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=cv['summary'],
        )
        sources[name]['folds'] = cv['folds']
    output_json = args.output_json or (
        args.output_root / 'm1213_fused_tail_fallback_policy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1213_fused_tail_fallback_policy.md'
    )
    payload = {
        'config': {
            'fallback_scale': args.fallback_scale,
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'feature_count': len(names),
        'feature_names': names,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1213_fused_tail_fallback_policy_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
