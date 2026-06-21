#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from research_sae_m415_profile_router_audit import (
    METRICS,
    average,
    build_rules,
    evaluate_rule,
    objective,
    write_json,
)


DEFAULT_CANDIDATES = (
    'always_baseline_q32',
    'always_new_q48',
    'q48_if_q32_q48_overlap3_ge0p4',
    'q48_if_q32_q48_overlap10_ge0p7',
    'q48_if_q48_bm25_latent_overlap3_ge0p1',
    'q48_if_new_margin_ge0p222469',
    'q48_if_q48_fusion_top1_in_bm25_top1',
    'q48_if_q48_fusion_top1_in_bm25_top5',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sweep domain-gated q32/q48 router policies.',
    )
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--candidate-policy', action='append', default=[])
    parser.add_argument('--max-domain-regression', type=float, default=0.0)
    parser.add_argument('--topn', type=int, default=40)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_markdown(path: Path, payload: dict[str, Any], *, topn: int) -> None:
    lines = [
        '# M417 Domain-Gated Router Sweep',
        '',
        '## Summary',
        '',
        f"- Rows: {payload['row_count']}",
        f"- Domains: {', '.join(payload['domains'])}",
        f"- Max domain regression tolerance: {payload['max_domain_regression']}",
        '',
        '## Top Domain Policies',
        '',
        '| Policy | Objective | NDCG@10 | MRR@20 | MAP@100 | Recall@100 | q48 selected | Max domain regression | Strict pass |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['domain_policies'][:topn]:
        metrics = row['metrics']
        lines.append(
            '| '
            + ' | '.join([
                f"`{row['policy']}`",
                f"{row['objective']:.6f}",
                f"{metrics['ndcg@10']:.6f}",
                f"{metrics['mrr@20']:.6f}",
                f"{metrics['map@100']:.6f}",
                f"{metrics['recall@100']:.6f}",
                f"{row['selected_new_ratio']:.3f}",
                f"{row['max_domain_regression']:+.6f}",
                'yes' if row['passes_domain_regression_gate'] else 'no',
            ])
            + ' |',
        )

    lines.extend([
        '',
        '## Strict Passing Policies',
        '',
        '| Policy | Delta objective | Delta NDCG | Delta MRR | Delta MAP | Delta Recall | q48 selected |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    if payload['strict_passing_domain_policies']:
        baseline = payload['baseline_metrics']
        for row in payload['strict_passing_domain_policies'][:topn]:
            metrics = row['metrics']
            lines.append(
                '| '
                + ' | '.join([
                    f"`{row['policy']}`",
                    f"{row['objective'] - payload['baseline_objective']:+.6f}",
                    f"{metrics['ndcg@10'] - baseline['ndcg@10']:+.6f}",
                    f"{metrics['mrr@20'] - baseline['mrr@20']:+.6f}",
                    f"{metrics['map@100'] - baseline['map@100']:+.6f}",
                    f"{metrics['recall@100'] - baseline['recall@100']:+.6f}",
                    f"{row['selected_new_ratio']:.3f}",
                ])
                + ' |',
            )
    else:
        lines.append('| none |  |  |  |  |  |  |')

    lines.extend([
        '',
        '## Best Strict Policy Per Domain',
        '',
    ])
    if payload.get('best_strict_policy'):
        row = payload['best_strict_policy']
        for domain, detail in row['per_domain'].items():
            lines.extend([
                f'### {domain}',
                '',
                '| Metric | Delta |',
                '| --- | ---: |',
            ])
            for metric in METRICS:
                lines.append(f"| `{metric}` | {detail['deltas'][metric]:+.6f} |")
            lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric_deltas(metrics: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    return {
        metric: float(metrics[metric]) - float(baseline[metric])
        for metric in METRICS
    }


def min_domain_delta(per_domain: dict[str, Any]) -> float:
    values = [
        float(delta)
        for detail in per_domain.values()
        for delta in detail['deltas'].values()
    ]
    return min(values) if values else 0.0


def main() -> int:
    args = parse_args()
    rows = list(read_jsonl(args.rows))
    if not rows:
        raise ValueError(f'no rows in {args.rows}')
    domains = sorted({str(row['dataset']) for row in rows})
    rows_by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_domain[str(row['dataset'])].append(row)

    rules = build_rules(rows, has_cases=any(bool(row.get('is_case')) for row in rows))
    selectors = {name: selector for name, selector in rules}
    candidates = list(args.candidate_policy or DEFAULT_CANDIDATES)
    missing = [name for name in candidates if name not in selectors]
    if missing:
        raise KeyError(f'missing candidate policies: {missing}')

    baseline_metrics = evaluate_rule(
        rows,
        name='always_baseline_q32',
        selector=selectors['always_baseline_q32'],
    )['metrics']
    baseline_per_domain = {
        domain: evaluate_rule(
            domain_rows,
            name='always_baseline_q32',
            selector=selectors['always_baseline_q32'],
        )['metrics']
        for domain, domain_rows in sorted(rows_by_domain.items())
    }
    single_policy_metrics = {
        name: evaluate_rule(rows, name=name, selector=selectors[name])
        for name in candidates
    }

    domain_policy_rows: list[dict[str, Any]] = []
    for choices in product(candidates, repeat=len(domains)):
        mapping = dict(zip(domains, choices))

        def selector(row: dict[str, Any], mapping: dict[str, str] = mapping) -> bool:
            return bool(selectors[mapping[str(row['dataset'])]](row))

        name = 'domain_policy__' + '__'.join(
            f'{domain}={mapping[domain]}' for domain in domains
        )
        evaluated = evaluate_rule(rows, name=name, selector=selector)
        per_domain: dict[str, Any] = {}
        for domain, domain_rows in sorted(rows_by_domain.items()):
            selected = evaluate_rule(domain_rows, name=name, selector=selector)
            deltas = metric_deltas(selected['metrics'], baseline_per_domain[domain])
            per_domain[domain] = {
                'chosen_policy': mapping[domain],
                'deltas': deltas,
                'metrics': selected['metrics'],
                'objective': selected['objective'],
                'selected_new_ratio': selected['selected_new_ratio'],
            }
        max_regression = min_domain_delta(per_domain)
        evaluated['domain_mapping'] = mapping
        evaluated['per_domain'] = per_domain
        evaluated['max_domain_regression'] = max_regression
        evaluated['passes_aggregate_all_four'] = all(
            float(evaluated['metrics'][metric]) >= float(baseline_metrics[metric])
            for metric in METRICS
        )
        evaluated['passes_domain_regression_gate'] = (
            max_regression >= -float(args.max_domain_regression)
        )
        domain_policy_rows.append(evaluated)

    domain_policy_rows.sort(key=lambda row: float(row['objective']), reverse=True)
    strict = [
        row for row in domain_policy_rows
        if row['passes_aggregate_all_four'] and row['passes_domain_regression_gate']
    ]
    payload = {
        'baseline_metrics': baseline_metrics,
        'baseline_objective': objective(baseline_metrics),
        'baseline_per_domain': baseline_per_domain,
        'candidate_policies': candidates,
        'config': {
            'max_domain_regression': float(args.max_domain_regression),
            'rows': str(args.rows),
        },
        'domain_policies': domain_policy_rows,
        'domains': domains,
        'max_domain_regression': float(args.max_domain_regression),
        'row_count': len(rows),
        'single_policy_metrics': single_policy_metrics,
        'strict_passing_domain_policies': strict,
        'best_strict_policy': strict[0] if strict else None,
    }
    summary_path = args.output_root / 'm417_domain_gated_router_sweep_summary.json'
    md_path = args.output_root / 'm417_domain_gated_router_sweep.md'
    write_json(summary_path, payload)
    write_markdown(md_path, payload, topn=int(args.topn))
    print(json.dumps({
        'baseline_metrics': baseline_metrics,
        'best_domain_policy': domain_policy_rows[0],
        'best_strict_policy': strict[0] if strict else None,
        'output_md': str(md_path),
        'output_summary': str(summary_path),
        'strict_policy_count': len(strict),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
