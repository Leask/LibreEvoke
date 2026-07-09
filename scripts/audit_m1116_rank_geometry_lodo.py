#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_sae_common import write_json
from audit_m1111_profile_choice_oracle import aggregate, delta
from train_m1115_rank_geometry_profile_selector import (
    FEATURES,
    aggregate_selected,
    choose_threshold,
    load_traces,
    probabilities,
    selected_counts,
    train_logistic,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1116 leave-dataset-out rank-geometry validation.',
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=600)
    parser.add_argument('--learning-rate', type=float, default=0.08)
    parser.add_argument('--l2', type=float, default=0.02)
    return parser.parse_args()


def evaluate_rows(
    traces: Sequence[Mapping[str, Any]],
    probs: Sequence[float],
    *,
    threshold: float,
) -> dict[str, Any]:
    base = aggregate([trace['base'] for trace in traces])
    alternate = aggregate([trace['alternate'] for trace in traces])
    selector = aggregate_selected(traces, probs, threshold=threshold)
    oracle = aggregate([
        trace['alternate'] if trace['alt_label'] else trace['base']
        for trace in traces
    ])
    return {
        'query_count': len(traces),
        'base': base,
        'alternate': alternate,
        'selector': selector,
        'oracle': oracle,
        'selector_delta_vs_base': delta(selector, base),
        'selected_counts': selected_counts(traces, probs, threshold=threshold),
    }


def macro(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    return aggregate([row['selector_delta_vs_base'] for row in rows])


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# ii42 M1116 Rank-Geometry Leave-Dataset-Out Validation',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        '## LODO Selector Delta Versus Base',
        '',
        '| Dataset | Queries | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 | '
        'Alt Rate | Alt Precision |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in sorted(payload['leave_dataset_out'].items()):
        metrics = row['selector_delta_vs_base']
        selected = row['selected_counts']
        lines.append(
            f'| `{dataset}` | {row["query_count"]} | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} | '
            f'{selected["selected_alt_rate"]:.6f} | '
            f'{selected["selected_alt_precision"]:.6f} |'
        )
    lines.extend([
        '',
        '## Macro Delta',
        '',
        '| dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| ---: | ---: | ---: | ---: |',
    ])
    metrics = payload['macro_delta_vs_base']
    lines.append(
        f'| {metrics["recall_at_100"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} |'
    )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def verdict_and_interpretation(
    rows: Mapping[str, Mapping[str, Any]],
    macro_delta: Mapping[str, float],
) -> tuple[str, str]:
    stable_rows = sum(
        1 for row in rows.values()
        if row['selector_delta_vs_base']['map_at_100'] >= 0.0
        and row['selector_delta_vs_base']['ndcg_at_10'] >= 0.0
    )
    if (
        macro_delta['map_at_100'] > 0.001
        and macro_delta['ndcg_at_10'] >= 0.0
        and macro_delta['mrr_at_20'] >= 0.0
        and macro_delta['recall_at_100'] >= 0.0
        and stable_rows >= max(1, len(rows) - 1)
    ):
        return (
            'pass_scale_profile_selector',
            'The selector keeps positive macro movement under leave-dataset-out '
            'pressure. It is worth scaling as a candidate profile policy, '
            'but still requires broader native validation.',
        )
    return (
        'fail_lodo_instability',
        'The selector does not survive leave-dataset-out pressure cleanly. '
        'Treat M1115 as a local signal, not a scalable policy.',
    )


def main() -> int:
    args = parse_args()
    traces = load_traces(args)
    datasets = sorted({str(trace['dataset']) for trace in traces})
    output: dict[str, dict[str, Any]] = {}
    for dataset in datasets:
        train_traces = [
            trace for trace in traces
            if trace['split'] == 'train'
            and str(trace['dataset']) != dataset
        ]
        eval_traces = [
            trace for trace in traces
            if trace['split'] == 'heldout'
            and str(trace['dataset']) == dataset
        ]
        weights, bias, means, scales = train_logistic(
            train_traces,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            l2=args.l2,
        )
        train_probs = probabilities(train_traces, weights, bias, means, scales)
        threshold, _train_metrics = choose_threshold(train_traces, train_probs)
        eval_probs = probabilities(eval_traces, weights, bias, means, scales)
        row = evaluate_rows(eval_traces, eval_probs, threshold=threshold)
        row['threshold'] = threshold
        row['weights'] = dict(zip(FEATURES, weights, strict=True))
        output[dataset] = row
    macro_delta = macro(list(output.values()))
    verdict, interpretation = verdict_and_interpretation(output, macro_delta)
    payload = {
        'schema': 'm1116_rank_geometry_lodo_v1',
        'features': list(FEATURES),
        'leave_dataset_out': output,
        'macro_delta_vs_base': macro_delta,
        'verdict': verdict,
        'interpretation': interpretation,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
