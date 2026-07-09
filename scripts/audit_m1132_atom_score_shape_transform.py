#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from audit_m1110_candidate_score_profile_replay import (
    metric_row,
    norm_scores,
)
from audit_m1111_profile_choice_oracle import aggregate, delta
from audit_m1122_query_tradeoff import load_data, parse_alphas
from research_sae_common import write_json


METRICS = (
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1132 atom score shape transform audit.',
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--train-split', default='train')
    parser.add_argument('--eval-split', default='heldout')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--alphas', default='0.25,0.5,0.6,0.75')
    parser.add_argument(
        '--gammas',
        default='0.5,0.75,1.0,1.25,1.5,2.0,3.0',
        help='Comma-separated signed-power gamma values.',
    )
    return parser.parse_args()


def parse_floats(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(',') if item.strip()]
    if not values:
        raise ValueError('at least one value is required')
    return sorted(set(round(value, 6) for value in values))


def signed_power(value: float, gamma: float) -> float:
    if value == 0.0:
        return 0.0
    return math.copysign(abs(value) ** gamma, value)


def shaped_scores(
    rows: Sequence[Mapping[str, Any]],
    *,
    alpha: float,
    gamma: float,
) -> dict[str, float]:
    lex = norm_scores(rows, 'lexical_score')
    atom = norm_scores(rows, 'atom_score')
    doc_ids = set(lex) | set(atom)
    return {
        doc_id: (
            float(lex.get(doc_id, 0.0))
            + alpha * signed_power(float(atom.get(doc_id, 0.0)), gamma)
        )
        for doc_id in doc_ids
    }


def metric_for_shape(
    rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
    *,
    alpha: float,
    gamma: float,
    top_k: int,
) -> dict[str, float]:
    labels = {str(row['doc_id']): int(row.get('label', 0)) for row in rows}
    ranked = [
        doc_id for doc_id, _score in sorted(
            shaped_scores(rows, alpha=alpha, gamma=gamma).items(),
            key=lambda item: (float(item[1]), item[0]),
            reverse=True,
        )
    ]
    return metric_row(
        ranked,
        labels,
        relevant_count=int(meta.get('relevant_count', 0)),
        top_k=top_k,
    )


def metric_score(metrics: Mapping[str, float]) -> tuple[float, float, float, float]:
    return (
        float(metrics['map_at_100']),
        float(metrics['ndcg_at_10']),
        float(metrics['mrr_at_20']),
        float(metrics['recall_at_100']),
    )


def summarize_shape(
    query_meta: Mapping[str, Mapping[str, Any]],
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    split: str,
    alpha: float,
    gamma: float,
    top_k: int,
) -> dict[str, Any]:
    by_dataset_rows: dict[str, list[dict[str, float]]] = {}
    for query_key, meta in query_meta.items():
        if meta.get('split') != split:
            continue
        metrics = metric_for_shape(
            candidates.get(query_key, []),
            meta,
            alpha=alpha,
            gamma=gamma,
            top_k=top_k,
        )
        by_dataset_rows.setdefault(str(meta['dataset']), []).append(metrics)
    by_dataset = {
        dataset: aggregate(rows)
        for dataset, rows in sorted(by_dataset_rows.items())
    }
    macro = aggregate([by_dataset[dataset] for dataset in sorted(by_dataset)])
    return {
        'alpha': alpha,
        'gamma': gamma,
        'macro': macro,
        'by_dataset': by_dataset,
    }


def row_name(row: Mapping[str, Any]) -> str:
    return f'a{float(row["alpha"]):.2f}_g{float(row["gamma"]):.2f}'


def dataset_damage(
    row: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    damaged = {}
    for dataset, metrics in row['by_dataset'].items():
        diff = delta(metrics, baseline['by_dataset'][dataset])
        if any(float(diff[metric]) < -1.0e-12 for metric in METRICS):
            damaged[dataset] = diff
    return {
        'count': len(damaged),
        'datasets': damaged,
    }


def shape_grid(
    query_meta: Mapping[str, Mapping[str, Any]],
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    split: str,
    alphas: Sequence[float],
    gammas: Sequence[float],
    top_k: int,
) -> list[dict[str, Any]]:
    return [
        summarize_shape(
            query_meta,
            candidates,
            split=split,
            alpha=alpha,
            gamma=gamma,
            top_k=top_k,
        )
        for alpha in alphas
        for gamma in gammas
    ]


def find_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    alpha: float,
    gamma: float,
) -> Mapping[str, Any]:
    for row in rows:
        if (
            abs(float(row['alpha']) - alpha) < 1.0e-9
            and abs(float(row['gamma']) - gamma) < 1.0e-9
        ):
            return row
    raise KeyError((alpha, gamma))


def render_metric_row(metrics: Mapping[str, float]) -> str:
    return (
        f'{metrics["recall_at_100"]:.6f} | '
        f'{metrics["mrr_at_20"]:.6f} | '
        f'{metrics["ndcg_at_10"]:.6f} | '
        f'{metrics["map_at_100"]:.6f}'
    )


def render_delta_row(metrics: Mapping[str, float]) -> str:
    return (
        f'{metrics["recall_at_100"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f}'
    )


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    selected = payload['selected_eval']
    heldout_best = payload['heldout_best']
    lines = [
        '# ii42 M1132 Atom Score Shape Transform Audit',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        '## Selected Transform',
        '',
        f'- Train-selected: `{row_name(payload["selected_train"])}`',
        f'- Heldout-best: `{row_name(heldout_best)}`',
        '',
        '## Heldout Macro',
        '',
        '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
        f'| selected | {render_metric_row(selected["macro"])} |',
        f'| heldout-best | {render_metric_row(heldout_best["macro"])} |',
        f'| fixed a0.50 g1.00 | '
        f'{render_metric_row(payload["baseline_050"]["macro"])} |',
        f'| fixed a0.60 g1.00 | '
        f'{render_metric_row(payload["baseline_060"]["macro"])} |',
        '',
        '## Selected Delta',
        '',
        '| Baseline | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 | '
        'Damaged datasets |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for baseline_name in ('baseline_050', 'baseline_060'):
        comparison = payload['selected_comparisons'][baseline_name]
        lines.append(
            f'| `{baseline_name}` | '
            f'{render_delta_row(comparison["macro_delta"])} | '
            f'{comparison["dataset_damage"]["count"]} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    alphas = parse_alphas(args.alphas)
    gammas = parse_floats(args.gammas)
    query_meta, candidates = load_data(args.candidate_glob, args.query_glob)
    train_grid = shape_grid(
        query_meta,
        candidates,
        split=args.train_split,
        alphas=alphas,
        gammas=gammas,
        top_k=args.top_k,
    )
    eval_grid = shape_grid(
        query_meta,
        candidates,
        split=args.eval_split,
        alphas=alphas,
        gammas=gammas,
        top_k=args.top_k,
    )
    selected_train = max(train_grid, key=lambda row: metric_score(row['macro']))
    selected_eval = find_row(
        eval_grid,
        alpha=float(selected_train['alpha']),
        gamma=float(selected_train['gamma']),
    )
    heldout_best = max(eval_grid, key=lambda row: metric_score(row['macro']))
    baseline_050 = find_row(eval_grid, alpha=0.5, gamma=1.0)
    baseline_060 = find_row(eval_grid, alpha=0.6, gamma=1.0)
    selected_comparisons = {}
    for name, baseline in (
        ('baseline_050', baseline_050),
        ('baseline_060', baseline_060),
    ):
        selected_comparisons[name] = {
            'macro_delta': delta(selected_eval['macro'], baseline['macro']),
            'dataset_damage': dataset_damage(selected_eval, baseline),
        }
    delta_060 = selected_comparisons['baseline_060']['macro_delta']
    improves_060 = all(delta_060[metric] > 1.0e-12 for metric in METRICS)
    verdict = (
        'promote_score_shape_candidate'
        if improves_060
        else 'reject_score_shape_keep_fixed_band'
    )
    interpretation = (
        'A train-selected global atom-score shape beats fixed alpha 0.60 on '
        'all heldout macro metrics. This should be replayed on a broader '
        'native surface before changing the training objective.'
        if improves_060
        else 'The train-selected global atom-score shape does not beat fixed '
        'alpha 0.60 on all heldout macro metrics. This suggests that simple '
        'post-hoc score-shape wrappers are not enough; any next attempt '
        'should alter the training objective or candidate evidence itself.'
    )
    return {
        'schema': 'm1132_atom_score_shape_transform_v1',
        'train_split': args.train_split,
        'eval_split': args.eval_split,
        'top_k': args.top_k,
        'alphas': alphas,
        'gammas': gammas,
        'train_grid': train_grid,
        'eval_grid': eval_grid,
        'selected_train': selected_train,
        'selected_eval': selected_eval,
        'heldout_best': heldout_best,
        'baseline_050': baseline_050,
        'baseline_060': baseline_060,
        'selected_comparisons': selected_comparisons,
        'verdict': verdict,
        'interpretation': interpretation,
    }


def main() -> int:
    args = parse_args()
    payload = build_payload(args)
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
