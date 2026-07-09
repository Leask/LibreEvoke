#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_sae_common import write_json
from audit_m1110_candidate_score_profile_replay import (
    load_jsonl,
    metric_row,
    norm_scores,
)
from audit_m1111_profile_choice_oracle import aggregate, delta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1120 fine additive-alpha grid replay.',
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--max-alpha', type=float, default=0.75)
    parser.add_argument('--step', type=float, default=0.05)
    return parser.parse_args()


def alpha_values(max_alpha: float, step: float) -> list[float]:
    count = int(round(max_alpha / step))
    return [round(index * step, 6) for index in range(count + 1)]


def additive_scores(
    rows: Sequence[Mapping[str, Any]],
    *,
    alpha: float,
) -> dict[str, float]:
    lex = norm_scores(rows, 'lexical_score')
    atom = norm_scores(rows, 'atom_score')
    doc_ids = set(lex) | set(atom)
    return {
        doc_id: float(lex.get(doc_id, 0.0)) + alpha * float(atom.get(doc_id, 0.0))
        for doc_id in doc_ids
    }


def metric_for_alpha(
    rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
    *,
    alpha: float,
    top_k: int,
) -> dict[str, float]:
    labels = {str(row['doc_id']): int(row.get('label', 0)) for row in rows}
    ranked = [
        doc_id for doc_id, _score in sorted(
            additive_scores(rows, alpha=alpha).items(),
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


def load_data(
    candidate_glob: str,
    query_glob: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    query_meta: dict[str, dict[str, Any]] = {}
    for path in sorted(glob.glob(query_glob)):
        for row in load_jsonl(Path(path)):
            query_meta[f'{row["dataset"]}::{row["query_id"]}'] = row

    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(glob.glob(candidate_glob)):
        for row in load_jsonl(Path(path)):
            candidates[f'{row["dataset"]}::{row["query_id"]}'].append(row)
    return query_meta, candidates


def summarize_alpha(
    query_meta: Mapping[str, Mapping[str, Any]],
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    split: str,
    alpha: float,
    top_k: int,
) -> dict[str, Any]:
    by_dataset_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    for query_key, meta in query_meta.items():
        if meta.get('split') != split:
            continue
        by_dataset_rows[str(meta['dataset'])].append(
            metric_for_alpha(
                candidates.get(query_key, []),
                meta,
                alpha=alpha,
                top_k=top_k,
            )
        )
    by_dataset = {
        dataset: aggregate(rows)
        for dataset, rows in by_dataset_rows.items()
    }
    macro = aggregate([by_dataset[dataset] for dataset in sorted(by_dataset)])
    return {
        'alpha': alpha,
        'macro': macro,
        'by_dataset': by_dataset,
    }


def score(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    metrics = row['macro']
    return (
        metrics['map_at_100'],
        metrics['ndcg_at_10'],
        metrics['mrr_at_20'],
        metrics['recall_at_100'],
    )


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# ii42 M1120 Additive Alpha Fine Grid',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        f'- Train-selected alpha: `{payload["selected_alpha"]:.6f}`',
        f'- Heldout-best alpha: `{payload["heldout_best_alpha"]:.6f}`',
        '',
        '## Selected Heldout Delta',
        '',
        '| Baseline | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for baseline, metrics in payload['selected_heldout_delta'].items():
        lines.append(
            f'| `{baseline}` | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} |'
        )
    lines.extend([
        '',
        '## Heldout Grid',
        '',
        '| Alpha | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['heldout_grid']:
        metrics = row['macro']
        lines.append(
            f'| {row["alpha"]:.6f} | '
            f'{metrics["recall_at_100"]:.6f} | '
            f'{metrics["mrr_at_20"]:.6f} | '
            f'{metrics["ndcg_at_10"]:.6f} | '
            f'{metrics["map_at_100"]:.6f} |'
        )
    lines.extend([
        '',
        '## Per Dataset Selected Delta Versus Alpha 0.5',
        '',
        '| Dataset | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset, metrics in sorted(payload['selected_dataset_delta_vs_0.5'].items()):
        lines.append(
            f'| `{dataset}` | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def row_by_alpha(rows: Sequence[Mapping[str, Any]], alpha: float) -> Mapping[str, Any]:
    for row in rows:
        if abs(float(row['alpha']) - alpha) < 1.0e-9:
            return row
    raise KeyError(alpha)


def main() -> int:
    args = parse_args()
    query_meta, candidates = load_data(args.candidate_glob, args.query_glob)
    alphas = alpha_values(args.max_alpha, args.step)
    train_grid = [
        summarize_alpha(
            query_meta,
            candidates,
            split='train',
            alpha=alpha,
            top_k=args.top_k,
        )
        for alpha in alphas
    ]
    heldout_grid = [
        summarize_alpha(
            query_meta,
            candidates,
            split='heldout',
            alpha=alpha,
            top_k=args.top_k,
        )
        for alpha in alphas
    ]
    selected_train = max(train_grid, key=score)
    selected = row_by_alpha(heldout_grid, float(selected_train['alpha']))
    heldout_best = max(heldout_grid, key=score)
    alpha_0 = row_by_alpha(heldout_grid, 0.0)
    alpha_05 = row_by_alpha(heldout_grid, 0.5)
    selected_delta_vs_05 = delta(selected['macro'], alpha_05['macro'])
    selected_dataset_delta = {
        dataset: delta(metrics, alpha_05['by_dataset'][dataset])
        for dataset, metrics in selected['by_dataset'].items()
    }
    clean_dataset_count = sum(
        1 for metrics in selected_dataset_delta.values()
        if metrics['map_at_100'] >= 0.0
        and metrics['ndcg_at_10'] >= 0.0
    )
    verdict = 'promote_fixed_alpha_candidate' if (
        selected_delta_vs_05['map_at_100'] > 0.005
        and selected_delta_vs_05['ndcg_at_10'] > 0.005
        and selected_delta_vs_05['mrr_at_20'] > 0.005
        and selected_delta_vs_05['recall_at_100'] > -0.02
        and clean_dataset_count >= max(1, len(selected_dataset_delta) - 1)
    ) else 'do_not_promote_fixed_alpha'
    payload = {
        'schema': 'm1120_additive_alpha_fine_grid_v1',
        'alphas': alphas,
        'train_grid': train_grid,
        'heldout_grid': heldout_grid,
        'selected_alpha': selected['alpha'],
        'heldout_best_alpha': heldout_best['alpha'],
        'selected_heldout': selected,
        'selected_heldout_delta': {
            'lexical_alpha_0': delta(selected['macro'], alpha_0['macro']),
            'additive_alpha_0.5': selected_delta_vs_05,
        },
        'selected_dataset_delta_vs_0.5': selected_dataset_delta,
        'clean_dataset_count_vs_0.5': clean_dataset_count,
        'verdict': verdict,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
