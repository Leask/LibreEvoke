#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import glob
import math
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from audit_m1110_candidate_score_profile_replay import (
    METRICS,
    load_jsonl,
    metric_row,
    norm_scores,
)
from research_sae_common import write_json


FEATURES = (
    'candidate_count',
    'positive_candidate_count',
    'lex_atom_corr',
    'lex_atom_overlap_10',
    'lex_atom_overlap_50',
    'lex_atom_overlap_100',
    'lex_top1_atom_rank',
    'atom_top1_lex_rank',
    'lex_gap_top1_top10',
    'atom_gap_top1_top10',
    'best_pos_lex_rank',
    'best_pos_atom_rank',
    'best_pos_lex_frac',
    'best_pos_atom_frac',
    'lex_top1_label',
    'atom_top1_label',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1122 query-level atom-pressure tradeoff audit.',
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--split', default='heldout')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--alphas',
        default='0,0.25,0.3,0.5,0.75',
        help='Comma-separated additive atom alphas.',
    )
    return parser.parse_args()


def parse_alphas(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(',') if item.strip()]
    if not values:
        raise ValueError('at least one alpha is required')
    return sorted(set(round(value, 6) for value in values))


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


def rank_docs(scores: Mapping[str, float]) -> list[str]:
    return [
        doc_id for doc_id, _score in sorted(
            scores.items(),
            key=lambda item: (float(item[1]), item[0]),
            reverse=True,
        )
    ]


def metrics_for_alpha(
    rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
    *,
    alpha: float,
    top_k: int,
) -> tuple[dict[str, float], list[str]]:
    labels = {str(row['doc_id']): int(row.get('label', 0)) for row in rows}
    ranked = rank_docs(additive_scores(rows, alpha=alpha))
    metrics = metric_row(
        ranked,
        labels,
        relevant_count=int(meta.get('relevant_count', 0)),
        top_k=top_k,
    )
    return metrics, ranked


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    mx = mean(xs)
    my = mean(ys)
    numerator = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    x_den = math.sqrt(sum((x - mx) ** 2 for x in xs))
    y_den = math.sqrt(sum((y - my) ** 2 for y in ys))
    if x_den <= 0.0 or y_den <= 0.0:
        return 0.0
    return float(numerator / (x_den * y_den))


def first_relevant_rank(
    ranked: Sequence[str],
    labels: Mapping[str, int],
) -> float:
    for index, doc_id in enumerate(ranked, start=1):
        if labels.get(doc_id, 0):
            return float(index)
    return float(len(ranked) + 1)


def rank_lookup(ranked: Sequence[str]) -> dict[str, int]:
    return {doc_id: index for index, doc_id in enumerate(ranked, start=1)}


def overlap_at(left: Sequence[str], right: Sequence[str], k: int) -> float:
    if k <= 0:
        return 0.0
    left_top = set(left[:k])
    right_top = set(right[:k])
    denominator = max(1, min(k, len(left_top), len(right_top)))
    return float(len(left_top & right_top) / denominator)


def gap_top1_topk(scores: Mapping[str, float], ranked: Sequence[str], k: int) -> float:
    if not ranked:
        return 0.0
    top_score = float(scores.get(ranked[0], 0.0))
    tail_index = min(max(1, k), len(ranked)) - 1
    tail_score = float(scores.get(ranked[tail_index], 0.0))
    return top_score - tail_score


def feature_row(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    labels = {str(row['doc_id']): int(row.get('label', 0)) for row in rows}
    lex = norm_scores(rows, 'lexical_score')
    atom = norm_scores(rows, 'atom_score')
    doc_ids = sorted(set(lex) | set(atom))
    lex_ranked = rank_docs(lex)
    atom_ranked = rank_docs(atom)
    lex_ranks = rank_lookup(lex_ranked)
    atom_ranks = rank_lookup(atom_ranked)
    positive_doc_ids = [doc_id for doc_id in doc_ids if labels.get(doc_id, 0)]
    max_lex = max((lex.get(doc_id, 0.0) for doc_id in doc_ids), default=0.0)
    max_atom = max((atom.get(doc_id, 0.0) for doc_id in doc_ids), default=0.0)
    best_pos_lex = max(
        (lex.get(doc_id, 0.0) for doc_id in positive_doc_ids),
        default=0.0,
    )
    best_pos_atom = max(
        (atom.get(doc_id, 0.0) for doc_id in positive_doc_ids),
        default=0.0,
    )
    return {
        'candidate_count': float(len(rows)),
        'positive_candidate_count': float(len(positive_doc_ids)),
        'lex_atom_corr': pearson(
            [lex.get(doc_id, 0.0) for doc_id in doc_ids],
            [atom.get(doc_id, 0.0) for doc_id in doc_ids],
        ),
        'lex_atom_overlap_10': overlap_at(lex_ranked, atom_ranked, 10),
        'lex_atom_overlap_50': overlap_at(lex_ranked, atom_ranked, 50),
        'lex_atom_overlap_100': overlap_at(lex_ranked, atom_ranked, 100),
        'lex_top1_atom_rank': (
            float(atom_ranks.get(lex_ranked[0], len(atom_ranked) + 1))
            if lex_ranked else 0.0
        ),
        'atom_top1_lex_rank': (
            float(lex_ranks.get(atom_ranked[0], len(lex_ranked) + 1))
            if atom_ranked else 0.0
        ),
        'lex_gap_top1_top10': gap_top1_topk(lex, lex_ranked, 10),
        'atom_gap_top1_top10': gap_top1_topk(atom, atom_ranked, 10),
        'best_pos_lex_rank': first_relevant_rank(lex_ranked, labels),
        'best_pos_atom_rank': first_relevant_rank(atom_ranked, labels),
        'best_pos_lex_frac': float(best_pos_lex / max_lex) if max_lex > 0 else 0.0,
        'best_pos_atom_frac': (
            float(best_pos_atom / max_atom) if max_atom > 0 else 0.0
        ),
        'lex_top1_label': float(labels.get(lex_ranked[0], 0)) if lex_ranked else 0.0,
        'atom_top1_label': (
            float(labels.get(atom_ranked[0], 0)) if atom_ranked else 0.0
        ),
    }


def metric_delta(
    left: Mapping[str, float],
    right: Mapping[str, float],
) -> dict[str, float]:
    return {
        metric: float(left.get(metric, 0.0)) - float(right.get(metric, 0.0))
        for metric in METRICS
    }


def average(rows: Sequence[Mapping[str, float]], key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(float(row.get(key, 0.0)) for row in rows) / len(rows))


def classify_delta(delta: Mapping[str, float], *, eps: float = 1.0e-12) -> str:
    recall_gain = delta['recall_at_100'] > eps
    top_damage = (
        delta['mrr_at_20'] < -eps
        or delta['ndcg_at_10'] < -eps
        or delta['map_at_100'] < -eps
    )
    top_gain = (
        delta['mrr_at_20'] > eps
        or delta['ndcg_at_10'] > eps
        or delta['map_at_100'] > eps
    )
    if recall_gain and not top_damage:
        return 'clean_recall_gain'
    if recall_gain and top_damage:
        return 'mixed_gain_damage'
    if not recall_gain and top_damage:
        return 'pure_top_damage'
    if top_gain:
        return 'top_gain_no_recall'
    return 'unchanged'


def summarize_transition(
    rows: Sequence[Mapping[str, Any]],
    *,
    left_alpha: float,
    right_alpha: float,
) -> dict[str, Any]:
    deltas = [
        metric_delta(row['metrics'][right_alpha], row['metrics'][left_alpha])
        for row in rows
    ]
    class_counts = Counter(
        classify_delta(delta)
        for delta in deltas
    )
    by_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    feature_by_class: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row, delta in zip(rows, deltas):
        klass = classify_delta(delta)
        by_dataset[str(row['dataset'])][klass] += 1
        feature_by_class[klass].append(row['features'])
    return {
        'left_alpha': left_alpha,
        'right_alpha': right_alpha,
        'query_count': len(rows),
        'macro_delta': {
            metric: average(deltas, metric)
            for metric in METRICS
        },
        'class_counts': dict(sorted(class_counts.items())),
        'by_dataset_class_counts': {
            dataset: dict(sorted(counter.items()))
            for dataset, counter in sorted(by_dataset.items())
        },
        'feature_means_by_class': {
            klass: {
                feature: average(feature_rows, feature)
                for feature in FEATURES
            }
            for klass, feature_rows in sorted(feature_by_class.items())
        },
    }


def best_alpha(
    metrics_by_alpha: Mapping[float, Mapping[str, float]],
) -> float:
    def key(alpha: float) -> tuple[float, float, float, float]:
        metrics = metrics_by_alpha[alpha]
        return (
            metrics['map_at_100'],
            metrics['ndcg_at_10'],
            metrics['mrr_at_20'],
            metrics['recall_at_100'],
        )

    return max(metrics_by_alpha, key=key)


def build_payload(
    query_meta: Mapping[str, Mapping[str, Any]],
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    split: str,
    alphas: Sequence[float],
    top_k: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    best_counts: Counter[str] = Counter()
    for query_key, meta in sorted(query_meta.items()):
        if meta.get('split') != split:
            continue
        candidate_rows = candidates.get(query_key, [])
        metrics_by_alpha: dict[float, dict[str, float]] = {}
        ranks_by_alpha: dict[float, list[str]] = {}
        for alpha in alphas:
            metrics, ranked = metrics_for_alpha(
                candidate_rows,
                meta,
                alpha=alpha,
                top_k=top_k,
            )
            metrics_by_alpha[alpha] = metrics
            ranks_by_alpha[alpha] = ranked
        best = best_alpha(metrics_by_alpha)
        best_counts[f'{best:.6f}'] += 1
        rows.append({
            'query_key': query_key,
            'dataset': meta['dataset'],
            'query_id': meta['query_id'],
            'metrics': metrics_by_alpha,
            'features': feature_row(candidate_rows),
            'best_alpha': best,
        })
    transitions = []
    for left, right in zip(alphas, alphas[1:]):
        transitions.append(
            summarize_transition(rows, left_alpha=left, right_alpha=right)
        )
    return {
        'schema': 'm1122_query_tradeoff_v1',
        'split': split,
        'top_k': top_k,
        'alphas': list(alphas),
        'query_count': len(rows),
        'best_alpha_counts': dict(sorted(best_counts.items())),
        'transitions': transitions,
    }


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# ii42 M1122 Query-Level Atom-Pressure Tradeoff Audit',
        '',
        f'- Split: `{payload["split"]}`',
        f'- Query count: `{payload["query_count"]}`',
        f'- Alphas: `{payload["alphas"]}`',
        '',
        '## Best Alpha Counts',
        '',
        '| Alpha | Queries |',
        '| ---: | ---: |',
    ]
    for alpha, count in payload['best_alpha_counts'].items():
        lines.append(f'| {float(alpha):.6f} | {count} |')
    lines.extend([
        '',
        '## Transition Summary',
        '',
        '| Transition | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 | Classes |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in payload['transitions']:
        delta = row['macro_delta']
        classes = ', '.join(
            f'{name}:{count}'
            for name, count in row['class_counts'].items()
        )
        lines.append(
            f'| {row["left_alpha"]:.2f} -> {row["right_alpha"]:.2f} | '
            f'{delta["recall_at_100"]:+.6f} | '
            f'{delta["mrr_at_20"]:+.6f} | '
            f'{delta["ndcg_at_10"]:+.6f} | '
            f'{delta["map_at_100"]:+.6f} | '
            f'{classes} |'
        )
    lines.extend([
        '',
        '## Dataset Class Counts',
        '',
    ])
    for row in payload['transitions']:
        lines.extend([
            f'### {row["left_alpha"]:.2f} -> {row["right_alpha"]:.2f}',
            '',
            '| Dataset | clean_recall_gain | mixed_gain_damage | pure_top_damage | '
            'top_gain_no_recall | unchanged |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ])
        for dataset, counts in row['by_dataset_class_counts'].items():
            lines.append(
                f'| `{dataset}` | '
                f'{counts.get("clean_recall_gain", 0)} | '
                f'{counts.get("mixed_gain_damage", 0)} | '
                f'{counts.get("pure_top_damage", 0)} | '
                f'{counts.get("top_gain_no_recall", 0)} | '
                f'{counts.get("unchanged", 0)} |'
            )
        lines.append('')
    path.write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    alphas = parse_alphas(args.alphas)
    query_meta, candidates = load_data(args.candidate_glob, args.query_glob)
    payload = build_payload(
        query_meta,
        candidates,
        split=args.split,
        alphas=alphas,
        top_k=args.top_k,
    )
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
