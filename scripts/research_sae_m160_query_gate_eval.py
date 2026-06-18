#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_COMPONENT_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-latent-bm25-component-ablation-v1/'
    'beir-b2-broad-step12000-local',
)
METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
RAW_SOURCES = (
    'S0_sparse_dot',
    'S6_full_bm25',
    'S7_full_bm25_head_prune_0p01',
    'E3_idf_topk_a1_headq8',
    'E3_idf_topk_a1_headq12',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate posthoc query-level gates from M160 component rankings.',
    )
    parser.add_argument('--component-root', type=Path, default=DEFAULT_COMPONENT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--datasets', nargs='*')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--raw-sources', nargs='+', default=list(RAW_SOURCES))
    parser.add_argument(
        '--fallback-margin',
        type=float,
        default=0.22,
        help='Use sparse fallback when sparse has this relative top1 margin and alternatives do not.',
    )
    parser.add_argument(
        '--weak-alt-margin',
        type=float,
        default=0.08,
        help='Maximum alternative margin under which a confident sparse query falls back.',
    )
    parser.add_argument(
        '--jaccard-threshold',
        type=float,
        default=0.55,
        help='Top-10 agreement threshold below which a policy change is treated as material.',
    )
    parser.add_argument(
        '--margin-eps',
        type=float,
        default=0.03,
        help='Relative margin advantage needed to prefer one latent policy over another.',
    )
    return parser.parse_args()


def ranking_doc_ids(ranking: Sequence[Sequence[Any]], *, top_k: int) -> list[str]:
    return [str(item[0]) for item in ranking[:top_k]]


def average_precision_at(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for index, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / index
    return precision_sum / len(relevant)


def recall_at(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def mrr_at(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    for index, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for index, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal_hits = min(len(relevant), k)
    ideal = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / ideal if ideal > 0.0 else 0.0


def query_metrics(ranking: Sequence[Sequence[Any]], relevant: set[str], *, top_k: int) -> dict[str, float]:
    ranked_ids = ranking_doc_ids(ranking, top_k=top_k)
    return {
        'recall@100': recall_at(ranked_ids, relevant, 100),
        'mrr@20': mrr_at(ranked_ids, relevant, 20),
        'ndcg@10': ndcg_at(ranked_ids, relevant, 10),
        'map@100': average_precision_at(ranked_ids, relevant, 100),
    }


def mean_metrics(values: Iterable[dict[str, float]]) -> dict[str, float]:
    rows = list(values)
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)
        for metric in METRICS
    }


def evaluate_rows(rows: Sequence[dict[str, Any]], source: str, *, top_k: int) -> dict[str, float]:
    return mean_metrics(
        query_metrics(row[source], set(row.get('relevant', [])), top_k=top_k)
        for row in rows
        if source in row
    )


def relative_margin(row: dict[str, Any], source: str) -> float:
    ranking = row.get(source) or []
    if len(ranking) < 2:
        return 1.0 if ranking else 0.0
    top = float(ranking[0][1])
    second = float(ranking[1][1])
    return max(0.0, top - second) / max(abs(top), 1.0e-8)


def top_jaccard(row: dict[str, Any], left: str, right: str, *, k: int = 10) -> float:
    left_ids = set(ranking_doc_ids(row.get(left, []), top_k=k))
    right_ids = set(ranking_doc_ids(row.get(right, []), top_k=k))
    if not left_ids and not right_ids:
        return 1.0
    union = left_ids | right_ids
    return len(left_ids & right_ids) / len(union) if union else 0.0


def source_with_prefix(source: str, *, prefix: str) -> str:
    if not prefix:
        return source
    return f'bm25_{source}_score_fusion'


def choose_heuristic(
    row: dict[str, Any],
    *,
    prefix: str,
    args: argparse.Namespace,
) -> tuple[str, str]:
    sparse = source_with_prefix('S0_sparse_dot', prefix=prefix)
    full = source_with_prefix('S6_full_bm25', prefix=prefix)
    head = source_with_prefix('S7_full_bm25_head_prune_0p01', prefix=prefix)
    e3_h8 = source_with_prefix('E3_idf_topk_a1_headq8', prefix=prefix)
    e3_h12 = source_with_prefix('E3_idf_topk_a1_headq12', prefix=prefix)
    available = {name for name in (sparse, full, head, e3_h8, e3_h12) if name in row}
    if sparse not in available:
        first = sorted(available)[0]
        return first, 'missing_sparse'

    e3 = e3_h12 if relative_margin(row, e3_h12) > relative_margin(row, e3_h8) else e3_h8
    e3 = e3 if e3 in available else (e3_h8 if e3_h8 in available else head)
    full = full if full in available else sparse
    head = head if head in available else full

    sparse_margin = relative_margin(row, sparse)
    head_margin = relative_margin(row, head)
    e3_margin = relative_margin(row, e3)
    if (
        sparse_margin >= args.fallback_margin
        and max(head_margin, e3_margin) <= args.weak_alt_margin
    ):
        return sparse, 'confident_sparse_weak_latent'

    head_jaccard = top_jaccard(row, full, head)
    e3_jaccard = top_jaccard(row, full, e3)
    if head_jaccard < args.jaccard_threshold and head_margin >= e3_margin - args.margin_eps:
        return head, 'head_prune_changes_top10'
    if e3_jaccard < args.jaccard_threshold and e3_margin >= head_margin - args.margin_eps:
        return e3, 'idf_topk_changes_top10'
    if e3_margin >= max(relative_margin(row, full), head_margin) + args.margin_eps:
        return e3, 'idf_topk_margin'
    if head_margin >= max(relative_margin(row, full), e3_margin) + args.margin_eps:
        return head, 'head_prune_margin'
    return full, 'full_bm25_default'


def choose_oracle(
    row: dict[str, Any],
    sources: Sequence[str],
    *,
    top_k: int,
) -> tuple[str, str]:
    relevant = set(row.get('relevant', []))
    best_name = ''
    best_key = (-1.0, -1.0, -1.0, -1.0)
    for source in sources:
        if source not in row:
            continue
        metrics = query_metrics(row[source], relevant, top_k=top_k)
        key = tuple(metrics[metric] for metric in ('ndcg@10', 'map@100', 'mrr@20', 'recall@100'))
        if key > best_key:
            best_key = key
            best_name = source
    return best_name, 'oracle_best_query_metric'


def evaluate_gate(
    rows: Sequence[dict[str, Any]],
    *,
    name: str,
    chooser: Any,
    top_k: int,
) -> dict[str, Any]:
    rankings = []
    choices: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    query_rows = []
    for row in rows:
        source, reason = chooser(row)
        if not source or source not in row:
            continue
        choices[source] += 1
        reasons[reason] += 1
        rankings.append(query_metrics(row[source], set(row.get('relevant', [])), top_k=top_k))
        query_rows.append(
            {
                'query_id': row.get('query_id'),
                'source': source,
                'reason': reason,
            },
        )
    return {
        'name': name,
        'metrics': mean_metrics(rankings),
        'choice_counts': dict(sorted(choices.items())),
        'reason_counts': dict(sorted(reasons.items())),
        'query_choices': query_rows,
    }


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_dataset_dirs(root: Path, names: Sequence[str] | None) -> list[Path]:
    if names:
        return [root / name for name in names]
    return sorted(
        path for path in root.iterdir()
        if path.is_dir() and (path / 'm160_latent_bm25_component_rankings.jsonl').exists()
    )


def metric_deltas(metrics: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    return {
        metric: float(metrics.get(metric, 0.0)) - float(baseline.get(metric, 0.0))
        for metric in METRICS
    }


def macro_mean(dataset_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    policy_names = sorted(
        {
            name
            for dataset in dataset_results
            for name in dataset['policies']
        },
    )
    out: dict[str, Any] = {}
    for name in policy_names:
        rows = [
            dataset['policies'][name]['metrics']
            for dataset in dataset_results
            if name in dataset['policies']
        ]
        out[name] = mean_metrics(rows)
    return out


def format_metric(value: float) -> str:
    return f'{value:.6f}'


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M160 Query-Level Gate Evaluation',
        '',
        f"- `component_root`: `{payload['component_root']}`",
        '',
        '## Macro Metrics',
        '',
        '| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Delta NDCG vs sparse | Delta MAP vs sparse |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    macro = payload['macro_metrics']
    baseline = macro.get('raw:S0_sparse_dot') or next(iter(macro.values()))
    for name, metrics in sorted(macro.items()):
        delta = metric_deltas(metrics, baseline)
        lines.append(
            f"| `{name}` | {format_metric(metrics['recall@100'])} | "
            f"{format_metric(metrics['mrr@20'])} | {format_metric(metrics['ndcg@10'])} | "
            f"{format_metric(metrics['map@100'])} | {delta['ndcg@10']:+.6f} | "
            f"{delta['map@100']:+.6f} |"
        )

    lines.extend(['', '## Dataset Metrics', ''])
    for dataset in payload['datasets']:
        lines.extend(
            [
                f"### {dataset['dataset']}",
                '',
                '| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Choices |',
                '| --- | ---: | ---: | ---: | ---: | ---: |',
            ],
        )
        for name, row in sorted(dataset['policies'].items()):
            metrics = row['metrics']
            choices = sum(row.get('choice_counts', {}).values())
            lines.append(
                f"| `{name}` | {format_metric(metrics['recall@100'])} | "
                f"{format_metric(metrics['mrr@20'])} | {format_metric(metrics['ndcg@10'])} | "
                f"{format_metric(metrics['map@100'])} | {choices} |"
            )
        lines.extend(['', 'Gate choice counts:'])
        for name, row in sorted(dataset['policies'].items()):
            if row.get('choice_counts'):
                lines.append(f"- `{name}`: `{row['choice_counts']}`")
        lines.append('')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    component_root = args.component_root
    output_json = args.output_json or component_root / 'query_gate' / 'm160_query_gate_eval.json'
    output_md = args.output_md or output_json.with_suffix('.md')
    output_json.parent.mkdir(parents=True, exist_ok=True)

    dataset_results = []
    for dataset_dir in find_dataset_dirs(component_root, args.datasets):
        ranking_path = dataset_dir / 'm160_latent_bm25_component_rankings.jsonl'
        rows = load_rows(ranking_path)
        available = set(rows[0].keys()) if rows else set()
        raw_sources = [source for source in args.raw_sources if source in available]
        fusion_sources = [
            source_with_prefix(source, prefix='fusion')
            for source in args.raw_sources
            if source_with_prefix(source, prefix='fusion') in available
        ]

        policies: dict[str, Any] = {}
        for source in raw_sources:
            policies[f'raw:{source}'] = {
                'metrics': evaluate_rows(rows, source, top_k=args.top_k),
                'choice_counts': {},
                'reason_counts': {},
            }
        for source in fusion_sources:
            policies[f'fusion:{source}'] = {
                'metrics': evaluate_rows(rows, source, top_k=args.top_k),
                'choice_counts': {},
                'reason_counts': {},
            }

        raw_oracle = evaluate_gate(
            rows,
            name='raw:oracle',
            top_k=args.top_k,
            chooser=lambda row, sources=raw_sources: choose_oracle(
                row,
                sources,
                top_k=args.top_k,
            ),
        )
        policies[raw_oracle['name']] = raw_oracle
        raw_heuristic = evaluate_gate(
            rows,
            name='raw:heuristic_query_gate',
            top_k=args.top_k,
            chooser=lambda row: choose_heuristic(row, prefix='', args=args),
        )
        policies[raw_heuristic['name']] = raw_heuristic

        if fusion_sources:
            fusion_oracle = evaluate_gate(
                rows,
                name='fusion:oracle',
                top_k=args.top_k,
                chooser=lambda row, sources=fusion_sources: choose_oracle(
                    row,
                    sources,
                    top_k=args.top_k,
                ),
            )
            policies[fusion_oracle['name']] = fusion_oracle
            fusion_heuristic = evaluate_gate(
                rows,
                name='fusion:heuristic_query_gate',
                top_k=args.top_k,
                chooser=lambda row: choose_heuristic(row, prefix='fusion', args=args),
            )
            policies[fusion_heuristic['name']] = fusion_heuristic

        dataset_results.append(
            {
                'dataset': dataset_dir.name,
                'ranking_path': str(ranking_path),
                'query_count': len(rows),
                'policies': policies,
            },
        )

    payload = {
        'component_root': str(component_root),
        'datasets': dataset_results,
        'macro_metrics': macro_mean(dataset_results),
        'config': {
            'top_k': args.top_k,
            'raw_sources': args.raw_sources,
            'fallback_margin': args.fallback_margin,
            'weak_alt_margin': args.weak_alt_margin,
            'jaccard_threshold': args.jaccard_threshold,
            'margin_eps': args.margin_eps,
        },
    }
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    write_markdown(payload, output_md)
    print(f'wrote {output_json}')
    print(f'wrote {output_md}')


if __name__ == '__main__':
    main()
