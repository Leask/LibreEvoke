#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable, Sequence


DEFAULT_BASELINE_RUN = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-b24-step7000-m311-v1',
)
DEFAULT_CANDIDATE_RUN = Path(
    '/home/huoju/leask/runs/'
    'ii42-rlt-sae-q1data-h160-soup-b625-fusion-weight-bm25w0p46-m311-v1',
)
DEFAULT_OUTPUT_ROOT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-m311-bootstrap-audit-v1',
)
DATASETS = ('scifact', 'nfcorpus', 'fiqa')
METRICS = ('mrr@20', 'ndcg@10', 'recall@100', 'map@100')
POLICY = 'bm25_latent_bm25_score_fusion'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Paired bootstrap and per-query audit for Q1 M311 rankings.',
    )
    parser.add_argument('--baseline-run', type=Path, default=DEFAULT_BASELINE_RUN)
    parser.add_argument('--candidate-run', type=Path, default=DEFAULT_CANDIDATE_RUN)
    parser.add_argument('--baseline-label', default='step7000')
    parser.add_argument('--candidate-label', default='soup_b625_bm25w0p46')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--policy', default=POLICY)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--bootstrap-samples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--top-query-count', type=int, default=30)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def ranking_metrics(
    ranked_doc_ids: Sequence[str],
    relevant: set[str],
    *,
    ks: Sequence[int] = (10, 20, 100),
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    rel_count = max(1, len(relevant))
    for k in ks:
        top = list(ranked_doc_ids[:k])
        hits = [1.0 if doc_id in relevant else 0.0 for doc_id in top]
        metrics[f'recall@{k}'] = sum(hits) / rel_count
        if k in (10, 20):
            rr = 0.0
            for index, hit in enumerate(hits, start=1):
                if hit:
                    rr = 1.0 / index
                    break
            metrics[f'mrr@{k}'] = rr
    top10 = list(ranked_doc_ids[:10])
    dcg = 0.0
    for index, doc_id in enumerate(top10, start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, min(len(relevant), 10) + 1)
    )
    metrics['ndcg@10'] = dcg / ideal if ideal > 0.0 else 0.0
    precision_sum = 0.0
    hits_so_far = 0.0
    for index, doc_id in enumerate(ranked_doc_ids[:100], start=1):
        if doc_id in relevant:
            hits_so_far += 1.0
            precision_sum += hits_so_far / index
    metrics['map@100'] = precision_sum / rel_count
    return metrics


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * p
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    frac = position - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def rank_of_first_relevant(ranking: Sequence[tuple[str, float]], relevant: set[str]) -> int | None:
    for index, (doc_id, _score) in enumerate(ranking, start=1):
        if str(doc_id) in relevant:
            return index
    return None


def load_run(
    run_root: Path,
    *,
    datasets: Sequence[str],
    policy: str,
) -> dict[str, dict[str, dict[str, Any]]]:
    output: dict[str, dict[str, dict[str, Any]]] = {}
    for dataset in datasets:
        path = run_root / dataset / 'eval' / 'm311_full_corpus_latent_bm25_rankings.jsonl'
        if not path.exists():
            raise FileNotFoundError(path)
        dataset_rows: dict[str, dict[str, Any]] = {}
        for row in read_jsonl(path):
            query_id = str(row['query_id'])
            ranking = row.get(policy)
            if ranking is None:
                raise KeyError(f'{path} missing policy {policy!r}')
            relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
            ranked_ids = [str(doc_id) for doc_id, _score in ranking]
            metrics = ranking_metrics(ranked_ids, relevant)
            dataset_rows[query_id] = {
                'dataset': dataset,
                'query_id': query_id,
                'query_text': str(row.get('query_text') or ''),
                'relevant': sorted(relevant),
                'metrics': metrics,
                'first_relevant_rank': rank_of_first_relevant(ranking, relevant),
                'top10': ranked_ids[:10],
                'top20': ranked_ids[:20],
            }
        output[dataset] = dataset_rows
    return output


def per_dataset_means(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['dataset'])].append(row)
    result: dict[str, dict[str, float]] = {}
    for dataset, dataset_rows in grouped.items():
        result[dataset] = {
            metric: mean([float(row['metrics'][metric]) for row in dataset_rows])
            for metric in METRICS
        }
    return result


def macro_metrics(per_dataset: dict[str, dict[str, float]], datasets: Sequence[str]) -> dict[str, float]:
    return {
        metric: mean([float(per_dataset[dataset][metric]) for dataset in datasets])
        for metric in METRICS
    }


def paired_rows(
    baseline: dict[str, dict[str, dict[str, Any]]],
    candidate: dict[str, dict[str, dict[str, Any]]],
    *,
    datasets: Sequence[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        baseline_ids = set(baseline[dataset])
        candidate_ids = set(candidate[dataset])
        if baseline_ids != candidate_ids:
            missing_candidate = sorted(baseline_ids - candidate_ids)[:5]
            missing_baseline = sorted(candidate_ids - baseline_ids)[:5]
            raise ValueError(
                f'query mismatch for {dataset}: '
                f'missing_candidate={missing_candidate} '
                f'missing_baseline={missing_baseline}'
            )
        for query_id in sorted(baseline_ids):
            left = baseline[dataset][query_id]
            right = candidate[dataset][query_id]
            delta = {
                metric: float(right['metrics'][metric]) - float(left['metrics'][metric])
                for metric in METRICS
            }
            rows.append({
                'dataset': dataset,
                'query_id': query_id,
                'query_text': right.get('query_text') or left.get('query_text') or '',
                'relevant': right['relevant'],
                'baseline': left,
                'candidate': right,
                'delta': delta,
                'objective_delta': (
                    delta['mrr@20']
                    + delta['ndcg@10']
                    + delta['map@100']
                    + 0.5 * delta['recall@100']
                ),
            })
    return rows


def bootstrap_macro_deltas(
    rows: Sequence[dict[str, Any]],
    *,
    datasets: Sequence[str],
    samples: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row['dataset'])].append(row)
    distributions: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for _sample_index in range(samples):
        dataset_means: dict[str, dict[str, float]] = {}
        for dataset in datasets:
            source = by_dataset[dataset]
            picked = [source[rng.randrange(len(source))] for _ in range(len(source))]
            dataset_means[dataset] = {
                metric: mean([float(row['delta'][metric]) for row in picked])
                for metric in METRICS
            }
        for metric in METRICS:
            distributions[metric].append(
                mean([dataset_means[dataset][metric] for dataset in datasets]),
            )
    result: dict[str, dict[str, float]] = {}
    for metric, values in distributions.items():
        result[metric] = {
            'mean': mean(values),
            'ci95_low': percentile(values, 0.025),
            'ci95_high': percentile(values, 0.975),
            'p_delta_gt_0': sum(1 for value in values if value > 0.0) / len(values),
            'p_delta_lt_0': sum(1 for value in values if value < 0.0) / len(values),
        }
    return result


def win_loss_summary(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for metric in METRICS:
        values = [float(row['delta'][metric]) for row in rows]
        result[metric] = {
            'wins': sum(1 for value in values if value > 1.0e-12),
            'losses': sum(1 for value in values if value < -1.0e-12),
            'ties': sum(1 for value in values if abs(value) <= 1.0e-12),
            'mean_query_delta': mean(values),
            'median_query_delta': percentile(values, 0.5),
        }
    return result


def query_excerpt(row: dict[str, Any], *, metric: str) -> dict[str, Any]:
    baseline_rank = row['baseline']['first_relevant_rank']
    candidate_rank = row['candidate']['first_relevant_rank']
    return {
        'dataset': row['dataset'],
        'query_id': row['query_id'],
        'query_text': row['query_text'],
        'delta': row['delta'][metric],
        'objective_delta': row['objective_delta'],
        'baseline_first_relevant_rank': baseline_rank,
        'candidate_first_relevant_rank': candidate_rank,
        'relevant': row['relevant'][:5],
        'baseline_top10': row['baseline']['top10'],
        'candidate_top10': row['candidate']['top10'],
    }


def top_queries(rows: Sequence[dict[str, Any]], *, count: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for metric in METRICS:
        ordered = sorted(rows, key=lambda row: float(row['delta'][metric]), reverse=True)
        result[metric] = {
            'wins': [query_excerpt(row, metric=metric) for row in ordered[:count]],
            'losses': [
                query_excerpt(row, metric=metric)
                for row in sorted(rows, key=lambda row: float(row['delta'][metric]))[:count]
            ],
        }
    result['objective'] = {
        'wins': [
            query_excerpt(row, metric='mrr@20')
            for row in sorted(rows, key=lambda row: float(row['objective_delta']), reverse=True)[:count]
        ],
        'losses': [
            query_excerpt(row, metric='mrr@20')
            for row in sorted(rows, key=lambda row: float(row['objective_delta']))[:count]
        ],
    }
    return result


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append(f"# {payload['candidate_label']} vs {payload['baseline_label']} bootstrap audit")
    lines.append('')
    lines.append('## Macro Deltas')
    lines.append('')
    lines.append('| Metric | Exact delta | 95% CI | P(delta>0) |')
    lines.append('|---|---:|---:|---:|')
    for metric in METRICS:
        exact = payload['macro_delta'][metric]
        boot = payload['bootstrap'][metric]
        lines.append(
            f"| {metric} | {exact:+.6f} | "
            f"[{boot['ci95_low']:+.6f}, {boot['ci95_high']:+.6f}] | "
            f"{boot['p_delta_gt_0']:.3f} |"
        )
    lines.append('')
    lines.append('## Per Dataset Delta')
    lines.append('')
    lines.append('| Dataset | MRR@20 | NDCG@10 | R@100 | MAP@100 |')
    lines.append('|---|---:|---:|---:|---:|')
    for dataset, values in payload['per_dataset_delta'].items():
        lines.append(
            f"| {dataset} | {values['mrr@20']:+.6f} | {values['ndcg@10']:+.6f} | "
            f"{values['recall@100']:+.6f} | {values['map@100']:+.6f} |"
        )
    lines.append('')
    lines.append('## Query Win/Loss Counts')
    lines.append('')
    lines.append('| Metric | Wins | Losses | Ties | Mean query delta | Median query delta |')
    lines.append('|---|---:|---:|---:|---:|---:|')
    for metric, values in payload['win_loss'].items():
        lines.append(
            f"| {metric} | {values['wins']} | {values['losses']} | {values['ties']} | "
            f"{values['mean_query_delta']:+.6f} | {values['median_query_delta']:+.6f} |"
        )
    lines.append('')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    datasets = tuple(item.strip() for item in args.datasets.split(',') if item.strip())
    if not datasets:
        raise ValueError('empty --datasets')
    baseline = load_run(args.baseline_run, datasets=datasets, policy=args.policy)
    candidate = load_run(args.candidate_run, datasets=datasets, policy=args.policy)
    rows = paired_rows(baseline, candidate, datasets=datasets)

    baseline_rows = [row['baseline'] for row in rows]
    candidate_rows = [row['candidate'] for row in rows]
    baseline_per_dataset = per_dataset_means(baseline_rows)
    candidate_per_dataset = per_dataset_means(candidate_rows)
    baseline_macro = macro_metrics(baseline_per_dataset, datasets)
    candidate_macro = macro_metrics(candidate_per_dataset, datasets)
    macro_delta = {
        metric: candidate_macro[metric] - baseline_macro[metric]
        for metric in METRICS
    }
    per_dataset_delta = {
        dataset: {
            metric: candidate_per_dataset[dataset][metric] - baseline_per_dataset[dataset][metric]
            for metric in METRICS
        }
        for dataset in datasets
    }
    payload = {
        'baseline_label': args.baseline_label,
        'candidate_label': args.candidate_label,
        'baseline_run': str(args.baseline_run),
        'candidate_run': str(args.candidate_run),
        'policy': args.policy,
        'datasets': list(datasets),
        'query_count': len(rows),
        'per_dataset_query_count': {
            dataset: len(baseline[dataset])
            for dataset in datasets
        },
        'baseline_macro': baseline_macro,
        'candidate_macro': candidate_macro,
        'macro_delta': macro_delta,
        'baseline_per_dataset': baseline_per_dataset,
        'candidate_per_dataset': candidate_per_dataset,
        'per_dataset_delta': per_dataset_delta,
        'bootstrap': bootstrap_macro_deltas(
            rows,
            datasets=datasets,
            samples=args.bootstrap_samples,
            seed=args.seed,
        ),
        'win_loss': win_loss_summary(rows),
        'top_queries': top_queries(rows, count=args.top_query_count),
    }

    safe_name = f'{args.candidate_label}_vs_{args.baseline_label}'.replace('/', '_')
    output_json = args.output_root / f'{safe_name}.json'
    output_md = args.output_root / f'{safe_name}.md'
    write_json(output_json, payload)
    write_markdown(output_md, payload)
    print(json.dumps({
        'output_json': str(output_json),
        'output_md': str(output_md),
        'macro_delta': macro_delta,
        'bootstrap': payload['bootstrap'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
