#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sweep simple full-corpus latent-BM25 ranking policies.',
    )
    parser.add_argument('--rankings', type=Path, action='append', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--latent-weights',
        default='0.05,0.1,0.2,0.35,0.5,0.75,1.0',
    )
    parser.add_argument(
        '--overlap-thresholds',
        default='0.0,0.1,0.2,0.3,0.4,0.5',
    )
    parser.add_argument(
        '--domain-policy',
        action='append',
        default=[],
        help=(
            'Optional dataset=policy mapping to evaluate as one deployable '
            'domain gate. Repeat for multiple datasets.'
        ),
    )
    parser.add_argument('--checkpoint-id', default='')
    parser.add_argument('--lineage', default='Stage-A + no-update scorer')
    parser.add_argument('--experiment-stage', default='Q1-B0')
    parser.add_argument('--init-checkpoint', default='')
    parser.add_argument('--stage-b-steps', type=int, default=0)
    parser.add_argument('--effective-supervised-rows', type=int, default=0)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + '\n',
        encoding='utf-8',
    )


def parse_floats(value: str) -> list[float]:
    values = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not values:
        raise ValueError('empty float list')
    return values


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


def average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)
        for metric in METRICS
    }


def objective(row: dict[str, float]) -> float:
    return (
        float(row.get('ndcg@10', 0.0))
        + 0.5 * float(row.get('map@100', 0.0))
        + 0.25 * float(row.get('mrr@20', 0.0))
        + 0.25 * float(row.get('recall@100', 0.0))
    )


def normalized_map(ranking: Sequence[tuple[str, float]]) -> dict[str, float]:
    if not ranking:
        return {}
    raw = [float(score) for _doc_id, score in ranking]
    low = min(raw)
    high = max(raw)
    span = high - low
    if span <= 1.0e-12:
        return {str(doc_id): 1.0 for doc_id, _score in ranking}
    return {
        str(doc_id): (float(score) - low) / span
        for doc_id, score in ranking
    }


def stable_topk(
    scores: dict[str, float],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    return sorted(
        scores.items(),
        key=lambda item: (float(item[1]), item[0]),
        reverse=True,
    )[:top_k]


def additive_fusion(
    bm25: Sequence[tuple[str, float]],
    latent: Sequence[tuple[str, float]],
    *,
    latent_weight: float,
    top_k: int,
) -> list[tuple[str, float]]:
    bm25_norm = normalized_map(bm25)
    latent_norm = normalized_map(latent)
    doc_ids = set(bm25_norm) | set(latent_norm)
    return stable_topk(
        {
            doc_id: bm25_norm.get(doc_id, 0.0)
            + latent_weight * latent_norm.get(doc_id, 0.0)
            for doc_id in doc_ids
        },
        top_k=top_k,
    )


def rrf_fusion(
    rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    top_k: int,
    rrf_k: float = 60.0,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            scores[str(doc_id)] += 1.0 / (rrf_k + rank)
    return stable_topk(scores, top_k=top_k)


def top_overlap(
    first: Sequence[tuple[str, float]],
    second: Sequence[tuple[str, float]],
    *,
    k: int,
) -> float:
    left = {doc_id for doc_id, _score in first[:k]}
    right = {doc_id for doc_id, _score in second[:k]}
    if not left or not right:
        return 0.0
    return len(left & right) / max(1, min(len(left), len(right)))


def rank_map(ranking: Sequence[tuple[str, float]]) -> dict[str, int]:
    return {
        str(doc_id): rank
        for rank, (doc_id, _score) in enumerate(ranking, start=1)
    }


def first_positive_rank(
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
    *,
    scope: int,
) -> int | None:
    for rank, (doc_id, _score) in enumerate(ranking[:scope], start=1):
        if str(doc_id) in relevant:
            return rank
    return None


def already_good_retention(
    rows: Sequence[dict[str, Any]],
    *,
    policy: str,
    cutoff: int,
) -> dict[str, Any]:
    denominator = 0
    retained = 0
    failures: list[dict[str, Any]] = []
    for row in rows:
        relevant = set(str(doc_id) for doc_id in row['relevant'])
        baseline = row['policies']['bm25']
        candidate = row['policies'][policy]
        candidate_ranks = rank_map(candidate)
        for rank, (doc_id, _score) in enumerate(baseline[:cutoff], start=1):
            doc_id = str(doc_id)
            if doc_id not in relevant:
                continue
            denominator += 1
            candidate_rank = candidate_ranks.get(doc_id)
            if candidate_rank is not None and candidate_rank <= cutoff:
                retained += 1
            elif len(failures) < 25:
                failures.append({
                    'dataset': row['dataset'],
                    'query_id': row['query_id'],
                    'doc_id': doc_id,
                    'baseline_rank': rank,
                    'candidate_rank': candidate_rank,
                })
    return {
        'denominator': denominator,
        'retained': retained,
        'retention': retained / denominator if denominator else 1.0,
        'failure_examples': failures,
    }


def first_positive_noharm(
    rows: Sequence[dict[str, Any]],
    *,
    policy: str,
    scope: int,
) -> dict[str, Any]:
    eligible = 0
    passed = 0
    rank_deltas: list[int] = []
    failures: list[dict[str, Any]] = []
    for row in rows:
        relevant = set(str(doc_id) for doc_id in row['relevant'])
        baseline = row['policies']['bm25']
        candidate = row['policies'][policy]
        baseline_rank = first_positive_rank(
            baseline,
            relevant,
            scope=scope,
        )
        if baseline_rank is None:
            continue
        candidate_rank = first_positive_rank(
            candidate,
            relevant,
            scope=scope,
        )
        eligible += 1
        if candidate_rank is not None and candidate_rank <= baseline_rank:
            passed += 1
            rank_deltas.append(candidate_rank - baseline_rank)
        else:
            rank_deltas.append((candidate_rank or (scope + 1)) - baseline_rank)
            if len(failures) < 25:
                failures.append({
                    'dataset': row['dataset'],
                    'query_id': row['query_id'],
                    'baseline_first_positive_rank': baseline_rank,
                    'candidate_first_positive_rank': candidate_rank,
                })
    sorted_deltas = sorted(rank_deltas)
    p95 = sorted_deltas[int(0.95 * (len(sorted_deltas) - 1))] if sorted_deltas else 0
    mean_delta = sum(rank_deltas) / len(rank_deltas) if rank_deltas else 0.0
    return {
        'eligible_queries': eligible,
        'pass_queries': passed,
        'fail_queries': eligible - passed,
        'pass_rate': passed / eligible if eligible else 1.0,
        'mean_rank_delta': mean_delta,
        'p95_rank_delta': p95,
        'failure_examples': failures,
    }


def baseline_top1_retention(
    rows: Sequence[dict[str, Any]],
    *,
    policy: str,
) -> dict[str, Any]:
    denominator = 0
    retained = 0
    failures: list[dict[str, Any]] = []
    for row in rows:
        relevant = set(str(doc_id) for doc_id in row['relevant'])
        baseline = row['policies']['bm25']
        candidate = row['policies'][policy]
        if not baseline or str(baseline[0][0]) not in relevant:
            continue
        denominator += 1
        candidate_top = str(candidate[0][0]) if candidate else None
        if candidate_top in relevant:
            retained += 1
        elif len(failures) < 25:
            failures.append({
                'dataset': row['dataset'],
                'query_id': row['query_id'],
                'baseline_top1': str(baseline[0][0]),
                'candidate_top1': candidate_top,
            })
    return {
        'denominator': denominator,
        'retained': retained,
        'retention': retained / denominator if denominator else 1.0,
        'failure_examples': failures,
    }


def ranking_doc_ids(ranking: Sequence[tuple[str, float]]) -> list[str]:
    return [str(doc_id) for doc_id, _score in ranking]


def dataset_from_path(path: Path) -> str:
    parts = path.parts
    if len(parts) >= 3 and parts[-2] == 'eval':
        return parts[-3]
    return path.parent.name


def parse_domain_policy(values: Sequence[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for value in values:
        if '=' not in value:
            raise ValueError(f'--domain-policy must use dataset=policy: {value}')
        dataset, policy = value.split('=', 1)
        dataset = dataset.strip()
        policy = policy.strip()
        if not dataset or not policy:
            raise ValueError(f'invalid --domain-policy: {value}')
        mapping[dataset] = policy
    return mapping


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    weights = parse_floats(args.latent_weights)
    thresholds = parse_floats(args.overlap_thresholds)
    domain_policy = parse_domain_policy(args.domain_policy)
    rows_by_policy: dict[str, list[dict[str, float]]] = defaultdict(list)
    rows_by_dataset_policy: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    normalized_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, float]] = []
    diagnostics = {
        'rows': 0,
        'rankings': [str(path) for path in args.rankings],
    }

    for path in args.rankings:
        dataset = dataset_from_path(path)
        for row in read_jsonl(path):
            relevant = set(str(doc_id) for doc_id in row.get('relevant') or [])
            bm25 = [(str(doc_id), float(score)) for doc_id, score in row['bm25']]
            latent = [
                (str(doc_id), float(score))
                for doc_id, score in row['latent_bm25']
            ]
            policies: dict[str, Sequence[tuple[str, float]]] = {
                'bm25': bm25,
                'latent_bm25': latent,
            }
            for key in (
                'dense',
                'bm25_dense_score_fusion',
                'bm25_latent_bm25_rrf',
                'bm25_latent_bm25_score_fusion',
            ):
                if row.get(key):
                    policies[key] = [
                        (str(doc_id), float(score))
                        for doc_id, score in row[key]
                    ]
            for weight in weights:
                suffix = str(weight).replace('.', 'p')
                policies[f'bm25_plus_latent_add_w{suffix}'] = additive_fusion(
                    bm25,
                    latent,
                    latent_weight=weight,
                    top_k=args.top_k,
                )
            rrf = rrf_fusion([bm25, latent], top_k=args.top_k)
            overlap10 = top_overlap(bm25, latent, k=10)
            for threshold in thresholds:
                suffix = str(threshold).replace('.', 'p')
                policies[f'gate_overlap10_ge{suffix}_rrf_else_bm25'] = (
                    rrf if overlap10 >= threshold else bm25
                )
            if domain_policy:
                selected = domain_policy.get(dataset, 'bm25')
                if selected not in policies:
                    raise KeyError(
                        f'domain policy for {dataset} references missing policy '
                        f'{selected!r}',
                    )
                policies['domain_policy'] = policies[selected]

            per_row_metrics: dict[str, dict[str, float]] = {}
            for name, ranking in policies.items():
                metrics = ranking_metrics(
                    ranking_doc_ids(ranking),
                    relevant,
                )
                rows_by_policy[name].append(metrics)
                rows_by_dataset_policy[dataset][name].append(metrics)
                per_row_metrics[name] = metrics
            winner = max(per_row_metrics, key=lambda name: objective(per_row_metrics[name]))
            oracle_rows.append(per_row_metrics[winner])
            normalized_rows.append({
                'dataset': dataset,
                'query_id': str(row.get('query_id')),
                'relevant': sorted(relevant),
                'policies': policies,
            })
            diagnostics['rows'] += 1

    metrics = {
        name: average(rows)
        for name, rows in sorted(rows_by_policy.items())
    }
    metrics['oracle_best_of_policy_set'] = average(oracle_rows)
    per_dataset = {
        dataset: {
            name: average(rows)
            for name, rows in sorted(policy_rows.items())
        }
        for dataset, policy_rows in sorted(rows_by_dataset_policy.items())
    }
    per_dataset_delta_vs_bm25 = {}
    for dataset, rows in per_dataset.items():
        baseline = rows.get('bm25', {})
        per_dataset_delta_vs_bm25[dataset] = {
            name: {
                f'delta_{metric}': row.get(metric, 0.0) - baseline.get(metric, 0.0)
                for metric in METRICS
            }
            for name, row in rows.items()
            if name != 'oracle_best_of_policy_set'
        }
    best_fixed = max(
        (name for name in metrics if name != 'oracle_best_of_policy_set'),
        key=lambda name: objective(metrics[name]),
    )
    bm25 = metrics.get('bm25', {})
    noharm = {
        name: {
            f'delta_{metric}': row.get(metric, 0.0) - bm25.get(metric, 0.0)
            for metric in METRICS
        }
        for name, row in metrics.items()
        if name != 'oracle_best_of_policy_set'
    }
    noharm_detail = {}
    for name in sorted(
        key for key in metrics
        if key != 'oracle_best_of_policy_set'
    ):
        noharm_detail[name] = {
            'already_good': {
                f'@{cutoff}': already_good_retention(
                    normalized_rows,
                    policy=name,
                    cutoff=cutoff,
                )
                for cutoff in (1, 3, 10, 20, 100)
            },
            'baseline_top1_relevant_retention': baseline_top1_retention(
                normalized_rows,
                policy=name,
            ),
            'first_positive': {
                f'top{scope}': first_positive_noharm(
                    normalized_rows,
                    policy=name,
                    scope=scope,
                )
                for scope in (10, 20, 100)
            },
        }
    noharm_eligible = []
    for name, deltas in noharm.items():
        if name == 'bm25':
            continue
        per_dataset_deltas = per_dataset_delta_vs_bm25
        if all(
            rows.get(name, {}).get('delta_ndcg@10', 0.0) >= -1.0e-12
            and rows.get(name, {}).get('delta_map@100', 0.0) >= -1.0e-12
            for rows in per_dataset_deltas.values()
        ):
            noharm_eligible.append(name)
    return {
        'best_fixed_metrics': metrics[best_fixed],
        'best_fixed_policy': best_fixed,
        'config': {
            'checkpoint_id': str(args.checkpoint_id),
            'domain_policy': domain_policy,
            'effective_supervised_rows': int(args.effective_supervised_rows),
            'experiment_stage': str(args.experiment_stage),
            'init_checkpoint': str(args.init_checkpoint),
            'latent_weights': weights,
            'lineage': str(args.lineage),
            'overlap_thresholds': thresholds,
            'rankings': [str(path) for path in args.rankings],
            'stage_b_steps': int(args.stage_b_steps),
            'top_k': args.top_k,
        },
        'diagnostics': diagnostics,
        'metrics': metrics,
        'noharm_detail': noharm_detail,
        'noharm_eligible_policies': sorted(noharm_eligible),
        'noharm_vs_bm25': noharm,
        'oracle_metrics': metrics['oracle_best_of_policy_set'],
        'per_dataset': per_dataset,
        'per_dataset_delta_vs_bm25': per_dataset_delta_vs_bm25,
        'manifest': {
            'candidate_k': None,
            'checkpoint_id': str(args.checkpoint_id),
            'effective_stage_b_steps': int(args.stage_b_steps),
            'effective_supervised_rows': int(args.effective_supervised_rows),
            'init_checkpoint': str(args.init_checkpoint) or None,
            'lineage': str(args.lineage),
            'scorer_profile': best_fixed,
            'stage': str(args.experiment_stage),
            'stage_b_steps': int(args.stage_b_steps),
        },
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M311 Ranking Policy Sweep',
        '',
        f"Best fixed policy: `{payload['best_fixed_policy']}`",
        '',
        '## Top Policies',
        '',
        '| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(
        payload['metrics'].items(),
        key=lambda item: objective(item[1]),
        reverse=True,
    )[:30]:
        lines.append(
            '| '
            + ' | '.join([
                f'`{name}`',
                f"{row.get('recall@100', 0.0):.4f}",
                f"{row.get('mrr@20', 0.0):.4f}",
                f"{row.get('ndcg@10', 0.0):.4f}",
                f"{row.get('map@100', 0.0):.4f}",
                f'{objective(row):.4f}',
            ])
            + ' |',
        )
    lines.extend([
        '',
        '## Noharm Eligible Policies',
        '',
    ])
    eligible = payload.get('noharm_eligible_policies') or []
    if eligible:
        for name in eligible:
            lines.append(f'- `{name}`')
    else:
        lines.append('- none')
    lines.extend([
        '',
        '## Per Dataset Bests',
        '',
        '| Dataset | Best Policy | NDCG@10 | Recall@100 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for dataset, rows in payload['per_dataset'].items():
        best = max(rows, key=lambda name: objective(rows[name]))
        row = rows[best]
        lines.append(
            '| '
            + ' | '.join([
                f'`{dataset}`',
                f'`{best}`',
                f"{row.get('ndcg@10', 0.0):.4f}",
                f"{row.get('recall@100', 0.0):.4f}",
                f"{row.get('map@100', 0.0):.4f}",
            ])
            + ' |',
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    payload = evaluate(args)
    write_json(args.output_json, payload)
    if args.output_md is not None:
        write_markdown(args.output_md, payload)
    print(json.dumps({
        'best_fixed_metrics': payload['best_fixed_metrics'],
        'best_fixed_policy': payload['best_fixed_policy'],
        'oracle_metrics': payload['oracle_metrics'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
