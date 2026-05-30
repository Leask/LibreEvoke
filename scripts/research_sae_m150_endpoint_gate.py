#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m110_full_corpus_index_eval import (
    average_metrics,
    entropy_from_scores,
    minmax_score_fusion,
    ranking_metrics,
    ranking_overlap,
    score_corr_from_rankings,
    score_span,
    top_gap_from_scores,
)


DEFAULT_OUTPUT_DIR = Path('results/sae/m150-endpoint-gate')
METRIC_KEYS = ('recall@20', 'recall@100', 'mrr@20', 'ndcg@10', 'map@100')


@dataclass(frozen=True)
class Endpoint:
    name: str
    path: Path


@dataclass(frozen=True)
class Action:
    endpoint: str
    bm25_weight: float
    sae_weight: float

    @property
    def name(self) -> str:
        return (
            f'{self.endpoint}:bm25={self.bm25_weight:.3f}:'
            f'sae={self.sae_weight:.3f}'
        )


@dataclass(frozen=True)
class QueryRow:
    dataset: str
    query_id: str
    relevant: set[str]
    endpoint_rows: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class RidgeModel:
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray
    bias: float

    def predict(self, features: np.ndarray) -> np.ndarray:
        normalized = (features - self.mean) / self.std
        return normalized @ self.weights + self.bias


@dataclass(frozen=True)
class StumpModel:
    feature_index: int
    threshold: float
    left_action: int
    right_action: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M150 runtime-safe endpoint/weight gate over existing C0/C1/C2/C3 '
            'full-corpus rankings.'
        ),
    )
    parser.add_argument(
        '--endpoint',
        action='append',
        default=[],
        help='Endpoint ranking file as name=/path/to/m110_full_corpus_rankings.jsonl.',
    )
    parser.add_argument('--active-endpoints', nargs='*', default=None)
    parser.add_argument(
        '--bm25-weights',
        nargs='*',
        type=float,
        default=[0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0],
    )
    parser.add_argument('--sae-weight', type=float, default=1.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--objective',
        choices=('recall', 'ranking', 'balanced'),
        default='balanced',
    )
    parser.add_argument(
        '--selector',
        choices=('ridge', 'stump'),
        default='ridge',
    )
    parser.add_argument('--ridge-l2', type=float, default=1.0e-2)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def parse_endpoint(value: str) -> Endpoint:
    if '=' not in value:
        raise ValueError(f'endpoint must be name=path: {value}')
    name, raw_path = value.split('=', 1)
    name = name.strip()
    if not name:
        raise ValueError(f'endpoint name is empty: {value}')
    return Endpoint(name=name, path=Path(raw_path).expanduser())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ranking_from_row(
    row: dict[str, Any],
    key: str,
) -> list[tuple[str, float]]:
    return [
        (str(doc_id), float(score))
        for doc_id, score in row.get(key, [])
    ]


def dataset_from_query_id(query_id: str) -> str:
    parts = query_id.split(':')
    if len(parts) >= 3 and parts[0] == 'beir15':
        return parts[1]
    if len(parts) >= 2:
        return parts[0]
    return 'unknown'


def load_queries(endpoints: Sequence[Endpoint]) -> list[QueryRow]:
    by_endpoint: dict[str, dict[str, dict[str, Any]]] = {}
    for endpoint in endpoints:
        rows = {}
        for row in read_jsonl(endpoint.path):
            query_id = str(row['query_id'])
            rows[query_id] = row
        by_endpoint[endpoint.name] = rows

    query_ids = set.intersection(
        *(set(rows) for rows in by_endpoint.values()),
    )
    queries: list[QueryRow] = []
    for query_id in sorted(query_ids):
        first = next(iter(by_endpoint.values()))[query_id]
        relevant = {str(doc_id) for doc_id in first.get('relevant', [])}
        if not relevant:
            continue
        queries.append(
            QueryRow(
                dataset=dataset_from_query_id(query_id),
                query_id=query_id,
                relevant=relevant,
                endpoint_rows={
                    name: rows[query_id]
                    for name, rows in by_endpoint.items()
                },
            ),
        )
    return queries


def action_ranking(
    query: QueryRow,
    action: Action,
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    row = query.endpoint_rows[action.endpoint]
    return minmax_score_fusion(
        ranking_from_row(row, 'sae'),
        ranking_from_row(row, 'bm25'),
        weight_a=action.sae_weight,
        weight_b=action.bm25_weight,
        top_k=top_k,
    )


def metrics_for_action(
    query: QueryRow,
    action: Action,
    *,
    top_k: int,
) -> dict[str, float]:
    ranking = action_ranking(query, action, top_k=top_k)
    return ranking_metrics(
        [doc_id for doc_id, _score in ranking],
        query.relevant,
    )


def metric_subset(metrics: dict[str, float]) -> dict[str, float]:
    return {
        key: float(metrics.get(key, 0.0))
        for key in METRIC_KEYS
    }


def objective_value(
    metrics: dict[str, float],
    objective: str,
) -> float:
    if objective == 'recall':
        return float(metrics['recall@100'])
    if objective == 'ranking':
        return float(
            0.40 * metrics['mrr@20']
            + 0.35 * metrics['ndcg@10']
            + 0.25 * metrics['map@100']
        )
    return float(
        0.45 * metrics['recall@100']
        + 0.20 * metrics['mrr@20']
        + 0.20 * metrics['ndcg@10']
        + 0.15 * metrics['map@100']
    )


def endpoint_features(row: dict[str, Any]) -> np.ndarray:
    sae = ranking_from_row(row, 'sae')
    bm25 = ranking_from_row(row, 'bm25')
    sae_scores = [score for _doc_id, score in sae]
    bm25_scores = [score for _doc_id, score in bm25]
    return np.array(
        [
            entropy_from_scores(sae_scores),
            entropy_from_scores(bm25_scores),
            top_gap_from_scores(sae_scores),
            top_gap_from_scores(bm25_scores),
            score_corr_from_rankings(sae, bm25),
            ranking_overlap(sae, bm25, top_k=10),
            ranking_overlap(sae, bm25, top_k=50),
            score_span(sae_scores),
            score_span(bm25_scores),
        ],
        dtype=np.float64,
    )


def action_features(
    query: QueryRow,
    action: Action,
    *,
    endpoint_index: dict[str, int],
) -> np.ndarray:
    base = endpoint_features(query.endpoint_rows[action.endpoint])
    endpoint_hot = np.zeros(len(endpoint_index), dtype=np.float64)
    endpoint_hot[endpoint_index[action.endpoint]] = 1.0
    weights = np.array(
        [action.bm25_weight, action.sae_weight],
        dtype=np.float64,
    )
    return np.concatenate(
        [
            base,
            weights,
            base * action.bm25_weight,
            base * action.sae_weight,
            endpoint_hot,
        ],
    )


def query_features(
    query: QueryRow,
    actions: Sequence[Action],
) -> np.ndarray:
    endpoint_names = sorted({action.endpoint for action in actions})
    parts = [
        endpoint_features(query.endpoint_rows[name])
        for name in endpoint_names
    ]
    if len(parts) >= 2:
        first = parts[0]
        last = parts[-1]
        parts.extend([last - first, np.abs(last - first)])
    return np.concatenate(parts)


def train_ridge(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    l2: float,
) -> RidgeModel:
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std < 1.0e-8, 1.0, std)
    x = (features - mean) / std
    design = np.concatenate(
        [x, np.ones((x.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    penalty = np.eye(design.shape[1], dtype=np.float64) * l2
    penalty[-1, -1] = 0.0
    solution = np.linalg.solve(
        design.T @ design + penalty,
        design.T @ targets,
    )
    return RidgeModel(
        mean=mean,
        std=std,
        weights=solution[:-1],
        bias=float(solution[-1]),
    )


def evaluate_rankings(
    rankings: Sequence[Sequence[tuple[str, float]]],
    queries: Sequence[QueryRow],
) -> dict[str, float]:
    rows = [
        ranking_metrics(
            [doc_id for doc_id, _score in ranking],
            query.relevant,
        )
        for ranking, query in zip(rankings, queries)
    ]
    return metric_subset(average_metrics(rows))


def fixed_action_metrics(
    queries: Sequence[QueryRow],
    actions: Sequence[Action],
    *,
    top_k: int,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for action in actions:
        rankings = [
            action_ranking(query, action, top_k=top_k)
            for query in queries
        ]
        rows[action.name] = evaluate_rankings(rankings, queries)
    best: dict[str, Any] = {}
    for key in ('recall@100', 'mrr@20', 'ndcg@10', 'map@100'):
        name = max(rows, key=lambda action_name: rows[action_name][key])
        best[key] = {'action': name, 'metrics': rows[name]}
    return {'actions': rows, 'best': best}


def oracle_rankings(
    queries: Sequence[QueryRow],
    actions: Sequence[Action],
    *,
    objective: str,
    top_k: int,
) -> tuple[list[list[tuple[str, float]]], dict[str, int]]:
    rankings: list[list[tuple[str, float]]] = []
    counts: dict[str, int] = {action.name: 0 for action in actions}
    for query in queries:
        scored = []
        for action in actions:
            metrics = metrics_for_action(query, action, top_k=top_k)
            scored.append((objective_value(metrics, objective), action))
        _score, best_action = max(scored, key=lambda item: item[0])
        counts[best_action.name] += 1
        rankings.append(action_ranking(query, best_action, top_k=top_k))
    return rankings, counts


def lodo_selector(
    queries: Sequence[QueryRow],
    actions: Sequence[Action],
    *,
    objective: str,
    top_k: int,
    l2: float,
) -> dict[str, Any]:
    datasets = sorted({query.dataset for query in queries})
    endpoint_index = {
        name: index
        for index, name in enumerate(sorted({action.endpoint for action in actions}))
    }
    all_rankings: list[list[tuple[str, float]]] = []
    all_eval_queries: list[QueryRow] = []
    selected_counts: dict[str, int] = {action.name: 0 for action in actions}
    folds: dict[str, Any] = {}

    for dataset in datasets:
        train_queries = [
            query for query in queries
            if query.dataset != dataset
        ]
        eval_queries = [
            query for query in queries
            if query.dataset == dataset
        ]
        train_features: list[np.ndarray] = []
        train_targets: list[float] = []
        for query in train_queries:
            for action in actions:
                metrics = metrics_for_action(query, action, top_k=top_k)
                train_features.append(
                    action_features(
                        query,
                        action,
                        endpoint_index=endpoint_index,
                    ),
                )
                train_targets.append(objective_value(metrics, objective))
        model = train_ridge(
            np.stack(train_features),
            np.array(train_targets, dtype=np.float64),
            l2=l2,
        )

        fold_rankings: list[list[tuple[str, float]]] = []
        fold_counts: dict[str, int] = {action.name: 0 for action in actions}
        for query in eval_queries:
            features = np.stack(
                [
                    action_features(
                        query,
                        action,
                        endpoint_index=endpoint_index,
                    )
                    for action in actions
                ],
            )
            predictions = model.predict(features)
            best_index = int(np.argmax(predictions))
            action = actions[best_index]
            fold_counts[action.name] += 1
            selected_counts[action.name] += 1
            ranking = action_ranking(query, action, top_k=top_k)
            fold_rankings.append(ranking)
            all_rankings.append(ranking)
            all_eval_queries.append(query)
        folds[dataset] = {
            'metrics': evaluate_rankings(fold_rankings, eval_queries),
            'query_count': len(eval_queries),
            'selected_counts': {
                key: value
                for key, value in fold_counts.items()
                if value
            },
        }

    return {
        'folds': folds,
        'metrics': evaluate_rankings(all_rankings, all_eval_queries),
        'selected_counts': {
            key: value
            for key, value in selected_counts.items()
            if value
        },
    }


def action_utility_matrix(
    queries: Sequence[QueryRow],
    actions: Sequence[Action],
    *,
    objective: str,
    top_k: int,
) -> np.ndarray:
    rows = []
    for query in queries:
        row = []
        for action in actions:
            metrics = metrics_for_action(query, action, top_k=top_k)
            row.append(objective_value(metrics, objective))
        rows.append(row)
    return np.array(rows, dtype=np.float64)


def train_stump(
    features: np.ndarray,
    utilities: np.ndarray,
) -> StumpModel:
    best_score = -float('inf')
    best = StumpModel(
        feature_index=0,
        threshold=0.0,
        left_action=0,
        right_action=0,
    )
    action_count = utilities.shape[1]
    for feature_index in range(features.shape[1]):
        values = features[:, feature_index]
        thresholds = np.unique(np.quantile(values, np.linspace(0.1, 0.9, 9)))
        for threshold in thresholds:
            left = values <= threshold
            right = ~left
            if left.sum() == 0 or right.sum() == 0:
                continue
            left_scores = utilities[left].mean(axis=0)
            right_scores = utilities[right].mean(axis=0)
            scores = left_scores[:, None] + right_scores[None, :]
            left_action, right_action = np.unravel_index(
                int(np.argmax(scores)),
                (action_count, action_count),
            )
            score = float(scores[left_action, right_action])
            if score > best_score:
                best_score = score
                best = StumpModel(
                    feature_index=feature_index,
                    threshold=float(threshold),
                    left_action=int(left_action),
                    right_action=int(right_action),
                )
    return best


def lodo_stump_selector(
    queries: Sequence[QueryRow],
    actions: Sequence[Action],
    *,
    objective: str,
    top_k: int,
) -> dict[str, Any]:
    datasets = sorted({query.dataset for query in queries})
    all_rankings: list[list[tuple[str, float]]] = []
    all_eval_queries: list[QueryRow] = []
    selected_counts: dict[str, int] = {action.name: 0 for action in actions}
    folds: dict[str, Any] = {}

    for dataset in datasets:
        train_queries = [
            query for query in queries
            if query.dataset != dataset
        ]
        eval_queries = [
            query for query in queries
            if query.dataset == dataset
        ]
        train_features = np.stack(
            [query_features(query, actions) for query in train_queries],
        )
        train_utilities = action_utility_matrix(
            train_queries,
            actions,
            objective=objective,
            top_k=top_k,
        )
        model = train_stump(train_features, train_utilities)
        fold_rankings: list[list[tuple[str, float]]] = []
        fold_counts: dict[str, int] = {action.name: 0 for action in actions}
        for query in eval_queries:
            features = query_features(query, actions)
            if features[model.feature_index] <= model.threshold:
                action = actions[model.left_action]
            else:
                action = actions[model.right_action]
            fold_counts[action.name] += 1
            selected_counts[action.name] += 1
            ranking = action_ranking(query, action, top_k=top_k)
            fold_rankings.append(ranking)
            all_rankings.append(ranking)
            all_eval_queries.append(query)
        folds[dataset] = {
            'metrics': evaluate_rankings(fold_rankings, eval_queries),
            'model': {
                'feature_index': model.feature_index,
                'left_action': actions[model.left_action].name,
                'right_action': actions[model.right_action].name,
                'threshold': model.threshold,
            },
            'query_count': len(eval_queries),
            'selected_counts': {
                key: value
                for key, value in fold_counts.items()
                if value
            },
        }

    return {
        'folds': folds,
        'metrics': evaluate_rankings(all_rankings, all_eval_queries),
        'selected_counts': {
            key: value
            for key, value in selected_counts.items()
            if value
        },
    }


def make_actions(
    endpoints: Sequence[Endpoint],
    *,
    active_endpoints: set[str] | None,
    bm25_weights: Sequence[float],
    sae_weight: float,
) -> list[Action]:
    actions = []
    for endpoint in endpoints:
        if active_endpoints is not None and endpoint.name not in active_endpoints:
            continue
        for bm25_weight in bm25_weights:
            actions.append(
                Action(
                    endpoint=endpoint.name,
                    bm25_weight=float(bm25_weight),
                    sae_weight=float(sae_weight),
                ),
            )
    if not actions:
        raise ValueError('no actions generated')
    return actions


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# SAE M150 Endpoint Gate Report',
        '',
        'This is a calibration probe over existing C0/C1/C2/C3 rankings. It',
        'does not train a new SAE checkpoint and does not require dense at',
        'runtime. The selector uses only query-time BM25/SAE ranking statistics',
        'plus candidate endpoint/weight metadata.',
        '',
        f'- Objective: `{payload["config"]["objective"]}`',
        f'- Selector: `{payload["config"]["selector"]}`',
        f'- Query count: `{payload["query_count"]}`',
        f'- Actions: `{len(payload["actions"])}`',
        f'- Ridge L2: `{payload["config"]["ridge_l2"]}`',
        '',
        '## Metrics',
        '',
        '| Row | R@20 | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    rows = {
        'best_fixed_recall': payload['best_fixed']['recall@100']['metrics'],
        'best_fixed_mrr': payload['best_fixed']['mrr@20']['metrics'],
        'best_fixed_ndcg': payload['best_fixed']['ndcg@10']['metrics'],
        'best_fixed_map': payload['best_fixed']['map@100']['metrics'],
        'lodo_selector': payload['selector']['metrics'],
        'oracle': payload['oracle']['metrics'],
    }
    for name, metrics in rows.items():
        lines.append(
            f'| `{name}` | {metrics["recall@20"]:.4f} | '
            f'{metrics["recall@100"]:.4f} | {metrics["mrr@20"]:.4f} | '
            f'{metrics["ndcg@10"]:.4f} | {metrics["map@100"]:.4f} |',
        )
    lines.extend(
        [
            '',
            '## Best Fixed Actions',
            '',
            '| Metric | Action | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
            '| --- | --- | ---: | ---: | ---: | ---: |',
        ],
    )
    for metric, row in payload['best_fixed'].items():
        metrics = row['metrics']
        lines.append(
            f'| `{metric}` | `{row["action"]}` | '
            f'{metrics["recall@100"]:.4f} | {metrics["mrr@20"]:.4f} | '
            f'{metrics["ndcg@10"]:.4f} | {metrics["map@100"]:.4f} |',
        )
    lines.extend(
        [
            '',
            '## Selector Choices',
            '',
            '| Action | Queries |',
            '| --- | ---: |',
        ],
    )
    for action, count in sorted(
        payload['selector']['selected_counts'].items(),
        key=lambda item: (-item[1], item[0]),
    ):
        lines.append(f'| `{action}` | {count} |')
    lines.extend(
        [
            '',
            '## Interpretation',
            '',
            '- If the LODO selector approaches the oracle, a runtime-safe gate is',
            '  a better next step than another Stage C training run.',
            '- If the selector stays near the best fixed action, C4 should target',
            '  representation recall directly rather than endpoint selection.',
        ],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    endpoints = [parse_endpoint(value) for value in args.endpoint]
    if not endpoints:
        raise SystemExit('at least one --endpoint is required')
    active_endpoints = (
        set(args.active_endpoints)
        if args.active_endpoints is not None
        else None
    )
    actions = make_actions(
        endpoints,
        active_endpoints=active_endpoints,
        bm25_weights=args.bm25_weights,
        sae_weight=args.sae_weight,
    )
    queries = load_queries(endpoints)
    if len({query.dataset for query in queries}) < 2:
        raise SystemExit('LODO requires at least two datasets')

    fixed = fixed_action_metrics(queries, actions, top_k=args.top_k)
    oracle, oracle_counts = oracle_rankings(
        queries,
        actions,
        objective=args.objective,
        top_k=args.top_k,
    )
    if args.selector == 'ridge':
        selector = lodo_selector(
            queries,
            actions,
            objective=args.objective,
            top_k=args.top_k,
            l2=args.ridge_l2,
        )
    else:
        selector = lodo_stump_selector(
            queries,
            actions,
            objective=args.objective,
            top_k=args.top_k,
        )
    payload = {
        'actions': [action.name for action in actions],
        'best_fixed': fixed['best'],
        'config': {
            'active_endpoints': sorted(active_endpoints)
            if active_endpoints is not None
            else None,
            'bm25_weights': args.bm25_weights,
            'objective': args.objective,
            'ridge_l2': args.ridge_l2,
            'sae_weight': args.sae_weight,
            'selector': args.selector,
            'top_k': args.top_k,
        },
        'endpoint_paths': {
            endpoint.name: str(endpoint.path)
            for endpoint in endpoints
        },
        'fixed_actions': fixed['actions'],
        'oracle': {
            'metrics': evaluate_rankings(oracle, queries),
            'selected_counts': {
                key: value
                for key, value in oracle_counts.items()
                if value
            },
        },
        'query_count': len(queries),
        'selector': selector,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm150_endpoint_gate.json', payload)
    write_report(
        args.output_dir / 'sae-m150-endpoint-gate-report.md',
        payload,
    )
    print(json.dumps({'selector': selector['metrics']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
