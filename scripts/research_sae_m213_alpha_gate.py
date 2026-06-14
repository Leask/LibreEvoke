#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings


DEFAULT_RANKINGS_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-m190-m150-fusionnorm-strictscale-v1-official-full-corpus-gate/'
    'all-test',
)
DEFAULT_BLEND_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-m212-natural-source-scorer-lodo-blend-v1',
)


@dataclass
class QueryExample:
    dataset: str
    features: list[float]
    query_id: str
    query_text: str
    relevant: set[str]
    rankings: dict[str, list[tuple[str, float]]]
    utilities: list[float]


class AlphaGate(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a runtime-safe M213 query-level alpha gate.',
    )
    parser.add_argument('--rankings-root', type=Path, default=DEFAULT_RANKINGS_ROOT)
    parser.add_argument('--blend-root', type=Path, default=DEFAULT_BLEND_ROOT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='nfcorpus,scifact,arguana,scidocs,fiqa,trec-covid,'
        'webis-touche2020',
    )
    parser.add_argument(
        '--strategies',
        default='base,0p05,0p10,0p20,0p35,0p50,0p75,1p00',
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--lr', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--utility-ndcg', type=float, default=1.0)
    parser.add_argument('--utility-mrr', type=float, default=0.3)
    parser.add_argument('--utility-map', type=float, default=0.5)
    parser.add_argument('--utility-recall', type=float, default=0.1)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f'empty jsonl: {path}')
    return rows


def as_ranking(values: Sequence[Sequence[Any]], top_k: int) -> list[tuple[str, float]]:
    return [
        (str(item[0]), float(item[1]))
        for item in values[:top_k]
    ]


def docs(values: Sequence[tuple[str, float]], top_k: int) -> list[str]:
    return [doc_id for doc_id, _score in values[:top_k]]


def overlap(
    left: Sequence[tuple[str, float]],
    right: Sequence[tuple[str, float]],
    top_k: int,
) -> float:
    left_docs = set(docs(left, top_k))
    right_docs = set(docs(right, top_k))
    if not left_docs and not right_docs:
        return 0.0
    return len(left_docs & right_docs) / max(1, len(left_docs | right_docs))


def score_stats(values: Sequence[tuple[str, float]], top_k: int) -> list[float]:
    raw = [score for _doc_id, score in values[:top_k]]
    if not raw:
        return [0.0] * 6
    high = max(raw)
    low = min(raw)
    width = max(1.0e-8, high - low)
    norm = [(value - low) / width for value in raw]
    total = sum(max(value, 0.0) for value in norm) + 1.0e-8
    probs = [max(value, 0.0) / total for value in norm]
    entropy = -sum(p * math.log(max(p, 1.0e-8)) for p in probs)
    entropy /= math.log(max(2, len(probs)))
    top1 = norm[0]
    top5 = sum(norm[:5]) / max(1, min(5, len(norm)))
    top20 = sum(norm[:20]) / max(1, min(20, len(norm)))
    gap5 = norm[0] - norm[min(len(norm) - 1, 4)]
    gap20 = norm[0] - norm[min(len(norm) - 1, 19)]
    return [top1, top5, top20, gap5, gap20, entropy]


def rr_at(ranking: Sequence[tuple[str, float]], relevant: set[str], k: int) -> float:
    for index, (doc_id, _score) in enumerate(ranking[:k], start=1):
        if doc_id in relevant:
            return 1.0 / index
    return 0.0


def recall_at(
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
    k: int,
) -> float:
    if not relevant:
        return 0.0
    return len({doc_id for doc_id, _score in ranking[:k]} & relevant) / len(relevant)


def ndcg_at(
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
    k: int,
) -> float:
    if not relevant:
        return 0.0
    score = 0.0
    for index, (doc_id, _score) in enumerate(ranking[:k], start=1):
        if doc_id in relevant:
            score += 1.0 / math.log2(index + 1)
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, min(k, len(relevant)) + 1)
    )
    return score / max(ideal, 1.0e-8)


def ap_at(
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
    k: int,
) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for index, (doc_id, _score) in enumerate(ranking[:k], start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / index
    return total / min(len(relevant), k)


def utility(
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
    *,
    args: argparse.Namespace,
) -> float:
    return (
        args.utility_ndcg * ndcg_at(ranking, relevant, 10)
        + args.utility_mrr * rr_at(ranking, relevant, 20)
        + args.utility_map * ap_at(ranking, relevant, 100)
        + args.utility_recall * recall_at(ranking, relevant, 100)
    )


def load_scorer_rankings(
    path: Path,
    strategy: str,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    rows: dict[str, list[tuple[str, float]]] = {}
    for row in read_jsonl(path):
        query_id = str(row.get('query_id'))
        rows[query_id] = as_ranking(
            row.get('m212_source_scorer') or [],
            top_k,
        )
    if not rows:
        raise ValueError(f'empty strategy {strategy}: {path}')
    return rows


def row_features(
    row: dict[str, Any],
    scorer_top: Sequence[tuple[str, float]],
    top_k: int,
) -> list[float]:
    bm25 = as_ranking(row.get('bm25') or [], top_k)
    sae = as_ranking(row.get('sae') or [], top_k)
    fusion = as_ranking(row.get('bm25_sae_score_fusion') or [], top_k)
    text = str(row.get('query_text') or '')
    tokens = text.split()
    values = [
        math.log1p(len(text)),
        math.log1p(len(tokens)),
        float('?' in text),
        overlap(bm25, sae, 10),
        overlap(bm25, sae, 20),
        overlap(bm25, sae, 100),
        overlap(bm25, fusion, 10),
        overlap(sae, fusion, 10),
        overlap(fusion, scorer_top, 10),
        overlap(fusion, scorer_top, 20),
        overlap(fusion, scorer_top, 100),
    ]
    for ranking in (bm25, sae, fusion, list(scorer_top)):
        values.extend(score_stats(ranking, min(100, top_k)))
    return values


def load_examples(args: argparse.Namespace) -> list[QueryExample]:
    examples: list[QueryExample] = []
    datasets = [value.strip() for value in args.datasets.split(',') if value.strip()]
    strategies = [
        value.strip()
        for value in args.strategies.split(',')
        if value.strip()
    ]
    for dataset in datasets:
        rankings_path = (
            args.rankings_root / dataset / 'eval' / 'm110_full_corpus_rankings.jsonl'
        )
        rows = read_jsonl(rankings_path)
        by_query = {str(row.get('query_id')): row for row in rows}
        strategy_rankings: dict[str, dict[str, list[tuple[str, float]]]] = {}
        strategy_rankings['base'] = {
            query_id: as_ranking(
                row.get('bm25_sae_score_fusion') or [],
                args.top_k,
            )
            for query_id, row in by_query.items()
        }
        for strategy in strategies:
            if strategy == 'base':
                continue
            path = (
                args.blend_root / dataset / f'alpha-{strategy}'
                / 'm212_source_scorer_rankings.jsonl'
            )
            strategy_rankings[strategy] = load_scorer_rankings(
                path,
                strategy,
                args.top_k,
            )
        for query_id, row in sorted(by_query.items()):
            relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
            rankings = {
                strategy: strategy_rankings[strategy][query_id]
                for strategy in strategies
            }
            utilities = [
                utility(rankings[strategy], relevant, args=args)
                for strategy in strategies
            ]
            examples.append(QueryExample(
                dataset=dataset,
                features=row_features(row, rankings[strategies[-1]], args.top_k),
                query_id=query_id,
                query_text=str(row.get('query_text') or ''),
                rankings=rankings,
                relevant=relevant,
                utilities=utilities,
            ))
    if not examples:
        raise ValueError('no examples loaded')
    return examples


def standardize(
    train_features: torch.Tensor,
    eval_features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, keepdim=True).clamp_min(1.0e-5)
    return (train_features - mean) / std, (eval_features - mean) / std


def tensorize(
    examples: Sequence[QueryExample],
) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.tensor(
        [example.features for example in examples],
        dtype=torch.float32,
    )
    utilities = torch.tensor(
        [example.utilities for example in examples],
        dtype=torch.float32,
    )
    return features, utilities


def train_gate(
    train_examples: Sequence[QueryExample],
    eval_examples: Sequence[QueryExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[AlphaGate, list[int]]:
    train_x, train_y = tensorize(train_examples)
    eval_x, _eval_y = tensorize(eval_examples)
    train_x, eval_x = standardize(train_x, eval_x)
    model = AlphaGate(
        input_dim=train_x.shape[1],
        output_dim=train_y.shape[1],
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    train_x = train_x.to(device)
    train_y = train_y.to(device)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float('inf')
    for _epoch in range(args.epochs):
        model.train()
        prediction = model(train_x)
        loss = torch.nn.functional.mse_loss(prediction, train_y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value = float(loss.detach().cpu())
        if value < best_loss:
            best_loss = value
            best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(eval_x.to(device)).detach().cpu()
    choices = pred.argmax(dim=1).tolist()
    return model, [int(choice) for choice in choices]


def evaluate_choice(
    examples: Sequence[QueryExample],
    choices: Sequence[int],
    strategies: Sequence[str],
) -> dict[str, float]:
    rankings = [
        examples[index].rankings[strategies[choice]]
        for index, choice in enumerate(choices)
    ]
    relevant = [example.relevant for example in examples]
    return evaluate_rankings(rankings, relevant)


def evaluate_strategy(
    examples: Sequence[QueryExample],
    strategy: str,
) -> dict[str, float]:
    return evaluate_rankings(
        [example.rankings[strategy] for example in examples],
        [example.relevant for example in examples],
    )


def oracle_choices(
    examples: Sequence[QueryExample],
    objective_index: int,
) -> list[int]:
    del objective_index
    return [
        max(
            range(len(example.utilities)),
            key=lambda index: example.utilities[index],
        )
        for example in examples
    ]


def average_metric(
    rows: Sequence[dict[str, float]],
    metric: str,
) -> float:
    return sum(row[metric] for row in rows) / max(1, len(rows))


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    examples = load_examples(args)
    strategies = [
        value.strip()
        for value in args.strategies.split(',')
        if value.strip()
    ]
    datasets = sorted({example.dataset for example in examples})
    by_dataset = {
        dataset: [example for example in examples if example.dataset == dataset]
        for dataset in datasets
    }
    results: list[dict[str, Any]] = []
    for dataset in datasets:
        eval_examples = by_dataset[dataset]
        train_examples = [
            example
            for example in examples
            if example.dataset != dataset
        ]
        _model, choices = train_gate(
            train_examples,
            eval_examples,
            args=args,
            device=device,
        )
        oracle = oracle_choices(eval_examples, 0)
        strategy_metrics = {
            strategy: evaluate_strategy(eval_examples, strategy)
            for strategy in strategies
        }
        choice_counts: dict[str, int] = {}
        for choice in choices:
            strategy = strategies[choice]
            choice_counts[strategy] = choice_counts.get(strategy, 0) + 1
        results.append({
            'dataset': dataset,
            'choices': choice_counts,
            'gate': evaluate_choice(eval_examples, choices, strategies),
            'oracle': evaluate_choice(eval_examples, oracle, strategies),
            'strategies': strategy_metrics,
            'train_queries': len(train_examples),
            'eval_queries': len(eval_examples),
        })
    macro_gate = {
        metric: average_metric([row['gate'] for row in results], metric)
        for metric in ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
    }
    macro_oracle = {
        metric: average_metric([row['oracle'] for row in results], metric)
        for metric in ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
    }
    macro_strategies: dict[str, dict[str, float]] = {}
    for strategy in strategies:
        macro_strategies[strategy] = {
            metric: average_metric(
                [row['strategies'][strategy] for row in results],
                metric,
            )
            for metric in ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
        }
    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    payload = {
        'args': serializable_args,
        'macro': {
            'gate': macro_gate,
            'oracle': macro_oracle,
            'strategies': macro_strategies,
        },
        'results': results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm213_alpha_gate_summary.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
