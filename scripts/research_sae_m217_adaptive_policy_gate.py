#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings
from research_sae_m213_alpha_gate import (
    DEFAULT_RANKINGS_ROOT,
    ap_at,
    as_ranking,
    ndcg_at,
    overlap,
    recall_at,
    row_features,
    rr_at,
    score_stats,
    standardize,
)


DEFAULT_TAIL_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m215-tail-admission-preserve-v2',
)
DEFAULT_TAIL_EXTRA_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m215-tail-admission-preserve-98-99-v1',
)
DEFAULT_BLEND_ROOT_10DS = Path(
    '/home/huoju/leask/runs/ii42-m213-natural-source-scorer-lodo-10ds-blend-v1',
)
METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


@dataclass
class PolicyExample:
    dataset: str
    features: list[float]
    groups: list[str]
    query_id: str
    query_text: str
    relevant: set[str]
    rankings: dict[str, list[tuple[str, float]]]
    utilities: list[float]


class AdaptivePolicy(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.04),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train an M217 learned adaptive full-chain policy.',
    )
    parser.add_argument('--rankings-root', type=Path, default=DEFAULT_RANKINGS_ROOT)
    parser.add_argument('--blend-root', type=Path, default=DEFAULT_BLEND_ROOT_10DS)
    parser.add_argument('--tail-root', type=Path, default=DEFAULT_TAIL_ROOT)
    parser.add_argument('--tail-extra-root', type=Path, default=DEFAULT_TAIL_EXTRA_ROOT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='nfcorpus,scifact,arguana,scidocs,fiqa,trec-covid,'
        'webis-touche2020,cqadupstack,quora,nq',
    )
    parser.add_argument(
        '--actions',
        default='base,blend0p05,blend0p10,blend0p20,tail80,tail90,tail95,tail98',
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--hidden-dim', type=int, default=96)
    parser.add_argument('--epochs', type=int, default=800)
    parser.add_argument('--lr', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--loss-pairwise', type=float, default=0.5)
    parser.add_argument('--loss-harm', type=float, default=1.0)
    parser.add_argument('--loss-group-harm', type=float, default=0.0)
    parser.add_argument('--text-hash-dim', type=int, default=512)
    parser.add_argument('--dataset-balance', action='store_true')
    parser.add_argument(
        '--thresholds',
        default='-0.01,-0.005,-0.002,-0.001,-0.0005,0.0,0.0005,'
        '0.001,0.002,0.004,0.008',
    )
    parser.add_argument('--selection-harm-weight', type=float, default=2.0)
    parser.add_argument('--group-harm-weight', type=float, default=0.0)
    parser.add_argument('--group-action-floor', type=float, default=-1.0e9)
    parser.add_argument('--group-min-queries', type=int, default=20)
    parser.add_argument('--group-report-limit', type=int, default=12)
    parser.add_argument('--utility-ndcg', type=float, default=1.0)
    parser.add_argument('--utility-mrr', type=float, default=0.3)
    parser.add_argument('--utility-map', type=float, default=0.5)
    parser.add_argument('--utility-recall', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f'empty jsonl: {path}')
    return rows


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


def text_hash_features(text: str, dim: int) -> list[float]:
    if dim <= 0:
        return []
    output = [0.0] * dim
    tokens = re.findall(r'[a-z0-9]+', text.lower())
    for token in tokens:
        digest = hashlib.blake2b(token.encode('utf-8'), digest_size=8).digest()
        output[int.from_bytes(digest, 'little') % dim] += 1.0
    for left, right in zip(tokens, tokens[1:]):
        value = f'{left}_{right}'
        digest = hashlib.blake2b(value.encode('utf-8'), digest_size=8).digest()
        output[int.from_bytes(digest, 'little') % dim] += 0.5
    total = max(1.0, sum(abs(value) for value in output))
    return [value / total for value in output]


def action_path(
    *,
    action: str,
    args: argparse.Namespace,
    dataset: str,
) -> Path | None:
    if action == 'base':
        return None
    if action.startswith('blend'):
        alpha = action.removeprefix('blend')
        return (
            args.blend_root / dataset / f'alpha-{alpha}'
            / 'm212_source_scorer_rankings.jsonl'
        )
    if action.startswith('tail'):
        keep = action.removeprefix('tail')
        root = args.tail_root if keep in {'80', '90', '95'} else args.tail_extra_root
        return root / f'preserve-{keep}' / dataset / 'm212_source_scorer_rankings.jsonl'
    raise ValueError(f'unknown action: {action}')


def load_action_rankings(path: Path, top_k: int) -> dict[str, list[tuple[str, float]]]:
    output = {}
    for row in read_jsonl(path):
        query_id = str(row.get('query_id'))
        output[query_id] = as_ranking(row.get('m212_source_scorer') or [], top_k)
    return output


def action_surface_features(
    rankings: dict[str, list[tuple[str, float]]],
    actions: Sequence[str],
    top_k: int,
) -> list[float]:
    base = rankings['base']
    features = []
    for action in actions:
        current = rankings[action]
        features.extend([
            overlap(base, current, 10),
            overlap(base, current, 20),
            overlap(base, current, 100),
        ])
        features.extend(score_stats(current, min(100, top_k)))
    return features


def band(value: float, low: float, high: float) -> str:
    if value < low:
        return 'low'
    if value < high:
        return 'mid'
    return 'high'


def feature_groups(
    *,
    row: dict[str, Any],
    rankings: dict[str, list[tuple[str, float]]],
    top_k: int,
) -> list[str]:
    """Runtime-safe query/data groups used for robust model selection.

    These groups intentionally avoid dataset names and qrels. They describe
    query and candidate-surface shape, so the policy can learn different
    risk profiles without turning benchmark datasets into hidden profiles.
    """
    text = str(row.get('query_text') or '')
    tokens = re.findall(r'[a-z0-9]+', text.lower())
    bm25 = as_ranking(row.get('bm25') or [], top_k)
    sae = as_ranking(row.get('sae') or [], top_k)
    fusion = rankings['base']
    scorer = rankings.get('blend0p20') or rankings[next(reversed(rankings))]
    bm25_stats = score_stats(bm25, min(100, top_k))
    sae_stats = score_stats(sae, min(100, top_k))
    overlap_100 = overlap(bm25, sae, 100)
    overlap_10 = overlap(bm25, sae, 10)
    bm25_fusion_10 = overlap(bm25, fusion, 10)
    sae_fusion_10 = overlap(sae, fusion, 10)
    fusion_scorer_100 = overlap(fusion, scorer, 100)
    wh_words = {
        'what', 'why', 'how', 'when', 'where', 'who', 'which', 'whom',
    }
    qlen_group = f'qlen_{band(float(len(tokens)), 4.0, 10.0)}'
    top_overlap_group = f'top_overlap_{band(overlap_10, 0.10, 0.35)}'
    pool_overlap_group = f'pool_overlap_{band(overlap_100, 0.15, 0.45)}'
    bm25_entropy_group = f'bm25_entropy_{band(bm25_stats[-1], 0.45, 0.75)}'
    sae_entropy_group = f'sae_entropy_{band(sae_stats[-1], 0.45, 0.75)}'
    scorer_shift_group = f'scorer_shift_{band(1.0 - fusion_scorer_100, 0.20, 0.50)}'
    groups = [
        qlen_group,
        top_overlap_group,
        pool_overlap_group,
        bm25_entropy_group,
        sae_entropy_group,
        scorer_shift_group,
    ]
    if '?' in text or (tokens and tokens[0] in wh_words):
        groups.append('query_question_like')
    elif len(tokens) <= 4:
        groups.append('query_keyword_like')
    else:
        groups.append('query_statement_like')
    if bm25_fusion_10 >= sae_fusion_10:
        fusion_anchor_group = 'fusion_bm25_anchored'
    else:
        fusion_anchor_group = 'fusion_sae_anchored'
    groups.append(fusion_anchor_group)
    if sae_stats[3] > 0.45:
        sae_head_group = 'sae_head_spiky'
    else:
        sae_head_group = 'sae_head_flat'
    groups.append(sae_head_group)
    if bm25_stats[3] > 0.45:
        bm25_head_group = 'bm25_head_spiky'
    else:
        bm25_head_group = 'bm25_head_flat'
    groups.append(bm25_head_group)
    # Add a small set of interpretable conjunctions. Single feature buckets
    # were too coarse: harmful actions concentrated in intersections like
    # BM25-anchored plus low scorer shift plus flat SAE heads.
    conjunction_sources = [
        fusion_anchor_group,
        scorer_shift_group,
        sae_head_group,
        bm25_head_group,
        top_overlap_group,
        pool_overlap_group,
    ]
    for left_index, left in enumerate(conjunction_sources):
        for right in conjunction_sources[left_index + 1:]:
            groups.append(f'{left}__{right}')
    return groups


def load_examples(args: argparse.Namespace) -> list[PolicyExample]:
    actions = [value.strip() for value in args.actions.split(',') if value.strip()]
    datasets = [value.strip() for value in args.datasets.split(',') if value.strip()]
    if not actions or actions[0] != 'base':
        raise ValueError('actions must start with base')
    examples = []
    for dataset in datasets:
        rankings_path = (
            args.rankings_root / dataset / 'eval' / 'm110_full_corpus_rankings.jsonl'
        )
        rows = read_jsonl(rankings_path)
        by_query = {str(row.get('query_id')): row for row in rows}
        loaded: dict[str, dict[str, list[tuple[str, float]]]] = {
            'base': {
                query_id: as_ranking(
                    row.get('bm25_sae_score_fusion') or [],
                    args.top_k,
                )
                for query_id, row in by_query.items()
            },
        }
        for action in actions:
            path = action_path(action=action, args=args, dataset=dataset)
            if path is None:
                continue
            loaded[action] = load_action_rankings(path, args.top_k)
        for query_id, row in sorted(by_query.items()):
            relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
            rankings = {action: loaded[action][query_id] for action in actions}
            # Reuse existing aggregate surface features, then add per-action
            # surface and hashed query features. No dataset id is included.
            scorer_top = rankings.get('blend0p20') or rankings[actions[-1]]
            base_features = row_features(row, scorer_top, args.top_k)
            features = (
                base_features
                + action_surface_features(rankings, actions, args.top_k)
                + text_hash_features(str(row.get('query_text') or ''), args.text_hash_dim)
            )
            utilities = [
                utility(rankings[action], relevant, args=args)
                for action in actions
            ]
            examples.append(PolicyExample(
                dataset=dataset,
                features=features,
                groups=feature_groups(row=row, rankings=rankings, top_k=args.top_k),
                query_id=query_id,
                query_text=str(row.get('query_text') or ''),
                rankings=rankings,
                relevant=relevant,
                utilities=utilities,
            ))
    return examples


def dataset_weights(examples: Sequence[PolicyExample]) -> torch.Tensor:
    counts: dict[str, int] = {}
    for example in examples:
        counts[example.dataset] = counts.get(example.dataset, 0) + 1
    total = float(len(examples))
    groups = float(max(1, len(counts)))
    return torch.tensor(
        [total / (groups * counts[example.dataset]) for example in examples],
        dtype=torch.float32,
    )


def group_indices(
    examples: Sequence[PolicyExample],
    *,
    min_queries: int,
) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, example in enumerate(examples):
        for group in example.groups:
            groups.setdefault(group, []).append(index)
    return {
        group: indices
        for group, indices in sorted(groups.items())
        if len(indices) >= min_queries
    }


def tensorize(
    examples: Sequence[PolicyExample],
    *,
    dataset_balance: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = torch.tensor([example.features for example in examples], dtype=torch.float32)
    utilities = torch.tensor([example.utilities for example in examples], dtype=torch.float32)
    advantages = utilities - utilities[:, :1]
    weights = dataset_weights(examples) if dataset_balance else torch.ones(len(examples))
    return features, advantages, weights


def train_policy(
    train_examples: Sequence[PolicyExample],
    eval_examples: Sequence[PolicyExample],
    *,
    actions: Sequence[str],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[list[float]], list[list[float]], dict[str, float]]:
    train_x, train_y, train_w = tensorize(
        train_examples,
        dataset_balance=args.dataset_balance,
    )
    eval_x, _eval_y, _eval_w = tensorize(
        eval_examples,
        dataset_balance=False,
    )
    train_x, eval_x = standardize(train_x, eval_x)
    model = AdaptivePolicy(
        input_dim=train_x.shape[1],
        output_dim=len(actions),
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    train_x = train_x.to(device)
    train_y = train_y.to(device)
    train_w = train_w.to(device)
    groups = group_indices(
        train_examples,
        min_queries=args.group_min_queries,
    )
    group_tensors = [
        torch.tensor(indices, dtype=torch.long, device=device)
        for indices in groups.values()
    ]
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float('inf')
    total = train_x.shape[0]
    batch_size = min(max(1, args.batch_size), total)
    for _epoch in range(args.epochs):
        indices = torch.randint(0, total, (batch_size,), device=device)
        pred = model(train_x[indices])
        target = train_y[indices]
        weight = train_w[indices]
        regression = F.smooth_l1_loss(pred, target, reduction='none')
        regression = (regression.mean(dim=1) * weight).mean()
        best_target, best_index = target.max(dim=1)
        best_pred = pred.gather(1, best_index.unsqueeze(1)).squeeze(1)
        base_pred = pred[:, 0]
        positive = best_target > 0.0
        if bool(positive.any()):
            pairwise = F.softplus(base_pred[positive] - best_pred[positive]).mean()
        else:
            pairwise = pred.sum() * 0.0
        harmful = target < 0.0
        if bool(harmful.any()):
            harm_loss = F.softplus(pred[harmful]).mean()
        else:
            harm_loss = pred.sum() * 0.0
        if args.loss_group_harm > 0.0 and group_tensors:
            all_pred = model(train_x)
            group_losses = []
            for indices_for_group in group_tensors:
                group_target = train_y[indices_for_group]
                group_pred = all_pred[indices_for_group]
                group_harmful = group_target.mean(dim=0) < 0.0
                if bool(group_harmful.any()):
                    group_losses.append(
                        F.softplus(group_pred[:, group_harmful]).mean()
                    )
            if group_losses:
                group_harm_loss = torch.stack(group_losses).mean()
            else:
                group_harm_loss = pred.sum() * 0.0
        else:
            group_harm_loss = pred.sum() * 0.0
        loss = (
            regression
            + args.loss_pairwise * pairwise
            + args.loss_harm * harm_loss
            + args.loss_group_harm * group_harm_loss
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
        train_pred = model(train_x).detach().cpu().tolist()
        eval_pred = model(eval_x.to(device)).detach().cpu().tolist()
    stats = {
        'best_loss': best_loss,
        'feature_dim': float(train_x.shape[1]),
        'feature_groups': float(len(groups)),
        'train_examples': float(len(train_examples)),
    }
    return (
        [[float(value) for value in row] for row in train_pred],
        [[float(value) for value in row] for row in eval_pred],
        stats,
    )


def choose_actions(
    predictions: Sequence[Sequence[float]],
    *,
    examples: Sequence[PolicyExample] | None = None,
    group_action_floor: float = -1.0e9,
    group_action_safety: dict[str, list[float]] | None = None,
    threshold: float,
) -> list[int]:
    choices = []
    for example_index, row in enumerate(predictions):
        ordered = sorted(
            range(1, len(row)),
            key=lambda index: row[index],
            reverse=True,
        )
        choice = 0
        for action_index in ordered:
            if row[action_index] <= threshold:
                continue
            if (
                examples is not None
                and group_action_safety is not None
                and group_action_floor > -1.0e8
            ):
                example = examples[example_index]
                unsafe = False
                for group in example.groups:
                    action_values = group_action_safety.get(group)
                    if action_values is None:
                        continue
                    if action_values[action_index] < group_action_floor:
                        unsafe = True
                        break
                if unsafe:
                    continue
            choice = action_index
            break
        choices.append(choice)
    return choices


def build_group_action_safety(
    examples: Sequence[PolicyExample],
    *,
    min_queries: int,
) -> dict[str, list[float]]:
    raw: dict[str, list[list[float]]] = {}
    for example in examples:
        advantages = [
            value - example.utilities[0]
            for value in example.utilities
        ]
        for group in example.groups:
            raw.setdefault(group, []).append(advantages)
    safety = {}
    for group, rows in raw.items():
        if len(rows) < min_queries:
            continue
        width = len(rows[0])
        safety[group] = [
            sum(row[index] for row in rows) / len(rows)
            for index in range(width)
        ]
    return safety


def choose_threshold(
    examples: Sequence[PolicyExample],
    predictions: Sequence[Sequence[float]],
    thresholds: Sequence[float],
    *,
    group_harm_weight: float,
    group_action_floor: float,
    group_action_safety: dict[str, list[float]],
    group_min_queries: int,
    harm_weight: float,
) -> tuple[float, dict[str, float]]:
    best_threshold = thresholds[0]
    best_payload = {}
    best_score = -1.0e9
    utilities = [example.utilities for example in examples]
    for threshold in thresholds:
        choices = choose_actions(
            predictions,
            examples=examples,
            group_action_floor=group_action_floor,
            group_action_safety=group_action_safety,
            threshold=threshold,
        )
        deltas = [
            utility_row[choice] - utility_row[0]
            for utility_row, choice in zip(utilities, choices)
        ]
        mean_delta = sum(deltas) / max(1, len(deltas))
        harm = sum(max(0.0, -delta) for delta in deltas) / max(1, len(deltas))
        group_means: dict[str, float] = {}
        if group_harm_weight > 0.0:
            raw_groups: dict[str, list[float]] = {}
            for example, delta in zip(examples, deltas):
                for group in example.groups:
                    raw_groups.setdefault(group, []).append(delta)
            group_means = {
                group: sum(values) / len(values)
                for group, values in raw_groups.items()
                if len(values) >= group_min_queries
            }
        worst_group = min(group_means.values()) if group_means else 0.0
        group_harm = max(0.0, -worst_group)
        score = (
            mean_delta
            - harm_weight * harm
            - group_harm_weight * group_harm
        )
        payload = {
            'group_harm': group_harm,
            'mean_delta': mean_delta,
            'objective': score,
            'selected_queries': sum(1 for choice in choices if choice != 0),
            'threshold': threshold,
            'utility_harm': harm,
            'worst_group_delta': worst_group,
        }
        if score > best_score:
            best_score = score
            best_threshold = threshold
            best_payload = payload
    return best_threshold, best_payload


def evaluate_choice(
    examples: Sequence[PolicyExample],
    choices: Sequence[int],
    actions: Sequence[str],
) -> dict[str, float]:
    return evaluate_rankings(
        [
            example.rankings[actions[choice]]
            for example, choice in zip(examples, choices)
        ],
        [example.relevant for example in examples],
    )


def evaluate_action(
    examples: Sequence[PolicyExample],
    action: str,
) -> dict[str, float]:
    return evaluate_rankings(
        [example.rankings[action] for example in examples],
        [example.relevant for example in examples],
    )


def evaluate_group_deltas(
    examples: Sequence[PolicyExample],
    choices: Sequence[int],
    actions: Sequence[str],
    *,
    min_queries: int,
    report_limit: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[tuple[PolicyExample, int]]] = {}
    for example, choice in zip(examples, choices):
        for group in example.groups:
            grouped.setdefault(group, []).append((example, choice))
    rows = []
    for group, values in sorted(grouped.items()):
        if len(values) < min_queries:
            continue
        group_examples = [example for example, _choice in values]
        group_choices = [choice for _example, choice in values]
        base = evaluate_action(group_examples, 'base')
        gate = evaluate_choice(group_examples, group_choices, actions)
        rows.append({
            'base': base,
            'delta': metric_deltas(gate, base),
            'gate': gate,
            'group': group,
            'queries': len(group_examples),
        })
    rows.sort(key=lambda row: row['delta']['delta_ndcg@10'])
    return rows[:report_limit]


def average_metric(rows: Sequence[dict[str, float]], metric: str) -> float:
    return sum(row[metric] for row in rows) / max(1, len(rows))


def metric_deltas(current: dict[str, float], base: dict[str, float]) -> dict[str, float]:
    return {
        f'delta_{metric}': current[metric] - base[metric]
        for metric in METRICS
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    actions = [value.strip() for value in args.actions.split(',') if value.strip()]
    thresholds = [
        float(value.strip())
        for value in args.thresholds.split(',')
        if value.strip()
    ]
    examples = load_examples(args)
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
        train_predictions, eval_predictions, train_stats = train_policy(
            train_examples,
            eval_examples,
            actions=actions,
            args=args,
            device=device,
        )
        group_action_safety = build_group_action_safety(
            train_examples,
            min_queries=args.group_min_queries,
        )
        threshold, train_choice = choose_threshold(
            train_examples,
            train_predictions,
            thresholds,
            group_action_floor=args.group_action_floor,
            group_action_safety=group_action_safety,
            group_harm_weight=args.group_harm_weight,
            group_min_queries=args.group_min_queries,
            harm_weight=args.selection_harm_weight,
        )
        choices = choose_actions(
            eval_predictions,
            examples=eval_examples,
            group_action_floor=args.group_action_floor,
            group_action_safety=group_action_safety,
            threshold=threshold,
        )
        choice_counts: dict[str, int] = {}
        for choice in choices:
            action = actions[choice]
            choice_counts[action] = choice_counts.get(action, 0) + 1
        base = evaluate_action(eval_examples, 'base')
        gate = evaluate_choice(eval_examples, choices, actions)
        action_metrics = {
            action: evaluate_action(eval_examples, action)
            for action in actions
        }
        results.append({
            'actions': action_metrics,
            'base': base,
            'choices': choice_counts,
            'dataset': dataset,
            'eval_queries': len(eval_examples),
            'gate': gate,
            'gate_delta': metric_deltas(gate, base),
            'group_deltas': evaluate_group_deltas(
                eval_examples,
                choices,
                actions,
                min_queries=args.group_min_queries,
                report_limit=args.group_report_limit,
            ),
            'threshold': threshold,
            'train_choice': train_choice,
            'train': {
                **train_stats,
                'group_action_safety': float(len(group_action_safety)),
            },
        })

    macro = {
        'actions': {},
        'base': {
            metric: average_metric([row['base'] for row in results], metric)
            for metric in METRICS
        },
        'gate': {
            metric: average_metric([row['gate'] for row in results], metric)
            for metric in METRICS
        },
    }
    for action in actions:
        macro['actions'][action] = {
            metric: average_metric(
                [row['actions'][action] for row in results],
                metric,
            )
            for metric in METRICS
        }
    macro['gate_delta'] = metric_deltas(macro['gate'], macro['base'])
    for metric in METRICS:
        key = f'delta_{metric}'
        macro[f'min_gate_{key}'] = min(
            row['gate_delta'][key] for row in results
        )
    payload = {
        'actions': actions,
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'macro': macro,
        'results': results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm217_adaptive_policy_summary.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
