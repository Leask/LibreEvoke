#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_common import write_json


DEFAULT_TRAIN_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m211-official-error-surface-v1-train-rows-k80',
)
DEFAULT_EVAL_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m211-official-error-surface-v1-eval-rows-k80',
)
DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/ii42-m212-source-scorer-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a small source-feature scorer on M211 rows.',
    )
    parser.add_argument('--train-root', type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', default='ii42-m212-source-scorer-v1')
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument(
        '--feature-mode',
        choices=['native', 'dense_control'],
        default='native',
    )
    parser.add_argument(
        '--label-admission-mode',
        choices=['native', 'dense_control', 'all'],
        default='native',
        help=(
            'Which source candidates may count as reachable positives. '
            'native excludes qrel-only and dense-only injected positives.'
        ),
    )
    parser.add_argument('--hidden-dim', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--steps', type=int, default=1200)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--loss-listwise', type=float, default=1.0)
    parser.add_argument('--loss-pairwise', type=float, default=0.6)
    parser.add_argument('--loss-dense-distill', type=float, default=0.05)
    parser.add_argument('--hard-negatives', type=int, default=32)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--seed', type=int, default=2120)
    parser.add_argument('--device', default='auto')
    add_aim_args(parser)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def row_minmax(values: torch.Tensor) -> torch.Tensor:
    low = values.amin(dim=-1, keepdim=True)
    high = values.amax(dim=-1, keepdim=True)
    return (values - low) / (high - low).clamp_min(1.0e-8)


def reciprocal_rank(ranks: torch.Tensor) -> torch.Tensor:
    return torch.where(ranks > 0, 1.0 / ranks.clamp_min(1.0), ranks)


def top_flag(ranks: torch.Tensor, top_k: int) -> torch.Tensor:
    return ((ranks > 0) & (ranks <= top_k)).to(dtype=torch.float32)


def rank_metrics(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    ks: Sequence[int] = (1, 5, 10, 20),
) -> dict[str, float]:
    order = scores.float().argsort(dim=-1, descending=True)
    sorted_relevant = labels.gather(1, order)
    total = max(1, int(labels.shape[0]))
    metrics: dict[str, float] = {}
    for k in ks:
        use_k = min(k, labels.shape[1])
        metrics[f'hit@{k}'] = float(
            (sorted_relevant[:, :use_k].sum(dim=-1) > 0.0).float().mean(),
        )
    for k in (10, 20):
        use_k = min(k, labels.shape[1])
        window = sorted_relevant[:, :use_k] > 0.0
        first = window.float().argmax(dim=-1)
        has_hit = window.sum(dim=-1) > 0
        metrics[f'mrr@{k}'] = float(
            ((1.0 / (first.float() + 1.0)) * has_hit.float()).sum() / total,
        )
    return metrics


def score_tensor(
    rows: list[dict[str, Any]],
    key: str,
    candidate_k: int,
) -> torch.Tensor:
    output = []
    for row in rows:
        values = [float(value) for value in row.get(key, ())[:candidate_k]]
        if len(values) < candidate_k:
            values.extend([0.0] * (candidate_k - len(values)))
        output.append(values)
    return torch.tensor(output, dtype=torch.float32)


def rank_tensor(
    rows: list[dict[str, Any]],
    key: str,
    candidate_k: int,
) -> torch.Tensor:
    output = []
    for row in rows:
        values = [float(value) for value in row.get(key, ())[:candidate_k]]
        if len(values) < candidate_k:
            values.extend([0.0] * (candidate_k - len(values)))
        output.append(values)
    return torch.tensor(output, dtype=torch.float32)


def labels_tensor(rows: list[dict[str, Any]], candidate_k: int) -> torch.Tensor:
    return score_tensor(rows, 'labels', candidate_k).clamp_min(0.0)


def build_feature_bank(
    rows: list[dict[str, Any]],
    *,
    candidate_k: int,
    feature_mode: str,
    label_admission_mode: str,
) -> dict[str, Any]:
    bm25 = score_tensor(rows, 'bm25_scores', candidate_k)
    dense = score_tensor(rows, 'dense_scores', candidate_k)
    sae = score_tensor(rows, 'sae_source_scores', candidate_k)
    bm25_sae = score_tensor(rows, 'bm25_sae_scores', candidate_k)
    bm25_rank = rank_tensor(rows, 'bm25_ranks', candidate_k)
    dense_rank = rank_tensor(rows, 'dense_ranks', candidate_k)
    sae_rank = rank_tensor(rows, 'sae_ranks', candidate_k)
    bm25_sae_rank = rank_tensor(rows, 'bm25_sae_ranks', candidate_k)
    labels_raw = labels_tensor(rows, candidate_k)
    categories = [str(row.get('row_category') or 'unknown') for row in rows]
    row_weight = torch.tensor(
        [max(0.0, float(row.get('row_weight') or 1.0)) for row in rows],
        dtype=torch.float32,
    )

    bm25_n = row_minmax(bm25)
    dense_n = row_minmax(dense)
    sae_n = row_minmax(sae)
    bm25_sae_n = row_minmax(bm25_sae)
    native_admitted = (
        (bm25_rank > 0)
        | (sae_rank > 0)
        | (bm25_sae_rank > 0)
    )
    if label_admission_mode == 'all':
        admitted = torch.ones_like(labels_raw, dtype=torch.bool)
    elif label_admission_mode == 'dense_control':
        admitted = native_admitted | (dense_rank > 0)
    else:
        admitted = native_admitted
    labels = labels_raw * admitted.to(dtype=torch.float32)
    features = [
        bm25_n,
        sae_n,
        bm25_sae_n,
        reciprocal_rank(bm25_rank),
        reciprocal_rank(sae_rank),
        reciprocal_rank(bm25_sae_rank),
        top_flag(bm25_rank, 10),
        top_flag(sae_rank, 10),
        top_flag(bm25_sae_rank, 10),
        top_flag(bm25_rank, 20),
        top_flag(sae_rank, 20),
        top_flag(bm25_sae_rank, 20),
        (bm25_rank > 0).to(dtype=torch.float32),
        (sae_rank > 0).to(dtype=torch.float32),
        (bm25_sae_rank > 0).to(dtype=torch.float32),
        bm25_n * sae_n,
        bm25_n * (1.0 - sae_n),
        sae_n * (1.0 - bm25_n),
    ]
    if feature_mode == 'dense_control':
        features.extend(
            [
                dense_n,
                reciprocal_rank(dense_rank),
                top_flag(dense_rank, 10),
                top_flag(dense_rank, 20),
                (dense_rank > 0).to(dtype=torch.float32),
                dense_n * bm25_n,
                dense_n * sae_n,
            ],
        )
    stacked = torch.stack(features, dim=-1)
    return {
        'features': stacked,
        'labels_raw': labels_raw,
        'labels': labels,
        'admitted': admitted,
        'row_weight': row_weight,
        'categories': categories,
        'scores': {
            'bm25': bm25,
            'dense': dense,
            'sae': sae,
            'bm25_sae': bm25_sae,
        },
    }


def label_coverage_stats(bank: dict[str, Any]) -> dict[str, float]:
    labels_raw = bank['labels_raw']
    labels = bank['labels']
    raw_rows = labels_raw.sum(dim=-1) > 0.0
    admitted_rows = labels.sum(dim=-1) > 0.0
    total = max(1, int(labels.shape[0]))
    raw_positive = float(labels_raw.sum())
    admitted_positive = float(labels.sum())
    return {
        'admitted_positive_labels': admitted_positive,
        'admitted_positive_rows': int(admitted_rows.sum()),
        'admitted_positive_row_rate': float(admitted_rows.float().mean()),
        'positive_label_admission_rate': (
            admitted_positive / max(1.0, raw_positive)
        ),
        'raw_positive_labels': raw_positive,
        'raw_positive_rows': int(raw_rows.sum()),
        'rows': total,
    }


class SourceScorer(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(input_dim),
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def listwise_qrel_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    positive = labels > 0.0
    valid = positive.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0
    target = labels[valid] / labels[valid].sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
    log_probs = torch.log_softmax(scores[valid] / temperature, dim=-1)
    row_loss = -(target * log_probs).sum(dim=-1)
    weight = row_weight[valid].to(scores.device).clamp_min(0.0).detach()
    if float(weight.sum()) <= 0.0:
        return row_loss.mean()
    return (row_loss * weight).sum() / weight.sum().clamp_min(1.0)


def pairwise_qrel_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    hard_negatives: int,
) -> torch.Tensor:
    positive = labels > 0.0
    negative = ~positive
    valid = positive.any(dim=-1) & negative.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0
    valid_scores = scores[valid]
    valid_positive = positive[valid]
    positive_scores = valid_scores.masked_fill(~valid_positive, -1.0e9)
    negative_scores = valid_scores.masked_fill(valid_positive, -1.0e9)
    positive_anchor = torch.logsumexp(positive_scores, dim=-1)
    k = min(max(1, hard_negatives), valid_scores.size(-1))
    hard_negative = negative_scores.topk(k=k, dim=-1).values
    row_loss = F.softplus(hard_negative - positive_anchor.unsqueeze(-1)).mean(dim=-1)
    weight = row_weight[valid].to(scores.device).clamp_min(0.0).detach()
    if float(weight.sum()) <= 0.0:
        return row_loss.mean()
    return (row_loss * weight).sum() / weight.sum().clamp_min(1.0)


def dense_distill_loss(
    scores: torch.Tensor,
    dense_scores: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    target = torch.softmax(dense_scores / temperature, dim=-1)
    log_probs = torch.log_softmax(scores / temperature, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()


def evaluate_scores(
    scores: torch.Tensor,
    labels: torch.Tensor,
    categories: list[str],
) -> dict[str, Any]:
    output: dict[str, Any] = {
        'all': {
            'model': rank_metrics(scores, labels),
            'rows': int(labels.shape[0]),
        },
    }
    by_category: dict[str, list[int]] = {}
    for index, category in enumerate(categories):
        by_category.setdefault(category, []).append(index)
    for category, indices in by_category.items():
        idx = torch.tensor(indices, dtype=torch.long)
        output[f'category:{category}'] = {
            'model': rank_metrics(scores[idx], labels[idx]),
            'rows': len(indices),
        }
    return output


def flatten_numeric(payload: dict[str, Any], prefix: str = '') -> dict[str, float]:
    output: dict[str, float] = {}
    for key, value in payload.items():
        name = f'{prefix}/{key}' if prefix else str(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            output[name] = float(value)
        elif isinstance(value, dict):
            output.update(flatten_numeric(value, name))
    return output


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def baseline_metrics(bank: dict[str, Any]) -> dict[str, dict[str, float]]:
    labels = bank['labels']
    return {
        name: rank_metrics(scores, labels)
        for name, scores in bank['scores'].items()
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = read_jsonl(args.train_root / 'candidate_rows.jsonl')
    eval_rows = read_jsonl(args.eval_root / 'candidate_rows.jsonl')
    train = build_feature_bank(
        train_rows,
        candidate_k=args.candidate_k,
        feature_mode=args.feature_mode,
        label_admission_mode=args.label_admission_mode,
    )
    eval_bank = build_feature_bank(
        eval_rows,
        candidate_k=args.candidate_k,
        feature_mode=args.feature_mode,
        label_admission_mode=args.label_admission_mode,
    )
    model = SourceScorer(
        input_dim=int(train['features'].shape[-1]),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    tracking = make_aim_run(
        args=args,
        run_kind='m212_source_scorer',
        hparams={
            **vars(args),
            'eval_rows': len(eval_rows),
            'feature_dim': int(train['features'].shape[-1]),
            'label_coverage_eval': label_coverage_stats(eval_bank),
            'label_coverage_train': label_coverage_stats(train),
            'train_rows': len(train_rows),
        },
    )
    events_path = args.output_dir / 'events.jsonl'
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    started = time.perf_counter()
    train_features = train['features'].to(device)
    train_labels = train['labels'].to(device)
    train_weight = train['row_weight'].to(device)
    train_dense = train['scores']['dense'].to(device)
    eval_features = eval_bank['features'].to(device)
    eval_labels = eval_bank['labels']
    try:
        with events_path.open('w', encoding='utf-8') as handle:
            for step in range(1, args.steps + 1):
                indices = torch.randint(
                    0,
                    train_features.size(0),
                    (args.batch_size,),
                    device=device,
                )
                scores = model(train_features[indices])
                labels = train_labels[indices]
                weight = train_weight[indices]
                loss_listwise = listwise_qrel_loss(
                    scores,
                    labels,
                    weight,
                    temperature=args.temperature,
                )
                loss_pairwise = pairwise_qrel_loss(
                    scores,
                    labels,
                    weight,
                    hard_negatives=args.hard_negatives,
                )
                loss_dense = dense_distill_loss(
                    scores,
                    train_dense[indices],
                    temperature=max(0.05, args.temperature),
                )
                loss = (
                    args.loss_listwise * loss_listwise
                    + args.loss_pairwise * loss_pairwise
                    + args.loss_dense_distill * loss_dense
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                should_eval = (
                    step == 1
                    or step == args.steps
                    or (args.eval_every > 0 and step % args.eval_every == 0)
                )
                if not should_eval:
                    continue
                model.eval()
                with torch.no_grad():
                    eval_scores = model(eval_features).detach().cpu()
                    train_scores = model(train_features).detach().cpu()
                model.train()
                eval_metrics = evaluate_scores(
                    eval_scores,
                    eval_labels,
                    eval_bank['categories'],
                )
                train_metrics = evaluate_scores(
                    train_scores,
                    train['labels'],
                    train['categories'],
                )
                all_metrics = eval_metrics['all']['model']
                metric = float(all_metrics['hit@20']) + 2.0 * float(
                    all_metrics['mrr@20'],
                )
                event = {
                    'elapsed_seconds': time.perf_counter() - started,
                    'eval': eval_metrics,
                    'feature_mode': args.feature_mode,
                    'loss': float(loss.detach().cpu()),
                    'loss_dense_distill': float(loss_dense.detach().cpu()),
                    'loss_listwise': float(loss_listwise.detach().cpu()),
                    'loss_pairwise': float(loss_pairwise.detach().cpu()),
                    'selection_metric': metric,
                    'step': step,
                    'train': {'all': train_metrics['all']},
                }
                handle.write(json.dumps(event, sort_keys=True) + '\n')
                handle.flush()
                print(json.dumps(event, sort_keys=True), flush=True)
                track_aim_metrics(
                    tracking,
                    flatten_numeric(event),
                    step=step,
                    context={'feature_mode': args.feature_mode},
                )
                if metric > best_metric:
                    best_metric = metric
                    best_event = event
                    torch.save(
                        {
                            'config': vars(args),
                            'best_event': best_event,
                            'model': model.state_dict(),
                        },
                        args.output_dir / 'source_scorer_best.pt',
                    )
    finally:
        close_aim_run(tracking)
    summary = {
        'baselines': {
            'eval': baseline_metrics(eval_bank),
            'train': baseline_metrics(train),
        },
        'best_event': best_event,
        'best_metric': best_metric,
        'feature_mode': args.feature_mode,
        'label_admission_mode': args.label_admission_mode,
        'label_coverage': {
            'eval': label_coverage_stats(eval_bank),
            'train': label_coverage_stats(train),
        },
        'run_name': args.run_name,
    }
    write_json(args.output_dir / 'source_scorer_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
