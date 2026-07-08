#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from eval_rankstage_l2_atom_transformer_reranker import load_head, resolve_scalar_ablation
from eval_rankstage_l2_frozen_atom_head import (
    METRIC_KEYS,
    OodEvalBank,
    load_ood_eval_bank,
    metric_rows_for_scores,
    root_label,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from train_rankstage_l2_atom_transformer_reranker import freeze_module


DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l2-s42-runtime-gate-v1')
DEFAULT_SCALES = ('0.00', '0.50', '0.75', '1.00')
DEFAULT_GATE_SCALES = ('0.50', '0.75', '1.00')
METRIC = 'ndcg@20'
FEATURE_COLUMNS = (
    'base_margin_1_2',
    'base_margin_1_5',
    'base_margin_1_20',
    'base_std',
    'base_range',
    'base_entropy',
    'delta_abs_mean',
    'delta_abs_max',
    'delta_std',
    'delta_range',
    'delta_pos_frac',
    'delta_neg_frac',
    'delta_on_base_top',
    'max_delta_base_rank',
    'min_delta_base_rank',
    'final1_top_same_base',
    'final1_promoted_top1_from_base_rank',
    'final1_top5_overlap_base',
    'final1_margin_1_2',
    'final1_margin_1_20',
    'final1_std',
    'final1_range',
    'final1_entropy',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export runtime-safe atom rerank features and test admission gates.',
    )
    parser.add_argument('--head-checkpoint', type=Path, required=True)
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--eval-batch-size', type=int, default=256)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--scalar-ablation', default='bm25')
    parser.add_argument('--scale', action='append', default=[])
    parser.add_argument('--gate-scale', action='append', default=[])
    parser.add_argument('--gate-label-margin', type=float, default=0.0)
    parser.add_argument('--large-loss-weight', type=float, default=0.10)
    parser.add_argument('--negative-rate-weight', type=float, default=0.0)
    parser.add_argument('--epochs', type=int, default=1200)
    parser.add_argument('--learning-rate', type=float, default=0.05)
    parser.add_argument('--l2', type=float, default=1.0e-4)
    parser.add_argument('--seed', type=int, default=42810)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_scales(values: Sequence[str], default: Sequence[str]) -> list[float]:
    raw = values or list(default)
    scales = sorted({float(value) for value in raw})
    if 0.0 not in scales:
        scales.insert(0, 0.0)
    return scales


def scale_label(scale: float) -> str:
    return f'{float(scale):.2f}'


def scale_key(scale: float | str) -> str:
    return str(scale).replace('.', 'p')


def safe_float(value: Any) -> float:
    try:
        output = float(value)
    except (TypeError, ValueError):
        return 0.0
    return output if math.isfinite(output) else 0.0


def mean(values: Sequence[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get('bank') or ''),
        str(row.get('row_id') or ''),
        str(row.get('query_id') or ''),
    )


def split_group(bank: str) -> str:
    text = str(bank)
    if text.startswith('validation_') or '_validation_' in text:
        return 'validation'
    if text.startswith('test_') or '_test_' in text:
        return 'test'
    return 'holdout'


def first_positive_rank(row: dict[str, Any]) -> int | None:
    value = row.get('first_positive_rank')
    if value is None:
        return None
    try:
        rank = int(value)
    except (TypeError, ValueError):
        return None
    return rank if rank > 0 else None


def metric_delta(row: dict[str, Any]) -> float:
    return safe_float(row.get(f'delta_{METRIC}'))


def tensor_entropy(scores: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(scores.float(), dim=-1)
    entropy = -(probs * torch.log(probs.clamp_min(1.0e-12))).sum(dim=-1)
    return entropy / math.log(max(2, int(scores.shape[-1])))


def margin(scores: torch.Tensor, top: int, other: int) -> torch.Tensor:
    sorted_scores = scores.float().sort(dim=-1, descending=True).values
    top_index = min(max(1, top), int(sorted_scores.shape[-1])) - 1
    other_index = min(max(1, other), int(sorted_scores.shape[-1])) - 1
    return sorted_scores[:, top_index] - sorted_scores[:, other_index]


def inverse_ranks(order: torch.Tensor) -> torch.Tensor:
    ranks = torch.empty_like(order)
    base = torch.arange(order.shape[-1], device=order.device).unsqueeze(0).expand_as(order)
    ranks.scatter_(1, order, base)
    return ranks


def score_bank_with_payloads(
    *,
    head: torch.nn.Module,
    retriever: torch.nn.Module,
    bank: OodEvalBank,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str,
) -> dict[str, torch.Tensor]:
    atom_chunks: list[torch.Tensor] = []
    base_chunks: list[torch.Tensor] = []
    unit_delta_chunks: list[torch.Tensor] = []
    rows = torch.arange(bank.kept_rows, dtype=torch.long)
    head.eval()
    retriever.eval()
    with torch.no_grad():
        for start in range(0, bank.kept_rows, int(batch_size)):
            batch_rows = rows[start: start + int(batch_size)]
            out = retriever(
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            payload = head(
                query_z=out.query.z.detach().float(),
                doc_z=out.docs.z.detach().float(),
                atom_scores=out.scores.detach().float(),
                bm25_scores=bank.bm25_scores[batch_rows].to(device),
                scalar_ablation=scalar_ablation,
            )
            atom_chunks.append(out.scores.detach().float().cpu())
            base_chunks.append(payload['base_scores'].detach().float().cpu())
            unit_delta_chunks.append(payload['delta'].detach().float().cpu())
    return {
        'atom_scores': torch.cat(atom_chunks, dim=0),
        'base_scores': torch.cat(base_chunks, dim=0),
        'unit_delta': torch.cat(unit_delta_chunks, dim=0),
    }


def scale_metric_rows(
    *,
    bank: OodEvalBank,
    scores: dict[str, torch.Tensor],
    scales: Sequence[float],
    depth: int,
) -> dict[str, list[dict[str, Any]]]:
    rows_by_scale: dict[str, list[dict[str, Any]]] = {
        'm6e_atom': metric_rows_for_scores(
            bank=bank,
            label='m6e_atom',
            scores=scores['atom_scores'],
            depth=depth,
        ),
        'qwen4_teacher': metric_rows_for_scores(
            bank=bank,
            label='qwen4_teacher',
            scores=bank.dense_scores,
            depth=depth,
        ),
    }
    base_scores = scores['base_scores']
    unit_delta = scores['unit_delta']
    for scale in scales:
        label = scale_label(scale)
        if abs(scale) < 1.0e-12:
            final_scores = scores['atom_scores']
        else:
            final_scores = base_scores + float(scale) * unit_delta
        rows_by_scale[label] = metric_rows_for_scores(
            bank=bank,
            label=f'scale_{label}',
            scores=final_scores,
            depth=depth,
        )
    return rows_by_scale


def runtime_feature_rows(
    *,
    bank: OodEvalBank,
    scores: dict[str, torch.Tensor],
    rows_by_scale: dict[str, list[dict[str, Any]]],
    scales: Sequence[float],
) -> list[dict[str, Any]]:
    atom = scores['atom_scores'].float()
    base = scores['base_scores'].float()
    unit_delta = scores['unit_delta'].float()
    final1 = base + unit_delta
    base_order = base.argsort(dim=-1, descending=True)
    final1_order = final1.argsort(dim=-1, descending=True)
    base_rank = inverse_ranks(base_order)
    final1_rank = inverse_ranks(final1_order)
    max_delta_idx = unit_delta.argmax(dim=-1)
    min_delta_idx = unit_delta.argmin(dim=-1)
    row_features: list[dict[str, Any]] = []
    m6e_rows = rows_by_scale['m6e_atom']
    teacher_rows = rows_by_scale['qwen4_teacher']

    for index in range(bank.kept_rows):
        base_top = int(base_order[index, 0])
        final_top = int(final1_order[index, 0])
        top5_base = set(int(value) for value in base_order[index, :5].tolist())
        top5_final = set(int(value) for value in final1_order[index, :5].tolist())
        row: dict[str, Any] = {
            'bank': bank.name,
            'split_group': split_group(bank.name),
            'query_id': bank.query_ids[index],
            'row_id': bank.row_ids[index],
            'source_family': bank.source_families[index],
            'row_category': bank.row_categories[index],
            'candidate_depth': bank.candidate_depths[index],
            'm6e_first_positive_rank': first_positive_rank(m6e_rows[index]),
            'teacher_first_positive_rank': first_positive_rank(teacher_rows[index]),
            'teacher_delta_ndcg@20': (
                safe_float(teacher_rows[index].get(METRIC))
                - safe_float(m6e_rows[index].get(METRIC))
            ),
        }
        base_row = base[index]
        delta_row = unit_delta[index]
        final_row = final1[index]
        row.update(
            {
                'base_margin_1_2': float(margin(base_row.unsqueeze(0), 1, 2)[0]),
                'base_margin_1_5': float(margin(base_row.unsqueeze(0), 1, 5)[0]),
                'base_margin_1_20': float(margin(base_row.unsqueeze(0), 1, 20)[0]),
                'base_std': float(base_row.std(unbiased=False)),
                'base_range': float(base_row.max() - base_row.min()),
                'base_entropy': float(tensor_entropy(base_row.unsqueeze(0))[0]),
                'delta_abs_mean': float(delta_row.abs().mean()),
                'delta_abs_max': float(delta_row.abs().max()),
                'delta_std': float(delta_row.std(unbiased=False)),
                'delta_range': float(delta_row.max() - delta_row.min()),
                'delta_pos_frac': float((delta_row > 0.0).float().mean()),
                'delta_neg_frac': float((delta_row < 0.0).float().mean()),
                'delta_on_base_top': float(delta_row[base_top]),
                'max_delta_base_rank': int(base_rank[index, int(max_delta_idx[index])]) + 1,
                'min_delta_base_rank': int(base_rank[index, int(min_delta_idx[index])]) + 1,
                'final1_top_same_base': int(base_top == final_top),
                'final1_promoted_top1_from_base_rank': int(base_rank[index, final_top]) + 1,
                'final1_top5_overlap_base': len(top5_base & top5_final),
                'final1_margin_1_2': float(margin(final_row.unsqueeze(0), 1, 2)[0]),
                'final1_margin_1_20': float(margin(final_row.unsqueeze(0), 1, 20)[0]),
                'final1_std': float(final_row.std(unbiased=False)),
                'final1_range': float(final_row.max() - final_row.min()),
                'final1_entropy': float(tensor_entropy(final_row.unsqueeze(0))[0]),
            },
        )

        scale_deltas: dict[str, float] = {}
        for scale in scales:
            label = scale_label(scale)
            scale_row = rows_by_scale[label][index]
            delta = safe_float(scale_row.get(METRIC)) - safe_float(m6e_rows[index].get(METRIC))
            scale_deltas[label] = delta
            row[f'delta_{METRIC}_scale{scale_key(label)}'] = delta
            row[f'head_first_positive_rank_scale{scale_key(label)}'] = first_positive_rank(scale_row)
        best_label = max(
            scale_deltas,
            key=lambda label: (scale_deltas[label], -float(label)),
        )
        row['oracle_best_scale'] = best_label
        row[f'oracle_best_delta_{METRIC}'] = scale_deltas[best_label]
        row['oracle_should_rerank'] = int(float(best_label) > 0.0 and scale_deltas[best_label] > 0.0)
        row_features.append(row)
    return row_features


def summarize_rows(rows: Sequence[dict[str, Any]], *, delta_column: str) -> dict[str, Any]:
    deltas = [safe_float(row.get(delta_column)) for row in rows]
    monitor = [
        row
        for row in rows
        if row.get('m6e_first_positive_rank') == 1
        and row.get('teacher_first_positive_rank') == 1
    ]
    demoted = [
        row
        for row in monitor
        if row.get('selected_first_positive_rank') not in (1, '1')
    ]
    large_loss = [row for row in monitor if safe_float(row.get(delta_column)) <= -0.05]
    teacher_mean = mean([safe_float(row.get('teacher_delta_ndcg@20')) for row in rows])
    head_mean = mean(deltas)
    return {
        'rows': len(rows),
        'positive_rows': sum(1 for value in deltas if value > 1.0e-12),
        'negative_rows': sum(1 for value in deltas if value < -1.0e-12),
        'mean_delta_ndcg@20': head_mean,
        'mean_teacher_delta_ndcg@20': teacher_mean,
        'teacher_capture_rate_ndcg@20': (
            head_mean / teacher_mean if abs(teacher_mean) > 1.0e-12 else 0.0
        ),
        'noharm_monitor_rows': len(monitor),
        'rank1_demotion_rows': len(demoted),
        'rank1_demotion_rate': len(demoted) / len(monitor) if monitor else 0.0,
        'large_loss_rows': len(large_loss),
        'large_loss_rate': len(large_loss) / len(monitor) if monitor else 0.0,
    }


def select_fixed_policy(
    rows: Sequence[dict[str, Any]],
    *,
    scale: float,
    name: str,
) -> list[dict[str, Any]]:
    label = scale_label(scale)
    suffix = scale_key(label)
    output: list[dict[str, Any]] = []
    for row in rows:
        copied = dict(row)
        copied['policy'] = name
        copied['selected_scale'] = label
        copied['selected_delta_ndcg@20'] = safe_float(row.get(f'delta_{METRIC}_scale{suffix}'))
        copied['selected_first_positive_rank'] = row.get(
            f'head_first_positive_rank_scale{suffix}',
        )
        output.append(copied)
    return output


def select_gate_policy(
    rows: Sequence[dict[str, Any]],
    *,
    probs: np.ndarray,
    threshold: float,
    scale: float,
    name: str,
) -> list[dict[str, Any]]:
    use_label = scale_label(scale)
    use_suffix = scale_key(use_label)
    noop_suffix = scale_key(scale_label(0.0))
    output: list[dict[str, Any]] = []
    for row, prob in zip(rows, probs):
        use_rerank = float(prob) >= float(threshold)
        suffix = use_suffix if use_rerank else noop_suffix
        copied = dict(row)
        copied['policy'] = name
        copied['gate_probability'] = float(prob)
        copied['gate_threshold'] = float(threshold)
        copied['selected_scale'] = use_label if use_rerank else scale_label(0.0)
        copied['selected_delta_ndcg@20'] = safe_float(row.get(f'delta_{METRIC}_scale{suffix}'))
        copied['selected_first_positive_rank'] = row.get(
            f'head_first_positive_rank_scale{suffix}',
        )
        output.append(copied)
    return output


def policy_breakdowns(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def grouped(key: str) -> dict[str, Any]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            buckets.setdefault(str(row.get(key) or 'unknown'), []).append(row)
        return {
            value: summarize_rows(group_rows, delta_column='selected_delta_ndcg@20')
            for value, group_rows in sorted(buckets.items())
        }

    return {
        'all': summarize_rows(rows, delta_column='selected_delta_ndcg@20'),
        'by_bank': grouped('bank'),
        'by_split_group': grouped('split_group'),
        'by_source_family': grouped('source_family'),
        'selected_scale_counts': {
            scale: sum(1 for row in rows if str(row.get('selected_scale')) == scale)
            for scale in sorted({str(row.get('selected_scale')) for row in rows})
        },
    }


def matrix(rows: Sequence[dict[str, Any]], features: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [[safe_float(row.get(feature)) for feature in features] for row in rows],
        dtype=np.float64,
    )


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def train_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    lr: float,
    l2: float,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    rng = np.random.default_rng(seed)
    n, d = x.shape
    weights = rng.normal(0.0, 0.01, size=d + 1)
    xb = np.concatenate([x, np.ones((n, 1), dtype=np.float64)], axis=1)
    pos = max(1, int(y.sum()))
    neg = max(1, int(n - y.sum()))
    sample_weights = np.where(y > 0, n / (2.0 * pos), n / (2.0 * neg))
    history: list[dict[str, float]] = []
    for epoch in range(1, max(1, epochs) + 1):
        probs = sigmoid(xb @ weights)
        grad_logits = (probs - y) * sample_weights
        grad = xb.T @ grad_logits / max(1, n)
        grad[:-1] += float(l2) * weights[:-1]
        weights -= float(lr) * grad
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 10) == 0:
            pred = (probs >= 0.5).astype(np.float64)
            loss = -(
                y * np.log(np.maximum(probs, 1.0e-12))
                + (1.0 - y) * np.log(np.maximum(1.0 - probs, 1.0e-12))
            )
            history.append(
                {
                    'epoch': float(epoch),
                    'loss': float((loss * sample_weights).mean()),
                    'accuracy_at_0p5': float((pred == y).mean()),
                    'positive_rate_at_0p5': float(pred.mean()),
                },
            )
    return weights, history


def predict_logistic(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    xb = np.concatenate([x, np.ones((len(x), 1), dtype=np.float64)], axis=1)
    return sigmoid(xb @ weights)


def tune_threshold(
    rows: Sequence[dict[str, Any]],
    probs: np.ndarray,
    *,
    scale: float,
    large_loss_weight: float,
    negative_rate_weight: float,
) -> tuple[float, dict[str, Any]]:
    best_threshold = 0.50
    best_summary: dict[str, Any] | None = None
    best_score = -float('inf')
    for threshold in [index / 100.0 for index in range(5, 96, 5)]:
        policy_rows = select_gate_policy(
            rows,
            probs=probs,
            threshold=threshold,
            scale=scale,
            name=f'tune_scale{scale_key(scale_label(scale))}',
        )
        summary = policy_breakdowns(policy_rows)['all']
        negative_rate = summary['negative_rows'] / max(1, summary['rows'])
        score = (
            safe_float(summary['mean_delta_ndcg@20'])
            - float(large_loss_weight) * safe_float(summary['large_loss_rate'])
            - float(negative_rate_weight) * negative_rate
        )
        if score > best_score:
            best_score = score
            best_threshold = threshold
            best_summary = summary
    assert best_summary is not None
    return best_threshold, {'selection_score': best_score, **best_summary}


def feature_target(row: dict[str, Any], scale: float, margin_value: float) -> int:
    suffix = scale_key(scale_label(scale))
    return int(safe_float(row.get(f'delta_{METRIC}_scale{suffix}')) > float(margin_value))


def evaluate_gate_models(
    rows: Sequence[dict[str, Any]],
    *,
    gate_scales: Sequence[float],
    features: Sequence[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    train_rows = [row for row in rows if row.get('split_group') == 'validation']
    test_rows = [row for row in rows if row.get('split_group') == 'test']
    holdout_rows = [row for row in rows if row.get('split_group') == 'holdout']
    if len(train_rows) < 2:
        raise ValueError('too few validation rows for gate training')

    x_train_raw = matrix(train_rows, features)
    feature_mean = x_train_raw.mean(axis=0)
    feature_std = x_train_raw.std(axis=0)
    feature_std[feature_std < 1.0e-9] = 1.0
    x_train = (x_train_raw - feature_mean) / feature_std

    outputs: dict[str, Any] = {
        'feature_columns': list(features),
        'train_rows': len(train_rows),
        'test_rows': len(test_rows),
        'holdout_rows': len(holdout_rows),
        'models': {},
    }
    for model_index, scale in enumerate(gate_scales):
        y_train = np.asarray(
            [feature_target(row, scale, float(args.gate_label_margin)) for row in train_rows],
            dtype=np.float64,
        )
        weights, history = train_logistic(
            x_train,
            y_train,
            epochs=int(args.epochs),
            lr=float(args.learning_rate),
            l2=float(args.l2),
            seed=int(args.seed) + model_index,
        )
        train_probs = predict_logistic(x_train, weights)
        threshold, threshold_summary = tune_threshold(
            train_rows,
            train_probs,
            scale=scale,
            large_loss_weight=float(args.large_loss_weight),
            negative_rate_weight=float(args.negative_rate_weight),
        )
        scale_name = scale_label(scale)
        model_payload: dict[str, Any] = {
            'scale': scale_name,
            'positive_train_rows': int(y_train.sum()),
            'threshold': threshold,
            'threshold_train_summary': threshold_summary,
            'history': history,
            'weights': [float(value) for value in weights],
            'splits': {},
        }
        for split_name, split_rows in [
            ('validation', train_rows),
            ('test', test_rows),
            ('holdout', holdout_rows),
            ('all', list(rows)),
        ]:
            if not split_rows:
                continue
            x_raw = matrix(split_rows, features)
            x = (x_raw - feature_mean) / feature_std
            probs = predict_logistic(x, weights)
            policy_rows = select_gate_policy(
                split_rows,
                probs=probs,
                threshold=threshold,
                scale=scale,
                name=f'logistic_gate_scale{scale_key(scale_name)}',
            )
            model_payload['splits'][split_name] = policy_breakdowns(policy_rows)
        outputs['models'][f'logistic_gate_scale{scale_key(scale_name)}'] = model_payload
    outputs['feature_mean'] = [float(value) for value in feature_mean]
    outputs['feature_std'] = [float(value) for value in feature_std]
    return outputs


def compact_row(name: str, summary: dict[str, Any]) -> dict[str, Any]:
    all_summary = summary['all'] if 'all' in summary else summary
    return {
        'policy': name,
        'rows': all_summary['rows'],
        'mean_delta_ndcg@20': all_summary['mean_delta_ndcg@20'],
        'negative_rows': all_summary['negative_rows'],
        'teacher_capture_rate_ndcg@20': all_summary['teacher_capture_rate_ndcg@20'],
        'rank1_demotion_rate': all_summary['rank1_demotion_rate'],
        'large_loss_rate': all_summary['large_loss_rate'],
    }


def format_float(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:+.6f}' if abs(value) > 1.0e-12 else '0.000000'
    return str(value)


def markdown_table(rows: Sequence[dict[str, Any]], columns: Sequence[tuple[str, str]]) -> list[str]:
    lines = [
        '| ' + ' | '.join(title for title, _key in columns) + ' |',
        '| ' + ' | '.join('---' for _title, _key in columns) + ' |',
    ]
    for row in rows:
        lines.append(
            '| ' + ' | '.join(format_float(row.get(key, '')) for _title, key in columns) + ' |',
        )
    return lines


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    fixed_rows = [
        compact_row(name, value)
        for name, value in summary['fixed_policies'].items()
    ]
    gate_rows: list[dict[str, Any]] = []
    for name, model in summary['gate_models']['models'].items():
        split_summary = model['splits'].get('all')
        if split_summary is not None:
            row = compact_row(name, split_summary)
            row['threshold'] = model['threshold']
            row['positive_train_rows'] = model['positive_train_rows']
            gate_rows.append(row)
    lines = [
        f"# {summary['run_name']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- rows: `{summary['row_count']}`",
        f"- scalar_ablation: `{summary['scalar_ablation']}`",
        f"- checkpoint: `{summary['head_checkpoint']}`",
        '',
        '## Fixed Policies',
        '',
        *markdown_table(
            fixed_rows,
            [
                ('policy', 'policy'),
                ('rows', 'rows'),
                ('mean delta', 'mean_delta_ndcg@20'),
                ('negative rows', 'negative_rows'),
                ('teacher capture', 'teacher_capture_rate_ndcg@20'),
                ('rank1 demotion', 'rank1_demotion_rate'),
                ('large loss', 'large_loss_rate'),
            ],
        ),
        '',
        '## Logistic Gates',
        '',
        *markdown_table(
            gate_rows,
            [
                ('policy', 'policy'),
                ('threshold', 'threshold'),
                ('pos train', 'positive_train_rows'),
                ('mean delta', 'mean_delta_ndcg@20'),
                ('negative rows', 'negative_rows'),
                ('teacher capture', 'teacher_capture_rate_ndcg@20'),
                ('rank1 demotion', 'rank1_demotion_rate'),
                ('large loss', 'large_loss_rate'),
            ],
        ),
        '',
        '## Notes',
        '',
        '- Gate features exclude qrel metrics, source_family, row_category, query_id, and bank.',
        '- Qrel-derived deltas are used only as offline training/evaluation labels.',
        '- Bank/source breakdowns are available in the JSON summary.',
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scales = parse_scales(args.scale, DEFAULT_SCALES)
    gate_scales = parse_scales(args.gate_scale, DEFAULT_GATE_SCALES)
    gate_scales = [scale for scale in gate_scales if scale > 0.0]

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    head_label, head, init_checkpoint, payload = load_head(
        args.head_checkpoint,
        device,
        delta_scale_override=1.0,
    )
    if args.init_checkpoint is not None:
        init_checkpoint = args.init_checkpoint
    scalar_ablation = resolve_scalar_ablation(str(args.scalar_ablation), payload)
    retriever = load_retriever(init_checkpoint, device=device)
    freeze_module(retriever)

    all_rows: list[dict[str, Any]] = []
    banks_summary: dict[str, Any] = {}
    for root_index, root in enumerate(args.candidate_root):
        bank = load_ood_eval_bank(
            root,
            name=root_label(root),
            candidate_k=int(args.candidate_k),
            max_rows=int(args.max_rows),
            seed=int(args.seed) + root_index,
        )
        banks_summary[bank.name] = {
            'root': str(root),
            'rows': bank.kept_rows,
            'dropped_rows': bank.dropped_rows,
            'split_group': split_group(bank.name),
        }
        scores = score_bank_with_payloads(
            head=head,
            retriever=retriever,
            bank=bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=scalar_ablation,
        )
        rows_by_scale = scale_metric_rows(
            bank=bank,
            scores=scores,
            scales=scales,
            depth=int(args.candidate_k),
        )
        all_rows.extend(
            runtime_feature_rows(
                bank=bank,
                scores=scores,
                rows_by_scale=rows_by_scale,
                scales=scales,
            ),
        )

    all_rows.sort(key=row_key)
    feature_path = args.output_dir / 'rankstage_l2_atom_runtime_gate_features.jsonl'
    feature_csv_path = args.output_dir / 'rankstage_l2_atom_runtime_gate_features.csv'
    write_jsonl(feature_path, all_rows)
    write_csv(feature_csv_path, all_rows)

    fixed_policies: dict[str, Any] = {}
    for scale in scales:
        name = f'fixed_scale_{scale_key(scale_label(scale))}'
        policy_rows = select_fixed_policy(all_rows, scale=scale, name=name)
        fixed_policies[name] = policy_breakdowns(policy_rows)

    oracle_rows: list[dict[str, Any]] = []
    for row in all_rows:
        scale = float(row['oracle_best_scale'])
        oracle_rows.extend(select_fixed_policy([row], scale=scale, name='per_row_oracle'))
    fixed_policies['per_row_oracle'] = policy_breakdowns(oracle_rows)

    gate_models = evaluate_gate_models(
        all_rows,
        gate_scales=gate_scales,
        features=FEATURE_COLUMNS,
        args=args,
    )

    summary = {
        'run_name': str(args.run_name),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'elapsed_seconds': time.perf_counter() - started,
        'device': str(device),
        'head_checkpoint': str(args.head_checkpoint),
        'head_label': head_label,
        'head_payload_architecture': payload.get('architecture'),
        'init_checkpoint': str(init_checkpoint),
        'scalar_ablation': scalar_ablation,
        'scalar_ablation_request': str(args.scalar_ablation),
        'candidate_k': int(args.candidate_k),
        'candidate_roots': [str(root) for root in args.candidate_root],
        'banks': banks_summary,
        'scales': [scale_label(scale) for scale in scales],
        'gate_scales': [scale_label(scale) for scale in gate_scales],
        'row_count': len(all_rows),
        'feature_columns': list(FEATURE_COLUMNS),
        'outputs': {
            'features_jsonl': str(feature_path),
            'features_csv': str(feature_csv_path),
            'summary_json': str(args.output_dir / 'rankstage_l2_atom_runtime_gate_summary.json'),
            'summary_md': str(args.output_dir / 'rankstage_l2_atom_runtime_gate_summary.md'),
        },
        'fixed_policies': fixed_policies,
        'gate_models': gate_models,
    }
    write_json(args.output_dir / 'rankstage_l2_atom_runtime_gate_summary.json', summary)
    write_markdown(args.output_dir / 'rankstage_l2_atom_runtime_gate_summary.md', summary)
    print(
        json.dumps(
            {
                'elapsed_seconds': summary['elapsed_seconds'],
                'output_dir': str(args.output_dir),
                'row_count': len(all_rows),
                'run_name': str(args.run_name),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
