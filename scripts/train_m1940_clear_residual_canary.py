#!/usr/bin/env python3
"""Train the bounded M1940 CLEAR-style learned-sparse residual canary."""

from __future__ import annotations

import argparse
import copy
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_m1939_bm25_residual_observability as m1939  # noqa: E402
import train_m1918_parent_response_canary as m1918  # noqa: E402


SCHEMA = 'm1940_clear_residual_canary_v1'
PARENT = 'm1914'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', choices=(PARENT,), default=PARENT)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--heldout-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--candidate-count', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=5.0e-6)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--parent-weight', type=float, default=1.0)
    parser.add_argument('--support-weight', type=float, default=0.50)
    parser.add_argument('--residual-weight', type=float, default=0.20)
    parser.add_argument('--selective-pplx-weight', type=float, default=0.05)
    parser.add_argument('--df-weight', type=float, default=0.01)
    parser.add_argument('--base-margin', type=float, default=0.20)
    parser.add_argument('--residual-strength', type=float, default=0.50)
    parser.add_argument('--maximum-extra-margin', type=float, default=2.0)
    parser.add_argument('--df-refresh-steps', type=int, default=32)
    parser.add_argument('--df-probe-documents', type=int, default=256)
    parser.add_argument('--eval-steps', default='0,32,64,128,256')
    parser.add_argument('--eval-batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1940)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1940')
    parser.add_argument('--clearml-task', default='m1940-clear-residual-canary')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1940-train] {message}', flush=True)


def best_score(
    candidates: Sequence[Mapping[str, Any]],
    label: str,
    scores: Mapping[str, float],
) -> float:
    return max(
        float(scores[str(item['key'])])
        for item in candidates
        if item['label'] == label
    )


def select_candidates(
    row: Mapping[str, Any],
    *,
    bm25: m1939.BM25,
    candidate_count: int,
) -> dict[str, Any]:
    candidates = list(row['candidates'])
    positives = [item for item in candidates if item['label'] == 'positive']
    negatives = [item for item in candidates if item['label'] == 'negative']
    if not positives or not negatives:
        raise ValueError('teacher row lacks a positive or negative')
    if candidate_count < 4 or candidate_count > len(candidates):
        raise ValueError('invalid candidate count')

    query = str(row['query'])
    bm25_scores = {
        str(item['key']): bm25.score(query, str(item['key']))
        for item in candidates
    }
    parent_scores = {
        str(item['key']): float(item['scores'][PARENT])
        for item in candidates
    }
    pplx_scores = {
        str(item['key']): float(item['scores']['pplx'])
        for item in candidates
    }
    margins = {
        'bm25': (
            best_score(candidates, 'positive', bm25_scores)
            - best_score(candidates, 'negative', bm25_scores)
        ),
        'parent': (
            best_score(candidates, 'positive', parent_scores)
            - best_score(candidates, 'negative', parent_scores)
        ),
        'pplx': (
            best_score(candidates, 'positive', pplx_scores)
            - best_score(candidates, 'negative', pplx_scores)
        ),
    }

    selected: list[Mapping[str, Any]] = []
    selected_keys: set[str] = set()

    def add(item: Mapping[str, Any]) -> None:
        key = str(item['key'])
        if key not in selected_keys and len(selected) < candidate_count:
            selected.append(item)
            selected_keys.add(key)

    positive_limit = max(1, candidate_count // 4)
    for item in sorted(
        positives,
        key=lambda value: (-pplx_scores[str(value['key'])], str(value['key'])),
    )[:positive_limit]:
        add(item)
    for score_map in (bm25_scores, parent_scores, pplx_scores):
        for item in sorted(
            negatives,
            key=lambda value, mapping=score_map: (
                -mapping[str(value['key'])],
                str(value['key']),
            ),
        ):
            add(item)
            break
    for item in sorted(
        negatives,
        key=lambda value: (
            -max(
                parent_scores[str(value['key'])],
                pplx_scores[str(value['key'])],
            ),
            str(value['key']),
        ),
    ):
        add(item)
    remaining = [item for item in candidates if item['label'] != 'positive']
    for item in sorted(
        remaining,
        key=lambda value: (-parent_scores[str(value['key'])], str(value['key'])),
    ):
        add(item)
    for item in sorted(
        positives,
        key=lambda value: (-pplx_scores[str(value['key'])], str(value['key'])),
    ):
        add(item)
    if len(selected) != candidate_count:
        raise RuntimeError('could not fill the candidate set')
    labels = [
        1 if item['label'] == 'positive' else 0 if item['label'] == 'negative' else -1
        for item in selected
    ]
    if 1 not in labels or 0 not in labels:
        raise RuntimeError('selected set lacks a positive or negative')
    return {
        'query_id': row['query_id'],
        'query_hash': row['query_hash'],
        'query': query,
        'subset': row['subset'],
        'candidates': selected,
        'labels': labels,
        'parent_scores': [parent_scores[str(item['key'])] for item in selected],
        'pplx_scores': [pplx_scores[str(item['key'])] for item in selected],
        'bm25_margin': margins['bm25'],
        'parent_margin': margins['parent'],
        'pplx_margin': margins['pplx'],
        'stratum': 'residual' if margins['bm25'] <= 0.0 else 'protection',
        'selective_pplx': (
            margins['bm25'] <= 0.0
            and margins['parent'] <= 0.0
            and margins['pplx'] > 0.0
        ),
    }


def prepare_rows(
    train_path: Path,
    heldout_path: Path,
    candidate_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], m1939.BM25]:
    raw_train = m1939.load_rows(train_path, 'train')
    raw_heldout = m1939.load_rows(heldout_path, 'heldout')
    documents = m1939.collect_documents((*raw_train, *raw_heldout))
    bm25 = m1939.BM25(documents, k1=1.5, b=0.75)
    train = [
        select_candidates(row, bm25=bm25, candidate_count=candidate_count)
        for row in raw_train
    ]
    heldout = [
        select_candidates(row, bm25=bm25, candidate_count=candidate_count)
        for row in raw_heldout
    ]
    return train, heldout, bm25


def stratified_training_order(
    rows: Sequence[Mapping[str, Any]],
    *,
    steps: int,
    batch_size: int,
    seed: int,
) -> list[list[int]]:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(str(row['subset']), str(row['stratum']))].append(index)
    expected = {
        (subset, stratum)
        for subset in ('fever', 'hotpotqa', 'nq')
        for stratum in ('protection', 'residual')
    }
    if set(groups) != expected:
        raise ValueError(f'incomplete source/stratum groups: {sorted(groups)}')
    generator = random.Random(seed)
    for values in groups.values():
        generator.shuffle(values)
    group_names = sorted(groups)
    pointers = {name: 0 for name in group_names}
    schedule = []
    group_pointer = 0
    for _ in range(steps):
        batch = []
        for _ in range(batch_size):
            name = group_names[group_pointer % len(group_names)]
            group_pointer += 1
            values = groups[name]
            pointer = pointers[name]
            if pointer >= len(values):
                generator.shuffle(values)
                pointer = 0
            batch.append(values[pointer])
            pointers[name] = pointer + 1
        schedule.append(batch)
    return schedule


def row_margin(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if not len(positives) or not len(negatives):
        raise ValueError('row lacks a positive or negative')
    return positives.max() - negatives.max()


def residual_pairwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    bm25_margins: torch.Tensor,
    *,
    bm25_scale: float,
    base_margin: float,
    strength: float,
    maximum_extra_margin: float,
) -> torch.Tensor:
    centered = scores - scores.mean(dim=1, keepdim=True)
    scale = scores.std(dim=1, keepdim=True).clamp_min(1.0e-6).detach()
    normalized = centered / scale
    losses = []
    for row_scores, row_labels, lexical_margin in zip(
        normalized,
        labels,
        bm25_margins,
        strict=True,
    ):
        if float(lexical_margin) > 0.0:
            continue
        extra = min(
            max(-float(lexical_margin) / bm25_scale, 0.0),
            maximum_extra_margin,
        )
        required = base_margin + strength * extra
        losses.append(functional.softplus(required - row_margin(row_scores, row_labels)))
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def selective_pplx_loss(
    scores: torch.Tensor,
    pplx_scores: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if not bool(mask.any()):
        return scores.sum() * 0.0
    return m1918.candidate_kl(scores[mask], pplx_scores[mask])


def margin_summary(
    margins: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    bm25_errors = np.asarray(
        [float(row['bm25_margin']) <= 0.0 for row in rows],
        dtype=np.bool_,
    )
    correct = ~bm25_errors
    rescues = margins[bm25_errors] > 0.0
    harms = margins[correct] <= 0.0
    return {
        'bm25_error_rows': int(bm25_errors.sum()),
        'rescue_rate_given_bm25_error': (
            float(rescues.mean()) if len(rescues) else 0.0
        ),
        'harm_rate_given_bm25_correct': (
            float(harms.mean()) if len(harms) else 0.0
        ),
    }


@torch.no_grad()
def evaluate(
    model: Any,
    frozen: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    frozen.eval()
    current_scores = []
    parent_scores = []
    pplx_scores = []
    labels = []
    query_values = []
    document_values = []
    support_cosines = []
    subsets = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        scores, queries, documents = m1918.batch_surfaces(
            model,
            tokenizer,
            batch,
            parent=PARENT,
            device=device,
        )
        frozen_scores, frozen_queries, frozen_documents = m1918.batch_surfaces(
            frozen,
            tokenizer,
            batch,
            parent=PARENT,
            device=device,
        )
        support_cosines.append(
            1.0 - float(
                m1918.support_loss(
                    queries,
                    documents,
                    frozen_queries,
                    frozen_documents,
                ).item()
            )
        )
        current_scores.append(scores.cpu())
        parent_scores.append(frozen_scores.cpu())
        pplx_scores.append(torch.tensor([row['pplx_scores'] for row in batch]))
        labels.append(torch.tensor([row['labels'] for row in batch]))
        query_values.append(queries.cpu())
        document_values.append(documents.flatten(0, 1).cpu())
        subsets.extend(str(row['subset']) for row in batch)
    scores = torch.cat(current_scores).float()
    frozen_scores = torch.cat(parent_scores).float()
    dense_scores = torch.cat(pplx_scores).float()
    label_values = torch.cat(labels).long()
    query_surface = torch.cat(query_values).float()
    document_surface = torch.cat(document_values).float()

    score_array = scores.numpy()
    frozen_array = frozen_scores.numpy()
    label_array = label_values.numpy()
    margins = np.asarray([
        float(row_margin(row_scores, row_labels))
        for row_scores, row_labels in zip(scores, label_values, strict=True)
    ])
    frozen_margins = np.asarray([
        float(row_margin(row_scores, row_labels))
        for row_scores, row_labels in zip(frozen_scores, label_values, strict=True)
    ])
    subset_metrics = {}
    subset_residual = {}
    for subset in sorted(set(subsets)):
        indices = np.asarray(
            [index for index, value in enumerate(subsets) if value == subset],
            dtype=np.int64,
        )
        subset_metrics[subset] = m1918.label_metrics(
            score_array[indices],
            label_array[indices],
        )
        subset_residual[subset] = margin_summary(
            margins[indices],
            [rows[index] for index in indices],
        )

    parent_top = frozen_array.argmax(axis=1)
    current_top = score_array.argmax(axis=1)
    eligible = label_array[np.arange(len(label_array)), parent_top] == 1
    retention = (
        float(np.mean(label_array[np.arange(len(label_array)), current_top][eligible] == 1))
        if np.any(eligible)
        else 1.0
    )
    return {
        'label': m1918.label_metrics(score_array, label_array),
        'parent_label': m1918.label_metrics(frozen_array, label_array),
        'parent_kl': float(m1918.candidate_kl(scores, frozen_scores).item()),
        'pplx_kl': float(m1918.candidate_kl(scores, dense_scores).item()),
        'parent_top1_agreement': float(
            (scores.argmax(dim=1) == frozen_scores.argmax(dim=1)).float().mean()
        ),
        'parent_positive_top1_retention': retention,
        'support_cosine': float(np.mean(support_cosines)),
        'cost': {
            'queries': m1918.cost_metrics(query_surface),
            'documents': m1918.cost_metrics(document_surface),
        },
        'residual': margin_summary(margins, rows),
        'parent_residual': margin_summary(frozen_margins, rows),
        'subsets': subset_metrics,
        'subset_residual': subset_residual,
        'finite': bool(torch.isfinite(scores).all()),
    }


def checkpoint_gate(
    metrics: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    step: int,
) -> dict[str, Any]:
    rescue_gain = (
        metrics['residual']['rescue_rate_given_bm25_error']
        - baseline['residual']['rescue_rate_given_bm25_error']
    )
    subset_rescue_deltas = {
        subset: (
            metrics['subset_residual'][subset]['rescue_rate_given_bm25_error']
            - baseline['subset_residual'][subset]['rescue_rate_given_bm25_error']
        )
        for subset in baseline['subset_residual']
    }
    macro_rescue_gain = float(np.mean(list(subset_rescue_deltas.values())))
    harm_delta = (
        metrics['residual']['harm_rate_given_bm25_correct']
        - baseline['residual']['harm_rate_given_bm25_correct']
    )
    subset_harm_deltas = {
        subset: (
            metrics['subset_residual'][subset]['harm_rate_given_bm25_correct']
            - baseline['subset_residual'][subset]['harm_rate_given_bm25_correct']
        )
        for subset in baseline['subset_residual']
    }
    document_cost_ratio = (
        metrics['cost']['documents']['mean_nonzero']
        / baseline['cost']['documents']['mean_nonzero']
    )
    gate = {
        'trained_checkpoint': step > 0,
        'global_rescue_gain': rescue_gain,
        'macro_rescue_gain': macro_rescue_gain,
        'subset_rescue_delta_floor': min(subset_rescue_deltas.values()),
        'global_harm_delta': harm_delta,
        'subset_harm_delta_ceiling': max(subset_harm_deltas.values()),
        'global_rescue_pass': rescue_gain >= 0.010,
        'macro_rescue_pass': macro_rescue_gain >= 0.005,
        'subset_rescue_pass': min(subset_rescue_deltas.values()) >= -0.020,
        'global_harm_pass': harm_delta <= 0.005,
        'subset_harm_pass': max(subset_harm_deltas.values()) <= 0.020,
        'ranking_pass': all(
            metrics['label'][name] >= baseline['label'][name]
            for name in ('pairwise_accuracy', 'positive_top1', 'positive_mrr')
        ),
        'parent_retention_pass': (
            metrics['parent_positive_top1_retention'] >= 0.99
        ),
        'support_pass': metrics['support_cosine'] >= 0.995,
        'document_cost_ratio': document_cost_ratio,
        'cost_pass': (
            document_cost_ratio <= 1.05
            and metrics['cost']['documents']['max_df_ratio']
            <= baseline['cost']['documents']['max_df_ratio'] + 0.005
        ),
        'finite_pass': bool(metrics['finite']),
        'subset_rescue_deltas': subset_rescue_deltas,
        'subset_harm_deltas': subset_harm_deltas,
    }
    gate['pass'] = all(
        bool(gate[name])
        for name in (
            'trained_checkpoint',
            'global_rescue_pass',
            'macro_rescue_pass',
            'subset_rescue_pass',
            'global_harm_pass',
            'subset_harm_pass',
            'ranking_pass',
            'parent_retention_pass',
            'support_pass',
            'cost_pass',
            'finite_pass',
        )
    )
    return gate


def save_checkpoint(
    path: Path,
    model: Any,
    trainable_names: Sequence[str],
    payload: Mapping[str, Any],
) -> None:
    state = model.state_dict()
    temporary = path.with_suffix(f'{path.suffix}.tmp')
    torch.save(
        {
            'schema': SCHEMA,
            **payload,
            'trainable_state_dict': {
                name: state[name].detach().cpu() for name in trainable_names
            },
        },
        temporary,
    )
    temporary.replace(path)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(f'{path.suffix}.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    eval_steps = m1918.parse_eval_steps(args.eval_steps, args.steps)
    args.output_dir.mkdir(parents=True)
    m1918.set_seed(args.seed)
    task = m1918.init_clearml(args)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    training_rows, heldout_rows, bm25 = prepare_rows(
        args.train_data,
        args.heldout_data,
        args.candidate_count,
    )
    error_magnitudes = [
        abs(float(row['bm25_margin']))
        for row in training_rows
        if float(row['bm25_margin']) <= 0.0
    ]
    bm25_scale = max(statistics.median(error_magnitudes), 1.0e-3)
    schedule = stratified_training_order(
        training_rows,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    tokenizer, model = m1918.load_parent_model(args.model_path, device)
    frozen = copy.deepcopy(model).eval()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    trainable_names = m1918.configure_trainable(model, PARENT)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    total_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    probe_documents = []
    seen = set()
    for row in training_rows:
        for item in row['candidates']:
            text = (
                str(item['text'])
                if not item.get('title')
                else f"{item['title']}\n{item['text']}"
            )
            if text not in seen:
                seen.add(text)
                probe_documents.append(text)
            if len(probe_documents) >= args.df_probe_documents:
                break
        if len(probe_documents) >= args.df_probe_documents:
            break
    baseline_df = m1918.corpus_df(
        frozen,
        tokenizer,
        probe_documents,
        parent=PARENT,
        device=device,
    )
    df_weights = 0.01 * torch.square(baseline_df)
    baseline = evaluate(
        model,
        frozen,
        tokenizer,
        heldout_rows,
        device=device,
        batch_size=args.eval_batch_size,
    )
    log(
        f"baseline rescue={baseline['residual']['rescue_rate_given_bm25_error']:.6f} "
        f"harm={baseline['residual']['harm_rate_given_bm25_correct']:.6f} "
        f'bm25_scale={bm25_scale:.6f}'
    )
    evaluations = [{
        'step': 0,
        'metrics': baseline,
        'gate': checkpoint_gate(baseline, baseline, step=0),
        'pass': False,
    }]
    best = None
    loss_totals: dict[str, float] = defaultdict(float)
    for step, indices in enumerate(schedule, start=1):
        model.train()
        batch = [training_rows[index] for index in indices]
        scores, queries, documents = m1918.batch_surfaces(
            model,
            tokenizer,
            batch,
            parent=PARENT,
            device=device,
        )
        with torch.no_grad():
            parent_scores, parent_queries, parent_documents = m1918.batch_surfaces(
                frozen,
                tokenizer,
                batch,
                parent=PARENT,
                device=device,
            )
        labels = torch.tensor(
            [row['labels'] for row in batch],
            dtype=torch.long,
            device=device,
        )
        pplx_scores = torch.tensor(
            [row['pplx_scores'] for row in batch],
            dtype=torch.float32,
            device=device,
        )
        bm25_margins = torch.tensor(
            [row['bm25_margin'] for row in batch],
            dtype=torch.float32,
            device=device,
        )
        pplx_mask = torch.tensor(
            [row['selective_pplx'] for row in batch],
            dtype=torch.bool,
            device=device,
        )
        losses = {
            'parent': m1918.candidate_kl(scores, parent_scores),
            'support': m1918.support_loss(
                queries,
                documents,
                parent_queries,
                parent_documents,
            ),
            'residual': residual_pairwise_loss(
                scores,
                labels,
                bm25_margins,
                bm25_scale=bm25_scale,
                base_margin=args.base_margin,
                strength=args.residual_strength,
                maximum_extra_margin=args.maximum_extra_margin,
            ),
            'selective_pplx': selective_pplx_loss(
                scores,
                pplx_scores,
                pplx_mask,
            ),
            'df': m1918.df_penalty(documents, df_weights.to(device)),
        }
        total = (
            args.parent_weight * losses['parent']
            + args.support_weight * losses['support']
            + args.residual_weight * losses['residual']
            + args.selective_pplx_weight * losses['selective_pplx']
            + args.df_weight * losses['df']
        )
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters, args.max_grad_norm)
        optimizer.step()
        loss_totals['total'] += float(total.detach())
        for name, loss in losses.items():
            loss_totals[name] += float(loss.detach())
        if step % args.df_refresh_steps == 0:
            current_df = m1918.corpus_df(
                model,
                tokenizer,
                probe_documents,
                parent=PARENT,
                device=device,
            )
            excess = torch.relu(current_df - baseline_df - 0.005)
            df_weights = torch.square(excess) + 0.01 * torch.square(baseline_df)
        if step not in eval_steps:
            continue
        metrics = evaluate(
            model,
            frozen,
            tokenizer,
            heldout_rows,
            device=device,
            batch_size=args.eval_batch_size,
        )
        gate = checkpoint_gate(metrics, baseline, step=step)
        evaluation = {
            'step': step,
            'metrics': metrics,
            'gate': gate,
            'pass': gate['pass'],
            'mean_training_losses': {
                name: value / step for name, value in loss_totals.items()
            },
        }
        evaluations.append(evaluation)
        log(
            f"step={step} rescue={metrics['residual']['rescue_rate_given_bm25_error']:.6f} "
            f"harm={metrics['residual']['harm_rate_given_bm25_correct']:.6f} "
            f"pair={metrics['label']['pairwise_accuracy']:.6f} "
            f"support={metrics['support_cosine']:.6f} pass={gate['pass']}"
        )
        if gate['pass'] and (
            best is None
            or gate['macro_rescue_gain'] > best['gate']['macro_rescue_gain']
        ):
            best = evaluation
            save_checkpoint(
                args.output_dir / 'checkpoint-selected.pt',
                model,
                trainable_names,
                {'step': step, 'gate': gate},
            )
        if task is not None:
            logger = task.get_logger()
            logger.report_scalar(
                'heldout',
                'bm25_error_rescue',
                metrics['residual']['rescue_rate_given_bm25_error'],
                step,
            )
            logger.report_scalar(
                'heldout',
                'lexical_correct_harm',
                metrics['residual']['harm_rate_given_bm25_correct'],
                step,
            )

    payload = {
        'schema': SCHEMA,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'train_rows': len(training_rows),
            'heldout_rows': len(heldout_rows),
            'bm25_unique_documents': bm25.document_count,
            'bm25_scale': bm25_scale,
            'df_probe_documents': len(probe_documents),
        },
        'trainable': {
            'names': trainable_names,
            'parameter_count': trainable_count,
            'total_parameter_count': total_count,
            'fraction': trainable_count / total_count,
        },
        'evaluations': evaluations,
        'selected_step': None if best is None else best['step'],
        'decision': (
            'authorize_native_m1940_replay'
            if best is not None
            else 'reject_m1940_residual_canary'
        ),
        'clearml_task_id': None if task is None else task.id,
    }
    atomic_write_json(args.output_dir / 'summary.json', payload)
    if task is not None:
        task.close()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
