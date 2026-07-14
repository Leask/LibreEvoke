#!/usr/bin/env python3
"""Run the paired M1918 mature sparse parent response canary."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional


SCHEMA = 'm1918_parent_response_canary_v1'
PARENTS = ('opensearch', 'm1914')
M1914_QUERY_POWER = 1.851864
M1914_DOCUMENT_POWER = 0.562796
M1914_SCORE_SCALE = 0.696368


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', choices=PARENTS, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--heldout-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--candidate-count', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=1.0e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--parent-weight', type=float, default=1.0)
    parser.add_argument('--support-weight', type=float, default=0.25)
    parser.add_argument('--pplx-weight', type=float, default=0.25)
    parser.add_argument('--pairwise-weight', type=float, default=0.10)
    parser.add_argument('--df-weight', type=float, default=0.01)
    parser.add_argument('--pairwise-margin', type=float, default=0.20)
    parser.add_argument('--df-refresh-steps', type=int, default=25)
    parser.add_argument('--df-probe-documents', type=int, default=256)
    parser.add_argument('--eval-steps', default='0,25,50,100')
    parser.add_argument('--eval-batch-size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1918)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1918')
    parser.add_argument('--clearml-task', default='m1918-parent-response-canary')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1918-train] {message}', flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_eval_steps(value: str, steps: int) -> tuple[int, ...]:
    parsed = {int(item.strip()) for item in value.split(',') if item.strip()}
    parsed.update((0, steps))
    if any(item < 0 or item > steps for item in parsed):
        raise ValueError('eval steps must be inside the training interval')
    return tuple(sorted(parsed))


def score_rank(candidates: Sequence[Mapping[str, Any]], route: str) -> dict[str, int]:
    ranking = sorted(
        candidates,
        key=lambda row: (-float(row['scores'][route]), str(row['key'])),
    )
    return {str(row['key']): rank for rank, row in enumerate(ranking)}


def select_candidates(
    row: Mapping[str, Any],
    *,
    parent: str,
    candidate_count: int,
) -> dict[str, Any]:
    candidates = list(row['candidates'])
    positives = [item for item in candidates if item['label'] == 'positive']
    negatives = [item for item in candidates if item['label'] == 'negative']
    if not positives or not negatives:
        raise ValueError('teacher row lacks a known positive or negative')
    if candidate_count < 4 or candidate_count > len(candidates):
        raise ValueError('invalid candidate count')

    parent_rank = score_rank(candidates, parent)
    pplx_rank = score_rank(candidates, 'pplx')
    selected: list[Mapping[str, Any]] = []
    selected_keys: set[str] = set()

    def add(item: Mapping[str, Any]) -> None:
        key = str(item['key'])
        if key not in selected_keys and len(selected) < candidate_count:
            selected.append(item)
            selected_keys.add(key)

    add(max(positives, key=lambda item: float(item['scores']['pplx'])))
    for item in sorted(
        negatives,
        key=lambda row_item: (-float(row_item['scores'][parent]), row_item['key']),
    )[:2]:
        add(item)
    for item in sorted(
        negatives,
        key=lambda row_item: (-float(row_item['scores']['pplx']), row_item['key']),
    )[:2]:
        add(item)
    for item in sorted(
        candidates,
        key=lambda row_item: (
            parent_rank[str(row_item['key'])] - pplx_rank[str(row_item['key'])],
            str(row_item['key']),
        ),
    ):
        add(item)
    for item in sorted(candidates, key=lambda row_item: str(row_item['key'])):
        add(item)
    if len(selected) != candidate_count:
        raise RuntimeError('could not fill the candidate set')
    if selected[0]['label'] != 'positive':
        raise RuntimeError('the selected positive must remain first')
    return {
        'query_id': row['query_id'],
        'query_hash': row['query_hash'],
        'query': row['query'],
        'subset': row['subset'],
        'candidates': selected,
        'labels': [
            1 if item['label'] == 'positive' else 0 if item['label'] == 'negative' else -1
            for item in selected
        ],
        'parent_scores': [float(item['scores'][parent]) for item in selected],
        'pplx_scores': [float(item['scores']['pplx']) for item in selected],
    }


def load_rows(
    path: Path,
    *,
    parent: str,
    candidate_count: int,
) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            rows.append(
                select_candidates(
                    json.loads(line),
                    parent=parent,
                    candidate_count=candidate_count,
                )
            )
    if not rows:
        raise ValueError(f'no teacher rows in {path}')
    return rows


def balanced_training_order(
    rows: Sequence[Mapping[str, Any]],
    *,
    steps: int,
    batch_size: int,
    seed: int,
) -> list[list[int]]:
    by_subset: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_subset[str(row['subset'])].append(index)
    generator = random.Random(seed)
    for values in by_subset.values():
        generator.shuffle(values)
    subsets = sorted(by_subset)
    pointers = {subset: 0 for subset in subsets}
    schedule = []
    subset_pointer = 0
    for _ in range(steps):
        batch = []
        for _ in range(batch_size):
            subset = subsets[subset_pointer % len(subsets)]
            subset_pointer += 1
            values = by_subset[subset]
            pointer = pointers[subset]
            if pointer >= len(values):
                generator.shuffle(values)
                pointer = 0
            batch.append(values[pointer])
            pointers[subset] = pointer + 1
        schedule.append(batch)
    return schedule


def load_parent_model(
    path: Path,
    device: torch.device,
) -> tuple[Any, Any]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.float32,
    ).to(device)
    return tokenizer, model


def configure_trainable(model: Any, parent: str) -> list[str]:
    if parent == 'opensearch':
        prefixes = (
            'distilbert.transformer.layer.5.',
            'vocab_transform.',
            'vocab_layer_norm.',
            'vocab_projector.bias',
        )
    else:
        prefixes = (
            'roberta.encoder.layer.5.',
            'lm_head.dense.',
            'lm_head.layer_norm.',
            'lm_head.bias',
        )
    selected = []
    for name, parameter in model.named_parameters():
        trainable = any(name.startswith(prefix) for prefix in prefixes)
        parameter.requires_grad_(trainable)
        if trainable:
            selected.append(name)
    if not selected:
        raise RuntimeError(f'no trainable parameters selected for {parent}')
    return selected


def model_inputs(model: Any, encoded: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    accepted = set(inspect.signature(model.forward).parameters)
    return {key: value for key, value in encoded.items() if key in accepted}


def side_config(parent: str, side: str) -> tuple[int, int | None, float, float]:
    if parent == 'opensearch':
        return (128 if side == 'query' else 256, None, 1.0, 1.0)
    if side == 'query':
        return 512, 50, M1914_QUERY_POWER, M1914_SCORE_SCALE
    return 512, 192, M1914_DOCUMENT_POWER, 1.0


def pooled_impacts(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    parent: str,
    side: str,
    device: torch.device,
) -> torch.Tensor:
    max_length, active_dims, power, scale = side_config(parent, side)
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors='pt',
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    context = (
        torch.autocast(device_type='cuda', dtype=torch.bfloat16)
        if device.type == 'cuda'
        else torch.autocast(device_type='cpu', enabled=False)
    )
    with context:
        logits = model(**model_inputs(model, encoded)).logits
        mask = encoded['attention_mask'].unsqueeze(-1).to(logits.dtype)
        impacts = logits.mul(mask).relu().log1p().amax(dim=1).float()
    if parent == 'opensearch':
        dimension_mask = torch.ones(
            impacts.shape[1],
            dtype=impacts.dtype,
            device=impacts.device,
        )
        dimension_mask[tokenizer.all_special_ids] = 0.0
        impacts = impacts * dimension_mask
    if active_dims is not None:
        values, indices = torch.topk(torch.abs(impacts), active_dims, dim=1)
        selected = torch.gather(impacts, 1, indices)
        if not torch.equal(values, torch.abs(selected)):
            raise RuntimeError('parent top-k selection mismatch')
        selected = selected.pow(power).mul(scale)
        impacts = torch.zeros_like(impacts).scatter(1, indices, selected)
    return impacts


def batch_surfaces(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    parent: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    queries = pooled_impacts(
        model,
        tokenizer,
        [str(row['query']) for row in rows],
        parent=parent,
        side='query',
        device=device,
    )
    candidate_count = len(rows[0]['candidates'])
    documents = pooled_impacts(
        model,
        tokenizer,
        [
            str(candidate['text'])
            if not candidate.get('title')
            else f"{candidate['title']}\n{candidate['text']}"
            for row in rows
            for candidate in row['candidates']
        ],
        parent=parent,
        side='document',
        device=device,
    ).reshape(len(rows), candidate_count, -1)
    scores = torch.einsum('bv,bcv->bc', queries, documents)
    return scores.float(), queries.float(), documents.float()


def standardize(scores: torch.Tensor) -> torch.Tensor:
    centered = scores - scores.mean(dim=1, keepdim=True)
    return centered / centered.std(dim=1, keepdim=True).clamp_min(1.0e-6)


def candidate_kl(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    student_log = torch.log_softmax(standardize(student), dim=1)
    teacher_probability = torch.softmax(standardize(teacher), dim=1)
    return functional.kl_div(
        student_log,
        teacher_probability,
        reduction='batchmean',
    ).clamp_min(0.0)


def pairwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    normalized = standardize(scores)
    losses = []
    for row_scores, row_labels in zip(normalized, labels, strict=True):
        positives = row_scores[row_labels == 1]
        negatives = row_scores[row_labels == 0]
        if len(positives) and len(negatives):
            differences = positives[:, None] - negatives[None, :]
            losses.append(functional.softplus(margin - differences).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def support_loss(
    current_queries: torch.Tensor,
    current_documents: torch.Tensor,
    parent_queries: torch.Tensor,
    parent_documents: torch.Tensor,
) -> torch.Tensor:
    query_loss = 1.0 - functional.cosine_similarity(
        current_queries,
        parent_queries,
        dim=1,
    ).mean()
    document_loss = 1.0 - functional.cosine_similarity(
        current_documents.flatten(0, 1),
        parent_documents.flatten(0, 1),
        dim=1,
    ).mean()
    return 0.5 * (query_loss + document_loss)


@torch.no_grad()
def corpus_df(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    parent: str,
    device: torch.device,
    batch_size: int = 4,
) -> torch.Tensor:
    was_training = model.training
    model.eval()
    counts: torch.Tensor | None = None
    rows = 0
    for offset in range(0, len(texts), batch_size):
        impacts = pooled_impacts(
            model,
            tokenizer,
            texts[offset:offset + batch_size],
            parent=parent,
            side='document',
            device=device,
        )
        batch_counts = (impacts > 0.0).sum(dim=0).float()
        counts = batch_counts if counts is None else counts + batch_counts
        rows += len(impacts)
    if was_training:
        model.train()
    if counts is None or not rows:
        raise RuntimeError('empty DF probe')
    return counts / rows


def df_penalty(documents: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    mean_impact = documents.flatten(0, 1).mean(dim=0)
    return torch.sum(mean_impact * weights)


def label_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    top1 = []
    mrr = []
    pairwise = []
    for row_scores, row_labels in zip(scores, labels, strict=True):
        ranking = np.argsort(-row_scores, kind='stable')
        positive_ranks = np.flatnonzero(row_labels[ranking] == 1) + 1
        first = int(positive_ranks.min()) if len(positive_ranks) else 0
        top1.append(float(first == 1))
        mrr.append(1.0 / first if first else 0.0)
        positives = row_scores[row_labels == 1]
        negatives = row_scores[row_labels == 0]
        outcomes = []
        for positive in positives:
            for negative in negatives:
                outcomes.append(
                    1.0 if positive > negative else 0.5 if positive == negative else 0.0
                )
        pairwise.append(float(np.mean(outcomes)))
    return {
        'positive_top1': float(np.mean(top1)),
        'positive_mrr': float(np.mean(mrr)),
        'pairwise_accuracy': float(np.mean(pairwise)),
    }


def cost_metrics(values: torch.Tensor) -> dict[str, float]:
    active = values > 0.0
    return {
        'mean_nonzero': float(active.sum(dim=1).float().mean().item()),
        'max_df_ratio': float(active.float().mean(dim=0).max().item()),
        'flops': float(torch.square(values.mean(dim=0)).sum().item()),
    }


@torch.no_grad()
def evaluate(
    model: Any,
    frozen: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    parent: str,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    frozen.eval()
    all_scores = []
    all_parent_scores = []
    all_pplx_scores = []
    all_labels = []
    all_query_values = []
    all_document_values = []
    support_cosines = []
    subsets = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        scores, queries, documents = batch_surfaces(
            model,
            tokenizer,
            batch,
            parent=parent,
            device=device,
        )
        parent_model_scores, parent_queries, parent_documents = batch_surfaces(
            frozen,
            tokenizer,
            batch,
            parent=parent,
            device=device,
        )
        support_cosines.append(
            1.0
            - float(
                support_loss(
                    queries,
                    documents,
                    parent_queries,
                    parent_documents,
                ).item()
            )
        )
        all_scores.append(scores.cpu())
        all_parent_scores.append(torch.tensor([
            row['parent_scores'] for row in batch
        ]))
        all_pplx_scores.append(torch.tensor([
            row['pplx_scores'] for row in batch
        ]))
        all_labels.append(torch.tensor([row['labels'] for row in batch]))
        all_query_values.append(queries.cpu())
        all_document_values.append(documents.flatten(0, 1).cpu())
        subsets.extend(str(row['subset']) for row in batch)
        if not torch.isfinite(parent_model_scores).all():
            raise RuntimeError('frozen parent produced non-finite scores')

    scores = torch.cat(all_scores).float()
    parent_scores = torch.cat(all_parent_scores).float()
    pplx_scores = torch.cat(all_pplx_scores).float()
    labels = torch.cat(all_labels).long()
    query_values = torch.cat(all_query_values).float()
    document_values = torch.cat(all_document_values).float()
    current_metrics = label_metrics(scores.numpy(), labels.numpy())
    parent_metrics = label_metrics(parent_scores.numpy(), labels.numpy())
    pplx_metrics = label_metrics(pplx_scores.numpy(), labels.numpy())
    subset_metrics = {}
    for subset in sorted(set(subsets)):
        indices = np.asarray(
            [index for index, value in enumerate(subsets) if value == subset],
            dtype=np.int64,
        )
        subset_metrics[subset] = label_metrics(
            scores.numpy()[indices],
            labels.numpy()[indices],
        )
    parent_positive = np.argmax(parent_scores.numpy(), axis=1)
    current_positive = np.argmax(scores.numpy(), axis=1)
    eligible = labels.numpy()[np.arange(len(labels)), parent_positive] == 1
    retention = float(
        np.mean(labels.numpy()[np.arange(len(labels)), current_positive][eligible] == 1)
    ) if np.any(eligible) else 1.0
    model.train()
    return {
        'label': current_metrics,
        'parent_label': parent_metrics,
        'pplx_label': pplx_metrics,
        'parent_kl': float(candidate_kl(scores, parent_scores).item()),
        'pplx_kl': float(candidate_kl(scores, pplx_scores).item()),
        'parent_top1_agreement': float(
            (scores.argmax(dim=1) == parent_scores.argmax(dim=1)).float().mean().item()
        ),
        'pplx_top1_agreement': float(
            (scores.argmax(dim=1) == pplx_scores.argmax(dim=1)).float().mean().item()
        ),
        'parent_positive_top1_retention': retention,
        'support_cosine': float(np.mean(support_cosines)),
        'cost': {
            'queries': cost_metrics(query_values),
            'documents': cost_metrics(document_values),
        },
        'subsets': subset_metrics,
        'finite': bool(torch.isfinite(scores).all()),
    }


def checkpoint_gate(
    metrics: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    step: int,
) -> dict[str, Any]:
    pplx_kl_gain = (
        float(baseline['pplx_kl']) - float(metrics['pplx_kl'])
    ) / max(float(baseline['pplx_kl']), 1.0e-12)
    subset_floor = min(
        float(metrics['subsets'][subset]['pairwise_accuracy'])
        - float(baseline['subsets'][subset]['pairwise_accuracy'])
        for subset in baseline['subsets']
    )
    document_cost_ratio = (
        float(metrics['cost']['documents']['mean_nonzero'])
        / max(float(baseline['cost']['documents']['mean_nonzero']), 1.0e-12)
    )
    return {
        'trained_checkpoint': step > 0,
        'pairwise_gain': (
            float(metrics['label']['pairwise_accuracy'])
            - float(baseline['label']['pairwise_accuracy'])
        ),
        'top1_gain': (
            float(metrics['label']['positive_top1'])
            - float(baseline['label']['positive_top1'])
        ),
        'pplx_kl_gain': pplx_kl_gain,
        'pplx_fit_pass': pplx_kl_gain >= 0.02,
        'ranking_pass': (
            float(metrics['label']['pairwise_accuracy'])
            >= float(baseline['label']['pairwise_accuracy']) + 0.005
            and float(metrics['label']['positive_top1'])
            >= float(baseline['label']['positive_top1'])
        ),
        'parent_retention_pass': (
            float(metrics['parent_positive_top1_retention']) >= 0.99
        ),
        'support_pass': float(metrics['support_cosine']) >= 0.995,
        'cost_pass': (
            document_cost_ratio <= 1.05
            and float(metrics['cost']['documents']['max_df_ratio'])
            <= float(baseline['cost']['documents']['max_df_ratio']) + 0.005
        ),
        'document_cost_ratio': document_cost_ratio,
        'subset_pairwise_delta_floor': subset_floor,
        'subset_pass': subset_floor >= -0.01,
        'finite_pass': bool(metrics['finite']),
    }


def gate_passes(gate: Mapping[str, Any]) -> bool:
    return all(
        bool(gate[key])
        for key in (
            'trained_checkpoint',
            'pplx_fit_pass',
            'ranking_pass',
            'parent_retention_pass',
            'support_pass',
            'cost_pass',
            'subset_pass',
            'finite_pass',
        )
    )


def init_clearml(args: argparse.Namespace) -> Any | None:
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=f'{args.clearml_task}-{args.parent}',
            reuse_last_task_id=False,
        )
        task.connect({
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        })
        return task
    except Exception as exc:  # pragma: no cover - optional service
        log(f'ClearML unavailable: {exc}')
        return None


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
    eval_steps = parse_eval_steps(args.eval_steps, args.steps)
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    task = init_clearml(args)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    training_rows = load_rows(
        args.train_data,
        parent=args.parent,
        candidate_count=args.candidate_count,
    )
    heldout_rows = load_rows(
        args.heldout_data,
        parent=args.parent,
        candidate_count=args.candidate_count,
    )
    tokenizer, model = load_parent_model(args.model_path, device)
    frozen = copy.deepcopy(model).eval()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    trainable_names = configure_trainable(model, args.parent)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    total_count = sum(parameter.numel() for parameter in model.parameters())
    log(f'trainable={trainable_count}/{total_count} parent={args.parent}')
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    schedule = balanced_training_order(
        training_rows,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    probe_candidates = []
    seen_probe_texts = set()
    for row in training_rows:
        for candidate in row['candidates']:
            text = (
                str(candidate['text'])
                if not candidate.get('title')
                else f"{candidate['title']}\n{candidate['text']}"
            )
            if text not in seen_probe_texts:
                seen_probe_texts.add(text)
                probe_candidates.append(text)
            if len(probe_candidates) >= args.df_probe_documents:
                break
        if len(probe_candidates) >= args.df_probe_documents:
            break
    baseline_df = corpus_df(
        frozen,
        tokenizer,
        probe_candidates,
        parent=args.parent,
        device=device,
    )
    df_weights = 0.01 * torch.square(baseline_df)
    evaluations = []
    baseline = evaluate(
        model,
        frozen,
        tokenizer,
        heldout_rows,
        parent=args.parent,
        device=device,
        batch_size=args.eval_batch_size,
    )
    cache_pairwise_delta = abs(
        baseline['label']['pairwise_accuracy']
        - baseline['parent_label']['pairwise_accuracy']
    )
    cache_top1_delta = abs(
        baseline['label']['positive_top1']
        - baseline['parent_label']['positive_top1']
    )
    cache_alignment_pass = (
        baseline['parent_top1_agreement'] >= 0.995
        and baseline['parent_kl'] <= 5.0e-4
        and cache_pairwise_delta <= 0.0025
        and cache_top1_delta <= 0.004
    )
    if not cache_alignment_pass:
        raise RuntimeError(
            'Parent cache does not reproduce the loaded checkpoint: '
            f"top1 agreement={baseline['parent_top1_agreement']:.6f}, "
            f"KL={baseline['parent_kl']:.8f}, "
            f'pairwise delta={cache_pairwise_delta:.8f}, '
            f'top1 delta={cache_top1_delta:.8f}'
        )
    log(
        f"baseline pair={baseline['label']['pairwise_accuracy']:.6f} "
        f"top1={baseline['label']['positive_top1']:.6f} "
        f"pplx_kl={baseline['pplx_kl']:.6f} "
        f"cache_agreement={baseline['parent_top1_agreement']:.6f}"
    )
    baseline_gate = checkpoint_gate(baseline, baseline, step=0)
    evaluations.append(
        {'step': 0, 'metrics': baseline, 'gate': baseline_gate, 'pass': False}
    )
    best: dict[str, Any] | None = None
    loss_totals: dict[str, float] = defaultdict(float)

    for step, indices in enumerate(schedule, start=1):
        model.train()
        batch = [training_rows[index] for index in indices]
        scores, queries, documents = batch_surfaces(
            model,
            tokenizer,
            batch,
            parent=args.parent,
            device=device,
        )
        with torch.no_grad():
            _, parent_queries, parent_documents = batch_surfaces(
                frozen,
                tokenizer,
                batch,
                parent=args.parent,
                device=device,
            )
        parent_scores = torch.tensor(
            [row['parent_scores'] for row in batch],
            dtype=torch.float32,
            device=device,
        )
        pplx_scores = torch.tensor(
            [row['pplx_scores'] for row in batch],
            dtype=torch.float32,
            device=device,
        )
        labels = torch.tensor(
            [row['labels'] for row in batch],
            dtype=torch.long,
            device=device,
        )
        losses = {
            'parent': candidate_kl(scores, parent_scores),
            'support': support_loss(
                queries,
                documents,
                parent_queries,
                parent_documents,
            ),
            'pplx': candidate_kl(scores, pplx_scores),
            'pairwise': pairwise_loss(scores, labels, args.pairwise_margin),
            'df': df_penalty(documents, df_weights.to(device)),
        }
        total = (
            args.parent_weight * losses['parent']
            + args.support_weight * losses['support']
            + args.pplx_weight * losses['pplx']
            + args.pairwise_weight * losses['pairwise']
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
            current_df = corpus_df(
                model,
                tokenizer,
                probe_candidates,
                parent=args.parent,
                device=device,
            )
            excess = torch.relu(current_df - baseline_df - 0.005)
            df_weights = torch.square(excess) + 0.01 * torch.square(baseline_df)
        if step in eval_steps:
            metrics = evaluate(
                model,
                frozen,
                tokenizer,
                heldout_rows,
                parent=args.parent,
                device=device,
                batch_size=args.eval_batch_size,
            )
            gate = checkpoint_gate(metrics, baseline, step=step)
            passed = gate_passes(gate)
            evaluation = {
                'step': step,
                'metrics': metrics,
                'gate': gate,
                'pass': passed,
                'mean_training_losses': {
                    name: value / step for name, value in loss_totals.items()
                },
            }
            evaluations.append(evaluation)
            log(
                f"step={step} pair={metrics['label']['pairwise_accuracy']:.6f} "
                f"top1={metrics['label']['positive_top1']:.6f} "
                f"pplx_kl={metrics['pplx_kl']:.6f} "
                f"support={metrics['support_cosine']:.6f} pass={passed}"
            )
            if passed and (
                best is None
                or float(gate['pairwise_gain']) > float(best['gate']['pairwise_gain'])
            ):
                best = evaluation
                save_checkpoint(
                    args.output_dir / 'checkpoint-selected.pt',
                    model,
                    trainable_names,
                    {'parent': args.parent, 'step': step, 'gate': gate},
                )
            if task is not None:
                logger = task.get_logger()
                logger.report_scalar(
                    'heldout',
                    'pairwise',
                    metrics['label']['pairwise_accuracy'],
                    step,
                )
                logger.report_scalar('heldout', 'pplx_kl', metrics['pplx_kl'], step)

    payload = {
        'schema': SCHEMA,
        'parent': args.parent,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'trainable': {
            'names': trainable_names,
            'parameter_count': trainable_count,
            'total_parameter_count': total_count,
            'fraction': trainable_count / total_count,
        },
        'data': {
            'train_rows': len(training_rows),
            'heldout_rows': len(heldout_rows),
            'df_probe_documents': len(probe_candidates),
        },
        'evaluations': evaluations,
        'selected_step': None if best is None else best['step'],
        'decision': (
            'authorize_scaled_parent_continuation'
            if best is not None
            else 'reject_parent_response_canary'
        ),
        'clearml_task_id': None if task is None else task.id,
    }
    atomic_write_json(args.output_dir / 'summary.json', payload)
    if task is not None:
        task.close()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
