#!/usr/bin/env python3
"""M536 overcomplete corpus-product distillation.

M534 corrected the shape to document text -> dense teacher product, but still
used exact top-128 membership as the main learning/gating surface.  M535 showed
that the teacher boundary around top-128 is often zero or near-zero, so exact
membership is not a stable first-stage target.

M536 keeps the route corpus-only and query-independent:

    document text -> PPLX root + small adapter -> dense-derived product

The target is a wider, soft posting surface: retain the teacher's top-128
coordinates inside an overcomplete support, preserve signed magnitudes, and keep
the full dense row close.  No queries, qrels, BM25 features, route positives, or
ranking losses are used.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m526_corpus_posting_teacher_fit as m526
import research_sae_m534_tied_dense_product_distill as m534
from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import parse_csv


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m536-overcomplete-product-distill')
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
DEFAULT_TASKS = 'FiQA2018'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M536 overcomplete corpus-product distillation.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument('--model-revision', default=None)
    parser.add_argument('--fix-mistral-regex', action='store_true')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--adapter', choices=('head', 'lora'), default='head')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--teacher-active-dims', type=int, default=128)
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--train-last-layers', type=int, default=0)
    parser.add_argument('--lora-rank', type=int, default=8)
    parser.add_argument('--lora-alpha', type=float, default=16.0)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument('--max-doc-rows-per-task', type=int, default=8192)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--train-batch-size', type=int, default=4)
    parser.add_argument('--project-batch-size', type=int, default=16)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--log-every-steps', type=int, default=1000)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--eval-every-epochs', type=int, default=1)
    parser.add_argument('--eval-prefixes', default='128,160,192,224,256,384,512')
    parser.add_argument('--selection-prefix', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=2.0e-6)
    parser.add_argument('--head-learning-rate', type=float, default=5.0e-6)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--cosine-weight', type=float, default=1.0)
    parser.add_argument('--mse-weight', type=float, default=0.2)
    parser.add_argument('--soft-support-kl-weight', type=float, default=2.0)
    parser.add_argument('--support-bce-weight', type=float, default=0.5)
    parser.add_argument('--support-magnitude-weight', type=float, default=2.0)
    parser.add_argument('--support-rank-weight', type=float, default=5.0)
    parser.add_argument('--teacher-active-rank-weight', type=float, default=1.0)
    parser.add_argument('--inactive-weight', type=float, default=0.02)
    parser.add_argument('--sign-weight', type=float, default=0.5)
    parser.add_argument('--relational-weight', type=float, default=0.0)
    parser.add_argument('--init-trainable-checkpoint', type=Path, default=None)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--active-temperature', type=float, default=0.02)
    parser.add_argument('--rank-margin', type=float, default=0.0005)
    parser.add_argument('--sign-temperature', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=5360)
    parser.add_argument(
        '--json-name',
        default='m536_overcomplete_corpus_product_distill.json',
    )
    parser.add_argument(
        '--report-name',
        default='m536_overcomplete_corpus_product_distill.md',
    )
    parser.add_argument(
        '--checkpoint-name',
        default='',
        help='Optional trainable-state checkpoint filename for the best epoch.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m536] {message}', flush=True)


def active_mask(values: torch.Tensor, count: int) -> torch.Tensor:
    return m526.active_mask(values, count)


def active_threshold(values: torch.Tensor, count: int) -> torch.Tensor:
    return m534.active_threshold(values, count)


def soft_support_target(
    target: torch.Tensor,
    *,
    support_mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    logits = target.abs() / max(temperature, 1.0e-6)
    logits = logits.masked_fill(~support_mask.bool(), -1.0e9)
    return F.softmax(logits, dim=1).detach()


def distill_losses(
    *,
    args: argparse.Namespace,
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    target = F.normalize(target, dim=1, eps=1.0e-12)
    predicted = F.normalize(predicted, dim=1, eps=1.0e-12)
    support_mask = active_mask(target, args.support_prefix)
    active_mask_128 = active_mask(target, args.teacher_active_dims)

    cosine = 1.0 - torch.sum(predicted * target, dim=1).mean()
    mse = F.mse_loss(predicted, target)

    target_probs = soft_support_target(
        target,
        support_mask=support_mask,
        temperature=args.support_temperature,
    )
    pred_log_probs = F.log_softmax(
        predicted.abs() / max(args.support_temperature, 1.0e-6),
        dim=1,
    )
    soft_support_kl = F.kl_div(
        pred_log_probs,
        target_probs,
        reduction='batchmean',
    )

    support_threshold = active_threshold(target, args.support_prefix)
    support_logits = (
        predicted.abs() - support_threshold
    ) / max(args.active_temperature, 1.0e-6)
    support_bce = F.binary_cross_entropy_with_logits(
        support_logits,
        support_mask,
    )
    support_magnitude = F.mse_loss(
        predicted * support_mask,
        target * support_mask,
    )
    support_rank = m534.active_rank_margin(
        predicted,
        support_mask,
        active_dims=args.support_prefix,
        margin=args.rank_margin,
    )
    active_rank = m534.active_rank_margin(
        predicted,
        active_mask_128,
        active_dims=args.teacher_active_dims,
        margin=args.rank_margin,
    )
    inactive = torch.mean((predicted * (1.0 - support_mask)) ** 2)

    sign_margin = predicted * target.sign() / max(args.sign_temperature, 1.0e-6)
    sign = (F.softplus(-sign_margin) * support_mask).sum()
    sign = sign / support_mask.sum().clamp_min(1.0)
    relational = m534.relational_mse(predicted, target)
    loss = (
        args.cosine_weight * cosine
        + args.mse_weight * mse
        + args.soft_support_kl_weight * soft_support_kl
        + args.support_bce_weight * support_bce
        + args.support_magnitude_weight * support_magnitude
        + args.support_rank_weight * support_rank
        + args.teacher_active_rank_weight * active_rank
        + args.inactive_weight * inactive
        + args.sign_weight * sign
        + args.relational_weight * relational
    )
    return {
        'active_rank': active_rank,
        'cosine': cosine,
        'inactive': inactive,
        'loss': loss,
        'mse': mse,
        'relational': relational,
        'sign': sign,
        'soft_support_kl': soft_support_kl,
        'support_bce': support_bce,
        'support_magnitude': support_magnitude,
        'support_rank': support_rank,
    }


def collate_rows(
    rows: Sequence[m526.CorpusRow],
    *,
    args: argparse.Namespace,
    tokenizer: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    texts = [row.text[:args.max_chars] for row in rows]
    encoded = tokenizer(
        texts,
        max_length=args.max_seq_length,
        padding=True,
        truncation=True,
        return_tensors='pt',
    )
    targets = torch.tensor(
        m526.l2_normalize(
            np.asarray([row.dense_target for row in rows], dtype=np.float32),
        ),
        dtype=torch.float32,
    )
    return encoded['input_ids'], encoded['attention_mask'], targets


def prefix_recall(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    prefix: int,
    teacher_count: int,
) -> float:
    return m534.prefix_recall(predicted, target, prefix, teacher_count)


def support_kl_numpy(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    support_prefix: int,
    temperature: float,
) -> float:
    rows = []
    pred_abs = np.abs(predicted).astype(np.float64)
    target_abs = np.abs(target).astype(np.float64)
    for left, right in zip(pred_abs, target_abs, strict=True):
        dims = np.argpartition(right, -support_prefix)[-support_prefix:]
        target_logits = right[dims] / max(temperature, 1.0e-6)
        target_logits -= float(np.max(target_logits))
        target_probs = np.exp(target_logits)
        target_probs /= max(float(np.sum(target_probs)), 1.0e-12)

        pred_logits = left / max(temperature, 1.0e-6)
        pred_logits -= float(np.max(pred_logits))
        pred_probs = np.exp(pred_logits)
        pred_probs /= max(float(np.sum(pred_probs)), 1.0e-12)
        rows.append(float(np.sum(
            target_probs * (
                np.log(np.maximum(target_probs, 1.0e-12))
                - np.log(np.maximum(pred_probs[dims], 1.0e-12))
            ),
        )))
    return float(np.mean(rows)) if rows else 0.0


@torch.no_grad()
def evaluate_model(
    tasks: Sequence[m526.CorpusTask],
    *,
    args: argparse.Namespace,
    model: m534.TiedDenseProductEncoder,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    units = []
    prefixes = m534.parse_ints(args.eval_prefixes)
    for task in tasks:
        texts = [task.texts[int(index)] for index in task.eval_indices.tolist()]
        predicted = m534.project_texts(
            args=args,
            model=model,
            texts=texts,
            tokenizer=tokenizer,
        )
        target = task.dense_target[task.eval_indices]
        prefix_metrics = {}
        for prefix in prefixes:
            prefix_metrics[
                f'top{prefix}_recall_teacher_top{args.teacher_active_dims}'
            ] = prefix_recall(
                predicted,
                target,
                prefix=prefix,
                teacher_count=args.teacher_active_dims,
            )
            prefix_metrics[
                f'top{prefix}_recall_teacher_top{args.support_prefix}'
            ] = prefix_recall(
                predicted,
                target,
                prefix=prefix,
                teacher_count=args.support_prefix,
            )
        units.append({
            'diagnostics': {
                'active_jaccard': m509.active_jaccard(
                    predicted,
                    target,
                    args.teacher_active_dims,
                ),
                'active_magnitude_cosine': m526.active_magnitude_cosine(
                    predicted,
                    target,
                    args.teacher_active_dims,
                ),
                'active_recall': m526.active_recall(
                    predicted,
                    target,
                    args.teacher_active_dims,
                ),
                'cosine': m509.row_cosine(predicted, target),
                'mse': m509.mse(predicted, target),
                'sign_accuracy_on_target_active':
                    m526.sign_accuracy_on_target_active(
                        predicted,
                        target,
                        args.teacher_active_dims,
                    ),
                'signed_active_recall': m526.signed_active_recall(
                    predicted,
                    target,
                    args.teacher_active_dims,
                ),
                'soft_support_kl': support_kl_numpy(
                    predicted,
                    target,
                    support_prefix=args.support_prefix,
                    temperature=args.support_temperature,
                ),
                **prefix_metrics,
            },
            'eval_docs': int(len(task.eval_indices)),
            'task': task.task,
            'train_docs': int(len(task.train_indices)),
        })
    return units


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, float]:
    return m534.summarize(units)


def selection_score(
    summary: dict[str, float],
    args: argparse.Namespace,
) -> tuple[float, float, float]:
    key = f'top{args.selection_prefix}_recall_teacher_top'
    key = f'{key}{args.teacher_active_dims}'
    return (
        float(summary.get(key, 0.0)),
        float(summary.get('cosine', 0.0)),
        -float(summary.get('soft_support_kl', 0.0)),
    )


def load_trainable_checkpoint(
    model: m534.TiedDenseProductEncoder,
    checkpoint_path: Path,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    source = checkpoint.get('state_dict', checkpoint)
    current = model.state_dict()
    loaded = []
    skipped = []
    for name, value in source.items():
        if name not in current:
            skipped.append({'name': name, 'reason': 'missing'})
            continue
        if tuple(current[name].shape) != tuple(value.shape):
            skipped.append({
                'expected': list(current[name].shape),
                'name': name,
                'reason': 'shape',
                'source': list(value.shape),
            })
            continue
        current[name] = value.detach().cpu()
        loaded.append(name)
    model.load_state_dict(current, strict=False)
    return {
        'checkpoint': str(checkpoint_path),
        'loaded_tensors': len(loaded),
        'skipped_tensors': skipped,
    }


def train_model(
    rows: Sequence[m526.CorpusRow],
    tasks: Sequence[m526.CorpusTask],
    *,
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[m534.TiedDenseProductEncoder, Any, dict[str, Any], list[dict[str, Any]]]:
    torch.manual_seed(args.seed)
    device = m509.resolve_device(args.device)
    model, tokenizer, adapter = m534.build_model(args, dense_dims)
    init_checkpoint = None
    if args.init_trainable_checkpoint is not None:
        init_checkpoint = load_trainable_checkpoint(
            model,
            args.init_trainable_checkpoint,
        )
        log(
            'loaded init checkpoint '
            f"{init_checkpoint['loaded_tensors']} tensors from "
            f'{args.init_trainable_checkpoint}',
        )
    model.to(device)
    loader = DataLoader(
        m526.CorpusDataset(rows),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_rows(
            batch,
            tokenizer=tokenizer,
            args=args,
        ),
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(
        m534.optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )

    initial_units = evaluate_model(
        tasks,
        args=args,
        model=model,
        tokenizer=tokenizer,
    )
    model.to(device)
    initial_summary = summarize(initial_units)
    best_score = selection_score(initial_summary, args)
    best_summary = dict(initial_summary)
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    trace = [{
        'epoch': 0,
        **{f'eval_{key}': round(float(value), 8)
           for key, value in initial_summary.items()},
    }]
    log(
        'epoch 0: '
        f"sel={best_score[0]:.5f} "
        f"active={initial_summary.get('active_recall', 0.0):.5f} "
        f"cos={initial_summary.get('cosine', 0.0):.5f}",
    )

    loss_keys = [
        'active_rank',
        'cosine',
        'inactive',
        'loss',
        'mse',
        'relational',
        'sign',
        'soft_support_kl',
        'support_bce',
        'support_magnitude',
        'support_rank',
    ]
    for epoch in range(args.epochs):
        model.train()
        epoch_values: dict[str, list[float]] = {key: [] for key in loss_keys}
        step_count = len(loader)
        for step, (input_ids, attention_mask, target) in enumerate(loader, 1):
            predicted = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
            )
            losses = distill_losses(
                args=args,
                predicted=predicted,
                target=target.to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key in loss_keys:
                epoch_values[key].append(float(losses[key].detach().cpu()))
            if (
                args.log_every_steps > 0
                and step % args.log_every_steps == 0
            ):
                log(
                    f'epoch {epoch + 1}/{args.epochs} '
                    f'step {step}/{step_count}: '
                    f"loss={float(losses['loss'].detach().cpu()):.6f}",
                )
        row = {
            key: round(float(np.mean(values)), 8)
            for key, values in sorted(epoch_values.items())
        }
        row['epoch'] = epoch + 1
        if (epoch + 1) % max(1, args.eval_every_epochs) == 0:
            units = evaluate_model(
                tasks,
                args=args,
                model=model,
                tokenizer=tokenizer,
            )
            summary = summarize(units)
            row.update({
                f'eval_{key}': round(float(value), 8)
                for key, value in summary.items()
            })
            score = selection_score(summary, args)
            if score > best_score:
                best_score = score
                best_summary = dict(summary)
                best_epoch = epoch + 1
                best_state = copy.deepcopy(model.state_dict())
            model.to(device)
            log(
                f'epoch {epoch + 1}/{args.epochs}: '
                f"loss={row['loss']:.6f} "
                f'sel={score[0]:.5f} '
                f"active={summary.get('active_recall', 0.0):.5f} "
                f"cos={summary.get('cosine', 0.0):.5f}",
            )
        else:
            log(f"epoch {epoch + 1}/{args.epochs}: loss={row['loss']:.6f}")
        trace.append(row)

    model.load_state_dict(best_state)
    model.cpu()
    total, trainable = m509.count_parameters(model)
    selection_key = f'top{args.selection_prefix}_recall_teacher_top'
    selection_key = f'{selection_key}{args.teacher_active_dims}'
    training = {
        **adapter,
        'best_active_recall': round(
            float(best_summary.get('active_recall', 0.0)),
            8,
        ),
        'best_cosine': round(float(best_summary.get('cosine', 0.0)), 8),
        'best_epoch': best_epoch,
        'best_selection_score': round(best_score[0], 8),
        'device': str(device),
        'epochs': args.epochs,
        'init_trainable_checkpoint': init_checkpoint,
        'initial_active_recall': round(
            float(initial_summary.get('active_recall', 0.0)),
            8,
        ),
        'initial_cosine': round(float(initial_summary.get('cosine', 0.0)), 8),
        'rows': int(len(rows)),
        'selection_metric': selection_key,
        'soft_support_kl_best': round(
            float(best_summary.get('soft_support_kl', 0.0)),
            8,
        ),
        'total_parameters': int(total),
        'trace': trace,
        'trainable_parameters': int(trainable),
    }
    return model, tokenizer, training, initial_units


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    initial = payload['initial_summary']
    training = payload['training']
    selection_metric = training['selection_metric']
    lines = [
        '# M536 Overcomplete Corpus-Product Distillation',
        '',
        'M536 is corpus-only and query-independent. It trains document text',
        'to a dense-derived overcomplete posting surface. It uses no queries,',
        'qrels, BM25 features, route positives, or ranking losses.',
        '',
        '## Macro',
        '',
        '| Source | Selection | Active Recall | Cosine | Soft KL |',
        '| --- | ---: | ---: | ---: | ---: |',
        f"| `epoch0_raw` | {initial.get(selection_metric, 0.0):.5f} | "
        f"{initial['active_recall']:.5f} | {initial['cosine']:.5f} | "
        f"{initial['soft_support_kl']:.5f} |",
        f"| `best` | {summary.get(selection_metric, 0.0):.5f} | "
        f"{summary['active_recall']:.5f} | {summary['cosine']:.5f} | "
        f"{summary['soft_support_kl']:.5f} |",
        '',
        '## Prefix Retention',
        '',
        '| Metric | Initial | Best |',
        '| --- | ---: | ---: |',
    ]
    for key in sorted(summary):
        if key.startswith('top'):
            lines.append(
                f'| `{key}` | {initial.get(key, 0.0):.6f} | '
                f'{summary[key]:.6f} |',
            )
    lines.extend([
        '',
        '## Training',
        '',
        f"`{training}`",
        '',
        '## Task Diagnostics',
        '',
        '| Task | Train Docs | Eval Docs | Selection | Active | Cosine | KL |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | {unit['train_docs']} | "
            f"{unit['eval_docs']} | {row.get(selection_metric, 0.0):.5f} | "
            f"{row['active_recall']:.5f} | {row['cosine']:.5f} | "
            f"{row['soft_support_kl']:.5f} |",
        )
    lines.extend([
        '',
        '## Config',
        '',
        f"`{payload['config']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def save_trainable_checkpoint(
    *,
    args: argparse.Namespace,
    model: m534.TiedDenseProductEncoder,
    path: Path,
    training: dict[str, Any],
) -> None:
    state = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad or name.startswith('dense_head.'):
            state[name] = parameter.detach().cpu()
    torch.save({
        'config': {
            'adapter': args.adapter,
            'lora_alpha': args.lora_alpha,
            'lora_rank': args.lora_rank,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'product_shape': 'tied_dense_coordinates',
            'train_last_layers': args.train_last_layers,
        },
        'state_dict': state,
        'training': training,
    }, path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task_args = copy.copy(args)
    task_args.active_dims = args.teacher_active_dims
    task_args.target_modes = 'dense_signed'
    tasks = m526.build_corpus_tasks(args=task_args, mode='dense_signed')
    rows = m526.build_rows(tasks)
    if not rows:
        raise ValueError('no corpus rows collected')
    dense_dims = int(tasks[0].dense_target.shape[1])
    log(f'train rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, training, initial_units = train_model(
        rows,
        tasks,
        args=args,
        dense_dims=dense_dims,
    )
    checkpoint_path = None
    if args.checkpoint_name:
        checkpoint_path = args.output_root / args.checkpoint_name
        save_trainable_checkpoint(
            args=args,
            model=model,
            path=checkpoint_path,
            training=training,
        )
        training = {
            **training,
            'model_checkpoint': str(checkpoint_path),
        }
    units = evaluate_model(tasks, args=args, model=model, tokenizer=tokenizer)
    payload = {
        'config': {
            'adapter': args.adapter,
            'eval_doc_rows': args.eval_doc_rows,
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'selection_prefix': args.selection_prefix,
            'shared_root': str(args.shared_root),
            'support_prefix': args.support_prefix,
            'tasks': [task.task for task in tasks],
            'teacher_active_dims': args.teacher_active_dims,
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'initial_summary': summarize(initial_units),
        'summary': summarize(units),
        'training': training,
        'units': units,
    }
    return payload


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
