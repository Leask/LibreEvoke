#!/usr/bin/env python3
"""M534 tied dense-product distillation.

M526 used a separate posting head even when the target was signed dense
coordinates.  That is the wrong shape for the first-stage objective: if the
teacher product is derived directly from dense coordinates, the student should
first learn text -> dense teacher and derive postings from that output.

M534 is therefore query-independent and corpus-only:

    document text -> PPLX root + dense head/LoRA -> teacher dense product

No queries, qrels, BM25 features, route positives, or ranking losses are used.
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
from torch import nn
from torch.utils.data import DataLoader

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m510_pplx_lora_direct_posting as m510
import research_sae_m526_corpus_posting_teacher_fit as m526
from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import parse_csv


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m534-tied-dense-product-distill')
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
DEFAULT_TASKS = 'FiQA2018'


class TiedDenseProductEncoder(nn.Module):
    """Predict teacher dense; posting support is the dense output itself."""

    def __init__(self, *, base_model: Any, dense_dims: int) -> None:
        super().__init__()
        self.base_model = base_model
        hidden_dims = int(base_model.config.hidden_size)
        self.dense_head = nn.Linear(hidden_dims, dense_dims, bias=False)
        if hidden_dims == dense_dims:
            with torch.no_grad():
                self.dense_head.weight.copy_(torch.eye(dense_dims))

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = m509.mean_pool(outputs.last_hidden_state, attention_mask)
        hidden = F.normalize(hidden.float(), dim=1, eps=1.0e-12)
        dense = self.dense_head(hidden)
        return F.normalize(dense, dim=1, eps=1.0e-12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M534 tied dense-product distillation.',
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
    parser.add_argument('--active-dims', type=int, default=128)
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
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--eval-every-epochs', type=int, default=1)
    parser.add_argument('--eval-prefixes', default='128,160,192,224,256,384,512')
    parser.add_argument('--selection-prefix', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=5.0e-6)
    parser.add_argument('--head-learning-rate', type=float, default=5.0e-5)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--cosine-weight', type=float, default=1.5)
    parser.add_argument('--mse-weight', type=float, default=0.5)
    parser.add_argument('--active-bce-weight', type=float, default=1.0)
    parser.add_argument('--active-rank-weight', type=float, default=0.0)
    parser.add_argument('--active-magnitude-weight', type=float, default=1.0)
    parser.add_argument('--inactive-weight', type=float, default=0.05)
    parser.add_argument('--sign-weight', type=float, default=0.25)
    parser.add_argument('--relational-weight', type=float, default=0.25)
    parser.add_argument('--active-temperature', type=float, default=0.02)
    parser.add_argument('--active-rank-margin', type=float, default=0.001)
    parser.add_argument('--sign-temperature', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=5340)
    parser.add_argument(
        '--json-name',
        default='m534_tied_dense_product_distill.json',
    )
    parser.add_argument(
        '--report-name',
        default='m534_tied_dense_product_distill.md',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m534] {message}', flush=True)


def parse_ints(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(',') if item.strip()]


def build_model(
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[TiedDenseProductEncoder, Any, dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        **m509.tokenizer_load_kwargs(args),
    )
    load_kwargs = m509.model_load_kwargs(args)
    try:
        base_model = AutoModel.from_pretrained(
            args.model_name,
            attn_implementation='eager',
            **load_kwargs,
        )
    except TypeError:
        base_model = AutoModel.from_pretrained(args.model_name, **load_kwargs)

    if args.adapter == 'lora':
        if args.train_last_layers <= 0:
            args.train_last_layers = 2
        installed = m510.install_lora(
            base_model,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            layers=args.train_last_layers,
            rank=args.lora_rank,
        )
        metadata = {
            'adapter': 'lora',
            'lora_alpha': args.lora_alpha,
            'lora_dropout': args.lora_dropout,
            'lora_modules': installed,
            'lora_rank': args.lora_rank,
            'train_last_layers': args.train_last_layers,
        }
    else:
        m509.configure_trainable_layers(base_model, args.train_last_layers)
        metadata = {
            'adapter': 'head',
            'lora_modules': [],
            'train_last_layers': args.train_last_layers,
        }

    model = TiedDenseProductEncoder(
        base_model=base_model,
        dense_dims=dense_dims,
    )
    return model, tokenizer, {
        **metadata,
        'product_shape': 'tied_dense_coordinates',
    }


def optimizer_groups(
    model: TiedDenseProductEncoder,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    groups = [{'params': list(model.dense_head.parameters()),
               'lr': args.head_learning_rate}]
    base_params = [
        parameter
        for parameter in model.base_model.parameters()
        if parameter.requires_grad
    ]
    if base_params:
        groups.append({'params': base_params, 'lr': args.learning_rate})
    return groups


def active_threshold(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return torch.zeros((values.shape[0], 1), device=values.device)
    return torch.topk(values.abs(), active_dims, dim=1).values[:, -1:]


def relational_mse(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_sim = predicted @ predicted.T
    target_sim = target @ target.T
    if pred_sim.shape[0] <= 1:
        return F.mse_loss(pred_sim, target_sim)
    mask = ~torch.eye(pred_sim.shape[0], dtype=torch.bool,
                      device=pred_sim.device)
    return F.mse_loss(pred_sim[mask], target_sim[mask])


def active_rank_margin(
    predicted: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    active_dims: int,
    margin: float,
) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= predicted.shape[-1]:
        return predicted.new_tensor(0.0)
    active_count = int(min(active_dims, predicted.shape[-1] - 1))
    mask = target_mask.bool()
    active_values = predicted.abs().masked_fill(~mask, float('inf'))
    active_floor = torch.topk(
        active_values,
        active_count,
        largest=False,
        dim=1,
    ).values[:, :1]
    inactive_values = predicted.abs().masked_fill(mask, -1.0)
    hard_inactive = torch.topk(
        inactive_values,
        active_count,
        dim=1,
    ).values
    return F.relu(hard_inactive - active_floor + margin).mean()


def distill_losses(
    *,
    args: argparse.Namespace,
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    target = F.normalize(target, dim=1, eps=1.0e-12)
    cosine = 1.0 - torch.sum(predicted * target, dim=1).mean()
    mse = F.mse_loss(predicted, target)
    mask = m526.active_mask(target, args.active_dims)
    threshold = active_threshold(target, args.active_dims)
    active_logits = (predicted.abs() - threshold) / max(
        args.active_temperature,
        1.0e-6,
    )
    active_bce = F.binary_cross_entropy_with_logits(active_logits, mask)
    active_rank = active_rank_margin(
        predicted,
        mask,
        active_dims=args.active_dims,
        margin=args.active_rank_margin,
    )
    active_magnitude = F.mse_loss(predicted * mask, target * mask)
    inactive = torch.mean((predicted * (1.0 - mask)) ** 2)
    sign_margin = predicted * target.sign() / max(
        args.sign_temperature,
        1.0e-6,
    )
    sign = (F.softplus(-sign_margin) * mask).sum()
    sign = sign / mask.sum().clamp_min(1.0)
    relational = relational_mse(predicted, target)
    loss = (
        args.cosine_weight * cosine
        + args.mse_weight * mse
        + args.active_bce_weight * active_bce
        + args.active_rank_weight * active_rank
        + args.active_magnitude_weight * active_magnitude
        + args.inactive_weight * inactive
        + args.sign_weight * sign
        + args.relational_weight * relational
    )
    return {
        'active_bce': active_bce,
        'active_magnitude': active_magnitude,
        'active_rank': active_rank,
        'cosine': cosine,
        'inactive': inactive,
        'loss': loss,
        'mse': mse,
        'relational': relational,
        'sign': sign,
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


@torch.no_grad()
def project_texts(
    *,
    args: argparse.Namespace,
    model: TiedDenseProductEncoder,
    texts: Sequence[str],
    tokenizer: Any,
) -> np.ndarray:
    device = m509.resolve_device(args.device)
    model.to(device)
    model.eval()
    chunks = []
    for start in range(0, len(texts), args.project_batch_size):
        batch = [text[:args.max_chars]
                 for text in texts[start:start + args.project_batch_size]]
        encoded = tokenizer(
            batch,
            max_length=args.max_seq_length,
            padding=True,
            truncation=True,
            return_tensors='pt',
        )
        output = model(
            input_ids=encoded['input_ids'].to(device),
            attention_mask=encoded['attention_mask'].to(device),
        )
        chunks.append(output.detach().cpu().numpy().astype(np.float32))
    model.cpu()
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0))


def evaluate_model(
    tasks: Sequence[m526.CorpusTask],
    *,
    args: argparse.Namespace,
    model: TiedDenseProductEncoder,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    units = []
    prefixes = parse_ints(args.eval_prefixes)
    for task in tasks:
        texts = [task.texts[int(index)] for index in task.eval_indices.tolist()]
        predicted = project_texts(
            args=args,
            model=model,
            texts=texts,
            tokenizer=tokenizer,
        )
        target = task.dense_target[task.eval_indices]
        prefix_metrics = {
            f'top{prefix}_recall_teacher_top{args.active_dims}':
                prefix_recall(predicted, target, prefix, args.active_dims)
            for prefix in prefixes
        }
        units.append({
            'diagnostics': {
                'active_jaccard': m509.active_jaccard(
                    predicted,
                    target,
                    args.active_dims,
                ),
                'active_magnitude_cosine': m526.active_magnitude_cosine(
                    predicted,
                    target,
                    args.active_dims,
                ),
                'active_recall': m526.active_recall(
                    predicted,
                    target,
                    args.active_dims,
                ),
                'cosine': m509.row_cosine(predicted, target),
                'mse': m509.mse(predicted, target),
                'sign_accuracy_on_target_active':
                    m526.sign_accuracy_on_target_active(
                        predicted,
                        target,
                        args.active_dims,
                    ),
                'signed_active_recall': m526.signed_active_recall(
                    predicted,
                    target,
                    args.active_dims,
                ),
                **prefix_metrics,
            },
            'eval_docs': int(len(task.eval_indices)),
            'task': task.task,
            'train_docs': int(len(task.train_indices)),
        })
    return units


def prefix_recall(
    predicted: np.ndarray,
    target: np.ndarray,
    prefix: int,
    active_dims: int,
) -> float:
    pred_rows = m526.target_active_indices(predicted, prefix)
    target_rows = m526.target_active_indices(target, active_dims)
    scores = []
    for pred, teacher in zip(pred_rows, target_rows, strict=True):
        pred_set = set(pred.tolist())
        teacher_set = set(teacher.tolist())
        scores.append(len(pred_set & teacher_set) / max(1, len(teacher_set)))
    return float(np.mean(scores)) if scores else 0.0


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not units:
        return {}
    keys = sorted(units[0]['diagnostics'])
    return {
        key: float(np.mean([float(unit['diagnostics'][key])
                            for unit in units]))
        for key in keys
    }


def selection_score(summary: dict[str, float]) -> tuple[float, float]:
    active = float(summary.get('active_recall', 0.0))
    return (
        active,
        float(summary.get('cosine', 0.0)),
    )


def selection_score_for_args(
    summary: dict[str, float],
    args: argparse.Namespace,
) -> tuple[float, float]:
    if args.selection_prefix != args.active_dims:
        key = f'top{args.selection_prefix}_recall_teacher_top{args.active_dims}'
        return (
            float(summary.get(key, 0.0)),
            float(summary.get('cosine', 0.0)),
        )
    return selection_score(summary)


def train_model(
    rows: Sequence[m526.CorpusRow],
    tasks: Sequence[m526.CorpusTask],
    *,
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[TiedDenseProductEncoder, Any, dict[str, Any], list[dict[str, Any]]]:
    torch.manual_seed(args.seed)
    device = m509.resolve_device(args.device)
    model, tokenizer, adapter = build_model(args, dense_dims)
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
        optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )

    initial_units = evaluate_model(tasks, args=args, model=model,
                                   tokenizer=tokenizer)
    model.to(device)
    initial_summary = summarize(initial_units)
    best_score = selection_score_for_args(initial_summary, args)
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
        f"active={initial_summary.get('active_recall', 0.0):.5f} "
        f"cos={initial_summary.get('cosine', 0.0):.5f}",
    )

    loss_keys = [
        'active_bce',
        'active_magnitude',
        'active_rank',
        'cosine',
        'inactive',
        'loss',
        'mse',
        'relational',
        'sign',
    ]
    for epoch in range(args.epochs):
        model.train()
        epoch_values: dict[str, list[float]] = {key: [] for key in loss_keys}
        for input_ids, attention_mask, target in loader:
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
        row = {
            key: round(float(np.mean(values)), 8)
            for key, values in sorted(epoch_values.items())
        }
        row['epoch'] = epoch + 1
        if (epoch + 1) % max(1, args.eval_every_epochs) == 0:
            units = evaluate_model(tasks, args=args, model=model,
                                   tokenizer=tokenizer)
            summary = summarize(units)
            row.update({
                f'eval_{key}': round(float(value), 8)
                for key, value in summary.items()
            })
            score = selection_score_for_args(summary, args)
            if score > best_score:
                best_score = score
                best_summary = dict(summary)
                best_epoch = epoch + 1
                best_state = copy.deepcopy(model.state_dict())
            model.to(device)
            log(
                f'epoch {epoch + 1}/{args.epochs}: '
                f"loss={row['loss']:.6f} "
                f"active={summary.get('active_recall', 0.0):.5f} "
                f"cos={summary.get('cosine', 0.0):.5f}",
            )
        else:
            log(f"epoch {epoch + 1}/{args.epochs}: loss={row['loss']:.6f}")
        trace.append(row)

    model.load_state_dict(best_state)
    model.cpu()
    total, trainable = m509.count_parameters(model)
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
        'initial_active_recall': round(
            float(initial_summary.get('active_recall', 0.0)),
            8,
        ),
        'initial_cosine': round(float(initial_summary.get('cosine', 0.0)), 8),
        'rows': int(len(rows)),
        'selection_metric': (
            'active_recall'
            if args.selection_prefix == args.active_dims
            else f'top{args.selection_prefix}_recall_teacher_top'
                 f'{args.active_dims}'
        ),
        'total_parameters': int(total),
        'trace': trace,
        'trainable_parameters': int(trainable),
    }
    return model, tokenizer, training, initial_units


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    initial = payload['initial_summary']
    lines = [
        '# M534 Tied Dense Product Distillation',
        '',
        'M534 is the corrected first-stage text-to-product route. It trains',
        'document text to the dense-derived teacher surface and derives',
        'posting coordinates directly from that dense output. It uses no',
        'queries, qrels, BM25 features, route positives, or ranking loss.',
        '',
        '## Macro',
        '',
        '| Source | Active Recall | Cosine | Active Jaccard | Signed Active |',
        '| --- | ---: | ---: | ---: | ---: |',
        f"| `epoch0_raw` | {initial['active_recall']:.5f} | "
        f"{initial['cosine']:.5f} | {initial['active_jaccard']:.5f} | "
        f"{initial['signed_active_recall']:.5f} |",
        f"| `best` | {summary['active_recall']:.5f} | "
        f"{summary['cosine']:.5f} | {summary['active_jaccard']:.5f} | "
        f"{summary['signed_active_recall']:.5f} |",
        '',
        '## Training',
        '',
        f"`{payload['training']}`",
        '',
        '## Task Diagnostics',
        '',
        '| Task | Train Docs | Eval Docs | Active | Cosine | Signed Active |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | {unit['train_docs']} | "
            f"{unit['eval_docs']} | {row['active_recall']:.5f} | "
            f"{row['cosine']:.5f} | {row['signed_active_recall']:.5f} |",
        )
    lines.extend([
        '',
        '## Config',
        '',
        f"`{payload['config']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task_args = copy.copy(args)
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
    units = evaluate_model(tasks, args=args, model=model, tokenizer=tokenizer)
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'adapter': args.adapter,
            'eval_doc_rows': args.eval_doc_rows,
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'shared_root': str(args.shared_root),
            'tasks': [task.task for task in tasks],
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
