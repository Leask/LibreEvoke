#!/usr/bin/env python3
"""M540 corpus-row product pretraining.

M536/M538 showed that support/rank losses can slightly improve overcomplete
support while damaging the dense row geometry.  M540 removes that ambiguity.

The first-stage objective is strictly query-independent:

    document text -> PPLX root + adapter -> dense-derived teacher row

Queries, qrels, BM25 features, route positives, posting support losses, and
ranking losses are intentionally excluded.  Posting/top-k metrics are reported
only as diagnostics after each epoch.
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
import research_sae_m536_overcomplete_corpus_product_distill as m536
from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    write_json,
)


DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m540-corpus-row-product-pretrain')
DEFAULT_TASKS = 'FiQA2018,ArguAna,SCIDOCS,TRECCOVID'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M540 corpus-row product pretraining.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument('--model-revision', default=None)
    parser.add_argument('--fix-mistral-regex', action='store_true')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--adapter', choices=('head', 'lora'), default='lora')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--teacher-active-dims', type=int, default=128)
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--train-last-layers', type=int, default=4)
    parser.add_argument('--lora-rank', type=int, default=16)
    parser.add_argument('--lora-alpha', type=float, default=32.0)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument('--max-doc-rows-per-task', type=int, default=0)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--train-batch-size', type=int, default=8)
    parser.add_argument('--project-batch-size', type=int, default=16)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--log-every-steps', type=int, default=1000)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--eval-every-epochs', type=int, default=1)
    parser.add_argument('--eval-prefixes', default='128,160,192,224,256,384,512')
    parser.add_argument('--selection-prefix', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=5.0e-7)
    parser.add_argument('--head-learning-rate', type=float, default=1.0e-6)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--cosine-weight', type=float, default=2.0)
    parser.add_argument('--mse-weight', type=float, default=0.5)
    parser.add_argument('--relational-weight', type=float, default=0.2)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=5400)
    parser.add_argument(
        '--json-name',
        default='m540_corpus_row_product_pretrain.json',
    )
    parser.add_argument(
        '--report-name',
        default='m540_corpus_row_product_pretrain.md',
    )
    parser.add_argument(
        '--checkpoint-name',
        default='m540_corpus_row_product_pretrain_trainable.pt',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m540] {message}', flush=True)


def row_losses(
    *,
    args: argparse.Namespace,
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    predicted = F.normalize(predicted, dim=1, eps=1.0e-12)
    target = F.normalize(target, dim=1, eps=1.0e-12)
    cosine = 1.0 - torch.sum(predicted * target, dim=1).mean()
    mse = F.mse_loss(predicted, target)
    relational = m534.relational_mse(predicted, target)
    loss = (
        args.cosine_weight * cosine
        + args.mse_weight * mse
        + args.relational_weight * relational
    )
    return {
        'cosine': cosine,
        'loss': loss,
        'mse': mse,
        'relational': relational,
    }


def selection_score(summary: dict[str, float]) -> tuple[float, float, float]:
    return (
        float(summary.get('cosine', 0.0)),
        -float(summary.get('mse', 0.0)),
        float(summary.get('active_recall', 0.0)),
    )


def train_one_epoch(
    *,
    args: argparse.Namespace,
    device: torch.device,
    loader: DataLoader,
    model: m534.TiedDenseProductEncoder,
    optimizer: torch.optim.Optimizer,
    epoch: int,
) -> dict[str, Any]:
    keys = ['cosine', 'loss', 'mse', 'relational']
    values: dict[str, list[float]] = {key: [] for key in keys}
    model.train()
    step_count = len(loader)
    for step, (input_ids, attention_mask, target) in enumerate(loader, 1):
        predicted = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
        )
        losses = row_losses(
            args=args,
            predicted=predicted,
            target=target.to(device),
        )
        optimizer.zero_grad(set_to_none=True)
        losses['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        for key in keys:
            values[key].append(float(losses[key].detach().cpu()))
        if args.log_every_steps > 0 and step % args.log_every_steps == 0:
            log(
                f'epoch {epoch}/{args.epochs} step {step}/{step_count}: '
                f"loss={float(losses['loss'].detach().cpu()):.6f}",
            )
    row = {
        key: round(float(np.mean(items)), 8)
        for key, items in sorted(values.items())
    }
    row['epoch'] = epoch
    return row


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
    model.to(device)
    loader = DataLoader(
        m526.CorpusDataset(rows),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: m536.collate_rows(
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
    initial_units = m536.evaluate_model(
        tasks,
        args=args,
        model=model,
        tokenizer=tokenizer,
    )
    model.to(device)
    initial_summary = m536.summarize(initial_units)
    best_score = selection_score(initial_summary)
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
        f"cos={initial_summary.get('cosine', 0.0):.6f} "
        f"mse={initial_summary.get('mse', 0.0):.8f} "
        f"active={initial_summary.get('active_recall', 0.0):.5f}",
    )
    for epoch in range(1, args.epochs + 1):
        row = train_one_epoch(
            args=args,
            device=device,
            epoch=epoch,
            loader=loader,
            model=model,
            optimizer=optimizer,
        )
        if epoch % max(1, args.eval_every_epochs) == 0:
            units = m536.evaluate_model(
                tasks,
                args=args,
                model=model,
                tokenizer=tokenizer,
            )
            summary = m536.summarize(units)
            row.update({
                f'eval_{key}': round(float(value), 8)
                for key, value in summary.items()
            })
            score = selection_score(summary)
            if score > best_score:
                best_score = score
                best_summary = dict(summary)
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            model.to(device)
            log(
                f'epoch {epoch}/{args.epochs}: '
                f"loss={row['loss']:.6f} "
                f"cos={summary.get('cosine', 0.0):.6f} "
                f"mse={summary.get('mse', 0.0):.8f} "
                f"active={summary.get('active_recall', 0.0):.5f}",
            )
        else:
            log(f"epoch {epoch}/{args.epochs}: loss={row['loss']:.6f}")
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
        'best_mse': round(float(best_summary.get('mse', 0.0)), 10),
        'best_selection_prefix_recall': round(
            float(best_summary.get(selection_key, 0.0)),
            8,
        ),
        'checkpoint_metric': 'cosine_then_mse_then_active_recall',
        'device': str(device),
        'epochs': args.epochs,
        'initial_active_recall': round(
            float(initial_summary.get('active_recall', 0.0)),
            8,
        ),
        'initial_cosine': round(float(initial_summary.get('cosine', 0.0)), 8),
        'initial_mse': round(float(initial_summary.get('mse', 0.0)), 10),
        'initial_selection_prefix_recall': round(
            float(initial_summary.get(selection_key, 0.0)),
            8,
        ),
        'rows': int(len(rows)),
        'selection_metric': selection_key,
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
        '# M540 Corpus-Row Product Pretraining',
        '',
        'M540 is a query-independent first-stage test. It trains document text',
        'to the dense-derived teacher row only. Posting prefix metrics are',
        'diagnostics, not training losses or checkpoint selectors.',
        '',
        '## Macro',
        '',
        '| Source | Cosine | MSE | Active Recall | Selection Prefix |',
        '| --- | ---: | ---: | ---: | ---: |',
        f"| `epoch0_raw` | {initial['cosine']:.6f} | "
        f"{initial['mse']:.8f} | {initial['active_recall']:.5f} | "
        f"{initial.get(selection_metric, 0.0):.5f} |",
        f"| `best` | {summary['cosine']:.6f} | "
        f"{summary['mse']:.8f} | {summary['active_recall']:.5f} | "
        f"{summary.get(selection_metric, 0.0):.5f} |",
        '',
        '## Training',
        '',
        f"`{training}`",
        '',
        '## Task Diagnostics',
        '',
        '| Task | Train Docs | Eval Docs | Cosine | MSE | Active | Selection |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | {unit['train_docs']} | "
            f"{unit['eval_docs']} | {row['cosine']:.6f} | "
            f"{row['mse']:.8f} | {row['active_recall']:.5f} | "
            f"{row.get(selection_metric, 0.0):.5f} |",
        )
    lines.extend(['', '## Config', '', f"`{payload['config']}`"])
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
    units = m536.evaluate_model(
        tasks,
        args=args,
        model=model,
        tokenizer=tokenizer,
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
    return {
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
            'training_objective': 'row_cosine_mse_relational_only',
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'initial_summary': m536.summarize(initial_units),
        'model_checkpoint': str(checkpoint_path) if checkpoint_path else None,
        'summary': m536.summarize(units),
        'training': training,
        'units': units,
    }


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
