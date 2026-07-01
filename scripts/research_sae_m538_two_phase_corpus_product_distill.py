#!/usr/bin/env python3
"""M538 two-phase corpus-product distillation.

M536 tests a single mixed objective for query-independent text-to-product
distillation.  M538 isolates a likely failure mode: support/rank losses may
damage the already strong dense geometry before the model has learned the row
representation.  The training schedule is therefore:

1. dense row preservation warmup;
2. overcomplete soft/support product distillation.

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
from torch.utils.data import DataLoader

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m526_corpus_posting_teacher_fit as m526
import research_sae_m534_tied_dense_product_distill as m534
import research_sae_m536_overcomplete_corpus_product_distill as m536
from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    write_json,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m538-two-phase-corpus-product-distill')
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
DEFAULT_TASKS = 'FiQA2018'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M538 two-phase corpus-product distillation.',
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
    parser.add_argument('--max-doc-rows-per-task', type=int, default=16384)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--train-batch-size', type=int, default=4)
    parser.add_argument('--project-batch-size', type=int, default=16)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--log-every-steps', type=int, default=1000)
    parser.add_argument('--phase1-epochs', type=int, default=1)
    parser.add_argument('--phase2-epochs', type=int, default=2)
    parser.add_argument('--eval-every-epochs', type=int, default=1)
    parser.add_argument('--eval-prefixes', default='128,160,192,224,256,384,512')
    parser.add_argument('--selection-prefix', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=1.0e-6)
    parser.add_argument('--head-learning-rate', type=float, default=3.0e-6)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--phase1-cosine-weight', type=float, default=2.0)
    parser.add_argument('--phase1-mse-weight', type=float, default=0.5)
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
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--active-temperature', type=float, default=0.02)
    parser.add_argument('--rank-margin', type=float, default=0.0005)
    parser.add_argument('--sign-temperature', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=5380)
    parser.add_argument(
        '--json-name',
        default='m538_two_phase_corpus_product_distill.json',
    )
    parser.add_argument(
        '--report-name',
        default='m538_two_phase_corpus_product_distill.md',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m538] {message}', flush=True)


def phase_args(args: argparse.Namespace, phase: str) -> argparse.Namespace:
    phase_view = copy.copy(args)
    if phase == 'dense':
        phase_view.cosine_weight = args.phase1_cosine_weight
        phase_view.mse_weight = args.phase1_mse_weight
        phase_view.soft_support_kl_weight = 0.0
        phase_view.support_bce_weight = 0.0
        phase_view.support_magnitude_weight = 0.0
        phase_view.support_rank_weight = 0.0
        phase_view.teacher_active_rank_weight = 0.0
        phase_view.inactive_weight = 0.0
        phase_view.sign_weight = 0.0
        phase_view.relational_weight = 0.0
    return phase_view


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
    best_score = m536.selection_score(initial_summary, args)
    best_summary = dict(initial_summary)
    best_epoch = 0
    best_phase = 'epoch0'
    best_state = copy.deepcopy(model.state_dict())
    trace = [{
        'epoch': 0,
        'phase': 'initial',
        **{f'eval_{key}': round(float(value), 8)
           for key, value in initial_summary.items()},
    }]
    log(
        'epoch 0: '
        f"sel={best_score[0]:.5f} "
        f"active={initial_summary.get('active_recall', 0.0):.5f} "
        f"cos={initial_summary.get('cosine', 0.0):.5f}",
    )
    global_epoch = 0
    for phase, epochs in [
        ('dense', args.phase1_epochs),
        ('support', args.phase2_epochs),
    ]:
        loss_args = phase_args(args, phase)
        for _epoch in range(max(0, epochs)):
            global_epoch += 1
            row = train_one_epoch(
                model=model,
                loader=loader,
                optimizer=optimizer,
                device=device,
                loss_args=loss_args,
                phase=phase,
                global_epoch=global_epoch,
            )
            if global_epoch % max(1, args.eval_every_epochs) == 0:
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
                score = m536.selection_score(summary, args)
                if score > best_score:
                    best_score = score
                    best_summary = dict(summary)
                    best_epoch = global_epoch
                    best_phase = phase
                    best_state = copy.deepcopy(model.state_dict())
                model.to(device)
                log(
                    f'epoch {global_epoch}: phase={phase} '
                    f"loss={row['loss']:.6f} "
                    f'sel={score[0]:.5f} '
                    f"active={summary.get('active_recall', 0.0):.5f} "
                    f"cos={summary.get('cosine', 0.0):.5f}",
                )
            else:
                log(
                    f'epoch {global_epoch}: phase={phase} '
                    f"loss={row['loss']:.6f}",
                )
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
        'best_phase': best_phase,
        'best_selection_score': round(best_score[0], 8),
        'device': str(device),
        'initial_active_recall': round(
            float(initial_summary.get('active_recall', 0.0)),
            8,
        ),
        'initial_cosine': round(float(initial_summary.get('cosine', 0.0)), 8),
        'phase1_epochs': args.phase1_epochs,
        'phase2_epochs': args.phase2_epochs,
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


def train_one_epoch(
    *,
    model: m534.TiedDenseProductEncoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_args: argparse.Namespace,
    phase: str,
    global_epoch: int,
) -> dict[str, Any]:
    keys = [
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
    model.train()
    values: dict[str, list[float]] = {key: [] for key in keys}
    step_count = len(loader)
    for step, (input_ids, attention_mask, target) in enumerate(loader, 1):
        predicted = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
        )
        losses = m536.distill_losses(
            args=loss_args,
            predicted=predicted,
            target=target.to(device),
        )
        optimizer.zero_grad(set_to_none=True)
        losses['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        for key in keys:
            values[key].append(float(losses[key].detach().cpu()))
        if (
            loss_args.log_every_steps > 0
            and step % loss_args.log_every_steps == 0
        ):
            log(
                f'epoch {global_epoch}: phase={phase} '
                f'step {step}/{step_count}: '
                f"loss={float(losses['loss'].detach().cpu()):.6f}",
            )
    row = {
        key: round(float(np.mean(items)), 8)
        for key, items in sorted(values.items())
    }
    row['epoch'] = global_epoch
    row['phase'] = phase
    return row


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    initial = payload['initial_summary']
    training = payload['training']
    selection_metric = training['selection_metric']
    lines = [
        '# M538 Two-Phase Corpus-Product Distillation',
        '',
        'M538 is corpus-only and query-independent.  It separates dense row',
        'preservation from overcomplete product-support learning.',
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
        '## Training',
        '',
        f"`{training}`",
        '',
        '## Task Diagnostics',
        '',
        '| Task | Train Docs | Eval Docs | Selection | Active | Cosine | KL |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | {unit['train_docs']} | "
            f"{unit['eval_docs']} | {row.get(selection_metric, 0.0):.5f} | "
            f"{row['active_recall']:.5f} | {row['cosine']:.5f} | "
            f"{row['soft_support_kl']:.5f} |",
        )
    lines.extend(['', '## Config', '', f"`{payload['config']}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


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
    units = m536.evaluate_model(tasks, args=args, model=model, tokenizer=tokenizer)
    return {
        'config': {
            'adapter': args.adapter,
            'eval_doc_rows': args.eval_doc_rows,
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'phase1_epochs': args.phase1_epochs,
            'phase2_epochs': args.phase2_epochs,
            'selection_prefix': args.selection_prefix,
            'shared_root': str(args.shared_root),
            'support_prefix': args.support_prefix,
            'tasks': [task.task for task in tasks],
            'teacher_active_dims': args.teacher_active_dims,
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'initial_summary': m536.summarize(initial_units),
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
