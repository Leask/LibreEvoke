#!/usr/bin/env python3
"""M544 support-safe stage-two corpus product distillation.

M541 showed that broad10 corpus-only row distillation improves the dense row
surface, but active support geometry can still move backward.  M544 tests the
next stage without mixing in queries, qrels, BM25, or ranking losses:

    M541 checkpoint -> support refinement with a frozen M541 row anchor

The trainable model is allowed to improve overcomplete support only if it stays
close to the M541 checkpoint output and does not violate heldout row/support
floors.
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
DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m544-support-safe-stage2')
DEFAULT_TASKS = 'FiQA2018,ArguAna,SCIDOCS,TRECCOVID'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M544 support-safe stage-two distillation.',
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
    parser.add_argument('--max-doc-rows-per-task', type=int, default=20000)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--train-batch-size', type=int, default=4)
    parser.add_argument('--project-batch-size', type=int, default=16)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--log-every-steps', type=int, default=1000)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--eval-every-epochs', type=int, default=1)
    parser.add_argument('--eval-prefixes', default='128,160,192,224,256,384,512')
    parser.add_argument('--selection-prefix', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=1.0e-7)
    parser.add_argument('--head-learning-rate', type=float, default=2.0e-7)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--teacher-row-cosine-weight', type=float, default=2.0)
    parser.add_argument('--teacher-row-mse-weight', type=float, default=0.5)
    parser.add_argument('--anchor-cosine-weight', type=float, default=6.0)
    parser.add_argument('--anchor-mse-weight', type=float, default=2.0)
    parser.add_argument('--soft-support-kl-weight', type=float, default=0.25)
    parser.add_argument('--support-magnitude-weight', type=float, default=0.25)
    parser.add_argument('--support-rank-weight', type=float, default=0.2)
    parser.add_argument('--teacher-active-rank-weight', type=float, default=0.1)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--active-temperature', type=float, default=0.02)
    parser.add_argument('--rank-margin', type=float, default=0.0005)
    parser.add_argument('--max-cosine-drop', type=float, default=0.00005)
    parser.add_argument('--max-active-drop', type=float, default=0.001)
    parser.add_argument('--max-top512-drop', type=float, default=0.001)
    parser.add_argument('--max-jaccard-drop', type=float, default=0.002)
    parser.add_argument('--init-trainable-checkpoint', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=5440)
    parser.add_argument(
        '--json-name',
        default='m544_support_safe_stage2.json',
    )
    parser.add_argument(
        '--report-name',
        default='m544_support_safe_stage2.md',
    )
    parser.add_argument(
        '--checkpoint-name',
        default='',
        help='Optional trainable-state checkpoint filename for the best epoch.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m544] {message}', flush=True)


def normalize_rows(values: torch.Tensor) -> torch.Tensor:
    return F.normalize(values, dim=1, eps=1.0e-12)


def support_losses(
    *,
    args: argparse.Namespace,
    predicted: torch.Tensor,
    teacher: torch.Tensor,
    anchor: torch.Tensor,
) -> dict[str, torch.Tensor]:
    predicted = normalize_rows(predicted)
    teacher = normalize_rows(teacher)
    anchor = normalize_rows(anchor)

    teacher_cosine = 1.0 - torch.sum(predicted * teacher, dim=1).mean()
    teacher_mse = F.mse_loss(predicted, teacher)
    anchor_cosine = 1.0 - torch.sum(predicted * anchor, dim=1).mean()
    anchor_mse = F.mse_loss(predicted, anchor)

    support_mask = m536.active_mask(teacher, args.support_prefix)
    active_mask = m536.active_mask(teacher, args.teacher_active_dims)
    target_probs = m536.soft_support_target(
        teacher,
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
    support_magnitude = F.mse_loss(
        predicted * support_mask,
        teacher * support_mask,
    )
    support_rank = m534.active_rank_margin(
        predicted,
        support_mask,
        active_dims=args.support_prefix,
        margin=args.rank_margin,
    )
    active_rank = m534.active_rank_margin(
        predicted,
        active_mask,
        active_dims=args.teacher_active_dims,
        margin=args.rank_margin,
    )
    loss = (
        args.teacher_row_cosine_weight * teacher_cosine
        + args.teacher_row_mse_weight * teacher_mse
        + args.anchor_cosine_weight * anchor_cosine
        + args.anchor_mse_weight * anchor_mse
        + args.soft_support_kl_weight * soft_support_kl
        + args.support_magnitude_weight * support_magnitude
        + args.support_rank_weight * support_rank
        + args.teacher_active_rank_weight * active_rank
    )
    return {
        'active_rank': active_rank,
        'anchor_cosine': anchor_cosine,
        'anchor_mse': anchor_mse,
        'loss': loss,
        'soft_support_kl': soft_support_kl,
        'support_magnitude': support_magnitude,
        'support_rank': support_rank,
        'teacher_cosine': teacher_cosine,
        'teacher_mse': teacher_mse,
    }


def gate_valid(
    *,
    args: argparse.Namespace,
    initial: dict[str, float],
    summary: dict[str, float],
) -> bool:
    top512_key = f'top512_recall_teacher_top{args.support_prefix}'
    return (
        summary.get('cosine', 0.0)
        >= initial.get('cosine', 0.0) - args.max_cosine_drop
        and summary.get('active_recall', 0.0)
        >= initial.get('active_recall', 0.0) - args.max_active_drop
        and summary.get(top512_key, 0.0)
        >= initial.get(top512_key, 0.0) - args.max_top512_drop
        and summary.get('active_jaccard', 0.0)
        >= initial.get('active_jaccard', 0.0) - args.max_jaccard_drop
    )


def selection_score(
    *,
    args: argparse.Namespace,
    initial: dict[str, float],
    summary: dict[str, float],
) -> tuple[int, float, float, float]:
    key = f'top{args.selection_prefix}_recall_teacher_top'
    key = f'{key}{args.teacher_active_dims}'
    valid = int(gate_valid(args=args, initial=initial, summary=summary))
    return (
        valid,
        float(summary.get(key, 0.0)),
        -float(summary.get('soft_support_kl', 0.0)),
        float(summary.get('cosine', 0.0)),
    )


def build_loaded_model(
    args: argparse.Namespace,
    dense_dims: int,
    *,
    device: torch.device,
) -> tuple[m534.TiedDenseProductEncoder, Any, dict[str, Any]]:
    model, tokenizer, adapter = m534.build_model(args, dense_dims)
    load_info = m536.load_trainable_checkpoint(
        model,
        args.init_trainable_checkpoint,
    )
    model.to(device)
    return model, tokenizer, {**adapter, 'checkpoint_load': load_info}


def train_model(
    rows: Sequence[m526.CorpusRow],
    tasks: Sequence[m526.CorpusTask],
    *,
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[m534.TiedDenseProductEncoder, Any, dict[str, Any], list[dict[str, Any]]]:
    torch.manual_seed(args.seed)
    device = m509.resolve_device(args.device)
    model, tokenizer, adapter = build_loaded_model(
        args,
        dense_dims,
        device=device,
    )
    anchor_model, _anchor_tokenizer, anchor_adapter = build_loaded_model(
        args,
        dense_dims,
        device=device,
    )
    anchor_model.eval()
    for parameter in anchor_model.parameters():
        parameter.requires_grad_(False)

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
    best_score = selection_score(
        args=args,
        initial=initial_summary,
        summary=initial_summary,
    )
    best_summary = dict(initial_summary)
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    trace = [{
        'epoch': 0,
        'gate_valid': True,
        **{f'eval_{key}': round(float(value), 8)
           for key, value in initial_summary.items()},
    }]
    log(
        'epoch 0: '
        f"sel={best_score[1]:.5f} "
        f"active={initial_summary.get('active_recall', 0.0):.5f} "
        f"cos={initial_summary.get('cosine', 0.0):.5f}",
    )

    loss_keys = [
        'active_rank',
        'anchor_cosine',
        'anchor_mse',
        'loss',
        'soft_support_kl',
        'support_magnitude',
        'support_rank',
        'teacher_cosine',
        'teacher_mse',
    ]
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_values: dict[str, list[float]] = {key: [] for key in loss_keys}
        step_count = len(loader)
        for step, (input_ids, attention_mask, teacher) in enumerate(loader, 1):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            teacher = teacher.to(device)
            predicted = model(input_ids=input_ids, attention_mask=attention_mask)
            with torch.no_grad():
                anchor = anchor_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
            losses = support_losses(
                args=args,
                predicted=predicted,
                teacher=teacher,
                anchor=anchor,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key in loss_keys:
                epoch_values[key].append(float(losses[key].detach().cpu()))
            if args.log_every_steps > 0 and step % args.log_every_steps == 0:
                log(
                    f'epoch {epoch}/{args.epochs} '
                    f'step {step}/{step_count}: '
                    f"loss={float(losses['loss'].detach().cpu()):.6f}",
                )
        row = {
            key: round(float(np.mean(values)), 8)
            for key, values in sorted(epoch_values.items())
        }
        row['epoch'] = epoch
        if epoch % max(1, args.eval_every_epochs) == 0:
            units = m536.evaluate_model(
                tasks,
                args=args,
                model=model,
                tokenizer=tokenizer,
            )
            summary = m536.summarize(units)
            valid = gate_valid(args=args, initial=initial_summary, summary=summary)
            row['gate_valid'] = valid
            row.update({
                f'eval_{key}': round(float(value), 8)
                for key, value in summary.items()
            })
            score = selection_score(
                args=args,
                initial=initial_summary,
                summary=summary,
            )
            if score > best_score:
                best_score = score
                best_summary = dict(summary)
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            model.to(device)
            log(
                f'epoch {epoch}/{args.epochs}: '
                f"loss={row['loss']:.6f} "
                f'valid={int(valid)} '
                f'sel={score[1]:.5f} '
                f"active={summary.get('active_recall', 0.0):.5f} "
                f"cos={summary.get('cosine', 0.0):.5f}",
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
        'anchor_adapter': anchor_adapter,
        'best_active_recall': round(
            float(best_summary.get('active_recall', 0.0)),
            8,
        ),
        'best_cosine': round(float(best_summary.get('cosine', 0.0)), 8),
        'best_epoch': best_epoch,
        'best_gate_valid': gate_valid(
            args=args,
            initial=initial_summary,
            summary=best_summary,
        ),
        'best_selection_score': round(best_score[1], 8),
        'device': str(device),
        'epochs': args.epochs,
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
        '# M544 Support-Safe Stage-Two Distillation',
        '',
        'M544 is corpus-only and query-independent.  It starts from a row',
        'checkpoint and adds support pressure while anchoring the output to the',
        'frozen checkpoint row surface.',
        '',
        '## Macro',
        '',
        '| Source | Selection | Active Recall | Cosine | Soft KL | Gate |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
        f"| `epoch0` | {initial.get(selection_metric, 0.0):.5f} | "
        f"{initial['active_recall']:.5f} | {initial['cosine']:.5f} | "
        f"{initial['soft_support_kl']:.5f} | yes |",
        f"| `best` | {summary.get(selection_metric, 0.0):.5f} | "
        f"{summary['active_recall']:.5f} | {summary['cosine']:.5f} | "
        f"{summary['soft_support_kl']:.5f} | "
        f"{'yes' if training['best_gate_valid'] else 'no'} |",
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
    checkpoint_path = None
    if args.checkpoint_name:
        checkpoint_path = args.output_root / args.checkpoint_name
        m536.save_trainable_checkpoint(
            args=args,
            model=model,
            path=checkpoint_path,
            training=training,
        )
        training = {**training, 'model_checkpoint': str(checkpoint_path)}
    units = m536.evaluate_model(tasks, args=args, model=model, tokenizer=tokenizer)
    return {
        'config': {
            'adapter': args.adapter,
            'anchor_weights': {
                'cosine': args.anchor_cosine_weight,
                'mse': args.anchor_mse_weight,
            },
            'eval_doc_rows': args.eval_doc_rows,
            'gate': {
                'max_active_drop': args.max_active_drop,
                'max_cosine_drop': args.max_cosine_drop,
                'max_jaccard_drop': args.max_jaccard_drop,
                'max_top512_drop': args.max_top512_drop,
            },
            'init_trainable_checkpoint': str(args.init_trainable_checkpoint),
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'selection_prefix': args.selection_prefix,
            'shared_root': str(args.shared_root),
            'support_prefix': args.support_prefix,
            'tasks': [task.task for task in tasks],
            'teacher_active_dims': args.teacher_active_dims,
            'teacher_surface': args.teacher_surface,
            'training_objective': 'support_refinement_with_frozen_row_anchor',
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
