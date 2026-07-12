#!/usr/bin/env python3
"""Run the single M1650 dense-teacher sparse-foundation canary."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats
from torch import nn

from audit_m1650_teacher_observability import (
    CandidateRow,
    pair_accuracy,
    parse_candidate,
    source_signature,
)
from research_sae_m1540_latent_terms_reproduction import (
    init_clearml,
    resolve_device,
)


SCHEMA = 'm1650_sparse_foundation_canary_v1'
EVAL_STEPS = (0, 100, 250, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--teacher-surface', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=4096)
    parser.add_argument('--validation-rows', type=int, default=512)
    parser.add_argument('--negatives', type=int, default=3)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=2.0e-6)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=1650)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--clearml-project', default='II42/M1650')
    parser.add_argument(
        '--clearml-task',
        default='m1650-s2-sparse-foundation-canary',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1650-s2] {message}', flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_rows_by_source(
    path: Path,
    source_indices: Sequence[int],
    *,
    negatives: int,
) -> list[CandidateRow]:
    required = {int(value): offset for offset, value in enumerate(source_indices)}
    rows: list[CandidateRow | None] = [None] * len(source_indices)
    with path.open(encoding='utf-8') as handle:
        for source_index, line in enumerate(handle):
            output_offset = required.get(source_index)
            if output_offset is None:
                continue
            candidate = parse_candidate(json.loads(line), source_index)
            rows[output_offset] = CandidateRow(
                source_index=source_index,
                query=candidate.query,
                documents=candidate.documents[:negatives + 1],
                cross_scores=candidate.cross_scores[:negatives + 1],
            )
    if any(row is None for row in rows):
        raise RuntimeError('teacher source indices are missing from data')
    return [row for row in rows if row is not None]


def load_model(model_path: Path, device: torch.device) -> tuple[Any, nn.Module]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model = AutoModelForMaskedLM.from_pretrained(
        model_path,
        dtype=torch.float32,
        local_files_only=True,
    ).to(device)
    model.train()
    return tokenizer, model


def pooled_impacts(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
    max_length: int,
) -> torch.Tensor:
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors='pt',
    ).to(device)
    context = (
        torch.autocast(device_type='cuda', dtype=torch.bfloat16)
        if device.type == 'cuda'
        else torch.autocast(device_type='cpu', enabled=False)
    )
    with context:
        logits = model(**encoded).logits
        impacts = torch.log1p(torch.relu(logits))
        mask = encoded['attention_mask'].unsqueeze(-1).bool()
        impacts = impacts.masked_fill(~mask, 0.0).amax(dim=1)
    allowed = torch.ones(
        impacts.shape[1],
        dtype=impacts.dtype,
        device=device,
    )
    allowed[tokenizer.all_special_ids] = 0.0
    return impacts * allowed


def batch_scores(
    model: nn.Module,
    tokenizer: Any,
    rows: Sequence[CandidateRow],
    *,
    device: torch.device,
    query_max_length: int,
    document_max_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query_impacts = pooled_impacts(
        model,
        tokenizer,
        [row.query for row in rows],
        device=device,
        max_length=query_max_length,
    )
    candidate_count = len(rows[0].documents)
    document_impacts = pooled_impacts(
        model,
        tokenizer,
        [text for row in rows for text in row.documents],
        device=device,
        max_length=document_max_length,
    ).reshape(len(rows), candidate_count, -1)
    scores = torch.einsum('bv,bcv->bc', query_impacts, document_impacts)
    return scores.float(), query_impacts.float(), document_impacts.float()


def standardized(values: torch.Tensor) -> torch.Tensor:
    standard = values.std(dim=1, keepdim=True, unbiased=False).clamp_min(1.0e-6)
    return (values - values.mean(dim=1, keepdim=True)) / standard


def candidate_kl(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    target = torch.softmax(teacher, dim=1)
    log_target = torch.log_softmax(teacher, dim=1)
    log_student = torch.log_softmax(standardized(student), dim=1)
    return torch.sum(target * (log_target - log_student), dim=1).mean()


def mean_row_spearman(left: np.ndarray, right: np.ndarray) -> float:
    values = []
    for row in range(len(left)):
        left_rank = stats.rankdata(left[row])
        right_rank = stats.rankdata(right[row])
        if np.std(left_rank) < 1.0e-8 or np.std(right_rank) < 1.0e-8:
            values.append(0.0)
        else:
            values.append(float(np.corrcoef(left_rank, right_rank)[0, 1]))
    return float(np.mean(values))


def empty_accumulator(vocabulary_size: int) -> dict[str, Any]:
    return {
        'query_sum': np.zeros(vocabulary_size, dtype=np.float64),
        'document_sum': np.zeros(vocabulary_size, dtype=np.float64),
        'query_df': np.zeros(vocabulary_size, dtype=np.int64),
        'document_df': np.zeros(vocabulary_size, dtype=np.int64),
        'query_nnz': 0,
        'document_nnz': 0,
        'queries': 0,
        'documents': 0,
    }


def update_accumulator(
    accumulator: dict[str, Any],
    queries: torch.Tensor,
    documents: torch.Tensor,
) -> None:
    query_rows = queries.detach().cpu().numpy()
    document_rows = documents.detach().reshape(-1, documents.shape[-1]).cpu().numpy()
    accumulator['query_sum'] += query_rows.sum(axis=0)
    accumulator['document_sum'] += document_rows.sum(axis=0)
    accumulator['query_df'] += (query_rows > 0.0).sum(axis=0)
    accumulator['document_df'] += (document_rows > 0.0).sum(axis=0)
    accumulator['query_nnz'] += int(np.count_nonzero(query_rows))
    accumulator['document_nnz'] += int(np.count_nonzero(document_rows))
    accumulator['queries'] += len(query_rows)
    accumulator['documents'] += len(document_rows)


def finalize_cost(accumulator: Mapping[str, Any]) -> dict[str, float]:
    query_count = max(int(accumulator['queries']), 1)
    document_count = max(int(accumulator['documents']), 1)
    query_mean = accumulator['query_sum'] / query_count
    document_mean = accumulator['document_sum'] / document_count
    return {
        'query_mean_nonzero': accumulator['query_nnz'] / query_count,
        'document_mean_nonzero': (
            accumulator['document_nnz'] / document_count
        ),
        'query_max_df': float(accumulator['query_df'].max() / query_count),
        'document_max_df': float(
            accumulator['document_df'].max() / document_count
        ),
        'query_flops': float(np.square(query_mean).sum()),
        'document_flops': float(np.square(document_mean).sum()),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    tokenizer: Any,
    rows: Sequence[CandidateRow],
    ensemble_scores: np.ndarray,
    anchor_scores: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    student_rows = []
    losses = []
    accumulator = empty_accumulator(int(model.config.vocab_size))
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset + args.batch_size]
        scores, queries, documents = batch_scores(
            model,
            tokenizer,
            batch,
            device=device,
            query_max_length=args.query_max_length,
            document_max_length=args.document_max_length,
        )
        teacher = torch.as_tensor(
            ensemble_scores[offset:offset + len(batch)],
            dtype=torch.float32,
            device=device,
        )
        losses.append(float(candidate_kl(scores, teacher).cpu()))
        student_rows.append(scores.cpu().numpy())
        update_accumulator(accumulator, queries, documents)
    model.train()
    student = np.concatenate(student_rows)
    return {
        'ensemble_kl': float(np.mean(losses)),
        'pair_accuracy': pair_accuracy(student),
        'anchor_spearman': mean_row_spearman(student, anchor_scores),
        'finite': bool(np.isfinite(student).all()),
        'cost': finalize_cost(accumulator),
    }


def ratio_with_zero(value: float, baseline: float) -> float:
    if baseline <= 0.0:
        return float(value <= baseline)
    return value / baseline


def checkpoint_gate(
    metrics: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    step: int,
) -> dict[str, Any]:
    baseline_kl = float(baseline['ensemble_kl'])
    improvement = (baseline_kl - float(metrics['ensemble_kl'])) / max(
        baseline_kl,
        1.0e-12,
    )
    cost_ratios = {
        key: ratio_with_zero(
            float(metrics['cost'][key]),
            float(baseline['cost'][key]),
        )
        for key in baseline['cost']
    }
    return {
        'trained_checkpoint': step > 0,
        'kl_improvement': improvement,
        'kl_pass': improvement >= 0.05,
        'pair_pass': (
            float(metrics['pair_accuracy'])
            >= float(baseline['pair_accuracy'])
        ),
        'anchor_pass': float(metrics['anchor_spearman']) >= 0.95,
        'cost_ratios': cost_ratios,
        'cost_pass': all(value <= 1.10 for value in cost_ratios.values()),
        'finite_pass': bool(metrics['finite']),
    }


def gate_passes(gate: Mapping[str, Any]) -> bool:
    return all(
        bool(gate[key])
        for key in (
            'trained_checkpoint',
            'kl_pass',
            'pair_pass',
            'anchor_pass',
            'cost_pass',
            'finite_pass',
        )
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    step: int,
    metrics: Mapping[str, Any],
) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(
        {
            'schema': SCHEMA,
            'step': step,
            'metrics': dict(metrics),
            'state_dict': {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
        },
        temporary,
    )
    temporary.replace(path)


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1650 S2 Sparse-Foundation Canary',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Step | Ensemble KL | KL gain | Pair acc. | Anchor rho | Q nnz | D nnz | Q maxDF | D maxDF | Pass |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['evaluations']:
        metrics = row['metrics']
        gate = row['gate']
        cost = metrics['cost']
        lines.append(
            f"| {row['step']} | {metrics['ensemble_kl']:.6f} | "
            f"{gate['kl_improvement']:.2%} | "
            f"{metrics['pair_accuracy']:.6f} | "
            f"{metrics['anchor_spearman']:.6f} | "
            f"{cost['query_mean_nonzero']:.1f} | "
            f"{cost['document_mean_nonzero']:.1f} | "
            f"{cost['query_max_df']:.6f} | "
            f"{cost['document_max_df']:.6f} | "
            f"{'yes' if row['pass'] else 'no'} |"
        )
    lines.extend(
        [
            '',
            '## Selection',
            '',
            '```json',
            json.dumps(payload['selection'], indent=2, sort_keys=True),
            '```',
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.steps != 500 or tuple(EVAL_STEPS) != (0, 100, 250, 500):
        raise ValueError('M1650 canary is locked to 500 steps')
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    task = init_clearml(args)
    device = resolve_device(args.device)
    teacher = np.load(args.teacher_surface, allow_pickle=False)
    expected_rows = args.train_rows + args.validation_rows
    source_indices = teacher['source_indices']
    if len(source_indices) != expected_rows:
        raise RuntimeError('teacher row count mismatch')
    rows = load_rows_by_source(
        args.data,
        source_indices.tolist(),
        negatives=args.negatives,
    )
    ensemble = teacher['ensemble_scores'].astype(np.float32, copy=False)
    anchor = teacher['sparse_scores'].astype(np.float32, copy=False)
    train_rows = rows[:args.train_rows]
    validation_rows = rows[args.train_rows:]
    train_teacher = ensemble[:args.train_rows]
    validation_teacher = ensemble[args.train_rows:]
    validation_anchor = anchor[args.train_rows:]

    tokenizer, model = load_model(args.model_path, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    baseline = evaluate(
        model,
        tokenizer,
        validation_rows,
        validation_teacher,
        validation_anchor,
        args=args,
        device=device,
    )
    baseline_gate = checkpoint_gate(baseline, baseline, step=0)
    evaluations = [
        {
            'step': 0,
            'metrics': baseline,
            'gate': baseline_gate,
            'pass': False,
        }
    ]
    selected: dict[str, Any] | None = None
    order = list(range(len(train_rows)))
    cursor = len(order)
    generator = random.Random(args.seed)
    for step in range(1, args.steps + 1):
        if cursor + args.batch_size > len(order):
            generator.shuffle(order)
            cursor = 0
        offsets = order[cursor:cursor + args.batch_size]
        cursor += args.batch_size
        batch = [train_rows[offset] for offset in offsets]
        scores, _queries, _documents = batch_scores(
            model,
            tokenizer,
            batch,
            device=device,
            query_max_length=args.query_max_length,
            document_max_length=args.document_max_length,
        )
        target = torch.as_tensor(
            train_teacher[offsets],
            dtype=torch.float32,
            device=device,
        )
        loss = candidate_kl(scores, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite training loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        if step % 25 == 0:
            log(f'step={step} train_kl={float(loss.detach().cpu()):.6f}')
        if step not in EVAL_STEPS:
            continue
        metrics = evaluate(
            model,
            tokenizer,
            validation_rows,
            validation_teacher,
            validation_anchor,
            args=args,
            device=device,
        )
        gate = checkpoint_gate(metrics, baseline, step=step)
        passed = gate_passes(gate)
        evaluation = {
            'step': step,
            'metrics': metrics,
            'gate': gate,
            'pass': passed,
        }
        evaluations.append(evaluation)
        log(
            f"eval step={step} kl={metrics['ensemble_kl']:.6f} "
            f"gain={gate['kl_improvement']:.2%} "
            f"pair={metrics['pair_accuracy']:.6f} "
            f"rho={metrics['anchor_spearman']:.6f} pass={passed}"
        )
        if passed and (
            selected is None
            or metrics['ensemble_kl'] < selected['metrics']['ensemble_kl']
        ):
            selected = evaluation
            save_checkpoint(
                args.output_dir / 'checkpoint-selected.pt',
                model,
                step=step,
                metrics=metrics,
            )

    decision = (
        'authorize_m1650_s3_shared3'
        if selected is not None
        else 'stop_m1650_after_s2'
    )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'teacher_surface': source_signature(args.teacher_surface),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'eval_steps': list(EVAL_STEPS),
        },
        'evaluations': evaluations,
        'selection': (
            {
                'selected_step': selected['step'],
                'selected_metrics': selected['metrics'],
            }
            if selected is not None
            else {'selected_step': None}
        ),
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    if task is not None:
        logger = task.get_logger()
        for evaluation in evaluations:
            step = evaluation['step']
            metrics = evaluation['metrics']
            logger.report_scalar(
                'validation',
                'ensemble_kl',
                metrics['ensemble_kl'],
                step,
            )
            logger.report_scalar(
                'validation',
                'pair_accuracy',
                metrics['pair_accuracy'],
                step,
            )
            logger.report_scalar(
                'validation',
                'anchor_spearman',
                metrics['anchor_spearman'],
                step,
            )
        task.close()
    log(f'decision={decision}')


if __name__ == '__main__':
    main()
