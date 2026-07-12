#!/usr/bin/env python3
"""Run one branch of the M1690 paired sparse KD identifiability gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from audit_m1690_full_candidate_teacher import (
    encode_sparse,
    load_rows,
    masked_lm_logits,
    scorer_metrics,
    source_signature,
    sparse_candidate_scores,
    sparse_surface_stats,
    unique_documents,
)


SCHEMA = 'm1690_paired_sparse_kd_v1'
BRANCHES = ('stored_cross_kd', 'ensemble_kd')
EVAL_STEPS = (0, 500, 1000, 2000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--branch', choices=BRANCHES, required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--flops-lambda', type=float, default=0.08)
    parser.add_argument('--flops-ramp-steps', type=int, default=40000)
    parser.add_argument('--flops-threshold', type=int, default=150)
    parser.add_argument('--max-seq-length', type=int, default=512)
    parser.add_argument('--validation-batch-size', type=int, default=4)
    parser.add_argument('--score-scale', type=float, default=30.0)
    parser.add_argument('--seed', type=int, default=1690)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1690')
    parser.add_argument('--clearml-task', default='m1690-s2a-paired-kd')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1690-s2a] {message}', flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_eval_steps(steps: int) -> tuple[int, ...]:
    if steps != 2000:
        raise ValueError('M1690 S2A is locked to 2,000 steps')
    return EVAL_STEPS


def load_training_rows(path: Path, branch: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as parquet

    teacher_column = (
        'stored_scores' if branch == 'stored_cross_kd' else 'ensemble_scores'
    )
    columns = ('source_index', 'query_id', 'query', 'docs', teacher_column)
    table = parquet.read_table(path, columns=list(columns)).to_pydict()
    rows = []
    for offset in range(len(table['query'])):
        documents = [str(value) for value in table['docs'][offset]]
        teacher = [float(value) for value in table[teacher_column][offset]]
        if len(documents) != 8 or len(teacher) != 8:
            raise ValueError(f'invalid K=8 row at offset {offset}')
        rows.append(
            {
                'source_index': int(table['source_index'][offset]),
                'query_id': str(table['query_id'][offset]),
                'query': str(table['query'][offset]),
                'documents': documents,
                'teacher': teacher,
            }
        )
    return rows


def load_model(path: Path, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(
        path,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).to(device)
    return tokenizer, model


def pooled_impacts(
    model: Any,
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
        logits = masked_lm_logits(model(**encoded))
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
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    max_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query_impacts = pooled_impacts(
        model,
        tokenizer,
        [str(row['query']) for row in rows],
        device=device,
        max_length=max_length,
    )
    document_impacts = pooled_impacts(
        model,
        tokenizer,
        [str(text) for row in rows for text in row['documents']],
        device=device,
        max_length=max_length,
    ).reshape(len(rows), 8, -1)
    scores = torch.einsum('bv,bcv->bc', query_impacts, document_impacts)
    return scores.float(), query_impacts.float(), document_impacts.float()


def candidate_kl(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    log_student = torch.log_softmax(student, dim=1)
    teacher_probability = torch.softmax(teacher, dim=1)
    return torch.sum(
        teacher_probability
        * (torch.log(teacher_probability.clamp_min(1.0e-12)) - log_student),
        dim=1,
    ).mean()


def document_flops(
    documents: torch.Tensor,
    *,
    threshold: int,
) -> torch.Tensor:
    weights = torch.abs(documents)
    lengths = torch.count_nonzero(weights, dim=2)
    active = (lengths > threshold).to(weights.dtype).unsqueeze(2)
    means = torch.mean(active * weights, dim=0)
    return torch.square(means).sum()


def flops_weight(
    step: int,
    *,
    target: float,
    ramp_steps: int,
) -> float:
    return target * (min(step, ramp_steps) / ramp_steps) ** 2


@torch.no_grad()
def evaluate(
    model: Any,
    tokenizer: Any,
    *,
    query_texts: Sequence[str],
    document_texts: Sequence[str],
    candidate_offsets: np.ndarray,
    cross_scores: np.ndarray,
    device: torch.device,
    batch_size: int,
    max_length: int,
    score_scale: float,
) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    query_matrix = encode_sparse(
        query_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )
    document_matrix = encode_sparse(
        document_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )
    scores = sparse_candidate_scores(
        query_matrix,
        document_matrix,
        candidate_offsets,
    )
    metrics = scorer_metrics(scores, cross_scores, score_scale=score_scale)
    metrics['cost'] = {
        'queries': sparse_surface_stats(query_matrix),
        'documents': sparse_surface_stats(document_matrix),
    }
    model.train()
    return metrics, scores


def metric_ratio(value: float, baseline: float) -> float:
    if baseline <= 0.0:
        return float(value <= baseline)
    return value / baseline


def checkpoint_gate(
    metrics: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    step: int,
) -> dict[str, Any]:
    baseline_kl = float(baseline['normalized_kl'])
    kl_improvement = (
        baseline_kl - float(metrics['normalized_kl'])
    ) / max(baseline_kl, 1.0e-12)
    cost_ratios = {}
    for surface in ('queries', 'documents'):
        for name in ('mean_nonzero', 'flops', 'max_df_ratio'):
            key = f'{surface}_{name}'
            cost_ratios[key] = metric_ratio(
                float(metrics['cost'][surface][name]),
                float(baseline['cost'][surface][name]),
            )
    return {
        'trained_checkpoint': step > 0,
        'kl_improvement': kl_improvement,
        'kl_pass': kl_improvement >= 0.02,
        'top1_pass': (
            float(metrics['top1_agreement'])
            >= float(baseline['top1_agreement'])
        ),
        'pairwise_pass': (
            float(metrics['pairwise_agreement'])
            >= float(baseline['pairwise_agreement'])
        ),
        'spearman_pass': (
            float(metrics['row_spearman']) > float(baseline['row_spearman'])
        ),
        'cost_ratios': cost_ratios,
        'cost_pass': all(value <= 1.15 for value in cost_ratios.values()),
        'finite_pass': bool(metrics['finite']),
    }


def gate_passes(gate: Mapping[str, Any]) -> bool:
    return all(
        bool(gate[name])
        for name in (
            'trained_checkpoint',
            'kl_pass',
            'top1_pass',
            'pairwise_pass',
            'spearman_pass',
            'cost_pass',
            'finite_pass',
        )
    )


def save_checkpoint(path: Path, model: Any, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(
        {
            'schema': SCHEMA,
            **payload,
            'state_dict': {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
        },
        temporary,
    )
    temporary.replace(path)


def init_clearml(args: argparse.Namespace) -> Any | None:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        task.connect(vars(args))
        return task
    except Exception as exc:  # pragma: no cover - optional service
        log(f'ClearML unavailable: {exc}')
        return None


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        f'# M1690 S2A {payload["branch"]}',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Step | KL | KL gain | Top1 | Pair | Spearman | D nnz | D maxDF | Pass |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for evaluation in payload['evaluations']:
        metrics = evaluation['metrics']
        gate = evaluation['gate']
        lines.append(
            f'| {evaluation["step"]} | {metrics["normalized_kl"]:.6f} | '
            f'{gate["kl_improvement"]:.2%} | '
            f'{metrics["top1_agreement"]:.6f} | '
            f'{metrics["pairwise_agreement"]:.6f} | '
            f'{metrics["row_spearman"]:.6f} | '
            f'{metrics["cost"]["documents"]["mean_nonzero"]:.1f} | '
            f'{metrics["cost"]["documents"]["max_df_ratio"]:.6f} | '
            f'{"yes" if evaluation["pass"] else "no"} |'
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    eval_steps = parse_eval_steps(args.steps)
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.batch_size <= 0:
        raise ValueError('batch size must be positive')
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    task = init_clearml(args)
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    training_rows = load_training_rows(args.data, args.branch)
    validation_rows = load_rows(
        args.validation_data,
        offset=0,
        limit=2048,
        candidate_count=100,
    )
    validation_queries = [row.query for row in validation_rows]
    validation_documents, validation_offsets = unique_documents(validation_rows)
    validation_cross = np.asarray(
        [row.cross_scores for row in validation_rows],
        dtype=np.float32,
    )
    tokenizer, model = load_model(args.model_path, device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    generator = random.Random(args.seed)
    order = list(range(len(training_rows)))
    generator.shuffle(order)
    pointer = 0

    baseline, step_zero_scores = evaluate(
        model,
        tokenizer,
        query_texts=validation_queries,
        document_texts=validation_documents,
        candidate_offsets=validation_offsets,
        cross_scores=validation_cross,
        device=device,
        batch_size=args.validation_batch_size,
        max_length=args.max_seq_length,
        score_scale=args.score_scale,
    )
    step_zero_path = args.output_dir / 'step-zero-scores.npz'
    np.savez_compressed(step_zero_path, student_scores=step_zero_scores)
    evaluations = [
        {
            'step': 0,
            'metrics': baseline,
            'gate': checkpoint_gate(baseline, baseline, step=0),
            'pass': False,
        }
    ]
    selected = None
    log(
        f'branch={args.branch} train_rows={len(training_rows)} '
        f'validation_rows={len(validation_rows)}'
    )

    for step in range(1, args.steps + 1):
        if pointer + args.batch_size > len(order):
            generator.shuffle(order)
            pointer = 0
        batch_indices = order[pointer:pointer + args.batch_size]
        pointer += args.batch_size
        batch = [training_rows[index] for index in batch_indices]
        optimizer.zero_grad(set_to_none=True)
        scores, _queries, documents = batch_scores(
            model,
            tokenizer,
            batch,
            device=device,
            max_length=args.max_seq_length,
        )
        teacher = torch.as_tensor(
            [row['teacher'] for row in batch],
            dtype=torch.float32,
            device=device,
        )
        ranking_loss = candidate_kl(scores, teacher)
        flops = document_flops(documents, threshold=args.flops_threshold)
        weight = flops_weight(
            step,
            target=args.flops_lambda,
            ramp_steps=args.flops_ramp_steps,
        )
        loss = ranking_loss + weight * flops
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        if step % 25 == 0:
            log(
                f'step={step} loss={float(loss.detach()):.6f} '
                f'kl={float(ranking_loss.detach()):.6f} '
                f'flops={float(flops.detach()):.3f} lambda={weight:.8f}'
            )
        if step not in eval_steps:
            continue
        metrics, _scores = evaluate(
            model,
            tokenizer,
            query_texts=validation_queries,
            document_texts=validation_documents,
            candidate_offsets=validation_offsets,
            cross_scores=validation_cross,
            device=device,
            batch_size=args.validation_batch_size,
            max_length=args.max_seq_length,
            score_scale=args.score_scale,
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
            f'eval step={step} kl={metrics["normalized_kl"]:.6f} '
            f'gain={gate["kl_improvement"]:.2%} '
            f'top1={metrics["top1_agreement"]:.6f} '
            f'pair={metrics["pairwise_agreement"]:.6f} '
            f'rho={metrics["row_spearman"]:.6f} pass={passed}'
        )
        if passed and (
            selected is None
            or metrics['normalized_kl'] < selected['metrics']['normalized_kl']
        ):
            selected = evaluation
            save_checkpoint(
                args.output_dir / 'checkpoint-selected.pt',
                model,
                {
                    'branch': args.branch,
                    'step': step,
                    'metrics': metrics,
                },
            )

    decision = 'candidate_branch_pass' if selected else 'branch_stop'
    payload = {
        'schema': SCHEMA,
        'branch': args.branch,
        'decision': decision,
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'validation_data': source_signature(args.validation_data),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'eval_steps': list(eval_steps),
        },
        'step_zero_scores': {
            **source_signature(step_zero_path),
            'array_sha256': hashlib.sha256(
                step_zero_scores.tobytes(order='C')
            ).hexdigest(),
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
            for name in (
                'normalized_kl',
                'top1_agreement',
                'pairwise_agreement',
                'row_spearman',
            ):
                logger.report_scalar(
                    'validation',
                    name,
                    float(evaluation['metrics'][name]),
                    evaluation['step'],
                )
        task.close()
    log(f'decision={decision}')


if __name__ == '__main__':
    main()
