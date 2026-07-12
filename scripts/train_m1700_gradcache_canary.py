#!/usr/bin/env python3
"""Run the fixed exact-GradCache M1700 broad-pair mechanism canary."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from audit_m1700_positive_pair_memory import gradients_finite
from train_m1690_paired_sparse_kd import (
    load_model,
    pooled_impacts,
    set_seed,
    source_signature,
)


SCHEMA = 'm1700_gradcache_canary_v1'


@dataclass(frozen=True)
class RNGState:
    cpu: torch.Tensor
    cuda: torch.Tensor | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--effective-batch-size', type=int, default=2048)
    parser.add_argument('--microbatch-size', type=int, default=32)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--document-max-length', type=int, default=192)
    parser.add_argument('--learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--max-reserved-ratio', type=float, default=0.85)
    parser.add_argument('--seed', type=int, default=1700)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1700')
    parser.add_argument(
        '--clearml-task',
        default='m1700-s1-exact-gradcache-canary',
    )
    return parser.parse_args()


def capture_rng_state(device: torch.device) -> RNGState:
    return RNGState(
        cpu=torch.get_rng_state().clone(),
        cuda=(
            torch.cuda.get_rng_state(device).clone()
            if device.type == 'cuda' else None
        ),
    )


def restore_rng_state(state: RNGState, device: torch.device) -> None:
    torch.set_rng_state(state.cpu)
    if device.type == 'cuda':
        if state.cuda is None:
            raise ValueError('missing CUDA RNG state')
        torch.cuda.set_rng_state(state.cuda, device)


def positive_infonce(
    queries: torch.Tensor,
    documents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if queries.shape != documents.shape or queries.ndim != 2:
        raise ValueError('query/document matrices must have equal 2D shape')
    scores = queries @ documents.T
    labels = torch.arange(scores.shape[0], device=scores.device)
    return torch.nn.functional.cross_entropy(scores, labels), scores


def representation_gradients(
    queries: torch.Tensor,
    documents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    query_leaf = queries.detach().requires_grad_(True)
    document_leaf = documents.detach().requires_grad_(True)
    loss, scores = positive_infonce(query_leaf, document_leaf)
    query_gradient, document_gradient = torch.autograd.grad(
        loss,
        (query_leaf, document_leaf),
    )
    return (
        loss.detach(),
        scores.detach(),
        query_gradient.detach(),
        document_gradient.detach(),
    )


@torch.no_grad()
def cached_representations(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
    max_length: int,
    microbatch_size: int,
) -> tuple[torch.Tensor, list[RNGState]]:
    representations = []
    states = []
    for offset in range(0, len(texts), microbatch_size):
        states.append(capture_rng_state(device))
        representations.append(
            pooled_impacts(
                model,
                tokenizer,
                texts[offset:offset + microbatch_size],
                device=device,
                max_length=max_length,
            ).float()
        )
    return torch.cat(representations), states


def replay_representation_gradients(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    gradients: torch.Tensor,
    states: Sequence[RNGState],
    *,
    device: torch.device,
    max_length: int,
    microbatch_size: int,
) -> None:
    if len(states) != (len(texts) + microbatch_size - 1) // microbatch_size:
        raise ValueError('RNG-state count does not match microbatches')
    for index, offset in enumerate(range(0, len(texts), microbatch_size)):
        restore_rng_state(states[index], device)
        representation = pooled_impacts(
            model,
            tokenizer,
            texts[offset:offset + microbatch_size],
            device=device,
            max_length=max_length,
        ).float()
        torch.autograd.backward(
            representation,
            gradients[offset:offset + representation.shape[0]],
        )


def load_rows(path: Path, count: int) -> list[dict[str, str]]:
    import pyarrow.parquet as parquet

    table = parquet.read_table(
        path,
        columns=['query', 'positive_text'],
    ).slice(0, count)
    rows = table.to_pylist()
    if len(rows) != count:
        raise ValueError(f'expected {count} rows, found {len(rows)}')
    return [
        {
            'query': str(row['query']),
            'positive_text': str(row['positive_text']),
        }
        for row in rows
    ]


def maybe_start_clearml(args: argparse.Namespace) -> Any | None:
    try:
        from clearml import Task
    except ImportError:
        print('[m1700-gradcache] ClearML package unavailable', flush=True)
        return None
    try:
        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
    except Exception as error:
        print(
            '[m1700-gradcache] ClearML unavailable: '
            f'{type(error).__name__}: {error}',
            flush=True,
        )
        return None
    task.connect(vars(args))
    return task


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1700 Exact-GradCache Mechanism Canary',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        f"- effective batch: `{payload['config']['effective_batch_size']}`",
        f"- microbatch: `{payload['config']['microbatch_size']}`",
        f"- updates: `{payload['config']['steps']}`",
        f"- peak reserved ratio: `{payload['memory']['reserved_ratio']:.2%}`",
        f"- finite gradients: `{payload['gate']['finite_gradients']}`",
        '',
        '| Update | InfoNCE | Positive top1 | Gradient norm |',
        '| ---: | ---: | ---: | ---: |',
    ]
    for metric in payload['updates']:
        lines.append(
            f"| {metric['step']} | {metric['infonce']:.6f} | "
            f"{metric['positive_top1']:.6f} | "
            f"{metric['gradient_norm']:.6f} |"
        )
    lines.append('')
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if (
        args.steps != 4
        or args.effective_batch_size != 2048
        or args.microbatch_size != 32
    ):
        raise ValueError('M1700 GradCache canary is locked to 4x2048/32')
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    rows = load_rows(args.data, args.steps * args.effective_batch_size)
    tokenizer, model = load_model(args.model_path, device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    task = maybe_start_clearml(args)
    logger = task.get_logger() if task is not None else None
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    updates = []
    all_finite = True
    for step in range(1, args.steps + 1):
        start = (step - 1) * args.effective_batch_size
        batch = rows[start:start + args.effective_batch_size]
        queries = [row['query'] for row in batch]
        documents = [row['positive_text'] for row in batch]
        optimizer.zero_grad(set_to_none=True)
        query_rep, query_states = cached_representations(
            model,
            tokenizer,
            queries,
            device=device,
            max_length=args.query_max_length,
            microbatch_size=args.microbatch_size,
        )
        document_rep, document_states = cached_representations(
            model,
            tokenizer,
            documents,
            device=device,
            max_length=args.document_max_length,
            microbatch_size=args.microbatch_size,
        )
        loss, scores, query_gradient, document_gradient = (
            representation_gradients(query_rep, document_rep)
        )
        labels = torch.arange(args.effective_batch_size, device=device)
        positive_top1 = float(
            (scores.argmax(dim=1) == labels).float().mean()
        )
        del query_rep, document_rep, scores
        replay_representation_gradients(
            model,
            tokenizer,
            queries,
            query_gradient,
            query_states,
            device=device,
            max_length=args.query_max_length,
            microbatch_size=args.microbatch_size,
        )
        replay_representation_gradients(
            model,
            tokenizer,
            documents,
            document_gradient,
            document_states,
            device=device,
            max_length=args.document_max_length,
            microbatch_size=args.microbatch_size,
        )
        finite = gradients_finite(model)
        all_finite = all_finite and finite and bool(torch.isfinite(loss))
        gradient_norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.max_grad_norm,
            )
        )
        optimizer.step()
        update = {
            'step': step,
            'infonce': float(loss),
            'positive_top1': positive_top1,
            'gradient_norm': gradient_norm,
            'finite_gradients': finite,
        }
        updates.append(update)
        if logger is not None:
            for name in ('infonce', 'positive_top1', 'gradient_norm'):
                logger.report_scalar(
                    'train',
                    name,
                    value=update[name],
                    iteration=step,
                )
        print(
            f"[m1700-gradcache] step={step} "
            f"loss={update['infonce']:.6f} "
            f"top1={positive_top1:.6f} grad={gradient_norm:.6f}",
            flush=True,
        )
        del query_gradient, document_gradient
    checkpoint = args.output_dir / 'checkpoint-step4'
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    if device.type == 'cuda':
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        total_bytes = torch.cuda.get_device_properties(device).total_memory
    else:
        peak_allocated = 0
        peak_reserved = 0
        total_bytes = 1
    reserved_ratio = peak_reserved / max(total_bytes, 1)
    gate = {
        'finite_gradients': all_finite,
        'memory_pass': reserved_ratio < args.max_reserved_ratio,
        'pass': all_finite and reserved_ratio < args.max_reserved_ratio,
    }
    payload = {
        'schema': SCHEMA,
        'decision': (
            'authorize_s1_gradcache_short_run'
            if gate['pass'] else 'stop_gradcache_route'
        ),
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'device_resolved': str(device),
        },
        'updates': updates,
        'memory': {
            'peak_allocated_bytes': peak_allocated,
            'peak_reserved_bytes': peak_reserved,
            'total_bytes': total_bytes,
            'reserved_ratio': reserved_ratio,
        },
        'gate': gate,
        'checkpoint': str(checkpoint.resolve()),
        'clearml_task_id': task.id if task is not None else None,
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
        task.upload_artifact('m1700_gradcache_summary', payload)
        task.close()
    print(payload['decision'])


if __name__ == '__main__':
    main()
