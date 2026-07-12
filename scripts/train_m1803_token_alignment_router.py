#!/usr/bin/env python3
"""Train a frozen-document token-witness query router for M1803."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from audit_m1800_token_routed_payload import (
    TokenPool,
    TokenRoutes,
    build_posting_index,
    dense_control,
    evaluate_policy,
    exact_maxsim_scores,
    load_dense_pool,
    load_positive_indices,
    load_router,
    load_token_pool,
    project_states,
    quantize_dequantize,
    rankings_from_scores,
    route_token_states,
    source_signature,
    validate_inputs,
)


SCHEMA = 'm1803_token_alignment_router_v1'


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    rank: int
    steps: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    margin: float
    lambda_margin: float
    lambda_correction: float
    eval_every: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-dense-cache', type=Path, required=True)
    parser.add_argument('--validation-dense-cache', type=Path, required=True)
    parser.add_argument('--train-token-cache', type=Path, required=True)
    parser.add_argument('--validation-token-cache', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--router-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1803)
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--margin', type=float, default=0.25)
    parser.add_argument('--lambda-margin', type=float, default=0.5)
    parser.add_argument('--lambda-correction', type=float, default=1.0e-3)
    parser.add_argument('--eval-every', type=int, default=50)
    parser.add_argument('--query-batch-size', type=int, default=16)
    parser.add_argument('--document-batch-size', type=int, default=32)
    parser.add_argument('--maxsim-document-batch-size', type=int, default=256)
    parser.add_argument('--clearml-project', default='II42/M1800')
    parser.add_argument('--clearml-task', default='m1803-token-alignment-router')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1803] {message}', flush=True)


def init_clearml(args: argparse.Namespace) -> Any | None:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task
    except Exception as exc:  # pragma: no cover - optional dependency.
        log(f'ClearML unavailable: {exc}')
        return None
    try:
        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        task.connect(vars(args))
        return task
    except Exception as exc:  # pragma: no cover - remote service boundary.
        log(f'ClearML init failed: {exc}')
        return None


class QueryKeyAdapter(nn.Module):
    """Zero-initialized low-rank correction over frozen router logits."""

    def __init__(
        self,
        codebook: torch.Tensor,
        bias: torch.Tensor,
        *,
        logit_scale: float,
        rank: int,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError('rank must be positive')
        normalized = functional.normalize(codebook.detach().float(), dim=-1)
        self.register_buffer('codebook', normalized)
        self.register_buffer('bias', bias.detach().float().clone())
        self.logit_scale = float(logit_scale)
        self.down = nn.Linear(normalized.shape[1], rank, bias=False)
        self.up = nn.Linear(rank, normalized.shape[0], bias=False)
        nn.init.normal_(self.down.weight, std=normalized.shape[1] ** -0.5)
        nn.init.zeros_(self.up.weight)

    def components(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = functional.normalize(states.float(), dim=-1)
        base = self.logit_scale * (normalized @ self.codebook.T) + self.bias
        correction = self.up(functional.gelu(self.down(normalized)))
        return base, correction

    def logits(self, states: torch.Tensor) -> torch.Tensor:
        base, correction = self.components(states)
        return base + correction


def witness_dataset(
    query_states: np.ndarray,
    query_mask: np.ndarray,
    document_states: np.ndarray,
    document_mask: np.ndarray,
    document_routes: TokenRoutes,
    positives: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    states = []
    targets = []
    target_width = document_routes.keys.shape[-1]
    for query_index, document in enumerate(positives):
        valid_query = np.flatnonzero(query_mask[query_index])
        valid_document = np.flatnonzero(document_mask[document])
        document_values = document_states[document, valid_document]
        for token in valid_query.tolist():
            similarities = document_values @ query_states[query_index, token]
            witness = int(valid_document[int(np.argmax(similarities))])
            keys = document_routes.keys[document, witness]
            keys = list(dict.fromkeys(int(key) for key in keys if key >= 0))
            if not keys:
                continue
            padded = np.full((target_width,), -1, dtype=np.int64)
            padded[:len(keys)] = keys
            states.append(query_states[query_index, token])
            targets.append(padded)
    if not states:
        raise ValueError('empty token witness dataset')
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(targets, dtype=np.int64),
    )


def multi_target_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    correction: torch.Tensor,
    *,
    margin: float,
    lambda_margin: float,
    lambda_correction: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = targets >= 0
    safe_targets = targets.clamp_min(0)
    target_logits = logits.gather(1, safe_targets)
    target_logits = target_logits.masked_fill(~valid, -torch.inf)
    target_logsumexp = torch.logsumexp(target_logits, dim=1)
    nll = (torch.logsumexp(logits, dim=1) - target_logsumexp).mean()
    non_target = logits.clone()
    non_target.scatter_(1, safe_targets, -torch.inf)
    target_max = target_logits.max(dim=1).values
    negative_max = non_target.max(dim=1).values
    margin_loss = functional.relu(
        margin - target_max + negative_max
    ).mean()
    correction_loss = correction.square().mean()
    total = (
        nll
        + lambda_margin * margin_loss
        + lambda_correction * correction_loss
    )
    diagnostics = {
        'loss': float(total.detach()),
        'nll': float(nll.detach()),
        'margin': float(margin_loss.detach()),
        'correction': float(correction_loss.detach()),
        'target_logit': float(target_max.mean().detach()),
        'negative_logit': float(negative_max.mean().detach()),
    }
    return total, diagnostics


@torch.no_grad()
def target_metrics(
    model: QueryKeyAdapter,
    states: np.ndarray,
    targets: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, float]:
    ranks = []
    for start in range(0, len(states), batch_size):
        stop = min(start + batch_size, len(states))
        values = torch.from_numpy(states[start:stop]).to(device)
        logits = model.logits(values)
        batch_targets = torch.from_numpy(targets[start:stop]).to(device)
        valid = batch_targets >= 0
        safe = batch_targets.clamp_min(0)
        target_values = logits.gather(1, safe).masked_fill(~valid, -torch.inf)
        best = target_values.max(dim=1).values
        batch_ranks = (logits > best[:, None]).sum(dim=1) + 1
        ranks.extend(int(value) for value in batch_ranks.cpu().tolist())
    return {
        **{
            f'target_recall_at_{depth}': statistics.fmean(
                float(rank <= depth) for rank in ranks
            )
            for depth in (1, 4, 16, 64)
        },
        'target_mrr': statistics.fmean(1.0 / rank for rank in ranks),
        'target_rank_median': float(np.median(ranks)),
        'target_rank_p90': float(np.percentile(ranks, 90)),
    }


@torch.no_grad()
def adapter_routes(
    model: QueryKeyAdapter,
    states: np.ndarray,
    mask: np.ndarray,
    *,
    topk: int,
    device: torch.device,
    batch_size: int,
) -> TokenRoutes:
    keys = np.full((*mask.shape, topk), -1, dtype=np.int32)
    weights = np.zeros((*mask.shape, topk), dtype=np.float32)
    for start in range(0, len(states), batch_size):
        stop = min(start + batch_size, len(states))
        values = torch.from_numpy(states[start:stop]).to(device).float()
        logits = model.logits(values)
        activation = torch.log1p(functional.relu(logits))
        top_weights, top_keys = activation.topk(topk, dim=-1)
        batch_mask = torch.from_numpy(mask[start:stop]).to(device)
        top_keys = top_keys.masked_fill(~batch_mask[..., None], -1)
        top_weights = top_weights.masked_fill(~batch_mask[..., None], 0.0)
        keys[start:stop] = top_keys.cpu().numpy().astype(np.int32)
        weights[start:stop] = top_weights.cpu().numpy().astype(np.float32)
    return TokenRoutes(keys=keys, weights=weights, mask=mask)


def primary_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    matches = [
        row for row in rows
        if row['query_route_topk'] == 4
        and math.isclose(row['read_budget_ratio'], 2.0)
        and not row['weighted']
    ]
    if len(matches) != 1:
        raise ValueError('primary retrieval row missing or ambiguous')
    return matches[0]


@torch.no_grad()
def evaluate_checkpoint(
    model: QueryKeyAdapter,
    validation_tokens: Any,
    validation_witness_states: np.ndarray,
    validation_targets: np.ndarray,
    positives: tuple[int, ...],
    index: Any,
    query_payload: np.ndarray,
    dense: Any,
    dense_scores: np.ndarray,
    maxsim_scores: np.ndarray,
    maxsim_rankings: list[list[int]],
    *,
    device: torch.device,
    query_batch_size: int,
) -> dict[str, Any]:
    routes = adapter_routes(
        model,
        validation_tokens.query_states,
        validation_tokens.query_mask,
        topk=4,
        device=device,
        batch_size=query_batch_size,
    )
    rows = []
    payload_tokens = TokenPool(
        query_states=query_payload,
        query_mask=validation_tokens.query_mask,
        document_states=index.token_states,
        document_mask=validation_tokens.document_mask,
    )
    for query_topk in (1, 2, 4):
        for read_ratio in (1.0, 2.0):
            row = evaluate_policy(
                dense,
                payload_tokens,
                positives,
                routes,
                index,
                index.token_states,
                dense_scores,
                maxsim_scores,
                maxsim_rankings,
                query_route_topk=query_topk,
                read_ratio=read_ratio,
                weighted=False,
                bytes_per_posting=74,
            )
            rows.append(row)
    return {
        'targets': target_metrics(
            model,
            validation_witness_states,
            validation_targets,
            device=device,
        ),
        'rows': rows,
        'primary': primary_row(rows),
    }


def checkpoint_gate(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> tuple[bool, dict[str, float]]:
    current = candidate['primary']
    initial = baseline['primary']
    deltas = {
        'target_recall_at_4': (
            candidate['targets']['target_recall_at_4']
            - baseline['targets']['target_recall_at_4']
        ),
        'positive_mrr_at_100': (
            current['positive']['positive_mrr_at_100']
            - initial['positive']['positive_mrr_at_100']
        ),
        'candidate_upper_o100': (
            current['maxsim_candidate_upper']['overlap_at_100']
            - initial['maxsim_candidate_upper']['overlap_at_100']
        ),
        'direct_o100': (
            current['direct_vs_maxsim']['overlap_at_100']
            - initial['direct_vs_maxsim']['overlap_at_100']
        ),
    }
    passed = (
        deltas['target_recall_at_4'] >= 0.05
        and deltas['positive_mrr_at_100'] >= 0.03
        and deltas['candidate_upper_o100'] >= 0.05
        and deltas['direct_o100'] >= 0.0
        and current['maxsim_gain_retention_at_100'] >= 0.75
        and current['document_equivalent_reads'] <= 2.0
    )
    return passed, deltas


def save_checkpoint(
    path: Path,
    model: QueryKeyAdapter,
    *,
    step: int,
    config: TrainConfig,
    evaluation: dict[str, Any],
) -> None:
    torch.save(
        {
            'schema': SCHEMA,
            'step': step,
            'config': asdict(config),
            'model': model.state_dict(),
            'evaluation': evaluation,
        },
        path,
    )


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1803 Frozen Token-Alignment Router Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Step | Target R@4 | Positive MRR | MaxSim upper O@100 | '
        'Direct O@100 | Retention | Reads | Eligible |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in summary['evaluations']:
        evaluation = row['evaluation']
        primary = evaluation['primary']
        lines.append(
            f"| {row['step']} | "
            f"{evaluation['targets']['target_recall_at_4']:.6f} | "
            f"{primary['positive']['positive_mrr_at_100']:.6f} | "
            f"{primary['maxsim_candidate_upper']['overlap_at_100']:.6f} | "
            f"{primary['direct_vs_maxsim']['overlap_at_100']:.6f} | "
            f"{primary['maxsim_gain_retention_at_100']:.6f} | "
            f"{primary['document_equivalent_reads']:.6f}x | "
            f"{str(row['eligible']).lower()} |"
        )
    lines.extend(
        [
            '',
            f"Selected step: `{summary['selected_step']}`.",
            '',
            'No qrels or dataset-specific checkpoint selection was used.',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device(
        args.device if args.device != 'cuda' or torch.cuda.is_available()
        else 'cpu'
    )
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    config = TrainConfig(
        seed=args.seed,
        rank=args.rank,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        margin=args.margin,
        lambda_margin=args.lambda_margin,
        lambda_correction=args.lambda_correction,
        eval_every=args.eval_every,
    )
    train_dense = load_dense_pool(args.train_dense_cache)
    validation_dense = load_dense_pool(args.validation_dense_cache)
    train_tokens = load_token_pool(args.train_token_cache)
    validation_tokens = load_token_pool(args.validation_token_cache)
    validate_inputs(train_dense, train_tokens)
    validate_inputs(validation_dense, validation_tokens)
    train_positives = load_positive_indices(
        args.train_data,
        limit=len(train_dense.queries),
        documents_per_row=args.documents_per_row,
        expected_documents=len(train_dense.documents),
    )
    validation_positives = load_positive_indices(
        args.validation_data,
        limit=len(validation_dense.queries),
        documents_per_row=args.documents_per_row,
        expected_documents=len(validation_dense.documents),
    )
    router = load_router(args.router_checkpoint, device)
    train_document_routes = route_token_states(
        router,
        train_tokens.document_states,
        train_tokens.document_mask,
        topk=2,
        device=device,
        batch_size=args.document_batch_size,
    )
    validation_document_routes = route_token_states(
        router,
        validation_tokens.document_states,
        validation_tokens.document_mask,
        topk=2,
        device=device,
        batch_size=args.document_batch_size,
    )
    train_states, train_targets = witness_dataset(
        train_tokens.query_states,
        train_tokens.query_mask,
        train_tokens.document_states,
        train_tokens.document_mask,
        train_document_routes,
        train_positives,
    )
    validation_states, validation_targets = witness_dataset(
        validation_tokens.query_states,
        validation_tokens.query_mask,
        validation_tokens.document_states,
        validation_tokens.document_mask,
        validation_document_routes,
        validation_positives,
    )
    model = QueryKeyAdapter(
        router.codebook,
        router.bias,
        logit_scale=router.logit_scale,
        rank=args.rank,
    ).to(device)
    validation_query_payload = project_states(
        validation_tokens.query_states,
        output_dimension=64,
        seed=1800,
    )
    validation_document_payload = project_states(
        validation_tokens.document_states,
        output_dimension=64,
        seed=1800,
    )
    validation_query_payload, _query_bytes = quantize_dequantize(
        validation_query_payload
    )
    validation_document_payload, _document_bytes = quantize_dequantize(
        validation_document_payload
    )
    index = build_posting_index(
        validation_document_payload,
        validation_document_routes,
        route_topk=2,
    )
    dense_scores, _dense_rankings = dense_control(validation_dense)
    full_query = project_states(
        validation_tokens.query_states,
        output_dimension=validation_tokens.query_states.shape[-1],
        seed=1800,
    )
    full_document = project_states(
        validation_tokens.document_states,
        output_dimension=validation_tokens.document_states.shape[-1],
        seed=1800,
    )
    maxsim_scores = exact_maxsim_scores(
        full_query,
        validation_tokens.query_mask,
        full_document,
        validation_tokens.document_mask,
        device=device,
        document_batch_size=args.maxsim_document_batch_size,
    )
    maxsim_rankings = rankings_from_scores(maxsim_scores)
    baseline = evaluate_checkpoint(
        model,
        validation_tokens,
        validation_states,
        validation_targets,
        validation_positives,
        index,
        validation_query_payload,
        validation_dense,
        dense_scores,
        maxsim_scores,
        maxsim_rankings,
        device=device,
        query_batch_size=args.query_batch_size,
    )
    save_checkpoint(
        args.output_dir / 'checkpoint-initial.pt',
        model,
        step=0,
        config=config,
        evaluation=baseline,
    )
    evaluations = [
        {
            'step': 0,
            'eligible': False,
            'deltas': {},
            'evaluation': baseline,
        }
    ]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    clearml = init_clearml(args)
    best_step = 0
    best_score = -float('inf')
    metrics_path = args.output_dir / 'metrics.jsonl'
    for step in range(1, config.steps + 1):
        indices = rng.integers(0, len(train_states), size=config.batch_size)
        states = torch.from_numpy(train_states[indices]).to(device)
        targets = torch.from_numpy(train_targets[indices]).to(device)
        _base, correction = model.components(states)
        logits = model.logits(states)
        loss, diagnostics = multi_target_loss(
            logits,
            targets,
            correction,
            margin=config.margin,
            lambda_margin=config.lambda_margin,
            lambda_correction=config.lambda_correction,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if clearml is not None:
            logger = clearml.get_logger()
            for name, value in diagnostics.items():
                logger.report_scalar('train', name, value, step)
        if step % config.eval_every != 0 and step != config.steps:
            continue
        evaluation = evaluate_checkpoint(
            model,
            validation_tokens,
            validation_states,
            validation_targets,
            validation_positives,
            index,
            validation_query_payload,
            validation_dense,
            dense_scores,
            maxsim_scores,
            maxsim_rankings,
            device=device,
            query_batch_size=args.query_batch_size,
        )
        eligible, deltas = checkpoint_gate(evaluation, baseline)
        row = {
            'step': step,
            'eligible': eligible,
            'deltas': deltas,
            'diagnostics': diagnostics,
            'evaluation': evaluation,
        }
        evaluations.append(row)
        with metrics_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
        normalized = min(
            deltas['target_recall_at_4'] / 0.05,
            deltas['positive_mrr_at_100'] / 0.03,
            deltas['candidate_upper_o100'] / 0.05,
        )
        if eligible and normalized > best_score:
            best_score = normalized
            best_step = step
            save_checkpoint(
                args.output_dir / 'checkpoint-selected.pt',
                model,
                step=step,
                config=config,
                evaluation=evaluation,
            )
        log(
            f'step={step} loss={diagnostics["loss"]:.6f} '
            f'eligible={eligible} target_r4='
            f'{evaluation["targets"]["target_recall_at_4"]:.6f}'
        )
    save_checkpoint(
        args.output_dir / 'checkpoint-final.pt',
        model,
        step=config.steps,
        config=config,
        evaluation=evaluations[-1]['evaluation'],
    )
    decision = (
        'promote_token_alignment_canary'
        if best_step > 0
        else 'stop_token_alignment_training'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'selected_step': best_step,
        'config': asdict(config),
        'inputs': {
            'train_dense_cache': source_signature(args.train_dense_cache),
            'validation_dense_cache': source_signature(
                args.validation_dense_cache
            ),
            'train_token_cache': source_signature(args.train_token_cache),
            'validation_token_cache': source_signature(
                args.validation_token_cache
            ),
            'train_data': source_signature(args.train_data),
            'validation_data': source_signature(args.validation_data),
            'router_checkpoint': source_signature(args.router_checkpoint),
        },
        'counts': {
            'train_witness_tokens': len(train_states),
            'validation_witness_tokens': len(validation_states),
        },
        'evaluations': evaluations,
        'elapsed_seconds': time.monotonic() - started,
        'clearml_task_id': clearml.id if clearml is not None else None,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    log(f'decision={decision} selected_step={best_step}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
