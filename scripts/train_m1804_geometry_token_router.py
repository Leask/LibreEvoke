#!/usr/bin/env python3
"""Train the geometry-constrained M1804 query-token router."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from audit_m1800_token_routed_payload import (
    build_posting_index,
    dense_control,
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
from train_m1803_token_alignment_router import (
    checkpoint_gate,
    evaluate_checkpoint,
    init_clearml,
    target_metrics,
    witness_dataset,
)


SCHEMA = 'm1804_geometry_token_router_v1'


@dataclass(frozen=True)
class Config:
    seed: int
    rank: int
    steps: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    margin: float
    lambda_kl: float
    lambda_delta: float
    hard_keys: int
    anchor_keys: int
    milestones: tuple[int, ...]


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
    parser.add_argument('--seed', type=int, default=1804)
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--margin', type=float, default=0.10)
    parser.add_argument('--lambda-kl', type=float, default=0.10)
    parser.add_argument('--lambda-delta', type=float, default=1.0)
    parser.add_argument('--hard-keys', type=int, default=16)
    parser.add_argument('--anchor-keys', type=int, default=64)
    parser.add_argument('--milestones', default='1,2,4,8,16,32,64,128')
    parser.add_argument('--query-batch-size', type=int, default=16)
    parser.add_argument('--document-batch-size', type=int, default=32)
    parser.add_argument('--maxsim-document-batch-size', type=int, default=256)
    parser.add_argument('--clearml-project', default='II42/M1800')
    parser.add_argument('--clearml-task', default='m1804-geometry-token-router')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1804] {message}', flush=True)


def parse_milestones(raw: str, steps: int) -> tuple[int, ...]:
    values = tuple(
        int(value.strip()) for value in raw.split(',') if value.strip()
    )
    if not values or any(value <= 0 or value > steps for value in values):
        raise ValueError('milestones must be in [1, steps]')
    if steps not in values:
        values = (*values, steps)
    return tuple(sorted(set(values)))


class HiddenQueryAdapter(nn.Module):
    """Identity-initialized hidden residual before a frozen codebook."""

    def __init__(
        self,
        codebook: torch.Tensor,
        bias: torch.Tensor,
        *,
        logit_scale: float,
        rank: int,
    ) -> None:
        super().__init__()
        normalized = functional.normalize(codebook.detach().float(), dim=-1)
        self.register_buffer('codebook', normalized)
        self.register_buffer('bias', bias.detach().float().clone())
        self.logit_scale = float(logit_scale)
        self.down = nn.Linear(normalized.shape[1], rank, bias=False)
        self.up = nn.Linear(rank, normalized.shape[1], bias=False)
        nn.init.normal_(self.down.weight, std=normalized.shape[1] ** -0.5)
        nn.init.zeros_(self.up.weight)

    def components(
        self,
        states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        original = functional.normalize(states.float(), dim=-1)
        delta = self.up(functional.gelu(self.down(original)))
        adapted = functional.normalize(original + delta, dim=-1)
        base = self.logit_scale * (original @ self.codebook.T) + self.bias
        logits = self.logit_scale * (adapted @ self.codebook.T) + self.bias
        return base, logits, delta

    def logits(self, states: torch.Tensor) -> torch.Tensor:
        _base, logits, _delta = self.components(states)
        return logits


def local_geometry_loss(
    base: torch.Tensor,
    logits: torch.Tensor,
    targets: torch.Tensor,
    delta: torch.Tensor,
    *,
    margin: float,
    lambda_kl: float,
    lambda_delta: float,
    hard_keys: int,
    anchor_keys: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = targets >= 0
    safe = targets.clamp_min(0)
    target_logits = logits.gather(1, safe).masked_fill(~valid, -torch.inf)
    target_max = target_logits.max(dim=1).values
    hard_indices = base.topk(hard_keys, dim=1).indices
    hard_logits = logits.gather(1, hard_indices)
    target_match = (hard_indices[:, :, None] == safe[:, None, :]) & (
        valid[:, None, :]
    )
    hard_logits = hard_logits.masked_fill(target_match.any(dim=-1), -torch.inf)
    hard_max = hard_logits.max(dim=1).values
    pairwise = functional.softplus(
        margin - target_max + hard_max
    ).mean()
    anchor_indices = base.topk(anchor_keys, dim=1).indices
    base_anchor = base.gather(1, anchor_indices)
    logits_anchor = logits.gather(1, anchor_indices)
    base_probability = functional.softmax(base_anchor, dim=1)
    anchor_kl = functional.kl_div(
        functional.log_softmax(logits_anchor, dim=1),
        base_probability,
        reduction='batchmean',
    )
    delta_loss = delta.square().mean()
    total = pairwise + lambda_kl * anchor_kl + lambda_delta * delta_loss
    diagnostics = {
        'loss': float(total.detach()),
        'pairwise': float(pairwise.detach()),
        'anchor_kl': float(anchor_kl.detach()),
        'delta': float(delta_loss.detach()),
        'target_logit': float(target_max.mean().detach()),
        'hard_logit': float(hard_max.mean().detach()),
    }
    return total, diagnostics


def save_geometry_checkpoint(
    path: Path,
    model: HiddenQueryAdapter,
    *,
    step: int,
    config: Config,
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
        '# M1804 Geometry-Constrained Token Router Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Step | Train R@4 | Validation R@4 | Positive MRR | Upper O@100 | '
        'Direct O@100 | Retention | Eligible |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in summary['evaluations']:
        evaluation = row['evaluation']
        primary = evaluation['primary']
        lines.append(
            f"| {row['step']} | {row['train_targets']['target_recall_at_4']:.6f} | "
            f"{evaluation['targets']['target_recall_at_4']:.6f} | "
            f"{primary['positive']['positive_mrr_at_100']:.6f} | "
            f"{primary['maxsim_candidate_upper']['overlap_at_100']:.6f} | "
            f"{primary['direct_vs_maxsim']['overlap_at_100']:.6f} | "
            f"{primary['maxsim_gain_retention_at_100']:.6f} | "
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
    milestones = parse_milestones(args.milestones, args.steps)
    config = Config(
        seed=args.seed,
        rank=args.rank,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        margin=args.margin,
        lambda_kl=args.lambda_kl,
        lambda_delta=args.lambda_delta,
        hard_keys=args.hard_keys,
        anchor_keys=args.anchor_keys,
        milestones=milestones,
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
    model = HiddenQueryAdapter(
        router.codebook,
        router.bias,
        logit_scale=router.logit_scale,
        rank=args.rank,
    ).to(device)
    query_payload = project_states(
        validation_tokens.query_states,
        output_dimension=64,
        seed=1800,
    )
    document_payload = project_states(
        validation_tokens.document_states,
        output_dimension=64,
        seed=1800,
    )
    query_payload, _query_bytes = quantize_dequantize(query_payload)
    document_payload, _document_bytes = quantize_dequantize(document_payload)
    index = build_posting_index(
        document_payload,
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
        query_payload,
        validation_dense,
        dense_scores,
        maxsim_scores,
        maxsim_rankings,
        device=device,
        query_batch_size=args.query_batch_size,
    )
    baseline_train = target_metrics(
        model,
        train_states,
        train_targets,
        device=device,
    )
    save_geometry_checkpoint(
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
            'train_targets': baseline_train,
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
    milestone_set = set(milestones)
    diagnostics: dict[str, float] = {}
    for step in range(1, config.steps + 1):
        indices = rng.integers(0, len(train_states), size=config.batch_size)
        states = torch.from_numpy(train_states[indices]).to(device)
        targets = torch.from_numpy(train_targets[indices]).to(device)
        base, logits, delta = model.components(states)
        loss, diagnostics = local_geometry_loss(
            base,
            logits,
            targets,
            delta,
            margin=config.margin,
            lambda_kl=config.lambda_kl,
            lambda_delta=config.lambda_delta,
            hard_keys=config.hard_keys,
            anchor_keys=config.anchor_keys,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if clearml is not None:
            logger = clearml.get_logger()
            for name, value in diagnostics.items():
                logger.report_scalar('train', name, value, step)
        if step not in milestone_set:
            continue
        evaluation = evaluate_checkpoint(
            model,
            validation_tokens,
            validation_states,
            validation_targets,
            validation_positives,
            index,
            query_payload,
            validation_dense,
            dense_scores,
            maxsim_scores,
            maxsim_rankings,
            device=device,
            query_batch_size=args.query_batch_size,
        )
        train_target = target_metrics(
            model,
            train_states,
            train_targets,
            device=device,
        )
        eligible, deltas = checkpoint_gate(evaluation, baseline)
        row = {
            'step': step,
            'eligible': eligible,
            'deltas': deltas,
            'diagnostics': diagnostics,
            'train_targets': train_target,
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
            save_geometry_checkpoint(
                args.output_dir / 'checkpoint-selected.pt',
                model,
                step=step,
                config=config,
                evaluation=evaluation,
            )
        log(
            f'step={step} loss={diagnostics["loss"]:.6f} '
            f'train_r4={train_target["target_recall_at_4"]:.6f} '
            f'validation_r4='
            f'{evaluation["targets"]["target_recall_at_4"]:.6f} '
            f'eligible={eligible}'
        )
    save_geometry_checkpoint(
        args.output_dir / 'checkpoint-final.pt',
        model,
        step=config.steps,
        config=config,
        evaluation=evaluations[-1]['evaluation'],
    )
    decision = (
        'promote_geometry_token_canary'
        if best_step > 0
        else 'stop_raw_bge_token_router_family'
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
