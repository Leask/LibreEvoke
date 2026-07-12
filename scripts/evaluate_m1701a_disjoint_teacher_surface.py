#!/usr/bin/env python3
"""Evaluate M1701A on a disjoint RankT5 candidate surface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from audit_m1700_signal_observability import encode
from audit_m1701_objective_gradients import (
    listwise_kl,
    verify_teacher_summary,
)
from train_m1690_paired_sparse_kd import (
    load_model,
    source_signature,
)
from train_m1701a_projected_gradcache_canary import (
    load_training_rows,
    verify_gradient_audit,
)


SCHEMA = 'm1701a_disjoint_teacher_surface_v1'
COST_METRICS = ('mean_nonzero', 'p95_nonzero', 'max_df_ratio', 'flops')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-data', type=Path, required=True)
    parser.add_argument('--teacher-summary', type=Path, required=True)
    parser.add_argument('--gradient-audit', type=Path, required=True)
    parser.add_argument('--training-summary', type=Path, required=True)
    parser.add_argument('--root-model', type=Path, required=True)
    parser.add_argument('--candidate-model', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--offset', type=int, default=160)
    parser.add_argument('--rows', type=int, default=512)
    parser.add_argument('--candidates', type=int, default=16)
    parser.add_argument('--row-batch-size', type=int, default=16)
    parser.add_argument('--encode-batch-size', type=int, default=32)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--document-max-length', type=int, default=192)
    parser.add_argument('--teacher-temperature', type=float, default=0.3)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


class CostAccumulator:
    def __init__(self) -> None:
        self.count = 0
        self.absolute_sum: torch.Tensor | None = None
        self.active_count: torch.Tensor | None = None
        self.nonzero: list[torch.Tensor] = []

    def update(self, representations: torch.Tensor) -> None:
        values = representations.detach().float().cpu()
        absolute = values.abs()
        active = values != 0.0
        if self.absolute_sum is None:
            self.absolute_sum = torch.zeros(
                values.shape[1],
                dtype=torch.float64,
            )
            self.active_count = torch.zeros(
                values.shape[1],
                dtype=torch.int64,
            )
        assert self.active_count is not None
        self.absolute_sum += absolute.sum(dim=0).double()
        self.active_count += active.sum(dim=0)
        self.nonzero.append(active.sum(dim=1).to(torch.float32))
        self.count += values.shape[0]

    def finalize(self) -> dict[str, float]:
        if self.absolute_sum is None or self.active_count is None:
            raise ValueError('cost accumulator is empty')
        nonzero = torch.cat(self.nonzero)
        return {
            'mean_nonzero': float(nonzero.mean()),
            'p95_nonzero': float(torch.quantile(nonzero, 0.95)),
            'max_df_ratio': float(self.active_count.max() / self.count),
            'flops': float(torch.square(self.absolute_sum / self.count).sum()),
        }


@torch.inference_mode()
def evaluate_model(
    model_path: Path,
    rows: list[dict[str, Any]],
    *,
    student_temperature: float,
    teacher_temperature: float,
    device: torch.device,
    row_batch_size: int,
    encode_batch_size: int,
    query_max_length: int,
    document_max_length: int,
) -> dict[str, Any]:
    tokenizer, model = load_model(model_path, device)
    model.eval()
    losses = []
    ranks = []
    pairwise = []
    query_cost = CostAccumulator()
    document_cost = CostAccumulator()
    for offset in range(0, len(rows), row_batch_size):
        batch = rows[offset:offset + row_batch_size]
        queries = encode(
            model,
            tokenizer,
            [str(row['query']) for row in batch],
            device=device,
            max_length=query_max_length,
            batch_size=encode_batch_size,
        )
        document_texts = [
            str(text)
            for row in batch
            for text in row['candidate_texts']
        ]
        flat_documents = encode(
            model,
            tokenizer,
            document_texts,
            device=device,
            max_length=document_max_length,
            batch_size=encode_batch_size,
        )
        documents = flat_documents.reshape(len(batch), 16, -1)
        teacher_scores = torch.tensor(
            [row['teacher_scores'] for row in batch],
            dtype=torch.float32,
            device=device,
        )
        scores = torch.einsum('bd,bld->bl', queries, documents)
        loss = listwise_kl(
            queries,
            documents,
            teacher_scores,
            student_temperature=student_temperature,
            teacher_temperature=teacher_temperature,
        )
        losses.append(float(loss) * len(batch))
        order = torch.argsort(scores, dim=1, descending=True)
        batch_ranks = torch.argmax((order == 0).to(torch.int64), dim=1) + 1
        ranks.append(batch_ranks.float().cpu())
        pairwise.append((scores[:, :1] > scores[:, 1:]).float().cpu())
        query_cost.update(queries)
        document_cost.update(flat_documents)
        del queries, flat_documents, documents, teacher_scores, scores
    combined_ranks = torch.cat(ranks)
    combined_pairwise = torch.cat(pairwise).flatten()
    return {
        'listwise_kl': sum(losses) / len(rows),
        'positive_top1': float((combined_ranks == 1).float().mean()),
        'positive_mrr': float(torch.reciprocal(combined_ranks).mean()),
        'pairwise_accuracy': float(combined_pairwise.mean()),
        'cost': {
            'queries': query_cost.finalize(),
            'documents': document_cost.finalize(),
        },
    }


def safe_ratio(value: float, root: float) -> float:
    if root <= 0.0:
        return 1.0 if value <= root else float('inf')
    return value / root


def compare(
    root: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    deltas = {
        name: float(candidate[name]) - float(root[name])
        for name in (
            'listwise_kl',
            'positive_top1',
            'positive_mrr',
            'pairwise_accuracy',
        )
    }
    cost_ratios = {
        surface: {
            name: safe_ratio(
                float(candidate['cost'][surface][name]),
                float(root['cost'][surface][name]),
            )
            for name in COST_METRICS
        }
        for surface in ('queries', 'documents')
    }
    maximum_cost_ratio = max(
        value
        for surface in cost_ratios.values()
        for value in surface.values()
    )
    checks = {
        'listwise_kl_improves': deltas['listwise_kl'] < 0.0,
        'positive_mrr_improves': deltas['positive_mrr'] > 0.0,
        'positive_top1_floor': deltas['positive_top1'] >= -0.001,
        'pairwise_floor': deltas['pairwise_accuracy'] >= -0.001,
        'cost_floor': maximum_cost_ratio <= 1.15,
    }
    return {
        'pass': all(checks.values()),
        'checks': checks,
        'deltas': deltas,
        'cost_ratios': cost_ratios,
        'maximum_cost_ratio': maximum_cost_ratio,
    }


def render(payload: Mapping[str, Any]) -> str:
    root = payload['root']
    candidate = payload['candidate']
    delta = payload['gate']['deltas']
    lines = [
        '# M1701A Disjoint Teacher Surface',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Metric | Root | Candidate | Delta |',
        '| --- | ---: | ---: | ---: |',
    ]
    for name in (
        'listwise_kl',
        'positive_top1',
        'positive_mrr',
        'pairwise_accuracy',
    ):
        lines.append(
            f"| {name} | {root[name]:.6f} | {candidate[name]:.6f} | "
            f"{delta[name]:+.6f} |"
        )
    lines.extend(
        [
            '',
            f"Maximum cost ratio: "
            f"`{payload['gate']['maximum_cost_ratio']:.6f}`",
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    locked = (
        args.offset == 160
        and args.rows == 512
        and args.candidates == 16
        and args.row_batch_size == 16
        and args.teacher_temperature == 0.3
    )
    if not locked:
        raise ValueError('M1701A disjoint evaluation arguments are locked')
    teacher_summary = verify_teacher_summary(args.teacher_summary)
    gradient_audit, student_temperature = verify_gradient_audit(
        args.gradient_audit
    )
    training = json.loads(args.training_summary.read_text(encoding='utf-8'))
    if training.get('schema') != 'm1701a_projected_gradcache_canary_v1':
        raise ValueError('unexpected M1701A training schema')
    if not bool(training.get('gate', {}).get('pass')):
        raise ValueError('M1701A training canary did not pass')
    rows = load_training_rows(
        args.teacher_data,
        offset=args.offset,
        count=args.rows,
        candidates=args.candidates,
    )
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    root = evaluate_model(
        args.root_model,
        rows,
        student_temperature=student_temperature,
        teacher_temperature=args.teacher_temperature,
        device=device,
        row_batch_size=args.row_batch_size,
        encode_batch_size=args.encode_batch_size,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
    )
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    candidate = evaluate_model(
        args.candidate_model,
        rows,
        student_temperature=student_temperature,
        teacher_temperature=args.teacher_temperature,
        device=device,
        row_batch_size=args.row_batch_size,
        encode_batch_size=args.encode_batch_size,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
    )
    gate = compare(root, candidate)
    decision = (
        'authorize_m1701a_broad_and_ordering_gates'
        if gate['pass'] else 'stop_m1701a_before_broad_validation'
    )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            **vars(args),
            'teacher_data': source_signature(args.teacher_data),
            'teacher_summary': source_signature(args.teacher_summary),
            'gradient_audit': source_signature(args.gradient_audit),
            'training_summary': source_signature(args.training_summary),
            'root_model': str(args.root_model.resolve()),
            'candidate_model': str(args.candidate_model.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'device_resolved': str(device),
        },
        'teacher_revision': teacher_summary['config']['teacher_revision'],
        'gradient_audit_decision': gradient_audit['decision'],
        'student_temperature': student_temperature,
        'root': root,
        'candidate': candidate,
        'gate': gate,
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    print(decision)


if __name__ == '__main__':
    main()
