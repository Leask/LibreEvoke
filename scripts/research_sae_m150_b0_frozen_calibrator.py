#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    CandidateBank,
    evaluate_baselines,
    group_indices,
    load_candidate_bank,
    rank_metrics,
    summarize_bank,
)
from research_sae_m130_bm25sae_stage_b_train import (
    build_retriever,
    row_minmax,
)


DEFAULT_TRAIN_ROOT = Path(
    '/home/huoju/leask/runs/bm25sae-m150a2-b0-train-candidate-rows',
)
DEFAULT_EVAL_ROOT = Path(
    '/home/huoju/leask/runs/bm25sae-m150a2-b0-eval-candidate-rows',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/bm25sae-m150a2-b0-frozen-calibrator-v1',
)

FEATURE_NAMES = (
    'sae_entropy',
    'bm25_entropy',
    'sae_top_gap',
    'bm25_top_gap',
    'score_corr',
    'overlap_top10',
    'sae_span',
    'bm25_span',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Train a frozen BM25+SAE fusion calibrator for the M150A2 '
            'high-coverage checkpoint. The SAE encoder is not updated.'
        ),
    )
    parser.add_argument('--train-root', type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--run-name', default='bm25sae-m150a2-b0-frozen-v1')
    parser.add_argument('--candidate-k', type=int, default=120)
    parser.add_argument('--n-features', type=int, default=16384)
    parser.add_argument('--feature-k', type=int, default=96)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--steps', type=int, default=2500)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=5.0e-3)
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--distill-temperature', type=float, default=1.0)
    parser.add_argument('--loss-multi-ce', type=float, default=1.0)
    parser.add_argument('--loss-single-ce', type=float, default=0.15)
    parser.add_argument('--loss-dense-kl', type=float, default=0.10)
    parser.add_argument('--loss-sae-gate', type=float, default=0.03)
    parser.add_argument('--seed', type=int, default=15020)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    add_aim_args(parser)
    return parser.parse_args()


def entropy_from_norm(norm_scores: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(norm_scores, dim=-1)
    entropy = -(probs * probs.clamp_min(1.0e-8).log()).sum(dim=-1)
    return entropy / math.log(max(2, norm_scores.shape[-1]))


def top_gap(norm_scores: torch.Tensor) -> torch.Tensor:
    top = norm_scores.topk(k=min(2, norm_scores.shape[-1]), dim=-1).values
    if top.shape[-1] == 1:
        return torch.ones_like(top[:, 0])
    return top[:, 0] - top[:, 1]


def score_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_centered = a - a.mean(dim=-1, keepdim=True)
    b_centered = b - b.mean(dim=-1, keepdim=True)
    denom = (
        a_centered.square().sum(dim=-1).sqrt()
        * b_centered.square().sum(dim=-1).sqrt()
    ).clamp_min(1.0e-8)
    return (a_centered * b_centered).sum(dim=-1) / denom


def overlap_at_k(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    top_k: int = 10,
) -> torch.Tensor:
    use_k = min(top_k, a.shape[-1], b.shape[-1])
    a_top = a.topk(k=use_k, dim=-1).indices
    b_top = b.topk(k=use_k, dim=-1).indices
    overlap = (a_top.unsqueeze(-1) == b_top.unsqueeze(-2)).any(dim=-1)
    return overlap.float().mean(dim=-1)


def score_features(
    sae_scores: torch.Tensor,
    bm25_scores: torch.Tensor,
) -> torch.Tensor:
    sae_norm = row_minmax(sae_scores)
    bm25_norm = row_minmax(bm25_scores)
    return torch.stack(
        [
            entropy_from_norm(sae_norm),
            entropy_from_norm(bm25_norm),
            top_gap(sae_norm),
            top_gap(bm25_norm),
            score_corr(sae_norm, bm25_norm),
            overlap_at_k(sae_norm, bm25_norm, top_k=10),
            sae_scores.amax(dim=-1) - sae_scores.amin(dim=-1),
            bm25_scores.amax(dim=-1) - bm25_scores.amin(dim=-1),
        ],
        dim=-1,
    )


class FrozenFusionCalibrator(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(len(FEATURE_NAMES), 1)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(features)).squeeze(-1)


def multi_positive_ce(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    relevant = labels.to(dtype=torch.bool, device=scores.device)
    logits = scores / temperature
    positive_logits = logits.masked_fill(~relevant, torch.finfo(logits.dtype).min)
    return -(
        torch.logsumexp(positive_logits, dim=-1)
        - torch.logsumexp(logits, dim=-1)
    ).mean()


def single_positive_ce(
    scores: torch.Tensor,
    positive_index: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    logits = scores / temperature
    return F.cross_entropy(logits, positive_index)


def score_kl(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    student_log_probs = F.log_softmax(student_scores / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_scores / temperature, dim=-1)
    return F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')


def calibrated_scores(
    calibrator: FrozenFusionCalibrator,
    sae_scores: torch.Tensor,
    bm25_scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    features = score_features(sae_scores, bm25_scores)
    sae_gate = calibrator(features)
    final = (
        sae_gate.unsqueeze(-1) * row_minmax(sae_scores)
        + (1.0 - sae_gate).unsqueeze(-1) * row_minmax(bm25_scores)
    )
    return final, sae_gate


def precompute_sae_scores(
    retriever: Any,
    bank: CandidateBank,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    retriever.eval()
    with torch.no_grad():
        for start in range(0, bank.kept_rows, batch_size):
            end = min(start + batch_size, bank.kept_rows)
            out = retriever(
                query_emb=bank.query_embeddings[start:end].to(device),
                doc_embs=bank.doc_embeddings[start:end].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            chunks.append(out.scores.detach().cpu())
    return torch.cat(chunks, dim=0)


def evaluate_calibrator(
    calibrator: FrozenFusionCalibrator,
    bank: CandidateBank,
    sae_scores: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    calibrator.eval()
    final_chunks: list[torch.Tensor] = []
    gate_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, bank.kept_rows, batch_size):
            end = min(start + batch_size, bank.kept_rows)
            final, gate = calibrated_scores(
                calibrator,
                sae_scores[start:end].to(device),
                bank.bm25_scores[start:end].to(device),
            )
            final_chunks.append(final.detach().cpu())
            gate_chunks.append(gate.detach().cpu())
    final_scores = torch.cat(final_chunks, dim=0)
    gates = torch.cat(gate_chunks, dim=0)
    labels = bank.labels
    output = {
        'bm25_sae_calibrated': rank_metrics(final_scores, labels),
        'sae_model': rank_metrics(sae_scores, labels),
        **evaluate_baselines(bank, torch.arange(bank.kept_rows)),
        'mean_sae_gate': float(gates.mean()),
        'rows': bank.kept_rows,
    }
    calibrator.train()
    return output


def checkpoint_payload(
    *,
    args: argparse.Namespace,
    retriever: Any,
    calibrator: FrozenFusionCalibrator,
    event: dict[str, Any],
    train: CandidateBank,
    eval_bank: CandidateBank,
) -> dict[str, Any]:
    payload = torch.load(
        args.init_checkpoint,
        map_location='cpu',
        weights_only=False,
    )
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(payload.get('config') or {})
    config.update(
        {
            'fusion_calibrator_feature_names': list(FEATURE_NAMES),
            'fusion_calibrator_type': 'query_linear_v1',
            'model_family': 'bm25sae',
            'stage': 'stage_b0_frozen_fusion_calibrator',
        },
    )
    return {
        'best_event': event,
        'config': config,
        'fusion_calibrator': {
            'feature_names': list(FEATURE_NAMES),
            'state_dict': calibrator.state_dict(),
            'type': 'query_linear_v1',
        },
        'model': retriever.state_dict(),
        'train_summary': summarize_bank(train),
        'eval_summary': summarize_bank(eval_bank),
    }


def flatten_numeric_metrics(
    payload: dict[str, Any],
    *,
    prefix: str = '',
) -> dict[str, float]:
    output: dict[str, float] = {}
    for key, value in payload.items():
        name = f'{prefix}/{key}' if prefix else str(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            output[name] = float(value)
        elif isinstance(value, dict):
            output.update(flatten_numeric_metrics(value, prefix=name))
    return output


def main() -> int:
    args = parse_args()
    if not str(args.run_name).startswith('bm25sae-'):
        raise ValueError('run names must start with bm25sae-')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train = load_candidate_bank(
        args.train_root,
        name='train',
        candidate_k=args.candidate_k,
        max_rows=args.max_train_rows,
        seed=args.seed,
    )
    eval_bank = load_candidate_bank(
        args.eval_root,
        name='eval',
        candidate_k=args.candidate_k,
        max_rows=args.max_eval_rows,
        seed=args.seed + 1,
    )
    retriever = build_retriever(args=args, device=device)
    for parameter in retriever.parameters():
        parameter.requires_grad_(False)
    train_sae = precompute_sae_scores(
        retriever,
        train,
        batch_size=args.batch_size,
        device=device,
    )
    eval_sae = precompute_sae_scores(
        retriever,
        eval_bank,
        batch_size=args.batch_size,
        device=device,
    )

    calibrator = FrozenFusionCalibrator().to(device)
    optimizer = torch.optim.AdamW(calibrator.parameters(), lr=args.lr)
    rows = torch.arange(train.kept_rows, dtype=torch.long)
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    best_path = args.output_dir / 'bm25sae_b0_frozen_best.pt'
    events_path = args.output_dir / 'events.jsonl'
    tracking_run = make_aim_run(
        args=args,
        run_kind='m150_b0_frozen_calibrator',
        hparams={
            **vars(args),
            'eval_summary': summarize_bank(eval_bank),
            'train_summary': summarize_bank(train),
        },
    )
    try:
        with events_path.open('w', encoding='utf-8') as event_handle:
            for step in range(1, args.steps + 1):
                positions = rows[
                    torch.randint(0, rows.numel(), (args.batch_size,))
                ]
                sae = train_sae[positions].to(device)
                bm25 = train.bm25_scores[positions].to(device)
                labels = train.labels[positions].to(device)
                positive = train.positive_index[positions].to(device)
                dense = train.dense_scores[positions].to(device)
                final, gate = calibrated_scores(calibrator, sae, bm25)
                loss_multi = multi_positive_ce(
                    final,
                    labels,
                    temperature=args.ce_temperature,
                )
                loss_single = single_positive_ce(
                    final,
                    positive,
                    temperature=args.ce_temperature,
                )
                loss_dense = score_kl(
                    final,
                    dense,
                    temperature=args.distill_temperature,
                )
                loss_gate = gate.mean()
                loss = (
                    args.loss_multi_ce * loss_multi
                    + args.loss_single_ce * loss_single
                    + args.loss_dense_kl * loss_dense
                    + args.loss_sae_gate * loss_gate
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                should_eval = (
                    step == 1
                    or step == args.steps
                    or (args.eval_every > 0 and step % args.eval_every == 0)
                )
                if not should_eval:
                    continue
                eval_metrics = evaluate_calibrator(
                    calibrator,
                    eval_bank,
                    eval_sae,
                    batch_size=args.batch_size,
                    device=device,
                )
                train_metrics = evaluate_calibrator(
                    calibrator,
                    train,
                    train_sae,
                    batch_size=args.batch_size,
                    device=device,
                )
                metric = (
                    eval_metrics['bm25_sae_calibrated']['mrr@10']
                    + eval_metrics['bm25_sae_calibrated']['hit@10']
                    - 0.05 * eval_metrics['mean_sae_gate']
                )
                event = {
                    'elapsed_seconds': time.perf_counter() - started,
                    'event': 'eval',
                    'eval': {'all': eval_metrics},
                    'loss': float(loss.detach().cpu()),
                    'loss_dense_kl': float(loss_dense.detach().cpu()),
                    'loss_gate': float(loss_gate.detach().cpu()),
                    'loss_multi_ce': float(loss_multi.detach().cpu()),
                    'loss_single_ce': float(loss_single.detach().cpu()),
                    'step': step,
                    'train': {'all': train_metrics},
                }
                event_handle.write(json.dumps(event, sort_keys=True) + '\n')
                event_handle.flush()
                print(json.dumps(event, sort_keys=True), flush=True)
                track_aim_metrics(
                    tracking_run,
                    flatten_numeric_metrics(event),
                    step=step,
                    context={'stage': 'b0_frozen'},
                )
                if metric > best_metric:
                    best_metric = float(metric)
                    best_event = event
                    torch.save(
                        checkpoint_payload(
                            args=args,
                            retriever=retriever,
                            calibrator=calibrator,
                            event=event,
                            train=train,
                            eval_bank=eval_bank,
                        ),
                        best_path,
                    )
    finally:
        close_aim_run(tracking_run)

    summary = {
        'best_event': best_event,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'elapsed_seconds': time.perf_counter() - started,
        'run_name': args.run_name,
    }
    write_json(args.output_dir / 'bm25sae_b0_frozen_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
