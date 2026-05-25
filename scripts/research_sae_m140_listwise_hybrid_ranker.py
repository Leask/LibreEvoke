#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import torch

from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_m110_full_corpus_index_eval import average_metrics
from research_sae_m140_hybrid_complement_probe import (
    CONTROL_BASELINES,
    DEFAULT_ROOT,
    RUNTIME_BASELINES,
    QueryCase,
    available_datasets,
    evaluate_ranked,
    evaluate_source,
    feature_rows_for_case,
    load_cases,
    metric_subset,
    oracle_pool_rankings,
)


DEFAULT_OUTPUT_DIR = Path('results/sae/m140-listwise-hybrid-ranker')


@dataclass(frozen=True)
class QueryBatch:
    dataset: str
    query_id: str
    doc_ids: list[str]
    features: torch.Tensor
    anchor: torch.Tensor
    fixed_mask: torch.Tensor
    labels: torch.Tensor


class HybridRanker(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        if hidden_dim <= 0:
            self.net = torch.nn.Linear(input_dim, 1)
        else:
            self.net = torch.nn.Sequential(
                torch.nn.Linear(input_dim, hidden_dim),
                torch.nn.GELU(),
                torch.nn.LayerNorm(hidden_dim),
                torch.nn.Linear(hidden_dim, 1),
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M140 next-step probe: train a query-level listwise/pairwise '
            'BM25+SAE ranker over existing official full-corpus rankings.'
        ),
    )
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--split',
        default='strict-heldout',
        choices=('all-test', 'strict-heldout'),
    )
    parser.add_argument('--datasets', nargs='*', default=None)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=160)
    parser.add_argument('--eval-every', type=int, default=40)
    parser.add_argument('--lr', type=float, default=3.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--hidden-dim', type=int, default=16)
    parser.add_argument(
        '--score-mode',
        default='residual',
        choices=('direct', 'residual', 'two-band'),
        help=(
            'direct scores from the model, or residual scores anchored to the '
            'fixed BM25+SAE fusion feature. two-band preserves that residual '
            'head and separately admits non-fixed candidates.'
        ),
    )
    parser.add_argument(
        '--residual-scale',
        type=float,
        default=0.20,
        help='Maximum residual size in normalized fixed-fusion score units.',
    )
    parser.add_argument(
        '--admission-base',
        type=float,
        default=-0.03,
        help=(
            'Base score for non-fixed candidates in two-band mode. Values '
            'slightly below zero only admit candidates that the scorer lifts.'
        ),
    )
    parser.add_argument(
        '--admission-scale',
        type=float,
        default=0.12,
        help='Maximum two-band lift for candidates outside fixed BM25+SAE.',
    )
    parser.add_argument('--temperature', type=float, default=0.25)
    parser.add_argument('--pairwise-weight', type=float, default=1.0)
    parser.add_argument('--listwise-weight', type=float, default=0.35)
    parser.add_argument('--margin', type=float, default=0.05)
    parser.add_argument('--hard-negatives', type=int, default=48)
    parser.add_argument('--seed', type=int, default=1401)
    parser.add_argument(
        '--device',
        default='cpu',
        choices=('cpu', 'mps', 'cuda'),
    )
    add_aim_args(parser)
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def normalize_stats(cases: Sequence[QueryCase]) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for case in cases:
        rows.extend(feature_rows_for_case(case))
    if not rows:
        raise ValueError('no feature rows')
    features = np.stack([row.features for row in rows]).astype(np.float32)
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std < 1.0e-6, 1.0, std)
    return mean, std


def batches_for_cases(
    cases: Sequence[QueryCase],
    *,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    require_positive: bool,
) -> list[QueryBatch]:
    batches: list[QueryBatch] = []
    for case in cases:
        rows = feature_rows_for_case(case)
        if not rows:
            continue
        fixed_ids = {
            doc_id
            for doc_id, _score in case.rankings['bm25_sae_score_fusion']
        }
        features = np.stack([row.features for row in rows]).astype(np.float32)
        anchor = np.array(
            [
                row.features[2] if row.doc_id in fixed_ids else -1.0
                for row in rows
            ],
            dtype=np.float32,
        )
        fixed_mask = np.array(
            [row.doc_id in fixed_ids for row in rows],
            dtype=np.float32,
        )
        labels = np.array([row.relevant for row in rows], dtype=np.float32)
        if require_positive and labels.sum() <= 0:
            continue
        features = (features - mean) / std
        batches.append(
            QueryBatch(
                dataset=case.dataset,
                query_id=case.query_id,
                doc_ids=[row.doc_id for row in rows],
                features=torch.from_numpy(features).to(device),
                anchor=torch.from_numpy(anchor).to(device),
                fixed_mask=torch.from_numpy(fixed_mask).to(device),
                labels=torch.from_numpy(labels).to(device),
            ),
        )
    return batches


def query_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
    pairwise_weight: float,
    listwise_weight: float,
    margin: float,
    hard_negatives: int,
) -> torch.Tensor:
    positives = labels > 0.5
    negatives = ~positives
    if positives.sum() == 0 or negatives.sum() == 0:
        return scores.sum() * 0.0

    target = labels / labels.sum().clamp_min(1.0)
    log_probs = torch.log_softmax(scores / max(temperature, 1.0e-4), dim=0)
    listwise = -(target * log_probs).sum()

    pos_scores = scores[positives]
    neg_scores = scores[negatives]
    if neg_scores.numel() > hard_negatives:
        with torch.no_grad():
            hard = torch.topk(neg_scores, k=hard_negatives).indices
        neg_scores = neg_scores[hard]
    pairwise = torch.nn.functional.softplus(
        neg_scores[:, None] - pos_scores[None, :] + margin,
    ).mean()
    return listwise_weight * listwise + pairwise_weight * pairwise


def score_batch(
    model: HybridRanker,
    features: torch.Tensor,
    anchor: torch.Tensor,
    fixed_mask: torch.Tensor,
    *,
    score_mode: str,
    residual_scale: float,
    admission_base: float,
    admission_scale: float,
) -> torch.Tensor:
    raw = model(features)
    if score_mode == 'direct':
        return raw
    # Anchor to fixed BM25+SAE fusion. Candidates missing from the fixed fusion
    # top-k get -1.0, below the min-max score range, so residual_scale=0 exactly
    # reproduces the fixed fusion ordering instead of interleaving missing docs.
    residual_scores = anchor + residual_scale * torch.tanh(raw)
    if score_mode == 'residual':
        return residual_scores

    # Stage-D two-band scoring keeps the trusted fixed-fusion head conservative
    # while giving non-fixed BM25/SAE candidates a narrow admission lane. The
    # lane can improve recall only when the learned scorer has enough evidence
    # to lift an outside candidate above weak fixed-tail documents.
    admission_scores = admission_base + admission_scale * torch.tanh(raw)
    return torch.where(fixed_mask > 0.5, residual_scores, admission_scores)


def learned_rankings(
    cases: Sequence[QueryCase],
    *,
    model: HybridRanker,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    top_k: int,
    score_mode: str,
    residual_scale: float,
    admission_base: float,
    admission_scale: float,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        for batch in batches_for_cases(
            cases,
            mean=mean,
            std=std,
            device=device,
            require_positive=False,
        ):
            scores = score_batch(
                model,
                batch.features,
                batch.anchor,
                batch.fixed_mask,
                score_mode=score_mode,
                residual_scale=residual_scale,
                admission_base=admission_base,
                admission_scale=admission_scale,
            )
            order = torch.argsort(scores, descending=True)[:top_k].cpu().tolist()
            rankings.append(
                [
                    (batch.doc_ids[int(index)], float(scores[int(index)].item()))
                    for index in order
                ],
            )
    return rankings


def evaluate_model(
    cases: Sequence[QueryCase],
    *,
    model: HybridRanker,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    top_k: int,
    score_mode: str,
    residual_scale: float,
    admission_base: float,
    admission_scale: float,
) -> dict[str, float]:
    rankings = learned_rankings(
        cases,
        model=model,
        mean=mean,
        std=std,
        device=device,
        top_k=top_k,
        score_mode=score_mode,
        residual_scale=residual_scale,
        admission_base=admission_base,
        admission_scale=admission_scale,
    )
    return metric_subset(evaluate_ranked(cases, rankings))


def train_fold(
    *,
    train_cases: Sequence[QueryCase],
    eval_cases: Sequence[QueryCase],
    dataset: str,
    args: argparse.Namespace,
    device: torch.device,
    events_handle: Any,
    tracking_run: Any | None,
) -> dict[str, Any]:
    mean, std = normalize_stats(train_cases)
    train_batches = batches_for_cases(
        train_cases,
        mean=mean,
        std=std,
        device=device,
        require_positive=True,
    )
    input_dim = train_batches[0].features.shape[-1]
    model = HybridRanker(input_dim=input_dim, hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    rng = random.Random(args.seed + sum(ord(ch) for ch in dataset))
    final_loss = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_batches)
        losses = []
        for batch in train_batches:
            optimizer.zero_grad(set_to_none=True)
            scores = score_batch(
                model,
                batch.features,
                batch.anchor,
                batch.fixed_mask,
                score_mode=args.score_mode,
                residual_scale=args.residual_scale,
                admission_base=args.admission_base,
                admission_scale=args.admission_scale,
            )
            loss = query_loss(
                scores,
                batch.labels,
                temperature=args.temperature,
                pairwise_weight=args.pairwise_weight,
                listwise_weight=args.listwise_weight,
                margin=args.margin,
                hard_negatives=args.hard_negatives,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))
        final_loss = float(np.mean(losses)) if losses else 0.0
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate_model(
                eval_cases,
                model=model,
                mean=mean,
                std=std,
                device=device,
                top_k=args.top_k,
                score_mode=args.score_mode,
                residual_scale=args.residual_scale,
                admission_base=args.admission_base,
                admission_scale=args.admission_scale,
            )
            event = {
                'dataset': dataset,
                'epoch': epoch,
                'loss': final_loss,
                **{f'eval_{key}': value for key, value in metrics.items()},
            }
            events_handle.write(json.dumps(event, sort_keys=True) + '\n')
            events_handle.flush()
            track_aim_metrics(
                tracking_run,
                event,
                step=epoch,
                context={'fold': dataset, 'split': args.split},
            )

    metrics = evaluate_model(
        eval_cases,
        model=model,
        mean=mean,
        std=std,
        device=device,
        top_k=args.top_k,
        score_mode=args.score_mode,
        residual_scale=args.residual_scale,
        admission_base=args.admission_base,
        admission_scale=args.admission_scale,
    )
    return {
        'loss': final_loss,
        'm140_listwise': metrics,
        'model_type': 'mlp' if args.hidden_dim > 0 else 'linear',
        'query_count': len(eval_cases),
        'rows_train_queries': len(train_batches),
    }


def run_lodo(
    cases: Sequence[QueryCase],
    *,
    args: argparse.Namespace,
    device: torch.device,
    tracking_run: Any | None,
) -> dict[str, Any]:
    datasets = sorted({case.dataset for case in cases})
    folds: dict[str, Any] = {}
    events_path = args.output_dir / 'events.jsonl'
    with events_path.open('w', encoding='utf-8') as events_handle:
        for dataset in datasets:
            eval_cases = [case for case in cases if case.dataset == dataset]
            train_cases = [case for case in cases if case.dataset != dataset]
            fold = train_fold(
                train_cases=train_cases,
                eval_cases=eval_cases,
                dataset=dataset,
                args=args,
                device=device,
                events_handle=events_handle,
                tracking_run=tracking_run,
            )
            fold['sources'] = {
                source: metric_subset(evaluate_source(eval_cases, source))
                for source in (*RUNTIME_BASELINES, *CONTROL_BASELINES)
            }
            fold['oracle_pool'] = metric_subset(
                evaluate_ranked(
                    eval_cases,
                    oracle_pool_rankings(eval_cases, top_k=args.top_k),
                ),
            )
            folds[dataset] = fold
    return folds


def macro_from_folds(folds: dict[str, Any], source: str) -> dict[str, float]:
    rows = []
    for fold in folds.values():
        if source in fold['sources']:
            rows.append(fold['sources'][source])
        else:
            rows.append(fold[source])
    return average_metrics(rows)


def write_report(payload: dict[str, Any], output_dir: Path) -> None:
    lines = [
        '# SAE M140 Listwise Hybrid Ranker Report',
        '',
        'This is a quick differentiable scoring probe, not a promoted model.',
        'It trains a small query-level pairwise/listwise scorer over existing',
        'BM25 and SAE full-corpus rankings with leave-one-dataset-out folds.',
        '',
        f'- Split: `{payload["config"]["split"]}`',
        f'- Datasets: `{", ".join(payload["config"]["datasets"])}`',
        f'- Score mode: `{payload["config"]["score_mode"]}`',
        f'- Residual scale: `{payload["config"]["residual_scale"]}`',
        f'- Admission base: `{payload["config"]["admission_base"]}`',
        f'- Admission scale: `{payload["config"]["admission_scale"]}`',
        f'- ClearML task: `{payload["config"].get("clearml_task_name")}`',
        '',
        '## Macro Metrics',
        '',
        '| Source | R@20 | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in (
        'bm25',
        'sae',
        'bm25_sae_score_fusion',
        'm140_listwise',
        'dense',
        'bm25_dense_score_fusion',
        'oracle_pool',
    ):
        metrics = payload['macro'][source]
        lines.append(
            f'| `{source}` | {metrics["recall@20"]:.4f} | '
            f'{metrics["recall@100"]:.4f} | {metrics["mrr@20"]:.4f} | '
            f'{metrics["ndcg@10"]:.4f} | {metrics["map@100"]:.4f} |',
        )
    lines.extend(
        [
            '',
            '## Dataset Deltas',
            '',
            '| Dataset | Listwise R@100 - fixed | Listwise NDCG - fixed | '
            'Listwise MAP - fixed | Listwise R@100 - dense fusion |',
            '| --- | ---: | ---: | ---: | ---: |',
        ],
    )
    for dataset, fold in sorted(payload['folds'].items()):
        fixed = fold['sources']['bm25_sae_score_fusion']
        dense = fold['sources']['bm25_dense_score_fusion']
        learned = fold['m140_listwise']
        lines.append(
            f'| `{dataset}` | '
            f'{learned["recall@100"] - fixed["recall@100"]:+.4f} | '
            f'{learned["ndcg@10"] - fixed["ndcg@10"]:+.4f} | '
            f'{learned["map@100"] - fixed["map@100"]:+.4f} | '
            f'{learned["recall@100"] - dense["recall@100"]:+.4f} |',
        )
    lines.extend(
        [
            '',
            '## Interpretation',
            '',
            '- Passing signal: listwise scoring improves NDCG/MAP over fixed',
            '  BM25+SAE while preserving Recall@100.',
            '- Failure signal: it only improves recall or collapses any fold,',
            '  meaning atom allocation or stronger supervision is still needed.',
        ],
    )
    (output_dir / 'sae-m140-listwise-hybrid-ranker-report.md').write_text(
        '\n'.join(lines) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise SystemExit('MPS requested but unavailable')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable')
    device = torch.device(args.device)
    datasets = args.datasets or available_datasets(args.root, args.split)
    if not datasets:
        raise SystemExit(f'no ranking files found under {args.root / args.split}')
    cases = load_cases(args.root, args.split, datasets)
    if len({case.dataset for case in cases}) < 2:
        raise SystemExit('at least two datasets are required for LODO')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tracking_run = make_aim_run(
        args=args,
        run_kind='m140_listwise_hybrid_ranker',
        hparams={
            **vars(args),
            'case_count': len(cases),
            'datasets': sorted({case.dataset for case in cases}),
        },
    )
    try:
        folds = run_lodo(
            cases,
            args=args,
            device=device,
            tracking_run=tracking_run,
        )
        macro = {
            source: metric_subset(macro_from_folds(folds, source))
            for source in (
                'bm25',
                'sae',
                'bm25_sae_score_fusion',
                'm140_listwise',
                'dense',
                'bm25_dense_score_fusion',
                'oracle_pool',
            )
        }
        payload = {
            'config': {
                **{
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                'datasets': sorted({case.dataset for case in cases}),
                'device': str(device),
            },
            'folds': folds,
            'macro': macro,
        }
        write_json(args.output_dir / 'm140_listwise_hybrid_ranker.json', payload)
        write_report(payload, args.output_dir)
        print(json.dumps({'macro': macro}, indent=2, sort_keys=True))
    finally:
        close_aim_run(tracking_run)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
