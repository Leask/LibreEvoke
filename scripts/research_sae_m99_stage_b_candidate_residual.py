#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from research_sae_common import write_json
from research_sae_m98_stage_b_ranking_calibration import (
    RowFeatures,
    build_feature_rows,
    evaluate_scores,
    fixed_scores,
    group_rows,
)


DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/m99-stage-b-candidate-residual-v0')
DEFAULT_SCORE_CACHE = (
    Path('/home/huoju/leask/runs/m98-stage-b-ranking-calibration-v0')
    / 'm98_candidate_scores.pt'
)


@dataclass(frozen=True)
class ResidualRow:
    base: RowFeatures
    candidate_features: torch.Tensor


class CandidateResidualRanker(nn.Module):
    def __init__(
        self,
        *,
        query_feature_dim: int,
        candidate_feature_dim: int,
        hidden_dim: int,
        residual_max: float,
    ) -> None:
        super().__init__()
        self.scale_head = nn.Sequential(
            nn.Linear(query_feature_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        self.cross_logit = nn.Parameter(torch.tensor(-2.0))
        self.residual_logit = nn.Parameter(torch.tensor(-1.5))
        self.residual = nn.Sequential(
            nn.Linear(candidate_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, max(8, hidden_dim // 2)),
            nn.GELU(),
            nn.Linear(max(8, hidden_dim // 2), 1),
        )
        self.residual_max = float(residual_max)

    def forward(self, row: ResidualRow) -> torch.Tensor:
        base = row.base
        raw_scale = self.scale_head(base.features).squeeze(0)
        sae_scale = F.softplus(raw_scale) + 1.0e-4
        cross = torch.sigmoid(self.cross_logit)
        residual_weight = self.residual_max * torch.sigmoid(self.residual_logit)
        residual = torch.tanh(self.residual(row.candidate_features)).squeeze(-1)
        return (
            base.bm25
            + sae_scale * base.sae
            + cross * base.bm25 * base.sae
            + residual_weight * residual
        )

    def score_many(self, rows: Sequence[ResidualRow]) -> list[torch.Tensor]:
        return [self(row) for row in rows]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M99 Stage-B candidate-level residual BM25+SAE ranker.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--score-cache', type=Path, default=DEFAULT_SCORE_CACHE)
    parser.add_argument('--epochs', type=int, default=240)
    parser.add_argument('--learning-rate', type=float, default=0.006)
    parser.add_argument('--hidden-dim', type=int, default=48)
    parser.add_argument('--residual-max', type=float, default=0.20)
    parser.add_argument('--qrel-weight', type=float, default=0.80)
    parser.add_argument('--teacher-weight', type=float, default=0.45)
    parser.add_argument('--pairwise-weight', type=float, default=0.35)
    parser.add_argument('--regularization-weight', type=float, default=0.015)
    parser.add_argument('--dense-teacher-weight', type=float, default=2.0)
    parser.add_argument('--family-penalty-weight', type=float, default=0.25)
    parser.add_argument('--broad-gap-weight', type=float, default=0.35)
    parser.add_argument('--broad-train-weight', type=float, default=1.25)
    parser.add_argument('--pairwise-negatives', type=int, default=32)
    parser.add_argument('--seed', type=int, default=99)
    return parser.parse_args()


def load_payload(args: argparse.Namespace) -> dict[str, Any]:
    if args.score_cache.exists():
        return torch.load(args.score_cache, map_location='cpu', weights_only=False)
    raise FileNotFoundError(
        f'M99 requires the M98 candidate score cache: {args.score_cache}'
    )


def normalized_rank(scores: torch.Tensor) -> torch.Tensor:
    count = scores.numel()
    if count <= 1:
        return torch.ones_like(scores)
    order = torch.argsort(scores, descending=True)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(count, dtype=torch.float32)
    return 1.0 - ranks / float(count - 1)


def safe_margin(scores: torch.Tensor) -> torch.Tensor:
    if scores.numel() == 0:
        return scores
    return torch.max(scores) - scores


def raw_candidate_features(row: RowFeatures) -> torch.Tensor:
    bm25 = row.bm25
    sae = row.sae
    eps = torch.tensor(1.0e-6, dtype=torch.float32)
    bm25_rank = normalized_rank(bm25)
    sae_rank = normalized_rank(sae)
    bm25_margin = safe_margin(bm25)
    sae_margin = safe_margin(sae)
    agreement = torch.minimum(bm25, sae)
    disagreement = torch.abs(bm25 - sae)
    lexical_only = bm25 * (1.0 - sae)
    semantic_only = sae * (1.0 - bm25)
    query = row.features.unsqueeze(0).expand(bm25.numel(), -1)
    base = torch.stack(
        [
            bm25,
            sae,
            bm25 * sae,
            agreement,
            disagreement,
            lexical_only,
            semantic_only,
            bm25_rank,
            sae_rank,
            bm25_rank * sae_rank,
            bm25_margin,
            sae_margin,
            (bm25 > 0.0).float(),
            (sae > 0.0).float(),
            bm25 / torch.clamp(bm25 + sae, min=eps),
            sae / torch.clamp(bm25 + sae, min=eps),
        ],
        dim=1,
    )
    return torch.cat([base, query], dim=1)


def build_residual_rows(rows: Sequence[RowFeatures]) -> tuple[list[ResidualRow], dict[str, Any]]:
    raw = [raw_candidate_features(row) for row in rows]
    train_indices = [index for index, row in enumerate(rows) if row.split == 'train']
    train_features = torch.cat([raw[index] for index in train_indices], dim=0)
    mean = torch.mean(train_features, dim=0)
    std = torch.std(train_features, dim=0, unbiased=False).clamp_min(1.0e-6)
    output = [
        ResidualRow(base=row, candidate_features=(features - mean) / std)
        for row, features in zip(rows, raw)
    ]
    return output, {
        'candidate_feature_mean': mean.tolist(),
        'candidate_feature_std': std.tolist(),
        'candidate_feature_dim': int(mean.numel()),
    }


def qrel_target(labels: torch.Tensor) -> torch.Tensor:
    target = labels.clamp_min(0.0)
    if float(target.sum().item()) <= 0.0:
        target = torch.ones_like(labels)
    return target / target.sum()


def dense_teacher_target(row: RowFeatures, dense_weight: float) -> torch.Tensor:
    teacher = row.bm25 + dense_weight * row.dense
    return torch.softmax(teacher.detach(), dim=0)


def pairwise_rank_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    teacher_scores: torch.Tensor,
    *,
    max_negatives: int,
) -> torch.Tensor:
    positives = labels > 0.0
    negatives = ~positives
    if int(torch.count_nonzero(positives).item()) == 0:
        return torch.zeros((), dtype=scores.dtype)
    if int(torch.count_nonzero(negatives).item()) == 0:
        return torch.zeros((), dtype=scores.dtype)

    pos_scores = scores[positives]
    neg_scores = scores[negatives]
    neg_teacher = teacher_scores[negatives]
    if neg_scores.numel() > max_negatives:
        top = torch.topk(
            neg_teacher,
            k=min(max_negatives, neg_teacher.numel()),
            largest=True,
        ).indices
        neg_scores = neg_scores[top]
    margin = 0.05
    return torch.mean(F.softplus(margin - pos_scores[:, None] + neg_scores[None, :]))


def row_weight(row: ResidualRow, broad_train_weight: float) -> float:
    if row.base.family == 'broad_generated_query_surface':
        return broad_train_weight
    return 1.0


def train_loss(
    model: CandidateResidualRanker,
    rows: Sequence[ResidualRow],
    *,
    qrel_weight: float,
    teacher_weight: float,
    pairwise_weight: float,
    regularization_weight: float,
    dense_teacher_weight: float,
    broad_train_weight: float,
    pairwise_negatives: int,
) -> torch.Tensor:
    losses = []
    for row in rows:
        scores = model(row)
        base = row.base
        log_probs = torch.log_softmax(scores, dim=0)
        qtarget = qrel_target(base.labels)
        dtarget = dense_teacher_target(base, dense_teacher_weight)
        teacher_scores = base.bm25 + dense_teacher_weight * base.dense
        qloss = -(qtarget * log_probs).sum()
        tloss = F.kl_div(log_probs, dtarget, reduction='sum')
        ploss = pairwise_rank_loss(
            scores,
            base.labels,
            teacher_scores,
            max_negatives=pairwise_negatives,
        )
        regularization = torch.mean((scores - (base.bm25 + base.sae)).square())
        weighted = (
            qrel_weight * qloss
            + teacher_weight * tloss
            + pairwise_weight * ploss
            + regularization_weight * regularization
        )
        losses.append(float(row_weight(row, broad_train_weight)) * weighted)
    return torch.stack(losses).mean()


def group_residual_rows(rows: Sequence[ResidualRow], split: str) -> list[ResidualRow]:
    if split == 'eval':
        return [row for row in rows if row.base.split != 'train']
    return [row for row in rows if row.base.split == split]


def evaluate_residual_scores(
    rows: Sequence[ResidualRow],
    scores_by_row: Sequence[torch.Tensor],
) -> dict[str, Any]:
    return evaluate_scores([row.base for row in rows], scores_by_row)


def evaluate_fixed(rows: Sequence[ResidualRow], run: str) -> dict[str, Any]:
    base_rows = [row.base for row in rows]
    return evaluate_scores(base_rows, fixed_scores(base_rows, run))


def evaluate_m98_loaded(
    rows: Sequence[ResidualRow],
    m98_state: dict[str, Any],
) -> dict[str, Any] | None:
    state = m98_state.get('training', {}).get('state_dict')
    if not state:
        return None
    from research_sae_m98_stage_b_ranking_calibration import StageBCalibrator

    base_rows = [row.base for row in rows]
    model = StageBCalibrator(len(base_rows[0].features))
    tensor_state = {
        key: torch.tensor(value, dtype=torch.float32)
        for key, value in state.items()
    }
    model.load_state_dict(tensor_state)
    model.eval()
    with torch.no_grad():
        return evaluate_scores(base_rows, model.score_many(base_rows))


def evaluate_all(
    rows: Sequence[ResidualRow],
    model: CandidateResidualRanker,
    *,
    m98_state: dict[str, Any] | None,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for split in ['train', 'validation', 'holdout', 'eval']:
        split_rows = group_residual_rows(rows, split)
        output[split] = {}
        for run in [
            'bm25',
            'dense',
            'bm25_dense_w2',
            'bm25_sae_w1',
            'bm25_sae_w2',
        ]:
            output[split][run] = evaluate_fixed(split_rows, run)
        if m98_state is not None:
            m98_result = evaluate_m98_loaded(split_rows, m98_state)
            if m98_result is not None:
                output[split]['m98_calibrated'] = m98_result
        with torch.no_grad():
            output[split]['m99_candidate_residual'] = evaluate_residual_scores(
                split_rows,
                model.score_many(split_rows),
            )
    return output


def composite_score(result: dict[str, Any]) -> float:
    summary = result['summary']
    return (
        summary['ndcg_at_10']
        + 0.5 * summary['mrr']
        + 0.25 * summary['recall_at_10']
    )


def selection_score(
    model_result: dict[str, Any],
    dense_result: dict[str, Any],
    *,
    family_penalty_weight: float,
    broad_gap_weight: float,
) -> float:
    base = composite_score(model_result)
    family_values = [
        fam['ndcg_at_10'] + 0.5 * fam['mrr'] + 0.25 * fam['recall_at_10']
        for fam in model_result['by_family'].values()
    ]
    worst = min(family_values) if family_values else base
    broad = model_result['by_family'].get('broad_generated_query_surface')
    dense_broad = dense_result['by_family'].get('broad_generated_query_surface')
    broad_gap = 0.0
    if broad is not None and dense_broad is not None:
        broad_gap = max(0.0, dense_broad['ndcg_at_10'] - broad['ndcg_at_10'])
        broad_gap += 0.5 * max(0.0, dense_broad['mrr'] - broad['mrr'])
    return (
        base
        - family_penalty_weight * max(0.0, base - worst)
        - broad_gap_weight * broad_gap
    )


def mean_source_rows(rows: Sequence[ResidualRow]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row.base.family] += 1
    return dict(sorted(counts.items()))


def compact_summary(metrics: dict[str, Any], split: str, run: str) -> dict[str, float]:
    row = metrics[split][run]['summary']
    return {
        'recall_at_10': row['recall_at_10'],
        'mrr': row['mrr'],
        'ndcg_at_10': row['ndcg_at_10'],
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M99 Stage-B Candidate Residual Ranking Report',
        '',
        'M99 trains a small candidate-level residual ranker over the M98 full ',
        'M81 candidate score cache. Runtime scoring still uses BM25 and SAE ',
        'only; dense remains a training/control teacher.',
        '',
        '## Data',
        '',
    ]
    for key, value in payload['data'].items():
        if isinstance(value, dict):
            continue
        lines.append(f'- `{key}`: `{value}`')
    lines.extend([
        '',
        '## Main Matrix',
        '',
        '| Split | Run | Recall@10 | MRR | NDCG@10 |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    runs = [
        'bm25_dense_w2',
        'bm25_sae_w2',
        'm98_calibrated',
        'm99_candidate_residual',
    ]
    for split in ['validation', 'holdout', 'eval']:
        for run in runs:
            if run not in payload['metrics'][split]:
                continue
            row = payload['metrics'][split][run]['summary']
            lines.append(
                f"| `{split}` | `{run}` | {row['recall_at_10']:.4f} | "
                f"{row['mrr']:.4f} | {row['ndcg_at_10']:.4f} |"
            )
    lines.extend([
        '',
        '## Eval By Family',
        '',
        '| Family | Run | Recall@10 | MRR | NDCG@10 |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    eval_runs = payload['metrics']['eval']
    families = sorted(eval_runs['bm25_dense_w2']['by_family'])
    for family in families:
        for run in ['bm25_dense_w2', 'bm25_sae_w2', 'm98_calibrated', 'm99_candidate_residual']:
            if run not in eval_runs:
                continue
            row = eval_runs[run]['by_family'][family]
            lines.append(
                f"| `{family}` | `{run}` | {row['recall_at_10']:.4f} | "
                f"{row['mrr']:.4f} | {row['ndcg_at_10']:.4f} |"
            )
    lines.extend([
        '',
        '## Training',
        '',
        f"- `best_epoch`: `{payload['training']['best_epoch']}`",
        f"- `best_validation_score`: `{payload['training']['best_validation_score']:.6f}`",
        f"- `epochs`: `{payload['config']['epochs']}`",
        f"- `learning_rate`: `{payload['config']['learning_rate']}`",
        f"- `hidden_dim`: `{payload['config']['hidden_dim']}`",
        f"- `residual_max`: `{payload['config']['residual_max']}`",
        '',
        '## Decision Notes',
        '',
        '- This is Stage-B ranking calibration over an existing candidate ',
        '  surface, not full-corpus retrieval.',
        '- Dense scores are used only as training/control signals.',
        '- Promotion requires holdout safety and broad-generated MRR/NDCG ',
        '  improvement, not just validation improvement.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = load_payload(args)
    rows, feature_meta = build_feature_rows(payload)
    residual_rows, candidate_feature_meta = build_residual_rows(rows)
    train_rows = group_residual_rows(residual_rows, 'train')
    validation_rows = group_residual_rows(residual_rows, 'validation')
    dense_validation = evaluate_fixed(validation_rows, 'bm25_dense_w2')
    model = CandidateResidualRanker(
        query_feature_dim=len(rows[0].features),
        candidate_feature_dim=residual_rows[0].candidate_features.shape[1],
        hidden_dim=args.hidden_dim,
        residual_max=args.residual_max,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_score = float('-inf')
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = train_loss(
            model,
            train_rows,
            qrel_weight=args.qrel_weight,
            teacher_weight=args.teacher_weight,
            pairwise_weight=args.pairwise_weight,
            regularization_weight=args.regularization_weight,
            dense_teacher_weight=args.dense_teacher_weight,
            broad_train_weight=args.broad_train_weight,
            pairwise_negatives=args.pairwise_negatives,
        )
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                val_result = evaluate_residual_scores(
                    validation_rows,
                    model.score_many(validation_rows),
                )
            score = selection_score(
                val_result,
                dense_validation,
                family_penalty_weight=args.family_penalty_weight,
                broad_gap_weight=args.broad_gap_weight,
            )
            history.append({
                'epoch': epoch,
                'loss': float(loss.item()),
                'validation_score': score,
                'validation_summary': val_result['summary'],
                'validation_by_family': val_result['by_family'],
            })
            print(
                f'epoch={epoch} loss={loss.item():.6f} '
                f'val_score={score:.6f} '
                f"val_mrr={val_result['summary']['mrr']:.4f} "
                f"val_ndcg={val_result['summary']['ndcg_at_10']:.4f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    m98_json = args.score_cache.parent / 'm98_stage_b_ranking_calibration.json'
    m98_state: dict[str, Any] | None = None
    if m98_json.exists():
        import json

        m98_state = json.loads(m98_json.read_text(encoding='utf-8'))
    metrics = evaluate_all(residual_rows, model, m98_state=m98_state)
    output = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'score_cache': str(args.score_cache),
            'epochs': args.epochs,
            'learning_rate': args.learning_rate,
            'hidden_dim': args.hidden_dim,
            'residual_max': args.residual_max,
            'qrel_weight': args.qrel_weight,
            'teacher_weight': args.teacher_weight,
            'pairwise_weight': args.pairwise_weight,
            'regularization_weight': args.regularization_weight,
            'dense_teacher_weight': args.dense_teacher_weight,
            'family_penalty_weight': args.family_penalty_weight,
            'broad_gap_weight': args.broad_gap_weight,
            'broad_train_weight': args.broad_train_weight,
            'pairwise_negatives': args.pairwise_negatives,
            'seed': args.seed,
        },
        'feature_meta': feature_meta,
        'candidate_feature_meta': candidate_feature_meta,
        'data': {
            'rows': len(rows),
            'train_rows': len(group_residual_rows(residual_rows, 'train')),
            'validation_rows': len(group_residual_rows(residual_rows, 'validation')),
            'holdout_rows': len(group_residual_rows(residual_rows, 'holdout')),
            'eval_rows': len(group_residual_rows(residual_rows, 'eval')),
            'rows_by_family': mean_source_rows(residual_rows),
        },
        'training': {
            'elapsed_seconds': time.perf_counter() - started,
            'best_epoch': best_epoch,
            'best_validation_score': best_score,
            'history': history,
            'state_dict': {
                key: value.tolist()
                for key, value in model.state_dict().items()
            },
        },
        'metrics': metrics,
        'quick_eval': {
            run: compact_summary(metrics, 'eval', run)
            for run in [
                'bm25_dense_w2',
                'bm25_sae_w2',
                'm98_calibrated',
                'm99_candidate_residual',
            ]
            if run in metrics['eval']
        },
    }
    write_json(args.output_dir / 'm99_stage_b_candidate_residual.json', output)
    render_markdown(output, args.output_dir / 'summary.md')
    print(f'wrote M99 Stage-B candidate residual -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
