#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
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

from research_sae_common import LatentRecord, tokenize, write_json
from research_sae_m80_sparse_preservation import choose_device, load_dense_cache_split
from research_sae_m80_trainable_dense_student import ranking_metrics
from research_sae_m97_stage_a_cost_ranking import (
    DEFAULT_CORPUS_DIR,
    CandidateRow,
    compute_latent_idf,
    default_dense_cache_dirs,
    encode_latents,
    load_candidate_rows,
    load_selected_embedding_records,
    required_doc_ids,
    required_query_ids,
)


DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/m98-stage-b-ranking-calibration-v0')
DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/m96-k512-checkpoint-interp-v0/checkpoints/'
    'interp_alpha_0.35.pt',
)


@dataclass(frozen=True)
class RowFeatures:
    row_id: str
    split: str
    family: str
    labels: torch.Tensor
    bm25: torch.Tensor
    dense: torch.Tensor
    sae: torch.Tensor
    features: torch.Tensor


class StageBCalibrator(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.scale_head = nn.Linear(feature_dim, 1)
        self.cross_logit = nn.Parameter(torch.tensor(-2.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, row: RowFeatures) -> torch.Tensor:
        raw_scale = self.scale_head(row.features).squeeze(0) + self.bias
        sae_scale = F.softplus(raw_scale) + 1.0e-4
        cross = torch.sigmoid(self.cross_logit)
        return row.bm25 + sae_scale * row.sae + cross * row.bm25 * row.sae

    def score_many(self, rows: Sequence[RowFeatures]) -> list[torch.Tensor]:
        return [self(row) for row in rows]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M98 Stage-B BM25+SAE ranking-aware calibration.',
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--dense-cache-dir', type=Path, action='append', default=[])
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=240)
    parser.add_argument('--learning-rate', type=float, default=0.03)
    parser.add_argument('--teacher-weight', type=float, default=0.35)
    parser.add_argument('--qrel-weight', type=float, default=1.0)
    parser.add_argument('--dense-teacher-weight', type=float, default=2.0)
    parser.add_argument('--family-penalty-weight', type=float, default=0.25)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cache-scores', action='store_true')
    return parser.parse_args()


def saturate(score: float, tau: float) -> float:
    return score / (score + tau) if score > 0.0 else 0.0


def tensor_metrics(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    return ranking_metrics(scores.float().cpu(), labels.float().cpu())


def mean_dict(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    return {
        key: statistics.fmean(row.get(key, 0.0) for row in rows)
        for key in keys
    }


def load_rows(corpus_dir: Path) -> list[CandidateRow]:
    return load_candidate_rows(
        corpus_dir / 'candidate_rows.jsonl',
        split='all',
        max_rows=0,
    )


def sparse_doc_impacts(
    doc_latents: Sequence[LatentRecord],
    *,
    score_mode: str,
) -> dict[str, dict[int, float]]:
    idf = compute_latent_idf(doc_latents)
    output: dict[str, dict[int, float]] = {}
    for latent in doc_latents:
        norm = latent.norm or 1.0
        row: dict[int, float] = {}
        for dim, weight in zip(latent.dimensions, latent.weights):
            impact = float(weight)
            if score_mode in {'normalized_dot', 'normalized_idf_dot'}:
                impact /= norm
            if score_mode in {'idf_dot', 'normalized_idf_dot'}:
                impact *= idf.get(int(dim), 1.0)
            if impact > 0.0:
                row[int(dim)] = impact
        output[latent.record_id] = row
    return output


def sparse_score(query: LatentRecord, doc_impacts: dict[int, float]) -> float:
    score = 0.0
    for dim, weight in zip(query.dimensions, query.weights):
        score += float(weight) * doc_impacts.get(int(dim), 0.0)
    return score


def load_or_build_scores(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / 'm98_candidate_scores.pt'
    if args.cache_scores and cache_path.exists():
        return torch.load(cache_path, map_location='cpu', weights_only=False)

    rows = load_rows(args.corpus_dir)
    doc_ids = sorted(required_doc_ids(rows))
    query_ids = sorted(required_query_ids(rows))
    print(
        f'M98 selected rows={len(rows)} docs={len(doc_ids)} '
        f'queries={len(query_ids)}',
        flush=True,
    )
    dense_dirs = args.dense_cache_dir or default_dense_cache_dirs()
    queries = load_selected_embedding_records(
        args.corpus_dir / 'queries.jsonl',
        required_ids=set(query_ids),
    )
    query_text_by_id = {query.record_id: query.text for query in queries}
    device = choose_device(args.device)
    doc_vectors = load_dense_cache_split(
        dense_dirs,
        label='documents',
        required_ids=set(doc_ids),
        fill_limit=len(doc_ids),
    )
    query_vectors = load_dense_cache_split(
        dense_dirs,
        label='queries',
        required_ids=set(query_ids),
        fill_limit=len(query_ids),
    )
    started = time.perf_counter()
    print(f'[m96] encode all sparse latents from {args.checkpoint}', flush=True)
    doc_latents, meta = encode_latents(
        checkpoint=args.checkpoint,
        vectors_by_id=doc_vectors,
        ids=doc_ids,
        batch_size=args.batch_size,
        device=device,
    )
    query_latents, _ = encode_latents(
        checkpoint=args.checkpoint,
        vectors_by_id=query_vectors,
        ids=query_ids,
        batch_size=args.batch_size,
        device=device,
    )
    print(f'[m96] encoded in {time.perf_counter() - started:.1f}s', flush=True)
    doc_impacts = sparse_doc_impacts(doc_latents, score_mode=args.score_mode)
    query_by_id = {latent.record_id: latent for latent in query_latents}

    row_payloads: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if index and index % 500 == 0:
            print(f'scored rows={index}/{len(rows)}', flush=True)
        query = query_by_id[row.query_id]
        sae_scores = [
            sparse_score(query, doc_impacts[doc_id])
            for doc_id in row.doc_ids
        ]
        row_payloads.append({
            'row_id': row.row_id,
            'query_id': row.query_id,
            'split': row.split,
            'family': row.source_family,
            'query_text': query_text_by_id.get(row.query_id, ''),
            'labels': list(row.labels),
            'bm25': list(row.bm25_scores),
            'dense': list(row.dense_scores),
            'sae': sae_scores,
        })
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'checkpoint': str(args.checkpoint),
        'meta': meta,
        'rows': row_payloads,
    }
    torch.save(payload, cache_path)
    return payload


def positive_median(rows: Sequence[dict[str, Any]], key: str) -> float:
    values = [
        float(value)
        for row in rows
        for value in row[key]
        if float(value) > 0.0 and math.isfinite(float(value))
    ]
    return max(statistics.median(values), 1.0e-9) if values else 1.0


def distribution_features(values: Sequence[float]) -> list[float]:
    positive = sorted((float(value) for value in values if value > 0.0), reverse=True)
    total = sum(positive)
    if not positive or total <= 0.0:
        return [0.0, 0.0, 0.0, 0.0]
    top1 = positive[0]
    top5 = sum(positive[:5])
    probs = [value / total for value in positive]
    entropy = -sum(prob * math.log(max(prob, 1.0e-12)) for prob in probs)
    entropy /= math.log(len(probs) + 1.0)
    return [
        top1,
        top1 / max(top5, 1.0e-9),
        top5 / total,
        entropy,
    ]


def build_feature_rows(payload: dict[str, Any]) -> tuple[list[RowFeatures], dict[str, Any]]:
    raw_rows = payload['rows']
    tau = {
        'bm25': positive_median(raw_rows, 'bm25'),
        'dense': positive_median(raw_rows, 'dense'),
        'sae': positive_median(raw_rows, 'sae'),
    }
    feature_vectors: list[list[float]] = []
    interim: list[dict[str, Any]] = []
    for row in raw_rows:
        bm25 = [saturate(float(value), tau['bm25']) for value in row['bm25']]
        dense = [saturate(float(value), tau['dense']) for value in row['dense']]
        sae = [saturate(float(value), tau['sae']) for value in row['sae']]
        query_len = len(tokenize(row.get('query_text') or ''))
        features = [
            math.log1p(query_len),
            *distribution_features(bm25),
            *distribution_features(sae),
            statistics.fmean(bm25) if bm25 else 0.0,
            statistics.fmean(sae) if sae else 0.0,
        ]
        feature_vectors.append(features)
        interim.append({
            **row,
            'bm25_norm': bm25,
            'dense_norm': dense,
            'sae_norm': sae,
        })

    train_indices = [
        index for index, row in enumerate(interim)
        if row['split'] == 'train'
    ]
    dim = len(feature_vectors[0])
    means = []
    stds = []
    for col in range(dim):
        values = [feature_vectors[index][col] for index in train_indices]
        mean = statistics.fmean(values)
        std = statistics.pstdev(values) or 1.0
        means.append(mean)
        stds.append(std)

    rows: list[RowFeatures] = []
    for raw, features in zip(interim, feature_vectors):
        normalized = [
            (value - mean) / std
            for value, mean, std in zip(features, means, stds)
        ]
        rows.append(RowFeatures(
            row_id=str(raw['row_id']),
            split=str(raw['split']),
            family=str(raw['family']),
            labels=torch.tensor(raw['labels'], dtype=torch.float32),
            bm25=torch.tensor(raw['bm25_norm'], dtype=torch.float32),
            dense=torch.tensor(raw['dense_norm'], dtype=torch.float32),
            sae=torch.tensor(raw['sae_norm'], dtype=torch.float32),
            features=torch.tensor(normalized, dtype=torch.float32),
        ))
    return rows, {'tau': tau, 'feature_mean': means, 'feature_std': stds}


def qrel_target(labels: torch.Tensor) -> torch.Tensor:
    target = labels.clamp_min(0.0)
    if float(target.sum().item()) <= 0.0:
        target = torch.ones_like(labels)
    return target / target.sum()


def teacher_target(row: RowFeatures, dense_weight: float) -> torch.Tensor:
    teacher = row.bm25 + dense_weight * row.dense
    return torch.softmax(teacher.detach(), dim=0)


def train_loss(
    model: StageBCalibrator,
    rows: Sequence[RowFeatures],
    *,
    qrel_weight: float,
    teacher_weight: float,
    dense_teacher_weight: float,
) -> torch.Tensor:
    losses = []
    for row in rows:
        scores = model(row)
        log_probs = torch.log_softmax(scores, dim=0)
        qtarget = qrel_target(row.labels).to(scores.device)
        dtarget = teacher_target(row, dense_teacher_weight).to(scores.device)
        qloss = -(qtarget * log_probs).sum()
        tloss = F.kl_div(log_probs, dtarget, reduction='sum')
        losses.append(qrel_weight * qloss + teacher_weight * tloss)
    return torch.stack(losses).mean()


def group_rows(rows: Sequence[RowFeatures], split: str) -> list[RowFeatures]:
    if split == 'eval':
        return [row for row in rows if row.split != 'train']
    return [row for row in rows if row.split == split]


def evaluate_scores(
    rows: Sequence[RowFeatures],
    scores_by_row: Sequence[torch.Tensor],
) -> dict[str, Any]:
    metrics = [
        tensor_metrics(scores, row.labels)
        for row, scores in zip(rows, scores_by_row)
    ]
    by_family: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row, metric in zip(rows, metrics):
        by_family[row.family].append(metric)
    return {
        'summary': mean_dict(metrics),
        'by_family': {
            family: mean_dict(values)
            for family, values in sorted(by_family.items())
        },
    }


def fixed_scores(rows: Sequence[RowFeatures], run: str) -> list[torch.Tensor]:
    if run == 'bm25':
        return [row.bm25 for row in rows]
    if run == 'dense':
        return [row.dense for row in rows]
    if run == 'sae':
        return [row.sae for row in rows]
    if run.startswith('bm25_dense_w'):
        weight = float(run.removeprefix('bm25_dense_w'))
        return [row.bm25 + weight * row.dense for row in rows]
    if run.startswith('bm25_sae_w'):
        weight = float(run.removeprefix('bm25_sae_w'))
        return [row.bm25 + weight * row.sae for row in rows]
    raise ValueError(f'unknown fixed run: {run}')


def evaluate_all(
    rows: Sequence[RowFeatures],
    model: StageBCalibrator | None,
) -> dict[str, Any]:
    runs = [
        'bm25',
        'dense',
        'sae',
        'bm25_dense_w1',
        'bm25_dense_w2',
        'bm25_sae_w0.5',
        'bm25_sae_w1',
        'bm25_sae_w2',
    ]
    output: dict[str, Any] = {}
    for split in ['train', 'validation', 'holdout', 'eval']:
        split_rows = group_rows(rows, split)
        output[split] = {}
        for run in runs:
            output[split][run] = evaluate_scores(split_rows, fixed_scores(split_rows, run))
        if model is not None:
            with torch.no_grad():
                output[split]['m98_calibrated'] = evaluate_scores(
                    split_rows,
                    model.score_many(split_rows),
                )
    return output


def selection_score(result: dict[str, Any], *, family_penalty_weight: float) -> float:
    summary = result['summary']
    base = (
        summary['ndcg_at_10']
        + 0.5 * summary['mrr']
        + 0.25 * summary['recall_at_10']
    )
    family_values = [
        fam['ndcg_at_10'] + 0.5 * fam['mrr'] + 0.25 * fam['recall_at_10']
        for fam in result['by_family'].values()
    ]
    worst = min(family_values) if family_values else base
    return base - family_penalty_weight * max(0.0, base - worst)


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M98 Stage-B Ranking Calibration Report',
        '',
        'M98A trains a runtime-safe BM25+SAE calibrator over the full M81 ',
        'candidate surface. Dense scores are used only as a training/control ',
        'teacher; runtime scores use BM25 and SAE only.',
        '',
        '## Data',
        '',
    ]
    data = payload['data']
    for key in ['rows', 'train_rows', 'validation_rows', 'holdout_rows', 'eval_rows']:
        lines.append(f'- `{key}`: `{data[key]}`')
    lines.extend([
        '',
        '## Eval Summary',
        '',
        '| Run | Recall@10 | MRR | NDCG@10 |',
        '| --- | ---: | ---: | ---: |',
    ])
    eval_runs = payload['metrics']['eval']
    preferred = [
        'bm25',
        'dense',
        'bm25_dense_w1',
        'bm25_dense_w2',
        'bm25_sae_w1',
        'bm25_sae_w2',
        'm98_calibrated',
        'sae',
    ]
    for run in preferred:
        if run not in eval_runs:
            continue
        row = eval_runs[run]['summary']
        lines.append(
            f"| `{run}` | {row['recall_at_10']:.4f} | "
            f"{row['mrr']:.4f} | {row['ndcg_at_10']:.4f} |"
        )
    lines.extend([
        '',
        '## Eval By Family',
        '',
        '| Family | Run | Recall@10 | MRR | NDCG@10 |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for family in sorted(eval_runs['bm25']['by_family']):
        for run in ['bm25_dense_w2', 'bm25_sae_w2', 'm98_calibrated']:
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
        f"- `teacher_weight`: `{payload['config']['teacher_weight']}`",
        f"- `dense_teacher_weight`: `{payload['config']['dense_teacher_weight']}`",
        '',
        '## Decision Notes',
        '',
        '- This is Stage-B ranking calibration, not Stage-A encoder training.',
        '- This does not use dense at runtime.',
        '- If M98 calibrated cannot beat fixed `bm25_sae_w2` on eval, the ',
        '  next Stage-B model step should train query atoms or add a stronger ',
        '  pairwise/listwise model, not just tune scalar fusion.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    payload = load_or_build_scores(args)
    rows, feature_meta = build_feature_rows(payload)
    train_rows = group_rows(rows, 'train')
    validation_rows = group_rows(rows, 'validation')
    feature_dim = len(rows[0].features)
    model = StageBCalibrator(feature_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_score = float('-inf')
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = train_loss(
            model,
            train_rows,
            qrel_weight=args.qrel_weight,
            teacher_weight=args.teacher_weight,
            dense_teacher_weight=args.dense_teacher_weight,
        )
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                val_result = evaluate_scores(
                    validation_rows,
                    model.score_many(validation_rows),
                )
            score = selection_score(
                val_result,
                family_penalty_weight=args.family_penalty_weight,
            )
            history.append({
                'epoch': epoch,
                'loss': float(loss.item()),
                'validation_score': score,
                'validation_summary': val_result['summary'],
            })
            print(
                f'epoch={epoch} loss={loss.item():.6f} '
                f'val_score={score:.6f} '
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
    metrics = evaluate_all(rows, model)
    output = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'corpus_dir': str(args.corpus_dir),
            'checkpoint': str(args.checkpoint),
            'epochs': args.epochs,
            'learning_rate': args.learning_rate,
            'teacher_weight': args.teacher_weight,
            'qrel_weight': args.qrel_weight,
            'dense_teacher_weight': args.dense_teacher_weight,
            'family_penalty_weight': args.family_penalty_weight,
        },
        'feature_meta': feature_meta,
        'data': {
            'rows': len(rows),
            'train_rows': len(train_rows),
            'validation_rows': len(validation_rows),
            'holdout_rows': len(group_rows(rows, 'holdout')),
            'eval_rows': len(group_rows(rows, 'eval')),
        },
        'training': {
            'best_epoch': best_epoch,
            'best_validation_score': best_score,
            'history': history,
            'state_dict': {
                key: value.tolist()
                for key, value in model.state_dict().items()
            },
        },
        'metrics': metrics,
    }
    write_json(args.output_dir / 'm98_stage_b_ranking_calibration.json', output)
    render_markdown(output, args.output_dir / 'summary.md')
    print(f'wrote M98 Stage-B calibration -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
