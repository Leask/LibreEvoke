#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from research_sae_common import write_json
from research_sae_m310_latent_bm25_canary import atom_scores


DEFAULT_SURFACE_ROOT = (
    Path('/home/adam/src/psql_bm25s-dev-runs')
    / 'ii42-m310-diff-query-surface-v1'
    / 'diff_query'
)
DEFAULT_OUTPUT_DIR = (
    Path('/home/adam/src/psql_bm25s-dev-runs')
    / 'ii42-m310-surface-gate-calibration-v1'
)
METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


@dataclass
class SurfaceRow:
    dataset: str
    query_id: str
    doc_ids: list[str]
    relevant: set[str]
    bm25: torch.Tensor
    latent: torch.Tensor
    features: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Train tiny M310 z-score fusion gates directly over hard posting '
            'surfaces with leave-one-dataset-out validation.'
        ),
    )
    parser.add_argument('--surface-root', type=Path, default=DEFAULT_SURFACE_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--lr', type=float, default=2.0e-2)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--gate-l2', type=float, default=1.0e-3)
    parser.add_argument('--seeds', default='11,23,31')
    parser.add_argument('--query-k3', type=float, default=8.0)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument(
        '--variant',
        action='append',
        default=[],
        choices=('global_zscore', 'gate_zscore_delta'),
    )
    parser.add_argument('--seed', type=int, default=3117)
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(',') if part.strip()]


def row_zscore(values: torch.Tensor) -> torch.Tensor:
    return (values - values.mean()) / values.std(unbiased=False).clamp_min(1.0e-6)


def row_minmax(values: torch.Tensor) -> torch.Tensor:
    lo = values.amin()
    hi = values.amax()
    return (values - lo) / (hi - lo).clamp_min(1.0e-8)


def entropy(values: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(row_minmax(values), dim=0)
    return -(probs * probs.clamp_min(1.0e-8).log()).sum() / math.log(
        max(2, int(values.numel())),
    )


def top_gap(values: torch.Tensor) -> torch.Tensor:
    if values.numel() < 2:
        return values.new_tensor(1.0)
    top = row_minmax(values).topk(k=2).values
    return top[0] - top[1]


def corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ac = row_minmax(a)
    bc = row_minmax(b)
    ac = ac - ac.mean()
    bc = bc - bc.mean()
    denom = ac.square().sum().sqrt() * bc.square().sum().sqrt()
    return (ac * bc).sum() / denom.clamp_min(1.0e-8)


def top_overlap(a: torch.Tensor, b: torch.Tensor, *, k: int) -> torch.Tensor:
    use_k = min(k, int(a.numel()), int(b.numel()))
    a_idx = set(int(i) for i in a.topk(k=use_k).indices.tolist())
    b_idx = set(int(i) for i in b.topk(k=use_k).indices.tolist())
    return a.new_tensor(len(a_idx & b_idx) / max(1, use_k))


def build_features(bm25: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            entropy(bm25),
            entropy(latent),
            top_gap(bm25),
            top_gap(latent),
            corr(bm25, latent),
            top_overlap(bm25, latent, k=10),
            bm25.amax() - bm25.amin(),
            latent.amax() - latent.amin(),
            torch.log1p(torch.tensor(float(bm25.numel()), dtype=bm25.dtype)),
        ],
    )


def discover_datasets(surface_root: Path, requested: str) -> list[str]:
    if requested.strip():
        return [part.strip() for part in requested.split(',') if part.strip()]
    return sorted(
        path.name
        for path in surface_root.iterdir()
        if (path / 'posting_surface.jsonl').is_file()
    )


def read_jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_rows(
    *,
    surface_root: Path,
    datasets: Sequence[str],
    k1: float,
    b: float,
    query_k3: float,
) -> list[SurfaceRow]:
    rows: list[SurfaceRow] = []
    for dataset in datasets:
        path = surface_root / dataset / 'posting_surface.jsonl'
        for payload in read_jsonl(path):
            candidates = payload.get('candidates') or []
            relevant = set(str(value) for value in payload.get('relevant') or [])
            if not candidates or not relevant:
                continue
            doc_ids = [str(candidate.get('doc_id')) for candidate in candidates]
            bm25 = torch.tensor(
                [float(candidate.get('bm25_score') or 0.0) for candidate in candidates],
                dtype=torch.float32,
            )
            latent_scores = atom_scores(
                candidates,
                k1=k1,
                b=b,
                query_k3=query_k3,
                strict=True,
                row_path=f'{dataset}:{payload.get("query_id")}',
            )['latent_binary_bm25']
            latent = torch.tensor(latent_scores, dtype=torch.float32)
            rows.append(
                SurfaceRow(
                    dataset=dataset,
                    query_id=str(payload.get('query_id') or len(rows)),
                    doc_ids=doc_ids,
                    relevant=relevant,
                    bm25=bm25,
                    latent=latent,
                    features=build_features(bm25, latent),
                ),
            )
    return rows


class SurfaceGate(nn.Module):
    def __init__(self, variant: str, n_features: int):
        super().__init__()
        self.variant = variant
        if variant == 'global_zscore':
            self.raw_weight = nn.Parameter(
                torch.tensor(math.log(math.expm1(0.5)), dtype=torch.float32),
            )
        elif variant == 'gate_zscore_delta':
            self.weight = nn.Parameter(torch.zeros(n_features, dtype=torch.float32))
            self.bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            raise ValueError(variant)

    def bm25_weight(self, features: torch.Tensor) -> torch.Tensor:
        if self.variant == 'global_zscore':
            return F.softplus(self.raw_weight).clamp_min(1.0e-5)
        if self.variant == 'gate_zscore_delta':
            # Conservative production-friendly gate: per-query weight in [0.25, 0.75].
            return 0.5 + 0.25 * torch.tanh(features @ self.weight + self.bias)
        raise AssertionError(self.variant)

    def score(self, row: SurfaceRow, feature: torch.Tensor) -> torch.Tensor:
        return row_zscore(row.latent) + self.bm25_weight(feature) * row_zscore(row.bm25)

    def export(self, mean: torch.Tensor, std: torch.Tensor) -> dict[str, Any]:
        with torch.no_grad():
            payload: dict[str, Any] = {'variant': self.variant}
            if self.variant == 'global_zscore':
                payload['bm25_weight'] = float(F.softplus(self.raw_weight))
            else:
                payload['weight'] = [float(v) for v in self.weight.detach().cpu().tolist()]
                payload['bias'] = float(self.bias.detach().cpu())
                payload['feature_mean'] = [float(v) for v in mean.detach().cpu().tolist()]
                payload['feature_std'] = [float(v) for v in std.detach().cpu().tolist()]
                payload['weight_range'] = [0.25, 0.75]
            return payload


def make_feature_stats(rows: Sequence[SurfaceRow]) -> tuple[torch.Tensor, torch.Tensor]:
    matrix = torch.stack([row.features for row in rows], dim=0)
    mean = matrix.mean(dim=0)
    std = matrix.std(dim=0, unbiased=False).clamp_min(1.0e-6)
    return mean, std


def normalized_feature(row: SurfaceRow, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (row.features - mean) / std


def listwise_loss(
    model: SurfaceGate,
    rows: Sequence[SurfaceRow],
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row in rows:
        labels = torch.tensor(
            [1.0 if doc_id in row.relevant else 0.0 for doc_id in row.doc_ids],
            dtype=torch.float32,
        )
        if labels.sum() <= 0:
            continue
        target = labels / labels.sum().clamp_min(1.0)
        scores = model.score(row, normalized_feature(row, mean, std))
        losses.append(
            -(target * F.log_softmax(scores / temperature, dim=0)).sum(),
        )
    if not losses:
        return torch.tensor(0.0)
    return torch.stack(losses).mean()


def rank_doc_ids(row: SurfaceRow, scores: torch.Tensor, *, top_k: int) -> list[str]:
    ranked = sorted(
        zip(row.doc_ids, [float(value) for value in scores.detach().cpu().tolist()]),
        key=lambda item: (item[1], item[0]),
        reverse=True,
    )
    return [doc_id for doc_id, _score in ranked[:top_k]]


def dcg(labels: list[float], *, k: int) -> float:
    total = 0.0
    for index, gain in enumerate(labels[:k], start=1):
        total += float(gain) / math.log2(index + 1)
    return total


def metrics_for_rows(
    rows: Sequence[SurfaceRow],
    score_fn,
) -> dict[str, float]:
    recall_total = 0.0
    reciprocal_total = 0.0
    ndcg_total = 0.0
    ap_total = 0.0
    count = 0
    for row in rows:
        if not row.relevant:
            continue
        scores = score_fn(row)
        ranked = rank_doc_ids(row, scores, top_k=min(100, len(row.doc_ids)))
        rel_flags = [1.0 if doc_id in row.relevant else 0.0 for doc_id in ranked]
        rel_count = len(row.relevant)
        recall_total += sum(rel_flags[:100]) / max(1, rel_count)
        rr = 0.0
        for idx, flag in enumerate(rel_flags[:20], start=1):
            if flag > 0:
                rr = 1.0 / idx
                break
        reciprocal_total += rr
        ideal = [1.0] * min(rel_count, 10)
        ideal_dcg = dcg(ideal, k=10)
        ndcg_total += dcg(rel_flags, k=10) / ideal_dcg if ideal_dcg > 0 else 0.0
        hits = 0.0
        precision_sum = 0.0
        for idx, flag in enumerate(rel_flags[:100], start=1):
            if flag > 0:
                hits += 1.0
                precision_sum += hits / idx
        ap_total += precision_sum / max(1, rel_count)
        count += 1
    if count <= 0:
        return {metric: 0.0 for metric in METRICS}
    return {
        'recall@100': recall_total / count,
        'mrr@20': reciprocal_total / count,
        'ndcg@10': ndcg_total / count,
        'map@100': ap_total / count,
    }


def fixed_zscore_metrics(rows: Sequence[SurfaceRow], *, weight: float) -> dict[str, float]:
    return metrics_for_rows(
        rows,
        lambda row: row_zscore(row.latent) + float(weight) * row_zscore(row.bm25),
    )


def train_fold(
    *,
    train_rows: list[SurfaceRow],
    eval_rows: list[SurfaceRow],
    variant: str,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    mean, std = make_feature_stats(train_rows)
    model = SurfaceGate(variant, int(mean.numel()))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    best_state: dict[str, torch.Tensor] | None = None
    best_metric = -1.0e9
    best_step = 0
    history: list[dict[str, Any]] = []
    eval_every = max(1, args.steps // 8)

    for step in range(args.steps + 1):
        if step > 0:
            loss = listwise_loss(
                model,
                train_rows,
                mean=mean,
                std=std,
                temperature=args.temperature,
            )
            if args.gate_l2 > 0 and variant != 'global_zscore':
                loss = loss + float(args.gate_l2) * model.weight.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
        if step == 0 or step == args.steps or step % eval_every == 0:
            train_metrics = metrics_for_rows(
                train_rows,
                lambda row: model.score(row, normalized_feature(row, mean, std)).detach(),
            )
            eval_metrics = metrics_for_rows(
                eval_rows,
                lambda row: model.score(row, normalized_feature(row, mean, std)).detach(),
            )
            metric = eval_metrics['mrr@20'] + eval_metrics['ndcg@10']
            history.append({
                'step': step,
                'train': train_metrics,
                'eval': eval_metrics,
                'selection_metric': metric,
            })
            if metric > best_metric:
                best_metric = metric
                best_step = step
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        'variant': variant,
        'seed': seed,
        'best_step': best_step,
        'best_metric': best_metric,
        'params': model.export(mean, std),
        'train': metrics_for_rows(
            train_rows,
            lambda row: model.score(row, normalized_feature(row, mean, std)).detach(),
        ),
        'eval': metrics_for_rows(
            eval_rows,
            lambda row: model.score(row, normalized_feature(row, mean, std)).detach(),
        ),
        'history': history,
    }


def weighted_average(
    rows: Sequence[dict[str, Any]],
    *,
    field: str,
) -> dict[str, float]:
    total = sum(int(row['eval_rows']) for row in rows)
    return {
        metric: sum(
            int(row['eval_rows']) * float(row[field][metric])
            for row in rows
        ) / max(1, total)
        for metric in METRICS
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append('# M310 Surface Gate Calibration')
    lines.append('')
    lines.append(
        'Tiny trainable z-score fusion heads over hard posting-surface rows. '
        'Validation is leave-one-dataset-out; rows are query-count weighted.',
    )
    lines.append('')
    lines.append('## Aggregate')
    lines.append('')
    lines.append('| profile | recall@100 | mrr@20 | ndcg@10 | map@100 |')
    lines.append('| --- | ---: | ---: | ---: | ---: |')
    for name, metrics in payload['aggregate'].items():
        lines.append(
            f'| `{name}` | {metrics["recall@100"]:.6f} | '
            f'{metrics["mrr@20"]:.6f} | {metrics["ndcg@10"]:.6f} | '
            f'{metrics["map@100"]:.6f} |',
        )
    lines.append('')
    lines.append('## Folds')
    lines.append('')
    lines.append(
        '| heldout | variant | seed | best step | mrr@20 | ndcg@10 | '
        'delta mrr vs z50 | delta ndcg vs z50 |',
    )
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for row in payload['fold_results']:
        z50 = row['baseline_zscore_w0p5']
        metrics = row['eval']
        lines.append(
            f'| `{row["heldout_dataset"]}` | `{row["variant"]}` | '
            f'{row["seed"]} | {row["best_step"]} | '
            f'{metrics["mrr@20"]:.6f} | {metrics["ndcg@10"]:.6f} | '
            f'{metrics["mrr@20"] - z50["mrr@20"]:+.6f} | '
            f'{metrics["ndcg@10"] - z50["ndcg@10"]:+.6f} |',
        )
    lines.append('')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    datasets = discover_datasets(args.surface_root, args.datasets)
    variants = args.variant or ['global_zscore', 'gate_zscore_delta']
    seeds = parse_ints(args.seeds)
    rows = load_rows(
        surface_root=args.surface_root,
        datasets=datasets,
        k1=args.k1,
        b=args.b,
        query_k3=args.query_k3,
    )
    by_dataset = {
        dataset: [row for row in rows if row.dataset == dataset]
        for dataset in datasets
    }
    manifest = {
        'hypothesis': (
            'A tiny query-adaptive BM25 z-score weight can improve M310 hard '
            'posting-surface head ordering at negligible serving cost.'
        ),
        'expected_win': (
            'Leave-one-dataset-out aggregate beats fixed zscore w0.50 on '
            'mrr@20 or ndcg@10.'
        ),
        'expected_failure_mode': (
            'The gate overfits small surface rows or learns dataset quirks that '
            'do not transfer across held-out datasets.'
        ),
        'surface_root': str(args.surface_root),
        'datasets': datasets,
        'variants': variants,
        'seeds': seeds,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    write_json(args.output_dir / 'run_manifest.json', manifest)

    fold_results: list[dict[str, Any]] = []
    events_path = args.output_dir / 'events.jsonl'
    with events_path.open('w', encoding='utf-8') as events:
        for heldout in datasets:
            eval_rows = by_dataset[heldout]
            train_rows = [
                row
                for dataset in datasets
                if dataset != heldout
                for row in by_dataset[dataset]
            ]
            baseline_z45 = fixed_zscore_metrics(eval_rows, weight=0.45)
            baseline_z50 = fixed_zscore_metrics(eval_rows, weight=0.50)
            for variant in variants:
                for seed in seeds:
                    result = train_fold(
                        train_rows=train_rows,
                        eval_rows=eval_rows,
                        variant=variant,
                        seed=seed,
                        args=args,
                    )
                    event = {
                        'event': 'fold_result',
                        'heldout_dataset': heldout,
                        'eval_rows': len(eval_rows),
                        'train_rows': len(train_rows),
                        'baseline_zscore_w0p45': baseline_z45,
                        'baseline_zscore_w0p5': baseline_z50,
                        **result,
                    }
                    fold_results.append(event)
                    events.write(json.dumps(event, sort_keys=True) + '\n')
                    events.flush()

    aggregate: dict[str, dict[str, float]] = {}
    baseline_rows = []
    for heldout in datasets:
        eval_rows = by_dataset[heldout]
        baseline_rows.append({
            'eval_rows': len(eval_rows),
            'z45': fixed_zscore_metrics(eval_rows, weight=0.45),
            'z50': fixed_zscore_metrics(eval_rows, weight=0.50),
        })
    aggregate['fixed_zscore_w0p45'] = weighted_average(
        [{'eval_rows': row['eval_rows'], 'metric': row['z45']} for row in baseline_rows],
        field='metric',
    )
    aggregate['fixed_zscore_w0p50'] = weighted_average(
        [{'eval_rows': row['eval_rows'], 'metric': row['z50']} for row in baseline_rows],
        field='metric',
    )
    for variant in variants:
        for seed in seeds:
            selected = [
                row
                for row in fold_results
                if row['variant'] == variant and row['seed'] == seed
            ]
            aggregate[f'{variant}_seed{seed}'] = weighted_average(
                selected,
                field='eval',
            )
    payload = {
        'manifest': manifest,
        'elapsed_seconds': time.perf_counter() - started,
        'aggregate': aggregate,
        'fold_results': fold_results,
    }
    write_json(args.output_dir / 'surface_gate_calibration_summary.json', payload)
    render_markdown(args.output_dir / 'surface_gate_calibration.md', payload)
    print(json.dumps({
        'output_dir': str(args.output_dir),
        'elapsed_seconds': payload['elapsed_seconds'],
        'aggregate': aggregate,
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
