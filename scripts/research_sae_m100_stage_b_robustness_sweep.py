#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m98_stage_b_ranking_calibration import (
    build_feature_rows,
    evaluate_scores,
    fixed_scores,
)
from research_sae_m99_stage_b_candidate_residual import (
    DEFAULT_SCORE_CACHE,
    CandidateResidualRanker,
    ResidualRow,
    build_residual_rows,
    evaluate_all,
    evaluate_fixed,
    evaluate_residual_scores,
    group_residual_rows,
    load_payload,
    selection_score,
    train_loss,
)


DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/m100-stage-b-robustness-sweep-v0')


@dataclass(frozen=True)
class Variant:
    name: str
    seed: int
    learning_rate: float
    hidden_dim: int
    residual_max: float
    qrel_weight: float
    teacher_weight: float
    pairwise_weight: float
    regularization_weight: float
    broad_train_weight: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M100 robustness sweep for the M99 Stage-B ranker.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--score-cache', type=Path, default=DEFAULT_SCORE_CACHE)
    parser.add_argument('--epochs', type=int, default=220)
    parser.add_argument('--min-epochs', type=int, default=80)
    parser.add_argument('--patience', type=int, default=70)
    parser.add_argument('--dense-teacher-weight', type=float, default=2.0)
    parser.add_argument('--family-penalty-weight', type=float, default=0.25)
    parser.add_argument('--broad-gap-weight', type=float, default=0.35)
    parser.add_argument('--pairwise-negatives', type=int, default=32)
    return parser.parse_args()


def variants() -> list[Variant]:
    return [
        Variant(
            name='baseline_seed123',
            seed=123,
            learning_rate=0.006,
            hidden_dim=48,
            residual_max=0.20,
            qrel_weight=0.80,
            teacher_weight=0.45,
            pairwise_weight=0.35,
            regularization_weight=0.015,
            broad_train_weight=1.25,
        ),
        Variant(
            name='conservative_residual',
            seed=101,
            learning_rate=0.005,
            hidden_dim=40,
            residual_max=0.12,
            qrel_weight=0.80,
            teacher_weight=0.45,
            pairwise_weight=0.35,
            regularization_weight=0.035,
            broad_train_weight=1.25,
        ),
        Variant(
            name='no_broad_weight',
            seed=102,
            learning_rate=0.006,
            hidden_dim=48,
            residual_max=0.20,
            qrel_weight=0.80,
            teacher_weight=0.45,
            pairwise_weight=0.35,
            regularization_weight=0.015,
            broad_train_weight=1.0,
        ),
    ]


def train_variant(
    variant: Variant,
    rows: Sequence[ResidualRow],
    args: argparse.Namespace,
) -> tuple[CandidateResidualRanker, dict[str, Any]]:
    torch.manual_seed(variant.seed)
    train_rows = group_residual_rows(rows, 'train')
    validation_rows = group_residual_rows(rows, 'validation')
    dense_validation = evaluate_fixed(validation_rows, 'bm25_dense_w2')
    model = CandidateResidualRanker(
        query_feature_dim=len(rows[0].base.features),
        candidate_feature_dim=rows[0].candidate_features.shape[1],
        hidden_dim=variant.hidden_dim,
        residual_max=variant.residual_max,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=variant.learning_rate)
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
            qrel_weight=variant.qrel_weight,
            teacher_weight=variant.teacher_weight,
            pairwise_weight=variant.pairwise_weight,
            regularization_weight=variant.regularization_weight,
            dense_teacher_weight=args.dense_teacher_weight,
            broad_train_weight=variant.broad_train_weight,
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
            })
            print(
                f"{variant.name} epoch={epoch} loss={loss.item():.6f} "
                f"val_score={score:.6f} "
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
            elif epoch >= args.min_epochs and epoch - best_epoch >= args.patience:
                print(
                    f'{variant.name} early_stop epoch={epoch} '
                    f'best_epoch={best_epoch}',
                    flush=True,
                )
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        'best_epoch': best_epoch,
        'best_validation_score': best_score,
        'elapsed_seconds': time.perf_counter() - started,
        'history': history,
        'state_dict': {
            key: value.tolist()
            for key, value in model.state_dict().items()
        },
    }


def metric_row(metrics: dict[str, Any], split: str, run: str) -> dict[str, float]:
    summary = metrics[split][run]['summary']
    return {
        'recall_at_10': summary['recall_at_10'],
        'mrr': summary['mrr'],
        'ndcg_at_10': summary['ndcg_at_10'],
    }


def broad_row(metrics: dict[str, Any], run: str) -> dict[str, float]:
    return metrics['eval'][run]['by_family']['broad_generated_query_surface']


def load_m98_state(score_cache: Path) -> dict[str, Any] | None:
    path = score_cache.parent / 'm98_stage_b_ranking_calibration.json'
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M100 Stage-B Robustness Sweep Report',
        '',
        'M100 checks whether the M99 candidate-level residual ranker is robust ',
        'across seed and conservative-capacity variants.',
        '',
        '## Summary Matrix',
        '',
        '| Variant | Best Epoch | Eval Recall@10 | Eval MRR | Eval NDCG@10 | '
        'Holdout NDCG@10 | Broad MRR | Broad NDCG@10 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for result in payload['variants']:
        metrics = result['metrics']
        eval_summary = metric_row(metrics, 'eval', 'm100_candidate_residual')
        holdout_summary = metric_row(metrics, 'holdout', 'm100_candidate_residual')
        broad = broad_row(metrics, 'm100_candidate_residual')
        lines.append(
            f"| `{result['name']}` | {result['training']['best_epoch']} | "
            f"{eval_summary['recall_at_10']:.4f} | {eval_summary['mrr']:.4f} | "
            f"{eval_summary['ndcg_at_10']:.4f} | "
            f"{holdout_summary['ndcg_at_10']:.4f} | "
            f"{broad['mrr']:.4f} | {broad['ndcg_at_10']:.4f} |"
        )

    controls = payload['controls']
    lines.extend([
        '',
        '## Controls',
        '',
        '| Run | Eval Recall@10 | Eval MRR | Eval NDCG@10 |',
        '| --- | ---: | ---: | ---: |',
    ])
    for name, metrics in controls.items():
        row = metrics['eval']
        lines.append(
            f"| `{name}` | {row['recall_at_10']:.4f} | "
            f"{row['mrr']:.4f} | {row['ndcg_at_10']:.4f} |"
        )
    lines.extend([
        '',
        '## Decision Notes',
        '',
        '- This sweep is still candidate-surface ranking.',
        '- Dense scores remain training/control signals only.',
        '- If multiple variants stay above M98 on holdout and broad-generated ',
        '  metrics, M99 is robust enough to become the Stage-B mainline.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = load_payload(args)
    rows, feature_meta = build_feature_rows(payload)
    residual_rows, candidate_feature_meta = build_residual_rows(rows)
    m98_state = load_m98_state(args.score_cache)
    eval_rows = [row.base for row in group_residual_rows(residual_rows, 'eval')]
    controls = {
        run: evaluate_scores(eval_rows, fixed_scores(eval_rows, run))['summary']
        for run in ['bm25_dense_w2', 'bm25_sae_w2']
    }
    if m98_state is not None:
        controls['m98_calibrated'] = m98_state['metrics']['eval'][
            'm98_calibrated'
        ]['summary']

    outputs = []
    for variant in variants():
        model, training = train_variant(variant, residual_rows, args)
        metrics = evaluate_all(residual_rows, model, m98_state=m98_state)
        renamed_metrics = {}
        for split, runs in metrics.items():
            renamed_runs = dict(runs)
            renamed_runs['m100_candidate_residual'] = renamed_runs.pop(
                'm99_candidate_residual'
            )
            renamed_metrics[split] = renamed_runs
        outputs.append({
            'name': variant.name,
            'config': variant.__dict__,
            'training': training,
            'metrics': renamed_metrics,
        })

    output = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'feature_meta': feature_meta,
        'candidate_feature_meta': candidate_feature_meta,
        'controls': controls,
        'variants': outputs,
    }
    write_json(args.output_dir / 'm100_stage_b_robustness_sweep.json', output)
    render_markdown(output, args.output_dir / 'summary.md')
    print(f'wrote M100 robustness sweep -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
