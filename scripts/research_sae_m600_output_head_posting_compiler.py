#!/usr/bin/env python3
"""M600 output-head / posting-compiler validation.

M600 deliberately narrows the M551 dense-row machinery into one question:
can a frozen dense root plus a trainable output head preserve dense-derived
posting geometry while improving candidate-set teacher fit?

Training stays qrels-free.  Qrels are used only for retrieval evaluation.
BM25, frozen LLM judges, selector gates, and post-hoc fusion are outside this
first-stage contract.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m551_dream_lite_posting as m551


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


M600_MAX_RECALL_DROP = env_float('M600_MAX_RECALL_DROP', 0.0005)
M600_MAX_MRR_DROP = env_float('M600_MAX_MRR_DROP', 0.0010)
M600_MAX_OVERLAP_DROP = env_float('M600_MAX_OVERLAP_DROP', 0.0010)
M600_MIN_KL_IMPROVED_TASK_RATIO = env_float(
    'M600_MIN_KL_IMPROVED_TASK_RATIO',
    0.50,
)
M600_MIN_KL_DELTA = env_float('M600_MIN_KL_DELTA', 0.0)


def metric_mean(rows: Sequence[dict[str, Any]], name: str) -> float:
    if not rows:
        return 0.0
    return round(
        float(np.mean([float(row['metrics'].get(name, 0.0)) for row in rows])),
        6,
    )


def nested_mean(
    rows: Sequence[dict[str, Any]],
    section: str,
    name: str,
) -> float:
    if not rows:
        return 0.0
    return round(
        float(
            np.mean(
                [
                    float(row.get(section, {}).get(name, 0.0))
                    for row in rows
                ],
            ),
        ),
        6,
    )


def collect_source_rows(
    units: Sequence[dict[str, Any]],
    source: str,
) -> list[dict[str, Any]]:
    rows = []
    for unit in units:
        payload = unit['sources'].get(source)
        if payload is not None:
            rows.append(payload)
    return rows


def selected_value(row: dict[str, Any], key: str) -> float:
    epoch = int(row.get('selected_epoch', 0))
    values = row.get(key, [])
    if epoch <= 0 or not values:
        return float(row.get(f'initial_{key.removesuffix("s")}', 0.0))
    index = min(epoch - 1, len(values) - 1)
    return float(values[index])


def selected_validation_listwise(row: dict[str, Any]) -> float:
    epoch = int(row.get('selected_epoch', 0))
    values = row.get('validation_listwise_losses', [])
    if epoch <= 0 or not values:
        return float(row.get('initial_validation_listwise_loss', 0.0))
    index = min(epoch - 1, len(values) - 1)
    return float(values[index])


def selected_validation_active_recall(row: dict[str, Any]) -> float:
    epoch = int(row.get('selected_epoch', 0))
    values = row.get('validation_active_recalls', [])
    if epoch <= 0 or not values:
        return float(row.get('initial_validation_active_recall', 0.0))
    index = min(epoch - 1, len(values) - 1)
    return float(values[index])


def selected_validation_support_loss(row: dict[str, Any]) -> float:
    epoch = int(row.get('selected_epoch', 0))
    values = row.get('validation_support_losses', [])
    if epoch <= 0 or not values:
        return float(row.get('initial_validation_support_loss', 0.0))
    index = min(epoch - 1, len(values) - 1)
    return float(values[index])


def training_gate_rows(
    units: Sequence[dict[str, Any]],
    *,
    variant: str,
    max_support_loss: float,
    min_active_recall: float,
) -> list[dict[str, Any]]:
    rows = []
    for unit in units:
        row = unit.get('training', {}).get(variant)
        if row is None:
            continue
        initial_kl = float(row.get('initial_validation_listwise_loss', 0.0))
        selected_kl = selected_validation_listwise(row)
        active_recall = selected_validation_active_recall(row)
        support_loss = selected_validation_support_loss(row)
        kl_delta = initial_kl - selected_kl
        rows.append(
            {
                'active_ok': active_recall >= min_active_recall,
                'active_recall': round(active_recall, 6),
                'initial_listwise_kl': round(initial_kl, 6),
                'kl_delta': round(kl_delta, 6),
                'kl_improved': kl_delta > M600_MIN_KL_DELTA,
                'selected_epoch': int(row.get('selected_epoch', 0)),
                'selected_listwise_kl': round(selected_kl, 6),
                'support_cosine': round(1.0 - support_loss, 6),
                'support_loss': round(support_loss, 6),
                'support_ok': support_loss <= max_support_loss,
                'task': unit['task'],
            },
        )
    return rows


def source_macro(
    units: Sequence[dict[str, Any]],
    source: str,
    *,
    baseline: dict[str, float] | None = None,
) -> dict[str, float]:
    rows = collect_source_rows(units, source)
    payload = {
        'dense_overlap_at_100': nested_mean(
            rows,
            'teacher_overlap',
            'overlap_at_100',
        ),
        'map_at_100': metric_mean(rows, 'map_at_100'),
        'mrr_at_20': metric_mean(rows, 'mrr_at_20'),
        'ndcg_at_10': metric_mean(rows, 'ndcg_at_10'),
        'recall_at_100': metric_mean(rows, 'recall_at_100'),
        'tasks': len(rows),
    }
    if baseline is not None:
        payload['delta_map_at_100'] = round(
            payload['map_at_100'] - baseline['map_at_100'],
            6,
        )
        payload['delta_mrr_at_20'] = round(
            payload['mrr_at_20'] - baseline['mrr_at_20'],
            6,
        )
        payload['delta_ndcg_at_10'] = round(
            payload['ndcg_at_10'] - baseline['ndcg_at_10'],
            6,
        )
        payload['delta_recall_at_100'] = round(
            payload['recall_at_100'] - baseline['recall_at_100'],
            6,
        )
        payload['delta_dense_overlap_at_100'] = round(
            payload['dense_overlap_at_100'] - baseline['dense_overlap_at_100'],
            6,
        )
    return payload


def evaluate_m600_gate(
    units: Sequence[dict[str, Any]],
    *,
    active_dims: int,
    experiment_label: str,
    max_support_loss: float,
    min_active_recall: float,
    variants: Sequence[str],
) -> dict[str, Any]:
    baseline_source = f'dense_topk{active_dims}_sparse'
    baseline = source_macro(units, baseline_source)
    model_sources = [
        f'{experiment_label}_{variant}_dream_lite'
        for variant in variants
    ]
    model_payloads = {}
    accepted_sources = []
    for source, variant in zip(model_sources, variants, strict=True):
        macro = source_macro(units, source, baseline=baseline)
        train_rows = training_gate_rows(
            units,
            variant=variant,
            max_support_loss=max_support_loss,
            min_active_recall=min_active_recall,
        )
        kl_ratio = (
            sum(1 for row in train_rows if row['kl_improved'])
            / float(max(len(train_rows), 1))
        )
        retrieval_ok = (
            macro['delta_recall_at_100'] >= -M600_MAX_RECALL_DROP
            and macro['delta_mrr_at_20'] >= -M600_MAX_MRR_DROP
            and macro['delta_dense_overlap_at_100'] >= -M600_MAX_OVERLAP_DROP
        )
        support_ok = all(row['support_ok'] for row in train_rows)
        active_ok = all(row['active_ok'] for row in train_rows)
        kl_ok = kl_ratio >= M600_MIN_KL_IMPROVED_TASK_RATIO
        accepted = bool(retrieval_ok and support_ok and active_ok and kl_ok)
        if accepted:
            accepted_sources.append(source)
        model_payloads[source] = {
            'accepted': accepted,
            'active_ok': active_ok,
            'kl_improved_task_ratio': round(kl_ratio, 6),
            'kl_ok': kl_ok,
            'macro': macro,
            'retrieval_ok': retrieval_ok,
            'support_ok': support_ok,
            'training_rows': train_rows,
            'variant': variant,
        }
    return {
        'accepted_sources': accepted_sources,
        'baseline_macro': baseline,
        'baseline_source': baseline_source,
        'gate_contract': {
            'max_mrr_drop': M600_MAX_MRR_DROP,
            'max_overlap_drop': M600_MAX_OVERLAP_DROP,
            'max_recall_drop': M600_MAX_RECALL_DROP,
            'max_support_loss': max_support_loss,
            'min_active_recall': min_active_recall,
            'min_kl_delta': M600_MIN_KL_DELTA,
            'min_kl_improved_task_ratio': M600_MIN_KL_IMPROVED_TASK_RATIO,
        },
        'model_sources': model_payloads,
        'promote_to_broad10': bool(accepted_sources),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    gate = payload['summary']['m600_gate']
    lines = [
        '# M600 Output-Head / Posting-Compiler Validation',
        '',
        'M600 tests a frozen dense root plus trainable posting output head.',
        'Training is qrels-free and BM25-free; qrels are used only for final',
        'retrieval evaluation.',
        '',
        '## Decision',
        '',
        f"- promote to broad10: `{gate['promote_to_broad10']}`",
        f"- accepted sources: `{gate['accepted_sources']}`",
        '',
        '## Gate Contract',
        '',
    ]
    for key, value in sorted(gate['gate_contract'].items()):
        lines.append(f'- {key}: `{value}`')
    lines.extend(
        [
            '',
            '## Macro',
            '',
            '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | '
            'Overlap@100 | dRecall | dMRR | dOverlap |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    baseline = gate['baseline_macro']
    lines.append(
        f"| `{gate['baseline_source']}` | "
        f"{baseline['ndcg_at_10']:.5f} | "
        f"{baseline['map_at_100']:.5f} | "
        f"{baseline['recall_at_100']:.5f} | "
        f"{baseline['mrr_at_20']:.5f} | "
        f"{baseline['dense_overlap_at_100']:.5f} | 0.00000 | 0.00000 | "
        "0.00000 |",
    )
    for source, row in sorted(gate['model_sources'].items()):
        macro = row['macro']
        lines.append(
            f"| `{source}` | "
            f"{macro['ndcg_at_10']:.5f} | "
            f"{macro['map_at_100']:.5f} | "
            f"{macro['recall_at_100']:.5f} | "
            f"{macro['mrr_at_20']:.5f} | "
            f"{macro['dense_overlap_at_100']:.5f} | "
            f"{macro['delta_recall_at_100']:+.5f} | "
            f"{macro['delta_mrr_at_20']:+.5f} | "
            f"{macro['delta_dense_overlap_at_100']:+.5f} |",
        )
    lines.extend(['', '## Training Gate', ''])
    for source, row in sorted(gate['model_sources'].items()):
        lines.append(f"### `{source}`")
        lines.append('')
        lines.append(f"- accepted: `{row['accepted']}`")
        lines.append(f"- retrieval ok: `{row['retrieval_ok']}`")
        lines.append(f"- support ok: `{row['support_ok']}`")
        lines.append(f"- active ok: `{row['active_ok']}`")
        lines.append(f"- KL ok: `{row['kl_ok']}`")
        lines.append(
            f"- KL improved task ratio: "
            f"`{row['kl_improved_task_ratio']:.5f}`",
        )
        lines.append('')
        lines.append(
            '| Task | Epoch | Initial KL | Selected KL | dKL | '
            'Active | Support Cos | Support OK |',
        )
        lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
        for task_row in row['training_rows']:
            lines.append(
                f"| `{task_row['task']}` | "
                f"{task_row['selected_epoch']} | "
                f"{task_row['initial_listwise_kl']:.6f} | "
                f"{task_row['selected_listwise_kl']:.6f} | "
                f"{task_row['kl_delta']:+.6f} | "
                f"{task_row['active_recall']:.6f} | "
                f"{task_row['support_cosine']:.6f} | "
                f"`{task_row['support_ok']}` |",
            )
        lines.append('')
    lines.extend(
        [
            '## Per-Task Sources',
            '',
            '| Task | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | '
            'Overlap@100 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for unit in payload['units']:
        for source, row in sorted(unit['sources'].items()):
            metrics = row.get('metrics', {})
            lines.append(
                f"| `{unit['task']}` | `{source}` | "
                f"{float(metrics.get('ndcg_at_10', 0.0)):.5f} | "
                f"{float(metrics.get('map_at_100', 0.0)):.5f} | "
                f"{float(metrics.get('recall_at_100', 0.0)):.5f} | "
                f"{float(metrics.get('mrr_at_20', 0.0)):.5f} | "
                f"{float(row.get('teacher_overlap', {}).get('overlap_at_100', 0.0)):.5f} |",
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = m551.parse_args()
    started = time.perf_counter()
    tasks = m551.parse_csv(args.tasks)
    if args.lm_judge_model != 'distilgpt2' or args.judge_weight > 0.0:
        raise ValueError('M600 disables frozen LLM judge use')
    if args.bm25_alphas != '0.10' or args.bm25_budget != 0.08:
        raise ValueError('M600 keeps BM25 outside the first-stage route')
    units = [
        m551.run_task(args.shared_root / task, args=args, lm_judge=None)
        for task in tasks
    ]
    variants = m551.parse_csv(args.variants)
    payload = {
        'config': {
            'active_dims': int(args.active_dims),
            'baseline_transforms': args.baseline_transforms,
            'experiment_label': args.experiment_label,
            'max_support_loss': float(args.max_support_loss),
            'min_active_recall': float(args.min_active_recall),
            'qrels_in_training': False,
            'route': 'm600_output_head_posting_compiler',
            'seed': int(args.seed),
            'shared_root': str(args.shared_root),
            'tasks': tasks,
            'teacher_source': args.teacher_source,
            'teacher_target_mode': args.teacher_target_mode,
            'variants': variants,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {
            'm600_gate': evaluate_m600_gate(
                units,
                active_dims=args.active_dims,
                experiment_label=args.experiment_label,
                max_support_loss=args.max_support_loss,
                min_active_recall=args.min_active_recall,
                variants=variants,
            ),
            'source_macro': m551.summarize_sources(units),
        },
        'units': units,
    }
    output_root = args.output_root
    m551.write_json(output_root / args.json_name, payload)
    render_markdown(output_root / args.report_name, payload)
    m551.log(f'wrote {output_root / args.json_name}')
    m551.log(f'wrote {output_root / args.report_name}')


if __name__ == '__main__':
    main()
