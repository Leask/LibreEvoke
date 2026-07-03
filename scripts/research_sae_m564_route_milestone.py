#!/usr/bin/env python3
"""Summarize the current M551-family encoder/posting route milestone."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / 'outputs' / 'm564_encoder_posting_route'
REPORT_PATH = OUTPUT_ROOT / 'm564_encoder_posting_route_milestone.md'
JSON_PATH = OUTPUT_ROOT / 'm564_encoder_posting_route_milestone.json'

METRICS = (
    ('ndcg_at_10', 'NDCG@10'),
    ('map_at_100', 'MAP@100'),
    ('recall_at_100', 'R@100'),
    ('mrr_at_20', 'MRR@20'),
    ('dense_overlap_at_100', 'O@100'),
)

M551_PROMOTED = {
    551: ROOT
    / 'runs'
    / 'm551_promoted_resid025_seed551'
    / 'm551_locked_broad10_sharp_resid025_seed551.json',
    552: ROOT
    / 'runs'
    / 'm551_promoted_resid025_seed552'
    / 'm551_locked_broad10_sharp_resid025_seed552.json',
    553: ROOT
    / 'runs'
    / 'm551_promoted_resid025_seed553'
    / 'm551_locked_broad10_sharp_resid025_seed553.json',
}

M555_BROAD10 = {
    551: ROOT
    / 'runs'
    / 'm555_pairwise_broad10_seed551'
    / 'm555_pairwise_w0.20_h768_s0125_broad10_seed551.json',
    552: ROOT
    / 'runs'
    / 'm555_pairwise_broad10_seed552'
    / 'm555_pairwise_w0.20_h768_s0125_broad10_seed552.json',
    553: ROOT
    / 'runs'
    / 'm555_pairwise_broad10_seed553'
    / 'm555_pairwise_w0.20_h768_s0125_broad10_seed553.json',
}

M563_RUNS = {
    'M563A true injection': ROOT
    / 'runs'
    / 'm563_distilgpt2_inject_seed563'
    / 'm563_distilgpt2_inject_seed563.json',
    'M563B pairwise': ROOT
    / 'runs'
    / 'm563_distilgpt2_inject_pairwise_seed563'
    / 'm563_distilgpt2_inject_pairwise_seed563.json',
    'M563C top1+pairwise': ROOT
    / 'runs'
    / 'm563_distilgpt2_inject_top1_pairwise_seed563'
    / 'm563_distilgpt2_inject_top1_pairwise_seed563.json',
    'M563D lowgate+pairwise': ROOT
    / 'runs'
    / 'm563_distilgpt2_inject_lowgate_pairwise_seed563'
    / 'm563_distilgpt2_inject_lowgate_pairwise_seed563.json',
}


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def source_macro(payload: dict[str, Any], prefix: str) -> dict[str, float]:
    sources = payload['summary']['source_macro']
    for name, value in sources.items():
        if name.startswith(prefix):
            return value
    raise KeyError(f'missing source prefix {prefix!r}')


def dense_macro(payload: dict[str, Any]) -> dict[str, float]:
    return payload['summary']['source_macro']['dense_topk128_sparse']


def metric_delta(row: dict[str, float], base: dict[str, float]) -> dict[str, float]:
    return {key: float(row[key] - base[key]) for key, _ in METRICS}


def summarize_deltas(
    deltas: dict[int, dict[str, float]],
) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for key, _ in METRICS:
        values = [row[key] for row in deltas.values()]
        summary[key] = {
            'mean': mean(values),
            'std': pstdev(values) if len(values) > 1 else 0.0,
            'min': min(values),
            'max': max(values),
        }
    return summary


def task_delta_counts(payloads: dict[int, dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {
        key: {'positive': 0, 'negative': 0, 'total': 0}
        for key, _ in METRICS
    }
    worst: dict[str, tuple[str, int, float]] = {}
    for seed, payload in payloads.items():
        for unit in payload['units']:
            dense = unit['sources']['dense_topk128_sparse']
            model = unit['sources']['m551_shared_locked_support_residual_dream_lite']
            for key, _ in METRICS:
                dense_value = metric_value(dense, key)
                model_value = metric_value(model, key)
                delta = model_value - dense_value
                counts[key]['total'] += 1
                if delta >= 0:
                    counts[key]['positive'] += 1
                else:
                    counts[key]['negative'] += 1
                prior = worst.get(key)
                if prior is None or delta < prior[2]:
                    worst[key] = (unit['task'], seed, delta)
    return {
        'counts': counts,
        'worst': {
            key: {'task': value[0], 'seed': value[1], 'delta': value[2]}
            for key, value in worst.items()
        },
    }


def metric_value(source: dict[str, Any], key: str) -> float:
    if key == 'dense_overlap_at_100':
        return float(source['teacher_overlap']['overlap_at_100'])
    return float(source['metrics'][key])


def fmt(value: float) -> str:
    if math.isnan(value):
        return 'nan'
    return f'{value:.5f}'


def signed(value: float) -> str:
    return f'{value:+.5f}'


def markdown_summary(payload: dict[str, Any]) -> str:
    lines: list[str] = [
        '# M564 Encoder/Posting Route Milestone',
        '',
        'M564 consolidates the route after the M563 DREAM-attention detour.',
        'It uses M551 as the stable BM25-free baseline and checks whether the',
        'current larger encoder/posting route has earned a milestone.',
        '',
        '## Current Stable Baseline',
        '',
        '- Model family: `M551 shared_locked_support_residual_dream_lite`',
        '- Support: locked dense top128 support',
        '- Residual scale: `0.025`',
        '- Teacher temperature: `0.025`',
        '- Student temperature: `0.050`',
        '- Epochs: `4`',
        '- Teacher pool: `128`',
        '- Random negatives: `128`',
        '- BM25: disabled',
        '',
        '## Three-Seed Broad10 Delta Versus Dense Top128 Sparse',
        '',
        '| Metric | Mean | Std | Min | Max |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for key, label in METRICS:
        row = payload['m551_promoted_summary'][key]
        lines.append(
            '| '
            + label
            + f" | {signed(row['mean'])} | {fmt(row['std'])} | "
            + f"{signed(row['min'])} | {signed(row['max'])} |",
        )

    lines.extend([
        '',
        '## Per-Seed Broad10 Matrix',
        '',
        '| Seed | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for seed, row in payload['per_seed'].items():
        dense = row['dense_topk128_sparse']
        model = row['m551_promoted']
        lines.append(metric_row(seed, 'dense_topk128_sparse', dense))
        lines.append(metric_row(seed, 'M551 promoted', model))
        lines.append(metric_row(seed, 'M551 delta', row['m551_delta'], signed_values=True))

    lines.extend([
        '',
        '## M555 Weak-Positive Versus M551 Stable Baseline',
        '',
        '| Metric | M551 mean delta | M555 mean delta | M555 - M551 |',
        '| --- | ---: | ---: | ---: |',
    ])
    for key, label in METRICS:
        m551 = payload['m551_promoted_summary'][key]['mean']
        m555 = payload['m555_summary'][key]['mean']
        lines.append(
            f'| {label} | {signed(m551)} | {signed(m555)} | '
            f'{signed(m555 - m551)} |',
        )

    lines.extend([
        '',
        '## M563 DREAM-Attention Detour Status',
        '',
        '| Variant | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in payload['m563_deltas'].items():
        values = ' | '.join(signed(row[key]) for key, _ in METRICS)
        lines.append(f'| {name} | {values} |')

    task_counts = payload['m551_task_delta_counts']
    lines.extend([
        '',
        '## Task Stability',
        '',
        '| Metric | Positive tasks | Negative tasks | Worst task | Worst delta |',
        '| --- | ---: | ---: | --- | ---: |',
    ])
    for key, label in METRICS:
        count = task_counts['counts'][key]
        worst = task_counts['worst'][key]
        worst_label = f"{worst['task']} seed{worst['seed']}"
        lines.append(
            f"| {label} | {count['positive']} | {count['negative']} | "
            f"{worst_label} | {signed(worst['delta'])} |",
        )

    lines.extend([
        '',
        '## Decision',
        '',
        'M551 promoted is the stable BM25-free encoder/posting baseline.',
        'M555 is the current weak-positive M551-family candidate: it improves',
        'NDCG, MAP, MRR, and dense overlap by tiny margins over M551, while',
        'Recall is essentially flat to slightly negative.  This makes M555 a',
        'candidate surface, not a final version.',
        '',
        'The M563 DREAM-attention branch is mechanism-positive but not',
        'retrieval-positive, so it should not displace M551/M555.',
        '',
        'This is not the final project endpoint because the available shared',
        'task root currently contains only ten materialized tasks.  The next',
        'valid promotion gate is a broader materialized task root or a',
        'separate stronger-judge proof.  Do not spend more work on local',
        'temperature, residual-scale, or pairwise-weight micro-sweeps until',
        'that wider gate exists.',
        '',
    ])
    return '\n'.join(lines)


def metric_row(
    seed: int | str,
    name: str,
    row: dict[str, float],
    *,
    signed_values: bool = False,
) -> str:
    formatter = signed if signed_values else fmt
    prefix = f'| {seed} | {name} |'
    values = ' | '.join(formatter(row[key]) for key, _ in METRICS)
    return f'{prefix} {values} |'


def main() -> None:
    m551_payloads = {seed: load_json(path) for seed, path in M551_PROMOTED.items()}
    m555_payloads = {seed: load_json(path) for seed, path in M555_BROAD10.items()}
    m563_payloads = {name: load_json(path) for name, path in M563_RUNS.items()}

    per_seed: dict[int, dict[str, dict[str, float]]] = {}
    m551_deltas: dict[int, dict[str, float]] = {}
    m555_deltas: dict[int, dict[str, float]] = {}
    for seed, payload in m551_payloads.items():
        dense = dense_macro(payload)
        model = source_macro(payload, 'm551_')
        delta = metric_delta(model, dense)
        per_seed[seed] = {
            'dense_topk128_sparse': {key: float(dense[key]) for key, _ in METRICS},
            'm551_promoted': {key: float(model[key]) for key, _ in METRICS},
            'm551_delta': delta,
        }
        m551_deltas[seed] = delta

    for seed, payload in m555_payloads.items():
        dense = dense_macro(payload)
        model = source_macro(payload, 'm555_')
        m555_deltas[seed] = metric_delta(model, dense)

    m563_deltas: dict[str, dict[str, float]] = {}
    for name, payload in m563_payloads.items():
        dense = dense_macro(payload)
        model = source_macro(payload, 'm563_')
        m563_deltas[name] = metric_delta(model, dense)

    payload = {
        'm551_promoted_summary': summarize_deltas(m551_deltas),
        'm551_task_delta_counts': task_delta_counts(m551_payloads),
        'm555_summary': summarize_deltas(m555_deltas),
        'm563_deltas': m563_deltas,
        'per_seed': per_seed,
        'source_files': {
            'm551_promoted': {str(seed): str(path) for seed, path in M551_PROMOTED.items()},
            'm555': {str(seed): str(path) for seed, path in M555_BROAD10.items()},
            'm563': {name: str(path) for name, path in M563_RUNS.items()},
        },
    }

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    REPORT_PATH.write_text(markdown_summary(payload))
    print(REPORT_PATH)
    print(JSON_PATH)


if __name__ == '__main__':
    main()
