#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
GATE_THRESHOLDS: dict[str, dict[str, float]] = {
    'gate_1b_ranking_escape': {
        'ndcg@10': 0.02,
        'map@100': 0.01,
    },
    'gate_2_q2_collapse_escape': {
        'recall@100': 0.20,
        'mrr@20': 0.05,
        'ndcg@10': 0.05,
        'map@100': 0.02,
    },
    'gate_3_usable_sae': {
        'recall@100': 0.45,
        'mrr@20': 0.20,
        'ndcg@10': 0.20,
        'map@100': 0.10,
    },
    'gate_4_m310b_80pct': {
        'recall@100': 0.534654,
        'mrr@20': 0.475074,
        'ndcg@10': 0.403710,
        'map@100': 0.331015,
    },
    'gate_5_over_m310b_target': {
        'recall@100': 0.675000,
        'mrr@20': 0.600000,
        'ndcg@10': 0.510000,
        'map@100': 0.420000,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Aggregate Q3 SAE-only full-corpus gate eval outputs.',
    )
    parser.add_argument('--eval-root', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--output-tsv', type=Path, default=None)
    parser.add_argument('--metric-source', default='latent_bm25')
    parser.add_argument('--datasets', nargs='+', default=['scifact', 'nfcorpus', 'fiqa'])
    parser.add_argument(
        '--baseline-label-prefix',
        default='q2_',
        help='Prefix used by baseline labels for same-seed Gate 1a comparison.',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def metric_value(row: dict[str, Any], metric: str) -> float:
    value = row.get(metric)
    if value is None:
        raise KeyError(f'missing metric {metric}')
    return float(value)


def macro(metrics_by_dataset: dict[str, dict[str, float]], datasets: Iterable[str]) -> dict[str, float]:
    selected = [metrics_by_dataset[dataset] for dataset in datasets if dataset in metrics_by_dataset]
    if not selected:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: mean(metric_value(row, metric) for row in selected)
        for metric in METRICS
    }


def eval_paths(root: Path) -> list[Path]:
    return sorted(root.glob('*/**/m311_full_corpus_latent_bm25_eval.json'))


def label_dataset_from_path(root: Path, path: Path, datasets: set[str]) -> tuple[str, str] | None:
    parts = path.relative_to(root).parts
    if len(parts) < 3:
        return None
    label = parts[0]
    for part in parts[1:]:
        if part in datasets:
            return label, part
    return None


def infer_same_seed_baseline(label: str, *, prefix: str) -> str | None:
    if not label.startswith('q3_'):
        return None
    body = label[len('q3_'):]
    match = re.match(r'(?P<seed>.+)_s\d+$', body)
    if not match:
        return None
    return f'{prefix}{match.group("seed")}'


def threshold_gate(macro_row: dict[str, float], thresholds: dict[str, float]) -> dict[str, Any]:
    checks = {
        metric: {
            'actual': float(macro_row.get(metric, 0.0)),
            'threshold': float(threshold),
            'passed': float(macro_row.get(metric, 0.0)) >= float(threshold),
        }
        for metric, threshold in thresholds.items()
    }
    return {
        'passed': all(item['passed'] for item in checks.values()),
        'checks': checks,
    }


def add_fiqa_recall_check(
    gate: dict[str, Any],
    label: str,
    per_dataset: dict[str, dict[str, dict[str, float]]],
) -> dict[str, Any]:
    gate = json.loads(json.dumps(gate))
    fiqa = per_dataset.get(label, {}).get('fiqa', {})
    check = {
        'actual': float(fiqa.get('recall@100', 0.0)),
        'threshold': 0.0,
        'passed': float(fiqa.get('recall@100', 0.0)) > 0.0,
        'note': 'First-positive top100 improvement is checked in Q3.0 autopsy.',
    }
    gate.setdefault('checks', {})['fiqa_recall_at_100_positive'] = check
    gate['passed'] = all(bool(item.get('passed')) for item in gate['checks'].values())
    return gate


def gate_1a_proxy(
    label: str,
    macro_by_label: dict[str, dict[str, float]],
    per_dataset: dict[str, dict[str, dict[str, float]]],
    *,
    baseline_prefix: str,
) -> dict[str, Any]:
    baseline = infer_same_seed_baseline(label, prefix=baseline_prefix)
    candidate_macro = macro_by_label.get(label, {})
    fiqa = per_dataset.get(label, {}).get('fiqa', {})
    checks: dict[str, Any] = {
        'fiqa_recall_at_100_positive': {
            'actual': float(fiqa.get('recall@100', 0.0)),
            'threshold': 0.0,
            'passed': float(fiqa.get('recall@100', 0.0)) > 0.0,
        },
    }
    if baseline and baseline in macro_by_label:
        baseline_recall = float(macro_by_label[baseline].get('recall@100', 0.0))
        threshold = 2.0 * baseline_recall
        checks['same_seed_macro_recall_2x_q2_baseline'] = {
            'baseline_label': baseline,
            'baseline': baseline_recall,
            'actual': float(candidate_macro.get('recall@100', 0.0)),
            'threshold': threshold,
            'passed': float(candidate_macro.get('recall@100', 0.0)) >= threshold,
        }
    else:
        checks['same_seed_macro_recall_2x_q2_baseline'] = {
            'baseline_label': baseline,
            'status': 'unknown',
            'passed': False,
        }
    return {
        'passed': all(bool(item.get('passed')) for item in checks.values()),
        'checks': checks,
        'note': (
            'Gate 1a proxy uses full-corpus recall and same-seed Q2 baseline. '
            'Atom-overlap evidence comes from Q3.0 autopsy.'
        ),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    dataset_set = set(args.datasets)
    per_dataset: dict[str, dict[str, dict[str, float]]] = {}
    configs: dict[str, dict[str, Any]] = {}
    for path in eval_paths(args.eval_root):
        parsed = label_dataset_from_path(args.eval_root, path, dataset_set)
        if parsed is None:
            continue
        label, dataset = parsed
        payload = load_json(path)
        metric_row = payload.get('metrics', {}).get(args.metric_source)
        if metric_row is None:
            raise KeyError(f'{path} missing metrics source {args.metric_source}')
        per_dataset.setdefault(label, {})[dataset] = {
            metric: metric_value(metric_row, metric)
            for metric in METRICS
        }
        configs.setdefault(label, payload.get('config', {}))

    macro_by_label = {
        label: macro(rows, args.datasets)
        for label, rows in sorted(per_dataset.items())
    }
    gates: dict[str, dict[str, Any]] = {}
    for label, macro_row in macro_by_label.items():
        label_gates = {
            name: threshold_gate(macro_row, thresholds)
            for name, thresholds in GATE_THRESHOLDS.items()
        }
        label_gates['gate_1b_ranking_escape'] = add_fiqa_recall_check(
            label_gates['gate_1b_ranking_escape'],
            label,
            per_dataset,
        )
        label_gates['gate_1a_channel_coverage_proxy'] = gate_1a_proxy(
            label,
            macro_by_label,
            per_dataset,
            baseline_prefix=str(args.baseline_label_prefix),
        )
        gates[label] = label_gates

    return {
        'schema_version': 1,
        'eval_root': str(args.eval_root),
        'metric_source': str(args.metric_source),
        'datasets': list(args.datasets),
        'metrics': list(METRICS),
        'per_dataset': per_dataset,
        'macro_by_label': macro_by_label,
        'gates': gates,
        'configs': configs,
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_tsv(report: dict[str, Any]) -> str:
    lines = ['label\tdataset\trecall@100\tmrr@20\tndcg@10\tmap@100']
    for label, rows in sorted(report['per_dataset'].items()):
        for dataset, metrics in sorted(rows.items()):
            lines.append(
                '\t'.join([label, dataset, *(fmt(metrics[metric]) for metric in METRICS)]),
            )
        macro_row = report['macro_by_label'][label]
        lines.append(
            '\t'.join([label, 'macro', *(fmt(macro_row[metric]) for metric in METRICS)]),
        )
    return '\n'.join(lines) + '\n'


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        '# Q3 SAE-Only Promotion Gate Report',
        '',
        f"- Eval root: `{report['eval_root']}`",
        f"- Metric source: `{report['metric_source']}`",
        f"- Datasets: `{', '.join(report['datasets'])}`",
        '',
        '## Macro Metrics',
        '',
        '| Label | R@100 | MRR@20 | NDCG@10 | MAP@100 | G1a proxy | G1b | G2 | G3 | G4 | G5 |',
        '|---|---:|---:|---:|---:|---|---|---|---|---|---|',
    ]
    for label, macro_row in sorted(report['macro_by_label'].items()):
        gates = report['gates'][label]
        lines.append(
            '| {label} | {r} | {mrr} | {ndcg} | {mapv} | {g1a} | {g1b} | {g2} | {g3} | {g4} | {g5} |'.format(
                label=label,
                r=fmt(macro_row['recall@100']),
                mrr=fmt(macro_row['mrr@20']),
                ndcg=fmt(macro_row['ndcg@10']),
                mapv=fmt(macro_row['map@100']),
                g1a='pass' if gates['gate_1a_channel_coverage_proxy']['passed'] else 'fail',
                g1b='pass' if gates['gate_1b_ranking_escape']['passed'] else 'fail',
                g2='pass' if gates['gate_2_q2_collapse_escape']['passed'] else 'fail',
                g3='pass' if gates['gate_3_usable_sae']['passed'] else 'fail',
                g4='pass' if gates['gate_4_m310b_80pct']['passed'] else 'fail',
                g5='pass' if gates['gate_5_over_m310b_target']['passed'] else 'fail',
            ),
        )
    lines.extend(['', '## Per Dataset', ''])
    for label, rows in sorted(report['per_dataset'].items()):
        lines.extend([
            f'### {label}',
            '',
            '| Dataset | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
            '|---|---:|---:|---:|---:|',
        ])
        for dataset, metrics in sorted(rows.items()):
            lines.append(
                '| {dataset} | {r} | {mrr} | {ndcg} | {mapv} |'.format(
                    dataset=dataset,
                    r=fmt(metrics['recall@100']),
                    mrr=fmt(metrics['mrr@20']),
                    ndcg=fmt(metrics['ndcg@10']),
                    mapv=fmt(metrics['map@100']),
                ),
            )
        lines.append('')
    lines.extend([
        '## Notes',
        '',
        '- Gate 1a here is a coverage proxy from full-corpus R@100 and FIQA R@100.',
        '- Q3.0 autopsy remains the source of atom-overlap and first-positive-rank evidence.',
        '- Candidate-surface train eval is not used for promotion.',
    ])
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    report = build_report(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(render_markdown(report), encoding='utf-8')
    output_tsv = args.output_tsv or args.output_json.with_suffix('.tsv')
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    output_tsv.write_text(render_tsv(report), encoding='utf-8')
    print(json.dumps({
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
        'output_tsv': str(output_tsv),
        'labels': sorted(report['macro_by_label']),
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
