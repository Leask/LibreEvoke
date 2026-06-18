#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from research_sae_common import write_json


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Aggregate M160 latent-BM25 component runs into a readiness dashboard.',
    )
    parser.add_argument('--component-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--label', default='b2')
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def component_files(root: Path) -> list[Path]:
    direct = root / 'm160_latent_bm25_component_ablation.json'
    if direct.exists():
        return [direct]
    return sorted(root.glob('*/m160_latent_bm25_component_ablation.json'))


def dataset_name(path: Path, root: Path) -> str:
    if path.parent == root:
        return root.name
    return path.parent.name


def metric_row(metrics: dict[str, Any] | None) -> dict[str, float]:
    metrics = metrics or {}
    return {metric: float(metrics.get(metric, 0.0)) for metric in METRICS}


def mean_rows(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    rows = list(rows)
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: sum(row.get(metric, 0.0) for row in rows) / len(rows)
        for metric in METRICS
    }


def delta(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {metric: left.get(metric, 0.0) - right.get(metric, 0.0) for metric in METRICS}


def fmt(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# M160 BM25-Readiness Dashboard',
        '',
        f"- `label`: `{payload['label']}`",
        f"- `component_root`: `{payload['component_root']}`",
        '',
        '## Macro Quality',
        '',
        '| Variant | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Delta NDCG vs dot | Delta MAP vs dot |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    dot = payload['macro_variants'].get('S0_sparse_dot', {})
    for name, metrics in payload['macro_variants'].items():
        d = delta(metrics, dot)
        lines.append(
            f"| `{name}` | {fmt(metrics.get('recall@100'))} | "
            f"{fmt(metrics.get('mrr@20'))} | {fmt(metrics.get('ndcg@10'))} | "
            f"{fmt(metrics.get('map@100'))} | {d['ndcg@10']:+.6f} | "
            f"{d['map@100']:+.6f} |"
        )

    lines.extend([
        '',
        '## Dataset Readiness',
        '',
        '| Dataset | live atoms | DF Gini | Zipf slope | Zipf R2 | top0.1% share | top1% share | max DF ratio | BM25-dot NDCG | binary-value NDCG |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['datasets']:
        atom = row.get('atom_df', {})
        bm25_gap = row.get('bm25_vs_dot_gap', {})
        binary_gap = row.get('binary_vs_value_gap', {})
        lines.append(
            f"| `{row['dataset']}` | {atom.get('live_atoms', '')} | "
            f"{fmt(atom.get('df_gini'))} | {fmt(atom.get('zipf_slope'))} | "
            f"{fmt(atom.get('zipf_r2'))} | "
            f"{fmt(atom.get('top_0p1pct_postings_share'))} | "
            f"{fmt(atom.get('top_1pct_postings_share'))} | "
            f"{fmt(atom.get('max_df_ratio'))} | "
            f"{bm25_gap.get('ndcg@10', 0.0):+.6f} | "
            f"{binary_gap.get('ndcg@10', 0.0):+.6f} |"
        )

    if payload.get('taxonomy'):
        lines.extend([
            '',
            '## Taxonomy Summary',
            '',
            '| Dataset | Policy | Crossings | Top reasons |',
            '| --- | --- | ---: | --- |',
        ])
        for row in payload['taxonomy']:
            reasons = row.get('reason_counts', {})
            reason_text = ', '.join(
                f'{key}={value}'
                for key, value in sorted(reasons.items(), key=lambda item: (-int(item[1]), item[0]))[:4]
            )
            lines.append(
                f"| `{row['dataset']}` | `{row.get('policy')}` | "
                f"{row.get('total_crossing_cases', 0)} | {reason_text} |"
            )

    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    files = component_files(args.component_root)
    if not files:
        raise SystemExit(f'no component ablation JSON files under {args.component_root}')

    datasets: list[dict[str, Any]] = []
    taxonomy_rows: list[dict[str, Any]] = []
    variant_metrics: dict[str, list[dict[str, float]]] = {}
    for path in files:
        payload = read_json(path)
        dataset = dataset_name(path, args.component_root)
        readiness = payload.get('readiness') or {}
        row = {
            'dataset': dataset,
            'path': str(path),
            'atom_df': readiness.get('atom_df', {}),
            'bm25_vs_dot_gap': readiness.get('bm25_vs_dot_gap', {}),
            'idf_only_vs_dot_gap': readiness.get('idf_only_vs_dot_gap', {}),
            'binary_vs_value_gap': readiness.get('binary_vs_value_gap', {}),
        }
        for key, value in readiness.items():
            if key.startswith('head_prune_vs_random_'):
                row[key] = value
        datasets.append(row)

        for name, result in (payload.get('variants') or {}).items():
            variant_metrics.setdefault(name, []).append(metric_row(result.get('metrics')))

        taxonomy = payload.get('taxonomy')
        if taxonomy and taxonomy.get('status') == 'ok':
            taxonomy_rows.append({
                'dataset': dataset,
                'policy': taxonomy.get('policy'),
                'total_crossing_cases': taxonomy.get('total_crossing_cases', 0),
                'reason_counts': taxonomy.get('reason_counts', {}),
            })

    macro_variants = {
        name: mean_rows(rows)
        for name, rows in sorted(variant_metrics.items())
    }
    payload = {
        'label': args.label,
        'component_root': str(args.component_root),
        'files': [str(path) for path in files],
        'datasets': sorted(datasets, key=lambda row: row['dataset']),
        'macro_variants': macro_variants,
        'taxonomy': sorted(taxonomy_rows, key=lambda row: row['dataset']),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm160_readiness_dashboard.json', payload)
    render_markdown(payload, args.output_dir / 'm160_readiness_dashboard.md')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
