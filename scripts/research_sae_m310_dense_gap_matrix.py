#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DATASETS = (
    'nfcorpus',
    'scifact',
    'arguana',
    'scidocs',
    'fiqa',
    'trec-covid',
    'webis-touche2020',
    'cqadupstack',
    'quora',
    'nq',
    'dbpedia-entity',
    'hotpotqa',
    'fever',
    'climate-fever',
    'msmarco',
)

METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
UPSTREAM_QRELS_CORPUS_GAP_DATASETS = {'arguana'}

M310_DIR_CANDIDATES = {
    'scidocs': ('scidocs_all_official',),
    'trec-covid': ('trec_covid_all_official_clean',),
    'webis-touche2020': ('webis_touche2020_all_official_clean',),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build an M310B vs dense official full-corpus matrix.',
    )
    parser.add_argument('--m310-base', type=Path, required=True)
    parser.add_argument('--dense-base', type=Path, required=True)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--dataset', action='append')
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def safe_dataset_name(dataset: str) -> str:
    return dataset.replace('-', '_')


def m310_paths(base: Path, dataset: str) -> list[Path]:
    candidates = list(M310_DIR_CANDIDATES.get(dataset, ()))
    safe = safe_dataset_name(dataset)
    candidates.extend([
        f'{safe}_all_official_clean',
        f'{safe}_all_official',
    ])
    if dataset == 'arguana':
        candidates.append('arguana_all_official_partial')
    if dataset == 'nq':
        candidates.append('nq_q200_official')
    return [
        base / name / 'cache_hit' / 'm310_eval.json'
        for name in dict.fromkeys(candidates)
    ]


def dense_path(base: Path, dataset: str) -> Path:
    return base / dataset / 'm110_full_corpus_index_eval.json'


def find_m310_payload(base: Path, dataset: str) -> tuple[Path | None, dict[str, Any] | None]:
    for path in m310_paths(base, dataset):
        payload = load_json(path)
        if payload is not None:
            return path, payload
    return None, None


def metric_row(
    metrics: dict[str, dict[str, float]],
    name: str,
) -> dict[str, float] | None:
    row = metrics.get(name)
    if row is None:
        return None
    return {metric: float(row.get(metric, 0.0)) for metric in METRICS}


def best_m310_name(metrics: dict[str, dict[str, float]]) -> str | None:
    candidates = [
        name for name in metrics
        if name.startswith('bm25_plus_latent_binary_bm25_additive_')
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda name: float(metrics[name].get('ndcg@10', 0.0)),
    )


def delta(
    lhs: dict[str, float] | None,
    rhs: dict[str, float] | None,
) -> dict[str, float] | None:
    if lhs is None or rhs is None:
        return None
    return {metric: lhs[metric] - rhs[metric] for metric in METRICS}


def build_row(
    dataset: str,
    *,
    m310_base: Path,
    dense_base: Path,
) -> dict[str, Any]:
    m310_path, m310_payload = find_m310_payload(m310_base, dataset)
    dense_payload = load_json(dense_path(dense_base, dataset))
    has_upstream_gap = (
        dataset in UPSTREAM_QRELS_CORPUS_GAP_DATASETS and
        bool(m310_path and 'partial' in str(m310_path))
    )
    if m310_payload and dense_payload:
        status = 'ready'
    else:
        status = 'missing'
    m310_metrics = (m310_payload or {}).get('metrics') or {}
    dense_metrics = (dense_payload or {}).get('metrics') or {}
    best_name = best_m310_name(m310_metrics)
    best_row = metric_row(m310_metrics, best_name) if best_name else None
    dense_row = metric_row(dense_metrics, 'dense')
    return {
        'dataset': dataset,
        'status': status,
        'upstream_qrels_corpus_gap': has_upstream_gap,
        'm310_json': str(m310_path) if m310_path else None,
        'dense_json': str(dense_path(dense_base, dataset))
        if dense_payload else None,
        'rows': ((m310_payload or {}).get('diagnostics') or {}).get('rows'),
        'bm25': metric_row(m310_metrics, 'bm25')
        or metric_row(dense_metrics, 'bm25'),
        'dense': dense_row,
        'bm25_dense': metric_row(dense_metrics, 'bm25_dense_score_fusion'),
        'sae': metric_row(m310_metrics, 'sae'),
        'posting_score': metric_row(m310_metrics, 'posting_score'),
        'best_m310_name': best_name,
        'best_m310': best_row,
        'best_m310_minus_dense': delta(best_row, dense_row),
    }


def average_rows(rows: list[dict[str, Any]], key: str) -> dict[str, float] | None:
    selected = [row[key] for row in rows if row.get(key) is not None]
    if not selected:
        return None
    return {
        metric: sum(item[metric] for item in selected) / len(selected)
        for metric in METRICS
    }


def build_matrix(args: argparse.Namespace) -> dict[str, Any]:
    datasets = tuple(args.dataset or DATASETS)
    rows = [
        build_row(
            dataset,
            m310_base=args.m310_base,
            dense_base=args.dense_base,
        )
        for dataset in datasets
    ]
    ready = [row for row in rows if row['status'] == 'ready']
    upstream_gap = [
        row for row in ready
        if row.get('upstream_qrels_corpus_gap')
    ]
    return {
        'config': {
            'm310_base': str(args.m310_base),
            'dense_base': str(args.dense_base),
            'datasets': list(datasets),
            'ready_count': len(ready),
            'partial_count': 0,
            'upstream_qrels_corpus_gap_count': len(upstream_gap),
            'dataset_count': len(rows),
        },
        'summary_ready_mean': {
            'dense': average_rows(ready, 'dense'),
            'sae': average_rows(ready, 'sae'),
            'posting_score': average_rows(ready, 'posting_score'),
            'best_m310': average_rows(ready, 'best_m310'),
            'best_m310_minus_dense': average_rows(
                ready,
                'best_m310_minus_dense',
            ),
        },
        'rows': rows,
    }


def fmt(value: float | None) -> str:
    if value is None:
        return ''
    return f'{value:.4f}'


def fmt_row(row: dict[str, float] | None, metric: str) -> str:
    if row is None:
        return ''
    return fmt(row.get(metric))


def write_markdown(path: Path, matrix: dict[str, Any]) -> None:
    lines = [
        '# M310B Dense Gap Matrix',
        '',
        (
            f"Ready datasets: {matrix['config']['ready_count']} / "
            f"{matrix['config']['dataset_count']}"
        ),
        f"Partial datasets: {matrix['config']['partial_count']}",
        (
            'Upstream qrels/corpus gap datasets included in ready mean: '
            f"{matrix['config']['upstream_qrels_corpus_gap_count']}"
        ),
        '',
        (
            '| Dataset | Status | Rows | BM25 R@100 | Dense R@100 | '
            'SAE R@100 | Best M310 | Best R@100 | Best NDCG@10 | '
            'Delta R@100 | Delta NDCG@10 |'
        ),
        '| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    for row in matrix['rows']:
        delta_row = row.get('best_m310_minus_dense')
        status = row['status']
        if row.get('upstream_qrels_corpus_gap'):
            status += ' (upstream qrels/corpus gap)'
        lines.append(
            '| '
            + ' | '.join([
                row['dataset'],
                status,
                str(row.get('rows') or ''),
                fmt_row(row.get('bm25'), 'recall@100'),
                fmt_row(row.get('dense'), 'recall@100'),
                fmt_row(row.get('sae'), 'recall@100'),
                row.get('best_m310_name') or '',
                fmt_row(row.get('best_m310'), 'recall@100'),
                fmt_row(row.get('best_m310'), 'ndcg@10'),
                fmt_row(delta_row, 'recall@100'),
                fmt_row(delta_row, 'ndcg@10'),
            ])
            + ' |'
        )
    lines.extend(['', '## Ready Mean', ''])
    summary = matrix['summary_ready_mean']
    lines.append('| Model | R@100 | MRR@20 | NDCG@10 | MAP@100 |')
    lines.append('| --- | ---: | ---: | ---: | ---: |')
    for key in ['dense', 'sae', 'posting_score', 'best_m310']:
        row = summary.get(key)
        lines.append(
            '| '
            + ' | '.join([
                key,
                fmt_row(row, 'recall@100'),
                fmt_row(row, 'mrr@20'),
                fmt_row(row, 'ndcg@10'),
                fmt_row(row, 'map@100'),
            ])
            + ' |'
        )
    row = summary.get('best_m310_minus_dense')
    lines.append(
        '| '
        + ' | '.join([
            'best_m310_minus_dense',
            fmt_row(row, 'recall@100'),
            fmt_row(row, 'mrr@20'),
            fmt_row(row, 'ndcg@10'),
            fmt_row(row, 'map@100'),
        ])
        + ' |'
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    matrix = build_matrix(args)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(matrix, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(args.output_md, matrix)
    print(json.dumps(matrix, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
