#!/usr/bin/env python3
"""Inspect M731 test split dense-overlap@100 losses.

M731 found a weak aggregate-only safe subspace: PCA reconstructions of the
M653G oracle delta passed on combined heldout macro, but not on the test split.
M732 identifies whether that failure is broad instability or a few exact
top100 boundary exits.

This audit does not train a model and does not use BM25, reranker, learned
gates, or qrels-driven objectives.  Qrels are not needed for the main loss
classification; the audit compares dense top100 membership under P1, per-query
ridge oracle, and PCA-reconstructed oracle queries.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m731_oracle_delta_safe_subspace import (  # noqa: E402
    DEFAULT_DATASETS,
    DEFAULT_OUTPUT_ROOT as M731_OUTPUT_ROOT,
    fit_delta_pca,
    iter_query_records,
    make_query,
    parse_int_list,
    project_delta,
)
from research_sae_m393_mteb_tail_bm25_eval import write_json  # noqa: E402
from train_m653_dense_boundary_compiler import (  # noqa: E402
    DEFAULT_P1_ATOM_ROOT,
    DEFAULT_SHARED_ROOT,
    top_indices,
)


DEFAULT_OUTPUT_ROOT = Path('runs/m732_m731_test_o100_loss_audit_v1')
DEFAULT_RUN_NAME = 'm732_m731_test_o100_loss_audit'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M731 test split dense O@100 losses.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--p1-atom-root', type=Path, default=DEFAULT_P1_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--candidate-k', type=int, default=256)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--oracle-ridge', type=float, default=10.0)
    parser.add_argument('--subspace-ranks', default='64,128')
    parser.add_argument('--feature-set', default='root,p1')
    parser.add_argument('--split-salt', default='m731')
    parser.add_argument('--train-frac', type=float, default=0.70)
    parser.add_argument('--dev-frac', type=float, default=0.15)
    parser.add_argument(
        '--mask-reconstruction-to-support',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument('--max-queries-per-dataset', type=int, default=0)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m732] {message}', flush=True)


def rank_map(order: np.ndarray) -> dict[int, int]:
    return {int(doc): index + 1 for index, doc in enumerate(order.tolist())}


def membership_delta(
    *,
    candidate_order: np.ndarray,
    dense_order: np.ndarray,
    p1_order: np.ndarray,
) -> tuple[set[int], set[int]]:
    dense_top100 = set(int(doc) for doc in dense_order[:100].tolist())
    p1_hits = dense_top100 & set(int(doc) for doc in p1_order[:100].tolist())
    candidate_hits = (
        dense_top100
        & set(int(doc) for doc in candidate_order[:100].tolist())
    )
    return p1_hits - candidate_hits, candidate_hits - p1_hits


def doc_summary(
    *,
    dense_rank: dict[int, int],
    dense_scores: np.ndarray,
    docs: Sequence[int],
    p1_rank: dict[int, int],
    p1_scores: np.ndarray,
    source_rank: dict[int, int],
    source_scores: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for doc in sorted(docs, key=lambda item: dense_rank.get(int(item), 10 ** 9)):
        doc = int(doc)
        rows.append({
            'dense_rank': dense_rank.get(doc),
            'dense_score': float(dense_scores[doc]),
            'doc_index': doc,
            'p1_rank': p1_rank.get(doc),
            'p1_score': float(p1_scores[doc]),
            'source_rank': source_rank.get(doc),
            'source_score': float(source_scores[doc]),
            'source_score_delta': float(source_scores[doc] - p1_scores[doc]),
        })
    return rows


def classify_rank(
    *,
    records: Sequence[dict[str, Any]],
    rank: int,
    mean: np.ndarray,
    basis: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        if record['split'] != 'test':
            continue
        pca_delta = project_delta(record['oracle_delta'], mean, basis[:rank])
        pca_query = make_query(
            args=record['args'],
            delta=pca_delta,
            p1_query=record['p1_query'],
        )
        p1_scores = record['p1_scores']
        p1_order = top_indices(p1_scores, top_k=record['args'].eval_top_k)
        pca_scores = record['doc_p1'] @ pca_query
        pca_order = top_indices(pca_scores, top_k=record['args'].eval_top_k)
        ridge_scores = record['doc_p1'] @ record['oracle_query']
        ridge_order = top_indices(ridge_scores, top_k=record['args'].eval_top_k)
        lost, gained = membership_delta(
            candidate_order=pca_order,
            dense_order=record['dense_order'],
            p1_order=p1_order,
        )
        ridge_lost, ridge_gained = membership_delta(
            candidate_order=ridge_order,
            dense_order=record['dense_order'],
            p1_order=p1_order,
        )
        dense_rank = rank_map(record['dense_order'])
        p1_rank = rank_map(p1_order)
        pca_rank = rank_map(pca_order)
        rows.append({
            'dataset': record['dataset'],
            'delta_o100': (len(gained) - len(lost)) / 100.0,
            'gained_count': len(gained),
            'gained_docs': doc_summary(
                dense_rank=dense_rank,
                dense_scores=record['dense_scores'],
                docs=gained,
                p1_rank=p1_rank,
                p1_scores=p1_scores,
                source_rank=pca_rank,
                source_scores=pca_scores,
            ),
            'lost_count': len(lost),
            'lost_docs': doc_summary(
                dense_rank=dense_rank,
                dense_scores=record['dense_scores'],
                docs=lost,
                p1_rank=p1_rank,
                p1_scores=p1_scores,
                source_rank=pca_rank,
                source_scores=pca_scores,
            ),
            'oracle_reconstruction_l2': float(
                np.linalg.norm(pca_delta - record['oracle_delta']),
            ),
            'pca_delta_l2': float(np.linalg.norm(pca_delta)),
            'query_id': record['query_id'],
            'rank': rank,
            'ridge_delta_o100': (len(ridge_gained) - len(ridge_lost)) / 100.0,
            'ridge_gained_count': len(ridge_gained),
            'ridge_lost_count': len(ridge_lost),
            'source': f'pca_oracle_r{rank}',
            'split': record['split'],
        })
    return rows


def aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_rank: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_dataset: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_rank[int(row['rank'])].append(row)
        by_dataset[(int(row['rank']), str(row['dataset']))].append(row)
    rank_summary = {}
    for rank, items in sorted(by_rank.items()):
        rank_summary[f'r{rank}'] = summarize_items(items)
    dataset_summary = {}
    for (rank, dataset), items in sorted(by_dataset.items()):
        dataset_summary[f'r{rank}:{dataset}'] = summarize_items(items)
    worst = sorted(
        rows,
        key=lambda row: (row['delta_o100'], -row['lost_count'], row['dataset']),
    )[:20]
    return {
        'dataset_summary': dataset_summary,
        'rank_summary': rank_summary,
        'worst_queries': worst,
    }


def summarize_items(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {}
    return {
        'gain_queries': sum(1 for row in items if row['gained_count'] > 0),
        'lost_docs': int(sum(int(row['lost_count']) for row in items)),
        'loss_queries': sum(1 for row in items if row['lost_count'] > 0),
        'mean_delta_o100': float(np.mean([row['delta_o100'] for row in items])),
        'mean_oracle_reconstruction_l2': float(np.mean([
            row['oracle_reconstruction_l2'] for row in items
        ])),
        'mean_pca_delta_l2': float(np.mean([
            row['pca_delta_l2'] for row in items
        ])),
        'net_delta_o100': float(np.sum([row['delta_o100'] for row in items])),
        'query_count': len(items),
        'ridge_loss_queries': sum(1 for row in items if row['ridge_lost_count'] > 0),
    }


def decide(payload: dict[str, Any]) -> dict[str, Any]:
    summaries = payload['rank_summary']
    loss_queries = {
        rank: summary.get('loss_queries', 0)
        for rank, summary in summaries.items()
    }
    all_loss_queries = sum(loss_queries.values())
    if all_loss_queries == 0:
        status = 'no_test_o100_loss'
    elif all(value <= 3 for value in loss_queries.values()):
        status = 'localized_boundary_churn'
    else:
        status = 'broad_test_o100_instability'
    return {
        'loss_queries_by_rank': loss_queries,
        'status': status,
    }


def render_report(path: Path, *, payload: dict[str, Any]) -> None:
    lines = [
        '# M732 M731 Test O@100 Loss Audit',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        'M732 inspects the M731 test split where low-rank oracle',
        'reconstruction failed dense overlap@100 despite the per-query ridge',
        'oracle passing.  It compares exact dense top100 membership under P1,',
        'ridge oracle, and PCA oracle reconstructions.',
        '',
        '## Rank Summary',
        '',
        '| Rank | Q | Loss Q | Gain Q | Lost docs | Net dO@100 | Mean rec L2 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for rank, row in sorted(payload['rank_summary'].items()):
        lines.append(
            f"| `{rank}` | {row['query_count']} | {row['loss_queries']} | "
            f"{row['gain_queries']} | {row['lost_docs']} | "
            f"{row['net_delta_o100']:.6f} | "
            f"{row['mean_oracle_reconstruction_l2']:.6f} |"
        )
    lines.extend([
        '',
        '## Dataset Summary',
        '',
        '| Source/Dataset | Q | Loss Q | Gain Q | Lost docs | Net dO@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for key, row in sorted(payload['dataset_summary'].items()):
        lines.append(
            f"| `{key}` | {row['query_count']} | {row['loss_queries']} | "
            f"{row['gain_queries']} | {row['lost_docs']} | "
            f"{row['net_delta_o100']:.6f} |"
        )
    lines.extend([
        '',
        '## Worst Queries',
        '',
        '| Source | Dataset | Query | dO@100 | Lost | Gained | Ridge dO@100 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['worst_queries'][:12]:
        lines.append(
            f"| `{row['source']}` | `{row['dataset']}` | `{row['query_id']}` | "
            f"{row['delta_o100']:.6f} | {row['lost_count']} | "
            f"{row['gained_count']} | {row['ridge_delta_o100']:.6f} |"
        )
    lines.extend([
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
        '',
        '## Conclusion',
        '',
    ])
    status = payload['decision']['status']
    if status == 'localized_boundary_churn':
        lines.extend([
            'The M731 test failure is localized boundary churn rather than broad',
            'instability.  This supports a targeted protected-boundary projection',
            'or query-local correction audit before another trainable compiler.',
        ])
    elif status == 'broad_test_o100_instability':
        lines.extend([
            'The M731 test failure is broad enough that another global PCA-style',
            'query-side compiler is unlikely to be the next efficient move.',
        ])
    else:
        lines.append('No test O@100 loss was found for the inspected ranks.')
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    records = iter_query_records(
        args=args,
        datasets=[item.strip() for item in args.datasets.split(',') if item.strip()],
    )
    for record in records:
        record['args'] = args
    train_records = [row for row in records if row['split'] == 'train']
    if len(train_records) < 2:
        raise ValueError('not enough train records')
    mean, singular_values, basis = fit_delta_pca(train_records)
    ranks = parse_int_list(args.subspace_ranks)
    query_rows = []
    for rank in ranks:
        query_rows.extend(classify_rank(
            records=records,
            rank=rank,
            mean=mean,
            basis=basis,
        ))
    payload = {
        **aggregate(query_rows),
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'explained_variance': explained_variance(singular_values),
        'schema': 'm732_m731_test_o100_loss_audit_v1',
    }
    payload['decision'] = decide(payload)
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / f'{args.run_name}.json', payload)
    with (output_root / f'{args.run_name}_query_rows.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    render_report(output_root / f'{args.run_name}.md', payload=payload)
    render_report(
        args.report_root / 'docs/research-reports/m0700-m0799/ii42-m732-m731-test-o100-loss-audit-report.md',
        payload=payload,
    )
    return payload


def explained_variance(singular_values: np.ndarray) -> dict[str, float]:
    total = float(np.sum(singular_values.astype(np.float64) ** 2))
    output = {}
    cumulative = 0.0
    for index, value in enumerate(singular_values, start=1):
        cumulative += float(value) ** 2
        if index in {1, 2, 4, 8, 16, 32, 64, 128, 256}:
            output[f'r{index}'] = cumulative / total if total else 0.0
    return output


def main() -> int:
    payload = run(parse_args())
    log(f"status={payload['decision']['status']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
