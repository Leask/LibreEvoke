#!/usr/bin/env python3
"""M547 dense-only retrieval check for the M546 output compiler.

M546 is a first-stage teacher-fit route: frozen dense vectors are transformed
by a tiny monotonic output compiler, with no BM25, qrels, or ranking loss in
training.  M547 is the next proof surface.  It checks whether that compiler
still preserves dense retrieval behavior on qrels before any BM25 or hybrid
optimization is introduced.
"""

from __future__ import annotations

import argparse
import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    MatrixRows,
    load_matrix_rows,
    load_qrels,
    score_source,
    top_indices,
    write_json,
)
from research_sae_m500_retrieval_aware_pplx_trim import parse_csv
from research_sae_m501_final_surface_compression import (
    quantize_symmetric,
    safe_normalize,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m547-stage1-dense-only-retrieval')
DEFAULT_TASKS = (
    'ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,'
    'ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,'
    'HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3'
)
DEFAULT_GAMMAS = (
    'm546_gamma_mean:1.02562527,'
    'm546_seed5478:1.02574456,'
    'm546_seed5479:1.02514839,'
    'm546_seed5480:1.02598300'
)


@dataclass(frozen=True)
class GammaSpec:
    name: str
    value: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M547 dense-only retrieval verification.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--seed', type=int, default=547)
    parser.add_argument('--gammas', default=DEFAULT_GAMMAS)
    parser.add_argument(
        '--compressed-baselines',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Include dense_fp16 and row_int8 dense-only baselines.',
    )
    parser.add_argument(
        '--report-name',
        default='m547_stage1_dense_only_retrieval.md',
    )
    parser.add_argument(
        '--json-name',
        default='m547_stage1_dense_only_retrieval.json',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m547] {message}', flush=True)


def parse_gammas(raw: str) -> list[GammaSpec]:
    specs: list[GammaSpec] = []
    for item in parse_csv(raw):
        if ':' in item:
            name, value = item.split(':', 1)
        else:
            value = item
            name = f'm546_gamma_{value.strip().replace(".", "p")}'
        name = name.strip()
        if not name:
            raise ValueError(f'invalid gamma spec: {item}')
        gamma = float(value)
        if gamma <= 0.0:
            raise ValueError(f'gamma must be positive: {item}')
        specs.append(GammaSpec(name=name, value=gamma))
    if not specs:
        raise ValueError('at least one gamma is required')
    return specs


def resolve_task_roots(raw_tasks: str, *, shared_root: Path) -> list[Path]:
    roots = []
    for task in parse_csv(raw_tasks):
        root = shared_root / task
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')
        roots.append(root)
    return roots


def sample_rows(
    rows: MatrixRows,
    *,
    limit: int,
    rng: np.random.Generator,
) -> MatrixRows:
    if limit <= 0 or len(rows.ids) <= limit:
        return rows
    indices = np.asarray(
        sorted(rng.choice(len(rows.ids), size=limit, replace=False).tolist()),
        dtype=np.int64,
    )
    return MatrixRows(
        ids=[rows.ids[int(index)] for index in indices],
        matrix=rows.matrix[indices].copy(),
        texts=[rows.texts[int(index)] for index in indices],
    )


def dense_fp16(matrix: np.ndarray) -> np.ndarray:
    return safe_normalize(matrix.astype(np.float16).astype(np.float32))


def monotonic_power(matrix: np.ndarray, *, gamma: float) -> np.ndarray:
    values = np.sign(matrix) * np.power(
        np.maximum(np.abs(matrix), 1.0e-12),
        float(gamma),
    )
    return safe_normalize(values.astype(np.float32, copy=False))


def source_matrix(
    *,
    matrix: np.ndarray,
    source: str,
    gamma: float | None = None,
) -> np.ndarray:
    if source == 'exact_dense':
        return safe_normalize(matrix.copy())
    if source == 'dense_fp16':
        return dense_fp16(matrix)
    if source == 'row_int8':
        return quantize_symmetric(matrix, qmax=127)
    if source == 'monotonic_power':
        if gamma is None:
            raise ValueError('monotonic_power requires gamma')
        return monotonic_power(matrix, gamma=gamma)
    raise ValueError(f'unknown source: {source}')


def build_rankings(
    *,
    doc_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_ids: Sequence[str],
    query_matrix: np.ndarray,
    top_k: int,
    query_batch_size: int,
) -> dict[str, list[tuple[str, float]]]:
    rankings: dict[str, list[tuple[str, float]]] = {}
    batch_size = max(1, int(query_batch_size))
    doc_t = doc_matrix.T
    for start in range(0, len(query_ids), batch_size):
        stop = min(start + batch_size, len(query_ids))
        score_block = query_matrix[start:stop] @ doc_t
        for offset, query_id in enumerate(query_ids[start:stop]):
            scores = score_block[int(offset)]
            top = top_indices(scores, top_k=top_k)
            rankings[str(query_id)] = [
                (str(doc_ids[int(index)]), float(scores[int(index)]))
                for index in top.tolist()
            ]
    return rankings


def overlap_at_k(
    left: dict[str, list[tuple[str, float]]],
    right: dict[str, list[tuple[str, float]]],
    *,
    k: int,
) -> float:
    values = []
    for query_id, left_ranking in left.items():
        right_ranking = right.get(query_id, [])
        left_set = {doc_id for doc_id, _score in left_ranking[:k]}
        right_set = {doc_id for doc_id, _score in right_ranking[:k]}
        if left_set or right_set:
            values.append(len(left_set & right_set) / float(max(len(left_set), 1)))
    return round(float(np.mean(values)), 5) if values else 0.0


def score_rankings(
    *,
    source: str,
    rankings: dict[str, list[tuple[str, float]]],
    exact_rankings: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    row = score_source(rankings=rankings, qrels=qrels)
    row['dense_overlap_at_10'] = overlap_at_k(
        rankings,
        exact_rankings,
        k=10,
    )
    row['dense_overlap_at_100'] = overlap_at_k(
        rankings,
        exact_rankings,
        k=100,
    )
    row['source'] = source
    return row


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    task = task_root.name
    log(f'{task}: load matrix rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    documents = sample_rows(documents, limit=args.doc_limit, rng=rng)
    queries = sample_rows(queries, limit=args.query_limit, rng=rng)
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    if not qrels:
        raise ValueError(f'{task}: no qrels after optional limits')
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'qrel_queries={len(qrels)}',
    )

    source_rows: list[dict[str, Any]] = []
    log(f'{task}: rank exact_dense')
    exact_doc = source_matrix(matrix=documents.matrix, source='exact_dense')
    exact_query = source_matrix(matrix=queries.matrix, source='exact_dense')
    exact_rankings = build_rankings(
        doc_ids=documents.ids,
        doc_matrix=exact_doc,
        query_ids=queries.ids,
        query_matrix=exact_query,
        top_k=args.top_k,
        query_batch_size=args.query_batch_size,
    )
    source_rows.append(
        score_rankings(
            source='exact_dense',
            rankings=exact_rankings,
            exact_rankings=exact_rankings,
            qrels=qrels,
        ),
    )

    if args.compressed_baselines:
        for source in ['dense_fp16', 'row_int8']:
            log(f'{task}: rank {source}')
            doc_matrix = source_matrix(matrix=documents.matrix, source=source)
            query_matrix = source_matrix(matrix=queries.matrix, source=source)
            rankings = build_rankings(
                doc_ids=documents.ids,
                doc_matrix=doc_matrix,
                query_ids=queries.ids,
                query_matrix=query_matrix,
                top_k=args.top_k,
                query_batch_size=args.query_batch_size,
            )
            source_rows.append(
                score_rankings(
                    source=source,
                    rankings=rankings,
                    exact_rankings=exact_rankings,
                    qrels=qrels,
                ),
            )
            del doc_matrix, query_matrix, rankings
            gc.collect()

    for gamma in parse_gammas(args.gammas):
        log(f'{task}: rank {gamma.name} gamma={gamma.value:.8f}')
        doc_matrix = source_matrix(
            matrix=documents.matrix,
            source='monotonic_power',
            gamma=gamma.value,
        )
        query_matrix = source_matrix(
            matrix=queries.matrix,
            source='monotonic_power',
            gamma=gamma.value,
        )
        rankings = build_rankings(
            doc_ids=documents.ids,
            doc_matrix=doc_matrix,
            query_ids=queries.ids,
            query_matrix=query_matrix,
            top_k=args.top_k,
            query_batch_size=args.query_batch_size,
        )
        row = score_rankings(
            source=gamma.name,
            rankings=rankings,
            exact_rankings=exact_rankings,
            qrels=qrels,
        )
        row['gamma'] = gamma.value
        source_rows.append(row)
        del doc_matrix, query_matrix, rankings
        gc.collect()

    return {
        'doc_count': len(documents.ids),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'query_count': len(queries.ids),
        'qrel_queries': len(qrels),
        'source_rows': source_rows,
        'task': task,
    }


def metric_mean(rows: Sequence[dict[str, Any]], name: str) -> float:
    return round(
        float(np.mean([float(row['metrics'].get(name, 0.0)) for row in rows])),
        5,
    )


def scalar_mean(rows: Sequence[dict[str, Any]], name: str) -> float:
    return round(float(np.mean([float(row.get(name, 0.0)) for row in rows])), 5)


def source_order(source: str) -> tuple[int, str]:
    if source == 'exact_dense':
        return (0, source)
    if source in {'dense_fp16', 'row_int8'}:
        return (1, source)
    return (2, source)


def summarize_sources(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        for row in unit['source_rows']:
            grouped.setdefault(str(row['source']), []).append(row)
    macro = {}
    for source, rows in sorted(grouped.items(), key=lambda item: source_order(item[0])):
        macro[source] = {
            'dense_overlap_at_10': scalar_mean(rows, 'dense_overlap_at_10'),
            'dense_overlap_at_100': scalar_mean(rows, 'dense_overlap_at_100'),
            'map_at_100': metric_mean(rows, 'map_at_100'),
            'mrr_at_20': metric_mean(rows, 'mrr_at_20'),
            'ndcg_at_10': metric_mean(rows, 'ndcg_at_10'),
            'recall_at_100': metric_mean(rows, 'recall_at_100'),
            'tasks': len(rows),
        }
        gammas = [float(row['gamma']) for row in rows if 'gamma' in row]
        if gammas:
            macro[source]['gamma'] = round(float(np.mean(gammas)), 8)
    exact = macro.get('exact_dense', {})
    for source, row in macro.items():
        row['delta_ndcg_at_10_vs_exact'] = round(
            row['ndcg_at_10'] - float(exact.get('ndcg_at_10', 0.0)),
            5,
        )
        row['delta_recall_at_100_vs_exact'] = round(
            row['recall_at_100'] - float(exact.get('recall_at_100', 0.0)),
            5,
        )
    return macro


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['summary']['source_macro']
    lines = [
        '# M547 Stage 1 Dense-Only Retrieval',
        '',
        'M547 evaluates the M546 monotonic output compiler before BM25,',
        'hybrid fusion, qrels-trained ranking losses, or route optimization.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- TopK: `{payload['config']['top_k']}`",
        f"- Query batch size: `{payload['config']['query_batch_size']}`",
        f"- Doc limit: `{payload['config']['doc_limit']}`",
        f"- Query limit: `{payload['config']['query_limit']}`",
        f"- Gammas: `{payload['config']['gammas']}`",
        '',
        '## Macro',
        '',
        (
            '| Source | Gamma | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
            'O@10 | O@100 | dNDCG | dR@100 |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in macro.items():
        gamma = row.get('gamma', '')
        gamma_text = f'{gamma:.8f}' if isinstance(gamma, float) else ''
        lines.append(
            f'| `{source}` | {gamma_text} | {row["ndcg_at_10"]:.5f} | '
            f'{row["map_at_100"]:.5f} | {row["recall_at_100"]:.5f} | '
            f'{row["mrr_at_20"]:.5f} | '
            f'{row["dense_overlap_at_10"]:.5f} | '
            f'{row["dense_overlap_at_100"]:.5f} | '
            f'{row["delta_ndcg_at_10_vs_exact"]:.5f} | '
            f'{row["delta_recall_at_100_vs_exact"]:.5f} |',
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        (
            '| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
            'O@10 | O@100 |'
        ),
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        rows = sorted(
            unit['source_rows'],
            key=lambda row: source_order(str(row['source'])),
        )
        for row in rows:
            metrics = row['metrics']
            lines.append(
                f"| `{unit['task']}` | `{row['source']}` | "
                f"{metrics.get('ndcg_at_10', 0.0):.5f} | "
                f"{metrics.get('map_at_100', 0.0):.5f} | "
                f"{metrics.get('recall_at_100', 0.0):.5f} | "
                f"{metrics.get('mrr_at_20', 0.0):.5f} | "
                f"{row.get('dense_overlap_at_10', 0.0):.5f} | "
                f"{row.get('dense_overlap_at_100', 0.0):.5f} |",
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    tasks = parse_csv(args.tasks)
    units = [
        run_task(root, args=args)
        for root in resolve_task_roots(args.tasks, shared_root=args.shared_root)
    ]
    payload = {
        'config': {
            'compressed_baselines': bool(args.compressed_baselines),
            'doc_limit': int(args.doc_limit),
            'gammas': args.gammas,
            'query_batch_size': int(args.query_batch_size),
            'query_limit': int(args.query_limit),
            'seed': int(args.seed),
            'shared_root': str(args.shared_root),
            'tasks': tasks,
            'top_k': int(args.top_k),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {},
        'units': units,
    }
    payload['summary']['source_macro'] = summarize_sources(units)
    output_root = args.output_root
    write_json(output_root / args.json_name, payload)
    render_markdown(output_root / args.report_name, payload)
    log(f'wrote {output_root / args.json_name}')
    log(f'wrote {output_root / args.report_name}')


if __name__ == '__main__':
    main()
