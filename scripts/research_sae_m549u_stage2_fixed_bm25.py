#!/usr/bin/env python3
"""M549U stage-2 fixed BM25 compatibility matrix.

This is not a first-stage training gate.  It runs after M549U has matched the
M549 teacher surface and asks whether the deployable compiler can be substituted
into the known M550 fixed BM25 blend:

    z(base_score) + alpha * z(bm25_score)

The script does not train a gate, does not use qrels for source selection, and
does not tune alpha.  Qrels are used only for reporting retrieval metrics.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    MatrixRows,
    build_bm25,
    load_matrix_rows,
    load_qrels,
    score_source,
    top_indices,
    write_json,
    zscore,
)
from research_sae_m500_retrieval_aware_pplx_trim import parse_csv
from research_sae_m501_final_surface_compression import safe_normalize
from research_sae_m549_piecewise_monotonic_frontier import (
    TransformSpec,
    piecewise_monotonic_power,
)
from research_sae_m549u_encode_jsonl import (
    apply_trained_compiler,
    load_trained_compiler,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m549u-stage2-fixed-bm25')
DEFAULT_TASKS = (
    'ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,'
    'ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,'
    'HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M549U fixed BM25 alpha compatibility matrix.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--seed', type=int, default=5535)
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument('--alpha', type=float, default=0.10)
    parser.add_argument('--m549-tail-top-k', type=int, default=768)
    parser.add_argument('--m549-tail-gamma', type=float, default=1.02562527)
    parser.add_argument('--transform-block-size', type=int, default=4096)
    parser.add_argument('--compiler-checkpoint', type=Path, default=None)
    parser.add_argument('--compiler-name', default='m549u_active_locked')
    parser.add_argument('--compiler-device', default='cpu')
    parser.add_argument('--compiler-batch-size', type=int, default=2048)
    parser.add_argument('--json-name', default='m549u_stage2_fixed_bm25.json')
    parser.add_argument('--report-name', default='m549u_stage2_fixed_bm25.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m549u-stage2] {message}', flush=True)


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


def m549_surface(
    matrix: np.ndarray,
    *,
    block_size: int,
    tail_gamma: float,
    tail_top_k: int,
) -> np.ndarray:
    spec = TransformSpec(
        kind='tail',
        name='tail768_1p025625',
        params=(float(tail_top_k), float(tail_gamma)),
    )
    return piecewise_monotonic_power(
        matrix,
        block_size=block_size,
        spec=spec,
    )


def ranking_from_scores(
    doc_ids: Sequence[str],
    scores: np.ndarray,
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    indices = top_indices(scores, top_k=top_k)
    return [
        (str(doc_ids[int(index)]), float(scores[int(index)]))
        for index in indices.tolist()
    ]


def fixed_blend_scores(
    base_scores: np.ndarray,
    bm25_scores: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    return zscore(base_scores) + float(alpha) * zscore(bm25_scores)


def build_rankings(
    *,
    alpha: float,
    bm25_scores_by_query: list[np.ndarray],
    doc_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_ids: Sequence[str],
    query_matrix: np.ndarray,
    source: str,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    rankings: dict[str, list[tuple[str, float]]] = {}
    doc_t = doc_matrix.T
    for query_index, query_id in enumerate(query_ids):
        base_scores = query_matrix[int(query_index)] @ doc_t
        if '_bm25_zblend' in source:
            scores = fixed_blend_scores(
                base_scores,
                bm25_scores_by_query[int(query_index)],
                alpha=alpha,
            )
        else:
            scores = base_scores
        rankings[str(query_id)] = ranking_from_scores(
            doc_ids,
            scores,
            top_k=top_k,
        )
    return rankings


def score_rows(
    *,
    alpha: float,
    bm25_scores_by_query: list[np.ndarray],
    doc_ids: Sequence[str],
    exact_rankings: dict[str, list[tuple[str, float]]],
    matrix_by_source: dict[str, tuple[np.ndarray, np.ndarray]],
    qrels: dict[str, dict[str, float]],
    query_ids: Sequence[str],
    top_k: int,
) -> list[dict[str, Any]]:
    rows = []
    for source, (doc_matrix, query_matrix) in matrix_by_source.items():
        rankings = build_rankings(
            alpha=alpha,
            bm25_scores_by_query=bm25_scores_by_query,
            doc_ids=doc_ids,
            doc_matrix=doc_matrix,
            query_ids=query_ids,
            query_matrix=query_matrix,
            source=source,
            top_k=top_k,
        )
        row = score_source(rankings=rankings, qrels=qrels)
        row['source'] = source
        row['dense_overlap_at_100'] = overlap_at_k(
            rankings,
            exact_rankings,
            k=100,
        )
        rows.append(row)
    return rows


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


def apply_compiler_matrix(
    matrix: np.ndarray,
    *,
    args: argparse.Namespace,
) -> np.ndarray:
    if args.compiler_checkpoint is None:
        raise ValueError('--compiler-checkpoint is required')
    compiler, _checkpoint = load_trained_compiler(
        args.compiler_checkpoint,
        device_name=args.compiler_device,
    )
    return safe_normalize(
        apply_trained_compiler(
            matrix,
            batch_size=args.compiler_batch_size,
            compiler=compiler,
            device_name=args.compiler_device,
        ),
    )


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    task = task_root.name
    log(f'{task}: load rows')
    documents = sample_rows(
        load_matrix_rows(task_root / 'documents.jsonl'),
        limit=args.doc_limit,
        rng=rng,
    )
    queries = sample_rows(
        load_matrix_rows(task_root / 'queries.jsonl'),
        limit=args.query_limit,
        rng=rng,
    )
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    if not qrels:
        raise ValueError(f'{task}: no qrels after optional limits')
    doc_dense = safe_normalize(documents.matrix.copy())
    query_dense = safe_normalize(queries.matrix.copy())
    log(f'{task}: build BM25 docs={len(documents.ids)} queries={len(qrels)}')
    bm25 = build_bm25(documents.texts, k1=args.bm25_k1, b=args.bm25_b)
    bm25_scores_by_query = [
        bm25.score_query(query_text)
        for query_text in queries.texts
    ]

    log(f'{task}: build M549 canonical surface')
    doc_m549 = m549_surface(
        doc_dense,
        block_size=args.transform_block_size,
        tail_gamma=args.m549_tail_gamma,
        tail_top_k=args.m549_tail_top_k,
    )
    query_m549 = m549_surface(
        query_dense,
        block_size=args.transform_block_size,
        tail_gamma=args.m549_tail_gamma,
        tail_top_k=args.m549_tail_top_k,
    )

    log(f'{task}: build active compiler surface')
    doc_compiler = apply_compiler_matrix(doc_dense, args=args)
    query_compiler = apply_compiler_matrix(query_dense, args=args)

    log(f'{task}: rank exact dense')
    exact_rankings = build_rankings(
        alpha=args.alpha,
        bm25_scores_by_query=bm25_scores_by_query,
        doc_ids=documents.ids,
        doc_matrix=doc_dense,
        query_ids=queries.ids,
        query_matrix=query_dense,
        source='exact_dense',
        top_k=args.top_k,
    )

    source_name = str(args.compiler_name)
    matrix_by_source = {
        'exact_dense': (doc_dense, query_dense),
        'm549_tail768': (doc_m549, query_m549),
        source_name: (doc_compiler, query_compiler),
        'm549_bm25_zblend_a010': (doc_m549, query_m549),
        f'{source_name}_bm25_zblend': (doc_compiler, query_compiler),
    }
    rows = score_rows(
        alpha=args.alpha,
        bm25_scores_by_query=bm25_scores_by_query,
        doc_ids=documents.ids,
        exact_rankings=exact_rankings,
        matrix_by_source=matrix_by_source,
        qrels=qrels,
        query_ids=queries.ids,
        top_k=args.top_k,
    )
    del doc_dense, query_dense, doc_m549, query_m549
    del doc_compiler, query_compiler
    gc.collect()
    return {
        'doc_count': len(documents.ids),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'query_count': len(queries.ids),
        'qrel_queries': len(qrels),
        'rows': rows,
        'task': task,
    }


def metric_mean(rows: Sequence[dict[str, Any]], metric: str) -> float:
    return round(float(np.mean([
        float(row['metrics'].get(metric, 0.0))
        for row in rows
    ])), 5)


def scalar_mean(rows: Sequence[dict[str, Any]], key: str) -> float:
    return round(float(np.mean([float(row.get(key, 0.0)) for row in rows])), 5)


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        for row in unit['rows']:
            grouped.setdefault(str(row['source']), []).append(row)
    macro = {}
    for source, rows in sorted(grouped.items()):
        macro[source] = {
            'dense_overlap_at_100': scalar_mean(rows, 'dense_overlap_at_100'),
            'map_at_100': metric_mean(rows, 'map_at_100'),
            'mrr_at_20': metric_mean(rows, 'mrr_at_20'),
            'ndcg_at_10': metric_mean(rows, 'ndcg_at_10'),
            'recall_at_100': metric_mean(rows, 'recall_at_100'),
            'tasks': len(rows),
        }
    exact = macro.get('exact_dense', {})
    exact_ndcg = float(exact.get('ndcg_at_10', 0.0))
    exact_recall = float(exact.get('recall_at_100', 0.0))
    for row in macro.values():
        row['delta_ndcg_at_10_vs_exact'] = round(
            float(row['ndcg_at_10']) - exact_ndcg,
            5,
        )
        row['delta_recall_at_100_vs_exact'] = round(
            float(row['recall_at_100']) - exact_recall,
            5,
        )
    return {'source_macro': macro}


def fmt_float(value: Any) -> str:
    return f'{float(value):.5f}'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['summary']['source_macro']
    lines = [
        '# M549U Stage-2 Fixed BM25 Compatibility',
        '',
        'This report compares M549U against canonical M549 under the fixed',
        'M550-style BM25 z-blend.  It does not train or tune a fusion model.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Alpha: `{payload['config']['alpha']}`",
        f"- Compiler checkpoint: `{payload['config']['compiler_checkpoint']}`",
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | dNDCG | dR@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    order = [
        'exact_dense',
        'm549_tail768',
        payload['config']['compiler_name'],
        'm549_bm25_zblend_a010',
        f"{payload['config']['compiler_name']}_bm25_zblend",
    ]
    for source in order:
        row = macro.get(source)
        if row is None:
            continue
        lines.append(
            f'| `{source}` | {fmt_float(row["ndcg_at_10"])} | '
            f'{fmt_float(row["map_at_100"])} | '
            f'{fmt_float(row["recall_at_100"])} | '
            f'{fmt_float(row["mrr_at_20"])} | '
            f'{fmt_float(row["dense_overlap_at_100"])} | '
            f'{fmt_float(row["delta_ndcg_at_10_vs_exact"])} | '
            f'{fmt_float(row["delta_recall_at_100_vs_exact"])} |',
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        '| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for row in unit['rows']:
            metrics = row['metrics']
            lines.append(
                f'| `{unit["task"]}` | `{row["source"]}` | '
                f'{fmt_float(metrics["ndcg_at_10"])} | '
                f'{fmt_float(metrics["map_at_100"])} | '
                f'{fmt_float(metrics["recall_at_100"])} | '
                f'{fmt_float(metrics["mrr_at_20"])} | '
                f'{fmt_float(row["dense_overlap_at_100"])} |',
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    task_roots = [args.shared_root / task for task in parse_csv(args.tasks)]
    for root in task_roots:
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')
    units = [run_task(root, args=args) for root in task_roots]
    payload = {
        'config': {
            'alpha': float(args.alpha),
            'bm25_b': float(args.bm25_b),
            'bm25_k1': float(args.bm25_k1),
            'compiler_checkpoint': (
                str(args.compiler_checkpoint)
                if args.compiler_checkpoint is not None
                else ''
            ),
            'compiler_name': str(args.compiler_name),
            'doc_limit': int(args.doc_limit),
            'm549_tail_gamma': float(args.m549_tail_gamma),
            'm549_tail_top_k': int(args.m549_tail_top_k),
            'query_limit': int(args.query_limit),
            'seed': int(args.seed),
            'shared_root': str(args.shared_root),
            'tasks': parse_csv(args.tasks),
            'top_k': int(args.top_k),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize(units),
        'units': units,
    }
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    log(f'wrote {args.output_root / args.json_name}')
    log(f'wrote {args.output_root / args.report_name}')


if __name__ == '__main__':
    main()
