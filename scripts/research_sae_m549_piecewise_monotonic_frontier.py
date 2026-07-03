#!/usr/bin/env python3
"""M549 BM25-pre piecewise monotonic frontier.

M548 showed that a small global monotonic power can improve teacher
distribution fit while preserving dense retrieval behavior.  M549 stays in the
same pre-BM25 stage, but tests a more constrained family: keep the strongest
per-row coordinates near identity and apply larger monotonic power only to
lower-ranked coordinates.

This script does not train on qrels and does not use BM25.  Qrels are used only
as a safety surface for dense-only retrieval preservation.
"""

from __future__ import annotations

import argparse
import gc
import json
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
from research_sae_m536_overcomplete_corpus_product_distill import (
    support_kl_numpy,
)
from research_sae_m549u_encode_jsonl import (
    apply_trained_compiler,
    load_trained_compiler,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m549-piecewise-monotonic-frontier')
DEFAULT_TASKS = (
    'ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,'
    'ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,'
    'HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3'
)
DEFAULT_TRANSFORMS = (
    'gamma_1p025625=global:1.02562527,'
    'tail128_1p04=tail:128:1.04,'
    'tail128_1p06=tail:128:1.06,'
    'tail256_1p04=tail:256:1.04,'
    'tail256_1p06=tail:256:1.06,'
    'tail512_1p06=tail:512:1.06,'
    'band128_512=band:128:1.0:512:1.02562527:1.06'
)


@dataclass(frozen=True)
class TransformSpec:
    kind: str
    name: str
    params: tuple[float, ...]


@dataclass(frozen=True)
class CompilerSpec:
    name: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M549 BM25-pre piecewise monotonic frontier.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument(
        '--preserve-qrel-docs',
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            'When --doc-limit is active, include positive qrel docs for the '
            'sampled queries before filling the remaining budget randomly.'
        ),
    )
    parser.add_argument('--seed', type=int, default=549)
    parser.add_argument('--transforms', default=DEFAULT_TRANSFORMS)
    parser.add_argument(
        '--compiler-checkpoints',
        default='',
        help='Comma-separated diagnostic trained compiler specs: name=/path.pt.',
    )
    parser.add_argument(
        '--compiler-device',
        default='cpu',
        help='Device used when applying trained compiler checkpoints.',
    )
    parser.add_argument(
        '--compiler-batch-size',
        type=int,
        default=2048,
        help='Batch size for applying trained compiler checkpoints.',
    )
    parser.add_argument('--transform-block-size', type=int, default=4096)
    parser.add_argument('--teacher-sample-rows', type=int, default=2048)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--max-recall-drop', type=float, default=0.0003)
    parser.add_argument('--min-overlap-at-100', type=float, default=0.994)
    parser.add_argument('--active-drop-tolerance', type=float, default=0.0)
    parser.add_argument('--support-drop-tolerance', type=float, default=0.0005)
    parser.add_argument(
        '--compressed-baselines',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Include dense_fp16 and row_int8 dense-only baselines.',
    )
    parser.add_argument(
        '--report-name',
        default='m549_piecewise_monotonic_frontier.md',
    )
    parser.add_argument(
        '--json-name',
        default='m549_piecewise_monotonic_frontier.json',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m549] {message}', flush=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def parse_transform_specs(raw: str) -> list[TransformSpec]:
    specs = []
    for item in parse_csv(raw):
        if '=' not in item:
            raise ValueError(f'invalid transform spec: {item}')
        name, body = item.split('=', 1)
        fields = [field.strip() for field in body.split(':')]
        if not name.strip() or len(fields) < 2:
            raise ValueError(f'invalid transform spec: {item}')
        kind = fields[0]
        params = tuple(float(field) for field in fields[1:])
        if kind == 'global' and len(params) != 1:
            raise ValueError(f'global expects gamma: {item}')
        if kind == 'tail' and len(params) != 2:
            raise ValueError(f'tail expects top_k:tail_gamma: {item}')
        if kind == 'head' and len(params) != 2:
            raise ValueError(f'head expects top_k:head_gamma: {item}')
        if kind == 'band' and len(params) != 5:
            raise ValueError(
                'band expects top_k:top_gamma:mid_k:mid_gamma:tail_gamma: '
                f'{item}',
            )
        if kind not in {'global', 'tail', 'head', 'band'}:
            raise ValueError(f'unknown transform kind: {kind}')
        specs.append(TransformSpec(kind=kind, name=name.strip(), params=params))
    if not specs:
        raise ValueError('at least one transform is required')
    return specs


def parse_compiler_specs(raw: str) -> list[CompilerSpec]:
    specs = []
    for item in parse_csv(raw):
        if '=' not in item:
            raise ValueError(f'invalid compiler checkpoint spec: {item}')
        name, path = item.split('=', 1)
        if not name.strip() or not path.strip():
            raise ValueError(f'invalid compiler checkpoint spec: {item}')
        specs.append(CompilerSpec(name=name.strip(), path=Path(path.strip())))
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


def take_rows(rows: MatrixRows, indices: np.ndarray) -> MatrixRows:
    indices = np.asarray(indices, dtype=np.int64)
    return MatrixRows(
        ids=[rows.ids[int(index)] for index in indices],
        matrix=rows.matrix[indices].copy(),
        texts=[rows.texts[int(index)] for index in indices],
    )


def sample_documents_for_queries(
    documents: MatrixRows,
    *,
    limit: int,
    qrels_path: Path,
    query_ids: set[str],
    rng: np.random.Generator,
) -> MatrixRows:
    if limit <= 0 or len(documents.ids) <= limit:
        return documents
    doc_id_to_index = {
        str(doc_id): index
        for index, doc_id in enumerate(documents.ids)
    }
    qrels = read_json(qrels_path)
    required: set[int] = set()
    if isinstance(qrels, dict):
        for query_id in query_ids:
            rels = qrels.get(str(query_id))
            if not isinstance(rels, dict):
                continue
            for doc_id, score in rels.items():
                try:
                    is_positive = float(score) > 0.0
                except (TypeError, ValueError):
                    is_positive = False
                if not is_positive:
                    continue
                index = doc_id_to_index.get(str(doc_id))
                if index is not None:
                    required.add(int(index))
    if len(required) >= limit:
        selected = rng.choice(
            np.asarray(sorted(required), dtype=np.int64),
            size=limit,
            replace=False,
        )
        return take_rows(documents, np.asarray(sorted(selected.tolist())))

    remaining_budget = limit - len(required)
    required_array = np.asarray(sorted(required), dtype=np.int64)
    required_mask = np.zeros((len(documents.ids),), dtype=bool)
    if len(required_array) > 0:
        required_mask[required_array] = True
    candidates = np.flatnonzero(~required_mask)
    fill = rng.choice(
        candidates,
        size=remaining_budget,
        replace=False,
    )
    selected = np.concatenate([required_array, fill.astype(np.int64)])
    return take_rows(documents, np.asarray(sorted(selected.tolist())))


def monotonic_power(matrix: np.ndarray, *, gamma: float) -> np.ndarray:
    values = np.sign(matrix) * np.power(
        np.maximum(np.abs(matrix), 1.0e-12),
        float(gamma),
    )
    return safe_normalize(values.astype(np.float32, copy=False))


def overwrite_topk_power(
    *,
    block: np.ndarray,
    output: np.ndarray,
    gamma: float,
    top_k: int,
) -> None:
    if top_k <= 0:
        return
    dims = block.shape[1]
    top_k = min(int(top_k), dims)
    if top_k >= dims:
        indices = np.tile(np.arange(dims, dtype=np.int64), (block.shape[0], 1))
    else:
        indices = np.argpartition(np.abs(block), -top_k, axis=1)[:, -top_k:]
    row_indices = np.arange(block.shape[0])[:, None]
    values = np.sign(block[row_indices, indices]) * np.power(
        np.maximum(np.abs(block[row_indices, indices]), 1.0e-12),
        float(gamma),
    )
    output[row_indices, indices] = values.astype(np.float32, copy=False)


def piecewise_monotonic_power(
    matrix: np.ndarray,
    *,
    block_size: int,
    spec: TransformSpec,
) -> np.ndarray:
    matrix = matrix.astype(np.float32, copy=False)
    output = np.empty_like(matrix, dtype=np.float32)
    block_size = max(1, int(block_size))
    for start in range(0, matrix.shape[0], block_size):
        stop = min(start + block_size, matrix.shape[0])
        block = matrix[start:stop]
        if spec.kind == 'global':
            transformed = monotonic_power(block, gamma=float(spec.params[0]))
            output[start:stop] = transformed
            continue
        if spec.kind == 'tail':
            top_k, tail_gamma = spec.params
            transformed = np.sign(block) * np.power(
                np.maximum(np.abs(block), 1.0e-12),
                float(tail_gamma),
            )
            overwrite_topk_power(
                block=block,
                output=transformed,
                gamma=1.0,
                top_k=int(top_k),
            )
            output[start:stop] = safe_normalize(transformed)
            continue
        if spec.kind == 'head':
            top_k, head_gamma = spec.params
            transformed = block.copy()
            overwrite_topk_power(
                block=block,
                output=transformed,
                gamma=float(head_gamma),
                top_k=int(top_k),
            )
            output[start:stop] = safe_normalize(transformed)
            continue
        top_k, top_gamma, mid_k, mid_gamma, tail_gamma = spec.params
        transformed = np.sign(block) * np.power(
            np.maximum(np.abs(block), 1.0e-12),
            float(tail_gamma),
        )
        overwrite_topk_power(
            block=block,
            output=transformed,
            gamma=float(mid_gamma),
            top_k=int(mid_k),
        )
        overwrite_topk_power(
            block=block,
            output=transformed,
            gamma=float(top_gamma),
            top_k=int(top_k),
        )
        output[start:stop] = safe_normalize(transformed)
    return safe_normalize(output)


def source_matrix(
    *,
    block_size: int,
    matrix: np.ndarray,
    source: str,
    spec: TransformSpec | None = None,
) -> np.ndarray:
    if source == 'exact_dense':
        return safe_normalize(matrix.copy())
    if source == 'dense_fp16':
        return safe_normalize(matrix.astype(np.float16).astype(np.float32))
    if source == 'row_int8':
        return quantize_symmetric(matrix, qmax=127)
    if source == 'piecewise_monotonic':
        if spec is None:
            raise ValueError('piecewise_monotonic requires a spec')
        return piecewise_monotonic_power(
            matrix,
            block_size=block_size,
            spec=spec,
        )
    raise ValueError(f'unknown source: {source}')


def compiler_source_matrix(
    matrix: np.ndarray,
    *,
    args: argparse.Namespace,
    spec: CompilerSpec,
) -> np.ndarray:
    compiler, _checkpoint = load_trained_compiler(
        spec.path,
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


def topk_recall(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    prefix: int,
    teacher_count: int,
) -> float:
    if predicted.size == 0:
        return 0.0
    dims = predicted.shape[1]
    prefix = min(max(1, int(prefix)), dims)
    teacher_count = min(max(1, int(teacher_count)), dims)
    pred_indices = np.argpartition(np.abs(predicted), -prefix, axis=1)[:, -prefix:]
    target_indices = np.argpartition(
        np.abs(target),
        -teacher_count,
        axis=1,
    )[:, -teacher_count:]
    pred_mask = np.zeros(predicted.shape, dtype=bool)
    target_mask = np.zeros(target.shape, dtype=bool)
    rows = np.arange(predicted.shape[0])[:, None]
    pred_mask[rows, pred_indices] = True
    target_mask[rows, target_indices] = True
    return float(np.mean(np.sum(pred_mask & target_mask, axis=1) / teacher_count))


def row_cosine(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = safe_normalize(left)
    right_norm = safe_normalize(right)
    return float(np.mean(np.sum(left_norm * right_norm, axis=1)))


def teacher_diagnostics(
    *,
    args: argparse.Namespace,
    matrix: np.ndarray,
    target: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, float]:
    if args.teacher_sample_rows > 0 and matrix.shape[0] > args.teacher_sample_rows:
        indices = np.asarray(
            sorted(
                rng.choice(
                    matrix.shape[0],
                    size=args.teacher_sample_rows,
                    replace=False,
                ).tolist(),
            ),
            dtype=np.int64,
        )
        matrix = matrix[indices]
        target = target[indices]
    return {
        'active_recall': topk_recall(
            matrix,
            target,
            prefix=args.active_dims,
            teacher_count=args.active_dims,
        ),
        'soft_support_kl': support_kl_numpy(
            matrix,
            target,
            support_prefix=args.support_prefix,
            temperature=args.support_temperature,
        ),
        'support_cosine': row_cosine(matrix, target),
        'top256_recall_teacher_top128': topk_recall(
            matrix,
            target,
            prefix=256,
            teacher_count=args.active_dims,
        ),
        'top512_recall_teacher_top512': topk_recall(
            matrix,
            target,
            prefix=args.support_prefix,
            teacher_count=args.support_prefix,
        ),
    }


def score_rankings(
    *,
    diagnostics: dict[str, float],
    exact_rankings: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
    rankings: dict[str, list[tuple[str, float]]],
    source: str,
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
    row['teacher_diagnostics'] = diagnostics
    return row


def append_source(
    *,
    args: argparse.Namespace,
    diagnostics_rng: np.random.Generator,
    doc_ids: Sequence[str],
    doc_matrix: np.ndarray,
    exact_rankings: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
    query_ids: Sequence[str],
    query_matrix: np.ndarray,
    source: str,
    source_rows: list[dict[str, Any]],
    compiler_checkpoint: str | None = None,
    spec: TransformSpec | None = None,
    teacher_target: np.ndarray,
) -> None:
    rankings = build_rankings(
        doc_ids=doc_ids,
        doc_matrix=doc_matrix,
        query_ids=query_ids,
        query_matrix=query_matrix,
        top_k=args.top_k,
        query_batch_size=args.query_batch_size,
    )
    diagnostics = teacher_diagnostics(
        args=args,
        matrix=doc_matrix,
        rng=diagnostics_rng,
        target=teacher_target,
    )
    row = score_rankings(
        diagnostics=diagnostics,
        exact_rankings=exact_rankings,
        qrels=qrels,
        rankings=rankings,
        source=source,
    )
    if spec is not None:
        row['transform'] = {
            'kind': spec.kind,
            'name': spec.name,
            'params': list(spec.params),
        }
    if compiler_checkpoint is not None:
        row['compiler_checkpoint'] = compiler_checkpoint
    source_rows.append(row)


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    diag_rng = np.random.default_rng(args.seed + 1701)
    task = task_root.name
    log(f'{task}: load matrix rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    queries = sample_rows(queries, limit=args.query_limit, rng=rng)
    qrels_path = task_root / 'quality_qrels.json'
    if args.preserve_qrel_docs:
        documents = sample_documents_for_queries(
            documents,
            limit=args.doc_limit,
            qrels_path=qrels_path,
            query_ids=set(queries.ids),
            rng=rng,
        )
    else:
        documents = sample_rows(documents, limit=args.doc_limit, rng=rng)
    qrels = load_qrels(
        qrels_path,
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
    exact_doc = source_matrix(
        block_size=args.transform_block_size,
        matrix=documents.matrix,
        source='exact_dense',
    )
    exact_query = source_matrix(
        block_size=args.transform_block_size,
        matrix=queries.matrix,
        source='exact_dense',
    )
    exact_rankings = build_rankings(
        doc_ids=documents.ids,
        doc_matrix=exact_doc,
        query_ids=queries.ids,
        query_matrix=exact_query,
        top_k=args.top_k,
        query_batch_size=args.query_batch_size,
    )
    teacher_target_doc = quantize_symmetric(exact_doc, qmax=127)
    source_rows.append(
        score_rankings(
            diagnostics=teacher_diagnostics(
                args=args,
                matrix=exact_doc,
                rng=diag_rng,
                target=teacher_target_doc,
            ),
            exact_rankings=exact_rankings,
            qrels=qrels,
            rankings=exact_rankings,
            source='exact_dense',
        ),
    )

    if args.compressed_baselines:
        for source in ['dense_fp16', 'row_int8']:
            log(f'{task}: rank {source}')
            doc_matrix = source_matrix(
                block_size=args.transform_block_size,
                matrix=documents.matrix,
                source=source,
            )
            query_matrix = source_matrix(
                block_size=args.transform_block_size,
                matrix=queries.matrix,
                source=source,
            )
            append_source(
                args=args,
                diagnostics_rng=diag_rng,
                doc_ids=documents.ids,
                doc_matrix=doc_matrix,
                exact_rankings=exact_rankings,
                qrels=qrels,
                query_ids=queries.ids,
                query_matrix=query_matrix,
                source=source,
                source_rows=source_rows,
                teacher_target=teacher_target_doc,
            )
            del doc_matrix, query_matrix
            gc.collect()

    for spec in parse_transform_specs(args.transforms):
        log(f'{task}: rank {spec.name} {spec.kind}={spec.params}')
        doc_matrix = source_matrix(
            block_size=args.transform_block_size,
            matrix=documents.matrix,
            source='piecewise_monotonic',
            spec=spec,
        )
        query_matrix = source_matrix(
            block_size=args.transform_block_size,
            matrix=queries.matrix,
            source='piecewise_monotonic',
            spec=spec,
        )
        append_source(
            args=args,
            diagnostics_rng=diag_rng,
            doc_ids=documents.ids,
            doc_matrix=doc_matrix,
            exact_rankings=exact_rankings,
            qrels=qrels,
            query_ids=queries.ids,
            query_matrix=query_matrix,
            source=spec.name,
            source_rows=source_rows,
            spec=spec,
            teacher_target=teacher_target_doc,
        )
        del doc_matrix, query_matrix
        gc.collect()

    for compiler_spec in parse_compiler_specs(args.compiler_checkpoints):
        log(f'{task}: rank compiler {compiler_spec.name} {compiler_spec.path}')
        doc_matrix = compiler_source_matrix(
            exact_doc,
            args=args,
            spec=compiler_spec,
        )
        query_matrix = compiler_source_matrix(
            exact_query,
            args=args,
            spec=compiler_spec,
        )
        append_source(
            args=args,
            diagnostics_rng=diag_rng,
            doc_ids=documents.ids,
            doc_matrix=doc_matrix,
            exact_rankings=exact_rankings,
            qrels=qrels,
            query_ids=queries.ids,
            query_matrix=query_matrix,
            source=compiler_spec.name,
            source_rows=source_rows,
            compiler_checkpoint=str(compiler_spec.path),
            teacher_target=teacher_target_doc,
        )
        del doc_matrix, query_matrix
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


def diagnostic_mean(rows: Sequence[dict[str, Any]], name: str) -> float:
    return float(np.mean([
        float(row['teacher_diagnostics'].get(name, 0.0))
        for row in rows
    ]))


def source_order(source: str) -> tuple[int, str]:
    if source == 'exact_dense':
        return (0, source)
    if source in {'dense_fp16', 'row_int8'}:
        return (1, source)
    return (2, source)


def summarize_sources(
    units: Sequence[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        for row in unit['source_rows']:
            grouped.setdefault(str(row['source']), []).append(row)
    macro = {}
    for source, rows in sorted(grouped.items(), key=lambda item: source_order(item[0])):
        transform = rows[0].get('transform')
        macro[source] = {
            'dense_overlap_at_10': scalar_mean(rows, 'dense_overlap_at_10'),
            'dense_overlap_at_100': scalar_mean(rows, 'dense_overlap_at_100'),
            'map_at_100': metric_mean(rows, 'map_at_100'),
            'mrr_at_20': metric_mean(rows, 'mrr_at_20'),
            'ndcg_at_10': metric_mean(rows, 'ndcg_at_10'),
            'recall_at_100': metric_mean(rows, 'recall_at_100'),
            'teacher_active_recall': round(
                diagnostic_mean(rows, 'active_recall'),
                8,
            ),
            'teacher_kl': round(diagnostic_mean(rows, 'soft_support_kl'), 8),
            'teacher_support_cosine': round(
                diagnostic_mean(rows, 'support_cosine'),
                8,
            ),
            'tasks': len(rows),
        }
        if transform:
            macro[source]['transform'] = transform
        if rows[0].get('compiler_checkpoint'):
            macro[source]['compiler_checkpoint'] = rows[0]['compiler_checkpoint']
    exact = macro.get('exact_dense', {})
    exact_ndcg = float(exact.get('ndcg_at_10', 0.0))
    exact_recall = float(exact.get('recall_at_100', 0.0))
    exact_active = float(exact.get('teacher_active_recall', 0.0))
    exact_support = float(exact.get('teacher_support_cosine', 0.0))
    exact_kl = float(exact.get('teacher_kl', 0.0))
    for source, row in macro.items():
        row['delta_ndcg_at_10_vs_exact'] = round(
            row['ndcg_at_10'] - exact_ndcg,
            5,
        )
        row['delta_recall_at_100_vs_exact'] = round(
            row['recall_at_100'] - exact_recall,
            5,
        )
        row['teacher_active_drop_vs_exact'] = round(
            exact_active - float(row['teacher_active_recall']),
            8,
        )
        row['teacher_kl_improvement_vs_exact'] = round(
            exact_kl - float(row['teacher_kl']),
            8,
        )
        row['teacher_kl_relative_improvement_vs_exact'] = round(
            (
                (exact_kl - float(row['teacher_kl'])) / exact_kl
                if exact_kl > 0.0
                else 0.0
            ),
            8,
        )
        row['teacher_support_drop_vs_exact'] = round(
            exact_support - float(row['teacher_support_cosine']),
            8,
        )
        recall_ok = row['delta_recall_at_100_vs_exact'] >= -args.max_recall_drop
        overlap_ok = row['dense_overlap_at_100'] >= args.min_overlap_at_100
        active_ok = (
            row['teacher_active_drop_vs_exact']
            <= args.active_drop_tolerance
        )
        support_ok = (
            row['teacher_support_drop_vs_exact']
            <= args.support_drop_tolerance
        )
        kl_ok = row['teacher_kl_improvement_vs_exact'] > 0.0
        is_transform = 'transform' in row
        row['retrieval_gate_ok'] = bool(recall_ok and overlap_ok)
        row['teacher_gate_ok'] = bool(active_ok and support_ok and kl_ok)
        row['overall_gate_ok'] = bool(
            is_transform
            and row['retrieval_gate_ok']
            and row['teacher_gate_ok']
        )
    return macro


def select_candidate(macro: dict[str, Any]) -> dict[str, Any] | None:
    candidates = [
        {'source': source, **row}
        for source, row in macro.items()
        if row.get('overall_gate_ok')
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda row: (
            float(row['teacher_kl_improvement_vs_exact']),
            float(row['teacher_support_cosine']),
            float(row['dense_overlap_at_100']),
            float(row['ndcg_at_10']),
        ),
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['summary']['source_macro']
    selected = payload['summary'].get('selected_candidate')
    lines = [
        '# M549 BM25-Pre Piecewise Monotonic Frontier',
        '',
        'M549 stays before BM25 and search-aware training.  It tests whether',
        'rank-piecewise monotonic power can improve the dense-derived teacher',
        'fit without leaving the dense-equivalent retrieval regime.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Transforms: `{payload['config']['transforms']}`",
        f"- Compiler checkpoints: `{payload['config']['compiler_checkpoints']}`",
        f"- Teacher sample rows: `{payload['config']['teacher_sample_rows']}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Support prefix: `{payload['config']['support_prefix']}`",
        '',
        '## Selection',
        '',
    ]
    if selected:
        lines.extend([
            f"- Selected transform: `{selected['source']}`",
            (
                '- Teacher KL relative improvement: '
                f"`{selected['teacher_kl_relative_improvement_vs_exact']:.2%}`"
            ),
            (
                '- Support drop vs exact: '
                f"`{selected['teacher_support_drop_vs_exact']:.8f}`"
            ),
            (
                '- Dense overlap@100: '
                f"`{selected['dense_overlap_at_100']:.5f}`"
            ),
            (
                '- Retrieval delta NDCG@10 vs exact: '
                f"`{selected['delta_ndcg_at_10_vs_exact']:.5f}`"
            ),
        ])
    else:
        lines.append('- No non-baseline transform passed all gates.')
    lines.extend([
        '',
        '## Macro',
        '',
        (
            '| Source | Kind | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | '
            'dNDCG | dR@100 | Teacher Cos | KL | KL Rel | Gate |'
        ),
        (
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
            '---: | ---: | ---: | --- |'
        ),
    ])
    for source, row in macro.items():
        transform = row.get('transform') or {}
        kind = transform.get('kind', '')
        gate = 'pass' if row.get('overall_gate_ok') else 'fail'
        if source in {'exact_dense', 'dense_fp16', 'row_int8'}:
            gate = 'baseline'
        lines.append(
            f'| `{source}` | `{kind}` | {row["ndcg_at_10"]:.5f} | '
            f'{row["map_at_100"]:.5f} | {row["recall_at_100"]:.5f} | '
            f'{row["mrr_at_20"]:.5f} | {row["dense_overlap_at_100"]:.5f} | '
            f'{row["delta_ndcg_at_10_vs_exact"]:.5f} | '
            f'{row["delta_recall_at_100_vs_exact"]:.5f} | '
            f'{row["teacher_support_cosine"]:.8f} | '
            f'{row["teacher_kl"]:.8f} | '
            f'{row["teacher_kl_relative_improvement_vs_exact"]:.2%} | '
            f'{gate} |',
        )
    lines.extend([
        '',
        'Gate:',
        '',
        f"- Recall@100 drop no worse than `{payload['config']['max_recall_drop']}`",
        f"- Dense overlap@100 at least `{payload['config']['min_overlap_at_100']}`",
        (
            '- Teacher active drop no worse than '
            f"`{payload['config']['active_drop_tolerance']}`"
        ),
        (
            '- Teacher support cosine drop no worse than '
            f"`{payload['config']['support_drop_tolerance']}`"
        ),
        '- Teacher KL must improve versus exact dense.',
        '',
        '## Per Task',
        '',
        '| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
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
    macro = summarize_sources(units, args=args)
    payload = {
        'config': {
            'active_dims': int(args.active_dims),
            'active_drop_tolerance': float(args.active_drop_tolerance),
            'compressed_baselines': bool(args.compressed_baselines),
            'compiler_batch_size': int(args.compiler_batch_size),
            'compiler_checkpoints': args.compiler_checkpoints,
            'compiler_device': args.compiler_device,
            'doc_limit': int(args.doc_limit),
            'max_recall_drop': float(args.max_recall_drop),
            'min_overlap_at_100': float(args.min_overlap_at_100),
            'query_batch_size': int(args.query_batch_size),
            'query_limit': int(args.query_limit),
            'seed': int(args.seed),
            'shared_root': str(args.shared_root),
            'support_drop_tolerance': float(args.support_drop_tolerance),
            'support_prefix': int(args.support_prefix),
            'support_temperature': float(args.support_temperature),
            'tasks': tasks,
            'teacher_sample_rows': int(args.teacher_sample_rows),
            'top_k': int(args.top_k),
            'transform_block_size': int(args.transform_block_size),
            'transforms': args.transforms,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {
            'selected_candidate': select_candidate(macro),
            'source_macro': macro,
        },
        'units': units,
    }
    output_root = args.output_root
    write_json(output_root / args.json_name, payload)
    render_markdown(output_root / args.report_name, payload)
    log(f'wrote {output_root / args.json_name}')
    log(f'wrote {output_root / args.report_name}')


if __name__ == '__main__':
    main()
