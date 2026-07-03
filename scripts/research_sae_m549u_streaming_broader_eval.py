#!/usr/bin/env python3
"""Streaming broader-matrix validation for the M549U first-stage surface.

This evaluator keeps the M549U stage-1 boundary strict:

    dense root rows -> canonical M549 tail compiler or trained compiler

It does not use BM25, qrels-specific training, fusion, or dataset-specific
selection.  Qrels are used only after rankings are produced to compute metrics.
Documents are streamed so official BEIR roots can be evaluated without loading
large document matrices into memory.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from research_sae_m393_mteb_tail_bm25_eval import (
    MatrixRows,
    load_matrix_rows,
    score_source,
    write_json,
)
from research_sae_m549_piecewise_monotonic_frontier import (
    CompilerSpec,
    TransformSpec,
    parse_compiler_specs,
    parse_transform_specs,
    piecewise_monotonic_power,
)
from research_sae_m549u_encode_jsonl import (
    apply_trained_compiler,
    load_trained_compiler,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m549u-streaming-broader-eval')
DEFAULT_TRANSFORMS = 'tail768_1p025625=tail:768:1.02562527'


@dataclass(frozen=True)
class SourceBundle:
    compiler: Any | None
    compiler_spec: CompilerSpec | None
    name: str
    transform_spec: TransformSpec | None


class StreamingTopK:
    """Keep per-query top-k state on device while streaming document batches."""

    def __init__(
        self,
        *,
        device: torch.device,
        query_count: int,
        top_k: int,
    ) -> None:
        self.top_k = int(top_k)
        shape = (int(query_count), self.top_k)
        self.values = torch.full(
            shape,
            -torch.inf,
            dtype=torch.float32,
            device=device,
        )
        self.indices = torch.full(
            shape,
            -1,
            dtype=torch.long,
            device=device,
        )

    def update(
        self,
        *,
        doc_indices: torch.Tensor,
        query_start: int,
        scores: torch.Tensor,
    ) -> None:
        if scores.numel() == 0:
            return
        limit = min(self.top_k, int(scores.size(1)))
        values, local_indices = scores.topk(k=limit, dim=1)
        global_indices = doc_indices[local_indices]
        query_stop = query_start + int(scores.size(0))
        previous_values = self.values[query_start:query_stop]
        previous_indices = self.indices[query_start:query_stop]
        merged_values = torch.cat([previous_values, values], dim=1)
        merged_indices = torch.cat([previous_indices, global_indices], dim=1)
        top_values, merge_indices = merged_values.topk(k=self.top_k, dim=1)
        top_indices = merged_indices.gather(1, merge_indices)
        self.values[query_start:query_stop] = top_values
        self.indices[query_start:query_stop] = top_indices

    def to_rankings(
        self,
        *,
        doc_ids: Sequence[str],
        query_ids: Sequence[str],
    ) -> dict[str, list[tuple[str, float]]]:
        values = self.values.detach().cpu().numpy()
        indices = self.indices.detach().cpu().numpy()
        rankings: dict[str, list[tuple[str, float]]] = {}
        for query_offset, query_id in enumerate(query_ids):
            ranking = []
            for score, doc_index in zip(values[query_offset], indices[query_offset]):
                if int(doc_index) >= 0:
                    ranking.append((doc_ids[int(doc_index)], float(score)))
            rankings[str(query_id)] = ranking
        return rankings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Stream M549U first-stage dense/tail/compiler validation.',
    )
    parser.add_argument('--shared-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', required=True)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--transforms', default=DEFAULT_TRANSFORMS)
    parser.add_argument('--compiler-checkpoints', default='')
    parser.add_argument('--compiler-device', default='')
    parser.add_argument('--compiler-batch-size', type=int, default=2048)
    parser.add_argument('--transform-block-size', type=int, default=4096)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--seed', type=int, default=5537)
    parser.add_argument('--json-name', default='m549u_streaming_broader.json')
    parser.add_argument('--report-name', default='m549u_streaming_broader.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m549u-stream] {message}', flush=True)


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def resolve_torch_device(requested: str) -> torch.device:
    if requested == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(requested)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    values = matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1.0e-12)).astype(np.float32)


def sample_queries(
    queries: MatrixRows,
    *,
    limit: int,
    seed: int,
) -> MatrixRows:
    if limit <= 0 or len(queries.ids) <= limit:
        return queries
    rng = np.random.default_rng(seed)
    indices = np.asarray(
        sorted(rng.choice(len(queries.ids), size=limit, replace=False)),
        dtype=np.int64,
    )
    return MatrixRows(
        ids=[queries.ids[int(index)] for index in indices],
        matrix=queries.matrix[indices].copy(),
        texts=[queries.texts[int(index)] for index in indices],
    )


def load_qrels_for_queries(
    path: Path,
    *,
    query_ids: set[str],
) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    output: dict[str, dict[str, float]] = {}
    for query_id, values in payload.items():
        if str(query_id) not in query_ids or not isinstance(values, dict):
            continue
        rels = {
            str(doc_id): float(score)
            for doc_id, score in values.items()
            if float(score) > 0.0
        }
        if rels:
            output[str(query_id)] = rels
    return output


def overlap_at_k(
    left: dict[str, list[tuple[str, float]]],
    right: dict[str, list[tuple[str, float]]],
    *,
    k: int,
) -> float:
    values: list[float] = []
    for query_id, left_ranking in left.items():
        right_ranking = right.get(query_id, [])
        left_set = {doc_id for doc_id, _score in left_ranking[:k]}
        right_set = {doc_id for doc_id, _score in right_ranking[:k]}
        if left_set or right_set:
            values.append(len(left_set & right_set) / float(max(len(left_set), 1)))
    return round(float(np.mean(values)), 5) if values else 0.0


def source_matrix(
    matrix: np.ndarray,
    *,
    args: argparse.Namespace,
    source: SourceBundle,
) -> np.ndarray:
    root = normalize_rows(matrix.copy())
    if source.name == 'exact_dense':
        return root
    if source.transform_spec is not None:
        return piecewise_monotonic_power(
            root,
            block_size=args.transform_block_size,
            spec=source.transform_spec,
        )
    if source.compiler is not None and source.compiler_spec is not None:
        return normalize_rows(
            apply_trained_compiler(
                root,
                batch_size=args.compiler_batch_size,
                compiler=source.compiler,
                device_name=args.compiler_device or args.device,
            ),
        )
    raise ValueError(f'cannot build source matrix for {source.name}')


def build_sources(args: argparse.Namespace) -> list[SourceBundle]:
    sources = [
        SourceBundle(
            compiler=None,
            compiler_spec=None,
            name='exact_dense',
            transform_spec=None,
        ),
    ]
    for spec in parse_transform_specs(args.transforms):
        sources.append(
            SourceBundle(
                compiler=None,
                compiler_spec=None,
                name=spec.name,
                transform_spec=spec,
            ),
        )
    for spec in parse_compiler_specs(args.compiler_checkpoints):
        compiler, _checkpoint = load_trained_compiler(
            spec.path,
            device_name=args.compiler_device or args.device,
        )
        sources.append(
            SourceBundle(
                compiler=compiler,
                compiler_spec=spec,
                name=spec.name,
                transform_spec=None,
            ),
        )
    return sources


def stream_rankings_for_task(
    task_root: Path,
    *,
    args: argparse.Namespace,
    device: torch.device,
    sources: Sequence[SourceBundle],
) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'{task}: load queries')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    queries = sample_queries(
        queries,
        limit=args.query_limit,
        seed=args.seed,
    )
    qrels = load_qrels_for_queries(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
    )
    if not qrels:
        raise ValueError(f'{task}: no qrels for selected queries')

    log(f'{task}: build query sources')
    query_tensors: dict[str, torch.Tensor] = {}
    for source in sources:
        query_matrix = source_matrix(queries.matrix, args=args, source=source)
        query_tensors[source.name] = torch.as_tensor(
            query_matrix,
            dtype=torch.float32,
            device=device,
        )

    states = {
        source.name: StreamingTopK(
            device=device,
            query_count=len(queries.ids),
            top_k=args.top_k,
        )
        for source in sources
    }
    doc_ids: list[str] = []
    doc_indices: list[int] = []
    doc_vectors: list[np.ndarray] = []
    all_doc_ids: list[str] = []
    docs_seen = 0
    docs_with_embeddings = 0

    def flush_docs() -> None:
        nonlocal doc_ids, doc_indices, doc_vectors
        if not doc_vectors:
            return
        root = normalize_rows(np.stack(doc_vectors).astype(np.float32))
        doc_index_tensor = torch.as_tensor(
            doc_indices,
            dtype=torch.long,
            device=device,
        )
        for source in sources:
            doc_matrix = source_matrix(root, args=args, source=source)
            doc_tensor = torch.as_tensor(
                doc_matrix,
                dtype=torch.float32,
                device=device,
            )
            query_tensor = query_tensors[source.name]
            for start in range(0, len(queries.ids), args.query_batch_size):
                stop = min(start + args.query_batch_size, len(queries.ids))
                scores = query_tensor[start:stop] @ doc_tensor.T
                states[source.name].update(
                    doc_indices=doc_index_tensor,
                    query_start=start,
                    scores=scores,
                )
        doc_ids = []
        doc_indices = []
        doc_vectors = []

    log(f'{task}: stream documents')
    for row in iter_jsonl(task_root / 'documents.jsonl'):
        docs_seen += 1
        embedding = row.get('embedding')
        if isinstance(embedding, list) and embedding:
            doc_id = str(row.get('id') or row.get('record_id'))
            doc_ids.append(doc_id)
            doc_indices.append(len(all_doc_ids))
            all_doc_ids.append(doc_id)
            doc_vectors.append(np.asarray(embedding, dtype=np.float32))
            docs_with_embeddings += 1
        if len(doc_vectors) >= args.doc_batch_size:
            flush_docs()
        if args.doc_limit > 0 and docs_seen >= args.doc_limit:
            break
        if docs_seen % 50000 == 0:
            log(f'{task}: docs_seen={docs_seen}')
    flush_docs()

    log(f'{task}: score rankings')
    rankings_by_source = {
        source.name: states[source.name].to_rankings(
            doc_ids=all_doc_ids,
            query_ids=queries.ids,
        )
        for source in sources
    }
    exact_rankings = rankings_by_source['exact_dense']
    source_rows: list[dict[str, Any]] = []
    for source in sources:
        rankings = rankings_by_source[source.name]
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
        row['source'] = source.name
        if source.transform_spec is not None:
            row['transform'] = {
                'kind': source.transform_spec.kind,
                'name': source.transform_spec.name,
                'params': list(source.transform_spec.params),
            }
        if source.compiler_spec is not None:
            row['compiler_checkpoint'] = str(source.compiler_spec.path)
        source_rows.append(row)

    return {
        'doc_count_seen': int(docs_seen),
        'doc_count_with_embeddings': int(docs_with_embeddings),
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


def summarize_sources(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        for row in unit['source_rows']:
            grouped.setdefault(str(row['source']), []).append(row)
    exact_rows = grouped.get('exact_dense', [])
    exact_ndcg = metric_mean(exact_rows, 'ndcg_at_10') if exact_rows else 0.0
    exact_recall = metric_mean(exact_rows, 'recall_at_100') if exact_rows else 0.0
    macro: dict[str, Any] = {}
    for source, rows in grouped.items():
        macro[source] = {
            'dense_overlap_at_10': scalar_mean(rows, 'dense_overlap_at_10'),
            'dense_overlap_at_100': scalar_mean(rows, 'dense_overlap_at_100'),
            'map_at_100': metric_mean(rows, 'map_at_100'),
            'mrr_at_20': metric_mean(rows, 'mrr_at_20'),
            'ndcg_at_10': metric_mean(rows, 'ndcg_at_10'),
            'recall_at_100': metric_mean(rows, 'recall_at_100'),
            'tasks': len(rows),
        }
        macro[source]['delta_ndcg_at_10_vs_exact'] = round(
            macro[source]['ndcg_at_10'] - exact_ndcg,
            5,
        )
        macro[source]['delta_recall_at_100_vs_exact'] = round(
            macro[source]['recall_at_100'] - exact_recall,
            5,
        )
        if rows[0].get('transform'):
            macro[source]['transform'] = rows[0]['transform']
        if rows[0].get('compiler_checkpoint'):
            macro[source]['compiler_checkpoint'] = rows[0][
                'compiler_checkpoint'
            ]
    return macro


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M549U Streaming Broader Validation',
        '',
        'This is a first-stage-only streaming validation.  It uses no BM25,',
        'fusion, qrels-specific training, or per-dataset selection.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Transforms: `{payload['config']['transforms']}`",
        f"- Compiler checkpoints: `{payload['config']['compiler_checkpoints']}`",
        f"- Top-k: `{payload['config']['top_k']}`",
        '',
        '## Macro',
        '',
        (
            '| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | '
            'dNDCG | dR@100 |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in payload['summary']['source_macro'].items():
        lines.append(
            f"| `{source}` | {row['ndcg_at_10']:.5f} | "
            f"{row['map_at_100']:.5f} | {row['recall_at_100']:.5f} | "
            f"{row['mrr_at_20']:.5f} | {row['dense_overlap_at_100']:.5f} | "
            f"{row['delta_ndcg_at_10_vs_exact']:.5f} | "
            f"{row['delta_recall_at_100_vs_exact']:.5f} |",
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        '| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for row in unit['source_rows']:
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
    device = resolve_torch_device(args.device)
    if args.compiler_device == '':
        args.compiler_device = str(device)
    sources = build_sources(args)
    tasks = parse_csv(args.tasks)
    units = [
        stream_rankings_for_task(
            args.shared_root / task,
            args=args,
            device=device,
            sources=sources,
        )
        for task in tasks
    ]
    payload = {
        'config': {
            'compiler_batch_size': int(args.compiler_batch_size),
            'compiler_checkpoints': args.compiler_checkpoints,
            'compiler_device': args.compiler_device,
            'device': str(device),
            'doc_batch_size': int(args.doc_batch_size),
            'doc_limit': int(args.doc_limit),
            'query_batch_size': int(args.query_batch_size),
            'query_limit': int(args.query_limit),
            'seed': int(args.seed),
            'shared_root': str(args.shared_root),
            'tasks': tasks,
            'top_k': int(args.top_k),
            'transforms': args.transforms,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {
            'source_macro': summarize_sources(units),
        },
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    log(f'wrote {args.output_root / args.json_name}')
    log(f'wrote {args.output_root / args.report_name}')


if __name__ == '__main__':
    main()
