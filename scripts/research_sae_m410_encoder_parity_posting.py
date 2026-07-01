#!/usr/bin/env python3
"""M410 raw-text encoder parity and deterministic posting gate.

M410 verifies that the raw text path can regenerate the materialized dense
geometry before training a smaller text-to-posting student.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    load_matrix_rows,
    load_qrels,
    l2_normalize,
    summarize,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    evaluate_exact_dense,
    parse_csv,
    split_queries,
)
from research_sae_m401_structural_dense_tail_distillation import (
    build_targets,
    evaluate_routes,
    make_route,
)
from research_sae_m404_multitask_dense_preservation import resolve_task_roots
from research_sae_m408_staged_text_to_posting import (
    PostingTensors,
    active_jaccard,
    mse,
    row_cosine,
    sample_indices,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m410-encoder-parity-posting')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'


@dataclass(frozen=True)
class EncodeResult:
    matrix: np.ndarray
    seconds: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M410 raw-text dense encoder parity gate.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument('--query-prefix', default='query: ')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-seq-length', type=int, default=512)
    parser.add_argument('--max-chars', type=int, default=12000)
    parser.add_argument('--output-dim', type=int, default=0)
    parser.add_argument('--sample-docs', type=int, default=512)
    parser.add_argument('--sample-queries', type=int, default=128)
    parser.add_argument(
        '--encode-log-every',
        type=int,
        default=0,
        help='Log encoding progress every N rows. Zero disables progress logs.',
    )
    parser.add_argument(
        '--full-retrieval-eval',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Re-encode all documents and queries and evaluate retrieval.',
    )
    parser.add_argument(
        '--reuse-materialized-docs',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='In full eval, reuse materialized document vectors and only re-encode queries.',
    )
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--eval-rows', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=410)
    parser.add_argument('--report-name', default='m410_encoder_parity.md')
    parser.add_argument('--json-name', default='m410_encoder_parity.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m410] {message}', flush=True)


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'load {task}')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    eval_qrels = {
        queries.ids[int(index)]: qrels[queries.ids[int(index)]]
        for index in eval_queries.tolist()
        if queries.ids[int(index)] in qrels
    }
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train_queries={len(train_queries)} eval_queries={len(eval_queries)}',
    )
    log(f'{task}: build materialized dense posting teacher')
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task,
    )
    rng = np.random.default_rng(args.seed + len(task))
    doc_indices = sample_indices(len(documents.ids), args.sample_docs, rng)
    query_indices = sample_indices(len(queries.ids), args.sample_queries, rng)

    encoder = load_encoder(args)
    output_dim = args.output_dim or documents.matrix.shape[1]
    log(f'{task}: encode parity samples output_dim={output_dim}')
    sample_doc_result = encode_texts(
        [documents.texts[int(index)] for index in doc_indices.tolist()],
        encoder=encoder,
        args=args,
        output_dim=output_dim,
        query=False,
        label='sample documents',
    )
    sample_query_result = encode_texts(
        [queries.texts[int(index)] for index in query_indices.tolist()],
        encoder=encoder,
        args=args,
        output_dim=output_dim,
        query=True,
        label='sample queries',
    )
    parity = parity_metrics(
        materialized_docs=documents.matrix[doc_indices],
        materialized_queries=queries.matrix[query_indices],
        encoded_docs=sample_doc_result.matrix,
        encoded_queries=sample_query_result.matrix,
        doc_indices=doc_indices,
        query_indices=query_indices,
        targets=targets,
        args=args,
    )
    parity['sample_doc_encode_seconds'] = round(sample_doc_result.seconds, 3)
    parity['sample_query_encode_seconds'] = round(sample_query_result.seconds, 3)

    sources = {
        'exact_dense_materialized': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    diagnostics: dict[str, Any] = {
        'encoder_parity': parity,
    }
    if args.full_retrieval_eval:
        if args.reuse_materialized_docs:
            log(f'{task}: reuse materialized documents')
            full_doc_result = EncodeResult(matrix=documents.matrix, seconds=0.0)
        else:
            log(f'{task}: full re-encode documents')
            full_doc_result = encode_texts(
                documents.texts,
                encoder=encoder,
                args=args,
                output_dim=output_dim,
                query=False,
                label='documents',
            )
        log(f'{task}: full re-encode queries')
        full_query_result = encode_texts(
            queries.texts,
            encoder=encoder,
            args=args,
            output_dim=output_dim,
            query=True,
            label='queries',
        )
        tensors = postprocess_encoded(
            doc_matrix=full_doc_result.matrix,
            query_matrix=full_query_result.matrix,
            targets=targets,
            args=args,
        )
        bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
        routes = [
            make_route(
                name='m410_materialized_structural_tail',
                doc_rot=targets.doc_rot,
                query_rot=targets.query_rot,
                doc_sketch=targets.doc_sketch,
                query_sketch=targets.query_sketch,
                args=args,
            ),
            make_route(
                name='m410_reencoded_postprocess',
                doc_rot=tensors.doc_coord,
                query_rot=tensors.query_coord,
                doc_sketch=tensors.doc_sketch,
                query_sketch=tensors.query_sketch,
                args=args,
            ),
        ]
        sources['exact_dense_reencoded'] = evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=full_doc_result.matrix,
            query_matrix=full_query_result.matrix,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        )
        sources.update(
            evaluate_routes(
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_matrix=documents.matrix,
                query_matrix=queries.matrix,
                query_texts=queries.texts,
                eval_queries=eval_queries,
                qrels=eval_qrels,
                routes=routes,
                bm25=bm25,
                args=args,
            ),
        )
        diagnostics['full_retrieval_encode_seconds'] = {
            'documents': round(full_doc_result.seconds, 3),
            'queries': round(full_query_result.seconds, 3),
        }
    return {
        'diagnostics': diagnostics,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
    }


def load_encoder(args: argparse.Namespace) -> Any:
    from sentence_transformers import SentenceTransformer

    attention = os.environ.get('SAE_ATTENTION_IMPLEMENTATION', 'eager')
    model_kwargs = {'attn_implementation': attention}
    config_kwargs = {}
    if attention == 'eager':
        config_kwargs['use_memory_efficient_attention'] = False
    try:
        model = SentenceTransformer(
            args.model_name,
            trust_remote_code=True,
            device=args.device,
            model_kwargs=model_kwargs,
            config_kwargs=config_kwargs,
        )
    except Exception:
        if attention == 'eager':
            raise
        model = SentenceTransformer(
            args.model_name,
            trust_remote_code=True,
            device=args.device,
            model_kwargs={'attn_implementation': 'eager'},
            config_kwargs={'use_memory_efficient_attention': False},
        )
    if hasattr(model, 'max_seq_length'):
        current = int(getattr(model, 'max_seq_length') or args.max_seq_length)
        model.max_seq_length = min(current, args.max_seq_length)
    return model


def encode_texts(
    texts: Sequence[str],
    *,
    encoder: Any,
    args: argparse.Namespace,
    output_dim: int,
    query: bool,
    label: str,
) -> EncodeResult:
    started = time.perf_counter()
    chunks = []
    next_log = args.encode_log_every
    for start in range(0, len(texts), args.batch_size):
        clipped = [text[:args.max_chars] for text in texts[start:start + args.batch_size]]
        if query and args.query_prefix:
            values = [f'{args.query_prefix}{text}' for text in clipped]
        else:
            values = clipped
        vectors = encoder.encode(
            values,
            batch_size=args.batch_size,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        matrix = np.asarray(vectors, dtype=np.float32)
        if output_dim <= 0 or output_dim > matrix.shape[1]:
            raise ValueError(
                f'output_dim must be between 1 and {matrix.shape[1]}: '
                f'{output_dim}'
            )
        chunks.append(matrix[:, :output_dim].astype(np.float32))
        done = min(start + args.batch_size, len(texts))
        if args.encode_log_every > 0 and done >= next_log:
            log(f'encoded {label}: {done}/{len(texts)}')
            next_log += args.encode_log_every
    if chunks:
        matrix = np.concatenate(chunks, axis=0)
    else:
        matrix = np.empty((0, output_dim), dtype=np.float32)
    return EncodeResult(
        matrix=l2_normalize(matrix),
        seconds=time.perf_counter() - started,
    )


def parity_metrics(
    *,
    materialized_docs: np.ndarray,
    materialized_queries: np.ndarray,
    encoded_docs: np.ndarray,
    encoded_queries: np.ndarray,
    doc_indices: np.ndarray,
    query_indices: np.ndarray,
    targets: Any,
    args: argparse.Namespace,
) -> dict[str, float]:
    tensors = postprocess_encoded(
        doc_matrix=encoded_docs,
        query_matrix=encoded_queries,
        targets=targets,
        args=args,
    )
    doc_target_coord = targets.doc_rot[doc_indices]
    query_target_coord = targets.query_rot[query_indices]
    doc_target_active = hard_topk_np(doc_target_coord, args.active_dims)
    return {
        'doc_active_jaccard': active_jaccard(
            tensors.doc_coord,
            doc_target_coord,
            args.active_dims,
        ),
        'doc_coord_cosine': row_cosine(tensors.doc_coord, doc_target_coord),
        'doc_coord_mse': mse(tensors.doc_coord, doc_target_coord),
        'doc_dense_cosine': row_cosine(encoded_docs, materialized_docs),
        'doc_dense_mse': mse(encoded_docs, materialized_docs),
        'doc_sketch_cosine': row_cosine(
            tensors.doc_sketch,
            (doc_target_coord - doc_target_active) @ targets.projection,
        ),
        'query_active_jaccard': active_jaccard(
            tensors.query_coord,
            query_target_coord,
            args.active_dims,
        ),
        'query_coord_cosine': row_cosine(
            tensors.query_coord,
            query_target_coord,
        ),
        'query_coord_mse': mse(tensors.query_coord, query_target_coord),
        'query_dense_cosine': row_cosine(encoded_queries, materialized_queries),
        'query_dense_mse': mse(encoded_queries, materialized_queries),
        'query_sketch_cosine': row_cosine(
            tensors.query_sketch,
            query_target_coord @ targets.projection,
        ),
    }


def postprocess_encoded(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    targets: Any,
    args: argparse.Namespace,
) -> PostingTensors:
    doc_coord = (doc_matrix @ targets.rotation).astype(np.float32)
    query_coord = (query_matrix @ targets.rotation).astype(np.float32)
    doc_active = hard_topk_np(doc_coord, args.active_dims)
    doc_sketch = ((doc_coord - doc_active) @ targets.projection).astype(np.float32)
    query_sketch = (query_coord @ targets.projection).astype(np.float32)
    return PostingTensors(
        doc_coord=doc_coord,
        query_coord=query_coord,
        doc_sketch=doc_sketch,
        query_sketch=query_sketch,
    )


def hard_topk_np(matrix: np.ndarray, active_dims: int) -> np.ndarray:
    if active_dims <= 0 or active_dims >= matrix.shape[1]:
        return matrix.astype(np.float32, copy=True)
    output = np.zeros_like(matrix, dtype=np.float32)
    indices = np.argpartition(np.abs(matrix), -active_dims, axis=1)[:, -active_dims:]
    rows = np.arange(matrix.shape[0])[:, None]
    output[rows, indices] = matrix[rows, indices]
    return output


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M410 Encoder Parity Posting Gate',
        '',
        'M410 verifies raw text through the dense encoder before student',
        'distillation.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Model: `{payload['config']['model_name']}`",
        f"- Device: `{payload['config']['device']}`",
        f"- Batch size: `{payload['config']['batch_size']}`",
        f"- Full retrieval eval: `{payload['config']['full_retrieval_eval']}`",
        '',
        '## Macro Mean',
        '',
        '| Source | NDCG@10 | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['main_score']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {float(row['main_score']):.5f} | "
            f"{int(row['tasks'])} |",
        )
    lines.extend([
        '',
        '## Encoder Parity',
        '',
        (
            '| Task | Doc Dense Cos | Query Dense Cos | Doc Coord Cos | '
            'Query Coord Cos | Doc Active Jaccard | Query Active Jaccard |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']['encoder_parity']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['doc_dense_cosine']):.5f} | "
            f"{float(row['query_dense_cosine']):.5f} | "
            f"{float(row['doc_coord_cosine']):.5f} | "
            f"{float(row['query_coord_cosine']):.5f} | "
            f"{float(row['doc_active_jaccard']):.5f} | "
            f"{float(row['query_active_jaccard']):.5f} |",
        )
    lines.extend([
        '',
        '## Unit Rows',
        '',
        '| Task | Source | NDCG@10 | Touch | Dense O@100 | Recall@100 | MRR@20 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        fanout = row.get('fanout', {})
        overlap = row.get('teacher_overlap', {})
        metrics = row.get('metrics', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{float(row['main_score']):.5f} | "
            f"{float(fanout.get('mean_touched_ratio', 0.0)):.5f} | "
            f"{float(overlap.get('overlap_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('recall_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('mrr_at_20', 0.0)):.5f} | "
            f"{float(metrics.get('map_at_100', 0.0)):.5f} |",
        )
    lines.extend(['', '## Diagnostics', ''])
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        lines.append(f"`{unit['diagnostics']}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_roots = resolve_task_roots(parse_csv(args.tasks), shared_root=args.shared_root)
    units = [run_task(task_root, args=args) for _name, task_root in task_roots]
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get('teacher_overlap', {})
                    break
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'batch_size': args.batch_size,
            'device': args.device,
            'full_retrieval_eval': args.full_retrieval_eval,
            'model_name': args.model_name,
            'output_dim': args.output_dim,
            'query_prefix': args.query_prefix,
            'reuse_materialized_docs': args.reuse_materialized_docs,
            'sample_docs': args.sample_docs,
            'sample_queries': args.sample_queries,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'tasks': [name for name, _root in task_roots],
            'transformers_offline': os.environ.get('TRANSFORMERS_OFFLINE', ''),
            'hf_home': os.environ.get('HF_HOME', ''),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
