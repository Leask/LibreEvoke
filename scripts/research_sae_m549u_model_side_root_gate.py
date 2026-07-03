#!/usr/bin/env python3
"""M549U model-side root gate.

M549U should not train on raw AutoModel mean-pool if the canonical M549 root
was produced by the official SentenceTransformer int8 path.  This gate checks
the first-stage unified path directly:

    raw text -> official ST/PPLX embedding -> normalize -> M549 tail transform

against the materialized M549 teacher rows.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    write_json,
)
from research_sae_m505_model_side_compression_probe import (
    centered_pearson,
    topk_overlap,
)
from research_sae_m526_corpus_posting_teacher_fit import (
    m549_tail768_support_target,
    target_active_indices,
)


DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m549u-model-side-root-gate')
DEFAULT_TASKS = (
    'ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,'
    'ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,'
    'HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Gate official ST/int8 root parity for M549U.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        '--model-revision',
        default='',
        help='Optional Hugging Face model revision for reproducible reruns.',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument(
        '--max-seq-length',
        type=int,
        default=0,
        help='Set to 0 to preserve the official SentenceTransformer default.',
    )
    parser.add_argument('--max-chars', type=int, default=6000)
    parser.add_argument('--sample-docs', type=int, default=512)
    parser.add_argument('--sample-queries', type=int, default=64)
    parser.add_argument(
        '--sample-seed-mode',
        choices=('fixed_offsets', 'task_name'),
        default='fixed_offsets',
        help=(
            'fixed_offsets keeps the original M549U sample stream. '
            'task_name matches the M505 task-salted sample stream.'
        ),
    )
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--top-k-values', default='10,50,100')
    parser.add_argument('--seed', type=int, default=5495)
    parser.add_argument(
        '--encode-progress-every',
        type=int,
        default=0,
        help='Print raw-text encode progress every N batches; 0 disables.',
    )
    parser.add_argument('--json-name', default='m549u_model_side_root_gate.json')
    parser.add_argument(
        '--partial-json-name',
        default='',
        help='Optional JSON filename written after each completed task.',
    )
    parser.add_argument(
        '--resume-partial',
        action='store_true',
        help=(
            'Resume from --partial-json-name if it exists and its core '
            'arguments match the current run.'
        ),
    )
    parser.add_argument('--report-name', default='m549u_model_side_root_gate.md')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_int_csv(raw: str) -> list[int]:
    return [int(item) for item in parse_csv(raw)]


def log(message: str) -> None:
    print(f'[m549u-root] {message}', flush=True)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    values = matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1.0e-12)).astype(np.float32)


def row_cosine(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 or right.size == 0:
        return 0.0
    return float(np.mean(np.sum(left * right, axis=1)))


def active_recall(
    teacher: np.ndarray,
    candidate: np.ndarray,
    *,
    active_dims: int,
) -> float:
    teacher_idx = target_active_indices(teacher, active_dims)
    candidate_idx = target_active_indices(candidate, active_dims)
    values = []
    for left, right in zip(teacher_idx, candidate_idx, strict=True):
        values.append(len(set(left.tolist()) & set(right.tolist())) / float(active_dims))
    return float(np.mean(values)) if values else 0.0


def sample_indices(count: int, *, limit: int, seed: int) -> np.ndarray:
    if limit <= 0 or limit >= count:
        return np.arange(count, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.asarray(sorted(rng.choice(count, size=limit, replace=False).tolist()))


def load_encoder(args: argparse.Namespace) -> Any:
    from sentence_transformers import SentenceTransformer

    model_kwargs: dict[str, Any] = {
        'device': args.device,
        'trust_remote_code': True,
    }
    if args.model_revision:
        model_kwargs['revision'] = args.model_revision
    model = SentenceTransformer(args.model_name, **model_kwargs)
    if hasattr(model, 'max_seq_length') and args.max_seq_length > 0:
        model.max_seq_length = args.max_seq_length
    return model


def encode_texts(
    texts: Sequence[str],
    *,
    args: argparse.Namespace,
    encoder: Any,
    label: str,
) -> np.ndarray:
    chunks = []
    total_batches = max(1, (len(texts) + args.batch_size - 1) // args.batch_size)
    for start in range(0, len(texts), args.batch_size):
        batch = [
            text[:args.max_chars]
            for text in texts[start:start + args.batch_size]
        ]
        encoded = encoder.encode(
            batch,
            batch_size=args.batch_size,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        chunks.append(np.asarray(encoded, dtype=np.float32))
        batch_index = start // args.batch_size + 1
        is_last = start + args.batch_size >= len(texts)
        should_log = (
            args.encode_progress_every > 0
            and (batch_index % args.encode_progress_every == 0 or is_last)
        )
        if should_log:
            rows_done = min(start + args.batch_size, len(texts))
            log(
                f'encoded {label} batch={batch_index}/{total_batches} '
                f'rows={rows_done}/{len(texts)}',
            )
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)
    return l2_normalize(np.concatenate(chunks, axis=0))


def run_task(
    task_root: Path,
    *,
    args: argparse.Namespace,
    encoder: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'load {task}')
    docs = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    if args.sample_seed_mode == 'task_name':
        seed_base = args.seed + sum(ord(ch) for ch in task)
        doc_seed = seed_base
        query_seed = seed_base
    else:
        doc_seed = args.seed + 17
        query_seed = args.seed + 31
    doc_indices = sample_indices(
        len(docs.ids),
        limit=args.sample_docs,
        seed=doc_seed,
    )
    query_indices = sample_indices(
        len(queries.ids),
        limit=args.sample_queries,
        seed=query_seed,
    )
    log(
        f'encode {task} docs={len(doc_indices)} queries={len(query_indices)}',
    )
    encoded_docs = encode_texts(
        [docs.texts[int(index)] for index in doc_indices],
        args=args,
        encoder=encoder,
        label=f'{task}/docs',
    )
    encoded_queries = encode_texts(
        [queries.texts[int(index)] for index in query_indices],
        args=args,
        encoder=encoder,
        label=f'{task}/queries',
    )
    teacher_docs = docs.matrix[doc_indices]
    teacher_queries = queries.matrix[query_indices]
    if encoded_docs.shape[1] != teacher_docs.shape[1]:
        raise ValueError(
            f'{task}: encoded dim {encoded_docs.shape[1]} != '
            f'teacher dim {teacher_docs.shape[1]}',
        )
    teacher_doc_support = m549_tail768_support_target(teacher_docs)
    teacher_query_support = m549_tail768_support_target(teacher_queries)
    encoded_doc_support = m549_tail768_support_target(encoded_docs)
    encoded_query_support = m549_tail768_support_target(encoded_queries)
    dense_teacher_scores = teacher_queries @ teacher_docs.T
    dense_encoded_scores = encoded_queries @ encoded_docs.T
    m549_teacher_scores = teacher_query_support @ teacher_doc_support.T
    m549_encoded_scores = encoded_query_support @ encoded_doc_support.T
    row: dict[str, Any] = {
        'doc_count': int(len(doc_indices)),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'm549_doc_active_recall': active_recall(
            teacher_doc_support,
            encoded_doc_support,
            active_dims=args.active_dims,
        ),
        'm549_doc_support_cosine': row_cosine(
            teacher_doc_support,
            encoded_doc_support,
        ),
        'm549_query_active_recall': active_recall(
            teacher_query_support,
            encoded_query_support,
            active_dims=args.active_dims,
        ),
        'm549_query_support_cosine': row_cosine(
            teacher_query_support,
            encoded_query_support,
        ),
        'query_count': int(len(query_indices)),
        'root_doc_cosine': row_cosine(teacher_docs, encoded_docs),
        'root_query_cosine': row_cosine(teacher_queries, encoded_queries),
        'score_pearson_dense': centered_pearson(
            dense_encoded_scores,
            dense_teacher_scores,
        ),
        'score_pearson_m549': centered_pearson(
            m549_encoded_scores,
            m549_teacher_scores,
        ),
        'task': task,
    }
    for top_k in parse_int_csv(args.top_k_values):
        row[f'dense_top{top_k}_overlap'] = topk_overlap(
            dense_teacher_scores,
            dense_encoded_scores,
            top_k=top_k,
        )
        row[f'm549_top{top_k}_overlap'] = topk_overlap(
            m549_teacher_scores,
            m549_encoded_scores,
            top_k=top_k,
        )
    return row


def average(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if key in row]
    return float(np.mean(values)) if values else 0.0


def build_payload(
    args: argparse.Namespace,
    *,
    is_partial: bool,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    top_values = parse_int_csv(args.top_k_values)
    top_k = top_values[-1]
    macro_keys = [
        'root_doc_cosine',
        'root_query_cosine',
        'score_pearson_dense',
        'score_pearson_m549',
        'm549_doc_support_cosine',
        'm549_query_support_cosine',
        'm549_doc_active_recall',
        'm549_query_active_recall',
        f'dense_top{top_k}_overlap',
        f'm549_top{top_k}_overlap',
    ]
    return {
        'arguments': {
            'active_dims': args.active_dims,
            'batch_size': args.batch_size,
            'encode_progress_every': args.encode_progress_every,
            'max_chars': args.max_chars,
            'max_seq_length': args.max_seq_length,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'sample_docs': args.sample_docs,
            'sample_queries': args.sample_queries,
            'sample_seed_mode': args.sample_seed_mode,
            'seed': args.seed,
            'shared_root': str(args.shared_root),
            'tasks': parse_csv(args.tasks),
            'top_k_values': top_values,
        },
        'completed_tasks': [row['task'] for row in rows],
        'is_partial': is_partial,
        'macro': {
            key: round(average(rows, key), 8)
            for key in macro_keys
        },
        'tasks': rows,
    }


def resume_core_arguments(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'active_dims': args.active_dims,
        'max_chars': args.max_chars,
        'max_seq_length': args.max_seq_length,
        'model_name': args.model_name,
        'model_revision': args.model_revision,
        'sample_docs': args.sample_docs,
        'sample_queries': args.sample_queries,
        'sample_seed_mode': args.sample_seed_mode,
        'seed': args.seed,
        'shared_root': str(args.shared_root),
        'tasks': parse_csv(args.tasks),
        'top_k_values': parse_int_csv(args.top_k_values),
    }


def load_partial_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    if not args.resume_partial:
        return []
    if not args.partial_json_name:
        raise ValueError('--resume-partial requires --partial-json-name')
    partial_path = args.output_root / args.partial_json_name
    if not partial_path.exists():
        log(f'no partial found at {partial_path}; starting fresh')
        return []
    payload = json.loads(partial_path.read_text(encoding='utf-8'))
    expected = resume_core_arguments(args)
    actual = payload.get('arguments', {})
    mismatches = [
        key
        for key, expected_value in expected.items()
        if (
            actual.get(key, '' if key == 'model_revision' else None)
            != expected_value
        )
    ]
    if mismatches:
        raise ValueError(
            f'partial {partial_path} does not match current run: '
            f'{", ".join(mismatches)}',
        )
    rows = list(payload.get('tasks', []))
    current_tasks = expected['tasks']
    completed_tasks = [str(row.get('task', '')) for row in rows]
    expected_prefix = current_tasks[:len(completed_tasks)]
    if completed_tasks != expected_prefix:
        raise ValueError(
            f'partial {partial_path} completed tasks are not a task prefix: '
            f'{completed_tasks} != {expected_prefix}',
        )
    if len(completed_tasks) > len(current_tasks):
        raise ValueError(
            f'partial {partial_path} has too many completed tasks: '
            f'{len(completed_tasks)} > {len(current_tasks)}',
        )
    if completed_tasks:
        log(
            f'resumed partial {partial_path} '
            f'tasks={len(completed_tasks)}/{len(current_tasks)}',
        )
    return rows


def write_report(path: Path, payload: dict[str, Any]) -> None:
    rows = payload['tasks']
    top_k = payload['arguments']['top_k_values'][-1]
    lines = [
        '# M549U Model-Side Root Gate',
        '',
        'This gate compares raw-text official ST/PPLX int8 inference with the '
        'materialized M549 teacher root, then applies the M549 tail768 '
        'transform to both sides.',
        '',
        '## Macro',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key in payload['macro']:
        lines.append(f"| `{key}` | {payload['macro'][key]:.6f} |")
    lines.extend([
        '',
        '## Per Task',
        '',
        (
            '| Task | Root doc cos | Root query cos | M549 doc active | '
            f'M549 query active | M549 top{top_k} overlap |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in rows:
        lines.append(
            f"| {row['task']} | {row['root_doc_cosine']:.6f} | "
            f"{row['root_query_cosine']:.6f} | "
            f"{row['m549_doc_active_recall']:.6f} | "
            f"{row['m549_query_active_recall']:.6f} | "
            f"{row[f'm549_top{top_k}_overlap']:.6f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    task_roots = [args.shared_root / task for task in parse_csv(args.tasks)]
    encoder = load_encoder(args)
    rows = load_partial_rows(args)
    for task_root in task_roots[len(rows):]:
        rows.append(run_task(task_root, args=args, encoder=encoder))
        if args.partial_json_name:
            partial_path = args.output_root / args.partial_json_name
            write_json(
                partial_path,
                build_payload(args, is_partial=True, rows=rows),
            )
            log(
                f'wrote partial {partial_path} '
                f'tasks={len(rows)}/{len(task_roots)}',
            )
    payload = build_payload(args, is_partial=False, rows=rows)
    write_json(args.output_root / args.json_name, payload)
    write_report(args.output_root / args.report_name, payload)
    log(f'wrote {args.output_root / args.json_name}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
