#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Iterable, Sequence

import torch

from research_sae_m110_full_corpus_index_eval import load_retriever, resolve_torch_device


DEFAULT_INPUT_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-rlt-sae-v1-small-e3-candidate192-c6surface-v1-candidate-rows',
)
DEFAULT_OLD_CHECKPOINT = Path(
    '/home/huoju/leask/runs/'
    'ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1/'
    'bm25sae_stageb_step9000.pt',
)
DEFAULT_OUTPUT_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-rlt-sae-q1-m323-old-teacher-candidate100-v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Materialize candidate rows whose dense_scores are replaced by '
            'old-checkpoint sparse-dot behavior scores. The root can be used '
            'with the existing Stage-A coverage dense-KL auxiliary as an '
            'old-behavior teacher without atom-id alignment.'
        ),
    )
    parser.add_argument('--input-root', type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--old-checkpoint', type=Path, default=DEFAULT_OLD_CHECKPOINT)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def first_positive(labels: Sequence[float]) -> int | None:
    for index, value in enumerate(labels):
        if float(value) > 0.0:
            return index
    return None


def load_embedding_map(path: Path, wanted: set[str]) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for row in iter_jsonl(path):
        row_id = str(row.get('id'))
        if row_id not in wanted:
            continue
        embedding = row.get('embedding')
        if not embedding:
            continue
        output[row_id] = torch.tensor(
            [float(value) for value in embedding],
            dtype=torch.float32,
        )
        if len(output) >= len(wanted):
            break
    return output


def link_or_copy(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        os.symlink(source, target)
    except OSError:
        shutil.copyfile(source, target)


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1.0e-12:
        return [0.0 for _ in values]
    return [(value - lo) / span for value in values]


def row_is_usable(row: dict[str, Any], *, candidate_k: int) -> bool:
    labels = [float(value) for value in row.get('labels', ())]
    positive = first_positive(labels)
    if positive is None or positive >= candidate_k:
        return False
    if len(row.get('candidate_doc_ids', ())) < candidate_k:
        return False
    if len(row.get('bm25_scores') or []) < candidate_k:
        return False
    if len(row.get('dense_scores') or []) < candidate_k:
        return False
    return True


def score_rows(
    rows: list[dict[str, Any]],
    *,
    query_by_id: dict[str, torch.Tensor],
    doc_by_id: dict[str, torch.Tensor],
    retriever: Any,
    candidate_k: int,
    batch_size: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    dropped = {
        'missing_query_embedding': 0,
        'missing_doc_embedding': 0,
        'scoring_error': 0,
    }
    old_top_positive_ranks: list[int] = []
    old_positive_margin: list[float] = []

    batch_payload: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor]] = []

    def flush_batch() -> None:
        if not batch_payload:
            return
        query = torch.stack([item[1] for item in batch_payload]).to(device)
        docs = torch.stack([item[2] for item in batch_payload]).to(device)
        with torch.no_grad():
            scored = retriever(
                query_emb=query,
                doc_embs=docs,
                feature_mode='hard',
                retrieval_mode='hard',
            ).scores.detach().cpu()
        for (row, _query, _docs), scores_tensor in zip(batch_payload, scored):
            old_scores = [float(value) for value in scores_tensor.tolist()]
            labels = [float(value) for value in row.get('labels', ())[:candidate_k]]
            positive_indices = [
                index for index, value in enumerate(labels) if value > 0.0
            ]
            order = sorted(range(len(old_scores)), key=old_scores.__getitem__, reverse=True)
            rank_by_index = {index: rank for rank, index in enumerate(order, start=1)}
            best_positive_rank = min(
                (rank_by_index[index] for index in positive_indices),
                default=candidate_k + 1,
            )
            positive_score = max(
                (old_scores[index] for index in positive_indices),
                default=0.0,
            )
            positive_set = set(positive_indices)
            negative_score = max(
                (
                    score for index, score in enumerate(old_scores)
                    if index not in positive_set
                ),
                default=0.0,
            )
            new_row = dict(row)
            new_row['candidate_doc_ids'] = list(row.get('candidate_doc_ids', ())[:candidate_k])
            new_row['labels'] = labels
            new_row['bm25_scores'] = [
                float(value) for value in row.get('bm25_scores', ())[:candidate_k]
            ]
            new_row['base_dense_scores'] = [
                float(value) for value in row.get('dense_scores', ())[:candidate_k]
            ]
            new_row['dense_scores'] = old_scores
            new_row['old_teacher_scores'] = old_scores
            new_row['old_teacher_scores_minmax'] = minmax(old_scores)
            new_row['old_teacher_best_positive_rank'] = int(best_positive_rank)
            new_row['old_teacher_positive_margin'] = float(
                positive_score - negative_score,
            )
            new_row['old_teacher_score_source'] = 'old_checkpoint_sparse_dot_hard'
            output_rows.append(new_row)
            old_top_positive_ranks.append(int(best_positive_rank))
            old_positive_margin.append(float(positive_score - negative_score))
        batch_payload.clear()

    for row in rows:
        query_id = str(row['query_id'])
        query_embedding = query_by_id.get(query_id)
        if query_embedding is None:
            dropped['missing_query_embedding'] += 1
            continue
        doc_ids = [str(value) for value in row.get('candidate_doc_ids', ())[:candidate_k]]
        missing = [doc_id for doc_id in doc_ids if doc_id not in doc_by_id]
        if missing:
            dropped['missing_doc_embedding'] += 1
            continue
        doc_embeddings = torch.stack([doc_by_id[doc_id] for doc_id in doc_ids])
        batch_payload.append((row, query_embedding, doc_embeddings))
        if len(batch_payload) >= batch_size:
            flush_batch()
    flush_batch()

    summary = {
        'dropped_rows_after_filter': dropped,
        'kept_rows': len(output_rows),
        'old_teacher_best_positive_rank_mean': (
            sum(old_top_positive_ranks) / max(1, len(old_top_positive_ranks))
        ),
        'old_teacher_positive_margin_mean': (
            sum(old_positive_margin) / max(1, len(old_positive_margin))
        ),
        'positive_rank_top20_rate': (
            sum(1 for rank in old_top_positive_ranks if rank <= 20)
            / max(1, len(old_top_positive_ranks))
        ),
        'positive_rank_top100_rate': (
            sum(1 for rank in old_top_positive_ranks if rank <= 100)
            / max(1, len(old_top_positive_ranks))
        ),
    }
    return output_rows, summary


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')
    if args.batch_size <= 0:
        raise ValueError('--batch-size must be positive')
    if args.output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f'output root exists: {args.output_root}')
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    raw_rows = read_jsonl(args.input_root / 'candidate_rows.jsonl')
    if args.max_rows > 0:
        raw_rows = raw_rows[:args.max_rows]
    usable_rows = [
        row for row in raw_rows
        if row_is_usable(row, candidate_k=args.candidate_k)
    ]

    query_ids = {str(row['query_id']) for row in usable_rows}
    doc_ids = {
        str(doc_id)
        for row in usable_rows
        for doc_id in row.get('candidate_doc_ids', ())[:args.candidate_k]
    }
    query_by_id = load_embedding_map(args.input_root / 'queries.jsonl', query_ids)
    doc_by_id = load_embedding_map(args.input_root / 'documents.jsonl', doc_ids)

    device = resolve_torch_device(args.device)
    retriever = load_retriever(args.old_checkpoint, device=device)
    output_rows, score_summary = score_rows(
        usable_rows,
        query_by_id=query_by_id,
        doc_by_id=doc_by_id,
        retriever=retriever,
        candidate_k=args.candidate_k,
        batch_size=args.batch_size,
        device=device,
    )

    with (args.output_root / 'candidate_rows.jsonl').open('w', encoding='utf-8') as handle:
        for row in output_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    link_or_copy(args.input_root / 'queries.jsonl', args.output_root / 'queries.jsonl')
    link_or_copy(args.input_root / 'documents.jsonl', args.output_root / 'documents.jsonl')

    summary = {
        'candidate_k': int(args.candidate_k),
        'created_at_unix': time.time(),
        'elapsed_seconds': time.perf_counter() - started,
        'input_root': str(args.input_root),
        'max_rows': int(args.max_rows),
        'old_checkpoint': str(args.old_checkpoint),
        'output_root': str(args.output_root),
        'raw_rows': len(raw_rows),
        'usable_rows_before_embedding_filter': len(usable_rows),
        **score_summary,
    }
    with (args.output_root / 'm323_old_teacher_candidate_rows_summary.json').open(
        'w',
        encoding='utf-8',
    ) as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write('\n')
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
