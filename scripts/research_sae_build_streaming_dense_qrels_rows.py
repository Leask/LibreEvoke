#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import heapq
import json
from pathlib import Path
import random
from typing import Any, Iterable, Sequence

import torch

from research_sae_m110_full_corpus_index_eval import TOKEN_RE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build qrels-backed candidate rows with streaming full-corpus '
            'dense hard negatives. This avoids loading large BEIR corpora into '
            'one tensor before Stage-B training.'
        ),
    )
    parser.add_argument('--beir-root', type=Path, required=True)
    parser.add_argument('--materialized-root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument(
        '--qrel-split',
        action='append',
        required=True,
        help='Qrels split to include. Repeat for multiple splits.',
    )
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--candidate-k', type=int, default=192)
    parser.add_argument('--dense-top-k', type=int, default=500)
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--query-batch-size', type=int, default=128)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1521)
    parser.add_argument('--split', default='train')
    parser.add_argument('--source-family', default='m152_streaming_dense_qrels')
    parser.add_argument('--row-weight-default', type=float, default=1.0)
    parser.add_argument('--row-weight-dense-hit', type=float, default=2.0)
    parser.add_argument('--row-weight-not-retrieved', type=float, default=4.0)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def read_qrels(
    *,
    beir_root: Path,
    dataset: str,
    splits: Sequence[str],
) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    for split in splits:
        path = beir_root / dataset / 'qrels' / f'{split}.tsv'
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open(encoding='utf-8') as handle:
            header = next(handle, '').rstrip('\n').split('\t')
            if header[:3] != ['query-id', 'corpus-id', 'score']:
                raise ValueError(f'invalid qrels header: {path}')
            for line in handle:
                parts = line.rstrip('\n').split('\t')
                if len(parts) < 3:
                    continue
                raw_query_id, raw_doc_id, score_text = parts[:3]
                score = float(score_text)
                if score <= 0.0:
                    continue
                query_id = f'beir15:{dataset}:q:{raw_query_id}'
                doc_id = f'beir15:{dataset}:d:{raw_doc_id}'
                current = qrels.setdefault(query_id, {}).get(doc_id)
                if current is None or score > current:
                    qrels[query_id][doc_id] = score
    return qrels


def select_qrels(
    qrels: dict[str, dict[str, float]],
    *,
    max_queries: int,
) -> dict[str, dict[str, float]]:
    if max_queries <= 0 or len(qrels) <= max_queries:
        return dict(sorted(qrels.items()))
    selected = sorted(qrels)[:max_queries]
    return {query_id: qrels[query_id] for query_id in selected}


def load_selected_queries(
    queries_path: Path,
    wanted: set[str],
) -> tuple[list[str], list[str], torch.Tensor]:
    query_ids: list[str] = []
    query_texts: list[str] = []
    embeddings: list[torch.Tensor] = []
    for row in read_jsonl(queries_path):
        row_id = str(row['id'])
        if row_id not in wanted:
            continue
        embedding = row.get('embedding')
        if not embedding:
            continue
        query_ids.append(row_id)
        query_texts.append(str(row.get('text') or ''))
        embeddings.append(torch.tensor(embedding, dtype=torch.float32))
    missing = wanted - set(query_ids)
    if missing:
        sample = ', '.join(sorted(missing)[:5])
        raise ValueError(f'missing selected query embeddings: {sample}')
    order = {query_id: index for index, query_id in enumerate(query_ids)}
    sorted_ids = sorted(query_ids)
    indices = [order[query_id] for query_id in sorted_ids]
    return (
        [query_ids[index] for index in indices],
        [query_texts[index] for index in indices],
        torch.stack([embeddings[index] for index in indices]),
    )


def merge_topk(
    heaps: list[list[tuple[float, str]]],
    scores: torch.Tensor,
    doc_ids: Sequence[str],
    *,
    top_k: int,
) -> None:
    values, indices = scores.topk(k=min(top_k, scores.size(-1)), dim=-1)
    for query_index, (row_values, row_indices) in enumerate(
        zip(values.cpu(), indices.cpu()),
    ):
        heap = heaps[query_index]
        for value, index in zip(row_values.tolist(), row_indices.tolist()):
            item = (float(value), str(doc_ids[int(index)]))
            if len(heap) < top_k:
                heapq.heappush(heap, item)
            elif item[0] > heap[0][0]:
                heapq.heapreplace(heap, item)


def stream_dense_rankings(
    *,
    documents_path: Path,
    query_embeddings: torch.Tensor,
    top_k: int,
    doc_batch_size: int,
    query_batch_size: int,
    device: torch.device,
) -> list[list[tuple[str, float]]]:
    query = torch.nn.functional.normalize(query_embeddings, dim=-1).to(device)
    heaps: list[list[tuple[float, str]]] = [
        []
        for _index in range(query.size(0))
    ]
    doc_ids: list[str] = []
    vectors: list[torch.Tensor] = []
    docs_seen = 0

    def flush() -> None:
        nonlocal doc_ids, vectors
        if not vectors:
            return
        doc = torch.nn.functional.normalize(torch.stack(vectors), dim=-1).to(device)
        for start in range(0, query.size(0), query_batch_size):
            scores = query[start: start + query_batch_size] @ doc.transpose(0, 1)
            merge_topk(
                heaps[start: start + query_batch_size],
                scores,
                doc_ids,
                top_k=top_k,
            )
        doc_ids = []
        vectors = []

    for row in read_jsonl(documents_path):
        embedding = row.get('embedding')
        if not embedding:
            continue
        doc_ids.append(str(row['id']))
        vectors.append(torch.tensor(embedding, dtype=torch.float32))
        docs_seen += 1
        if len(vectors) >= doc_batch_size:
            flush()
            if docs_seen % (doc_batch_size * 20) == 0:
                print(
                    f'[m152_stream] dense docs={docs_seen}',
                    flush=True,
                )
    flush()
    print(f'[m152_stream] dense docs={docs_seen}', flush=True)
    return [
        [
            (doc_id, score)
            for score, doc_id in sorted(heap, reverse=True)
        ]
        for heap in heaps
    ]


def score_map(ranking: Sequence[tuple[str, float]]) -> dict[str, float]:
    return {doc_id: float(score) for doc_id, score in ranking}


def minmax_score_fusion(
    ranking: Sequence[tuple[str, float]],
) -> list[tuple[str, float]]:
    if not ranking:
        return []
    raw = [score for _doc_id, score in ranking]
    lo = min(raw)
    hi = max(raw)
    if abs(hi - lo) < 1.0e-8:
        return [(doc_id, 1.0) for doc_id, _score in ranking]
    return [
        (doc_id, (score - lo) / (hi - lo))
        for doc_id, score in ranking
    ]


def build_candidate_row(
    *,
    query_id: str,
    relevant: Sequence[str],
    dense: Sequence[tuple[str, float]],
    candidate_k: int,
    rng: random.Random,
    split: str,
    source_family: str,
    row_weight_default: float,
    row_weight_dense_hit: float,
    row_weight_not_retrieved: float,
) -> dict[str, Any]:
    relevant_set = set(relevant)
    dense_ids = [doc_id for doc_id, _score in dense]
    dense_set = set(dense_ids)
    category = 'dense_miss' if relevant_set & dense_set else 'not_retrieved_by_controls'
    row_weight = (
        row_weight_dense_hit
        if category == 'dense_miss'
        else row_weight_not_retrieved
    )
    if row_weight <= 0.0:
        row_weight = row_weight_default

    candidates: list[str] = []
    seen: set[str] = set()
    for doc_id in list(relevant) + dense_ids:
        if doc_id in seen:
            continue
        candidates.append(doc_id)
        seen.add(doc_id)
        if len(candidates) >= candidate_k:
            break
    if len(candidates) < candidate_k:
        raise ValueError(
            f'not enough candidates for {query_id}: {len(candidates)}',
        )
    positives = [doc_id for doc_id in candidates if doc_id in relevant_set]
    negatives = [doc_id for doc_id in candidates if doc_id not in relevant_set]
    retained = positives + negatives
    retained = retained[:candidate_k]
    rng.shuffle(retained)
    dense_scores = score_map(dense)
    labels = [1.0 if doc_id in relevant_set else 0.0 for doc_id in retained]
    return {
        'bm25_scores': [0.0 for _doc_id in retained],
        'candidate_doc_ids': retained,
        'dense_scores': [dense_scores.get(doc_id, 0.0) for doc_id in retained],
        'id': f'm152-stream:{split}:{query_id}',
        'labels': labels,
        'query_id': query_id,
        'row_category': category,
        'row_weight': row_weight,
        'source_family': source_family,
        'split': split,
    }


def write_filtered_jsonl(
    *,
    input_path: Path,
    output_path: Path,
    wanted_ids: set[str],
) -> int:
    seen: set[str] = set()
    with output_path.open('w', encoding='utf-8') as output:
        for row in read_jsonl(input_path):
            row_id = str(row['id'])
            if row_id not in wanted_ids or row_id in seen:
                continue
            output.write(json.dumps(row, sort_keys=True) + '\n')
            seen.add(row_id)
            if len(seen) >= len(wanted_ids):
                break
    missing = wanted_ids - seen
    if missing:
        sample = ', '.join(sorted(missing)[:5])
        raise ValueError(f'missing filtered rows from {input_path}: {sample}')
    return len(seen)


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    dataset_root = args.materialized_root / args.dataset
    documents_path = dataset_root / 'documents.jsonl'
    queries_path = dataset_root / 'queries.jsonl'
    if not documents_path.exists():
        raise FileNotFoundError(documents_path)
    if not queries_path.exists():
        raise FileNotFoundError(queries_path)

    qrels = select_qrels(
        read_qrels(
            beir_root=args.beir_root,
            dataset=args.dataset,
            splits=args.qrel_split,
        ),
        max_queries=args.max_queries,
    )
    query_ids, _query_texts, query_embeddings = load_selected_queries(
        queries_path,
        set(qrels),
    )
    qrels = {query_id: qrels[query_id] for query_id in query_ids}
    print(
        '[m152_stream] selected '
        f'dataset={args.dataset} queries={len(query_ids)} '
        f'qrels={sum(len(values) for values in qrels.values())}',
        flush=True,
    )
    dense_rankings = stream_dense_rankings(
        documents_path=documents_path,
        query_embeddings=query_embeddings,
        top_k=args.dense_top_k,
        doc_batch_size=args.doc_batch_size,
        query_batch_size=args.query_batch_size,
        device=device,
    )

    args.output_root.mkdir(parents=True, exist_ok=True)
    wanted_docs: set[str] = set()
    categories: Counter[str] = Counter()
    rows = []
    rankings_path = args.output_root / 'streaming_dense_rankings.jsonl'
    with rankings_path.open('w', encoding='utf-8') as rankings_output:
        for query_id, dense in zip(query_ids, dense_rankings):
            relevant = sorted(qrels[query_id])
            fusion = minmax_score_fusion(dense)
            ranking_row = {
                'query_id': query_id,
                'relevant': relevant,
                'bm25': [],
                'dense': dense,
                'sae': [],
                'bm25_dense_rrf': dense,
                'bm25_dense_score_fusion': fusion,
                'bm25_sae_rrf': [],
                'bm25_sae_score_fusion': [],
            }
            rankings_output.write(json.dumps(ranking_row, sort_keys=True) + '\n')
            row = build_candidate_row(
                query_id=query_id,
                relevant=relevant,
                dense=dense,
                candidate_k=args.candidate_k,
                rng=rng,
                split=args.split,
                source_family=args.source_family,
                row_weight_default=args.row_weight_default,
                row_weight_dense_hit=args.row_weight_dense_hit,
                row_weight_not_retrieved=args.row_weight_not_retrieved,
            )
            rows.append(row)
            categories[str(row['row_category'])] += 1
            wanted_docs.update(str(doc_id) for doc_id in row['candidate_doc_ids'])

    with (args.output_root / 'candidate_rows.jsonl').open(
        'w',
        encoding='utf-8',
    ) as rows_output:
        for row in rows:
            rows_output.write(json.dumps(row, sort_keys=True) + '\n')

    write_filtered_jsonl(
        input_path=queries_path,
        output_path=args.output_root / 'queries.jsonl',
        wanted_ids=set(query_ids),
    )
    written_docs = write_filtered_jsonl(
        input_path=documents_path,
        output_path=args.output_root / 'documents.jsonl',
        wanted_ids=wanted_docs,
    )
    write_json(args.output_root / 'quality_qrels.json', qrels)
    summary = {
        'candidate_k': args.candidate_k,
        'dataset': args.dataset,
        'dense_top_k': args.dense_top_k,
        'documents': written_docs,
        'materialized_root': str(dataset_root),
        'output_root': str(args.output_root),
        'qrel_splits': list(args.qrel_split),
        'qrels': sum(len(values) for values in qrels.values()),
        'queries': len(query_ids),
        'row_category_counts': dict(sorted(categories.items())),
        'rows': len(rows),
        'source_family': args.source_family,
        'split': args.split,
    }
    write_json(args.output_root / 'm152_streaming_dense_rows_summary.json', summary)
    write_json(args.output_root / 'm130_candidate_rows_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
