#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_common import write_json  # noqa: E402
from research_sae_m110_full_corpus_index_eval import (  # noqa: E402
    clip_sparse_vectors,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
    sparse_df_counter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run deep SAE-only top-k coverage diagnostics over a full-corpus '
            'artifact without recomputing BM25 or dense search.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline-rankings', type=Path, default=None)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--report-ks', type=int, nargs='+', default=[
        20,
        100,
        200,
        500,
        1000,
    ])
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--query-sample-seed', type=int, default=1507)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--write-rankings', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m150_deep_coverage] {message}', flush=True)


def load_qrels(corpus_root: Path) -> dict[str, dict[str, float]]:
    return json.loads((corpus_root / 'quality_qrels.json').read_text())


def load_baseline_rankings(
    path: Path | None,
) -> dict[str, dict[str, list[str]]]:
    if path is None or not path.exists():
        return {}
    output: dict[str, dict[str, list[str]]] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            query_id = str(row['query_id'])
            output[query_id] = {
                source: [str(doc_id) for doc_id, _score in row.get(source, [])]
                for source in (
                    'bm25',
                    'dense',
                    'bm25_dense_score_fusion',
                    'sae',
                    'bm25_sae_score_fusion',
                )
            }
    return output


def recall_for_ranked(
    ranked: Sequence[str],
    relevant: set[str],
    *,
    k: int,
) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def first_hit_rank(ranked: Sequence[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return index
    return None


def average(rows: Sequence[float]) -> float:
    return sum(rows) / len(rows) if rows else 0.0


def sample_indices(
    query_ids: Sequence[str],
    *,
    max_queries: int,
    seed: int,
) -> list[int]:
    if max_queries <= 0 or len(query_ids) <= max_queries:
        return list(range(len(query_ids)))
    ranked = sorted(
        range(len(query_ids)),
        key=lambda index: hashlib.sha1(
            f'{seed}:{query_ids[index]}'.encode('utf-8'),
        ).hexdigest(),
    )
    return sorted(ranked[:max_queries])


def summarize_rankings(
    rankings_by_query: dict[str, list[str]],
    relevant_by_query: dict[str, set[str]],
    *,
    report_ks: Sequence[int],
) -> dict[str, float]:
    summary: dict[str, float] = {}
    for k in report_ks:
        recalls = []
        hits = []
        for query_id, relevant in relevant_by_query.items():
            ranked = rankings_by_query.get(query_id, [])
            recall = recall_for_ranked(ranked, relevant, k=k)
            recalls.append(recall)
            hits.append(1.0 if recall > 0.0 else 0.0)
        summary[f'recall@{k}'] = average(recalls)
        summary[f'query_hit@{k}'] = average(hits)
    return summary


def rank_bucket(rank: int | None) -> str:
    if rank is None:
        return 'miss'
    if rank <= 20:
        return '001_020'
    if rank <= 100:
        return '021_100'
    if rank <= 200:
        return '101_200'
    if rank <= 500:
        return '201_500'
    if rank <= 1000:
        return '501_1000'
    return 'beyond'


def source_hit(
    baselines: dict[str, dict[str, list[str]]],
    query_id: str,
    source: str,
    relevant: set[str],
    *,
    k: int,
) -> bool:
    return bool(set(baselines.get(query_id, {}).get(source, [])[:k]) & relevant)


def diagnostic_rows(
    query_ids: Sequence[str],
    sae_rankings: dict[str, list[str]],
    relevant_by_query: dict[str, set[str]],
    baselines: dict[str, dict[str, list[str]]],
) -> dict[str, Any]:
    bucket_counts: dict[str, int] = defaultdict(int)
    dense_hit_sae_miss100 = 0
    dense_hit_sae_recovered1000 = 0
    sae_hit100_count = 0
    bm25_sae_suppressed = 0
    sae_hit_dense_miss = 0
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query_id in query_ids:
        relevant = relevant_by_query[query_id]
        sae_ranked = sae_rankings.get(query_id, [])
        rank = first_hit_rank(sae_ranked, relevant)
        bucket = rank_bucket(rank)
        bucket_counts[bucket] += 1

        dense_hit = source_hit(
            baselines,
            query_id,
            'dense',
            relevant,
            k=100,
        )
        sae_hit100 = rank is not None and rank <= 100
        sae_hit1000 = rank is not None and rank <= 1000
        bm25_sae_hit = source_hit(
            baselines,
            query_id,
            'bm25_sae_score_fusion',
            relevant,
            k=100,
        )
        if dense_hit and not sae_hit100:
            dense_hit_sae_miss100 += 1
            if sae_hit1000:
                dense_hit_sae_recovered1000 += 1
            if len(examples['dense_hit_sae_miss100']) < 20:
                examples['dense_hit_sae_miss100'].append({
                    'first_sae_hit_rank': rank,
                    'query_id': query_id,
                    'relevant_count': len(relevant),
                    'sae_bucket': bucket,
                })
        if sae_hit100 and not dense_hit:
            sae_hit_dense_miss += 1
        if sae_hit100 and not bm25_sae_hit:
            sae_hit100_count += 1
            bm25_sae_suppressed += 1
        elif sae_hit100:
            sae_hit100_count += 1
    total = max(1, len(query_ids))
    return {
        'first_hit_buckets': dict(sorted(bucket_counts.items())),
        'rates': {
            'bm25_sae_suppressed_given_sae_hit100': (
                bm25_sae_suppressed / max(1, sae_hit100_count)
            ),
            'dense_hit_sae_miss100': dense_hit_sae_miss100 / total,
            'dense_hit_sae_recovered1000': dense_hit_sae_recovered1000 / total,
            'sae_hit_dense_miss': sae_hit_dense_miss / total,
        },
        'examples': examples,
    }


def build_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M150 Deep SAE Coverage Diagnostic',
        '',
        'This diagnostic tests whether official qrel positives missed by '
        'SAE@100 are recovered by deeper SAE candidate pools. It separates '
        'candidate coverage from BM25/SAE fusion ranking.',
        '',
        '## SAE Deep Coverage',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key, value in sorted(payload['sae_summary'].items()):
        lines.append(f'| `{key}` | {value:.4f} |')
    if payload.get('baseline_summary'):
        lines.extend(['', '## Baseline Top100 Summary', ''])
        lines.extend(['| Source | Recall@100 | Query Hit@100 |', '| --- | ---: | ---: |'])
        for source, summary in sorted(payload['baseline_summary'].items()):
            lines.append(
                f"| `{source}` | {summary.get('recall@100', 0.0):.4f} | "
                f"{summary.get('query_hit@100', 0.0):.4f} |"
            )
    lines.extend(['', '## First SAE Hit Bucket', ''])
    lines.extend(['| Bucket | Queries |', '| --- | ---: |'])
    for bucket, count in payload['diagnostics']['first_hit_buckets'].items():
        lines.append(f'| `{bucket}` | {count} |')
    lines.extend(['', '## Diagnostic Rates', ''])
    lines.extend(['| Rate | Value |', '| --- | ---: |'])
    for key, value in sorted(payload['diagnostics']['rates'].items()):
        lines.append(f'| `{key}` | {value:.4f} |')
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    max_k = max(args.top_k, max(args.report_ks))

    log(f'loading qrels from {args.corpus_root}')
    qrels = load_qrels(args.corpus_root)
    log('reading documents')
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    log('reading queries')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    log('loading document embeddings')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    log('loading query embeddings')
    query_ids, query_texts, query_embeddings, relevant = load_queries(
        query_rows,
        qrels,
    )
    embed_doc_set = set(doc_ids)
    valid = [
        index for index, rel in enumerate(relevant)
        if rel & embed_doc_set
    ]
    sampled_valid_offsets = sample_indices(
        [query_ids[index] for index in valid],
        max_queries=args.max_queries,
        seed=args.query_sample_seed,
    )
    valid = [valid[index] for index in sampled_valid_offsets]
    query_ids = [query_ids[index] for index in valid]
    query_texts = [query_texts[index] for index in valid]
    query_embeddings = query_embeddings[valid]
    relevant = [relevant[index] & embed_doc_set for index in valid]
    relevant_by_query = {
        query_id: rel
        for query_id, rel in zip(query_ids, relevant)
    }

    from diffsae import SparseDotConfig
    from diffsae.index import SparseInvertedIndex, encode_sparse_vectors

    log(f'loading checkpoint {args.checkpoint}')
    retriever = load_retriever(args.checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)

    log('encoding document sparse vectors')
    doc_vectors = encode_sparse_vectors(
        retriever.query_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    if args.doc_active_k > 0:
        log(f'clipping document sparse vectors k={args.doc_active_k}')
        doc_vectors = clip_sparse_vectors(doc_vectors, active_k=args.doc_active_k)
    allowed_query_atoms = None
    if args.max_df_ratio < 1.0:
        max_df = int(args.max_df_ratio * max(1, len(doc_vectors)))
        log(f'building DF allow-list max_df={max_df}')
        df = sparse_df_counter(doc_vectors)
        allowed_query_atoms = {
            atom for atom, count in df.items()
            if count <= max_df
        }
    log('building sparse index')
    index = SparseInvertedIndex.from_sparse_vectors(
        doc_vectors,
        scoring=scoring,
        doc_ids=doc_ids,
    )
    log('encoding query sparse vectors')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    if args.query_active_k > 0:
        log(f'clipping query sparse vectors k={args.query_active_k}')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=args.query_active_k,
            allowed=allowed_query_atoms,
        )
    elif allowed_query_atoms is not None:
        log('filtering query sparse vectors by DF allow-list')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=0,
            allowed=allowed_query_atoms,
        )

    sae_rankings: dict[str, list[str]] = {}
    stats = []
    log(f'searching SAE top{max_k}')
    for offset, (query_id, vector) in enumerate(
        zip(query_ids, query_vectors),
        start=1,
    ):
        if offset % 100 == 0:
            log(f'sparse queries={offset}/{len(query_ids)}')
        result = index.search_with_stats(vector, top_k=max_k)
        sae_rankings[query_id] = [str(row.doc_id) for row in result.results]
        stats.append({
            'accumulator_entries': float(result.stats.accumulator_entries),
            'elapsed_sec': float(result.stats.elapsed_sec),
            'postings_touched': float(result.stats.postings_touched),
        })

    baselines = load_baseline_rankings(args.baseline_rankings)
    baseline_summary = {}
    for source in ('dense', 'bm25', 'bm25_sae_score_fusion'):
        source_rankings = {
            query_id: baselines.get(query_id, {}).get(source, [])
            for query_id in query_ids
        }
        if any(source_rankings.values()):
            baseline_summary[source] = summarize_rankings(
                source_rankings,
                relevant_by_query,
                report_ks=[100],
            )

    payload = {
        'baseline_summary': baseline_summary,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents': len(doc_ids),
            'queries': len(query_ids),
            'top_k': max_k,
        },
        'diagnostics': diagnostic_rows(
            query_ids,
            sae_rankings,
            relevant_by_query,
            baselines,
        ),
        'elapsed_seconds': time.perf_counter() - started,
        'sae_diagnostics': {
            key: average([row[key] for row in stats])
            for key in ('accumulator_entries', 'elapsed_sec', 'postings_touched')
        },
        'sae_summary': summarize_rankings(
            sae_rankings,
            relevant_by_query,
            report_ks=args.report_ks,
        ),
    }
    write_json(args.output_dir / 'm150_deep_sparse_coverage.json', payload)
    (args.output_dir / 'm150_deep_sparse_coverage.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    if args.write_rankings:
        rankings_path = args.output_dir / 'm150_deep_sparse_rankings.jsonl'
        with rankings_path.open('w', encoding='utf-8') as handle:
            for query_id in query_ids:
                handle.write(json.dumps({
                    'query_id': query_id,
                    'query_text': query_texts[query_ids.index(query_id)],
                    'relevant': sorted(relevant_by_query[query_id]),
                    'sae': sae_rankings[query_id],
                }, sort_keys=True) + '\n')
    print(json.dumps({
        'output_dir': str(args.output_dir),
        'sae_summary': payload['sae_summary'],
        'diagnostics': payload['diagnostics']['rates'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
