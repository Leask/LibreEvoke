#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Sequence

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
            'Diagnose whether SAE official top100 failures are caused by '
            'candidate coverage, top100 score compression, or noisy atoms.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline-rankings', type=Path, default=None)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-queries', type=int, default=2000)
    parser.add_argument('--query-sample-seed', type=int, default=1507)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-examples', type=int, default=30)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m150_top100_root] {message}', flush=True)


def load_qrels(corpus_root: Path) -> dict[str, dict[str, float]]:
    return json.loads((corpus_root / 'quality_qrels.json').read_text())


def load_baseline_rankings(
    path: Path | None,
) -> dict[str, dict[str, list[tuple[str, float]]]]:
    if path is None or not path.exists():
        return {}
    output: dict[str, dict[str, list[tuple[str, float]]]] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            query_id = str(row['query_id'])
            output[query_id] = {
                source: [
                    (str(doc_id), float(score))
                    for doc_id, score in row.get(source, [])
                ]
                for source in (
                    'bm25',
                    'dense',
                    'sae',
                    'bm25_sae_score_fusion',
                )
            }
    return output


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


def first_hit_rank(ranked: Sequence[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return index
    return None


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


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return float(ordered[index])


def summarize(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {
            'count': 0.0,
            'mean': 0.0,
            'p10': 0.0,
            'p25': 0.0,
            'p50': 0.0,
            'p75': 0.0,
            'p90': 0.0,
        }
    return {
        'count': float(len(values)),
        'mean': float(sum(values) / len(values)),
        'p10': percentile(values, 0.10),
        'p25': percentile(values, 0.25),
        'p50': percentile(values, 0.50),
        'p75': percentile(values, 0.75),
        'p90': percentile(values, 0.90),
    }


def mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def recall_at(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def minmax_score_fusion(
    scored_a: Sequence[tuple[str, float]],
    scored_b: Sequence[tuple[str, float]],
    *,
    weight_a: float,
    weight_b: float,
    top_k: int,
) -> list[tuple[str, float]]:
    def normalized(values: Sequence[tuple[str, float]]) -> dict[str, float]:
        if not values:
            return {}
        raw = [score for _doc_id, score in values]
        lo = min(raw)
        hi = max(raw)
        if abs(hi - lo) < 1.0e-8:
            return {doc_id: 1.0 for doc_id, _score in values}
        return {doc_id: (score - lo) / (hi - lo) for doc_id, score in values}

    a = normalized(scored_a)
    b = normalized(scored_b)
    scores: dict[str, float] = defaultdict(float)
    for doc_id, score in a.items():
        scores[doc_id] += weight_a * score
    for doc_id, score in b.items():
        scores[doc_id] += weight_b * score
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]


def sparse_to_dict(vector: Any) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(
            vector.indices.detach().cpu().tolist(),
            vector.values.detach().cpu().tolist(),
        )
    }


def mass_for_atoms(
    vector: Any,
    atoms: Iterable[int],
) -> float:
    atom_set = set(atoms)
    return float(
        sum(
            abs(float(value))
            for index, value in zip(
                vector.indices.detach().cpu().tolist(),
                vector.values.detach().cpu().tolist(),
            )
            if int(index) in atom_set
        ),
    )


def source_hit(
    baselines: dict[str, dict[str, list[tuple[str, float]]]],
    query_id: str,
    source: str,
    relevant: set[str],
    *,
    k: int,
) -> bool:
    ranked = [
        doc_id
        for doc_id, _score in baselines.get(query_id, {}).get(source, [])[:k]
    ]
    return bool(set(ranked) & relevant)


def build_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M150 Top100 Root-Cause Diagnostic',
        '',
        'This report focuses on why SAE candidates that exist below top100 '
        'do not become top100 results.',
        '',
        '## Summary',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key, value in payload['summary'].items():
        lines.append(f'| `{key}` | {value:.4f} |')

    lines.extend(['', '## First SAE Hit Bucket', ''])
    lines.extend(['| Bucket | Queries |', '| --- | ---: |'])
    for key, value in payload['first_hit_buckets'].items():
        lines.append(f'| `{key}` | {value} |')

    lines.extend(['', '## Recovered Positive Score / Rank100 Cutoff', ''])
    lines.extend(['| Statistic | Value |', '| --- | ---: |'])
    for key, value in payload['score_margin_summary'].items():
        lines.append(f'| `{key}` | {value:.4f} |')

    lines.extend(['', '## Candidate-Window Fusion', ''])
    lines.extend([
        '| Candidate Window | Recall@100 | Query hit@100 |',
        '| --- | ---: | ---: |',
    ])
    for key, row in payload['window_fusion_summary'].items():
        lines.append(
            f"| `{key}` | {row['recall@100']:.4f} | "
            f"{row['query_hit@100']:.4f} |",
        )

    lines.extend(['', '## Query Noise Signals By First-Hit Bucket', ''])
    lines.extend([
        '| Bucket | Queries | Mean postings | Mean high-DF mass | '
        'Mean top atom DF |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for bucket, row in payload['bucket_noise_summary'].items():
        lines.append(
            f"| `{bucket}` | {row['queries']:.0f} | "
            f"{row['mean_postings_touched']:.1f} | "
            f"{row['mean_high_df_mass']:.4f} | "
            f"{row['mean_top_atom_df_ratio']:.4f} |",
        )

    lines.extend(['', '## Interpretation', ''])
    lines.extend(payload['interpretation'])
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    log(f'loading qrels from {args.corpus_root}')
    qrels = load_qrels(args.corpus_root)
    log('reading documents')
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    log('reading queries')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    log('loading document embeddings')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    log('loading query embeddings')
    query_ids, _query_texts, query_embeddings, relevant = load_queries(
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
    query_embeddings = query_embeddings[valid]
    relevant = [relevant[index] & embed_doc_set for index in valid]
    relevant_by_query = dict(zip(query_ids, relevant))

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

    log('building DF stats')
    df_counts = sparse_df_counter(doc_vectors)
    doc_count = max(1, len(doc_vectors))
    high_df_atoms = {
        atom for atom, count in df_counts.items()
        if count / doc_count >= 0.02
    }
    allowed_query_atoms = None
    if args.max_df_ratio < 1.0:
        max_df = int(args.max_df_ratio * doc_count)
        allowed_query_atoms = {
            atom for atom, count in df_counts.items()
            if count <= max_df
        }

    log('building sparse index')
    sparse_index = SparseInvertedIndex.from_sparse_vectors(
        doc_vectors,
        scoring=scoring,
        doc_ids=doc_ids,
    )
    doc_vector_by_id = dict(zip(doc_ids, doc_vectors))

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
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=args.query_active_k,
            allowed=allowed_query_atoms,
        )
    elif allowed_query_atoms is not None:
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=0,
            allowed=allowed_query_atoms,
        )

    baselines = load_baseline_rankings(args.baseline_rankings)

    first_hit_buckets: dict[str, int] = defaultdict(int)
    score_ratios: list[float] = []
    score_gaps: list[float] = []
    recovered_after_100 = 0
    dense_hit_sae_miss100 = 0
    dense_hit_sae_recovered1000 = 0
    sae_hit100 = 0
    sae_hit500 = 0
    sae_hit1000 = 0
    window_fusion_recalls: dict[str, list[float]] = {
        'sae100_bm25100_to100': [],
        'sae200_bm25100_to100': [],
        'sae500_bm25100_to100': [],
        'sae1000_bm25100_to100': [],
    }
    window_fusion_hits: dict[str, list[float]] = {
        key: [] for key in window_fusion_recalls
    }
    bucket_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    recovered_examples: list[dict[str, Any]] = []

    log(f'searching SAE top{args.top_k}')
    for offset, (query_id, vector) in enumerate(
        zip(query_ids, query_vectors),
        start=1,
    ):
        if offset % 100 == 0:
            log(f'sparse queries={offset}/{len(query_ids)}')
        result = sparse_index.search_with_stats(vector, top_k=args.top_k)
        ranked = [str(row.doc_id) for row in result.results]
        sae_scored = [(str(row.doc_id), float(row.score)) for row in result.results]
        scores = {str(row.doc_id): float(row.score) for row in result.results}
        relevant_docs = relevant_by_query[query_id]
        rank = first_hit_rank(ranked, relevant_docs)
        bucket = rank_bucket(rank)
        first_hit_buckets[bucket] += 1

        dense_hit = source_hit(
            baselines,
            query_id,
            'dense',
            relevant_docs,
            k=100,
        )
        if rank is not None and rank <= 100:
            sae_hit100 += 1
        if rank is not None and rank <= 500:
            sae_hit500 += 1
        if rank is not None and rank <= 1000:
            sae_hit1000 += 1
        if dense_hit and not (rank is not None and rank <= 100):
            dense_hit_sae_miss100 += 1
            if rank is not None and rank <= 1000:
                dense_hit_sae_recovered1000 += 1

        bm25_scored = baselines.get(query_id, {}).get('bm25', [])
        for window in (100, 200, 500, 1000):
            key = f'sae{window}_bm25100_to100'
            fused = minmax_score_fusion(
                sae_scored[:window],
                bm25_scored[:100],
                weight_a=1.3202979564666748,
                weight_b=0.7635210156440735,
                top_k=100,
            )
            fused_ranked = [doc_id for doc_id, _score in fused]
            recall = recall_at(fused_ranked, relevant_docs, 100)
            window_fusion_recalls[key].append(recall)
            window_fusion_hits[key].append(1.0 if recall > 0.0 else 0.0)

        cutoff100 = (
            float(result.results[99].score)
            if len(result.results) >= 100
            else 0.0
        )
        if rank is not None and rank > 100 and rank <= args.top_k:
            recovered_after_100 += 1
            hit_doc = ranked[rank - 1]
            hit_score = scores[hit_doc]
            if cutoff100 > 0.0:
                score_ratios.append(hit_score / cutoff100)
                score_gaps.append((cutoff100 - hit_score) / cutoff100)
            if len(recovered_examples) < args.max_examples:
                q_atom_values = sparse_to_dict(vector)
                d_atom_values = sparse_to_dict(doc_vector_by_id[hit_doc])
                shared = set(q_atom_values) & set(d_atom_values)
                top_shared = sorted(
                    (
                        (
                            atom,
                            q_atom_values[atom] * d_atom_values[atom],
                            df_counts.get(atom, 0) / doc_count,
                        )
                        for atom in shared
                    ),
                    key=lambda item: item[1],
                    reverse=True,
                )[:8]
                recovered_examples.append({
                    'cutoff100': cutoff100,
                    'first_sae_hit_rank': rank,
                    'hit_doc': hit_doc,
                    'hit_score': hit_score,
                    'query_id': query_id,
                    'score_ratio_to_cutoff100': (
                        hit_score / cutoff100 if cutoff100 > 0.0 else 0.0
                    ),
                    'top_shared_atoms': [
                        {
                            'atom': atom,
                            'df_ratio': df_ratio,
                            'score': score,
                        }
                        for atom, score, df_ratio in top_shared
                    ],
                })

        atom_indices = vector.indices.detach().cpu().tolist()
        atom_values = vector.values.detach().cpu().tolist()
        weighted_df = [
            abs(float(value)) * (df_counts.get(int(atom), 0) / doc_count)
            for atom, value in zip(atom_indices, atom_values)
        ]
        top_df_ratio = max(
            (df_counts.get(int(atom), 0) / doc_count for atom in atom_indices),
            default=0.0,
        )
        bucket_rows[bucket].append({
            'high_df_mass': mass_for_atoms(vector, high_df_atoms),
            'postings_touched': float(result.stats.postings_touched),
            'top_atom_df_ratio': float(top_df_ratio),
            'weighted_df_mass': float(sum(weighted_df)),
        })

    query_count = max(1, len(query_ids))
    bucket_noise_summary = {}
    for bucket, rows in sorted(bucket_rows.items()):
        bucket_noise_summary[bucket] = {
            'mean_high_df_mass': mean([row['high_df_mass'] for row in rows]),
            'mean_postings_touched': mean([
                row['postings_touched'] for row in rows
            ]),
            'mean_top_atom_df_ratio': mean([
                row['top_atom_df_ratio'] for row in rows
            ]),
            'mean_weighted_df_mass': mean([
                row['weighted_df_mass'] for row in rows
            ]),
            'queries': float(len(rows)),
        }

    score_margin_summary = summarize(score_ratios)
    gap_summary = summarize(score_gaps)
    summary = {
        'dense_hit_sae_miss100_rate': dense_hit_sae_miss100 / query_count,
        'dense_hit_sae_recovered1000_rate': (
            dense_hit_sae_recovered1000 / query_count
        ),
        'recovered_after_100_rate': recovered_after_100 / query_count,
        'sae_hit100_rate': sae_hit100 / query_count,
        'sae_hit500_rate': sae_hit500 / query_count,
        'sae_hit1000_rate': sae_hit1000 / query_count,
        'score_gap_to_cutoff100_p50': gap_summary['p50'],
        'score_ratio_to_cutoff100_p50': score_margin_summary['p50'],
    }
    window_fusion_summary = {
        key: {
            'query_hit@100': mean(window_fusion_hits[key]),
            'recall@100': mean(values),
        }
        for key, values in window_fusion_recalls.items()
    }
    interpretation = []
    if score_margin_summary['p50'] >= 0.85:
        interpretation.append(
            '- Median recovered positive score is close to the rank100 '
            'cutoff. The main issue is top100 score compression, so a '
            'calibration/reranking Stage C is more promising than broad '
            'semantic retraining.',
        )
    else:
        interpretation.append(
            '- Median recovered positive score is far below the rank100 '
            'cutoff. This points to representation weakness or overly tight '
            'atom clipping, not just fusion calibration.',
        )
    miss_noise = bucket_noise_summary.get('miss', {})
    hit_noise = bucket_noise_summary.get('001_020', {})
    if miss_noise and hit_noise:
        miss_postings = miss_noise.get('mean_postings_touched', 0.0)
        hit_postings = hit_noise.get('mean_postings_touched', 0.0)
        if miss_postings > hit_postings * 1.2:
            interpretation.append(
                '- Missed queries touch substantially more postings than easy '
                'hit queries. High fanout/noisy query atoms are likely '
                'diluting sparse precision.',
            )

    payload = {
        'bucket_noise_summary': bucket_noise_summary,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents': len(doc_ids),
            'queries': len(query_ids),
            'top_k': args.top_k,
        },
        'elapsed_seconds': time.perf_counter() - started,
        'examples': recovered_examples,
        'first_hit_buckets': dict(sorted(first_hit_buckets.items())),
        'interpretation': interpretation,
        'score_gap_summary': gap_summary,
        'score_margin_summary': score_margin_summary,
        'summary': summary,
        'window_fusion_summary': window_fusion_summary,
    }
    write_json(args.output_dir / 'm150_top100_root_cause.json', payload)
    (args.output_dir / 'm150_top100_root_cause.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'output_dir': str(args.output_dir),
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
