#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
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
    build_sparse_index,
    clip_sparse_vectors,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
    search_sparse_index,
    sparse_df_counter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run M160A follow-up geometry probes in one pass: deep SAE '
            'coverage, atom utility, query continuity, and sparse utilization.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-name', required=True)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument(
        '--report-ks',
        type=int,
        nargs='+',
        default=[20, 100, 200, 500, 1000],
    )
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sparse-search-batch-size', type=int, default=256)
    parser.add_argument(
        '--sparse-index-backend',
        choices=['auto', 'python', 'production'],
        default='auto',
    )
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--query-sample-seed', type=int, default=1607)
    parser.add_argument('--continuity-neighbors', type=int, default=5)
    parser.add_argument('--continuity-pairs', type=int, default=1000)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m160_followup_probe] {message}', flush=True)


def load_qrels(corpus_root: Path) -> dict[str, dict[str, float]]:
    return json.loads((corpus_root / 'quality_qrels.json').read_text())


def load_rankings(path: Path) -> dict[str, dict[str, Any]]:
    output = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            output[str(row['query_id'])] = row
    return output


def ranking_ids(ranking: Sequence[Sequence[Any]], *, top_k: int) -> list[str]:
    return [str(row[0]) for row in ranking[:top_k]]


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


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def safe_rate(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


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


def sparse_to_dict(vector: Any) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(
            vector.indices.detach().cpu().tolist(),
            vector.values.detach().cpu().tolist(),
        )
    }


def contribution_by_atom(
    query_atoms: dict[int, float],
    doc_atoms: dict[int, float],
) -> dict[int, float]:
    return {
        atom: query_value * doc_atoms[atom]
        for atom, query_value in query_atoms.items()
        if atom in doc_atoms
    }


def jaccard(left: set[Any], right: set[Any]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def weighted_sparse_cosine(
    left: dict[int, float],
    right: dict[int, float],
) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = sum(value * right.get(atom, 0.0) for atom, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    denom = left_norm * right_norm
    return dot / denom if denom > 1.0e-12 else 0.0


def recall_for_ranked(
    ranked: Sequence[str],
    relevant: set[str],
    *,
    k: int,
) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def summarize_rankings(
    rankings_by_query: dict[str, list[str]],
    relevant_by_query: dict[str, set[str]],
    *,
    report_ks: Sequence[int],
) -> dict[str, float]:
    summary = {}
    for k in report_ks:
        recalls = []
        hits = []
        for query_id, relevant in relevant_by_query.items():
            ranked = rankings_by_query.get(query_id, [])
            recall = recall_for_ranked(ranked, relevant, k=k)
            recalls.append(recall)
            hits.append(1.0 if recall > 0.0 else 0.0)
        summary[f'recall@{k}'] = mean(recalls)
        summary[f'query_hit@{k}'] = mean(hits)
    return summary


def source_hit(
    rankings: dict[str, dict[str, Any]],
    query_id: str,
    source: str,
    relevant: set[str],
    *,
    k: int,
) -> bool:
    return bool(
        set(ranking_ids(rankings.get(query_id, {}).get(source) or [], top_k=k))
        & relevant
    )


def deep_coverage_probe(
    *,
    query_ids: Sequence[str],
    sae_rankings: dict[str, list[str]],
    relevant_by_query: dict[str, set[str]],
    baseline_rankings: dict[str, dict[str, Any]],
    report_ks: Sequence[int],
) -> dict[str, Any]:
    bucket_counts: Counter[str] = Counter()
    dense_hit_sae_miss100 = 0
    dense_hit_sae_recovered1000 = 0
    bm25_sae_hit_sae_miss100 = 0
    bm25_sae_hit_sae_recovered1000 = 0
    sae_hit_dense_miss100 = 0
    per_query: list[dict[str, Any]] = []
    for query_id in query_ids:
        relevant = relevant_by_query[query_id]
        sae_ranked = sae_rankings.get(query_id, [])
        rank = first_hit_rank(sae_ranked, relevant)
        bucket_counts[rank_bucket(rank)] += 1
        sae_hit100 = rank is not None and rank <= 100
        sae_hit1000 = rank is not None and rank <= 1000
        dense_hit = source_hit(
            baseline_rankings,
            query_id,
            'dense',
            relevant,
            k=100,
        )
        bm25_sae_hit = source_hit(
            baseline_rankings,
            query_id,
            'bm25_sae_score_fusion',
            relevant,
            k=100,
        )
        if dense_hit and not sae_hit100:
            dense_hit_sae_miss100 += 1
            dense_hit_sae_recovered1000 += int(sae_hit1000)
        if bm25_sae_hit and not sae_hit100:
            bm25_sae_hit_sae_miss100 += 1
            bm25_sae_hit_sae_recovered1000 += int(sae_hit1000)
        if sae_hit100 and not dense_hit:
            sae_hit_dense_miss100 += 1
        row: dict[str, Any] = {
            'bm25_sae_hit@100': bm25_sae_hit,
            'dense_hit@100': dense_hit,
            'first_hit_rank': rank,
            'query_id': query_id,
        }
        for k in report_ks:
            recall = recall_for_ranked(sae_ranked, relevant, k=k)
            row[f'sae_query_hit@{k}'] = recall > 0.0
            row[f'sae_recall@{k}'] = recall
        per_query.append(row)
    total = max(1, len(query_ids))
    return {
        'first_hit_buckets': dict(sorted(bucket_counts.items())),
        'per_query': per_query,
        'rates': {
            'bm25_sae_hit_sae_miss100': bm25_sae_hit_sae_miss100 / total,
            'bm25_sae_hit_sae_recovered1000': (
                bm25_sae_hit_sae_recovered1000 / total
            ),
            'dense_hit_sae_miss100': dense_hit_sae_miss100 / total,
            'dense_hit_sae_recovered1000': (
                dense_hit_sae_recovered1000 / total
            ),
            'sae_hit_dense_miss100': sae_hit_dense_miss100 / total,
        },
        'sae_summary': summarize_rankings(
            sae_rankings,
            relevant_by_query,
            report_ks=report_ks,
        ),
    }


def update_atom_bucket(
    bucket: dict[int, dict[str, float]],
    query_atoms: dict[int, float],
    doc_atoms: dict[int, float],
    *,
    prefix: str,
) -> tuple[int, float]:
    contributions = contribution_by_atom(query_atoms, doc_atoms)
    total = 0.0
    for atom, contribution in contributions.items():
        if contribution <= 0.0:
            continue
        row = bucket[atom]
        row[f'{prefix}_count'] += 1.0
        row[f'{prefix}_contribution'] += contribution
        total += contribution
    return len(contributions), total


def atom_rows(bucket: dict[int, dict[str, float]]) -> list[dict[str, float]]:
    rows = []
    for atom, stats in bucket.items():
        pos_contrib = stats.get('pos_contribution', 0.0)
        neg_contrib = stats.get('neg_contribution', 0.0)
        pos_count = stats.get('pos_count', 0.0)
        neg_count = stats.get('neg_count', 0.0)
        rows.append({
            'atom': float(atom),
            'neg_contribution': neg_contrib,
            'neg_count': neg_count,
            'neg_mean_contribution': safe_rate(neg_contrib, neg_count),
            'pos_contribution': pos_contrib,
            'pos_count': pos_count,
            'pos_mean_contribution': safe_rate(pos_contrib, pos_count),
            'utility_log_ratio': math.log(
                (pos_contrib + 1.0e-6) / (neg_contrib + 1.0e-6),
            ),
        })
    return rows


def top_share(values: Sequence[float], *, top_n: int) -> float:
    total = sum(values)
    if total <= 0.0:
        return 0.0
    return sum(sorted(values, reverse=True)[:top_n]) / total


def atom_utility_probe(
    *,
    query_ids: Sequence[str],
    query_vectors: Sequence[Any],
    doc_vector_by_id: dict[str, Any],
    relevant_by_query: dict[str, set[str]],
    sae_rankings: dict[str, list[str]],
    baseline_rankings: dict[str, dict[str, Any]],
    candidate_k: int,
) -> dict[str, Any]:
    query_atom_cache = {
        query_id: sparse_to_dict(vector)
        for query_id, vector in zip(query_ids, query_vectors)
    }
    doc_atom_cache: dict[str, dict[int, float]] = {}

    def doc_atoms(doc_id: str) -> dict[int, float] | None:
        if doc_id not in doc_vector_by_id:
            return None
        cached = doc_atom_cache.get(doc_id)
        if cached is None:
            cached = sparse_to_dict(doc_vector_by_id[doc_id])
            doc_atom_cache[doc_id] = cached
        return cached

    output = {}
    sources = {
        'sae_top100': {
            query_id: sae_rankings.get(query_id, [])[:candidate_k]
            for query_id in query_ids
        },
        'bm25_sae_top100': {
            query_id: ranking_ids(
                baseline_rankings.get(query_id, {}).get(
                    'bm25_sae_score_fusion',
                )
                or [],
                top_k=candidate_k,
            )
            for query_id in query_ids
        },
    }
    for source_name, source_rankings in sources.items():
        atom_stats: dict[int, dict[str, float]] = defaultdict(
            lambda: defaultdict(float),
        )
        pos_pair_contribs = []
        neg_pair_contribs = []
        pos_pair_shared_atoms = []
        neg_pair_shared_atoms = []
        positive_pairs = 0
        negative_pairs = 0
        positive_queries = 0
        for query_id in query_ids:
            relevant = relevant_by_query[query_id]
            ranked = source_rankings.get(query_id, [])
            if not ranked:
                continue
            query_atoms = query_atom_cache[query_id]
            query_positive_pairs = 0
            for doc_id in ranked[:candidate_k]:
                atoms = doc_atoms(doc_id)
                if atoms is None:
                    continue
                if doc_id in relevant:
                    shared_count, contribution = update_atom_bucket(
                        atom_stats,
                        query_atoms,
                        atoms,
                        prefix='pos',
                    )
                    positive_pairs += 1
                    query_positive_pairs += 1
                    pos_pair_shared_atoms.append(float(shared_count))
                    pos_pair_contribs.append(contribution)
                else:
                    shared_count, contribution = update_atom_bucket(
                        atom_stats,
                        query_atoms,
                        atoms,
                        prefix='neg',
                    )
                    negative_pairs += 1
                    neg_pair_shared_atoms.append(float(shared_count))
                    neg_pair_contribs.append(contribution)
            positive_queries += int(query_positive_pairs > 0)
        rows = atom_rows(atom_stats)
        top_pos = sorted(
            rows,
            key=lambda row: row['pos_contribution'],
            reverse=True,
        )
        top_neg = sorted(
            rows,
            key=lambda row: row['neg_contribution'],
            reverse=True,
        )
        top_50_pos_atoms = {int(row['atom']) for row in top_pos[:50]}
        top_50_neg_atoms = {int(row['atom']) for row in top_neg[:50]}
        output[source_name] = {
            'summary': {
                'atoms_with_negative': sum(
                    1 for row in rows if row['neg_contribution'] > 0.0
                ),
                'atoms_with_positive': sum(
                    1 for row in rows if row['pos_contribution'] > 0.0
                ),
                'atoms_with_positive_and_negative': sum(
                    1
                    for row in rows
                    if row['pos_contribution'] > 0.0
                    and row['neg_contribution'] > 0.0
                ),
                'negative_mean_pair_contribution': mean(neg_pair_contribs),
                'negative_mean_shared_atoms': mean(neg_pair_shared_atoms),
                'negative_pairs': negative_pairs,
                'positive_contribution_top10_share': top_share(
                    [row['pos_contribution'] for row in rows],
                    top_n=10,
                ),
                'positive_mean_pair_contribution': mean(pos_pair_contribs),
                'positive_mean_shared_atoms': mean(pos_pair_shared_atoms),
                'positive_pairs': positive_pairs,
                'positive_query_hit_rate': positive_queries / max(1, len(query_ids)),
                'positive_vs_negative_contribution_margin': (
                    mean(pos_pair_contribs) - mean(neg_pair_contribs)
                ),
                'top50_positive_negative_atom_overlap': len(
                    top_50_pos_atoms & top_50_neg_atoms
                ),
            },
            'top_negative_atoms': top_neg[:50],
            'top_positive_atoms': top_pos[:50],
        }
    return output


def entropy_from_counts(counts: Sequence[int]) -> float:
    total = float(sum(counts))
    if total <= 0.0:
        return 0.0
    entropy = 0.0
    for count in counts:
        if count <= 0:
            continue
        p = count / total
        entropy -= p * math.log(p)
    return entropy


def gini(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(float(value) for value in values)
    total = sum(sorted_values)
    if total <= 0.0:
        return 0.0
    n = len(sorted_values)
    weighted = sum((index + 1) * value for index, value in enumerate(sorted_values))
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n


def utilization_probe(
    *,
    doc_vectors: Sequence[Any],
    query_vectors: Sequence[Any],
    n_features: int,
) -> dict[str, Any]:
    doc_df = sparse_df_counter(doc_vectors)
    query_df = sparse_df_counter(query_vectors)
    doc_counts = list(doc_df.values())
    query_counts = list(query_df.values())
    top_1pct = max(1, int(math.ceil(n_features * 0.01)))
    total_doc_postings = sum(doc_counts)
    top_1pct_share = safe_rate(
        sum(sorted(doc_counts, reverse=True)[:top_1pct]),
        total_doc_postings,
    )
    return {
        'dead_doc_atom_ratio': safe_rate(n_features - len(doc_df), n_features),
        'dead_query_atom_ratio': safe_rate(n_features - len(query_df), n_features),
        'doc_atom_df_entropy': entropy_from_counts(doc_counts),
        'doc_atom_df_gini': gini(doc_counts),
        'doc_live_atoms': len(doc_df),
        'mean_doc_active_atoms': mean(
            [float(len(vector.indices)) for vector in doc_vectors]
        ),
        'mean_query_active_atoms': mean(
            [float(len(vector.indices)) for vector in query_vectors]
        ),
        'query_atom_entropy': entropy_from_counts(query_counts),
        'query_atom_gini': gini(query_counts),
        'query_live_atoms': len(query_df),
        'top_1pct_doc_atoms_postings_share': top_1pct_share,
        'total_doc_postings': total_doc_postings,
    }


def dense_neighbor_pairs(
    *,
    query_embeddings: torch.Tensor,
    neighbors: int,
    max_pairs: int,
) -> list[tuple[int, int, float]]:
    normalized = torch.nn.functional.normalize(query_embeddings.float(), dim=1)
    sims = normalized @ normalized.T
    sims.fill_diagonal_(-1.0)
    pairs: dict[tuple[int, int], float] = {}
    k = min(neighbors, max(1, len(query_embeddings) - 1))
    values, indices = torch.topk(sims, k=k, dim=1)
    for left in range(indices.shape[0]):
        for offset in range(indices.shape[1]):
            right = int(indices[left, offset].item())
            key = (left, right) if left < right else (right, left)
            score = float(values[left, offset].item())
            pairs[key] = max(score, pairs.get(key, -1.0))
    return [
        (left, right, score)
        for (left, right), score in sorted(
            pairs.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:max_pairs]
    ]


def continuity_probe(
    *,
    query_ids: Sequence[str],
    query_embeddings: torch.Tensor,
    query_vectors: Sequence[Any],
    sae_rankings: dict[str, list[str]],
    relevant_by_query: dict[str, set[str]],
    neighbors: int,
    max_pairs: int,
) -> dict[str, Any]:
    pairs = dense_neighbor_pairs(
        query_embeddings=query_embeddings,
        neighbors=neighbors,
        max_pairs=max_pairs,
    )
    query_atoms = [sparse_to_dict(vector) for vector in query_vectors]
    atom_jaccards = []
    sparse_cosines = []
    top100_jaccards = []
    first_hit_drifts = []
    dense_sims = []
    for left, right, dense_sim in pairs:
        left_id = query_ids[left]
        right_id = query_ids[right]
        left_atoms = query_atoms[left]
        right_atoms = query_atoms[right]
        atom_jaccards.append(jaccard(set(left_atoms), set(right_atoms)))
        sparse_cosines.append(weighted_sparse_cosine(left_atoms, right_atoms))
        top100_jaccards.append(
            jaccard(
                set(sae_rankings.get(left_id, [])[:100]),
                set(sae_rankings.get(right_id, [])[:100]),
            )
        )
        left_rank = first_hit_rank(
            sae_rankings.get(left_id, []),
            relevant_by_query[left_id],
        )
        right_rank = first_hit_rank(
            sae_rankings.get(right_id, []),
            relevant_by_query[right_id],
        )
        if left_rank is not None and right_rank is not None:
            first_hit_drifts.append(float(abs(left_rank - right_rank)))
        dense_sims.append(dense_sim)
    return {
        'dense_pair_similarity_mean': mean(dense_sims),
        'first_positive_rank_drift_mean': mean(first_hit_drifts),
        'pair_count': len(pairs),
        'query_active_atom_jaccard_mean': mean(atom_jaccards),
        'query_weighted_sparse_cosine_mean': mean(sparse_cosines),
        'sae_top100_jaccard_mean': mean(top100_jaccards),
    }


def baseline_summary(
    *,
    query_ids: Sequence[str],
    baseline_rankings: dict[str, dict[str, Any]],
    relevant_by_query: dict[str, set[str]],
) -> dict[str, dict[str, float]]:
    output = {}
    for source in ('bm25', 'dense', 'bm25_sae_score_fusion'):
        source_rankings = {
            query_id: ranking_ids(
                baseline_rankings.get(query_id, {}).get(source) or [],
                top_k=100,
            )
            for query_id in query_ids
        }
        output[source] = summarize_rankings(
            source_rankings,
            relevant_by_query,
            report_ks=[100],
        )
    return output


def build_report(payload: dict[str, Any]) -> str:
    lines = [
        f"# M160A Follow-Up Geometry Probe: {payload['config']['checkpoint_name']}",
        '',
        '## Deep SAE Coverage',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key, value in sorted(payload['deep_coverage']['sae_summary'].items()):
        lines.append(f'| `{key}` | {value:.4f} |')
    lines.extend(['', '## Atom Utility Summary', ''])
    for source, rows in payload['atom_utility'].items():
        lines.extend([
            f'### `{source}`',
            '',
            '| Metric | Value |',
            '| --- | ---: |',
        ])
        for key, value in sorted(rows['summary'].items()):
            lines.append(f'| `{key}` | {value:.4f} |')
        lines.append('')
    lines.extend([
        '## Local Continuity',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ])
    for key, value in sorted(payload['local_continuity'].items()):
        lines.append(f'| `{key}` | {value:.4f} |')
    lines.extend([
        '',
        '## Utilization',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ])
    for key, value in sorted(payload['utilization'].items()):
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
    baseline_rankings = load_rankings(args.rankings)
    target_query_ids = set(baseline_rankings)

    log('reading documents')
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    log('reading queries')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    log('loading document embeddings')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    log('loading query embeddings')
    all_query_ids, _query_texts, query_embeddings, relevant = load_queries(
        query_rows,
        qrels,
    )

    embed_doc_set = set(doc_ids)
    valid = [
        index for index, query_id in enumerate(all_query_ids)
        if query_id in target_query_ids and relevant[index] & embed_doc_set
    ]
    sampled_valid_offsets = sample_indices(
        [all_query_ids[index] for index in valid],
        max_queries=args.max_queries,
        seed=args.query_sample_seed,
    )
    valid = [valid[index] for index in sampled_valid_offsets]
    query_ids = [all_query_ids[index] for index in valid]
    query_embeddings = query_embeddings[valid]
    relevant_by_query = {
        query_id: relevant[index] & embed_doc_set
        for query_id, index in zip(query_ids, valid)
    }

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    log(f'loading checkpoint {args.checkpoint}')
    retriever = load_retriever(args.checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    n_features = int(
        getattr(retriever.query_sae, 'n_features', 0)
        or getattr(retriever.query_sae, 'num_features', 0)
        or 16384
    )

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
        doc_df = sparse_df_counter(doc_vectors)
        allowed_query_atoms = {
            atom for atom, count in doc_df.items()
            if count <= max_df
        }

    log('building sparse index')
    sparse_index, backend_name = build_sparse_index(
        backend=args.sparse_index_backend,
        vectors=doc_vectors,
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

    log(f'searching SAE top{max_k} backend={backend_name}')
    sparse_rows, sparse_stats = search_sparse_index(
        sparse_index=sparse_index,
        backend_name=backend_name,
        query_vectors=query_vectors,
        top_k=max_k,
        batch_size=args.sparse_search_batch_size,
    )
    sae_rankings = {
        query_id: [doc_id for doc_id, _score in rows]
        for query_id, rows in zip(query_ids, sparse_rows)
    }
    doc_vector_by_id = dict(zip(doc_ids, doc_vectors))

    log('running deep coverage probe')
    deep = deep_coverage_probe(
        query_ids=query_ids,
        sae_rankings=sae_rankings,
        relevant_by_query=relevant_by_query,
        baseline_rankings=baseline_rankings,
        report_ks=args.report_ks,
    )
    log('running atom utility probe')
    atom_utility = atom_utility_probe(
        query_ids=query_ids,
        query_vectors=query_vectors,
        doc_vector_by_id=doc_vector_by_id,
        relevant_by_query=relevant_by_query,
        sae_rankings=sae_rankings,
        baseline_rankings=baseline_rankings,
        candidate_k=args.candidate_k,
    )
    log('running local continuity probe')
    continuity = continuity_probe(
        query_ids=query_ids,
        query_embeddings=query_embeddings,
        query_vectors=query_vectors,
        sae_rankings=sae_rankings,
        relevant_by_query=relevant_by_query,
        neighbors=args.continuity_neighbors,
        max_pairs=args.continuity_pairs,
    )
    log('running utilization probe')
    utilization = utilization_probe(
        doc_vectors=doc_vectors,
        query_vectors=query_vectors,
        n_features=n_features,
    )

    payload = {
        'atom_utility': atom_utility,
        'baseline_summary': baseline_summary(
            query_ids=query_ids,
            baseline_rankings=baseline_rankings,
            relevant_by_query=relevant_by_query,
        ),
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents': len(doc_ids),
            'queries': len(query_ids),
            'sparse_index_backend': backend_name,
            'top_k': max_k,
        },
        'deep_coverage': deep,
        'elapsed_seconds': time.perf_counter() - started,
        'local_continuity': continuity,
        'sae_search_diagnostics': {
            key: mean([float(row[key]) for row in sparse_stats])
            for key in ('accumulator_entries', 'elapsed_sec', 'postings_touched')
        },
        'utilization': utilization,
    }
    write_json(args.output_dir / 'm160_followup_geometry_probe.json', payload)
    (args.output_dir / 'm160_followup_geometry_probe.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'checkpoint_name': args.checkpoint_name,
                'deep_coverage': deep['sae_summary'],
                'elapsed_seconds': payload['elapsed_seconds'],
                'local_continuity': continuity,
                'output_dir': str(args.output_dir),
                'utilization': utilization,
            },
            indent=2,
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
